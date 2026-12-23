// *****************************************************************************
//    file: lamp_paths.h
// purpose: Paths traced from the lamps through glass to the camera (mrt-160): the light a
//          camera path finds only by chance, when its last bounce happens to go through
//          the glass to a small lamp, and then shows as a lone bright dot.
//
// A lamp path leaves a point on a lamp, aimed at a glass object, and goes on as light does.
// At every matt surface it lands on, that point is joined to the camera by a ray and its
// light added to the pixel that sees it (Veach 1997, "light tracing", strategy t = 1 of
// bidirectional path tracing). The camera's paths still find the same light: the balance
// heuristic shares it between the two (gpu/shared/lamp.h), so nothing is counted twice and
// nothing a lamp path misses is lost. One lamp path per camera sample.
//
// Which light is shared (path.cc keeps the same list as it goes, LampTrack):
//   - the lamp: traced sphere and rectangle lights without a spot, still `emission` surfaces;
//   - next to the lamp: one of the aimed-at glass objects;
//   - between: smooth glass, sharp mirrors, matt surfaces;
//   - the surface the camera sees, directly or (mrt-170) in one clear glass ball: matt; or (mrt-169) glossy or waxy, the Phong
//     highlight's GGX lobe and a random walk's share: joined with its whole f, but no path
//     goes on from it as matt;
//   - or (mrt-173, `wax_lamp_paths`) a waxy one the light walked through: a lamp path that
//     lands on wax walks as the camera's does (Scene::sssWalk), and where it comes out is
//     joined to the camera. The walk is the same both ways (lamp::walkSeen) as long as the wax
//     has one colour: a texture's is read where the camera's walk goes in, which a lamp path
//     does not know at its start, so textured wax stays the path tracer's;
//   - between, too, with `gloss_lamp_paths` (mrt-176): glossy surfaces and wax. A lamp path
//     goes on from a glossy one by its highlight's lobe or its diffuse, from wax also by the walk,
//     where it comes out. Its density there is not quite the camera's read the other way (the
//     visible normals', the lobe pick's side, smooth normals'), and the weight leaves that out: any
//     weight is right that both tracers compute alike (it only costs noise, most at the
//     outline of a smooth-normal mesh, as at a matt one).
// With `lamp_paths_everywhere` (mrt-180) they leave the lamp towards everything, not only glass,
// and off sharp mirrors: scenes without glass have them too. Then the last surface x before the
// lamp may be matt, glossy or wax, and the light sample there is a third maker of the same path:
// its weight and the other two's are lamp.h's (sampledRatio). One path is left out on both sides:
// the lamp straight onto the first matt surface the camera sees (its light samples are good at
// that). What only one side can make keeps its old weight: a light sample at a path's last vertex
// (no bounce follows), through a thin-walled sheet or past a `geometry off` light.
// All other light is the path tracer's and the caustics solver's (mneeDirect), as without
// lamp paths; for shared light the solver stays out. The solver keeps the last bounce
// (max_bounces reached), which neither the path tracer nor a lamp path has.
//
// With `lamp_aim` (mrt-179) lamp paths help where they cannot go: light by way of glass onto a surface
// that no lamp path can join to the camera (mesh_join.h finds no way back) is the path tracer's alone,
// and to its bounce there a small lamp behind glass is a direction in thousands: rare hits, bright dots.
// So first some 32 million lamp paths, the same ones for every picture, teach a tree by place and
// direction (guiding.h) where such light comes from. A bounce whose light no lamp path shares is then
// drawn half from the tree, half as before, and weighed by the density of both: right whatever the tree
// holds. The first such bounce goes on as 16 rays of a 16th each (path.cc, the fan). On up to the lamp
// none of them meets a roulette, which would bring a weak one back to full strength. Not where the
// surface has subsurface light, a dye or is hair.
//
// A camera with a lens (mrt-171, `lamp_lens on`): the point is joined to a random point of the
// thin lens, or of a traced lens's entrance pupil and on through the glass to the film
// (gpu/shared/lamp_lens.h), at four wavelengths, each to the pixel it lands on.
//
// The lamp paths make a picture of their own, summed in 64-bit integers so that the threads'
// order does not change it, and added to the camera's.
// *****************************************************************************

#ifndef LAMP_PATHS_H
#define LAMP_PATHS_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>
#include "gpu/shared/mnee.h"
#include "gpu/shared/lamp.h"
#include "gpu/shared/lamp_lens.h"
#include "gpu/shared/lamp_glare.h"
#include "gpu/shared/lens_lamps.h"
#include "gpu/shared/glass_join.h"

class surface_t;
class hit_t;
class material;
class Light;

typedef mrt::lamp::LensCam<mrt::mnee::D3, double> LampCam;
typedef mrt::lamp::Target<mrt::mnee::D3, double> LampTarget;
typedef mrt::glassjoin::Ball<mrt::mnee::D3, double> JoinBall;

// mrt-189 (gpu/shared/lamp_glare.h): the camera's patterns, for LampCam::turn
struct LampGlare { optics::GlareView glare;  double share;  optics::PsfView psf;  double kPsf; };

struct LampTracer {
	bool on = false;
	LampCam cam;
	const optics::LensSystem* lens = nullptr;	// cam.lens LENS_TRACED: its glass
	LampGlare glare = {};				// cam.turn: mrt-189
	std::vector<LampTarget> targets;
	std::vector<surface_t*> objects;	// targets' surfaces
	int glassTargets = 0;				// the first ones, glass; then (mrt-193) surfaces with a sharp mirror share
	std::vector<Light*> lights;
	std::vector<double> lightPower;		// area x mean radiance, running sum (after the emitters')
	double emitPower = 0.0, total = 0.0;	// a point on a lamp: density mean radiance / total
	bool allGlass = false;				// the solver's glass is all aimed at: it can skip shared light
	bool wax = false;					// mrt-173: lampWax() surfaces let them through
	bool gloss = false;					// mrt-176: they go on from glossy and waxy surfaces
	bool everywhere = false;			// mrt-180: towards everything; aimShare: of them at a target
	double aimShare = 1.0;
	int each = 1;						// mrt-180: lamp paths a camera sample (lamp::EACH)
	// mrt-170: clear glass balls the camera may see a lamp path's vertex in (glass_join.h);
	//  a lamp path tries one of them at a vertex, or none: each as often as the share of the
	//  picture it covers, so that a pixel there gets about as many joined paths as any other
	//  pixel. More would cost time and clean only the balls. ballObjs: their surfaces.
	//  Ball i where ballUpTo[i - 1] <= u 2^32 < ballUpTo[i], u even in [0, 1): whole numbers, so
	//  that the chance is exactly 1 / ballOneIn[i] (glassjoin::density's K) on the GPU too
	std::vector<JoinBall> balls;
	std::vector<uint64_t> ballUpTo;
	std::vector<double> ballOneIn;
	int pickBall( double u ) const {
		const double x = u * 4294967296.0;
		size_t i = 0;
		while( i < ballUpTo.size() && x >= (double)ballUpTo[i] ) i++;
		return i < ballUpTo.size() ? (int)i : -1;
	}
	std::vector<surface_t*> ballObjs;
	std::vector<char> ballEmpty;		// nothing else in it: its inside needs no shadow ray
	int ballOf( const surface_t* s ) const {
		for( size_t i = 0; i < ballObjs.size(); i++ ) if( ballObjs[i] == s ) return (int)i;
		return -1;
	}
	// is a chain of glass from the camera on (its len surfaces) one that joinBall() finds: off one of
	//  those balls or through it, all of it? The table of mesh_join.h leaves these out and tracePath
	//  asks the ball's density for them, or both joins would bring the same path
	bool ballTakes( surface_t* const* via, int len ) const {
		if( len < 1 || len > mrt::glassjoin::MAX_IN + 1 || ballOf( via[0] ) < 0 ) return false;
		for( int i = 1; i < len; i++ ) if( via[i] != via[0] ) return false;
		return true;
	}
	double top = 0.0;					// the brightest lamp's radiance
	double unit = 1.0;					// one step of the integer picture: start()
	// before a picture of `paths` paths: a pixel may reach 2^10 times the brightest lamp's
	//  radiance before its 63 bits are full (light through glass never exceeds the lamp's)
	void start( double paths ){ unit = top * paths * std::ldexp( 1.0, -53 ); }
	double pixels( void ) const { return (double)cam.w * cam.h; }
	double paths( void ) const { return pixels() * each; }		// a camera sample of every pixel
	bool aimsAt( const surface_t* s ) const {
		for( const surface_t* o : objects ) if( o == s ) return true;
		return false;
	}
	// a lamp path's density of the unit direction w from y (cosL: at the lamp)
	double pdfW( const mrt::mnee::D3& y, const mrt::mnee::D3& w, double cosL ) const {
		if( !everywhere ) return mrt::lamp::aimPdf( targets.data(), (int)targets.size(), y, w );
		const double pAim = aimShare > 0.0 ? mrt::lamp::aimPdf( targets.data(), (int)targets.size(), y, w ) : 0.0;
		return mrt::lamp::startPdf( aimShare, pAim, cosL );
	}
	// lamp::tilt, as Scene::lampPath cuts it; 1 but `lamp_paths_everywhere`
	double tilt( double over, double under ) const { return everywhere ? mrt::lamp::tilt( fabs( over ), fabs( under ), 1e-9 ) : 1.0; }
	double weight( const mrt::mnee::D3& y, const mrt::mnee::D3& toGlass, double cosL, double pA, double seen ) const {
		return mrt::lamp::ratio( paths(), pA, pdfW( y, toGlass, cosL ), cosL, seen );
	}
	// may a chain's last glass before the lamp (or, everywhere, any it is) start a lamp path?
	bool startsAt( surface_t* s ) const;
};

// mrt-180, `--lamp-check`: the light that all makers share, summed without its weights, by each of
//  them alone: estimates of one number, so a gap over the noise is a fault in a density or in
//  what one side takes for shared. [0]: the lamp lights a surface past the first (three makers),
//  [1]: by way of glass or a mirror (two)
struct LampCheck { bool on = false;  std::atomic<double> bounce[2], sample[2], lamp[2];
	LampCheck(){ for( int i = 0; i < 2; i++ ){ bounce[i] = 0.0;  sample[i] = 0.0;  lamp[i] = 0.0; } }
	static void add( std::atomic<double>& a, double v ){ double o = a.load( std::memory_order_relaxed );  while( !a.compare_exchange_weak( o, o + v, std::memory_order_relaxed ) ); } };
extern LampCheck lampCheck;
// mrt-181 (gpu/shared/lens_lamps.h): the lamps the camera sees straight through its lens, each
//  joined to the pixels that show it. Still spheres and faces with `emission` (starSampled) and
//  traced lights that are not spots; one pick a surface or light, by the pixels its image covers.
//  A picture of its own, like the lamp paths', and needs no glass in the scene
struct LensLamps {
	bool on = false;
	LampCam cam;
	const optics::LensSystem* lens = nullptr;
	struct Lamp {
		surface_t* surface = nullptr;	// or
		Light* light = nullptr;
		gmVector3 c, Le;				// a ball round it; its radiance
		double r = 0.0, area = 0.0;		// area 0: a sphere, the ball itself (drawn as its cone)
		double bend = 0.0;				// how far its faces' corners are from the planes the rays meet
		double p = 0.0;					// its share of the joins
	};
	std::vector<Lamp> lamps;
	std::vector<mrt::lenslamps::Pick> picks;	// what a join picks from: the lamps, and each one's faces
	double perPixel = 0.0;				// joins for each camera sample of the picture
	double top = 0.0, unit = 1.0;		// LampTracer's
	void start( double joins ){ unit = top * joins * std::ldexp( 1.0, -53 ); }
	double pixels( void ) const { return (double)cam.w * cam.h; }
	int of( const surface_t* s ) const { for( size_t i = 0; i < lamps.size(); i++ ) if( lamps[i].surface == s ) return (int)i;  return -1; }
	int of( const Light* s ) const { for( size_t i = 0; i < lamps.size(); i++ ) if( lamps[i].light == s ) return (int)i;  return -1; }
};

// the lamp paths' picture: sums of radiance x paths, RGB a pixel
class LampPicture {
public:
	void reset( size_t pixels ){ sum.assign( pixels * 3, 0 ); }
	void add( size_t pixel, const double c[3], double unit ){		// any thread
		for( int k = 0; k < 3; k++ ){
			const double v = c[k] / unit;
			// (2^62: only so that the cast is defined; one path brings at most about 2^53 / samples a pixel)
			if( v > 0.0 ) __atomic_fetch_add( &sum[pixel * 3 + k], (int64_t)( v < 4.6e18 ? v + 0.5 : 4.6e18 ), __ATOMIC_RELAXED );
		}
	}
	double at( size_t pixel, int k ) const { return (double)sum[pixel * 3 + k]; }
private:
	std::vector<int64_t> sum;
};

// a traced light's radiance, the same toward every point
gmVector3 lampRadianceOf( Light* l );
// where a point's light reaches the film: at most one pixel a wavelength
struct LampSeen { int n = 0;  double ux = 0, uy = 0;		// where it is without glare: the texture filter's
	double fx[optics::HERO_N], fy[optics::HERO_N];  gmVector3 c[optics::HERO_N]; };

// smooth, clear, still glass that a lamp path goes through as the path tracer does
bool lampGlass( surface_t* s );
// mrt-180: a sharp mirror a lamp path is reflected by as the path tracer's is
bool lampMirror( surface_t* s, bool glossCone );
// mrt-193: a surface with a sharp mirror share: a body, matt, glossy or wax, under a mirror without gloss, which
//  path.cc's bounce takes with the chance mirrorPick() and counts as no bounce (its eyeMirror)
bool lampMirrorShare( surface_t* s );
// ... by which the lamp images' points go too (lamp_image.h): the chance of the share is the material's own, the
//  same for the camera and a point. Not where the body's colour is a texture's, which the camera reads over
//  its ray's footprint (texfilter.h) and may tilt the normal by, and not on what moves
bool lampImageMirror( surface_t* s );
// path.cc's chance of the mirror share (pMirror); aR, aD: the mean of the mirror's reflectance and of the body's albedo
inline double mirrorPick( double aR, double aD ){
	return aR <= 0.0 ? 0.0 : aD <= 0.0 ? 1.0 : std::min( 0.95, std::max( 0.05, aR / ( aR + aD ) ) );
}
// mrt-173: still wax of one colour (`subsurface_method random_walk`) that a lamp path walks through
bool lampWax( surface_t* s );
// the true face normal at a hit, turned to the side of n, the (perhaps interpolated)
//  normal; false: not handled (it moves)
bool lampFace( surface_t* s, hit_t& hit, const gmVector3& n, gmVector3& face );
// mrt-193: the true face under glass's normal n (lamp::glassWay), outward; bare: the
//  surface's own normal there before any bump (where the hit blends none). False: it is n itself
bool glassFace( hit_t& hit, const gmVector3& n, const gmVector3& bare, gmVector3& face );

#endif
