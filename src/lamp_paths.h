// *****************************************************************************
//    file: lamp_paths.h
// purpose: Paths traced from the lamps through glass to the camera (mrt-160): the light a
//          camera path finds only by chance, when its last bounce happens to go through
//          the glass to a small lamp, and then shows as a lone bright dot.
//
// A lamp path leaves a point on a lamp, aimed at a glass object, and goes on as light does.
// At every matt surface it lands on, that point is joined to the camera by a ray and its
// light added to the pixel that sees it (Veach 1997, "light tracing", strategy t = 1 of
// bidirectional path tracing). Close to the eye such a point also shares its light with the camera's
// join to the place before it (mrt-212, Scene::nearLeaves; gpu/shared/near_join.h). The camera's paths still find the same light: the balance
// heuristic shares it between the two (gpu/shared/lamp.h), so nothing is counted twice and
// nothing a lamp path misses is lost. One lamp path per camera sample.
//
// Which light is shared (path.cc keeps the same list as it goes, LampTrack):
//   - the lamp: traced sphere and rectangle lights (mrt-203: spots too), still `emission` surfaces, and
//     (mrt-202) the environment map, whose paths come in along a line (lamp.h acrossPdf); (mrt-203) suns and
//     points, and in fog and volumes glowing volumes (glow_grid.h lineDensity);
//   - next to the lamp: one of the aimed-at glass objects;
//   - between: smooth glass, sharp mirrors, matt surfaces;
//   - the surface the camera sees, directly: matt; or (mrt-169) glossy or waxy, the Phong
//     highlight's GGX lobe and a random walk's share: joined with its whole f, but no path
//     goes on from it as matt;
//   - or (mrt-173, `wax_lamp_paths`) a waxy one the light walked through: a lamp path that
//     lands on wax walks as the camera's does (Scene::sssWalk), and where it comes out is
//     joined to the camera. The walk is the same both ways (lamp::walkSeen) as long as the wax
//     has one colour: a texture's is read where the camera's walk goes in, which a lamp path
//     does not know at its start, so textured wax is not joined to the camera: the camera walks,
//     and the hits near where it comes out are merged (merge.h);
//   - between, too, with `gloss_lamp_paths` (mrt-176): glossy surfaces and wax. A lamp path
//     goes on from a glossy one by its highlight's lobe or its diffuse, from wax also by the walk,
//     where it comes out. Its density there is not quite the camera's read the other way (the
//     visible normals', the lobe pick's side, smooth normals'), and the weight leaves that out: any
//     weight is right that both tracers compute alike (it only costs noise, most at the
//     outline of a smooth-normal mesh, as at a matt one);
//   - between, too (mrt-202): bare metals and traced layers (gpu/shared/surface.h onward), a thin film on them or not;
//   - anywhere (mrt-203): points of the fog and of volumes (Scene::lampMedium). The point next to the lamp has a fourth
//     maker, the equi-angular draw (gpu/shared/fog_lamp.h over). Seen through glass they are merged (merge.h).
// With `lamp_paths_everywhere` (mrt-180) they leave the lamp towards everything, not only glass,
// and off sharp mirrors: scenes without glass have them too. Then the last surface x before the
// lamp may be matt, glossy or wax, and the light sample there is a third maker of the same path:
// its weight and the other two's are lamp.h's (sampledRatio). One path is left out on both sides:
// the lamp straight onto the first matt surface the camera sees (its light samples are good at
// that). What only one side can make keeps its old weight: a light sample at a path's last vertex
// (no bounce follows), past a `geometry off` light, or through a thin-walled sheet that is no lampPane.
// A plain thin-walled sheet, passed straight on, is no vertex (mrt-211, lampPane): the lamp straight through a closed
// window onto the first matt surface is the light samples' too. What the camera sees straight through one is joined to it
// as if the sheet were not there, times 1 - R; what it sees mirrored in one is merged (merge.h), as in glass.
// All other light is the path tracer's and the caustics solver's (mneeDirect), as without
// lamp paths; for shared light the solver stays out. The solver keeps the last bounce
// (max_bounces reached), which neither the path tracer nor a lamp path has.
//
// Rough glass (mrt-212): the camera takes light samples at every one it meets, on the lamps with a size, the glowing
// surfaces and the environment (path.cc frostLit). So next to the lamp it is as a matt surface is, a path with three
// makers, by the one density of gpu/shared/surface.h RoughGlass; seen first by the camera and wide, it is joined even
// where the lamp shines straight onto it.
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

#include <map>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>
#include "gpu/shared/mnee.h"
#include "gpu/shared/lamp.h"
#include "lamp_learn.h"
#include "gpu/shared/lamp_lens.h"
#include "gpu/shared/lamp_glare.h"
#include "gpu/shared/lens_lamps.h"
#include "gpu/shared/cam_motion.h"
#include "gpu/shared/glow_grid.h"

class surface_t;
class hit_t;
class material;
class Light;

typedef mrt::lamp::LensCam<mrt::mnee::D3, double> LampCam;
typedef mrt::lamp::Target<mrt::mnee::D3, double> LampTarget;

// mrt-189 (gpu/shared/lamp_glare.h): the camera's patterns, for LampCam::turn
struct LampGlare { optics::GlareView glare;  double share;  optics::PsfView psf;  double kPsf; };

// mrt-209 (gpu/shared/cam_motion.h, view.h motion_view): the camera's shutter keys; none: it stands still, and
//  everything reads its one state as before
typedef mrt::cammotion::Pose<mrt::mnee::D3, double> CamPose;
struct CamMotion {
	std::vector<CamPose> keys;
	std::vector<optics::LensSystem> lenses;		// a traced lens that refocuses or zooms: one a key, all of one design. Else none
	uint64_t stamp = 0;							// this picture's: the threads keep their last state (at, lensAt)
	bool on( void ) const { return keys.size() > 1; }
	bool lensMoves( void ) const { return lenses.size() > 1; }
	void start( void );							// after the keys and lenses are set
	// the state at a time in the shutter, and the traced lens's then; this thread's until it asks for another time
	const CamPose& at( double time ) const;
	const optics::LensSystem& lensAt( double time ) const;
	// cam (the still one, key 0's) as it is at that time, in `store`; standing still: cam itself. lens: its glass then
	const LampCam& camAt( const LampCam& cam, double time, LampCam& store ) const;
	const optics::LensSystem* glassAt( const optics::LensSystem* lens, double time ) const { return lens && lensMoves() ? &lensAt( time ) : lens; }
};

// mrt-206 (lamp_reach.cc): where the camera looks, by which the lamp paths and the light samples of glowing surfaces are shared
//  out: the points that it sees, about; and balls about them, targets with their share of the points in p
struct LampReach {
	int asked = 1;						// MRT_LAMP_REACH
	std::vector<gmVector3> points;
	std::vector<LampTarget> balls;
	double share = 0.0;					// REACH_SHARE, times the part of the points that is lit by what comes there (lampOwnPart)
	std::map<const Light*, double> ofLight;		// as surface_t::reach
	double of( const Light* l ) const { const auto it = ofLight.find( l );  return it == ofLight.end() ? 1.0 : it->second; }
};
// the part of the paths that go nowhere in particular (a sky's over the whole scene, a lamp's by the cosine from outside a
//  ball) which are aimed at the balls instead
const double REACH_SHARE = 0.75;

struct LampTracer {
	bool on = false;
	LampCam cam;
	const optics::LensSystem* lens = nullptr;	// cam.lens LENS_TRACED: its glass
	LampGlare glare = {};				// cam.turn: mrt-189
	std::vector<LampTarget> targets;
	std::vector<surface_t*> objects;	// targets' surfaces
	int glassTargets = 0;				// the first ones, glass; then (mrt-193) surfaces with a sharp mirror share
	std::vector<LampTarget> sunTargets;	// mrt-203: a sun's: the same, the bright highlights, and all the other small things; sunAim: of its paths at one (as aimShare)
	double sunAim = 0.0;
	std::vector<LampAim> things;		// (mrt-203, --lamp-learn) everything in the scene that is not large, whatever its surface: what the learner is told before it has seen anything
	LampAims aims[learn::KINDS];		// (mrt-203, --lamp-learn) where each kind's paths are sent, learned: then in the place of the lists
	int balls = 0;						// mrt-206: the last ones of targets: what the camera sees (LampReach::balls)
	std::vector<Light*> lights;
	std::vector<double> lightPower;		// area x mean radiance, running sum (after the emitters')
	double emitPower = 0.0, total = 0.0;	// a point on a lamp: density mean radiance / total
	double sends = 0.0;					// mrt-212: as total, of whatever kind of start sends the brightest paths (near_join.h askOf)
	std::vector<Light*> bare;			// mrt-203: the lights without a size, suns and points (lamp.h pointPdf)
	std::vector<double> bareUpTo;		// their chances among themselves, a running sum to 1; bareShare: of all the paths
	double bareShare = 0.0;
	std::vector<mrt::GlowGrid> gas;		// mrt-203: the glowing volumes (Scene::gasGrids), and the share of the paths that start in them
	double gasShare = 0.0;
	bool gasProxied = false;			// and there is a fire with a light_proxy too, whose light the lamp sends out
	double envShare = 0.0;				// mrt-202: of the paths that start from the environment map (total holds it: lampPath)
	mrt::mnee::D3 envC = {};			// the scene's bounding sphere, for those
	double envR = 0.0;
	bool allGlass = false;				// the solver's glass is all aimed at: it can skip shared light
	bool wax = false;					// mrt-173: lampWax() surfaces let them through
	bool gloss = false;					// mrt-176: they go on from glossy and waxy surfaces
	bool everywhere = false;			// mrt-180: towards everything; aimShare: of them at a target
	double aimShare = 1.0;
	bool behind = false;				// mrt-203: there is glass or a mirror share to see the fog and the volumes by: their hits are kept (merge.h)
	bool fogRays = false;				// mrt-212: they are collected in the fog and the volumes along the camera's rays, behind surfaces that let them be (surface.h fogTakes): kept too
	int each = 1;						// mrt-180: lamp paths a camera sample (lamp::EACH)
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
		return aimedPdf( y, w, cosL * 0.3183098861837907 );
	}
	// mrt-202: the same for a path from the environment map that comes to p from the direction w, of density pe on the map
	double weightEnv( const mrt::mnee::D3& p, const mrt::mnee::D3& w, double pe, double seen ) const {
		return mrt::lamp::ratio( paths(), envShare * pe, pdfAcross( p, w ), 1.0, seen );
	}
	double pdfAcross( const mrt::mnee::D3& p, const mrt::mnee::D3& w, bool sun = false ) const {
		if( aims[sun].on ) return aims[sun].across( p, w, envR );
		const std::vector<LampTarget>& at = sun ? sunTargets : targets;
		return mrt::lamp::acrossPdf( at.data(), (int)at.size(), sun ? sunAim : aimShare, envC, envR, p, w );
	}
	// mrt-203: from the glowing gas along the line that comes to p from the direction w (a unit vector): pA, the paths' density per
	//  unit area across the line (times their share), and pw, per steradian. That hangs on where on the line a path left,
	//  by the size of a target seen from there: it is read at the mean point, for every maker alike
	double gasLine( const mrt::mnee::D3& p, const mrt::mnee::D3& w, double& pw, double& mean ) const {
		const double a[3] = { p.x, p.y, p.z }, b[3] = { w.x, w.y, w.z };
		const double n = mrt::glow::lineDensity( gas.data(), (int)gas.size(), a, b, mean );
		pw = n > 0.0 ? gasPdf( p + w * mean, w * -1.0 ) : 0.0;
		return gasShare * n;
	}
	double gasPdf( const mrt::mnee::D3& y, const mrt::mnee::D3& w ) const {		// towards everything: evenly all round
		return aimedPdf( y, w, mrt::lamp::pointPdf( 0.0, -1.0 ) );
	}
	double aimedPdf( const mrt::mnee::D3& y, const mrt::mnee::D3& w, double base ) const {
		if( aims[learn::NEAR].on ) return aims[learn::NEAR].toward( y, w, base );
		return mrt::lamp::aimedPdf( targets.data(), (int)targets.size(), balls, aimShare, y, w, base );
	}
	// the density by which a path leaves y that is not aimed (from: as pdfW's; null: a surface)
	double freePdf( const mrt::mnee::D3& w, double cosL, Light* from ) const;
	// lamp::tilt, as Scene::lampPath cuts it; 1 but `lamp_paths_everywhere`
	double tilt( double over, double under ) const { return everywhere ? mrt::lamp::tilt( fabs( over ), fabs( under ), 1e-9 ) : 1.0; }
	// mrt-203: from: the light y is on (null: a surface): a spot's paths leave over its cone, a point's too; a sun's come
	//  along lines (y: any point of the line)
	double pdfW( const mrt::mnee::D3& y, const mrt::mnee::D3& w, double cosL, Light* from ) const;
	double weight( const mrt::mnee::D3& y, const mrt::mnee::D3& toGlass, double cosL, double pA, double seen, Light* from ) const {
		return mrt::lamp::ratio( paths(), pA, pdfW( y, toGlass, cosL, from ), cosL, seen );
	}
	// may a chain's last glass before the lamp (or, everywhere, any it is) start a lamp path?
	bool startsAt( surface_t* s ) const;
	double eyeFog = 0.0;				// mrt-212 (gpu/shared/eye_fog.h): how close to the eye a stretch in the fog takes one more point; 0: none does
	int spare = 0;						// mrt-207: 1 where a path may be joined at rough glass, which costs no bounce: it may have used all of them up before
	bool disperses = false;				// mrt-203: some of the glass they go through is dispersive
	bool frosted = false;				// mrt-207: lampFrosted() glass lets them through too (not with the 2007 cone)
	bool passes( surface_t* s ) const;	// glass that they go through
};

// mrt-180, `--lamp-check`: the light that all makers share, summed without its weights, by each of
//  them alone: estimates of one number, so a gap over the noise is a fault in a density or in
//  what one side takes for shared. [0]: the lamp lights a surface past the first (three makers),
//  [1]: by way of glass or a mirror (two), [2] (mrt-203): it lights a point of the fog or a volume, [3]: a light without
//  a size lights any of them (two: no bounce meets it; by way of glass the lamp paths alone, not counted), [4]: the
//  glowing gas does (three; without `aim_at_glow` two)
struct LampCheck {
	enum { KINDS = 5 };
	bool on = false;
	typedef std::atomic<double> Rgb[3];		// (mrt-201: by channel; in a spectral scene a fault in the lanes may leave their mean)
	Rgb bounce[KINDS], sample[KINDS], lamp[KINDS];
	Rgb merged[KINDS];		// mrt-212: the lamp paths' too, those merged at a surface or in the fog; by the camera's samples, as `bounce` (mray.cc adds them)
	LampCheck(){ for( int i = 0; i < KINDS; i++ ) for( int c = 0; c < 3; c++ ){ bounce[i][c] = 0.0;  sample[i][c] = 0.0;  lamp[i][c] = 0.0;  merged[i][c] = 0.0; } }
	static void add( Rgb& s, const gmVector3& v ){
		for( int c = 0; c < 3; c++ ){ double o = s[c].load( std::memory_order_relaxed );  while( !s[c].compare_exchange_weak( o, o + v[c], std::memory_order_relaxed ) ); }
	}
};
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
double spotShare( Light* l );		// mrt-203: a spot's part of the light its whole surface would send out
// where a point's light reaches the film: at most one pixel a wavelength
struct LampSeen { int n = 0;  double ux = 0, uy = 0;		// where it is without glare: the texture filter's
	bool own = true;		// mrt-211: that film point sends a ray along the join (lamp.h filmSeen); else none does, and no point of the lamp images goes this way
	double fx[optics::HERO_N], fy[optics::HERO_N];  gmVector3 c[optics::HERO_N];
	gmVector3 sum( void ) const { gmVector3 s;  for( int k = 0; k < n; k++ ) s += c[k];  return s; }
	// mrt-202: a spectral path's lanes see different film points: what each counts at this join. One is picked, as often as
	//  it has light; the ones that land in its pixel go with it, each over the chance that one of them was picked, and that is the one point here
	double eye[4] = { 1, 1, 1, 1 };
	void dim( const gmVector3& T ){ for( int k = 0; k < n; k++ ) c[k] = gmVector3( c[k][0] * T[0], c[k][1] * T[1], c[k][2] * T[2] ); } };

// smooth, clear glass that a lamp path goes through as the path tracer does. (mrt-206: moving or not. A lamp path has one
//  time in the shutter, and meets every surface where it is then, with the normal it has then)
bool lampGlass( surface_t* s );
// mrt-203: do they go through dispersive glass? Each at one wavelength, from its first such glass on (Scene::disperse).
//  buildLampPaths sets it for the picture: in a spectral scene with `--rainbow-lanes` (one of the path's own wavelengths), and not where the camera's own rays have wavelengths (a traced lens, diffraction)
extern bool lampDisperses;
extern bool glareSky;			// `--glare-sky`: the glare's lamps (mray.cc glareDirect) with the environment the camera sees, so with a sun in it.
// `--frost-merged`: lamp paths' hits are kept on wide rough glass too, for the camera's paths that see it through clear glass (merge.h). Without it
//  the camera's bounce alone finds what lamp paths bring there, in rare bright dots. lampFrostKept: is this such glass?
extern bool frostMerged;
bool lampFrostKept( surface_t* s, bool glossCone );
// mrt-207: that, or with a thin film on it or relief (bump, normal_map): glass that lamp paths go through and that the look goes on behind. lampGlass() alone
//  is what the lamp images' points go through and what the caustics solver shares (it takes neither)
bool lampThrough( surface_t* s );
// ... and glass made rough by `blur` (not with the 2007 cone), with relief as well (`--relief-glass`)
bool lampFrosted( surface_t* s, bool glossCone );
// ... and is it wide (surface.h looksPast)? Seen first and from outside, lamp paths are joined to the camera at it, one straight from
//  the lamp too: no light samples are taken there. Any other the camera passes, and the next surface looks: a narrow one, or one behind
//  clear glass (there the light straight from a lamp stays the camera's: noise, no light)
bool lampFrostWide( surface_t* s, bool glossCone );
// ... so of a chain that met a caster without manifold chains (photon.h photonFallbackCaster) the photon map keeps the light
//  only where lamp paths refuse one of those casters, or do not start from the lamp (Scene::lampDensity 0: a sun, a point).
//  Asked alike by the photons, which are kept then, and by the camera's bounces, whose light is dropped then
bool mapsOnly( surface_t* s, bool glossCone );
// mrt-211: a thin-walled sheet of glass (a closed window; with a film too) that a lamp path passes as the path tracer does.
//  Passed straight on it is no vertex on any side: every density stays, the way's length adds up, the light takes 1 - R.
//  Mirroring, it is one, as glass that mirrors (the caustics solver, which finds lamps mirrored in sheets, stays out)
//  With relief every maker reads R by the relief's normal (Scene::sheetNormal; material.h reliefPanes, off: they do not, and it is
//  none). Nor is one that Whitted shades
bool lampPane( surface_t* s );
const int LAMP_PANES = mrt::lamp::PANES;
// mrt-180: a sharp mirror a lamp path is reflected by as the path tracer's is
bool lampMirror( surface_t* s, bool glossCone );
// a lamp's light by ONE flat mirror (Scene::flatMirror) onto s is the exact chain's alone (Scene::mneeDirect) where s is plain and
//  wide for it (surface.h narrow() is 0): a chain finds it every time, a lamp path or a bounce by luck. Asked by the chain, the camera's
//  bounce, lamp paths and the looks at their hits: with other answers the light is counted twice or lost. No maps: the two sides filter them differently
bool lampChainAt( surface_t* s );
// mrt-193: a surface with a sharp mirror share: a body, matt, glossy or wax, under a mirror without gloss, which
//  path.cc's bounce takes with the chance mirrorPick() and counts as no bounce (its eyeMirror)
bool lampMirrorShare( surface_t* s );
// of what the camera sees in it, the part that lamp paths are joined or collected at: none of a bare narrow metal, of a mirror what
//  its narrow share leaves, all of any other (lamp_reach.cc)
double lampOwnPart( surface_t* s, bool shadingPhong );
// mrt-207: a mirror share made rough by `gloss` that lamp paths go on from and, where it is wide, are joined at (surface.h
//  RoughMirror, looksPast). Under relief with `--relief-mirror`, not with the 2007 cone
bool lampRough( surface_t* s, bool glossCone );
bool lampHair( surface_t* s );		// mrt-206: a hair where they join the camera and go on (gpu/shared/strand.h)
// a sharp mirror share under relief (bump, normal_map; `--relief-mirror`): lamp paths go by it too, about the relief's normal at the
//  point itself, as a camera path reads it after a matt bounce. lampMirror() is the exact chain's question, and that solves none of these
bool lampReliefMirror( surface_t* s );
// where the camera's walk through wax or skin comes out, are the lamp paths' hits collected (path.cc walkLook)? Under relief too: the walk's
//  exit does not read the texture, so it has the smooth normal there, and by that the look gives a hit the lamp::tilt it was kept without
bool lampWalkLook( surface_t* s );
// path.cc: how many light samples a rough mirror share takes of an area light, where the body would take n
int roughLightSamples( int n );
// mrt-203: its highlight, seen head-on, is brighter than white matt: GGX's F0 D / 4 = F0 / (4 pi alpha^2) of 1 / pi or more. It
//  throws a sun's light about as a mirror share does, so a sun's lamp paths are aimed at it too, as a kind of its own
//  (Scene::buildLampPaths). By surface.h's look, its maps read at their mean
bool lampBrightShare( surface_t* s, bool shadingPhong );
// mrt-201: a surface that lamp paths end at, sharing nothing, in a spectral scene with `--lamp-lanes off`
bool lampSpectralEnd( material* m );
// ... and one whose body counts as not black, whatever wavelengths a path has left (mrt-202)
bool lampAnyBody( material* m );
// how often a lamp path in a spectral scene went on from a metal or layers, from wax or skin, was at a dye that gave out light for it, or scattered in fog or a volume
//  (printed at the end: a proof shows by it that the code was used)
struct LampLaneCounts { std::atomic<uint64_t> layer{ 0 }, body{ 0 }, dye{ 0 }, fog{ 0 }, rainbow{ 0 }; };		// (rainbow: went through dispersive glass, at one of its wavelengths)
extern LampLaneCounts lampLaneCounts;
extern bool lampLanes;		// mrt-202, `--lamp-lanes`: in a spectral scene they go on from metals, layers, wax, skin and dyes, and in fog and volumes; and the near join is made. It goes when that is proven
// ... by which the lamp images' points go too (lamp_image.h): the chance of the share is the material's own, the
//  same for the camera and a point. Where it has relief or maps, only by material.h reliefPoints: a point reads them
//  over its pixel then, by the camera ray's own differentials (texfilter.h), or the two would not share one light
bool lampImageMirror( surface_t* s );
// has it any texture or map, whose colour, relief or roughness is another at every point?
bool lampMapped( material* m );
// ... and by a rough one, where it is too narrow for lamp paths to be joined at (surface.h looksPast): nobody but the camera's bounce
//  and the points can find a lamp behind glass by it. (One that a metal's or a coat's lobe mirrors has lamp paths joined there)
bool lampImageLobe( surface_t* s, bool glossCone );
// ... and by a metal, a coat, a plastic's top or a highlight, if a lobe of it is narrow seen straight on (looksPast; which directions: gpu/shared/surface.h
//  passes()). A colour texture is allowed always, which the weights do not read; relief and maps of roughness and strength as above
bool lampImageBody( surface_t* s, bool shadingPhong );
// mrt-202: the points of lamp_thin.h go through it: a sheet, or clear glass, with a film or without (lamp_thin.cc)
bool lampThinGoes( surface_t* s );
extern bool imageLanes;			// mrt-202, `--image-lanes`: the points of lamp images in spectral scenes too. It goes when that is proven
gmVector3 lampRadianceAt( Light* l, double lambda );		// lampRadianceOf, of a lamp with a surface, in a spectral scene
extern bool filmLanes;			// mrt-202, `--film-lanes`: the card has a film over a metal at each wavelength's own index, as path.cc filmK. It goes when that is proven
extern bool clothDye;			// ... `--cloth-dye`: thin cloth keeps its dye (material.cc), on the processor and the card
// mrt-212, off until each is proven: `--fog-rays`: behind a highlight the fog and the volumes collect lamp paths along whole rays too; `--near-all`: the camera's
//  first point is joined to lit places of every surface, not of matt ones alone; `--near-mirror`: and by a rough mirror share
//  there; `--eye-fog`: gpu/shared/eye_fog.h
extern bool fogRays, nearAll, nearMirror, eyeFog;
extern bool secondLook;			// `--second-look`: merge.h
extern bool diffractLanes;		// ... `--diffract-lanes`: with spectra and diffraction, as behind a traced lens
extern bool lensLanes;			// ... `--lens-lanes`: with spectra behind a traced lens, each wavelength at the film point it lands at (LampSeen::eye)
extern bool glareLanes;			// ... `--glare-lanes`: lamp paths with spectra where the camera has glare or bloom, whose pattern is the same at every wavelength
extern bool rainbowLanes;		// mrt-202, `--rainbow-lanes`: in a spectral scene lamp paths and lamp images go through dispersive glass. It goes when that is proven
extern bool lampThinMoves;		// mrt-202, `--thin-moves`: ... behind a lens of some width and with motion too. It goes when that is proven
// lamp_image.cc: where on the film a surface that `shows` may be seen, by pixel (bit j: at time ( j + 0.5 ) / times); and the film point that sees along
//  v from the point o of a pinhole's or a thin lens, false: v leads back
std::vector<uint16_t> filmCover( std::list<surface_t*>& surfaces, const std::function<bool( surface_t* )>& shows, const LampCam& cam, double focus,
	const CamMotion& motion, int times, const std::function<void( const std::function<void()>& )>& byAll );
bool lampFilmOf( const LampCam& c, const gmVector3& o, const gmVector3& dir, double& fx, double& fy, double* seen = nullptr );
// the chance of the mirror share by the plain colour, no texture's (what the weights of the camera and the points read), and the chance that a point
//  takes that share where it could go on by a narrow lobe too
//  (body: it can go on by the lobe too: then a share of the picks is always the lobe's, also where black leaves the mirror share alone)
double lampPlainPick( material* m, bool linear, bool body );
double lampPointPick( material* m, bool mirror, bool body );
// path.cc's chance of the mirror share (pMirror); aR, aD: the mean of the mirror's reflectance and of the body's albedo
const double MIRROR_MOST = 0.95;
inline double mirrorPick( double aR, double aD ){
	return aR <= 0.0 ? 0.0 : aD <= 0.0 ? 1.0 : std::min( MIRROR_MOST, std::max( 0.05, aR / ( aR + aD ) ) );
}
// mrt-173: wax of one colour (`subsurface_method random_walk`) that a lamp path walks through
bool lampWax( surface_t* s );
// the true face normal at a hit, turned to the side of n, the (perhaps interpolated)
//  normal; at the hit's time, if it moves. False: not handled (nothing now)
bool lampFace( surface_t* s, hit_t& hit, const gmVector3& n, gmVector3& face );
// mrt-193: the true face under glass's normal n (lamp::glassWay), outward; bare: the
//  surface's own normal there before any bump (where the hit blends none). False: it is n itself
bool glassFace( hit_t& hit, const gmVector3& n, const gmVector3& bare, gmVector3& face );

#endif
