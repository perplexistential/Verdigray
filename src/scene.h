// *************************************************************************
//    file: scene.h
//  author: Alex Morais
// purpose: Scene class to store all objects in the scene and lights
// created: 1-24-2007
// *************************************************************************

#ifndef SCENE_H
#define SCENE_H

#include <iostream>
#include <list>
#include <string>
#include <vector>
#include <gm.h>
#include "lamp_paths.h"
#include "merge.h"
#include "lamp_image.h"
#include "lamp_thin.h"
#include "surfaces.h"
#include "accel.h"
#include "bloom.h"
#include "volume.h"
#include "gpu/shared/glow_grid.h"
#include "spectral.h"
#include "acoustics.h"
#include "guiding.h"
#include <memory>
#include <algorithm>
#include <functional>
#include <cstdint>

using namespace std;

struct Photon;
class CausticMap;
class EnvMap;

#define DIR_LIGHT 2
#define POS_LIGHT 1

// A light: `position` (point) or `direction` (directional). A positional
// light can be given a size, which makes its shadows soft:
//   radius R           a sphere of radius R around position
//   size W H           a W x H rectangle centred on position,
//   normal x y z       ... facing along normal (default 0 -1 0: facing down)
//   shadow_samples N   shadow rays per shading point, rounded to an n x n
//                      grid (default 16 when the light has a size, else 1)
// Shadow rays go to jittered points on the light (per-thread RNG, so --seed
// fixes them); the fraction that reach it scales the diffuse and specular.
// Without a size a light is the original point light, bit for bit.
//
// A light with a size is traced geometry (mrt-86): a real sphere or a one-sided
// Lambertian rectangle (opaque from both sides, emitting on its `normal` side)
// with a fixed radiance, so camera, mirror, glass and bounce rays see it, it
// casts shadows of its own, and its direct light falls off as 1 / d^2. As
// pbrt-v4's DiffuseAreaLight on a Sphere or bilinear patch, sampled by
// next-event estimation and combined with BSDF sampling by MIS (Veach 1997;
// Mitsuba 3's `area` emitter on a shape is the same idea).
//
// How strong a light is, in the path tracer (mrt-164): a real lamp has a power of its
// own, and its light weakens with the square of the distance, a point's too.
//   power P            the watts of light it gives off (1 unit of length = 1 metre),
//                      times `color` per channel. A spot's P is what leaves through its
//                      cone, a rectangle's what leaves its front
//   falloff D          the same said another way: a white surface facing the light D
//                      away gets the colour C
// So a point light has the intensity P C / 4 pi, a sphere the radiance P C / (4 pi^2 r^2),
// a rectangle P C / (pi w h), as in Blender's Cycles (scene/light.cpp) and as pbrt-v4's
// `power` divides (lights.cpp: 4 pi, pi x area, the spot's cone; pbrt also evens out the
// colour first). In the code: Le = pi C refD2 / A (A = w h, or pi r^2 for a sphere),
// intensity = pi C refD2, with refD2 = D^2 or set from P (Light::refFromPower).
// A light with neither line is an error there (Scene::prepareLights prints the line
// that keeps its old look). The Whitted renderer ignores `power`: its lights are the
// original ones, with no falloff, and a sized one's Dref is `falloff D` or else its
// distance to the view's `coi`.
//   geometry off       the old sampled-only light, bit for bit: invisible to
//                      camera rays, no shadows of its own, the same light at
//                      every distance (Le = pi C / Omega(p) per receiver)
class Light{
	public:
		Light( );
		~Light();
		//void setVector( gmVector3 vec );
		gmVector3 getVector( void );
		void setColor( gmVector3 col );
		gmVector3 getColor( void );
		int getIdentity( void ){ return identity; }

		// does this light have a size (soft shadows)?
		bool isArea( void ){ return identity == POS_LIGHT && shape != POINT; }
		// is it traced geometry (mrt-86; set by prepare(), after the view is read)?
		bool isTraced( void ){ return traced; }
		bool forFire = false;		// a `geometry off` lamp whose centre lies in a fire with a light_proxy: it stands for that fire (Scene::markFireLamps)
		bool stops( void ){ return !traced && !material::lampsPass; }		// does a bounce end at this `geometry off` light? (material.h)
		bool isRect( void ){ return shape == RECT; }
		// a lamp with a size that is brighter from nearby (traced, or `falloff D`): the fog draws points for it
		//  (fog_lamp.h). A point light fades too, but has no draw of its own there. And the ball around getVector() that holds it
		bool fades( void ){ return isArea() && ( traced || falloffDist > 0.0 ); }
		double reach( void ){ return shape == RECT ? 0.5 * sqrt( width * width + height * height ) : radius; }
		// is q on the traced shape, within tol? (a shadow ray's end on its own light)
		bool holds( const gmVector3& q, double tol ){
			if( shape == RECT ){
				gmVector3 w = q - position;
				return fabs( dot( w, normal ) ) <= tol && fabs( dot( w, rectU ) ) <= 0.5 * width + tol
					&& fabs( dot( w, rectV ) ) <= 0.5 * height + tol;
			}
			return fabs( ( q - position ).length() - radius ) <= tol;
		}
		// a uniform point on the whole traced shape (photon emission): its normal
		//  (the emitting side) and the shape's area (1 / the density)
		gmVector3 surfacePoint( double u, double v, gmVector3& n, double& area );
		// decides isTraced() and refD2 (see the top). coi, the view's centre of interest,
		//  counts in the Whitted renderer only. Path tracing (path): false if the light
		//  has no strength; oldPower is then the `power` that keeps the light it used to
		//  give at the coi
		bool prepare( const gmVector3& coi, bool path, double& oldPower );
		// refD2 per watt (see the top)
		double refFromPower( void );
		// path tracing: what a point light's light has faded to dist away: a surface
		//  facing it gets the irradiance pi C fade( dist )
		double fade( double dist ){ return refD2 / ( dist * dist ); }
		// a light without a size, as its light over pi C: a point's intensity (caustics, photons, lamp paths), or a
		//  sun's irradiance, which does not fade
		double strength( void ){ return identity == DIR_LIGHT ? 1.0 : refD2; }
		int inputLine( void ){ return line; }
		// a traced light hit by o + t d (d unit) in (t0, t1): t and whether the
		//  emitting side faces o (a rectangle's back and a sphere seen from inside
		//  are black)
		bool intersect( const gmVector3& o, const gmVector3& d, double t0, double t1,
				double& t, bool& front );
		// the share of getColor() a receiver at p gets per unit of light sample
		//  (wi, dist, its pdf): 1 for an untraced light (no falloff); Le / (pi pdf C)
		//  for a traced one. Scales the non-radiometric terms (Phong highlight,
		//  subsurface) so they fall off with the light
		double colorScale( const gmVector3& p, const gmVector3& wi, double dist ){
			if( !traced ) return 1.0;
			double pl = pdfToward( p, wi, dist );
			return pl > 0.0 ? 1.0 / ( solidAngle( p ) * pl ) : 0.0;
		}
		// shadow rays per shading point (an n x n grid, n = gridN())
		int gridN( void ){ return grid; }
		// the k-th of gridN()^2 stratified points on the light, seen from p
		gmVector3 samplePoint( const gmVector3& p, int k );
		// the point at (u, v) in [0,1)^2 on the light, seen from p
		gmVector3 pointAt( const gmVector3& p, double u, double v );

		// for metal shading's MIS (metal.cc): the sampled shape's area,
		//  facing, direction pdf, ray hit and solid angle as seen from p
		double sampleArea( void );
		gmVector3 sampleNormal( const gmVector3& p );
		double pdfToward( const gmVector3& p, const gmVector3& wi, double dist );
		// mrt-203: a light sample's density in the lamp paths' weights: pdfToward, or, for a light without a size, what
		//  stands for its certainty (gpu/shared/lamp.h pointPdf). far: a sun: its light comes from beyond everything
		double samplePdf( const gmVector3& p, const gmVector3& wi, double dist ){
			return isArea() ? pdfToward( p, wi, dist ) : far() ? 1.0 : dist * dist; }
		bool far( void ){ return identity == DIR_LIGHT; }
		bool hitBy( const gmVector3& p, const gmVector3& wi, double& t );
		double solidAngle( const gmVector3& p );
		// mrt-206, lamp paths from a `geometry off` lamp. Seen from p it is its rectangle, or a disc about its centre that faces p, of
		//  the radiance pi C / solidAngle( p ). Every line from p outside its ball to that disc goes through the ball: the paths leave
		//  the ball as a traced lamp's do, with the radiance of nominalAngle(), and what they meet first has it put right by
		//  seenFrom( p ) (Scene::standInLit). (No path comes to a point inside the ball: the camera's makers have it alone.)
		//  lampLeaves: where the path that comes to p from the direction wi left it, and the normal there; 0: none does
		bool standsIn( void ){ return isArea() && !traced && material::lampStandIns; }
		double nominalAngle( void ){ return sampleArea() / refD2; }
		double seenFrom( const gmVector3& p ){ return nominalAngle() / solidAngle( p ); }
		void lampLeaves( const gmVector3& p, const gmVector3& wi, gmVector3& y, gmVector3& ny );

		// path tracing: a rectangle light emits on its `normal` side only (a
		//  ceiling lamp does not light the ceiling); Whitted's are two-sided.
		//  A traced sphere lights only what is outside it
		bool emitsToward( const gmVector3& p ){
			if( shape == RECT ) return dot( normal, p - position ) > 0.0;
			if( traced ){
				gmVector3 w = p - position;
				return dot( w, w ) > radius * radius;
			}
			return true;
		}

		// a spotlight (`spot_angle`, path tracing only): the share of the light
		//  that leaves toward p, 1 inside the cone, fading to 0 at its edge over
		//  `spot_falloff` degrees; 1 everywhere for a light that is not a spot
		double spot( const gmVector3& p ){
			if( !isSpot ) return 1.0;
			gmVector3 v = p - position;
			double len = v.length();
			if( len <= 0.0 ) return 1.0;
			double c = dot( v, spotDir ) / len;
			if( c >= spotCosInner ) return 1.0;
			if( c <= spotCosOuter ) return 0.0;
			double x = ( c - spotCosOuter ) / ( spotCosInner - spotCosOuter );
			return x * x * ( 3.0 - 2.0 * x );
		}
		bool getIsSpot( void ){ return isSpot; }
		// the spot's share along direction d (any length) from the light, and its cone
		//  (photon.cc samples it, mrt-96)
		double spotToward( const gmVector3& d ){ return spot( position + d ); }
		gmVector3 getSpotDir( void ){ return spotDir; }
		double getSpotCosOuter( void ){ return spotCosOuter; }

		// `spectrum NAME [K]` (spectral.h): a lamp with a real spectrum. getColor()
		//  is then `color` x the spectrum's RGB (what Whitted, photons and metal.cc
		//  use); path mode reads getBase() x the spectrum at its wavelength
		const spectral::Curve* getSpectrum( void ){ return spd.get(); }
		gmVector3 getBase( void ){ return base; }

		void read( std::istream& ins );
		const char* end_tag( void ){ return "end_light"; }

		// mray --gpu copies the scene from here (gpu/gpu_host.cc); reads only
		friend class GpuSceneBuilder;

	protected:
		enum Shape { POINT, SPHERE, RECT };

		gmVector3 position;
		gmVector3 direction;
		gmVector3 color;
		gmVector3 base;					// `color` before the spectrum's RGB
		std::shared_ptr<spectral::Curve> spd;	// NULL: an RGB light
		double falloffDist = 0.0;		// `falloff D` (metal.cc solidAngle); 0 = none
		double power = -1.0;			// `power P`, watts; < 0 = none
		int line = 0;					// where it is in the scene file

		int identity = 0;

		Shape shape = POINT;
		double radius = 0.0;			// SPHERE
		double width = 0.0, height = 0.0;	// RECT
		gmVector3 normal = gmVector3( 0, -1, 0 );
		gmVector3 rectU, rectV;			// RECT edge directions (unit)
		int grid = 1;
		// spot (path.cc): cone axis, cos of the outer edge and of where the fade starts
		bool isSpot = false;
		gmVector3 spotDir = gmVector3( 0, -1, 0 );
		double spotCosOuter = -1.0, spotCosInner = -1.0;
		// traced geometry (mrt-86): `geometry on|off` (-1: not given = on), the
		//  result of prepare(), and its strength (see the top)
		int geometryOpt = -1;
		bool traced = false;
		double refD2 = 1.0;
};

typedef list<surface_t*> surfaceList;

// How the image is made (path.cc, tonemap.h). Set by scene/frame tokens
//   integrator whitted|path   max_bounces N   clamp_indirect X
//   spectral_lanes 1|4   (path, spectral scenes; mrt-102) wavelengths per path:
//     4 (default) hero-wavelength sampling (Wilkie et al. 2014), 1 one per path
//   tonemap none|aces|agx   exposure EV
//   fog density D   fog_color R G B   fog_g G   (path only; path.cc)
//   caustics traced|photons   (path only) traced (the default): caustics through
//     glass, liquid and mirrors found by manifold next-event estimation (path.cc,
//     gpu/shared/mnee.h); photons: the caustic photon map instead, with
//   caustic_photons N   caustic_radius R   caustic_k K   (path only; photon.cc)
//   environment FILE.hdr|off   environment_rotate DEG   environment_intensity S
//   environment_visible on|off   (path only; env.h)
//   bloom S|eye   glare S   (mrt-92: traced in the camera, either integrator;
//     bloom.h). bloom_image on / glare_image on: the image-space post-process
//     instead, with bloom_radius R   bloom_threshold T   glare_streaks N
//   light_sampling on|off   (path only) off: traced lights are not sampled by
//     next-event estimation, only found by BSDF bounces (a brute-force
//     reference for checking the MIS estimator; slow and noisy). Compare on
//     materials without a Phong highlight (`specular 0`) or subsurface: those
//     terms exist only as light samples, so brute force has none of them
//   lamp_paths on|off   (path only; mrt-160, lamp_paths.h) on (the default): light from
//     a lamp through glass is also traced from the lamp, where the scene has both
//   lamp_lens on|off   (mrt-171) on (the default): with a thin or traced lens too;
//     off: no lamp paths in a view with a lens
//   lens_lamps on|off   (path only; mrt-181, gpu/shared/lens_lamps.h) on (the default): with a
//     thin or traced lens, a lamp seen through it, sharp or blurred, is also joined to its
//     pixels from the lamp; off: only the camera rays that happen to hit it show it
//   (mrt-193: lamp paths always walk through `subsurface` wax of one colour, go on from glossy and waxy
//     surfaces, and leave the lamp towards everything, with or without glass, and off sharp mirrors:
//     `wax_lamp_paths`, `gloss_lamp_paths` and `lamp_paths_everywhere` are gone; `on` is taken, `off` warned of)
//   glow_along_ray on|off   (path only; mrt-187, volume.h) on (the default, mrt-206): every ray through
//     a glowing volume adds up its light; off: found where a ray happens to stop in the gas
//   aim_at_glow on|off   (path only; mrt-167, gpu/shared/glow_grid.h) off (the default): surfaces lit
//     by a glowing volume find it by chance; on: they send rays at it. Needs glow_along_ray on
//   lamp_wavelengths on|off   (path only, scenes with spectra; mrt-185, spectral.h LampDraw) off (the
//     default): a path's wavelengths are drawn from the eye's curves; on: from those times what the
//     scene's lamps send, so that a sodium lamp's lines are always met
//   lamp_images on|off   (path only; mrt-182, lamp_image.h) on (the default): a lamp seen through
//     glass alone (a spot, a glowing surface or the environment too) is found on purpose, by film
//     points of its own in every pixel that shows glass, where lamp_paths are on; off: the camera's paths find it by chance
//   even_light_samples on|off   (mrt-184, sampler.h stratified2D) on: `shadow_samples` that are no power of two
//     (9, 25) leave no strip of the light out; off (the default): each pixel misses the same strips for good
//   gloss_light_samples on|off   (path only; mrt-184) on (the default, mrt-206): a rough mirror
//     (`gloss`) takes light samples as a metal of its roughness does, weighted against its own bounce, so a lamp in the
//     edge of its blur is not left to rare hits, and one without a size shows in it; off: neither
//   glare_wavelengths on|off   (with diffraction or traced `glare`; mrt-186, camera_optics.h psfPixelDensity)
//     off (the default); on: a camera ray's four wavelengths share it by the pattern averaged over
//     the pixel, so nearly all rays carry all four, where most carried one: less coloured noise
//   glare_lamp_paths on|off   (path only; mrt-189, gpu/shared/lamp_glare.h) on (the default, mrt-206): with traced
//     `bloom`, `glare` or `diffraction` they are spread by the same patterns as the camera's rays; off: no lamp paths there
//   glare_aimed on|off   (path only, with traced `bloom`; mrt-186, glare_aim.h) on (the default, mrt-206):
//     the camera rays the optics scatter are aimed at the bright places, found by a first pass, and
//     weighted against the scatter pattern's own draw, so those are not left to rare hits
//   guiding on|off   guiding_train T   (path only, CPU; mrt-118, guiding.h) on: path
//     guiding (Mueller et al. 2017's SD-tree): T training samples per pixel (default
//     a quarter of the frame's, at least 3) in passes of 1, 2, 4, ... learn where the
//     light comes from; the frame's own bounces then aim there half the time
//   guiding_spatial C   a spatial leaf splits after C sqrt(2^k) samples in pass k (0,
//     the default: the paper's 12000)
// and overridden by mray's --integrator / --max-bounces / --clamp-indirect / --spectral-lanes /
// --tonemap / --exposure / --bloom... / --glare... / --caustics
enum Integrator { INTEGRATOR_WHITTED = 0, INTEGRATOR_PATH = 1 };
// mrt-102: hero-wavelength sampling (Wilkie et al. 2014). A spectral path carries n
//  wavelengths (lam[0] the hero), each with its RGB throughput beta[k]; its radiance is
//  sum_k cw[k] x beta[k] x L(lam[k]) until an event whose pdf depends on the wavelength
//  ends the others (pbrt-v4 TerminateSecondary), after which the hero alone counts, x 1
struct PathLanes {
	enum { N = 4 };
	int n = 1;
	double lam[N] = { 0, 0, 0, 0 };
	gmVector3 beta[N];
	double cw[N] = { 1, 1, 1, 1 };
	int hero0 = 0;			// mrt-202: lam[k] is the pass's wavelength number ( hero0 + k ) % spectralLanes()
	double lone = 1.0;		// (mrt-202) what the hero alone counts instead of 1: lamp_draw.h loneLane
};
enum ToneMap { TONEMAP_NONE = 0, TONEMAP_ACES = 1, TONEMAP_AGX = 2 };
enum CausticsMode { CAUSTICS_TRACED = 0, CAUSTICS_PHOTONS = 1 };
struct RenderSettings {
	Integrator integrator = INTEGRATOR_PATH;		// default; `integrator whitted`: the original renderer
	int        maxBounces = -1;					// path: diffuse/glossy bounces; -1: no limit, the roulette ends paths
	// without max_bounces, a guard against an endless loop and not a setting. The roulette
	//  ends at least 5% of the paths at every vertex after the third, at glass and mirrors
	//  from the 512th on (gpu/shared/glass_split.h: ROUND), so none gets here; with
	//  `--long-lives on` a few do in very white hair, rooms and fog (ends, there);
	//  a guided bounce's (path.cc adrrs) may let all go on, so with `guiding on` some can.
	//  What the guard cuts is counted and reported (Scene::pathReport)
	static constexpr int PATH_SAFETY = 2048;		// (no higher: gpu/shared/fog_lamp.h DEPTH_T, types.h MERGE_V)
	int bounceLimit( void ) const { return maxBounces < 0 ? PATH_SAFETY : maxBounces; }
	int vertexLimit( void ) const { return maxBounces < 0 ? PATH_SAFETY : std::min( maxBounces + 8, PATH_SAFETY ); }
	ToneMap    tonemap = TONEMAP_NONE;			// default: clamp, no sRGB step (as before)
	double     exposure = 0.0;					// EV: the image is scaled by 2^EV
	double     clampIndirect = 0.0;				// path: cap on light found after the first hit (0 = none; a cap removes light)
	int        spectralLanes = 4;				// path, spectral scenes: wavelengths per path (1 or 4)
	bool       lampWavelengths = false;			// ... drawn from the lamps' spectra (mrt-185)
	// path: a homogeneous fog filling the scene's bounding box (path.cc)
	double     fogDensity = 0.0;				// extinction sigma_t per scene unit (0 = no fog)
	gmVector3  fogColor = gmVector3( 1, 1, 1 );	// single-scattering albedo sigma_s / sigma_t
	double     fogG = 0.0;						// Henyey-Greenstein anisotropy (-1, 1); 0 = isotropic
	// path: a caustic photon map (photon.cc): photons emitted (0 = off), the
	//  largest search radius (0 = 5% of the glass's bounding radius), photons per estimate
	long       causticPhotons = 0;
	double     causticRadius = 0.0;
	int        causticK = 64;
	// path: CAUSTICS_TRACED (MNEE, the default) or CAUSTICS_PHOTONS (the map above,
	//  as before mrt-100; no MNEE)
	int        causticsMode = 0;
	// path: an HDR environment map lighting the scene (env.h); "" = none (the
	//  background colours, as before)
	std::string envPath;
	double     envRotate = 0.0;					// degrees about +y
	double     envIntensity = 1.0;
	bool       envVisible = true;				// camera rays see it (else: background)
	// bloom and glare: traced in the camera, or (bloom_image / glare_image) on the
	//  finished image, before the tone map (bloom.h)
	BloomSettings post;
	// texture filtering over each pixel's footprint (texfilter.h); off = point
	//  samples, the renderer as it was
	bool       textureFilter = true;
	// `gloss_cone on`: `gloss` and `blur` jitter the ray in the 2007 square cone,
	//  as before mrt-95; off (default): a rough GGX surface (microfacet.h)
	bool       glossCone = false;
	// `layers weighted`: clearcoat, plastic and sheen are the albedo-weighted sum of
	//  principled.h, as before mrt-97; traced (default): the coat is a layer the
	//  light refracts into and bounces under (gpu/shared/layered_walk.h)
	bool       layersWeighted = false;
	// `shading phong`: a Phong material's `specular` is the Phong highlight, as
	//  before mrt-97; ggx (default): a GGX lobe of alpha sqrt(2 / (n + 2))
	bool       shadingPhong = false;
	// path: next-event estimation of the traced lights (off: brute force, see above)
	bool       lightSampling = true;
	// path: trace paths from the lamps through glass too (mrt-160, lamp_paths.h)
	bool       lampPaths = true;
	// ... and join them to a camera with a lens (mrt-171); off: no lamp paths with a lens
	bool       lampLens = true;
	bool       glareLampPaths = true;	// ... and with traced `bloom`, `glare`, `diffraction` (mrt-189, gpu/shared/lamp_glare.h)
	int        lampPathsEach = 0;			// --lamp-paths-each: lamp paths a camera sample; 0: lamp::EACH (12 aimed at glass and mirror shares both, mrt-193)
	// path: a glowing volume's light added up along the ray (mrt-187, Scene::volumeGlow)
	bool       glowAlongRay = true;
	// path: ... and looked for on purpose from every surface (mrt-167, Scene::glowToward)
	bool       aimAtGlow = false;
	// path: join the lamps the camera sees through its lens to their pixels (mrt-181, gpu/shared/lens_lamps.h)
	bool       lensLamps = true;
	// path: light samples for rough mirrors, `gloss` (mrt-184, path.cc roughMirror)
	bool       glossLightSamples = true;
	bool       glareWavelengths = false;	// a camera ray's wavelengths compared by the pixel's averaged pattern (mrt-186)
	bool       glareAimed = true;	// the veiling glare's rays aimed at the bright places (mrt-186, glare_aim.h)
	bool       evenLightSamples = false;	// a light's samples leave no strip of it out (sampler.h stratified2D, mrt-184)
	// path: film points of their own for the lamps seen through glass alone (mrt-182, lamp_image.h)
	bool       lampImages = true;
	// path guiding (mrt-118, guiding.h); off by default. guidingTrain: training samples
	//  per pixel (0: a quarter of the frame's, at least 3)
	bool       guiding = false;
	int        guidingTrain = 0;
	// the S-tree's split constant C (0: the paper's 12000, guiding::SPATIAL_C)
	double     guidingSpatial = 0.0;
	// `relief bump`: a procedural texture's `bump` only tilts the shading normal, as
	//  before mrt-98; displace (default): the surface is tessellated and moved by the
	//  bump's height field at load, so silhouettes and shadows show it (displace.h)
	bool       reliefBump = false;
};

// Reads one of the RenderSettings tokens (cmd already read) and its argument;
// false if cmd is not one of them. Shared by the scene block and the frame.
bool readRenderSetting( const std::string& cmd, std::istream& ins, RenderSettings& rs );

// One emissive triangle (or sphere) for sampling emitters directly (path.cc). A sphere that
//  moves in the shutter (moves) is held as it is at t = 0, and stands after all that do not
struct Emitter {
	surface_t* surface;
	bool       sphere;
	gmVector3  a, b, c;		// triangle corners; sphere: a = centre, b[0] = radius
	double     area;
	gmVector3  emission;
	bool       moves = false;
};
typedef list<Light*> lightList;

// mrt-203: Beer's law in solid glass (`refract_extinct`, `absorption`). One rule for every maker of a path, or they do not make
//  the same light: each stretch of it is dimmed once, over its length, by the glass it lies in, whatever it ends on. A
//  stretch that ends at a glass's face from inside is that glass's, by the face; every other one is the innermost glass's of
//  this list: those the path has gone into and not left. In at a refraction, out at one; a reflection, a matt bounce, a sheet
//  and a scattering change nothing. (Two glasses that overlap: in their common part the face's glass counts, so it hangs
//  on the way it is crossed.) No weight and no density holds any of it. Empty unless Scene::beerOn
struct GlassList {
	enum { MOST = 6 };			// (one more: the outermost is forgotten)
	surface_t* in[MOST] = {};
	int n = 0;
	surface_t* top( void ) const { return n ? in[n - 1] : nullptr; }
	void enter( surface_t* s ){
		if( n == MOST ){ for( int i = 1; i < n; i++ ) in[i - 1] = in[i];  n--; }
		in[n++] = s;
	}
	void leave( surface_t* s ){
		for( int i = n - 1; i >= 0; i-- ) if( in[i] == s ){
			for( n--; i < n; i++ ) in[i] = in[i + 1];
			return;
		}
	}
};
// glass with an inside
inline bool solidGlass( material* m ){ return m->isDielectric() && m->getRefractIndex() > 0.0 && !m->isThinWalled(); }
// ... that takes light on the way through. mrt-212: near_join.h's joins ask for this and not for any glass: a list made at a point
//  (Scene::glassAround) is empty where only clear glass stands around it, one kept along a path is not
inline bool tintedGlass( material* m ){
	const gmVector3 e = m->getRefractExtinction();
	return e[0] != 0.0 || e[1] != 0.0 || e[2] != 0.0 || m->getAbsorption();
}
inline bool inTinted( const GlassList& in ){
	for( int i = 0; i < in.n; i++ ) if( tintedGlass( in.in[i]->getMaterial() ) ) return true;
	return false;
}

class Scene{
	public:
		Scene();
		~Scene();
		// frees the surfaces, lights, caustic map and environment (mray --sequence,
		//  between frames)
		void freeContents( void );
		// the surfaces (with the relief's sources) out of the scene, or into it: mray
		//  --sequence keeps them while the next picture has the same ones
		void swapSurfaces( std::list<surface_t*>& surfaces, std::vector<surface_t*>& replaced ){
			surfacesInScene.swap( surfaces );
			replacedSurfaces.swap( replaced );
		}
		// --sequence: the last picture's surfaces one by one, for read() and applyRelief() (surface_pool.h); or NULL
		class SurfacePool* pool = NULL;
		// relief (displace.h): bumped surfaces become displaced triangles, unless
		//  `relief bump`; called once the frame is read, before the lights and accel
		void applyRelief( void );

		// ray parser function
		void read( std::istream& ins );
		//friend std::ostream& operator << ( std::ostream& os, const view_t& );
		const char* begin_tag() { return "begin_scene"; }
		const char* end_tag()   { return "end_scene"; }
		gmVector3 getBGColor( void ){ return currentBG; }
		//gmVector3 getBGColor1( void ){ return background1; }
		//gmVector3 getBGColor2( void ){ return background2; }
		void calcNextBGColor( int y, int numYPixels );
		bool getHasTwoColors( void ){ return hasTwoBGColors; }

		// the nearest surface 'ray' hits in [t0,t1] (NULL if none), through
		//  the accelerator set with setAccel() (see accel.h)
		surface_t* checkIntersections(ray_t& ray, double t0, double t1, 
				hit_t& hit, double time){
			learn::rays++;
			return accel->closest(ray, t0, t1, hit, time);
		}

		// the nearest hit on 'only' alone (Accel::closestOn)
		surface_t* checkIntersectionsOn(surface_t* only, ray_t& ray, double t0,
				double t1, hit_t& hit, double time){
			return accel->closestOn(only, ray, t0, t1, hit, time);
		}

		// true if anything blocks 'ray' in [t0,t1] (shadow rays)
		bool occluded(ray_t& ray, double t0, double t1, double time){
			learn::rays++;
			if( accel->occluded(ray, t0, t1, time) ) return true;
			return !tracedLights.empty() && lightBlocks( ray, t0, t1 );
		}

		// traced lights (Light::isTraced; mrt-86), set by prepareLights() once the
		//  view is read. lightBlocks: does one of them cut the ray in (t0, t1)?
		//  A shadow ray to a point on a light is not stopped by that light: the
		//  light whose surface holds the ray's end (within 1e-3 of t1) is skipped,
		//  since near the panel's plane t is a ratio of two small numbers (and t1 is
		//  shrunk by 1e-6 of itself). nearestLight: the first one on the ray
		// false (and the reasons on stderr): path tracing, and a light has no strength
		bool prepareLights( const gmVector3& coi, const gmVector3& eye, bool picture = true );	// false: for sound
		bool lightBlocks( ray_t& ray, double t0, double t1 );
		Light* nearestLight( const gmVector3& o, const gmVector3& d, double t0, double t1,
				double& t, bool& front );
		bool hasTracedLights( void ){ return !tracedLights.empty(); }

		// the ray-query backend; set once after read(), before rendering
		void setAccel( Accel* a ){ accel = a; }
		Accel* getAccel( void ){ return accel; }

		// how to render (integrator, tone map): see RenderSettings
		RenderSettings settings;

		// sound sources, the listener and units (acoustics.h); only
		//  mray --impulse-response uses them
		acoustics::SoundScene sound;

		// what a ray that leaves the scene sees. Whitted (as it always was): the
		//  flat background (background2 is ignored). Path: background at the
		//  bottom of the sky (direction -y) to background2 at the top (+y).
		gmVector3 backgroundToward( const gmVector3& dir );

		// path tracing (path.cc): the radiance arriving along a camera ray
		// camLambda > 0 (mrt-76, the traced camera): the camera picked the path's
		//  wavelength, and camBeta is its throughput (cameraWavelength)
		// camSplit (mrt-85, hero wavelengths): set to the radiance gathered before the
		//  path's first wavelength-dependent event (all of it if there is none)
		// camLanes (mrt-102, a spectral scene's traced camera): its wavelengths (hero
		//  first), throughputs and contribution weights; null or n = 1: camLambda alone
		struct StarLamp { gmVector3 y, n; double pdfA = 0.0; };
		gmVector3 tracePath( ray_t& ray, double time, double camLambda = 0.0, const gmVector3* camBeta = nullptr,
				gmVector3* camSplit = nullptr, gmVector3* camDirect = nullptr, double* camDirectPdf = nullptr,
				const PathLanes* camLanes = nullptr, StarLamp* camLamp = nullptr );
		// wavelengths per path in a spectral path-traced scene (mrt-102): 1 or 4
		int spectralLanes( void ) const {
			return spectralOn && settings.integrator == INTEGRATOR_PATH && settings.spectralLanes > 1 ? PathLanes::N : 1; }
		// camDirect (mrt-85, the stars): the emission of a sampled emitter (emitterPdfArea
		//  > 0) the camera ray hits first. starEmitter: a point on the emitters for the
		//  camera's next-event estimation (camera_optics.h starNee), false if there is
		//  none to sample or the scene has fog or volumes (then the camera rays do it all).
		//  camDirectPdf (mrt-92, the glare's MIS): starEmitter's density for camDirect's
		//  point, per steradian from the camera ray's origin (0 when camDirect is 0)
		//  camLamp (mrt-206, the stars' MIS): camDirect's point on the emitter, its face's own
		//  normal and starEmitter's density for it per area (0: no emitter there, or its back)
		bool starEmitter( double u0, double u1, double u2, gmVector3& y, gmVector3& ny, double& pdfA, gmVector3& E );
		// any emitter that keeps still in the shutter (the only ones these two sample)
		bool stillEmitters( void ) const { return !emitters.empty() && !emitters.front().moves; }
		bool starsSampled( void ) const { return stillEmitters() && !mediaOn; }
		// mrt-92, the veiling glare's next-event estimation (mray.cc glareDirect): a point y
		//  on the lamps the camera sees directly (the emitters starEmitter samples, and the
		//  traced lights), its radiance toward o at the path's wavelength (0: RGB), and
		//  pdfW its density per steradian from o. glareSelEmit: the emitters' share.
		//  tracePath's camDirect / camDirectPdf give the same for a lamp the camera ray hits.
		//  With glareSky (`--glare-sky`) also the environment the camera sees, by its own draw (glareSkyPoint)
		bool glareLamps( void ) const { return stillEmitters() || ( !tracedLights.empty() && settings.lightSampling ); }
		bool glareSkyOn( void ) const { return glareSky && env && settings.envVisible; }
		bool glareSampled( void ) const { return !mediaOn && ( glareLamps() || glareSkyOn() ); }
		bool glareSkyPoint( double u0, double u1, gmVector3& wi, double& pdfW, gmVector3& Le ) const;
		double glareSelEmit( void ) const;
		bool glareLamp( const gmVector3& o, double lambda, double u0, double u1, double u2,
				gmVector3& y, double& pdfW, gmVector3& Le, double time );
		// mrt-203: Beer's law over the first t of a camera ray from o, where the eye may stand in glass (GlassList)
		gmVector3 beerFromEye( const gmVector3& o, double t, double lambda, double time ){
			if( !beerOn ) return gmVector3( 1, 1, 1 );
			GlassList in;
			glassAroundEye( o, time, in );
			return beer( in.top(), t, lambda );
		}
		// glareLampSeen: the first thing a ray from o along the unit w meets, if it is
		//  one of those lamps seen from its front: its radiance toward o and glareLamp's
		//  density for that point (the glare's lamp rays, mray.cc glareDirect)
		bool glareLampSeen( const gmVector3& o, const gmVector3& w, double lambda, double time,
				gmVector3& Le, double& pdfW );
		// a surface the stars sample: in the emitter list (a still sphere or polygon) and
		//  shaded by the path's emission (not Whitted's: NPR or plain materials), so the
		//  camera ray's camDirect and starNee cover the same lamps (gpu_host.cc too)
		bool starSampled( surface_t* s, double time = NO_TIME );		// (time: one that moves is, as light samples take it)
		// mrt-206: do lamp paths start from it? A glowing sphere that moves too, from where it is at the path's time
		bool lampStarts( surface_t* s ){ return starSampled( s, material::lampMovers ? 0.0 : NO_TIME ); }
		// a camera ray's wavelength from u, and the throughput it starts with: a
		//  spectral scene's (spectral.h cameraWavelength), else hero-wavelength RGB
		//  weights (spectrum.h sampleWavelength), whose mean is (1, 1, 1)
		double cameraWavelength( double u, gmVector3& beta );
		bool isSpectralOn( void ) const { return spectralOn; }
		bool lampsDisperse( void ) const { return lamp.disperses; }		// mrt-203
		// collect the emissive surfaces for direct sampling; after read()
		void buildEmitters( void );
		// the wavelengths' density with `lamp_wavelengths` (mrt-185); after the emitters, the
		//  environment and the volumes: it needs to know every light in the scene
		void buildLampDraw( void );
		void buildLampDyes( void );
		// mrt-201: merging in a spectral scene: each pass's wavelengths, one draw u for all of its
		//  camera and lamp paths (merge.h passWavelengths). passU: this pass's (< 0: every path draws its own)
		std::vector<double> passUs;
		double passU = -1.0;
		// mrt-203: ... and where lamp paths go through dispersive glass in an RGB scene (lamp.disperses): the pass's one wavelength, nm, and
		//  its RGB weight / chance. A path takes both at its first such glass
		double passLambda = 0.0;
		gmVector3 passColour = gmVector3( 1, 1, 1 );
		void setPassU( double u );
		// the wavelength of an RGB path at its first dispersive glass: the pass's, else by its own draw u. colour: the factor for its light
		double disperse( double u, gmVector3& colour ) const;
		// mrt-206: merging where something moves in the shutter: each pass's time, one for all of its camera and lamp
		//  paths (merge.h passTimes). passTime: this pass's (< 0: every path draws its own)
		std::vector<double> passTimes;
		double passTime = -1.0;
		CamMotion camMotion;		// mrt-209: the camera's own movement in the shutter
		gmVector3 eyeAt( double time ) const;
		bool anythingMoves( void ){ if( camMotion.on() ) return true;  for( surface_t* s : surfacesInScene ) if( s->movesWithTime() ) return true;  return false; }
		const spectral::LampDraw* getLampDraw( void ) const { return lampDraw.get(); }
		// mrt-202: is the hero picked by what `--even-sets` did to its wavelength; the hero's u, then, of the set at u0 + k / n (loneLane)
		bool loneShaped( void ) const { return spectralOn && lampDraw && !lampDraw->shape.empty() && settings.integrator == INTEGRATOR_PATH && spectralLanes() == optics::HERO_N; }
		double loneU( double u0, double v, double* often ) const {
			return optics::heroU( u0, mrt::lampdraw::loneLane<double>( lampDraw->camera.data(), lampDraw->shape.data(), u0, optics::HERO_N, v, often ) ); }
		int numEmitters( void ){ return (int)emitters.size(); }
		// the fog's extent (the scene's bounding box); after read(), if fog is on
		void buildFog( void );
		void markFireLamps( void );		// mrt-206, `--fire-once` (material.h): sets Light::forFire and fireOnce
		bool fireOnce = false;
		void buildGlowGrids( void );		// after buildFog (mrt-167)
		int numVolumes( void ){ return (int)volumes.size(); }
		// trace settings.causticPhotons photons into the caustic map (photon.cc); the fallback's after buildLampPaths (mapsOnly);
		//  after the accelerator is set. Off (NULL map) when causticPhotons is 0
		void buildCausticMap( int numThreads, uint64_t seed );
		// is there to be such a map, the card's too, which is made later (gpu_host.cc)? null: yes; else why not, for the log ("": nobody asked).
		//  skips: the photons of a lamp that lamp paths start from need not be traced, none would be kept
		const char* causticMapNot( bool& skips );
		long causticMapPhotons( void ) const;
		// `caustics traced` (path.cc, SMS): note the mirrors a chain may reflect
		//  off and the glass objects, and decide mneeOn; after the accelerator is set
		void buildMnee( void );
		bool mneeActive( void ) const { return mneeOn; }
		// mrt-118 path guiding (guiding.h): the scene's box for the SD-tree (after the
		//  accelerator is set); guide: the tree tracePath samples once it has a pass
		//  (null: off); guideRecord: a training pass, so tracePath records its bounces
		void sceneBox( double lo[3], double hi[3] );
		guiding::SDTree* guide = nullptr;
		bool guideRecord = false;
		// mrt-121: each pixel's value as the training passes so far estimate it (the mean
		//  of RGB, 3 x 3 box), indexed by pixSamp.pixel; null: none yet. With a guide,
		//  tracePath's roulette at a guided vertex compares the path's expected
		//  contribution (throughput x the guide's radiance) with it (ADRRS)
		const float* guidePixel = nullptr;
		// mrt-193: lamp paths' hits, merged with the camera's paths where they see a surface through glass (merge.h)
		merge::Store merges;
		size_t guidePixels = 0;
		// mrt-108: `caustics traced` with a caster it has no chain for (photon.h
		//  photonFallbackCaster): buildMnee sets it, and buildCausticMap then maps only
		//  the photons that met one (the path drops only that light)
		bool causticFallbackOn( void ) const { return causticFallback; }
		bool mneeDispersive( void ) const { return mneeDisp; }		// mrt-108: a traced glass object is dispersive
		bool mneeRoughGlass( void ) const { return mneeRough; }		// mrt-108: a traced glass object is rough (blur)
		enum { CAUSTIC_FALLBACK_PHOTONS = 2000000 };	// the fallback map's photons, unless caustic_photons
		// after the render: how many SMS estimates hit the trial cap (their bias)
		void mneeReport( void );
		void pathReport( void );		// paths the safety limit cut, if any
		// paths from the lamps (lamp_paths.h); after buildEmitters and buildMnee.
		//  cameraWhyNot: what in the camera they cannot be joined to, NULL: nothing
		//  mrt-206 (lamp_reach.cc), both before it: what the camera sees, and each lamp's and glowing surface's chance by that
		void lookForLamps( const LampCam& cam );
		void shareLamps( void );
		LampReach reach;
		void buildLampPaths( const LampCam& cam, const optics::LensSystem* lens, const LampGlare& glare, const char* cameraWhyNot );
		void lampSees( const LampCam& cam, const optics::LensSystem* lens, const gmVector3& p, const gmVector3& q, const gmVector3& w,
			LampSeen& at, double& dist, double time, const double* uLambda = nullptr, const LampGlare* glare = nullptr,
			const double* own = nullptr, const double* light = nullptr, int ownN = 0 );		// (mrt-202: a spectral path's wavelengths and the light in each: LampSeen::eye)
		// mrt-181 (lamp_paths.h LensLamps): the lamps seen through the lens; after buildEmitters.
		//  focus: the focus plane's distance (<= 0: infinity)
		void buildLensLamps( const LampCam& cam, const optics::LensSystem* lens, double focus, const char* cameraWhyNot );
		bool lensLampsOn( void ) const { return lensLamps.on; }
		// the camera that lamp paths and lens lamps are joined to; null: neither runs (mrt-209, the card's moving lens)
		const LampCam* joinedCam( void ) const { return lamp.on ? &lamp.cam : lensLamps.on ? &lensLamps.cam : nullptr; }
		uint64_t lensLampJoins( uint64_t samples ) const { return (uint64_t)std::ceil( lensLamps.perPixel * samples ); }
		double lensLampUnit( double joins ){ lensLamps.start( joins );  return lensLamps.unit; }
		void lensLampShift( uint64_t seed, unsigned long long* shift ) const;	// the picture's: one a coordinate
		void lensLampJoin( uint64_t seed, uint64_t index, LampPicture& out );
		bool lampPathsOn( void ) const { return lamp.on; }
		bool lampPathsBare( void ) const { return !lamp.bare.empty(); }		// (from suns and points too)
		// mrt-206: a line in the log for each kind of lamp that sends no lamp paths, and why
		void sayLampsLeftOut( void );
		bool media( void ) const { return mediaOn; }		// fog or any volume
		// after buildLampPaths; samples: the camera's a pixel
		//  mirror: mrt-193, the points go by sharp mirror shares too. focus, camRay: mrt-212, the camera's lens (lamp_image.cc)
		void lampTurnedDiff( const gmVector3& o, const gmVector3& d, double time, RayDiff& r );
		void buildLampImages( double samples, int threads, double focus, const std::function<bool( double, double, double, lampimage::CamRay& )>& camRay, bool mirror = true, bool bodies = true );
		void markLampImages( uint64_t seed, int threads );		// mrt-193: the CPU's, after it and before any camera sample
		// mrt-203 (lamp_learn.h): the passes that teach take every cell for a marked one, and do not wait for the marks: what the points may
		//  bring is not the lamp paths' to learn. Returns the marks there were, which lampMarks() puts back
		std::vector<unsigned char> lampMarksAll( void );
		void lampMarks( std::vector<unsigned char>& were ){ lampImages.marked.swap( were ); }
		bool lampImagesOn( void ) const { return lampImages.on; }
		// turned (mrt-211): the whole picture's, any thread's: what glare or a traced lens sends of the finds to other pixels, in steps of lampImageTurnUnit()
		//  (0: no glare, and it stays untouched)
		gmVector3 lampImagePixel( uint64_t seed, size_t pixel, LampPicture& turned );
		double lampImageTurnUnit( void ) const { return lampImages.on && ( lampImages.turn || lampImages.parts ) ? lampImages.turnUnit : 0.0; }
		void lampImageReport( void );
		// mrt-202 (lamp_thin.h): small bright lights seen by way of thin sheets and films: the marks and what their points bring, made here
		//  for the CPU's camera and the card's, before any camera sample; samples: a pixel's
		void buildLampThin( double samples, uint64_t seed, int threads, double focus );
		// what the card's camera found in views of its own: the camera's part of each, added to `picture` (a sum over the samples)
		void lampThinFinds( const std::vector<mrt::thin::Find>& finds, double clamp, std::vector<gmVector3>& picture );
		bool lampThinOn( void ) const { return lampThin.on; }
		const std::vector<gmVector3>& lampThinPicture( void ) const { return lampThin.picture; }
		const lampthin::Table& lampThinTable( void ) const { return lampThin; }		// (gpu_host.cc)
		void lampThinReport( void );
		// one step of the integer picture of that many lamp paths (LampTracer::start)
		int lampPathsEach( void ) const { return lamp.each; }
		void lampPathsEach( int n ){ lamp.each = n; }		// (learnAims: before the picture's first path; every weight reads it)
		double eyeFogReach( void ) const;	// mrt-212 (gpu/shared/eye_fog.h), for LampTracer::eyeFog; 0 but with `--eye-fog on`
		double eyeFogGain( const LampCam& cam, const gmVector3& x, const gmVector3& d ) const;		// the lamp paths' extra point at x of the fog, over their own
		bool looksTwice( void ) const;		// the second look (merge.h): where it is right. Fog, volumes and spectra it does not know, nor a rough mirror share
											//  without light samples (Hit::deep takes them for granted)
		double nearAsk( void ) const;		// mrt-212 (gpu/shared/near_join.h); 0: no such join
		double lampUnit( double paths ){ lamp.start( paths );  return lamp.unit; }
		// mrt-203 (lamp_learn.h): how many of a pass's lamp paths come from the sky, from the suns; learned places in the lists' place; what they start from
		double lampPathsFrom( learn::From of ) const;
		void   lampAims( const learn::Learner& by, double more = 1.0 );
		void   lampLearnFrom( learn::Learner& by ) const;
		std::string lampAimsSay( learn::From of ) const;
		void   lampLists( void ){ for( LampAims& a : lamp.aims ) a = LampAims(); }
		void lampPath( uint64_t seed, uint64_t index, LampPicture& out );
		// mrt-201, a spectral scene's: the path carries spectralLanes() wavelengths (lamp_paths.h).
		//  SPEC false: the RGB one, of a scene without spectra
		template<bool SPEC> void lampPathAs( uint64_t seed, uint64_t index, LampPicture& out );
		// load settings.envPath (env.h); after read(). Off (NULL) without one
		void buildEnvironment( void );

		// the surface colour at a hit: material colour, texture map or solid
		//  texture (whose bump also tilts hit's normal)
		gmVector3 surfaceAlbedo( surface_t* surface, ray_t& ray, hit_t& hit, double time );

		// CalcColAtPoint functions ////////////////
		bool calcEdge(surface_t* surface, ray_t& ray, hit_t& hit);
		
		// copperplate engraving simulation - hatching lines
		gmVector3 calcHatching(surface_t* surface, ray_t& ray, hit_t& hit, 
				gmVector3 finalColor);

		// ray-traced stippling: dots fixed in the object's frame (stipple_set.h)
		gmVector3 calcStippling(surface_t* surface, ray_t& ray,
				gmVector3 finalColor, double time);

		// texture mapping
		gmVector3 calcTexColor(surface_t* surface, ray_t& ray, hit_t& hit, double time);

		// Phong. diffuseScale dims the diffuse term (a subsurface material
		//  moves that share of its diffuse into calcSubsurface)
		gmVector3 calcPhongColor(material* surfaceMat, ray_t& ray,
				hit_t& hit, gmVector3 matColor, double time, 
				gmVector3 eye, double diffuseScale = 1.0);

		// subsurface scattering: the diffuse light that enters 'surface'
		//  near the hit and leaves at it (Christensen-Burley profile, probe
		//  rays as in pbrt). Same units as the Phong diffuse term. in, lambda (mrt-203,
		//  path mode): the glass it stands in with its lamps (GlassList; null: none), and at which wavelength
		gmVector3 calcSubsurface(surface_t* surface, material* surfaceMat,
				ray_t& ray, hit_t& hit, gmVector3 albedo, double time, surface_t* in = nullptr, double lambda = 0.0);

		// subsurface random walk (gpu/shared/sss_walk.h): light enters 'surface' at
		//  po (nOut: its outward normal there), walks inside the medium of colour
		//  albedo and profile width d, and leaves at pi (ni: the normal facing out
		//  of the surface there). T: the throughput (it tends to the albedo on a
		//  thick, flat part). False: the walk was absorbed or lost. ends: for the lamp
		//  paths (mrt-173), its first and last directions and the true face where it
		//  leaves, on ni's side (ok: lampFace has one); hit: that one, for the maps there. start: sss_walk.h's v, the walks this path has made before (their
		//  T multiplied; 1 at the first), or a lamp path's light as it arrives: what keeps the walks from growing it
		struct SssEnds { gmVector3 in, out, face; hit_t hit; bool ok = false; };
		bool sssWalk(surface_t* surface, const gmVector3& po, const gmVector3& nOut,
				const gmVector3& albedo, const gmVector3& d, const gmVector3& start, double time,
				gmVector3& pi, gmVector3& ni, gmVector3& T, SssEnds* ends = nullptr);

		// direct light reaching point p with normal n: sum over the lights
		//  of color * max(0, n.l) * visibility, ONE shadow ray per light
		//  (a random point on an area light; with stratum >= 0, a jittered
		//  point in grid cell stratum % cells). Used at subsurface probe points.
		gmVector3 directIrradiance(const gmVector3& p, const gmVector3& n,
				double time, int stratum = -1, surface_t* in = nullptr, double lambda = 0.0);

		// physically based metal: GGX BRDF, direct light + VNDF-sampled
		//  reflections (metal.cc, microfacet.h)
		gmVector3 calcMetalColor(surface_t* surface, material* surfaceMat,
				ray_t& ray, hit_t& hit, int recDepth, double time);

		gmVector3 calcReflectColor(material* surfaceMat, ray_t& ray,
				hit_t& hit, int recDepth, int numRaysToCast, double time);

		gmVector3 calcRefractColor(material* surfaceMat, ray_t& ray,
				hit_t& hit, gmVector3 currentCol, int recDepth,
				int numRaysToCast, double time);
		////////////////////////////////////////////////////////////////////

		// Calculates the overall color at a point.
		// This includes the above functions beginning with "calc"
		gmVector3 calcPointColor(surface_t* surface, ray_t& ray, 
				hit_t& hit, gmVector3 eye, int recDepth, double time);

		// bends a ray's direction according to the refractive
		//  index
		bool refractRay(gmVector3 d, gmVector3 n, 
				double prevIndex, double nextIndex, 
				ray_t& t, double dDOTn);

		// returns the list of surfaces/lights in the scene
		surfaceList* getSurfaceList() { return &surfacesInScene; }
		lightList* getLightList() { return &lightsInScene; }

		// mray --gpu copies the scene from here (gpu/gpu_host.cc); reads only
		friend class GpuSceneBuilder;

	private:
		// path.cc helpers
		//  time: the path's, in the shutter; NO_TIME for what has none (stars, glare's lamps, lamp
		//  paths, photons): then an emitter that moves is not for it, and pdfA is 0
		static constexpr double NO_TIME = -1.0;
		gmVector3 sampleEmitter( const gmVector3& p, double u0, double u1, double u2,
				gmVector3& y, gmVector3& ny, double& pdfA, surface_t** which = nullptr, double time = NO_TIME );
		double emitterPdfArea( surface_t* s, double time = NO_TIME );
		std::vector<Emitter> emitters;
		// thin-walled sheets (thin_film.h): any in the scene? Then shadow rays pass
		//  through them, dimmed by 1 - R (shadowThrough); none: plain occluded()
		bool   thinShells = false;
		// lamps with spectra or fluorescent materials (spectral.h): every camera
		//  path then picks its wavelength; none: paths stay RGB, as before
		bool   spectralOn = false;
		// clamp_indirect is scaled by this in a spectral scene: one wavelength of a
		//  lamp with sharp lines (sodium) carries many times its mean, and the clamp
		//  would cut most of its light (buildEmitters)
		double spectralClampScale = 1.0;
		std::vector<float> lampDyes;		// mrt-202: buildLampDyes(): the table that lamp paths' wavelengths for the dyes are drawn from. Empty: there are none
		std::shared_ptr<spectral::LampDraw> lampDraw;		// null: from the eye's curves
		gmVector3 sheetNormal( surface_t* s, ray_t& ray, hit_t& hit, double time );
		gmVector3 shellReflectance( surface_t* s, material* m, const gmVector3& p, double cosI, double time );
		//  trAt: the same at each of n wavelengths `at` (spectral scenes)
		//  (panes, mrt-211: how many it passed; -1: one of them no lampPane, where lamp paths end)
		bool   shadowThrough( ray_t& ray, double t0, double t1, double time, gmVector3& tr, const double* at = nullptr, int n = 0, double* trAt = nullptr, int* panes = nullptr );
		//  mrt-211: from a point of the fog; trK: what they let through at each of the nl wavelengths lam (0: RGB, tr)
		bool   fogReaches( ray_t& ray, double t0, double t1, double time, gmVector3& tr, int* panes, int nl, const double* lam, gmVector3* trK );
		std::vector<double>  emitterCdf;	// by power (area x mean emission)
		double               emitterPower = 0.0;
		// fog (path.cc): on, and the box it fills
		bool   fogOn = false;
		double fogLo[3] = { 0, 0, 0 }, fogHi[3] = { 0, 0, 0 };
		bool   fogSpan( const gmVector3& o, const gmVector3& d, double tMax, double& t0, double& t1 );
		double fogTr( const gmVector3& o, const gmVector3& d, double tMax );
		// a point of the fog on a ray (gpu/shared/fog_lamp.h): the ray o + t d, in the fog from f0 to f1, and the
		//  point's t. on: the lamps are looked for on [a, b] of it: the fog and the volumes that scatter (lampLine; f0 > f1: no
		//  fog there). med: what scatters at t (-1: the fog, else that volume); pd: how likely that medium's own draw was to
		//  take t (volumes: mediaPd)
		//  q (mrt-203): over 0 if a lamp path can bring the lamps' light to it too: tracePath's LampTrack::q. check: the path's light so far, for --lamp-check
		//  (mrt-211: from, before: the path's last vertex, and how far o is from it: through thin-walled sheets the ray starts
		//  at the last one. room: how many sheets the light may pass for a bounce to pass them too, the vertex limit's)
		//  in (mrt-203): the glass the ray lies in there, and so the way on to a lamp (GlassList); null: none
		struct FogAt { bool on = false;  gmVector3 o, d;  double f0 = 1.0, f1 = 0.0, a = 0.0, b = 0.0, t = 0.0, q = 0.0;  gmVector3 check;  int med = -1;  double pd = 0.0;
			gmVector3 from;  double before = 0.0;  int room = 0;  surface_t* in = nullptr;
			double near = 0.0;		// mrt-212 (near_join.h from): `from` is the camera's first point, and joined
		};
		double nearAt( const gmVector3& x1, const gmVector3& x2, double cosFace );		// its geom x through; cosFace: at x2, or pi f of the fog
		bool   lampLine( const gmVector3& o, const gmVector3& d, double tMax, FogAt& at );
		// mrt-203, a volume's own draw (delta tracking) against the equi-angular one. Miller, Georgiev, Jarosz 2019, "A null-scattering
		//  path integral formulation of light transport", 5.2: the points it skips on the way belong to the path, and the
		//  equi-angular draw makes them too, by ratio tracking over the same volumes with the same `density`. So the chances of
		//  the two are to each other as sigma x (what the fog lets by) x skipped, and the equi-angular density; skipped: the product
		//  of 1 - sigma / density over those points, each by its own volume's
		double mediaPd( double sigma, const gmVector3& o, const gmVector3& d, double t, double skipped ){ return sigma * fogTr( o, d, t ) * skipped; }
		double volumesSkipped( const gmVector3& o, const gmVector3& d, double t );
		// what a light sample found out on its way, for the next medium at the same point
		struct LampSight { bool known = false, clear = false;  gmVector3 tr;  double through = 0.0;  int panes = 0;  gmVector3 trK[PathLanes::N]; };
		// the density of the equi-angular draw about light l there, over the fog's own (pd); 0: it is not drawn for
		double fogLampPdf( Light* l, const FogAt& at, double& pd );
		// nl wavelengths lam[] (nm; 0 = RGB) -> out[0..nl-1]
		void fogInScatter( const gmVector3& p, const gmVector3& d, double g, int depth, bool last, double time,
				int nl, const double* lam, gmVector3* out, const FogAt& at );
		// an area light's sample (u, v) at p, a point of density pd by the fog's draw and pe by the equi-angular one
		//  (either's: their weights over their densities are the same; drawn: it is the equi-angular one's), added to out
		void fogLampSample( Light* light, const FogAt& at, const gmVector3& p, const gmVector3& d, double g, double u, double v, bool last,
				double time, double pd, double pe, bool drawn, int nl, const double* lam, gmVector3* out, LampSight* sight = nullptr );
		// mrt-203, paths from the lamps in fog and volumes (lamp_paths.cc). fogLampOver: fog_lamp.h over for light l at o + t d
		//  (med: the medium there; a volume's skipped points count as 1 in every maker's weight, for a path from the lamp has others)
		double fogLampOver( Light* l, const gmVector3& o, const gmVector3& d, double t, int med );
		// what the fog lets by, for the weights: never 0
		double lampTr( const gmVector3& o, const gmVector3& d, double t ){ return fogOn ? std::max( 1e-30, fogTr( o, d, t ) ) : 1.0; }
		bool   glassSolids = false;		// there is glass with an inside (buildFog)
		// mrt-203, Beer's law (GlassList). beerOn: some of that glass absorbs; beerBox: the boxes of that which does, over the
		//  shutter, the first about them all; beerMoves: one of the solid glasses moves; beerStamp: this picture's (glassAroundEye)
		bool   beerOn = false, beerMoves = false;
		std::vector<std::pair<gmVector3, gmVector3> > beerBox;
		uint64_t beerStamp = 0;
		void   buildBeer( void );
		// the glasses that p lies in, for where a path starts (or comes out of wax). It takes rays, if p is in one of the boxes
		void   glassAround( const gmVector3& p, double time, GlassList& in );
		void   glassAroundEye( const gmVector3& o, double time, GlassList& in );		// asked once for an eye that stands still
		// what glass g (null: none) lets by over the length t, at the wavelength lambda (nm; 0: RGB, no `absorption`)
		gmVector3 beer( surface_t* g, double t, double lambda );
		// a light sample's weight at the fog point p over its density's part (s / ( 1 + s + s over + r )), where lamp paths share
		//  the light: along wi to y (normal ny, dist away; f: the phase function, pl: the sample's density) on light l (null: a
		//  surface; pA under 0: the environment), past that many panes (shadowThrough). Under 0: they do not. over: fogLampOver
		double fogLampShare( const FogAt& at, const gmVector3& p, const gmVector3& wi, double dist, gmVector3 y, gmVector3 ny,
				double f, double pl, double pA, Light* l, int panes, double time, double& over );
		// mrt-211: does the light of a lamp path's v-th surface get along sr, dist far, to the camera? tr: times what the panes on
		//  the way let through; not past more surfaces than a camera path may have, nor a sheet that is no lampPane
		//  (trAt: the same at each of n wavelengths `at`)
		bool   lampReaches( ray_t& sr, double dist, int v, double time, gmVector3& tr, const double* at = nullptr, int n = 0, double* trAt = nullptr );
		struct LampWalk;
		// mrt-206: a path from the `geometry off` lamp l is at its first vertex, p, `way` along d from where it left the lamp: does p see
		//  the lamp on that line, and how far off (`way`); beta: put right to the light that comes to p. in: the glass between
		bool   standInLit( Light* l, const gmVector3& p, const gmVector3& d, double& way, int v, double time, surface_t* in, gmVector3& beta, const double* lam = nullptr, double* lane = nullptr, int lanes = 0 );
		void   gasLeft( LampWalk& w, const gmVector3& p, const gmVector3& d );		// a path from the gas is at its first vertex, p
		int    lampMedium( LampWalk& w, double tEnd, LampPicture& out );
		// mrt-212 (gpu/shared/near_join.h): x1, the camera's first point, joined to a place that a lamp path lit, one of the pass's on that list: along wi comes the
		//  light L (over the chance that x1 asks), with kF, at, and `rest`: the weights of the bounce and the light samples at x2. v: vertices up to x1
		struct NearLight { gmVector3 wi, L;  double kF = 0.0, at = 0.0, rest = 0.0;  bool pane = false;  double lane[PathLanes::N] = { 1, 1, 1, 1 }; };
		//  lane: with spectra: L at each of the camera's lanes, over L (nl of them, lam; the pass's from number hero0 on)
		// wants: may x1 be joined that way, to a place whose light met no surface of a lower class than cls (surface.h narrowness), and is, with
		//  pts over 0, a point's find by a way of len surfaces more, pts of them narrow lobes (merge::Hit::pts)? foggy: is it the fog's, if x1 lets that
		//  collect (surface.h fogTakes)? Null: always
		typedef std::function<bool( const gmVector3& wi, int cls, bool foggy, int pts, int len )> NearWants;
		bool   nearJoin( const gmVector3& x1, double time, int bounces, int v, int list, NearLight& to, const NearWants* wants = nullptr, int nl = 0, const double* lam = nullptr, int hero0 = 0 );
		// a place on a surface that is not matt, seen from along c: its f cos toward its light, the density of the camera's bounce that way
		//  over cos / pi, its class, and is that a point's way (Surface::passes)? False: nothing is sent there
		struct PlaceSeen { gmVector3 f;  double dens = 0.0;  int cls = 0;  bool passes = false, foggy = false;		// foggy: fogTakes()
			double lane[PathLanes::N] = { 0, 0, 0, 0 }; };		// (spectra) the place's light at the camera's lanes, x its f there over `f`
		bool   placeSeen( const merge::Place& h, const gmVector3& c, double time, PlaceSeen& o, const double* lam = nullptr, int nl = 0, int hero0 = 0 );
		double nearLeaves( const struct NearPlace& w, const gmVector3& x1, double seen, double p1, double rest );		// mrt-212
		// (own: the path's own point, by 1; else lampEyePoint's, and by: what the stretch lets by up to it)
		void   lampFogJoin( const LampWalk& w, const gmVector3& p, int med, double g, const gmVector3& albedo, const double* reflects, bool own, double by, LampPicture& out );
		void   lampEyePoint( LampWalk& w, double tEnd, LampPicture& out );		// mrt-212
		// the equi-angular draws of a ray, one for each lamp
		//  out: the fog's light, nl of them, before its albedo; vol: the volumes', times theirs (albedo( volume, wavelength ))
		void fogLamps( FogAt at, double g, int depth, bool last, double time, int nl, const double* lam, gmVector3* out, gmVector3* vol,
				const std::function<gmVector3( int, double )>& albedo );
		// bounded uneven media (volume.h): delta tracking for collisions, ratio
		//  tracking for the light through them. mediaTr = fog x volumes
		std::vector<Volume> volumes;
		bool   mediaOn = false;		// fog or any volume
		double volumesTr( const gmVector3& o, const gmVector3& d, double tMax );
		// the glow of the volumes from o to o + tMax d, as it reaches o (`glow_along_ray`);
		//  proxied: also of those with a light_proxy. in: the glass all that way lies in, or null (mrt-203); lambda: of its
		//  colour: in a spectral scene it needs a call for each wavelength of the path, else one for all (0)
		//  mrt-201: by: at these wavelengths instead, the glass's colour too (lambda is not read), each one's light added to
		//  its G; nothing is returned
		struct GlowLanes {
			enum { MOST = 2 * PathLanes::N };		// (a path's, and those its dye takes the light in at)
			int n = 0;
			double lam[MOST];
			gmVector3 G[MOST];
			void add( double l, const gmVector3& g ){ lam[n] = l;  G[n++] = g; }
		};
		bool   glowHued = false;		// a spectral scene with gas that glows by a spectrum of its own (Volume::bySpectrum): by is used
		gmVector3 volumeGlow( const gmVector3& o, const gmVector3& d, double tMax, bool proxied, surface_t* in, double lambda, GlowLanes* by = nullptr );
		// `aim_at_glow` (mrt-167, gpu/shared/glow_grid.h): the glowing volumes' grids (empty: off)
		std::vector<mrt::GlowGrid> glowGrids;
		std::vector<mrt::GlowGrid> gasGrids;		// mrt-203: the same for the lamp paths that start in the gas, aimed at or not
		double gasTop = 0.0;						// the brightest gas seen in making them (per unit of sigma_t)
		std::vector<std::vector<float>> glowGridData;		// what they point to
		// lamp::ratio for the glow that comes to p along w (a unit vector away from p), `seen` as there; 0: no lamp path brings it
		double gasRatio( const gmVector3& p, const gmVector3& w, double seen );
		// all the glow a ray from p along wi brings, as a bounce that way would find it
		//  (first: times this, up to a sheet that lamp paths end at, or past `room` of the others; in, lambda, by: volumeGlow's, at p)
		gmVector3 glowToward( const gmVector3& p, const gmVector3& wi, double time, double first, int room, surface_t* in, double lambda, GlowLanes* by = nullptr );
		double mediaTr( const gmVector3& o, const gmVector3& d, double tMax ){
			double tr = fogOn ? fogTr( o, d, tMax ) : 1.0;
			if( !volumes.empty() && tr > 0.0 ) tr *= volumesTr( o, d, tMax );
			return tr;
		}
		// traced caustics (path.cc, gpu/shared/mnee.h): on when the scene has a
		//  caster and a light the solver handles; the caustic mirrors' prims (one is
		//  picked per light sample for a reflection chain); the glass objects (one is
		//  picked per light sample, its seeds aimed into its bounding sphere: bbox
		//  centre and half diagonal)
		bool mneeOn = false;
		// flat: a face without corner normals that stands still: where it would show the lamp is known at once, so the chain's pick
		//  goes by that (mneeDirect). The first ones of mneeMirrors; all others, and flat ones past FLAT_MOST, are picked blindly
		struct FlatMirror { gmVector3 q, n; double R; std::vector<gmVector3> corners; };
		std::vector<FlatMirror> mneeFlats;
		// a surface all of flat faces in mneeFlats with an exact mirror share, however faint: the chain keeps a lamp's light by it (lamp_paths.h
		//  lampChainAt). MRT_CHAIN_MIRRORS=0: none, and faint mirrors have no chain
		bool flatMirror( surface_t* s ) const { return !mneeKept.empty() && std::binary_search( mneeKept.begin(), mneeKept.end(), s, std::less<surface_t*>() ); }
		std::vector<surface_t*> mneeKept;		// sorted
		std::vector<AccelPrim> mneeMirrors;
		std::vector<gmVector3> mneeGlassCentres;
		std::vector<double> mneeGlassRadii;
		std::vector<surface_t*> mneeGlassObjs;
		bool mneeDisp = false;		// mrt-108: a glass object is dispersive (an RGB path's chain picks a wavelength)
		bool mneeRough = false;		// mrt-108: a glass object is rough (its chains draw microfacet normals)
		// mrt-156: the vertex chains start from (normal ns). all: the solver takes every one,
		//  as no bounce follows, or it would not carry the same light. rdepth: tracePath's
		//  lampG: light the lamp paths share is not the solver's (mrt-160): the true normal
		//  of a vertex such a path can come from; zero: none
		//  lampMirror (mrt-180): chains off a sharp mirror too
		//  shared: asks whether they do share it (merged there: far.seen > 0, path.cc); null: they do
		struct MneeFrom { gmVector3 p, ns; bool all = true; int rdepth = 0; gmVector3 lampG; bool lampMirror = false; const std::function<bool()>* shared = nullptr;
			const std::function<bool( const gmVector3& )>* wide = nullptr;		// is the surface there wide for this way (lampChainAt)? null: no
		
			const std::function<bool( const gmVector3&, int, int )>* pts = nullptr;		// is the way there, by so many surfaces that need so many bounces, one of the lamp images' points?
			const GlassList* in = nullptr; };		// in (mrt-203): the glasses p stands in; null: none
		// (mnee.h solverTakes) glass object j's chains from there to y on light are
		//  mneeDirect's; else the bounce's
		bool mneeTakes( Light* light, const MneeFrom& from, const gmVector3& y, int j );
		gmVector3 mneeDirect( const MneeFrom& from, int depth, double lambda, double time,
				const std::function<gmVector3( const gmVector3& )>& evalF );
		// paths from the lamps (lamp_paths.cc): a point's density on a lamp, per unit area
		//  (0: not a lamp they start from)
		LampTracer lamp;
		LensLamps lensLamps;
		// the camera ray's share of lamp number i's light, met at y (unit normal ny, on its side) along w from o
		double lensLampShare( int i, const gmVector3& o, const gmVector3& w, const gmVector3& y, const gmVector3& ny, double time ) const;
		double lampDensity( Light* l );
		double lampDensity( surface_t* s, double time = NO_TIME );		// (one that moves: at a time; none given: 0)
		// a lamp seen through glass alone (lamp_image.cc)
		lampimage::Table lampImages;
		//  kind: what it met (mrt-202 the environment map, mrt-211 a glowing surface). No default for `mirror` either: a bool left out, the time would be taken for it
		bool lampImageGlow( surface_t* s );		// mrt-211: a glowing surface that the points find: the one question both sides ask
		double lampImageWeight( const gmVector3& camFrom, const gmVector3& camDir, double k, double T, double light, bool mirror, lampimage::Kind kind, double time );
		bool lampImageScatters( const gmVector3& o, const gmVector3& d, double t );		// mrt-211: in fog or a volume, before t
		double lampImageTurn( const gmVector3& from, const gmVector3& along, double time, const gmVector3& v, LampPicture& turned, lampimage::Turned& did );		// mrt-211
		bool lampImageBodyOn( surface_t* s ) const;		// ... and by a narrow lobe of its body?
		double lampImageCell( double fx, double fy ) const;		// points by a body's narrow lobe that a pixel has, where film point fx, fy is in a marked cell; else 0
		double lampImageMarked( const gmVector3& camFrom, const gmVector3& camDir, double time );		// points a pixel in the marked cell this camera path is of; 0: not marked
		bool lampImagePasses( surface_t* s ) const;		// do the points go on by its mirror share? The camera's bounce asks the same
		bool lampImageStart( double fx, double fy, double time, lampimage::CamRay& r );		// mrt-212
		template< class At, class LitK, class LitP > bool bodyOn( surface_t* s, ray_t& ray, hit_t& hit, double time, const lampimage::PointSide& side, const gmVector3& d,
			double k, double pick, double pm, int len, const LitK& litK, const LitP& litP, At& b );		// a point's way on by a body's narrow lobe
		lampimage::PointSide pointSide( surface_t* s, ray_t& ray, hit_t& hit, double time, const gmVector3& d, bool body );
		int glassWays( const lampimage::CamRay& start, double time, double uLambda, bool bodies, const std::function<void( const lampimage::Way& )>& found, const double* lam = nullptr );
		// mrt-202: ... by way of thin sheets and films (lamp_thin.cc)
		lampthin::Table lampThin;
		struct ThinWay;
		struct ThinView;
		struct ThinLanes;
		template<class Ended> uint64_t thinWays( const ThinView& view, double fx, double fy, bool spread, mrt::thin::Code only, Ended ended, const ThinLanes* lanes = nullptr );
		uint64_t thinMarks( const ThinView& view, int px, int py, std::vector<mrt::thin::Leaf>& out );
		uint64_t thinPoints( const ThinView& view, const mrt::thin::Leaf* own, int marks, const mrt::thin::Leaf& l, gmVector3& sum, LampPicture& turned );
		uint64_t thinViews( int px, int py, uint64_t seed, gmVector3& sum, LampPicture& turned );
		bool thinListed( const ::Light* lamp, bool sky, const gmVector3& d ) const;
		double lampThinPart( const gmVector3& from, const gmVector3& camDir, double time, mrt::thin::Code code, double x, double y, bool byRay = false );
		// lamp, sky: what it met at the end, along d (neither: a glowing surface); from, camDir: the camera's ray
		double lampThinWeight( const gmVector3& from, const gmVector3& camDir, double time, mrt::thin::Code code, double light, const ::Light* lamp, bool sky, const gmVector3& d );
		// caustic photon map (photon.cc); NULL = off
		CausticMap* caustics = NULL;
		bool causticFallback = false;
		// the HDR environment (env.h); NULL = off
		EnvMap* env = NULL;
		//  lampsHave: lamp paths start from this lamp (lamp_paths.h mapsOnly)
		void tracePhoton( gmVector3 o, gmVector3 d, gmVector3 phi, bool unfold, bool lampsHave,
				std::vector<Photon>& out );

		list<surface_t*> surfacesInScene;
		std::vector<surface_t*> replacedSurfaces;	// applyRelief's sources (freed with the rest)
		list<Light*> lightsInScene;
		std::vector<Light*> tracedLights;
		Accel* accel = NULL;

		gmVector3 background1;
		gmVector3 background2;
		gmVector3 currentBG;

		bool hasTwoBGColors;
};



#endif
