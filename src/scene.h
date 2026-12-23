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
#include "blocks.h"
#include "mesh_join.h"
#include "lamp_image.h"
#include "surfaces.h"
#include "accel.h"
#include "bloom.h"
#include "volume.h"
#include "gpu/shared/glow_grid.h"
#include "spectral.h"
#include "acoustics.h"
#include "guiding.h"
#include <memory>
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
// Its radiance is Le = pi C Dref^2 / A (A = w h, or pi r^2 for a sphere): the
// light gives a white surface facing it Dref away the colour C, as the old
// light did at every distance. Dref = `falloff D` if given, else the light's
// distance to the view's `coi` (the subject keeps its brightness).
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
		bool isRect( void ){ return shape == RECT; }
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
		// decides isTraced() and the reference distance (see the top): coi is the
		//  view's centre of interest
		void prepare( const gmVector3& coi );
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
		bool hitBy( const gmVector3& p, const gmVector3& wi, double& t );
		double solidAngle( const gmVector3& p );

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
		//  result of prepare(), and Dref^2 (see the top)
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
//   wax_lamp_paths on|off   (path only; mrt-173) on (the default): those paths also walk
//     through `subsurface` wax of one colour; off: that light is the camera paths' alone
//   gloss_lamp_paths on|off   (path only; mrt-176) on (the default): those paths also go on from
//     a glossy or waxy surface to the next one; off: they end there
//   lamp_paths_everywhere on|off   (path only; mrt-180) off (the default): those paths are aimed at
//     glass alone; on: at everything, with or without glass in the scene, and off sharp mirrors
//   glow_along_ray on|off   (path only; mrt-187, volume.h) off (the default): a glowing volume's light
//     is found where a ray happens to stop in the gas; on: every ray through it adds it up
//   aim_at_glow on|off   (path only; mrt-167, gpu/shared/glow_grid.h) off (the default): surfaces lit
//     by a glowing volume find it by chance; on: they send rays at it. Needs glow_along_ray on
//   lamp_wavelengths on|off   (path only, scenes with spectra; mrt-185, spectral.h LampDraw) off (the
//     default): a path's wavelengths are drawn from the eye's curves; on: from those times what the
//     scene's lamps send, so that a sodium lamp's lines are always met
//   mesh_join on|off   (path only; mrt-174, mesh_join.h) on (the default): the lamp paths also
//     reach surfaces the camera sees through glass or mirrored in it; off: not. What is seen in
//     one clear ball alone is glass_join's, where that is on
//   lamp_images on|off   (path only; mrt-182, lamp_image.h) on (the default): a lamp seen through
//     glass alone is found on purpose, by film points of its own in every pixel that shows glass,
//     where lamp_paths are on; off: the camera's paths find it by chance
//   glass_split on|off   (path only; mrt-168, gpu/shared/glass_split.h) on (the default): until its
//     first matt surface a path follows both the reflection and the refraction at glass; off: one of them
//   even_light_samples on|off   (mrt-184, sampler.h stratified2D) on: `shadow_samples` that are no power of two
//     (9, 25) leave no strip of the light out; off (the default): each pixel misses the same strips for good
//   gloss_light_samples on|off   (path only; mrt-184) off (the default); on: a rough mirror
//     (`gloss`) also takes light samples, weighted against its own bounce, so a lamp in the
//     edge of its blur is not left to rare hits
//   glare_wavelengths on|off   (with diffraction or traced `glare`; mrt-186, camera_optics.h psfPixelDensity)
//     off (the default); on: a camera ray's four wavelengths share it by the pattern averaged over
//     the pixel, so nearly all rays carry all four, where most carried one: less coloured noise
//   glare_lamp_paths on|off   (path only; mrt-189, gpu/shared/lamp_glare.h) off (the default): no lamp paths with
//     traced `bloom`, `glare` or `diffraction`; on: they are spread by the same patterns as the camera's rays
//   glare_aimed on|off   (path only, with traced `bloom`; mrt-186, glare_aim.h) off (the default); on:
//     the camera rays the optics scatter are aimed at the bright places, found by a first pass, and
//     weighted against the scatter pattern's own draw, so those are not left to rare hits
//   glass_join on|off   (path only; mrt-170, gpu/shared/glass_join.h) on (the default): the
//     lamp paths also reach surfaces the camera sees in a clear glass ball, mirrored or through it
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
};
enum ToneMap { TONEMAP_NONE = 0, TONEMAP_ACES = 1, TONEMAP_AGX = 2 };
enum CausticsMode { CAUSTICS_TRACED = 0, CAUSTICS_PHOTONS = 1 };
struct RenderSettings {
	Integrator integrator = INTEGRATOR_PATH;		// default; `integrator whitted`: the original renderer
	int        maxBounces = -1;					// path: diffuse/glossy bounces; -1: no limit, the roulette ends paths
	// without max_bounces, a guard against an endless loop and not a setting. The roulette
	//  ends at least 5% of the paths at every vertex after the third, at glass and mirrors
	//  from the 512th on (gpu/shared/glass_split.h: ROUND), so none gets here;
	//  a guided bounce's (path.cc adrrs) may let all go on, so with `guiding on` some can.
	//  What the guard cuts is counted and reported (Scene::pathReport)
	static constexpr int PATH_SAFETY = 1024;
	int bounceLimit( void ) const { return maxBounces < 0 ? PATH_SAFETY : maxBounces; }
	int vertexLimit( void ) const { return maxBounces < 0 ? PATH_SAFETY : maxBounces + 8; }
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
	bool       glareLampPaths = false;	// ... and with traced `bloom`, `glare`, `diffraction` (mrt-189, gpu/shared/lamp_glare.h)
	// ... and through wax to the camera (mrt-173)
	bool       waxLampPaths = true;
	// ... and on from glossy and waxy surfaces (mrt-176)
	bool       glossLampPaths = true;
	int        lampPathsEach = 0;			// --lamp-paths-each: lamp paths a camera sample; 0: lamp::EACH (12 aimed at glass and mirror shares both, mrt-193)
	bool       lampPathsEverywhere = false;
	// path: a glowing volume's light added up along the ray (mrt-187, Scene::volumeGlow)
	bool       glowAlongRay = false;
	// path: ... and looked for on purpose from every surface (mrt-167, Scene::glowToward)
	bool       aimAtGlow = false;
	// path: join the lamps the camera sees through its lens to their pixels (mrt-181, gpu/shared/lens_lamps.h)
	bool       lensLamps = true;
	// path: follow both ways at glass the camera sees (mrt-168, gpu/shared/glass_split.h)
	bool       glassSplit = true;
	// path: light samples for rough mirrors, `gloss` (mrt-184, path.cc roughMirror)
	bool       glossLightSamples = false;
	bool       glareWavelengths = false;	// a camera ray's wavelengths compared by the pixel's averaged pattern (mrt-186)
	bool       glareAimed = false;	// the veiling glare's rays aimed at the bright places (mrt-186, glare_aim.h)
	bool       evenLightSamples = false;	// a light's samples leave no strip of it out (sampler.h stratified2D, mrt-184)
	// path: join them to the camera through clear glass balls too (mrt-170, gpu/shared/glass_join.h)
	bool       glassJoin = true;
	// path: join the lamp paths to the camera through glass meshes too (mrt-174, mesh_join.h).
	//  meshJoinOften: how often against the default (buildMeshJoin)
	bool       meshJoin = true;
	double     meshJoinOften = 1.0;
	// path: aim the bounces whose light no lamp path shares by the lamp paths (mrt-179, lamp_paths.h)
	bool       lampAim = false;
	//  meshJoinFill: as many starts a grid cell as it needs (mrt-179)
	bool       meshJoinFill = false;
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

// One emissive triangle (or sphere) for sampling emitters directly (path.cc)
struct Emitter {
	surface_t* surface;
	bool       sphere;
	gmVector3  a, b, c;		// triangle corners; sphere: a = centre, b[0] = radius
	double     area;
	gmVector3  emission;
};
typedef list<Light*> lightList;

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
			return accel->closest(ray, t0, t1, hit, time);
		}

		// the nearest hit on 'only' alone (Accel::closestOn)
		surface_t* checkIntersectionsOn(surface_t* only, ray_t& ray, double t0,
				double t1, hit_t& hit, double time){
			return accel->closestOn(only, ray, t0, t1, hit, time);
		}

		// true if anything blocks 'ray' in [t0,t1] (shadow rays)
		bool occluded(ray_t& ray, double t0, double t1, double time){
			if( accel->occluded(ray, t0, t1, time) ) return true;
			return !tracedLights.empty() && lightBlocks( ray, t0, t1 );
		}

		// traced lights (Light::isTraced; mrt-86), set by prepareLights() once the
		//  view is read. lightBlocks: does one of them cut the ray in (t0, t1)?
		//  A shadow ray to a point on a light is not stopped by that light: the
		//  light whose surface holds the ray's end (within 1e-3 of t1) is skipped,
		//  since near the panel's plane t is a ratio of two small numbers (and t1 is
		//  shrunk by 1e-6 of itself). nearestLight: the first one on the ray
		void prepareLights( const gmVector3& coi, const gmVector3& eye );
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
		gmVector3 tracePath( ray_t& ray, double time, double camLambda = 0.0, const gmVector3* camBeta = nullptr,
				gmVector3* camSplit = nullptr, gmVector3* camDirect = nullptr, double* camDirectPdf = nullptr,
				const PathLanes* camLanes = nullptr );
		// wavelengths per path in a spectral path-traced scene (mrt-102): 1 or 4
		int spectralLanes( void ) const {
			return spectralOn && settings.integrator == INTEGRATOR_PATH && settings.spectralLanes > 1 ? PathLanes::N : 1; }
		// camDirect (mrt-85, the stars): the emission of a sampled emitter (emitterPdfArea
		//  > 0) the camera ray hits first. starEmitter: a point on the emitters for the
		//  camera's next-event estimation (camera_optics.h starNee), false if there is
		//  none to sample or the scene has fog or volumes (then the camera rays do it all).
		//  camDirectPdf (mrt-92, the glare's MIS): starEmitter's density for camDirect's
		//  point, per steradian from the camera ray's origin (0 when camDirect is 0)
		bool starEmitter( double u0, double u1, double u2, gmVector3& y, gmVector3& ny, double& pdfA, gmVector3& E );
		bool starsSampled( void ) const { return !emitters.empty() && !mediaOn; }
		// mrt-92, the veiling glare's next-event estimation (mray.cc glareDirect): a point y
		//  on the lamps the camera sees directly (the emitters starEmitter samples, and the
		//  traced lights), its radiance toward o at the path's wavelength (0: RGB), and
		//  pdfW its density per steradian from o. glareSelEmit: the emitters' share.
		//  tracePath's camDirect / camDirectPdf give the same for a lamp the camera ray hits.
		bool glareSampled( void ) const {
			return !mediaOn && ( !emitters.empty() || ( !tracedLights.empty() && settings.lightSampling ) ); }
		double glareSelEmit( void ) const;
		bool glareLamp( const gmVector3& o, double lambda, double u0, double u1, double u2,
				gmVector3& y, double& pdfW, gmVector3& Le );
		// glareLampSeen: the first thing a ray from o along the unit w meets, if it is
		//  one of those lamps seen from its front: its radiance toward o and glareLamp's
		//  density for that point (the glare's lamp rays, mray.cc glareDirect)
		bool glareLampSeen( const gmVector3& o, const gmVector3& w, double lambda, double time,
				gmVector3& Le, double& pdfW );
		// a surface the stars sample: in the emitter list (a still sphere or polygon) and
		//  shaded by the path's emission (not Whitted's: NPR or plain materials), so the
		//  camera ray's camDirect and starNee cover the same lamps (gpu_host.cc too)
		bool starSampled( surface_t* s );
		// a camera ray's wavelength from u, and the throughput it starts with: a
		//  spectral scene's (spectral.h cameraWavelength), else hero-wavelength RGB
		//  weights (spectrum.h sampleWavelength), whose mean is (1, 1, 1)
		double cameraWavelength( double u, gmVector3& beta );
		bool isSpectralOn( void ) const { return spectralOn; }
		// collect the emissive surfaces for direct sampling; after read()
		void buildEmitters( void );
		// the wavelengths' density with `lamp_wavelengths` (mrt-185); after the emitters, the
		//  environment and the volumes: it needs to know every light in the scene
		void buildLampDraw( void );
		const spectral::LampDraw* getLampDraw( void ) const { return lampDraw.get(); }
		int numEmitters( void ){ return (int)emitters.size(); }
		// the fog's extent (the scene's bounding box); after read(), if fog is on
		void buildFog( void );
		void buildGlowGrids( void );		// after buildFog (mrt-167)
		int numVolumes( void ){ return (int)volumes.size(); }
		// trace settings.causticPhotons photons into the caustic map (photon.cc);
		//  after the accelerator is set. Off (NULL map) when causticPhotons is 0
		void buildCausticMap( int numThreads, uint64_t seed );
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
		// mrt-179: the tree of where lamp paths come from (null: off); lampAimLearns: they only teach it
		guiding::SDTree* lampAim = nullptr;
		bool lampAimLearns = false;
		// mrt-193: lamp paths' hits, merged with the camera's paths where they see a surface through glass (merge.h)
		merge::Store merges;
		// mrt-197 (blocks.h): a pixel's camera samples, where they differ by block. Every weight that holds
		//  the count asks byBlock.share() or byBlock.count()
		blocks::Table byBlock;
		// builds the accelerator if there is none yet (--gpu); true: it did, and dropAccel is due
		bool ownAccel( void );
		void dropAccel( void );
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
		void buildLampPaths( const LampCam& cam, const optics::LensSystem* lens, const LampGlare& glare, const char* cameraWhyNot );
		void lampSees( const LampCam& cam, const optics::LensSystem* lens, const gmVector3& p, const gmVector3& q, const gmVector3& w,
			LampSeen& at, double& dist, const double* uLambda = nullptr, const LampGlare* glare = nullptr );
		// mrt-181 (lamp_paths.h LensLamps): the lamps seen through the lens; after buildEmitters.
		//  focus: the focus plane's distance (<= 0: infinity)
		void buildLensLamps( const LampCam& cam, const optics::LensSystem* lens, double focus, const char* cameraWhyNot );
		bool lensLampsOn( void ) const { return lensLamps.on; }
		uint64_t lensLampJoins( uint64_t samples ) const { return (uint64_t)std::ceil( lensLamps.perPixel * samples ); }
		double lensLampUnit( double joins ){ lensLamps.start( joins );  return lensLamps.unit; }
		void lensLampShift( uint64_t seed, unsigned long long* shift ) const;	// the picture's: one a coordinate
		void lensLampJoin( uint64_t seed, uint64_t index, LampPicture& out );
		bool lampPathsOn( void ) const { return lamp.on; }
		bool lampPathsEverywhere( void ) const { return lamp.everywhere; }		// mrt-180, 193
		void buildMeshJoin( int threads = 1 );		// after buildLampPaths
		void meshJoinReport( void );	// after the render: how often the lookups found chains
		// after buildLampPaths; samples: the camera's a pixel
		void buildLampImages( double samples, int threads, bool mirror = true );		// mirror: mrt-193, the points go by sharp mirror shares too
		void markLampImages( uint64_t seed, int threads );		// mrt-193: the CPU's, after it and before any camera sample
		bool lampImagesOn( void ) const { return lampImages.on; }
		gmVector3 lampImagePixel( uint64_t seed, size_t pixel );
		void lampImageReport( void );
		// one step of the integer picture of that many lamp paths (LampTracer::start)
		int lampPathsEach( void ) const { return lamp.each; }
		double lampUnit( double paths ){ lamp.start( paths );  return lamp.unit; }
		void lampPath( uint64_t seed, uint64_t index, LampPicture& out );
		void joinBall( int b, const gmVector3& p, int v, const gmVector3& N, const gmVector3& G, double time,
			const std::function<void( const gmVector3&, double, const gmVector3&, ray_t*, size_t )>& add );
		// mrt-169: a metal or layered surface seen from wo (ns: its shading normal on wo's side):
		//  f cos toward wi and the bounce's pdf of wi, as tracePath's evalF and pdfB (path.cc);
		//  false: not shared (a thin film, `layers weighted`). albedo: linear, as the camera sees it
		bool lampLayered( material* m, const gmVector3& albedo, const gmVector3& p, const gmVector3& ns,
			const gmVector3& wo, const gmVector3& wi, gmVector3& fCos, double& pdf );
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
		gmVector3 calcTexColor(surface_t* surface, ray_t& ray, hit_t& hit);

		// Phong. diffuseScale dims the diffuse term (a subsurface material
		//  moves that share of its diffuse into calcSubsurface)
		gmVector3 calcPhongColor(material* surfaceMat, ray_t& ray,
				hit_t& hit, gmVector3 matColor, double time, 
				gmVector3 eye, double diffuseScale = 1.0);

		// subsurface scattering: the diffuse light that enters 'surface'
		//  near the hit and leaves at it (Christensen-Burley profile, probe
		//  rays as in pbrt). Same units as the Phong diffuse term.
		gmVector3 calcSubsurface(surface_t* surface, material* surfaceMat,
				ray_t& ray, hit_t& hit, gmVector3 albedo, double time);

		// subsurface random walk (gpu/shared/sss_walk.h): light enters 'surface' at
		//  po (nOut: its outward normal there), walks inside the medium of colour
		//  albedo and profile width d, and leaves at pi (ni: the normal facing out
		//  of the surface there). T: the throughput (it tends to the albedo on a
		//  thick, flat part). False: the walk was absorbed or lost. ends: for the lamp
		//  paths (mrt-173), its first and last directions and the true face where it
		//  leaves, on ni's side (ok: lampFace has one)
		struct SssEnds { gmVector3 in, out, face; bool ok = false; };
		bool sssWalk(surface_t* surface, const gmVector3& po, const gmVector3& nOut,
				const gmVector3& albedo, const gmVector3& d, double time,
				gmVector3& pi, gmVector3& ni, gmVector3& T, SssEnds* ends = nullptr);

		// direct light reaching point p with normal n: sum over the lights
		//  of color * max(0, n.l) * visibility, ONE shadow ray per light
		//  (a random point on an area light; with stratum >= 0, a jittered
		//  point in grid cell stratum % cells). Used at subsurface probe points.
		gmVector3 directIrradiance(const gmVector3& p, const gmVector3& n,
				double time, int stratum = -1);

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
		gmVector3 sampleEmitter( const gmVector3& p, double u0, double u1, double u2,
				gmVector3& y, gmVector3& ny, double& pdfA, surface_t** which = nullptr );
		double emitterPdfArea( surface_t* s );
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
		std::shared_ptr<spectral::LampDraw> lampDraw;		// null: from the eye's curves
		gmVector3 shellReflectance( surface_t* s, material* m, const gmVector3& p, double cosI, double time );
		bool   shadowThrough( ray_t& ray, double t0, double t1, double time, gmVector3& tr );
		std::vector<double>  emitterCdf;	// by power (area x mean emission)
		double               emitterPower = 0.0;
		// fog (path.cc): on, and the box it fills
		bool   fogOn = false;
		double fogLo[3] = { 0, 0, 0 }, fogHi[3] = { 0, 0, 0 };
		bool   fogSpan( const gmVector3& o, const gmVector3& d, double tMax, double& t0, double& t1 );
		double fogTr( const gmVector3& o, const gmVector3& d, double tMax );
		// nl wavelengths lam[] (nm; 0 = RGB) -> out[0..nl-1]
		void fogInScatter( const gmVector3& p, const gmVector3& d, double g, int depth, bool last, double time,
				int nl, const double* lam, gmVector3* out );
		// bounded uneven media (volume.h): delta tracking for collisions, ratio
		//  tracking for the light through them. mediaTr = fog x volumes
		std::vector<Volume> volumes;
		bool   mediaOn = false;		// fog or any volume
		double volumesTr( const gmVector3& o, const gmVector3& d, double tMax );
		// the glow of the volumes from o to o + tMax d, as it reaches o (`glow_along_ray`);
		//  proxied: also of those with a light_proxy
		gmVector3 volumeGlow( const gmVector3& o, const gmVector3& d, double tMax, bool proxied );
		// `aim_at_glow` (mrt-167, gpu/shared/glow_grid.h): the glowing volumes' grids (empty: off)
		std::vector<mrt::GlowGrid> glowGrids;
		std::vector<std::vector<float>> glowGridData;		// what they point to
		// all the glow a ray from p along wi brings, as a bounce that way would find it
		gmVector3 glowToward( const gmVector3& p, const gmVector3& wi, double time );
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
		//  shared: asks whether they do share it, where only a lookup tells (mesh_join.h); null: they do
		struct MneeFrom { gmVector3 p, ns; bool all = true; int rdepth = 0; gmVector3 lampG; bool lampMirror = false; const std::function<bool()>* shared = nullptr; };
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
		double lensLampShare( int i, const gmVector3& o, const gmVector3& w, const gmVector3& y, const gmVector3& ny ) const;
		double lampDensity( Light* l );
		double lampDensity( surface_t* s );
		// joined to the camera through glass (mesh_join.cc)
		meshjoin::Table meshJoin;
		bool meshStarts( double fx, double fy, std::vector<meshjoin::Start>& out, double* plain = nullptr );
		void fillCell( int i, int j, double one, std::vector<meshjoin::Start>& all );
		bool meshOwns( int i, const gmVector3& D, surface_t* s, double time, const meshjoin::Land& f );
		bool meshJoinable( surface_t* s );
		bool meshChain( double fx, double fy, uint32_t bits, int len, double time, meshjoin::Land& o );
		// a lamp seen through glass alone (lamp_image.cc)
		lampimage::Table lampImages;
		double lampImageWeight( const gmVector3& camDir, double k, double T, double light, bool mirror );
		int glassWays( double fx, double fy, double time, const std::function<void( const lampimage::Way& )>& found );
		bool meshSolve( const meshjoin::Start& w, const gmVector3& D, surface_t* s, double time, meshjoin::Land& o );
		void meshFind( const gmVector3& D, surface_t* s, double time, const std::function<void( const meshjoin::Land&, double, double )>& add );
		double meshSeen( const gmVector3& D, surface_t* s, const gmVector3& camDir, uint64_t key, int len, double time );
		// caustic photon map (photon.cc); NULL = off
		CausticMap* caustics = NULL;
		bool causticFallback = false;
		// the HDR environment (env.h); NULL = off
		EnvMap* env = NULL;
		void tracePhoton( gmVector3 o, gmVector3 d, gmVector3 phi, bool unfold,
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
