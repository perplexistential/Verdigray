// *****************************************************************************
//    file: gpu/shared/types.h
// purpose: The scene as the GPU sees it: plain structs that gpu_host.cc fills from
//          the Scene and copies to the device, and that programs.cu reads. No
//          pointers to host objects, no virtuals: arrays and indices.
//
// Adding a feature (gpu/README.md): put its parameters in GpuMaterial (or a new
// array in LaunchParams), fill them in gpu_host.cc's material export, and read
// them in bsdf.h's Bsdf (the one material-dispatch point).
// *****************************************************************************

#ifndef MRT_GPU_TYPES_H
#define MRT_GPU_TYPES_H

#include "hd.h"
#include "groupc_types.h"	// feature group C: spectra and media
#include "../../camera_optics.h"	// mrt-76: the traced lens, shared with the CPU
// a program whose LaunchParams has a late member has all before it too, so that they stand where the host puts them
// (mrt-209: the motion programs have every member, for camMotion at the end)
#if !defined( __CUDACC__ ) || defined( MRT_LAMP_LENS ) || defined( MRT_MESH_KEYS )
#define MRT_PARAMS_LENS 1		// mrt-171
#endif
#if defined( MRT_PARAMS_LENS ) || defined( MRT_CAMERA_AIM )
#define MRT_PARAMS_AIM 1		// mrt-186
#endif
#if defined( MRT_PARAMS_AIM ) || defined( MRT_LAMP_ALL )
#define MRT_PARAMS_ALL 1		// mrt-180
#endif
#if defined( MRT_PARAMS_ALL ) || defined( MRT_MESH_JOIN )
#define MRT_PARAMS_JOIN 1		// mrt-174
#endif
#ifdef MRT_PARAMS_AIM
#include "../../glare_aim.h"		// mrt-186
#endif
#include "thin_leaf.h"		// mrt-202: the marks of small lights seen by way of sheets and films
#include "lamp.h"			// mrt-160: paths from the lamps
#include "lens_lamps.h"		// mrt-181: a lamp the camera sees through its lens
#include "hair_box.h"		// mrt-206: where a ray can start inside a strand
#include "lamp_lens.h"		// mrt-171: ... through the traced lens
#include "lamp_glare.h"		// mrt-189: ... and spread by the camera's glare
#if !defined( __CUDACC__ ) || defined( MRT_MESH_KEYS )
#include "cam_now.h"		// mrt-209: a camera that moves in the shutter
#endif
#include <optix_types.h>		// OptixTraversableHandle

namespace mrt {

// how a material is shaded on the GPU (bsdf.h dispatches on it)
enum MatKind : int {
	MAT_FLAT = 0,		// no shading: its colour, and the path ends (path.cc's Whitted branch)
	MAT_PHONG = 1,		// Lambertian diffuse + the Phong highlight + a mirror/gloss lobe
	MAT_METAL = 2,		// GGX conductor (microfacet.h)
	MAT_LAYERED = 3,	// plastic / clearcoat / sheen over a diffuse or metal base (principled.h)
	MAT_HAIR = 8,		// a hair fibre (hair_bsdf.h; gpu/shared/hair.h): begin_hair strands only
	MAT_SHEET = 9,		// a thin-walled sheet (`thin_walled on` glass; thin_film.h): reflects or
						//  lets light straight through, no inside (soap bubbles, panes)
	MAT_CLOTH = 10,		// a thin sheet of cloth (`cloth F`; cloth.h): matt toward both sides
};

enum { SHEEN_E_N = 32, SPEC_E_N = 32 };

//////////// group A: surfaces and light paths ////////////

// a dielectric (path.cc's glass branch; shared/glass.h)
struct GpuGlass {
	int    on;				// refract_index > 0 on a dielectric
	float  ior, abbe, blur;	// abbe > 0: dispersion (spectrum.h)
	float3 ext;				// refract_extinct, per unit length
};

// an image on the device (image_texture.h, or a legacy `texture` PPM): w x h RGB, row 0 at v = 1
// an image: level 0 at rgb, and (texture filtering: image_texture::buildPyramid) its
//  mip levels in the same buffer, level l at rgb + off[l], lw[l] x lh[l] texels
enum { MIP_MAX = 16 };
struct GpuImage {
	int w, h;
	const float* rgb;
	int levels;					// 1: no pyramid (texture_filter off, or a legacy PPM)
	int lw[MIP_MAX], lh[MIP_MAX];
	unsigned long long off[MIP_MAX];
};

// procedural_texture.h, flattened (kind as procedural_texture::Kind)
struct GpuProcTex {
	int    kind, octaves, axis, nStops;
	float  scale, turbulence, rings, bump;
	float3 offset;
	const GpuStop* stops;
};

// mrt-194: skin::Table's rows (skin.h), one of LOBE_ROW floats per roughness j / (LOBE_NR - 1)
enum { LOBE_NR = 16, LOBE_ROW = SPEC_E_N + 1 };

// a surface's textures (Scene::surfaceAlbedo); image and proc indices, -1 none
struct GpuSurfTex {
	int   legacy;				// `texture FILE`: sphere or quad mapping, material::getColor(u, v)
	int   colorMap, normalMap;	// UV images (meshes with OBJ vt)
	float normalStrength, uScale, vScale;
	int   roughMap, specMap, slopeMap;	// mrt-194 (material.h): roughness_map, specular_map, bump_roughness's slopes
	int   proc;					// begin_texture
	float objFrame[12];			// world -> object, 3 rows of 4 (surface_t::objectPoint at t = 0)
};

// a triangle's texture data (parallel to the triangles; only when a texture needs it)
struct GpuTriTex {
	float2 uv0, uv1, uv2;
	float3 t0, t1, t2;			// corner tangents (normal maps)
	float  tSign;
	int    hasUV, hasTangent;
	int    quad;				// a legacy `texture` on a 4-corner face: its p0, U, V
	float3 q0, qU, qV;
};

// photon.h's Photon, the same layout (the host's CausticMap balances them)
struct GpuPhoton {
	float pos[3], power[3], dir[3];
	int   axis;
};
// the balanced kd-tree of caustic photons (Jensen's implicit tree: node = median of its range)
struct GpuPhotonMap {
	const GpuPhoton* photons;
	int   n, k;
	float rMax;
};
// one launch of photons from one source (photon.cc Scene::buildCausticMap's emit)
struct GpuPhotonEmit {
	GpuPhoton* out;
	unsigned*  count;		// photons stored so far (may pass capacity: then they were dropped)
	unsigned   capacity;
	int        source;		// < numLights: that light; == numLights: the emitters
	unsigned long long first, perSource;	// this launch: photons first .. first + launch size
	float3     tc;			// the casters' bounding sphere
	float      tr, sceneR;
};

//////////// group D: the Whitted integrator and NPR (scene.cc calcPointColor) ////////////

// hatch_set.h: Leister's laminae and the ring / paper / ink settings
struct GpuLamina { double e[4], a, c, d; };	// e: plane coefficients (doubles: the sawtooth of a plane far off)
struct GpuHatch {
	int    n;					// laminae, all the scene has
	const GpuLamina* laminae;
	double hb, hf;
	int    ring;
	double a0, c0, d0;
	float3 paper;
	float  paperMix;
	int    hasInk;
	float3 ink;
};
// stipple_set.h
struct GpuStipple {
	double   spacing, hb, hf, jitter;
	unsigned seed;
	float3   paper;
	float    paperMix;
	int      hasInk;
	float3   ink;
};
// what calcPointColor reads beyond the path tracer's material
struct GpuWhitted {
	int    shadingOn, reflective, dielectric, metalSamples;
	float3 ambient;
	int    tone;
	float  toneB, toneY, toneAlpha, toneBeta;
	int    edges;
	int    nprEdges;			// mrt-96 material::hasNprEdges: the 2007 edges, or those drawn as ink
	float  edgeWidth;
	float3 edgeColor;
	int    hatch, stipple;		// LaunchParams::hatches / stipples, -1 none
	int    pathWhitted;			// path.cc: Whitted shades it and the path ends (NPR, unshaded)
	int    shellOwner;			// an edge shell (polygon::getEdgePoly): its polygon's surface; else -1
	int    triFirst, triCount;	// a polygon's own triangles, one run (accel.cc's onlyA query; the walk's own faces)
	float  blur;				// a dielectric's (also with refract_index 0)
	float3 ext;
	// mrt-72: banded tone (material.h getToneBands...; 0 = the smooth 2007 tone)
	int    toneBands;
	float  toneThresh[7];
	int    toneLitSet, toneShadowSet;
	float3 toneLit, toneShadow;
	float  rimWidth;			// 0: no rim
	float3 rimColor;
	// mrt-72: ink lines (`edge_pixels`; mray.cc inkSample)
	int    ink;
	float  inkPixels, inkCreaseCos, inkDepth;
};

// GpuMaterial::photonFallback: a caster the chains cannot solve (photon.h), and one that lamp paths refuse too (lamp_paths.h mapsOnly)
enum { PHOTON_FALLBACK = 1, PHOTON_ONLY = 2 };

// GpuMaterial::cures: the light that one interface or one facet lost (mrt-209), each until it is proven: material.h mattWorked, glossFacets, blurFacets
enum { CURE_MATT = 1, CURE_GLOSS = 2, CURE_BLUR = 4, LOOK_WIDE = 8, LOOK_FILM = 16 };		// (LOOK_WIDE: surface.h Look::wide; LOOK_FILM: programs.cu filmByLane)

struct GpuMaterial {
	int    kind;
	int    cures;
	GpuWhitted w;			// group D
	int    motion;			// motion blur: index into LaunchParams::motions; -1: still
	float3 color;			// `color`, as written (sRGB when tone mapped; decoded on the device)
	// Phong
	float3 reflect;			// `reflectivity`, clamped to [0,1] (0 if not reflective)
	float  gloss;
	float  ks;				// `specular` strength
	float  phongExp;
	// mrt-97: the highlight's GGX lobe (microfacet.h): alpha, E(mu) of GGX(F0 0.04), Eavg
	float  specAlpha, specEavg;
	float  specE[SPEC_E_N];
	// mrt-194 (skin.h): the highlight by the lobes' table (LaunchParams::lobeTables + lobeTable;
	//  -1: none): skin's two lobes (the second's alpha = skinA2 x the first's, skinW1 of the
	//  first) with the sheen below as its fuzz, or one lobe whose roughness the maps give
	int    lobeTable, skin;
	float  lobeF0, skinA2, skinW1;
	// emission (any kind)
	int    emits;
	float3 emission;
	float  emitPdfA;		// density of a point on it under emitter sampling (0: not sampled)
	float  emitPdfA0;		// one that moves: the same at t = 0 (lights.h movedPdfA)
	int    starSampled;		// mrt-85: Scene::starSampled (camDirect)
	// metal (also a layered material's metal base)
	int    metal;
	float3 f0;				// as written (decoded on the device like a colour)
	float  ax, ay;
	int    hasTangent, hasBrushCenter;
	float3 tangent, brushCenter;
	// layers (principled.h layer_params)
	int    plastic, seen;
	float  ior;
	float  coat, coatAlpha;
	int    coatThrough, plasticThrough;	// their skins' tables (layered_walk.h Through), beside the lobes' in LaunchParams::lobeTables; -1: none
	float  sheen, sheenTint, sheenAlpha;
	float  sheenE[SHEEN_E_N];
	// hair (hair_bsdf.h's hair_params, converted on the host)
	float3 hairSigmaA;		// per unit fibre radius, linear
	float3 hairAlbedo;		// the denoiser's guide
	float  hairEta, hairBetaM, hairBetaN, hairAlpha;
	// thin film (thin_film.h's thin_film_params): on metal / layered, or the sheet itself
	int    film;
	float  filmD, filmIor, filmNoiseScale, filmNoiseAmount;
	float  refractIndex;	// a sheet without a film: a pane of this index
	float  clothF;			// MAT_CLOTH (cloth.h): the share of the scattered light that goes through
	// the surface's object frame (surface_t::objectPoint at t = 0, an affine map):
	//  object point = objO + objX p.x + objY p.y + objZ p.z
	float3 objO, objX, objY, objZ;
	// subsurface scattering (Scene::calcSubsurface): the share of the diffuse it takes,
	//  the profile width per channel, probe samples per shading point
	float  sss;
	float3 sssRadius;
	int    sssSamples;
	int    sssWalk;		// `subsurface_method random_walk` (the default; sss_walk.h), 0: the profile
	int    sssInst;		// 1: its triangles are also under a walk-only instance (visibility mask 8,
						//  gpu_host.cc), which programs.cu sssWalk traces alone
	float  sssTurn;		// sss_walk.h turnShare (material::getSubsurfaceTurn): the share of a walk's light sent back inside at the surface, 0: none
	// group A: glass (shared/glass.h), textures and relief (shared/texture.h), caustics (shared/photon.h)
	GpuGlass   glass;
	GpuSurfTex tex;
	int        causticCaster;	// photon.h isCausticCaster
	int        photonStops;		// Whitted-shaded (NPR, unshaded): a photon ends here, unstored
	// mrt-100 traced caustics (photon.h mneeGlass / mneeMirror; programs.cu mneeDirect):
	//  a chain may refract / reflect here; mneeId: the CPU material's number (a glass
	//  vertex stays on its material, as path.cc's Tracer matches it)
	int        mneeGlass, mneeMirror, mneeId;
	int        mneeChain;		// CHAIN_*
	// mrt-108: photon.h photonFallbackCaster (a caster the chains cannot solve: its
	//  caustics come from the photon map, LaunchParams::causticFallback)
	int        photonFallback;	// PHOTON_*
};

// one triangle: world-space corners, the face's normal as the CPU stores it (its
// orientation is the emissive / front side), and optional smooth corner normals
struct GpuTriangle {
	float3 v0, v1, v2;
	float3 n;				// the face (plane) normal
	float3 n0, n1, n2;		// corner normals (smooth meshes); valid if smooth
	int    smooth;
	int    surface;			// index into LaunchParams::materials
	int    tie;				// mrt-207: 0, or where LaunchParams::ties lists the faces of other objects that are hit where it lies in them
	float  tieOff;			//  and how far a ray that starts here must be to clear the faces that lie in it and give way to it (0: none)
};

enum { TIE_HEAD = 7 };		// LaunchParams::ties

// motion blur (surface.h): a moving surface's time keys over the shutter [0,1], key 0 the
//  identity, blended linearly as surface_t::matrixAtTime. A sphere's keys are
//  [s I | T c - s c] with s = T[0][0] (sphere::intersect moves the centre by T and scales
//  the radius by T[0][0]), linear in T, so blending them blends T as the CPU does
struct GpuMotion {
	int first;		// its first key in LaunchParams::motionKeys (12 floats each, 3 rows of 4)
	int nKeys;		// >= 2
	int turns;		// surface.h turnsNormals: face normals turn with it (0: they stay as they are)
	int look;		// the motion that what is drawn on it goes with (surface_t::objectPoint): this one, but for a sphere that turns or stretches, whose keys
					//  above are its centre's and radius's alone, one with the whole T
};

// a begin_mesh with vertex keys (mesh.h motion_file): its triangles (triFirst.., one run,
//  in a motion GAS of nKeys keys) at each key, key-major: key k's corners of triangle
//  triFirst + i at LaunchParams::deformVerts[first + 3 (k triCount + i)], and its corner
//  normals at the same place in deformNormals (if smooth). Blended linearly at the ray's
//  time, as polygon::faceAtTime and OptiX's motion triangles do
struct GpuDeform {
	int first, nKeys, triFirst, triCount, smooth;
};

struct GpuSphere {
	float3 center;
	float  radius;
	int    surface;
};

// one segment of a begin_hair strand (hair.cc): a round cubic B-spline over
//  4 control points from `first` (LaunchParams::curvePoints, x y z radius)
struct GpuCurveSeg {
	unsigned first;
	int      strand;		// numbered across all hair blocks (the self-hit rule)
	int      surface;
};

// scene.h's Light, flattened (metal.cc's sampling helpers live in lights.h)
enum LightShape : int { LIGHT_POINT = 0, LIGHT_SPHERE = 1, LIGHT_RECT = 2 };
struct GpuLight {
	int    directional;		// DIR_LIGHT: `direction`; else a positional light
	int    shape;
	float3 position, direction;
	float3 color;			// getColor()
	float3 normal, rectU, rectV;
	float  width, height, radius;
	float  falloffDist;
	int    grid;			// shadow samples are grid x grid at the first hit
	int    spot;
	float3 spotDir;
	float  spotCosOuter, spotCosInner;
	// traced geometry (scene.h Light::isTraced, mrt-86) and the light's strength (scene.h)
	int    traced;
	float  refD2;
	int   stands;		// mrt-206: `geometry off`, and lamp paths leave its ball (scene.h Light::standsIn)
	int   forFire;		// ... it stands for a fire with a light_proxy (scene.h Light::forFire)
};

// mrt-100: one caustic mirror primitive a manifold chain may reflect off (path.cc's
//  mneeMirrors): a triangle or a sphere, as a Hit names it, and its bounds
struct GpuMneeMirror {
	unsigned kind, prim;	// HIT_TRIANGLE / HIT_SPHERE, its index in triangles / spheres
	float3   lo, hi;
};
// Scene::FlatMirror, for each of the first LaunchParams::numMneeFlats of them: where a triangle that stands still would show the lamp
struct GpuMneeFlat {
	float3 a, b, c, n;
	float  R;
};
// GpuMaterial::mneeChain. FLAT: Scene::flatMirror(): the chain keeps a lamp's light by it onto a wide surface. FAINT: and it is too faint for a
//  chain otherwise (no mneeMirror). AT: lampChainAt(), such a surface where the way is wide for it
enum { CHAIN_FLAT = 1, CHAIN_FAINT = 2, CHAIN_AT = 4 };

// mrt-100: one glass object a manifold chain is seeded into (path.cc's mneeGlassObjs /
//  Centres / Radii): its bbox centre, half its bbox diagonal, its surface index
struct GpuMneeGlass {
	float3 c;
	float  r;
	int    surf;
};

// mrt-160: paths from the lamps (lamp_paths.h; programs.cu __raygen__lamps), as
//  Scene::buildLampPaths set them up
// GpuLampSurf::bits. LAMP_BIT( name, at ): the flag 1 << at, and the bit taken: a second flag with it is a name declared twice and does
//  not compile. (Two branches had each taken the next free bit, and git merges that without a word)
#define LAMP_BIT( name, at ) name = 1 << at, LAMP_BIT_TAKEN_##at = at,
enum {
	LAMP_BIT( LAMP_GLASS, 0 )		// LampTracer::passes(): they go through it: clear glass (mrt-207: with relief, or rough by `blur`, too)
	LAMP_BIT( LAMP_AIMED, 1 )		// one of the glass objects they aim at (and LAMP_GLASS)
	LAMP_BIT( LAMP_CLEAR, 12 )		// lampGlass() (and LAMP_GLASS): neither film, relief nor blur: the lamp images' points go through it too
	LAMP_BIT( LAMP_BASE, 2 )		// a Lambertian surface and / or mirror: a path goes on there
	LAMP_BIT( LAMP_MATT, 3 )		// and nothing more (no highlight, no subsurface): its matt share may be shared
	LAMP_BIT( LAMP_WAX, 5 )		// mrt-173: lampWax(): they walk through it (and LAMP_GLOSSY)
	LAMP_BIT( LAMP_MIRROR, 7 )		// mrt-180: lampMirror(): with `lamp_paths_everywhere` they are reflected by it
	LAMP_BIT( LAMP_IMAGE_MIRROR, 8 )	// (64 was LAMP_JOIN, mrt-174) mrt-193: Scene::lampImagePasses(): the lamp images' points go by its mirror share, sharp or (gloss over 0) narrow (lamp_image.h)
	LAMP_BIT( LAMP_IMAGE_BODY, 16 )	// Scene::lampImageBodyOn(): the points go on by a narrow lobe of its body too, in a marked cell (image_body.cuh)
	LAMP_BIT( LAMP_RELIEF, 20 )	// mrt-209: lampReliefMirror(): relief tilts its sharp mirror share, and lamp paths go by that
	LAMP_BIT( LAMP_WALK_LOOK, 21 )	// mrt-209: lampWalkLook(): the lamp paths' hits are collected where the camera's walk through it comes out
	LAMP_BIT( LAMP_IMAGE_GLOW, 14 )	// mrt-211: Scene::lampImageGlow(): a glowing surface that the lamp images' points find
	LAMP_BIT( LAMP_EVEN, 9 )		// mrt-193: reliefFree(): no texture tilts its normal: a mirror share there is lamp paths' too (mrt-207; else LAMP_RELIEF)
	LAMP_BIT( LAMP_ROUGH, 11 )		// mrt-207: lampRough(): its mirror share is rough, and lamp paths go on from it (surface.h RoughMirror)
	LAMP_BIT( LAMP_THIN, 15 )		// mrt-202: lampThinGoes(): the points of lamp_thin.h go through it: a sheet, or clear glass, with a film or without
	LAMP_BIT( LAMP_FROST, 13 )		// mrt-207: lampFrostWide() (and LAMP_GLASS): wide rough glass, where they are joined to a camera that sees it first
	LAMP_BIT( LAMP_FROST_KEPT, 22 )	// lampFrostKept() (and LAMP_FROST): their hits are kept there, for a camera that sees it through clear glass
	LAMP_BIT( LAMP_BODY, 19 )		// mrt-202: lampAnyBody(), in a spectral scene: never taken for one with a black body
	LAMP_BIT( LAMP_PANE, 10 )		// mrt-211: lampPane(): a thin-walled sheet they pass, as MAT_SHEET (no other bit then)
	LAMP_BIT( LAMP_HAIR, 17 )		// mrt-206: lampHair(): a hair where lamp paths are joined and go on (strand.h; no other bit then)
	LAMP_BIT( LAMP_MOVES, 18 )		// mrt-206: it glows, moves, and lamp paths start from it: pA is by its time (Scene::lampDensity)
	LAMP_BIT( LAMP_GLOSSY, 4 )		// mrt-169: joined to the camera with its whole f: a highlight or a random walk's
							//  surface (and LAMP_BASE); without LAMP_BASE a bare metal or traced layers (mrt-202: a path goes on there too)
};
#undef LAMP_BIT
struct GpuLampSurf { int bits;  float pA, pick, pm; };		// pA: Scene::lampDensity( surface ); pick, pm: with LAMP_IMAGE_BODY, lampPlainPick and lampPointPick (lamp_paths.h)
struct GpuLampLight { int light;  float upTo, pA; };	// LampTracer::lightPower, over its total
typedef lamp::Target<float3, float> GpuLampTarget;
typedef lamp::Aim<float3, float> GpuLampAim;
struct GpuLamps {
	int   on;
	int   allGlass;				// LampTracer::allGlass
	lamp::Cam<float3, float> cam;
	const GpuLampSurf*   surf;		// per surface
	const float*         lightPA;	// per light: Scene::lampDensity( light )
	const GpuLampLight*  lights;	// those they start from
	const GpuLampTarget* targets;
	int   numLights, numTargets;
	float emitShare;			// the emitters' part of all the lamps' power
	float unit;					// one step of the integer picture
	long long* out;				// the picture: 3 sums a pixel
	unsigned long long first;	// this launch: paths first .. first + launch size
	// mrt-193, the card kept full (programs.cu traceClosestAs): 1: the threads are put in order by what
	//  their path's next surface is (optixReorder); 0: not (MRT_REORDER=0, to time one against the
	//  other: the picture is the same). The camera's paths read it too. Here, last in the last
	//  member that every program's LaunchParams has, so that nothing before it moves
	int   reorder;
};

// mrt-180, `lamp_paths_everywhere`: for the MRT_LAMP_ALL IRs (and the MRT_LAMP_LENS ones), which have the code of all the other
//  switches too: gloss, split, rough (`gloss_light_samples`): whether the picture has those on
struct GpuLampAll { float aimShare;  int gloss, split, rough;  float each;		// LampTracer::aimShare, each
	float envShare;  float3 envC;  float envR;		// mrt-202: the paths from the environment map: LampTracer::envShare, envC, envR
	int behind;			// mrt-203: LampTracer::behind: the fog's and the volumes' hits are kept for merging
	// mrt-203: the lights without a size (LampTracer::bare): numBare entries of GpuLamps::lights after its numLights,
	//  for the picks from bareFrom on
	float bareFrom;  int numBare;
	// mrt-203: the glowing volumes that lamp paths start in (LampTracer::gas): gasShare of the paths, the picks from gasFrom to
	//  bareFrom; gasProxied: LampTracer's
	float gasFrom, gasShare;  int numGas, gasProxied;  const GlowGrid* gas;
	int spare;		// mrt-207: LampTracer::spare
	// mrt-203: a sun's own targets (LampTracer::sunTargets): numSun entries of GpuLamps::targets after its numTargets; sunAim: LampTracer's
	float sunAim;  int numSun;
	int balls;		// mrt-206: LampTracer::balls, the last ones of the numTargets
	float eyeFog;	// mrt-212: LampTracer::eyeFog
	// mrt-203 (lamp_learn.h): LampTracer::aims, the sky's, the suns' and all others': a tree of numAims nodes, aimed: the share of those paths at one; aimsOn: made
	const GpuLampAim* aims[3];  int numAims[3];  float aimed[3];  int aimsOn[3]; };
// mrt-193, lamp paths merged with the camera's (merge.h, shared/merge_grid.h), for the MRT_LAMP_ALL IRs: a pass's kept hits,
//  each in the list of its grid cell's bucket. The lamp paths' launches fill it, the camera's launch of the same pass reads it
struct GpuMergeHit {			// merge::Hit
	float3 p;
	float3 wi;					// unit, towards where its light came from
	float3 power;				// its light over |wi . the true face's normal|
	float  kF;					// pA pw pi / (cosL F): lamp::ratio() without the paths' number and `seen`; under 0: merge::Hit's
	float  sX;					// lamp::sampledRatio at the lamp path's first surface (0: glass or a mirror); under 0, with GpuMerge::second alone:
								//  0 and merge::Hit::deep, and -sX is merge::Hit::back (MERGE_NO_X2: that is 0)
	int    surf;				// (mrt-203: -1: in the fog, -2 - i: in volume i)
	unsigned bits;				// its number on the lamp path (11 bits: paths have at most RenderSettings::PATH_SAFETY vertices, 2048), then merge::Hit::past (5 bits,
								//  mrt-212), then its level (merge_grid.h, 7 bits), merge::Hit::coloured (1 bit), then merge::Hit::more
								//  (8 bits): how many bounces the camera's path may make up to here, the one here counted (255: or more)
	int    next;				// the next hit of its bucket (-1: none)
	int    pts;					// merge::Hit::pts x 4, 2 more for merge::Hit::fogged (mrt-212) and 1 more for merge::Hit::chained (on rough glass: merge::Hit::outer); MERGE_DYE for pts: merge::Hit::dye
};
enum { MERGE_DYE = -2 };
#define MERGE_NO_X2 1e-30f		// GpuMergeHit::sX
enum { MERGE_V = 2047, MERGE_PAST_AT = 11, MERGE_LEVEL_AT = 16, MERGE_LEVEL = 127, MERGE_COLOURED = 1 << 23, MERGE_MORE_AT = 24 };		// GpuMergeHit::bits
static_assert( MERGE_V + ( 31u << MERGE_PAST_AT ) + ( (unsigned)MERGE_LEVEL << MERGE_LEVEL_AT ) + MERGE_COLOURED + ( 255u << MERGE_MORE_AT ) == 0xffffffffu, "each bit has one owner" );
enum { MERGE_ASKED, MERGE_TAKEN, MERGE_CELLS, MERGE_TRIED,		// merge::Store's, for the report
	MERGE_WAX_ASKED, MERGE_WAX_TAKEN,		// of the first two, the looks where a walk through wax came out (MergeAt::walked)
	MERGE_LATER_ASKED, MERGE_LATER_TAKEN,	// mrt-212: ... and those past narrow surfaces (merge::Store::looksN)
	MERGE_NEAR_ASKED, MERGE_NEAR_LIT,		// mrt-212: merge::Store::joined, joinedLit
	MERGE_RAYS_ASKED, MERGE_RAYS_TAKEN,		// mrt-212: merge::Store::raysN, raysTook
	MERGE_SECOND_ASKED, MERGE_SECOND_TAKEN,	// merge::Store::looks2, took2
	MERGE_LANES_LAYER, MERGE_LANES_BODY, MERGE_LANES_DYE, MERGE_LANES_FOG, MERGE_LANES_RAINBOW,		// mrt-202: LampLaneCounts
	MERGE_COUNTS };
// mrt-212 (near_join.h): merge::Place, a place that a lamp path lit, for the camera's first point to be joined to
struct GpuPlace {
	float3 p, n, face, out;		// (the fog: n the way the light goes, no face)
	float  kF, sX;
	int    owed;				// the light, where a point of the fog still lacks its equi-angular draw's part of sX (-1: none); a surface: -1, or PLACE_DYE:
								//  merge::Place::dye, or PLACE_MIRROR: merge::Place::mirror
	int    med;					// PLACE_SURFACE; -1: the fog; 0..: that volume
	unsigned bits;				// its number on the lamp path, PLACE_LIT: by the lamp itself, merge::Place::past, chained, pts + 1 and fogged, then `more`,
								//  as in GpuMergeHit
	// a surface that is not matt (else surf is -1): Scene::placeSeen reads these. out: the light over its face's cosine then
	int    surf;
	float3 d, b, kd;			// the way the light came, the normal with the relief, the body's colour (merge::Place::kd)
	float  rough, spec, bump;	// what its maps say
};
enum { PLACE_MIRROR = -3, PLACE_DYE = -2, PLACE_SURFACE = -2, PLACE_LIT = 1 << 11, PLACE_PAST_AT = 12, PLACE_CHAINED = 1 << 17, PLACE_PTS_AT = 18, PLACE_PTS = 31, PLACE_FOGGED = 1 << 23 };
enum : unsigned { PLACE_OTHER = 1u << 31 };		// GpuPlaces::path: the place is on the list OTHER
// mrt-212 (merge.h RayTree): the hits in the fog and the volumes, for looks along a camera's whole ray: a tree of boxes that OptiX builds on
//  the card before each pass, a box as wide as the largest radius any ray can look with there (merge_grid.h radius)
struct GpuFogRays {
	int   on;					// LampTracer::fogRays, with merging
	float* box;					// 6 numbers each (OptixAabb), and the hit's number in GpuMerge::hits
	unsigned* hit;
	unsigned* count;			// as GpuMerge's
	unsigned cap;
	OptixTraversableHandle tree;	// 0: no hit there
};
struct GpuPlaces {
	GpuPlace* at;				// (only with ask over 0)
	unsigned* path;				// each place's lamp path, of those that leave places, and PLACE_OTHER; the host puts them in order by list and path, for their
	unsigned* order;			//  threads leave them in any: the same picture each time
	unsigned* count;			// as GpuMerge's
	unsigned cap, num[2];		// num: this pass's on near_join.h's lists, in order[], the first list's first
	unsigned every;				// one lamp path in so many leaves its places, from number `first` on (this pass's first)
	unsigned long long first;
	float ask, K[2], paths;		// merge::Store::ask (0: no such join), K, placePaths
	int   all, mirror;			// merge::Store::nearAll, nearMirror
};
struct GpuMerge {
	GpuMergeHit* hits;			// null: nothing is merged
	unsigned* count;			// kept so far this pass. Over cap: those are lost, and the host traces the pass's
								//  lamp paths again into a larger store (again: without their own picture)
	int*   head;				// a bucket's first hit (-1: none), mask + 1 of them
	unsigned long long* counts;	// MERGE_COUNTS
	unsigned cap, mask;
	float  coef;				// this pass: rad = coef x the camera path's length to its surface
	float  inv0;				// 1 / ( 2 coef ref ): merge_grid.h's levelInv
	float  ref;					// merge::Store::ref
	float3 eye;
	float  paths;				// lamp paths whose hits are kept this pass
	int    again;
	int    widest;				// mrt-212: merge::Store::classes()
	float  second, secondWide;	// the second look (merge.h): FAR_LOOK and WIDE_LOOK; second 0: it is not taken
	float  passTime;			// mrt-206 (Scene's): this pass's time in the shutter, the camera's samples' and the lamp paths'; < 0:
								//  every path draws its own (nothing moves)
	float  passLambda;			// mrt-203 (Scene's): this pass's wavelength for the paths through dispersive glass, nm, and its colour
	float3 passColour;			//  weight; passLambda 0: each draws its own
};

struct RayDiffG {		// a ray's differentials (texfilter.h, texture.h)
	int    valid;
	float3 ox, dx, oy, dy;
};

// mrt-174's IRs (MRT_MESH_JOIN): the join through glass meshes is gone (mrt-193); they keep the lamp images
//  (mrt-182) and the merge's tracking of the glass a camera path is seen through
#ifdef MRT_PARAMS_JOIN
enum { JOIN_BRANCH_BYTES = 240 };	// programs.cu's Branch in these IRs
enum { JOIN_BAD_LAMP, JOIN_BAD_CAMERA, JOIN_COUNTS };		// (MRT_LAMP_ALL) light that is no finite number, or over the lamp film's limit
struct GpuJoin {
	unsigned long long* counts;		// JOIN_COUNTS of them; null: not counted
};
// mrt-182: lamps seen through glass alone (lamp_image.h), in the same IRs. The points of all the open pixels are
//  one list, cut into jobs of points of one pixel. A launch index (a lane) takes the next job when it is
//  done with one, and stops after `rays` rays, wherever it is: its walk is kept in `lanes`
//  for the next launch. So no launch waits for a point that goes through hundreds of surfaces.
//  mrt-193 (lamp_image.h, the cells): a job is up to jobPoints points (mrt-199; at most IMAGE_JOB) of one cell of one pixel,
//  `parts` jobs a cell, as many points as the cell's mark gives it. In the marking points' launch (marking) a job is jobPoints of a pixel's
//  markEach, and a find writes its cell's mark and adds no light
enum { IMAGE_BY_CAMERA, IMAGE_BY_POINTS, IMAGE_MISSED, IMAGE_FINDS, IMAGE_MISSES, IMAGE_STRONG, IMAGE_HITS, IMAGE_RAYS, IMAGE_CAM_WEIGHED, IMAGE_POINTS_WEIGHED,
	IMAGE_BY_CAMERA_M, IMAGE_BY_POINTS_M, IMAGE_FINDS_M, IMAGE_HITS_M,
	IMAGE_BY_CAMERA_S, IMAGE_BY_POINTS_S, IMAGE_FINDS_S, IMAGE_HITS_S,	// (_S: the environment map, mrt-202; its light in 2^-32 units, the camera's over n, or a bright one passes 64 bits)
	IMAGE_CAM_WEIGHED_F, IMAGE_POINTS_WEIGHED_F,	// (mrt-203: _WEIGHED of the two dim, wide ones, _S and _G, in 2^-32 units: a find of theirs may be under 2^-20)
	IMAGE_BY_CAMERA_G, IMAGE_BY_POINTS_G, IMAGE_FINDS_G, IMAGE_HITS_G,	// (_G: glowing surfaces, mrt-211; as _S)
	IMAGE_BY_CAMERA_T, IMAGE_BY_POINTS_T, IMAGE_PARTS, IMAGE_PARTS_LOST, IMAGE_PARTS_CUT,
	IMAGE_BY_POINTS_B, IMAGE_POINTS_WEIGHED_B, IMAGE_HITS_B, IMAGE_COUNTS };	// (glare, mrt-211: of all kinds, turned past TURN_FAR, as _S; the parts given out) (_B: by a body's narrow lobe, in marked cells; as _S)
	// (_M: by a sharp mirror share, mrt-193)	// lampimage::Counts
enum { IMAGE_LOBES = 255 };		// lampimage::LOBES
enum { IMAGE_FAR = 1000, IMAGE_JOB = 2048, IMAGE_WAITING = 5, IMAGE_LANE_BYTES = 864, IMAGE_LANE_SPEC = 1024 };	// IMAGE_FAR: lampimage::FAR
#define IMAGE_FAINT 0.1f		// lampimage::FAINT
#define IMAGE_TURN_FAR 0.99619469809174555f		// lampimage::TURN_FAR
enum { IMAGE_TURN_MOST = 1024 };	// lampimage::TURN_MOST
enum { IMAGE_MARK_BODY = 1, IMAGE_MARK_FULL = 2 };		// lampimage's MARK_BODY, MARK_FULL (GpuImages::marks)
// mrt-202: a light the points through sheets and films look for: a lamp by its number, or -1 and a round part of the sky
struct GpuThinLight { int light;  float3 at;  float sinR; };
// ... a camera sample: where its ray starts, what its light is multiplied by for the picture's sum (before and after a first dispersive glass)
//  n: the pixels that light from before that glass goes to; after it, all is the first one's
struct GpuThinRay { float3 from, before[4], after;  unsigned pixel[4];  int n; };
struct GpuImages {
	int                 on, run;	// run: set by the host for the points' launches; read by nothing since mrt-199 (their own raygen)
	float               n, limit;	// lampimage::Table's
	int                 points, rays;
	unsigned            jobs;		// pixels x jobsEach
	int                 jobsEach;
	const char*         open;		// by pixel: 1, or 2: bodies with narrow lobes alone (lampimage::Table)
	const int*          pixels;
	unsigned long long* counts;
	unsigned*           state;		// the next job; the lanes still at work after this launch
	char*               lanes;		// IMAGE_LANE_BYTES each (a spectral scene: IMAGE_LANE_SPEC); all 0: no job
	unsigned long long* pixelSum;	// mrt-199: the light each pixel (of `pixels`) is brought, 3 a pixel, in fixed point (2^-32 units): whole
									//  numbers add up the same in any order, so the picture is the same for every job size and every order
	int                 cells, full, few;	// lampimage::Table's: cells a pixel's side, the points of a marked cell and of any other
	int                 parts, markEach, marking;
	unsigned char*      marks;		// by cell, cells x the picture's width in a row; whole before the first camera sample
	int                 mirror;		// mrt-193: the points go by mirror shares too (lampimage::Table::mirror; which: LAMP_IMAGE_MIRROR)
	float               skyLeast;	// mrt-202: they collect the environment map (0: no), and a find E, let through T, marks its cell if E > skyLeast share( T )
	float               glowLeast;	// mrt-211: the same for glowing surfaces (LAMP_IMAGE_GLOW)
	unsigned long long* clocks;		// mrt-199 (MRT_IMAGE_CLOCKS=1, measuring only): IMAGE_CLOCKS counts a lane, in its own row; null: none
	const unsigned*     order;		// mrt-199: the jobs in the order they are dealt, orderCount of them (null: by number, as before), each
	unsigned            orderCount;	//  lane taking the next as it comes, or with rounds, lane i numbers i, i + width, ... of the launch
	int                 rounds;
	unsigned*           jobRays;	// mrt-199 (null: not kept): each job's rays, by its number, written as it ends (gpu_host.cc: the counting jobs' order)
	unsigned*           smLanes;	// mrt-199 (with clocks, measuring only): by SM (%smid & 127), 2 counts: the lanes at work on it now, and the
									//  most at once (the occupancy the card gives the points' raygen); null: not counted
	int                 jobPoints;		// mrt-199: points a job (at most IMAGE_JOB): each point has its own random numbers (mesh_join.cuh
										//  imagePointSeed), so the jobs may cut them anywhere
	unsigned long long* turnSum;	// mrt-211 (Scene::lampImageTurn): what the camera's glare turns of the finds, 3 a pixel of the whole picture, in
									//  steps of turnUnit; null: no glare, and no traced lens. pixelSum then has the finds whole, and the host leaves 1 - F of it
	double              turnUnit;	// lampimage::Table::turnUnit
	float               turnPart;	// the most one part brings (x J)
	int                 lens;		// mrt-212 (lampimage::Table::camRay): the points start as the camera's rays do, behind a lens, with diffraction or a lens distortion;
									//  turnSum then also has what a traced lens's colours send to other pixels
	int                 glare;		//  Table::turn: turnSum has the glare's
	int                 disperses;	// mrt-203 (LampTracer's): the points may meet dispersive glass, so each has a wavelength
	// mrt-202 (lamp_thin.h): the marks of small bright lights seen by way of sheets and films, ordered by pixel and way, and by pixel its
	//  first (one more at the end); null: none. The CPU makes them and traces their points: set also where `on` is 0. thinN: samples a pixel
	const thin::Leaf*   thinLeaves;
	const unsigned*     thinAt;
	float               thinN;
	int                 thinTurned;	// glare may have turned the ray: its film point is read off the ray
	// ... behind a lens or with motion (lampthin::Table::views): no marks here. A find of one of these lights brings nothing to the picture: it is
	//  written down with the camera's ray, and the CPU adds its part. rays: by launch index, written before the path starts
	thin::Find*         thinFinds;	// null: not so
	unsigned*           thinCount;
	unsigned            thinCap;
	int                 thinNumLights;
	const GpuThinLight* thinLights;
	GpuThinRay*         thinRays;
	int                 bodies, fullB, markEachB;	// lampimage::Table's: ways by narrow lobes of bodies (LAMP_IMAGE_BODY)
	float               white;		// lampimage::Table's
	int                 maps;		// mrt-209 (material.h reliefPoints): the points read relief and maps where they go on, as the camera does
	RayDiffG*           diffs;		//  ... by the differentials of their ways, 1 + IMAGE_WAITING a lane: the way it is on, then those that wait. null: read at the point itself
									//  (apart from the lanes, whose hot part lies in registers, and only where a scene has such a surface)
};
// mrt-199: what GpuImages::clocks counts, a lane's own (clock64 cycles of the SM it runs on): ALL the whole of imageRun, TRACE
//  traceClosest, LIGHTS the lamps' tests after it, SHADE the rest of imageRay; RAYS its rays; ACTIVE, ACTIVE_TRACE the lanes of
//  its warp that run with it (__activemask) at the top of the loop and after the trace, summed over its rays; CALLS the times imageRun
//  ran (once a launch); POINTS the points it ended; HIST + b: points that took 2^b to 2^(b+1) - 1 rays
enum { IMAGE_CLK_ALL, IMAGE_CLK_TRACE, IMAGE_CLK_LIGHTS, IMAGE_CLK_SHADE, IMAGE_CLK_RAYS, IMAGE_CLK_ACTIVE, IMAGE_CLK_ACTIVE_TRACE,
	IMAGE_CLK_CALLS, IMAGE_CLK_POINTS, IMAGE_CLK_HIST, IMAGE_CLOCKS = IMAGE_CLK_HIST + 16 };
#endif

// mrt-201: lamp paths in a spectral scene (Scene::lampPathAs<true>), for the MRT_LAMP_SPECTRAL IRs. passU:
//  Scene's: this pass's wavelengths for the camera's and the lamp paths; < 0: every path draws its own (nothing merged)
struct GpuLampSpec {
	float4* hitLanes;			// merge::Hit::lane, beside GpuMerge::hits: `power` at each of the pass's wavelengths, over it
	float   passU;
	int     byTop;				// `--top-lane` (lamp.h lanesTop)
	int     dyes;				// mrt-202: Scene::lampDyes in GpuSpectral::pool (lamp_draw.h); < 0: no dyes
	float4* placeLanes;			// merge::Place::lane, beside GpuPlaces::at: `out` at each of them, over it
};

// one emissive triangle or sphere (scene.h's Emitter), sampled by power. A sphere that moves in the
//  shutter is held as it is at t = 0; b.y: 1 + its GpuMotion (0: it is still), read by the motion IRs alone
struct GpuEmitter {
	int    sphere;
	float3 a, b, c;			// triangle corners; sphere: a = centre, b.x = radius, b.y: see above
	float3 emission;
	int    lamps;			// mrt-206: lamp paths start from it (Scene::lampStarts)
	int    star;			// mrt-85: the stars sample it (Scene::starSampled)
	float  lampPA;			// Scene::lampDensity of its surface: over 0: lamp paths start from it
	float  pdfA;			// a point's density on it (at t = 0) as sampleEmitter picks (Scene::emitterPdfArea)
	int    glows;			// its surface has LAMP_IMAGE_GLOW
};

// env.h's EnvMap, flattened: w x h linear RGB, the sampling function and its CDFs
struct GpuEnv {
	int    w, h;
	const float* rgb;		// w * h * 3
	const float* func;		// w * h
	const float* condCdf;	// h rows of w + 1
	const float* margCdf;	// h + 1
	float  funcInt;
	float  intensity;
	float  cosR, sinR;
};

struct GpuCamera {
	unsigned numX, numY;
	float    ru, rv, llu, llv, wr;
	float3   eye, U, V, W;
	float    halfDiag, distortion;
	// the thin lens (mray.cc samplePixel): aperture radius, focus distance, polygon
	//  blades (0: round) and their rotation (radians), the cat's-eye shift
	float    aperture, focusDist, bladeRot, catEye;
	int      blades;
	// mrt-76 (mray.cc Camera): the traced lens, diffraction, the camera's wavelength
	int      traced, diffract, pickLambda;
	float    filmScale, diffD;
	// mrt-85 (mray.cc Camera): four wavelengths per camera ray (hero), the stars'
	//  next-event estimation, film mm per (lambda / D) per nm
	int      hero, stars;
	float    kPsf;
	optics::LensSystem lens;
	const float* psfRow;		// the diffraction table (camera_optics.h samplePsf)
	const float* psfCol;
	int      psfN;
	float    psfPerUnit;
	// mrt-92 (mray.cc Camera): veiling glare, the share of camera samples scattered by
	//  the PSF's wings (0: off; the glare raygens only), the lamps sampled through the
	//  wings (glareNee), and the wings' table (camera_optics.h GlareView)
	float    glareF;
	int      glareNee;		// (bit 2: the environment too, Scene::glareSkyOn)
	const float* glCdf;
	const float* glH;
	const float* glDens;
	int      glN;
	float    glA, glDs;
};

// mray.cc BASE_SAMPLES: the adaptive first pass's samples per pixel
enum { ADAPT_BASE = 4 };

#ifdef MRT_PARAMS_AIM
// mrt-186, `glare_aimed` and `glare_wavelengths` (mray.cc samplePixel)
struct GpuCameraAim {
	const float*     sum;		// glare_aim.h AimView; NULL: off (or the first pass)
	const float*     own;
	float*           share;		// a pixel's far share (aimFarShare), 0 until its first sample
	optics::AimHit*  hits;		// not NULL: the first pass, one ray a pixel into these
	const double*    psfSums;	// camera_optics.h psfPixelDensity; NULL: off
};
#endif

// mrt-181: the lamps the camera sees through its lens (lamp_paths.h LensLamps), joined to their
//  pixels by __raygen__lamps when `joining`
struct GpuLensLamp {
	int    surf, light;			// one of them, the other -1
	float3 c, Le;
	float  r, area;				// area 0: a ball, drawn as its cone
	float  p;
};
struct GpuLensLamps {
	int   on, joining;
	int   numPicks;
	float perPixel, unit;
	const GpuLensLamp* lamps;
	const lenslamps::Pick* picks;
	const int* ofSurf;			// per surface, per light: its number in lamps, or -1
	const int* ofLight;
	long long* out;				// the picture: 3 sums a pixel
	unsigned long long first;	// this launch: joins first .. first + launch size
	unsigned long long shift[lenslamps::DIMS];
};

// mrt-202 (mray.cc lensWide): the light of a camera ray's wavelengths that land in another pixel than its own: integers, as
//  the lamp paths' picture, so the threads' order does not change it; out NULL: each wavelength counts only inside its own pixel
#ifdef MRT_PARAMS_LENS
struct GpuLensWide {
	long long* out;				// 3 sums a pixel, x 1 / unit
	float      unit;
};
#endif

// mrt-209 (noise_samples.h): the samples a pixel takes in this pass; each counts 1 / count. The first is a launch over the
//  picture's rows as ever; the others, the extras, go by a list of the pixels that take them, `listed` of them, a launch for each s
struct GpuNoiseSamples {
	const unsigned char* count;		// NULL: one sample a pixel and pass
	const unsigned*      list;		// NULL: a launch over rows
	unsigned             listed;
	unsigned long long   seed;		// with a list: the picture's own seed, for the sample's place in pixel and shutter (samplePlan)
	unsigned*            had;		// a pixel's extra samples so far: the next one's place in their sequence (a launch counts it up)
	int                  extras;	// the most a pixel can take of them
	float4*              first;		// the light of each pixel's first sample of this pass, whole, by the pixel the camera's ray left FROM
									//  (lensWide lands some of it in others): what the counts are made from. Cleared before each pass
};

// everything a launch reads
struct LaunchParams {
	// output: per-pixel sums over the samples so far (host divides)
	float4*  accum;			// rgb sum, w = samples
	float4*  aovAlbedo;		// rgb sum
	float4*  aovNormal;		// xyz sum
	unsigned rowStart, rowCount;	// this launch's band of rows
	int      sampleIndex;	// k: the camera sample of every pixel in this launch
	int      sampleCount;	// n x n: the pixel's total (noise mode: max_samples)
	// mrt-76 noise-target sampling (mray.cc renderNoiseTarget): refine = the pixels
	//  still sampling; accumA sums the even-numbered samples
	int      noiseMode;
	float4*  accumA;
	// film_grains (mrt-96, film_grains.h FilmSamples): every sample, by where it hit the
	//  film, K x K cells a pixel (rgb sum, w = samples); NULL: not kept
	float4*  filmCells;
	int      filmK;
	unsigned long long seed;
	int      stratify;		// 0: --stratify off; 2: on, with `even_light_samples on`
	int      wantAov;

	GpuCamera cam;
	OptixTraversableHandle handle;

	const GpuMaterial* materials;	// one per scene surface
	const GpuTriangle* triangles;
	const GpuSphere*   spheres;
	const GpuCurveSeg* curveSegs;	// begin_hair strands
	const float4*      curvePoints;
	const GpuLight*    lights;
	int                numLights;
	const GpuEmitter*  emitters;
	const float*       emitterCdf;	// running sum of area x mean emission
	int                numEmitters;
	float              emitterPower;
	GpuEnv             env;			// w == 0: none
	int                envVisible;
	int                fireOnce;		// mrt-206: Scene::fireOnce
	int                numStops;		// mrt-206: numLights, or with `--lamps-pass` 0: the lights to ask for a `geometry off` one that a bounce ends at (material.h lampsPass)
	int                numTraced;		// lights with `traced` set (0: none of mrt-86 runs)
	int                lightSampling;	// RenderSettings::lightSampling (0: brute force)

	// render settings (scene.h RenderSettings)
	int    maxBounces;		// RenderSettings::bounceLimit, vertexLimit
	int    maxVertices;
	unsigned* cutPaths;		// not NULL: no max_bounces; the paths the safety limit cut, and the
	float*    cutLeft;		//  throughput they still had (gpu_host.cc reports it)
	float  clampIndirect;
	int    linear;			// tone mapped: colours are decoded from sRGB
	float3 bgBottom, bgTop;	// backgroundToward: -y .. +y
	int    thinShells;		// the scene has thin-walled sheets: shadow rays pass them
	int    reliefPanes;		//  ... and read them by the normal at the hit, with its relief (material.h reliefPanes, Scene::sheetNormal); 0: by the flat face, as before
	int    mattLives;		// mrt-206 (material.h mattLives)
	int    longLives;		// mrt-206 (material.h longLives)
	int    whittedAt;		// mrt-206 (material.h flatFound): Whitted shades the hit tracePath found, and looks for no other
	int    curveInside;		// hair: the strand-inside query is built (programs.cu maybeInsideStrand)
	int    hairTips;		// ... and takes a strand as one body with flat ends (material.h hairTips; programs.cu strandDepth)
	int    numHairBoxes;	// mrt-206: and is asked only for a ray that starts in one of these (hair_box.h)
	HairBox hairBoxes[HAIR_BOXES];
	float  hairFar;			// and a ray that comes to one from farther off is asked for strands from there on (hair_far.h)
	const int* perm;		// procedural_texture.cc's Perlin permutation table (512)

	// group A
	const float*      lambdaW;		// spectrum.h's table: BINS x 3 weights, BINS + 1 cdf (glass.h)
	const float*      lambdaCdf;
	const GpuImage*   images;
	int               texFilter;	// texture_filter on (texfilter.h): ray differentials, filtered lookups
	int               glossCone;	// `gloss_cone on`: gloss / blur jitter in the 2007 cone (else rough GGX, ggx.h)
	int               layersWeighted;	// `layers weighted`: principled.h's sum (else traced, layered_walk.h)
	int               shadingPhong;	// `shading phong`: the Phong highlight (else a GGX lobe, ggx.h)
	const GpuProcTex* procTex;
	const GpuTriTex*  triTex;		// NULL: no triangle needs one
	GpuPhotonMap      caustics;		// n == 0: none
	// photon launches (__raygen__photons; photon.h)
	GpuPhotonEmit     emit;

	// group C (groupc_types.h): spectral paths, the fog and volumes
	GpuSpectral       spectral;		// on == 0: an RGB scene
	int               spectralLanes;	// mrt-102: wavelengths per spectral path (Scene::spectralLanes(): 1 or 4)
	GpuMedia          media;		// on == 0: none

	// group D: the Whitted integrator, NPR, the camera
	int               whitted;		// integrator whitted: castRay per camera sample
	float3            bgW;			// Whitted's background (Scene::currentBG)
	float3            eyeN;			// calcPhongColor's `eye.normalize()` (the eye's POSITION, as in 2007)
	const GpuHatch*   hatches;
	const GpuStipple* stipples;
	float*            aovInk;		// sum of the samples whose first hit is ink
	int               nGrid;		// the scene's n (n x n cells per pixel: mray.cc samplePlan)
	int               adaptive;		// pixel_plan.h's first 4 cells: one per quadrant; two passes
	int               pilot;		// adaptive pass 1 (mrt-104): the pilot's launches (seed = the pilot's;
									//  the host clears what they summed): they only decide
	int               facetsBothEnds;	// `--facets-both-ends` (facets.h). In a gap before the pointer: nothing after it moves
	float4*           sampleLo;		// adaptive pass 1: each pixel's lowest and highest sample
	float4*           sampleHi;
	float4*           sampleSq;		// adaptive pass 1 (mrt-106): sum of its samples' squares (pilotNoise)
	const unsigned char* refine;	// adaptive pass 2: the pixels that take the rest
	int               shellBase;	// edge shells: their triangles start here (mask 4)
	float             mergeLimit;	// `--merge-limit` (surface.h WIDE). In a gap before the pointer: nothing after it moves
	const GpuMotion*  motions;
	const float*      motionKeys;
	const int*        instBase;		// per instance id: its first primitive in triangles / spheres
	int               hasShells;
	int               inkOn;		// mrt-72: some material draws ink lines (programs.cu inkSample)
	// mrt-100: traced caustics (Scene::buildMnee; programs.cu mneeDirect); 0: off
	int                  mneeOn;
	const GpuMneeMirror* mneeMirrors;
	int                  numMneeMirrors;
	const GpuMneeFlat*   mneeFlats;		// the first ones of mneeMirrors
	int                  numMneeFlats;
	const GpuMneeGlass*  mneeGlass;		// per glass object (surface order): the seeds' target
	int                  numMneeGlass;
	int                  mneeDisp;		// mrt-108: Scene::mneeDispersive (an RGB path's chain picks a wavelength)
	int                  mneeRough;		// mrt-108: Scene::mneeRoughGlass (chains draw microfacet normals, PSLOT_MNEE_E/F)
	// mrt-108: Scene::causticFallbackOn (traced, with photonFallback casters): the map
	//  holds only photons whose chain met one, and the path drops only light reached
	//  through such a chain
	int                  causticFallback;
	// mrt-135: begin_mesh vertex keys (mesh.h motion_file), read only by the motion IR
	//  (MRT_MESH_KEYS, gpu_host.cc makePipeline). Last, so the static IR's layout is main's
	const int*           surfDeform;	// per material (surface): index into deforms; -1: none
	const GpuDeform*     deforms;
	const float3*        deformVerts;
	const float3*        deformNormals;
	GpuLamps             lamp;			// mrt-160; on == 0: no lamp paths
	// mrt-194 (hair.h): a `curves` file's colours, r g b per control point (x < 0: that
	//  block has none; NULL: no block has); and the strands' shutter keys: curveKeys > 1:
	//  curvePoints holds that many copies of curvePointCount points, key after key
	const float3*        curveColors;
	int                  curveKeys;
	int                  curvePointCount;
	// mrt-194 (skin.h): skin::Table after skin::Table, each LOBE_NR rows of SPEC_E_N E(mu)
	//  and the row's Eavg
	const float*         lobeTables;
	// mrt-207 (tie_faces.h): at each `tie` the axis it is seen along, TIE_HEAD numbers in all (nu, nv, and as float
	//  bits the grid's corner and cells per length, u then v), then nu nv + 1 places in here: where each cell's
	//  triangles start, opaque ones first, then as listed. NULL: the scene has no such faces
	const int*           ties;
	GpuNoiseSamples      noise;			// mrt-209
	// mrt-168: glass_split.h's waiting branches, MAX_WAITING of BRANCH_BYTES per pixel of the
	//  launch. Only the MRT_GLASS_SPLIT IRs and the host have it: the other IRs stay as they
	//  were, and get the struct up to here (gpu_host.cc paramsSize)
#if !defined( __CUDACC__ ) || defined( MRT_GLASS_SPLIT ) || defined( MRT_MESH_KEYS )
	void*                splitPool;
#endif
#ifdef MRT_PARAMS_JOIN
	GpuJoin              join;			// mrt-174, likewise (mrt-193: what is left, the count of light that is no finite number)
	GpuImages            lampSeen;		// mrt-182; on == 0: none
#endif
#ifdef MRT_PARAMS_ALL
	GpuLampAll           lampAll;		// mrt-180, likewise
	GpuMerge             merge;			// mrt-193
	GpuFogRays           fogRays;		// mrt-212
	GpuPlaces            places;		// mrt-212
#endif
#ifdef MRT_PARAMS_AIM
	GpuCameraAim         camAim;		// mrt-186, likewise
#endif
#ifdef MRT_PARAMS_LENS
	lamp::LensCam<float3, float> lampCam;		// mrt-171, likewise (its Cam is lamp.cam's)
	GpuLensLamps         lensLamps;		// mrt-181
	GpuLensWide          lensWide;		// mrt-202
#endif
#if !defined( __CUDACC__ ) || defined( MRT_LAMP_SPECTRAL ) || defined( MRT_MESH_KEYS )
	GpuLampSpec          lampSpec;		// mrt-201: only the MRT_LAMP_SPECTRAL IRs, the motion IRs and the host have it
#endif
#if !defined( __CUDACC__ ) || defined( MRT_MESH_KEYS )
	GpuCamMotion         camMotion;		// mrt-209, last: only the motion IRs and the host have it
#endif
};

} // namespace mrt

#endif
