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
#if !defined( __CUDACC__ ) || defined( MRT_LAMP_LENS )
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
#include "lamp.h"			// mrt-160: paths from the lamps
#include "lens_lamps.h"		// mrt-181: a lamp the camera sees through its lens
#include "lamp_lens.h"		// mrt-171: ... through the traced lens
#include "lamp_glare.h"		// mrt-189: ... and spread by the camera's glare
#include "glass_join.h"	// mrt-170: and their join to the camera through a glass ball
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
enum { PROC_STOPS = 16 };
struct GpuProcTex {
	int    kind, octaves, axis, nStops;
	float  scale, turbulence, rings, bump;
	float3 offset;
	float  stopT[PROC_STOPS];
	float3 stopC[PROC_STOPS];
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
enum { HATCH_LAMINA_MAX = 8 };
struct GpuHatch {
	int    n;					// laminae (more than HATCH_LAMINA_MAX: the rest dropped, noted)
	double e[HATCH_LAMINA_MAX][4];	// plane coefficients (doubles: the sawtooth of a plane far off)
	double a[HATCH_LAMINA_MAX], c[HATCH_LAMINA_MAX], d[HATCH_LAMINA_MAX];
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

struct GpuMaterial {
	int    kind;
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
	int    starSampled;		// mrt-85: Scene::starSampled (camDirect)
	// metal (also a layered material's metal base)
	int    metal;
	float3 f0;				// as written (decoded on the device like a colour)
	float  ax, ay;
	int    hasTangent, hasBrushCenter;
	float3 tangent, brushCenter;
	// layers (principled.h layer_params)
	int    plastic;
	float  ior;
	float  coat, coatAlpha;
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
	// group A: glass (shared/glass.h), textures and relief (shared/texture.h), caustics (shared/photon.h)
	GpuGlass   glass;
	GpuSurfTex tex;
	int        causticCaster;	// photon.h isCausticCaster
	int        photonStops;		// Whitted-shaded (NPR, unshaded): a photon ends here, unstored
	// mrt-100 traced caustics (photon.h mneeGlass / mneeMirror; programs.cu mneeDirect):
	//  a chain may refract / reflect here; mneeId: the CPU material's number (a glass
	//  vertex stays on its material, as path.cc's Tracer matches it)
	int        mneeGlass, mneeMirror, mneeId;
	// mrt-108: photon.h photonFallbackCaster (a caster the chains cannot solve: its
	//  caustics come from the photon map, LaunchParams::causticFallback)
	int        photonFallback;
};

// one triangle: world-space corners, the face's normal as the CPU stores it (its
// orientation is the emissive / front side), and optional smooth corner normals
struct GpuTriangle {
	float3 v0, v1, v2;
	float3 n;				// the face (plane) normal
	float3 n0, n1, n2;		// corner normals (smooth meshes); valid if smooth
	int    smooth;
	int    surface;			// index into LaunchParams::materials
};

// motion blur (surface.h): a moving surface's time keys over the shutter [0,1], key 0 the
//  identity, blended linearly as surface_t::matrixAtTime. A sphere's keys are
//  [s I | T c - s c] with s = T[0][0] (sphere::intersect moves the centre by T and scales
//  the radius by T[0][0]), linear in T, so blending them blends T as the CPU does
struct GpuMotion {
	int first;		// its first key in LaunchParams::motionKeys (12 floats each, 3 rows of 4)
	int nKeys;		// >= 2
	int turns;		// motion_*: face normals turn with it (time_xform keeps the t = 0 normal)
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
	// traced geometry (scene.h Light::isTraced, mrt-86) and its Dref^2
	int    traced;
	float  refD2;
};

// mrt-100: one caustic mirror primitive a manifold chain may reflect off (path.cc's
//  mneeMirrors): a triangle or a sphere, as a Hit names it, and its bounds
struct GpuMneeMirror {
	unsigned kind, prim;	// HIT_TRIANGLE / HIT_SPHERE, its index in triangles / spheres
	float3   lo, hi;
};

// mrt-100: one glass object a manifold chain is seeded into (path.cc's mneeGlassObjs /
//  Centres / Radii): its bbox centre, half its bbox diagonal, its surface index
struct GpuMneeGlass {
	float3 c;
	float  r;
	int    surf;
};

// mrt-160: paths from the lamps (lamp_paths.h; programs.cu __raygen__lamps), as
//  Scene::buildLampPaths set them up
enum { LAMP_GLASS = 1,		// lampGlass()
	LAMP_AIMED = 2,			// one of the glass objects they aim at (and LAMP_GLASS)
	LAMP_BASE = 4,			// a still Lambertian surface and / or mirror: a path goes on there
	LAMP_MATT = 8,			// and nothing more (no highlight, no subsurface): its matt share may be shared
	LAMP_WAX = 32,			// mrt-173: lampWax(), with `wax_lamp_paths on`: they walk through it (and LAMP_GLOSSY)
	LAMP_MIRROR = 128,		// mrt-180: lampMirror(): with `lamp_paths_everywhere` they are reflected by it
	LAMP_IMAGE_MIRROR = 256,	// (64 is LAMP_JOIN, below) mrt-193: lampImageMirror(): the lamp images' points go by its sharp mirror share (lamp_image.h)
	LAMP_EVEN = 512,		// mrt-193: reliefFree(): no texture tilts its normal, so a lamp path keeps its hit wherever it lands on it:
							//  a walk's exit there may be looked at (path.cc walkLook)
	LAMP_GLOSSY = 16 };		// mrt-169: joined to the camera with its whole f, seen directly only: a highlight
							//  or a random walk's surface (and LAMP_BASE), a bare metal or traced layers
struct GpuLampSurf { int bits;  float pA;  int ball; };		// pA: Scene::lampDensity( surface ); ball: LampTracer::ballOf
struct GpuLampBall { glassjoin::Ball<float3, float> q;  int surf, empty;  float oneIn;  unsigned long long upTo; };		// LampTracer::balls; empty: nothing in it, no lamp either
struct GpuLampLight { int light;  float upTo, pA; };	// LampTracer::lightPower, over its total
typedef lamp::Target<float3, float> GpuLampTarget;
struct GpuLamps {
	int   on;
	int   allGlass;				// LampTracer::allGlass
	lamp::Cam<float3, float> cam;
	const GpuLampSurf*   surf;		// per surface
	const float*         lightPA;	// per light: Scene::lampDensity( light )
	const GpuLampLight*  lights;	// those they start from
	const GpuLampTarget* targets;
	int   numLights, numTargets;
	const GpuLampBall* balls;		// mrt-170: joined to the camera through them (glass_join.h)
	int   numBalls;
	float emitShare;			// the emitters' part of all the lamps' power
	float unit;					// one step of the integer picture
	long long* out;				// the picture: 3 sums a pixel
	unsigned long long first;	// this launch: paths first .. first + launch size
	// mrt-193, the card kept full (programs.cu traceSorted): 1: the threads are put in order by what
	//  their path's next surface is (optixReorder); 0: not (MRT_REORDER=0, to time one against the
	//  other: the picture is the same). The camera's paths read it too. Here, last in the last
	//  member that every program's LaunchParams has, so that nothing before it moves
	int   reorder;
};

// mrt-180, `lamp_paths_everywhere`: for the MRT_LAMP_ALL IRs (and the MRT_LAMP_LENS ones), which have the code of all the other
//  switches too: gloss, split, rough (`gloss_light_samples`): whether the picture has those on
struct GpuLampAll { float aimShare;  int gloss, split, rough;  float each; };		// LampTracer::aimShare, each
// mrt-193, lamp paths merged with the camera's (merge.h, shared/merge_grid.h), for the MRT_LAMP_ALL IRs: a pass's kept hits,
//  each in the list of its grid cell's bucket. The lamp paths' launches fill it, the camera's launch of the same pass reads it
struct GpuMergeHit {			// merge::Hit
	float3 p;
	float3 wi;					// unit, towards where its light came from
	float3 power;				// its light over |wi . the true face's normal|
	float  kF;					// pA pw pi / (cosL F): lamp::ratio() without the paths' number and `seen`
	float  sX;					// lamp::sampledRatio at the lamp path's first surface (0: glass or a mirror)
	int    surf;
	unsigned bits;				// its number on the lamp path (16 bits), then its level (merge_grid.h, 15 bits), then MERGE_MORE
	int    next;				// the next hit of its bucket (-1: none)
};
static const unsigned MERGE_MORE = 0x80000000u;		// GpuMergeHit::bits: merge::Hit::more (two bounces of the camera's before it: a walk's and its exit's)
enum { MERGE_ASKED, MERGE_TAKEN, MERGE_CELLS, MERGE_TRIED,		// merge::Store's, for the report
	MERGE_WAX_ASKED, MERGE_WAX_TAKEN,		// of the first two, the looks where a walk through wax came out (MergeAt::walked)
	MERGE_COUNTS };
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
	int    wax;					// merge::Store::wax: the look where a walk through wax comes out (0: MRT_MERGE_WAX=0)
};
// mrt-179, `lamp_aim` (aim.cuh): guiding.h's SNode, QNode, by leaf the root of its tree (-1: no light learnt)
enum { AIM_RAYS = 16,			// path.cc's
	AIM_FAN_BYTES = 1248 };		// programs.cu's Fan
#define AIM_ALPHA 0.5f			// guiding::ALPHA
struct GpuAimPlace { int child[2], axis, leaf; };
struct GpuAimNode { float sum[4];  int child[4]; };
struct GpuAim {
	int on;
	const GpuAimPlace* places;
	const GpuAimNode*  nodes;
	const int*         roots;
	float3             lo, ext;
	void*              fans;		// one Fan per pixel of the launch
};

// mrt-174: lamp paths joined to the camera through glass meshes (mesh_join.h, mesh_join.cuh):
//  the CPU's table of starts, for the MRT_MESH_JOIN IRs
#ifdef MRT_PARAMS_JOIN
enum { LAMP_JOIN = 64,			// GpuLampSurf::bits: Scene::meshJoinable
	JOIN_BRANCH_BYTES = 200,	// programs.cu's Branch in these IRs
	JOIN_MAX_LEN = 32 };		// meshjoin::FILL_LEN (without mesh_join_fill no start is longer than 12)
enum { JOIN_ASKED, JOIN_FOUND, JOIN_NO_START, JOIN_ANSWERS, JOIN_BY_CAMERA, JOIN_BY_LAMP,
	JOIN_BAD_LAMP, JOIN_BAD_CAMERA, JOIN_COUNTS };		// (MRT_LAMP_ALL) light that is no finite number, or over the lamp film's limit	// meshjoin::Counts
struct GpuJoinStart {			// meshjoin::Start
	unsigned long long key;
	float3   p, dp0, dp1;
	float    fx, fy, offx, offy, often;
	unsigned bits;
	int      len, surf;
};
struct GpuJoinNode { float3 lo, hi;  float often;  int left, count; };	// meshjoin::Node
struct GpuJoin {
	const GpuJoinStart* starts;
	const int*          first;		// by grid cell
	const int*          order;
	const GpuJoinNode*  nodes;
	unsigned long long* counts;
	float               cell;
	int                 nx, ny;
};
// mrt-179: a lamp path's trial of one start, put off to a launch of its own (programs.cu joinStep). A few
//  paths have hundreds of them, and all the others of a launch would wait for those. D, d, N, G, beta: the path's
//  vertex, its way in, normals on the lit side, light; f: the matt BSDF there, or a glossy surface's colour
struct GpuJoinJob {
	float3 D, d, N, G, f, beta;
	float  pA, pw, cosL, gi, time, Fx, sX;
	int    surf, start;
	int    next;						// -1: the start is not tried yet; else the earlier start of its cell to ask now
	float3 T, back;						// what the start found (JoinOut)
	float  fx, fy, keep, area;
};
struct GpuJoinQueue {
	const GpuJoinJob* jobs;			// run: each launch index tries one start of its job
	GpuJoinJob*       more;			// where jobs go: a lamp path's new ones, or those with more to ask
	unsigned*         count;			//  ... how many (over `cap`: the rest did not fit, and were done at once)
	unsigned          cap;
	int               run;
};
// mrt-182: lamps seen through glass alone (lamp_image.h), in the same IRs. The points of all the open pixels are
//  one list, cut into jobs of IMAGE_JOB points of one pixel. A launch index (a lane) takes the next job when it is
//  done with one, and stops after `rays` rays, wherever it is: its walk is kept in `lanes`
//  for the next launch. So no launch waits for a point that goes through hundreds of surfaces.
//  mrt-193 (lamp_image.h, the cells): a job is up to IMAGE_JOB points of one cell of one pixel, `parts` jobs a cell, as many
//  points as the cell's mark gives it. In the marking points' launch (marking) a job is IMAGE_JOB of a pixel's
//  markEach, and a find writes its cell's mark and adds no light
enum { IMAGE_BY_CAMERA, IMAGE_BY_POINTS, IMAGE_MISSED, IMAGE_FINDS, IMAGE_MISSES, IMAGE_STRONG, IMAGE_HITS, IMAGE_RAYS, IMAGE_CAM_WEIGHED, IMAGE_POINTS_WEIGHED,
	IMAGE_BY_CAMERA_M, IMAGE_BY_POINTS_M, IMAGE_FINDS_M, IMAGE_HITS_M, IMAGE_COUNTS };	// (_M: by a sharp mirror share, mrt-193)	// lampimage::Counts
enum { IMAGE_FAR = 1000, IMAGE_JOB = 2048, IMAGE_WAITING = 5, IMAGE_LANE_BYTES = 640 };	// IMAGE_FAR: lampimage::FAR
#define IMAGE_FAINT 0.1f		// lampimage::FAINT
struct GpuImages {
	int                 on, run;	// run: this launch is over the points (__raygen__lamps)
	float               n, limit;	// lampimage::Table's
	int                 points, rays;
	unsigned            jobs;		// pixels x jobsEach
	int                 jobsEach;
	const char*         open;		// by pixel
	const int*          pixels;
	unsigned long long* counts;
	unsigned*           state;		// the next job; the lanes still at work after this launch
	char*               lanes;		// IMAGE_LANE_BYTES each; all 0: no job
	float3*             out;		// what each job brings its pixel
	int                 cells, full, few;	// lampimage::Table's: cells a pixel's side, the points of a marked cell and of any other
	int                 parts, markEach, marking;
	unsigned char*      marks;		// by cell, cells x the picture's width in a row; whole before the first camera sample
	int                 mirror;		// mrt-193: the points go by sharp mirror shares too (lampimage::Table::mirror)
	unsigned long long* clocks;		// mrt-199 (MRT_IMAGE_CLOCKS=1, measuring only): IMAGE_CLOCKS counts a lane, in its own row; null: none
	const unsigned*     order;		// mrt-199: the jobs in the order they are dealt, orderCount of them (null: by number, as before), each
	unsigned            orderCount;	//  lane taking the next as it comes, or with rounds, lane i numbers i, i + width, ... of the launch
	int                 rounds;
	int                 reorder;	// mrt-199 (MRT_IMAGE_REORDER=1, to time it): the points' threads put in order between finding a hit and its program
	unsigned*           jobRays;	// mrt-199 (null: not kept): each job's rays, by its number, written as it ends (gpu_host.cc: the counting jobs' order)
	int                 direct;		// mrt-199 (MRT_IMAGE_DIRECT=1, to time it): a lane's state worked on in the lanes' buffer, not a copy (mesh_join.cuh imageRun)
	int                 inlineLights;	// mrt-199 (MRT_IMAGE_INLINE_LIGHTS=1, to time it): the traced lamps' test inlined (mesh_join.cuh imageNearestLight)
	int                 probe;		// mrt-199 (with marking): a probe of the marking jobs' cost, this many points a pixel, one job a pixel, random numbers
									//  of their own, marking nothing: their rays (jobRays) order the marking jobs (gpu_host.cc, MRT_IMAGE_PROBE)
	unsigned*           smLanes;	// mrt-199 (with clocks, measuring only): by SM (%smid & 127), 2 counts: the lanes at work on it now, and the
									//  most at once (the occupancy the card gives the points' raygen); null: not counted	// mrt-199: each point its own random numbers (mesh_join.cuh imagePointSeed), so a job may hold any number of them: jobPoints
	//  points a job (at most IMAGE_JOB), and the light summed by pixel in fixed point (pixelSum, 3 a pixel of `pixels`, units of
	//  2^-32), whole numbers whose sum is the same in any order: the picture is the same for every job size and every order
	int                 jobPoints;
	int                 pointSeed;		// 0: the jobs' random numbers and float sums by job (out), as before (to time one against the other)
	unsigned long long* pixelSum;
};
// mrt-199: what GpuImages::clocks counts, a lane's own (clock64 cycles of the SM it runs on): ALL the whole callable, TRACE
//  traceClosest, LIGHTS the lamps' tests after it, SHADE the rest of imageRay; RAYS its rays; ACTIVE, ACTIVE_TRACE the lanes of
//  its warp that run with it (__activemask) at the top of the loop and after the trace, summed over its rays; CALLS the callable's
//  runs; POINTS the points it ended; HIST + b: points that took 2^b to 2^(b+1) - 1 rays
enum { IMAGE_CLK_ALL, IMAGE_CLK_TRACE, IMAGE_CLK_LIGHTS, IMAGE_CLK_SHADE, IMAGE_CLK_RAYS, IMAGE_CLK_ACTIVE, IMAGE_CLK_ACTIVE_TRACE,
	IMAGE_CLK_CALLS, IMAGE_CLK_POINTS, IMAGE_CLK_HIST, IMAGE_CLOCKS = IMAGE_CLK_HIST + 16 };
// meshjoin::nextKey, with the surface's number
MRT_HD unsigned long long joinKey( unsigned long long key, int surf, bool reflected ){
	unsigned long long z = key * 0x9e3779b97f4a7c15ULL + ( (unsigned long long)surf * 2 + ( reflected ? 1 : 0 ) ) + 1;
	z = ( z ^ ( z >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
	z = ( z ^ ( z >> 27 ) ) * 0x94d049bb133111ebULL;
	return z ^ ( z >> 31 );
}
#endif

// one emissive triangle or sphere (scene.h's Emitter), sampled by power
struct GpuEmitter {
	int    sphere;
	float3 a, b, c;			// triangle corners; sphere: a = centre, b.x = radius
	float3 emission;
	int    star;			// mrt-85: the stars sample it (Scene::starSampled)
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
	int      glareNee;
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
	int    curveInside;		// hair: the strand-inside query is built (programs.cu insideStrand)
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
	float4*           sampleLo;		// adaptive pass 1: each pixel's lowest and highest sample
	float4*           sampleHi;
	float4*           sampleSq;		// adaptive pass 1 (mrt-106): sum of its samples' squares (pilotNoise)
	const unsigned char* refine;	// adaptive pass 2: the pixels that take the rest
	int               shellBase;	// edge shells: their triangles start here (mask 4)
	const GpuMotion*  motions;
	const float*      motionKeys;
	const int*        instBase;		// per instance id: its first primitive in triangles / spheres
	int               hasShells;
	int               inkOn;		// mrt-72: some material draws ink lines (programs.cu inkSample)
	// mrt-100: traced caustics (Scene::buildMnee; programs.cu mneeDirect); 0: off
	int                  mneeOn;
	const GpuMneeMirror* mneeMirrors;
	int                  numMneeMirrors;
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
	// mrt-168: glass_split.h's waiting branches, MAX_WAITING of BRANCH_BYTES per pixel of the
	//  launch. Only the MRT_GLASS_SPLIT IRs and the host have it: the other IRs stay as they
	//  were, and get the struct up to here (gpu_host.cc paramsSize)
#if !defined( __CUDACC__ ) || defined( MRT_GLASS_SPLIT )
	void*                splitPool;
#endif
#ifdef MRT_PARAMS_JOIN
	GpuJoin              join;			// mrt-174, likewise
	GpuImages            lampSeen;		// mrt-182; on == 0: none
	GpuJoinQueue         joinQueue;		// mrt-179
#endif
#ifdef MRT_PARAMS_ALL
	GpuLampAll           lampAll;		// mrt-180, likewise
	GpuAim               aim;			// mrt-179
	GpuMerge             merge;			// mrt-193
#endif
#ifdef MRT_PARAMS_AIM
	GpuCameraAim         camAim;		// mrt-186, likewise
#endif
#ifdef MRT_PARAMS_LENS
	lamp::LensCam<float3, float> lampCam;		// mrt-171, likewise (its Cam is lamp.cam's)
	GpuLensLamps         lensLamps;		// mrt-181
#endif
};

} // namespace mrt

#endif
