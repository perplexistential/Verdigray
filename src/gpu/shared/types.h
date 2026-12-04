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
};

enum { SHEEN_E_N = 32 };

struct GpuMaterial {
	int    kind;
	float3 color;			// `color`, as written (sRGB when tone mapped; decoded on the device)
	// Phong
	float3 reflect;			// `reflectivity`, clamped to [0,1] (0 if not reflective)
	float  gloss;
	float  ks;				// `specular` strength
	float  phongExp;
	// emission (any kind)
	int    emits;
	float3 emission;
	float  emitPdfA;		// density of a point on it under emitter sampling (0: not sampled)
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
	// the surface's object frame (surface_t::objectPoint at t = 0, an affine map):
	//  object point = objO + objX p.x + objY p.y + objZ p.z
	float3 objO, objX, objY, objZ;
	// subsurface scattering (Scene::calcSubsurface): the share of the diffuse it takes,
	//  the profile width per channel, probe samples per shading point
	float  sss;
	float3 sssRadius;
	int    sssSamples;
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
};

// one emissive triangle or sphere (scene.h's Emitter), sampled by power
struct GpuEmitter {
	int    sphere;
	float3 a, b, c;			// triangle corners; sphere: a = centre, b.x = radius
	float3 emission;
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
};

// everything a launch reads
struct LaunchParams {
	// output: per-pixel sums over the samples so far (host divides)
	float4*  accum;			// rgb sum, w = samples
	float4*  aovAlbedo;		// rgb sum
	float4*  aovNormal;		// xyz sum
	unsigned rowStart, rowCount;	// this launch's band of rows
	int      sampleIndex;	// k: the camera sample of every pixel in this launch
	int      sampleCount;	// n x n: the pixel's total
	unsigned long long seed;
	int      stratify;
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

	// render settings (scene.h RenderSettings)
	int    maxBounces;
	float  clampIndirect;
	int    linear;			// tone mapped: colours are decoded from sRGB
	float3 bgBottom, bgTop;	// backgroundToward: -y .. +y
	int    thinShells;		// the scene has thin-walled sheets: shadow rays pass them
	float  curveBack;		// hair: the widest strand's diameter (programs.cu curveInside); 0: no hair
	const int* perm;		// procedural_texture.cc's Perlin permutation table (512)
};

} // namespace mrt

#endif
