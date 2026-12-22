// *****************************************************************************
//    file: gpu/shared/groupc_types.h
// purpose: Feature group C's flat structs (spectral rendering and media), kept
//          apart from types.h so the groups' merges touch types.h in one line:
//            GpuSpectral  spectral.h's curves (the reference white, the RGB
//                         upsampler's bands, lamp spectra, `reflectance` /
//                         `pigment`, `absorption`, fluorescent dyes) in one pool
//            GpuVolume    volume.h's Volume (begin_volume), flattened
//            GpuMedia     the fog and the volumes
// gpu_host.cc fills them from the Scene; shared/spectral.h and shared/volume.h
// read them on the device (and on the host, for the cross-checks).
// *****************************************************************************

#ifndef MRT_GPU_GROUPC_TYPES_H
#define MRT_GPU_GROUPC_TYPES_H

#include "hd.h"
#include "glow_grid.h"	// mrt-167

namespace mrt {

//////////// spectral.h ////////////

enum { SPEC_N = 531 };				// spectral::N: values every 1 nm, 300 .. 830 nm
constexpr float SPEC_LMIN = 300.0f;	// spectral::LMIN

// a fluorescent dye (spectral::Fluorescence): offsets of its curves in the pool
struct GpuFluor {
	int   a, e;			// absorptance, emission band (SPEC_N each)
	int   seg, cum;		// a(l) l per 1 nm segment (SPEC_N), its running integral (SPEC_N + 1)
	float yield;
	int   draw;			// mrt-185: lamp_draw.h's table for the light it takes in, -1 = by a(l) l alone
};

// a material's spectral parts: pool offsets / fluor index, -1 = none
struct GpuMatSpectral {
	int refl;			// `reflectance` or `pigment` (a reflectance curve)
	int absorb;			// `absorption` (sigma_a per scene unit)
	int fluor;			// index into GpuSpectral::fluors
};

struct GpuSpectral {
	int          on;			// Scene::spectralOn: every camera path carries one wavelength
	const float* pool;			// every curve, back to back
	int          white;			// the reference white (6504 K, mean 1)
	int          band[3];		// the upsampler's red, green, blue bands
	float        Minv[9];		// and its matrix (row-major)
	float        k[3];			// the camera's per-channel gains (W comes out 1 1 1)
	int          draw;			// mrt-185, `lamp_wavelengths`: lamp_draw.h's table for the camera, -1 = off
	const int*            lightSpd;		// per light: its spectrum's offset, -1 = an RGB light
	const float3*         lightBase;	// per light: getBase() (`color` before the spectrum's RGB)
	const GpuMatSpectral* mat;			// per material
	const GpuFluor*       fluors;
};

//////////// volume.h ////////////

enum { VOL_BOX = 0, VOL_SPHERE = 1, VOL_TEARDROP = 2 };
enum { VOL_GLOW_STOPS = 8 };
enum { BLACKBODY_N = 1451 };		// spectrum.h BlackbodyTable: every 10 K from 500 K
constexpr float BLACKBODY_T0 = 500.0f, BLACKBODY_DT = 10.0f;

struct GpuVolume {
	int    shape;
	float3 lo, hi, centre;
	float  radius, density;
	float3 albedo;				// as written (sRGB when tone mapped; decoded on the device)
	float  g;
	float3 emission;
	int    emits, lightProxy;
	float  tBase, tTop, tNoise;	// fire (tBase 0 = none)
	int    noise, octaves;
	float  noiseScale, turbulence, threshold;
	float3 offset, stretch;
	float  taperTop, sheetT, sheetW, sheetFill;
	float  edge, heightFalloff, taper;
	float  height, swayX, swayZ, shell;		// teardrop
	float  coneR, coneH, coneDim;
	float3 rim;
	int    nGlow;
	float  glowT[VOL_GLOW_STOPS];
	float3 glowC[VOL_GLOW_STOPS];
};

// mrt-167, `aim_at_glow` (path.cc GlowRay): a ray at the glowing gas from p (o: the start off
//  the surface) along wi, waiting for its path's end. f: throughput x f cos; pdfB: the
//  bounce's density that way (0: none follows); est: about what it can bring
struct GpuGlowRay { float3 p, o, wi, f;  float pdfB, est;  int depth, skip; };
enum { GLOW_WAIT = 8 };		// path.cc's

struct GpuMedia {
	int              on;			// fog or any volume (Scene::mediaOn)
	int              fog;			// Scene::fogOn
	float            fogDensity, fogG;
	float3           fogColor;		// as written (decoded on the device)
	float3           fogLo, fogHi;
	const GpuVolume* volumes;
	int              numVolumes;
	const float*     blackbody;		// BLACKBODY_N x 3 (spectrum.h blackbodyRGB)
	int              glowAlongRay;	// RenderSettings::glowAlongRay, and some volume glows (mrt-187)
	int              numGrids;		// mrt-167: Scene::glowGrids; 0: nothing is aimed at
	const GlowGrid*  grids;
	GpuGlowRay*      glowRays;		// GLOW_WAIT for each pixel of the launch
};

} // namespace mrt

#endif
