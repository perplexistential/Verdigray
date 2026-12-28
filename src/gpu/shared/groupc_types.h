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
	int          shape;			// mrt-202, `--even-sets`: lamp_draw.h loneLane's, -1 = none
	int          eye;			// mrt-202: the table is the eye's own draw, shaped (spectral.h LampDraw::eye)
	int          dyeLanes;		// mrt-202: every lane goes on past a dye's re-emission (spectral.h dyeLanes); 0: the hero alone
	const int*            lightSpd;		// per light: its spectrum's offset, -1 = an RGB light
	const float3*         lightBase;	// per light: getBase() (`color` before the spectrum's RGB)
	const GpuMatSpectral* mat;			// per material
	const GpuFluor*       fluors;
};

//////////// volume.h ////////////

enum { VOL_BOX = 0, VOL_SPHERE = 1, VOL_TEARDROP = 2 };
enum { BLACKBODY_N = 1451 };		// spectrum.h BlackbodyTable: every 10 K from 500 K
constexpr float BLACKBODY_T0 = 500.0f, BLACKBODY_DT = 10.0f;

// a colour at a place t: of a texture's ramp, of a teardrop's glow. Each list is as long as the scene's, in one pool
struct GpuStop { float3 c;  float t; };

struct GpuVolume {
	int    shape;
	float3 lo, hi, centre;
	float  radius, density;
	float3 albedo;				// as written (sRGB when tone mapped; decoded on the device)
	float  g;
	float3 emission;
	int    emits, lightProxy;
	float  tBase, tTop, tNoise;	// fire (tBase 0 = none)
	int    planck;				// Volume::planck
	int    noise, octaves;
	float  noiseScale, turbulence, threshold;
	float3 offset, stretch;
	float  taperTop, sheetT, sheetW, sheetFill;
	float  edge, heightFalloff, taper;
	float  height, swayX, swayZ, shell;		// teardrop
	float  coneR, coneH, coneDim;
	float3 rim;
	int    nGlow;
	const GpuStop* glow;
	int    spd;					// mrt-201: Volume::curve in GpuSpectral::pool (a fire's at tBase), -1: RGB light
};

// mrt-167, `aim_at_glow` (path.cc GlowRay): a ray at the glowing gas from p (o: the start off
//  the surface) along wi, waiting for its path's end. f: throughput x f cos; pdfB: the
//  bounce's density that way (0: none follows); est: about what it can bring
//  mrt-203: s, r, and mrt-211: room: path.cc's (the programs with all of the lamp paths alone)
struct GpuGlowRay { float3 p, o, wi, f;  float pdfB, est;  int depth, skip;  float s, r;  int room;  int in;  float lc; };	// in, lc: path.cc GlowRay's (in: the glass's surface; -1: none)
enum { GLOW_WAIT = 8 };		// path.cc's
// mrt-201: a spectral scene's glow by wavelength (path.cc GlowLanes): n wavelengths, and what each one's light is
//  taken times on its way to the camera; ext: the glass's Beer's law there (0: none, mrt-203). The path's four lanes, and the
//  four its dye takes light in at
struct GpuGlowLanes {
	int n;  float lam[8], ext[8];  float3 w[8];
	MRT_HD void add( float l, float3 x, float e ){ lam[n] = l;  w[n] = x;  ext[n++] = e; }
};

struct GpuMedia {
	int              on;			// fog or any volume (Scene::mediaOn)
	int              fog;			// Scene::fogOn
	float            fogDensity, fogG;
	float3           fogColor;		// as written (decoded on the device)
	float3           fogLo, fogHi;
	const GpuVolume* volumes;
	int              numVolumes;
	// mrt-203, Beer's law (glass_in.h): beerBits: the bits a surface takes in GlassIn; 0: no glass here absorbs (Scene::beerOn).
	//  beerBox: Scene::beerBox, a low and a high corner each, the first about them all
	int              beerBits, numBeerBox;
	const float3*    beerBox;
	unsigned*        beerCut;		// two counts of programs.cu glassesAt's searches: ended at its FACES, at its MET (gpu_host.cc reports them)
	const float*     blackbody;		// BLACKBODY_N x 4 (spectrum.h BlackbodyTable): rgb, lnPeak
	int              glowAlongRay;	// RenderSettings::glowAlongRay, and some volume glows (mrt-187)
	int              hued;			// mrt-201: Scene::glowHued
	int              numGrids;		// mrt-167: Scene::glowGrids; 0: nothing is aimed at
	const GlowGrid*  grids;
	GpuGlowRay*      glowRays;		// GLOW_WAIT for each pixel of the launch
};

} // namespace mrt

#endif
