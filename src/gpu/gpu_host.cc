// *****************************************************************************
//    file: gpu/gpu_host.cc
// purpose: mray --gpu, the host side: copies the Scene into gpu/shared/types.h's
//          flat arrays (GpuSceneBuilder), builds the OptiX acceleration structures
//          (triangles, and spheres as custom primitives, under one instance AS), the
//          pipeline from the embedded programs.cu, and launches one camera sample
//          per pixel at a time, summing on the device. The result lands in mray's
//          own image and AOV buffers; mray then denoises and post-processes as ever.
//
// Plumbing as in the OptiX SDK's optixPathTracer sample (context, module, program
// groups, pipeline, SBT, GAS/IAS builds); nothing here is ours to invent.
//
// Launches: one per camera sample, split into bands of rows when a launch takes
// longer than BAND_SECONDS, so no single kernel nears the Windows display
// watchdog (TDR, 2 s by default) that also applies under WSL2.
//
// Anything in the scene the GPU does not do yet is named once on stderr, with its
// feature group (gpu/README.md), and rendered as its plain base material.
// *****************************************************************************

#include "gpu_render.h"
#include "shared/types.h"
#include "shared/glass_split.h"
#include "shared/hd.h"
#include "shared/glass.h"
#include "shared/glass_in.h"
#include "shared/near_join.h"
#include "shared/photon.h"
#include "shared/surface.h"
#include "launch_size.h"
#include "tie_faces.h"
#include "../surface_pool.h"

#include <cstddef>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>

#include "scene.h"
#include "clock_log.h"
#include "env.h"
#include "hair.h"
#include "procedural_texture.h"
#include "functions.h"
#include "photon.h"
#include "spectrum.h"
#include "spectral.h"
#include "volume.h"
#include "image_texture.h"
#include "texfilter.h"
#include "procedural_texture.h"
#include <array>
#include <atomic>
#include <deque>

#include <algorithm>
#include <cmath>
#include <functional>
#include <chrono>
#include <fcntl.h>
#include <sys/file.h>
#include <limits>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <strings.h>
#include <thread>
#include <unistd.h>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

using std::cerr;
using std::endl;
using namespace mrt;

// programs.cu as OptiX-IR, embedded by the Makefile (xxd -i)
extern "C" unsigned char mrt_programs_ir[];
extern "C" unsigned int mrt_programs_ir_len;
extern "C" unsigned char mrt_programs_motion_ir[];		// programs.cu with MRT_MESH_KEYS (makePipeline)
extern "C" unsigned int mrt_programs_motion_ir_len;
// ... and with the code of a switch, for the pictures that use it: MRT_GLASS_SPLIT (mrt-168)
extern "C" unsigned char mrt_programs_split_ir[], mrt_programs_motion_split_ir[];
extern "C" unsigned int mrt_programs_split_ir_len, mrt_programs_motion_split_ir_len;
// ... and MRT_LAMP_ALL (mrt-180), with all of the lamp paths' (MRT_LAMP_WAX, MRT_LAMP_GLOSS, MRT_MESH_JOIN, MRT_LAMP_LENS,
//  MRT_GLOSS_LIGHTS): every picture with lamp paths runs it (mrt-193: they always go everywhere, and the programs with
//  some of the lamp paths' code alone, `_wax`, `_gloss` and `_join` without `_all`, are gone)
extern "C" unsigned char mrt_programs_split_wax_gloss_join_all_lens_ir[], mrt_programs_motion_split_wax_gloss_join_all_lens_ir[];
extern "C" unsigned int mrt_programs_split_wax_gloss_join_all_lens_ir_len, mrt_programs_motion_split_wax_gloss_join_all_lens_ir_len;
extern "C" unsigned char mrt_programs_split_wax_gloss_join_all_ir[], mrt_programs_motion_split_wax_gloss_join_all_ir[];
// mrt-201: ... in a spectral scene (MRT_LAMP_SPECTRAL)
extern "C" unsigned char mrt_programs_split_wax_gloss_join_all_spec_ir[], mrt_programs_motion_split_wax_gloss_join_all_spec_ir[];
extern "C" unsigned int mrt_programs_split_wax_gloss_join_all_spec_ir_len, mrt_programs_motion_split_wax_gloss_join_all_spec_ir_len;
extern "C" unsigned char mrt_programs_split_wax_gloss_join_all_lens_spec_ir[], mrt_programs_motion_split_wax_gloss_join_all_lens_spec_ir[];		// (mrt-202)
extern "C" unsigned int mrt_programs_split_wax_gloss_join_all_lens_spec_ir_len, mrt_programs_motion_split_wax_gloss_join_all_lens_spec_ir_len;
extern "C" unsigned int mrt_programs_split_wax_gloss_join_all_ir_len, mrt_programs_motion_split_wax_gloss_join_all_ir_len;
// ... and MRT_GLOSS_LIGHTS (mrt-184), with MRT_GLASS_SPLIT
extern "C" unsigned char mrt_programs_split_rough_ir[], mrt_programs_motion_split_rough_ir[];
extern "C" unsigned int mrt_programs_split_rough_ir_len, mrt_programs_motion_split_rough_ir_len;
// ... and MRT_CAMERA_AIM (mrt-186), with MRT_GLASS_SPLIT
extern "C" unsigned char mrt_programs_split_aim_ir[], mrt_programs_motion_split_aim_ir[], mrt_programs_split_rough_aim_ir[], mrt_programs_motion_split_rough_aim_ir[];
extern "C" unsigned int mrt_programs_split_aim_ir_len, mrt_programs_motion_split_aim_ir_len, mrt_programs_split_rough_aim_ir_len, mrt_programs_motion_split_rough_aim_ir_len;
// ... and MRT_LAMP_LENS (mrt-171, 181), with split, wax and gloss: since mrt-193 for the lamps seen through a lens
//  (lens_lamps), and a traced lens's colours each in the pixel they land in, in a picture without lamp paths
extern "C" unsigned char mrt_programs_split_wax_gloss_eye_ir[], mrt_programs_motion_split_wax_gloss_eye_ir[], mrt_programs_split_wax_gloss_eye_lens_ir[], mrt_programs_motion_split_wax_gloss_eye_lens_ir[];
extern "C" unsigned int mrt_programs_split_wax_gloss_eye_ir_len, mrt_programs_motion_split_wax_gloss_eye_ir_len, mrt_programs_split_wax_gloss_eye_lens_ir_len, mrt_programs_motion_split_wax_gloss_eye_lens_ir_len;

static const double BAND_SECONDS = 0.25;
// MRT_GPU_LAUNCH_MS (environment, mrt-179): that limit in milliseconds, at most 1200. Every launch waits for its longest path, so where
//  a few are very long larger launches waste much less. Over 250 the camera's bands get room for more pixels too.
//  How much a launch takes within it: launch_size.h
static double launchMost( void ){
	const char* e = getenv( "MRT_GPU_LAUNCH_MS" );
	return e && atof( e ) > 0.0 ? std::min( 1200.0, std::max( 50.0, atof( e ) ) ) : 1000.0 * BAND_SECONDS;
}
// the most lanes the lamp images' points are traced in (mrt-182, traceImages; each keeps IMAGE_LANE_BYTES on the device).
//  The lanes take the jobs as they come, and a job brings the same whatever lane had it
static const size_t IMAGE_LANES = (size_t)1 << 17;

#define CUDA_CHECK( call ) do{ cudaError_t e_ = ( call ); if( e_ != cudaSuccess ){ \
	cerr << "gpu: " #call " failed: " << cudaGetErrorString( e_ ) << " (" << __FILE__ << ":" << __LINE__ << ")" << endl; \
	return false; } }while( 0 )
#define OPTIX_CHECK( call ) do{ OptixResult r_ = ( call ); if( r_ != OPTIX_SUCCESS ){ \
	cerr << "gpu: " #call " failed: " << optixGetErrorName( r_ ) << " (" << optixGetErrorString( r_ ) << ", " \
	<< __FILE__ << ":" << __LINE__ << ")" << endl; return false; } }while( 0 )

static float3 F3( const gmVector3& v ){ return make_float3( (float)v[0], (float)v[1], (float)v[2] ); }

// a device buffer that frees itself
struct DevBuf {
	void* p = nullptr;
	size_t bytes = 0;
	inline static size_t all = 0;		// bytes in all of them, for the trace: the rest of what the card has in use is OptiX's, CUDA's and other programs'
	~DevBuf(){ if( p ){ cudaFree( p );  all -= bytes; } }
	bool alloc( size_t n ){
		if( p ){ cudaFree( p );  p = nullptr;  all -= bytes; }
		bytes = n;
		if( n == 0 ) return true;
		if( cudaMalloc( &p, n ) != cudaSuccess ){ p = nullptr;  return false; }
		all += n;
		return true;
	}
	template<class T> bool upload( const std::vector<T>& v ){
		if( !alloc( v.size() * sizeof( T ) ) ) return false;
		return v.empty() || cudaMemcpy( p, v.data(), bytes, cudaMemcpyHostToDevice ) == cudaSuccess;
	}
	CUdeviceptr dptr( void ) const { return (CUdeviceptr)p; }
	template<class T> T* as( void ) const { return (T*)p; }
};

///////////// the scene, flattened /////////////////////////////////////////

// a face's triangles: a fan when it is convex (as plane::intersect, the CPU tests a point
//  against the whole polygon, so a concave face must be ear-clipped, not fanned)
static std::vector<std::array<int, 3>> triangulate( const std::vector<gmVector3>& v, const gmVector3& n ){
	const int nv = (int)v.size();
	std::vector<std::array<int, 3>> out;
	auto turn = [&]( int a, int b, int c ){ return dot( cross( v[b] - v[a], v[c] - v[b] ), n ); };
	double sign = 0.0;
	bool convex = true;
	for( int k = 0; k < nv && convex; k++ ){
		const double t = turn( k, ( k + 1 ) % nv, ( k + 2 ) % nv );
		if( fabs( t ) < 1e-14 ) continue;
		if( sign == 0.0 ) sign = t;
		else if( ( t > 0 ) != ( sign > 0 ) ) convex = false;
	}
	if( convex ){
		for( int k = 1; k + 1 < nv; k++ ) out.push_back( { 0, k, k + 1 } );
		return out;
	}
	// ear clipping, in the polygon's own winding (the sign of its area along n)
	double area = 0.0;
	for( int k = 0; k < nv; k++ ) area += dot( cross( v[k], v[( k + 1 ) % nv] ), n );
	const double wind = area >= 0.0 ? 1.0 : -1.0;
	std::vector<int> idx( nv );
	for( int k = 0; k < nv; k++ ) idx[k] = k;
	auto inside = [&]( int p, int a, int b, int c ){
		return wind * turn( a, b, p ) >= 0 && wind * turn( b, c, p ) >= 0 && wind * turn( c, a, p ) >= 0;
	};
	int guard = 0;
	while( idx.size() > 3 && guard++ < 4 * nv * nv ){
		const int m = (int)idx.size();
		bool clipped = false;
		for( int k = 0; k < m && !clipped; k++ ){
			const int a = idx[( k + m - 1 ) % m], b = idx[k], c = idx[( k + 1 ) % m];
			if( wind * turn( a, b, c ) <= 0 ) continue;		// reflex corner
			bool ear = true;
			for( int j : idx )
				if( j != a && j != b && j != c && inside( j, a, b, c ) ){ ear = false;  break; }
			if( !ear ) continue;
			out.push_back( { a, b, c } );
			idx.erase( idx.begin() + k );
			clipped = true;
		}
		if( !clipped ) break;		// degenerate: fan what is left
	}
	for( size_t k = 1; k + 1 < idx.size(); k++ ) out.push_back( { idx[0], idx[k], idx[k + 1] } );
	return out;
}

class GpuSceneBuilder {
	public:
		std::vector<GpuMaterial> materials;
		std::vector<GpuTriangle> triangles;
		std::vector<GpuSphere>   spheres;
		std::vector<GpuCurveSeg> curveSegs;		// begin_hair strands, all blocks
		std::vector<float4>      curvePoints;	// x y z radius
		std::vector<float>       lobeTables;	// mrt-194 (skin.h): LaunchParams::lobeTables
		std::vector<float3>      curveColors;	// mrt-194: `curves` colours, per control point (x < 0: none); empty: no block has any
		// mrt-194: moving strands (hair.h, shutter keys). curveKeys > 1: curvePoints holds
		//  that many copies of curvePointCount points, key after key (finishCurveKeys)
		int                      curveKeys = 1;
		size_t                   curvePointCount = 0;
		std::vector<std::pair<hairSurface*, unsigned>> curveBlocks;		// each block and its first point
		void finishCurveKeys( void );
		std::vector<GpuLight>    lights;
		std::vector<GpuEmitter>  emitters;
		std::vector<float>       emitterCdf;
		float                    emitterPower = 0.0f;
		int                      thinShells = 0;	// any thin-walled sheet (Scene::thinShells)
		// the environment's arrays (pointers into them go to the device)
		GpuEnv                   env{};
		std::vector<float>       envRgb, envFunc, envCond, envMarg;
		// group A: images (gpuRender puts them on the device), solid textures, the
		//  triangles' texture data, the casters' bounds for photons. An image's texels:
		//  the image_texture itself (imageTex, no copy here), or for a legacy PPM
		//  (imageTex NULL) its floats in imageData
		std::vector<GpuImage>            images;
		std::vector<const image_texture*> imageTex;
		std::vector<std::vector<float>>  imageData;
		std::vector<GpuProcTex>          procs;
		std::vector<GpuStop>             procStops, glowStops;		// the procs' ramps, the volumes' glow, each in its owners' order
		std::vector<GpuTriTex>           triTex;		// empty: no triangle needs one
		bool                             wantTriTex = false;
		double                           casterLo[3], casterHi[3], sceneLo[3], sceneHi[3];
		bool                             spectral = false;		// Scene::spectralOn
		// group C (groupc_types.h): the spectral pool and tables, the media
		std::vector<float>               specPool;
		int                              lampDyes = -1;		// GpuLampSpec::dyes
		std::vector<int>                 lightSpd;
		std::vector<float3>              lightBase;
		std::vector<GpuMatSpectral>      matSpec;
		std::vector<GpuFluor>            fluors;
		std::vector<GpuVolume>           volumes;
		std::vector<float3>              beerBox;		// mrt-203: GpuMedia::beerBox
		std::vector<float>               blackbody;
		std::vector<GlowGrid>            glowGrids;		// mrt-167: Scene::gasGrids; pointers set by gpuRender
		std::vector<float>               glowData;		// each one's cdf and rho, one after the other
		GpuSpectral                      spec{};		// pointers set by gpuRender
		GpuMedia                         media{};
		// group D: hatch and stipple blocks (GpuWhitted indexes them)
		std::vector<GpuHatch>            hatches;
		std::vector<GpuLamina>           laminae;		// in the hatches' order
		std::vector<GpuStipple>          stipples;
		// edge lines on polygons: each shell's triangles follow the scene's, from shellBase
		int                              shellBase = 0, numShells = 0;
		// motion blur: per moving surface its keys (GpuMaterial::motion indexes motions).
		//  Triangles and spheres are ordered still first, then each moving surface's together
		//  (edge shells last), so each moving surface is one range under a motion transform
		std::vector<GpuMotion>           motions;
		std::vector<float>               motionKeys;
		std::vector<int>                 ties;		// LaunchParams::ties (tie_faces.h)
		// per surface: a `deforming` mesh (mesh.h), its triangles a run (and a GAS) of their own
		//  (also a mesh with vertex keys, whose run is a motion GAS)
		std::vector<char>                surfDeforming;
		// meshes with vertex keys (motion_file; GpuDeform, GpuMaterial::deform)
		std::vector<GpuDeform>           deforms;
		std::vector<float3>              deformVerts, deformNormals;
		std::vector<int>                 surfDeform;	// per material: index into deforms, -1 (all -1: none)
		int deformOf( int surf ) const { return surf < (int)surfDeform.size() ? surfDeform[surf] : -1; }
		// mrt-100 traced caustics (path.cc buildMnee): the caustic mirror prims and the
		//  glass objects' bbox centres, in surface order
		std::vector<GpuMneeMirror>       mneeMirrors;
		std::vector<GpuMneeFlat>         mneeFlats;
		std::vector<GpuMneeGlass>        mneeGlass;
		// mrt-160: the paths from the lamps (Scene::buildLampPaths); lamps.on == 0: none
		GpuLamps                         lamps;
		bool throughWax = false;		// mrt-173: they walk through wax (PipeSet::wax)
		bool onFromGloss = false;		// mrt-176: they go on from glossy and waxy surfaces (PipeSet::gloss)
		bool everywhere = false;		// mrt-180: they are sent towards everything (PipeSet::all), and how
		GpuLampAll lampAll = { 1.0f, 0, 0, 0, 1.0f, 0.0f, { 0.0f, 0.0f, 0.0f }, 0.0f, 0 };
		lamp::LensCam<float3, float>     lampCam = {};		// mrt-171: they join this lens (PipeSet::lens); lens 0: none
		GpuLensLamps                     lensLamps = {};	// mrt-181 (Scene::buildLensLamps): they need PipeSet::lens too
		std::vector<GpuLensLamp>         lensLamp;
		std::vector<lenslamps::Pick>     lensPick;
		std::vector<int>                 lensOfSurf, lensOfLight;
		std::vector<GpuLampSurf>         lampSurf;
		std::vector<float>               lampLightPA;
		std::vector<GpuLampLight>        lampLights;
		std::vector<GpuLampTarget>       lampTargets;
		std::vector<GpuLampAim>          lampAims;		// mrt-203: LampTracer::aims, one tree after the other
		lampimage::Table                 lampImages;		// mrt-182: Scene::lampImages
		double lightTop = 0.0;			// mrt-202: the brightest radiance of lamps, environment map and glowing gas (its room: lensWide)

		void build( Scene& scene );
		// the card has it: the large arrays go (the numbers and the small ones are still read)
		void sent( void ){
			auto drop = []( auto&... v ){ ( std::decay_t<decltype( v )>().swap( v ), ... ); };
			drop( triangles, triTex, curveSegs, curvePoints, curveColors, deformVerts, deformNormals, ties, imageData, envRgb, envFunc, envCond, envMarg, glowData );
		}
		tieFaces::Kept* tieKept = nullptr;		// --sequence: what the last picture's search for faces in one plane found

		// a feature the GPU does not do yet, and its group (gpu/README.md); warned once
		void note( const std::string& feature, const std::string& group ){ missing.emplace( feature, group ); }

	private:
		std::map<const ::material*, int> mneeIds;		// GpuMaterial::mneeId
		std::map<std::string, std::string> missing;
		std::map<const void*, int> imageIndex;		// image_texture* or a material's texMap
		std::vector<std::pair<polygon*, int>> shells;	// edge shell, its polygon's surface
		int addImage( const image_texture* t );
		// mrt-194 (skin.h): the lobes' tables, each once (lobeTables)
		std::map<const void*, int>       lobeIndex;
		int addLobeTable( const skin::Table* t );
		int addImageEntry( const void* key, const GpuImage& g, const image_texture* t, std::vector<float> rgb );
		int addLegacyImage( ::material* m );
		int addProc( const procedural_texture& t );
		void bound( double* lo, double* hi, const float3& a, float r );
		GpuMaterial exportMaterial( surface_t* s, Scene& scene );
		int addMotion( surface_t* s, const gmVector3* sphereCenter );
		void exportGroupC( Scene& scene );
		int addCurve( const float* v, int n );
		void report( void );
};


int GpuSceneBuilder::addImageEntry( const void* key, const GpuImage& g, const image_texture* t, std::vector<float> rgb ){
	images.push_back( g );
	imageTex.push_back( t );
	imageData.push_back( std::move( rgb ) );
	return imageIndex[key] = (int)images.size() - 1;
}
int GpuSceneBuilder::addLobeTable( const skin::Table* t ){
	auto it = lobeIndex.find( t );
	if( it != lobeIndex.end() ) return it->second;
	for( int j = 0; j < skin::Table::NR; j++ ){
		for( int i = 0; i < SPEC_E_N; i++ ) lobeTables.push_back( (float)t->E[j][i] );
		lobeTables.push_back( (float)t->Eavg[j] );
	}
	return lobeIndex[t] = (int)lobeIndex.size();
}
int GpuSceneBuilder::addImage( const image_texture* t ){
	auto it = imageIndex.find( t );
	if( it != imageIndex.end() ) return it->second;
	GpuImage g;
	memset( &g, 0, sizeof( g ) );
	g.w = t->width();  g.h = t->heightPx();
	g.form = t->texelForm( 0 );  g.formSmall = t->texelForm( 1 );
	g.levels = 1;  g.lw[0] = g.w;  g.lh[0] = g.h;  g.off[0] = 0;
	// texture filtering: the mip pyramid (image_texture::buildPyramid) after level 0
	if( texfilter::enabled ){
		const int L = std::min( (int)MIP_MAX, t->levels() );
		if( t->levels() > MIP_MAX )
			cerr << "gpu: image '" << t->path() << "' has " << t->levels() << " mip levels; the GPU keeps "
				<< MIP_MAX << " (the coarsest are dropped)" << endl;
		for( int l = 1; l < L; l++ ){
			g.lw[l] = t->levelWidth( l );  g.lh[l] = t->levelHeight( l );
			g.off[l] = ( g.off[l - 1] + (size_t)g.lw[l - 1] * g.lh[l - 1] * 3 * ( l == 1 ? g.form : g.formSmall ) + 3 ) & ~(size_t)3;	// whole floats in
		}
		g.levels = L;
	}
	return addImageEntry( t, g, t, {} );
}
int GpuSceneBuilder::addLegacyImage( ::material* m ){
	const gmVector3* t = m->getTexMap();
	const int w = m->getTexWidth(), h = m->getTexHeight();
	if( !t || w <= 0 || h <= 0 ) return -1;
	auto it = imageIndex.find( t );
	if( it != imageIndex.end() ) return it->second;
	std::vector<float> rgb( (size_t)w * h * 3 );
	for( size_t i = 0; i < (size_t)w * h; i++ )
		for( int c = 0; c < 3; c++ ) rgb[3 * i + c] = (float)t[i][c];
	GpuImage g;
	memset( &g, 0, sizeof( g ) );
	g.w = w;  g.h = h;  g.form = g.formSmall = TEXEL_FLOAT;
	g.levels = 1;  g.lw[0] = w;  g.lh[0] = h;
	return addImageEntry( t, g, nullptr, std::move( rgb ) );
}
int GpuSceneBuilder::addProc( const procedural_texture& t ){
	GpuProcTex g;
	memset( &g, 0, sizeof( g ) );
	g.kind = (int)t._kind;  g.octaves = t._octaves;  g.axis = t._axis;
	g.scale = (float)t._scale;  g.turbulence = (float)t._turbulence;  g.rings = (float)t._rings;
	g.bump = (float)t._bump;  g.offset = F3( t._offset );
	g.nStops = (int)t._ramp.size();
	for( const procedural_texture::Stop& s : t._ramp ) procStops.push_back( { F3( s.c ), (float)s.t } );
	procs.push_back( g );
	return (int)procs.size() - 1;
}
void GpuSceneBuilder::bound( double* lo, double* hi, const float3& a, float r ){
	const double v[3] = { a.x, a.y, a.z };
	for( int i = 0; i < 3; i++ ){ lo[i] = std::min( lo[i], v[i] - r );  hi[i] = std::max( hi[i], v[i] + r ); }
}

GpuMaterial GpuSceneBuilder::exportMaterial( surface_t* s, Scene& scene ){
	::material* m = s->getMaterial();
	GpuMaterial g;
	memset( &g, 0, sizeof( g ) );
	const bool npr = m->hasHatches() || m->hasStipple() || m->hasNprEdges() || m->hasToneShadingOn();
	const bool onHair = !strcmp( s->name(), "hair" ) && m->isHair();	// path.cc's onHair
	// group D: what calcPointColor reads (Whitted, and path.cc's Whitted branch)
	{
		GpuWhitted& w = g.w;
		w.shadingOn = m->hasShadingOn();
		w.reflective = m->isReflective();
		w.dielectric = m->isDielectric();
		w.metalSamples = m->getMetal()->samples;
		w.ambient = F3( m->getAmbient() );
		w.tone = m->hasToneShadingOn();
		w.toneB = (float)m->getToneParam_b();  w.toneY = (float)m->getToneParam_y();
		w.toneAlpha = (float)m->getToneParam_alpha();  w.toneBeta = (float)m->getToneParam_beta();
		w.edges = m->hasEdges();
		w.nprEdges = m->hasNprEdges();
		w.edgeWidth = (float)m->getEdgeThickness();
		w.edgeColor = F3( m->getEdgeColor() );
		w.toneBands = m->hasToneShadingOn() ? m->getToneBands() : 0;
		for( int i = 0; i < 7; i++ ) w.toneThresh[i] = (float)m->getToneThresholds()[i];
		w.toneLitSet = m->hasToneLit();  w.toneShadowSet = m->hasToneShadow();
		w.toneLit = F3( m->getToneLit() );  w.toneShadow = F3( m->getToneShadow() );
		w.rimWidth = (float)m->getToneRimWidth();
		w.rimColor = F3( m->getToneRimColor() );
		w.ink = m->hasInkLines();
		w.inkPixels = (float)m->getInkPixels();
		w.inkCreaseCos = (float)m->getInkCreaseCos();
		w.inkDepth = (float)m->getInkDepth();
		w.hatch = w.stipple = -1;
		w.shellOwner = -1;
		g.motion = -1;
		if( m->hasHatches() ){
			hatch_set* hs = m->getHatches();
			GpuHatch H;
			memset( &H, 0, sizeof( H ) );
			H.n = hs->numOfLamina();
			for( int i = 0; i < H.n; i++ ){
				lamina* L = hs->getLamina( i );
				laminae.push_back( { { (*L->_e)[0], (*L->_e)[1], (*L->_e)[2], (*L->_e)[3] }, L->_a, L->_c, L->_d } );
			}
			H.hb = hs->get_hb();  H.hf = hs->get_hf();
			H.ring = hs->hasRing();
			if( H.ring ){ H.a0 = hs->get_a0();  H.c0 = hs->get_c0();  H.d0 = hs->get_d0(); }
			H.paper = F3( hs->getPaperColor() );  H.paperMix = (float)hs->getPaperMix();
			H.hasInk = hs->hasInkColor();  H.ink = F3( hs->getInkColor() );
			hatches.push_back( H );
			w.hatch = (int)hatches.size() - 1;
		}
		if( m->hasStipple() ){
			stipple_set* st = m->getStipple();
			GpuStipple S;
			memset( &S, 0, sizeof( S ) );
			S.spacing = st->getSpacing();  S.hb = st->get_hb();  S.hf = st->get_hf();
			S.jitter = st->getJitter();  S.seed = st->getSeed();
			S.paper = F3( st->getPaperColor() );  S.paperMix = (float)st->getPaperMix();
			S.hasInk = st->hasInkColor();  S.ink = F3( st->getInkColor() );
			stipples.push_back( S );
			w.stipple = (int)stipples.size() - 1;
		}
		w.pathWhitted = !onHair && ( npr || !( m->isMetal() || m->hasShadingOn() || m->isLayered() ) );
		w.blur = (float)m->getBlur();
		w.ext = F3( m->getRefractExtinction() );
	}
	if( onHair )								g.kind = MAT_HAIR;
	else if( m->isMetal() && !m->isLayered() )	g.kind = MAT_METAL;
	else if( m->isLayered() )					g.kind = MAT_LAYERED;
	else if( m->isCloth() && !g.w.pathWhitted )	g.kind = MAT_CLOTH;		// (cloth.h; NPR words: Whitted draws it)
	else if( m->hasShadingOn() )				g.kind = MAT_PHONG;
	else										g.kind = MAT_FLAT;
	// a thin-walled sheet (path.cc's glass branch with `sheet`): reflect or straight through
	//  (group B); every other dielectric is group A's glass
	const bool sheet = g.kind != MAT_FLAT && !onHair && !npr && m->isDielectric() && m->getRefractIndex() > 0.0
		&& m->isThinWalled();
	if( sheet ) g.kind = MAT_SHEET;

	g.color = F3( m->getColor() );
	if( m->isReflective() ){
		gmVector3 R = m->getReflect();
		g.reflect = F3( R );
	}
	g.gloss = (float)m->getGloss();
	g.ks = (float)m->getSpecularStrength();
	g.phongExp = (float)m->getPhongExponent();
	g.specAlpha = (float)m->getSpecAlpha();
	g.specEavg = (float)m->getSpecEavg();
	for( int i = 0; i < SPEC_E_N; i++ )
		g.specE[i] = (float)m->getSpecE()[i];
	// mrt-194 (skin.h): the lobes' table; skin's second lobe and its share
	g.lobeTable = -1;  g.skin = 0;  g.lobeF0 = 0.04f;  g.skinA2 = 1.0f;  g.skinW1 = 1.0f;
	if( g.kind == MAT_PHONG && m->hasLobes() ){
		g.lobeTable = addLobeTable( m->getLobeTable() );
		g.lobeF0 = (float)m->lobeF0();
		if( m->isSkin() ){
			const skin_params* sk = m->getSkin();
			g.skin = 1;  g.skinA2 = (float)( sk->a2 / sk->a1 );  g.skinW1 = (float)sk->w1;
		}
	}
	if( m->hasEmission() ){
		g.emits = 1;
		g.emission = F3( m->getEmission() );
		if( !s->movesWithTime() && scene.emitterPower > 0.0 )
			g.emitPdfA = (float)scene.emitterPdfArea( s );
		if( s->movesWithTime() && !strcmp( s->name(), "sphere" ) ) g.emitPdfA0 = (float)scene.emitterPdfArea( s, 0.0 );
		g.starSampled = scene.starSampled( s );
	}
	metal_params* mp = m->getMetal();
	g.metal = m->isMetal() ? 1 : 0;
	g.f0 = F3( mp->f0 );
	g.ax = (float)mp->ax;  g.ay = (float)mp->ay;
	g.hasTangent = mp->hasTangent;  g.tangent = F3( mp->tangent );
	g.hasBrushCenter = mp->hasBrushCenter;  g.brushCenter = F3( mp->brushCenter );
	layer_params* L = m->getLayers();
	g.plastic = L->plastic;  g.seen = L->seen;
	g.looks = ( m->getFluorescence() && !m->isMetal() && !m->isLayered() ? LOOK_WIDE : 0 );
	g.ior = (float)L->ior;
	g.coat = (float)L->coat;  g.coatAlpha = (float)L->coatAlpha;
	g.coatThrough = m->getCoatThrough() ? addLobeTable( m->getCoatThrough() ) : -1;
	g.plasticThrough = m->getPlasticThrough() ? addLobeTable( m->getPlasticThrough() ) : -1;
	g.sheen = (float)L->sheen;  g.sheenTint = (float)L->sheenTint;  g.sheenAlpha = (float)L->sheenAlpha;
	for( int i = 0; i < SHEEN_E_N && i < (int)L->sheenE.size(); i++ )
		g.sheenE[i] = (float)L->sheenE[i];
	const hair_params* hp = m->getHair();
	g.hairSigmaA = F3( hp->sigmaA() );
	g.hairAlbedo = F3( hp->albedo() );
	g.hairEta = (float)hp->eta;  g.hairBetaM = (float)hp->beta_m;
	g.hairBetaN = (float)hp->beta_n;  g.hairAlpha = (float)hp->alpha;
	const thin_film_params* tf = m->getThinFilm();
	g.film = m->hasThinFilm() ? 1 : 0;
	g.filmD = (float)tf->thickness;  g.filmIor = (float)tf->ior;
	g.filmNoiseScale = (float)tf->noiseScale;  g.filmNoiseAmount = (float)tf->noiseAmount;
	g.refractIndex = (float)m->getRefractIndex();
	g.clothF = (float)m->getCloth()->through;
	// surface_t::objectPoint (t = 0) is affine: its origin and the images of the axes
	const gmVector3 o = s->objectPoint( gmVector3( 0, 0, 0 ), 0.0 );
	g.objO = F3( o );
	g.objX = F3( s->objectPoint( gmVector3( 1, 0, 0 ), 0.0 ) - o );
	g.objY = F3( s->objectPoint( gmVector3( 0, 1, 0 ), 0.0 ) - o );
	g.objZ = F3( s->objectPoint( gmVector3( 0, 0, 1 ), 0.0 ) - o );
	if( sheet ) thinShells = 1;
	if( m->hasSubsurface() ){
		g.sss = (float)m->getSubsurfaceStrength();
		g.sssRadius = F3( m->getSubsurfaceRadius() );
		g.sssSamples = m->getSubsurfaceSamples();
		g.sssWalk = m->subsurfaceWalk() ? 1 : 0;
		g.sssTurn = (float)m->getSubsurfaceTurn();
	}

	// group A: glass and dispersion (path.cc takes the glass branch for shaded materials only)
	g.glass.on = m->isDielectric() && m->getRefractIndex() > 0.0 && !sheet;	// a sheet is B's
	g.glass.ior = (float)m->getRefractIndex();
	g.glass.abbe = m->isDispersive() ? (float)m->getAbbe() : 0.0f;
	g.glass.blur = (float)m->getBlur();
	g.glass.ext = F3( m->getRefractExtinction() );
	g.causticCaster = isCausticCaster( m );
	g.mneeGlass = ::mneeGlass( m ) ? 1 : 0;
	g.mneeMirror = !g.mneeGlass && ::mneeMirror( m ) ? 1 : 0;
	g.mneeChain = ( scene.flatMirror( s ) ? CHAIN_FLAT | ( g.mneeMirror ? 0 : CHAIN_FAINT ) : 0 ) | ( !scene.mneeKept.empty() && lampChainAt( s ) ? CHAIN_AT : 0 );
	g.photonFallback = !photonFallbackCaster( m ) ? 0 : mapsOnly( s ) ? PHOTON_FALLBACK | PHOTON_ONLY : PHOTON_FALLBACK;
	{
		auto it = mneeIds.find( m );
		g.mneeId = it != mneeIds.end() ? it->second : ( mneeIds[m] = (int)mneeIds.size() );
	}
	g.photonStops = npr || !( m->isMetal() || m->hasShadingOn() );
	// textures and relief (Scene::surfaceAlbedo)
	GpuSurfTex& T = g.tex;
	T.legacy = T.colorMap = T.normalMap = T.proc = -1;
	T.roughMap = T.specMap = T.slopeMap = -1;
	if( m->isTextureMapped() ){
		T.legacy = addLegacyImage( m );
		if( T.legacy >= 0 && strcmp( s->name(), "sphere" ) ) wantTriTex = true;
	}
	if( m->usesUVs() ){
		if( image_texture* t = m->getColorMap() )  T.colorMap = addImage( t );
		if( image_texture* t = m->getNormalMap() ) T.normalMap = addImage( t );
		if( image_texture* t = m->getRoughMap() )  T.roughMap = addImage( t );
		if( image_texture* t = m->getSpecMap() )   T.specMap = addImage( t );
		if( image_texture* t = m->getSlopeMap() )  T.slopeMap = addImage( t );
		T.normalStrength = (float)m->getNormalStrength();
		T.uScale = (float)m->getUScale();  T.vScale = (float)m->getVScale();
		wantTriTex = true;
	}
	if( m->hasProcTexture() ){
		T.proc = addProc( *m->getProcTexture() );
		// surface_t::objectPoint (t = 0) is affine: its rows from four points
		const gmVector3 o = s->objectPoint( gmVector3( 0, 0, 0 ), 0.0 );
		for( int c = 0; c < 3; c++ ){
			gmVector3 e( 0, 0, 0 );
			e[c] = 1.0;
			const gmVector3 col = s->objectPoint( e, 0.0 ) - o;
			for( int r = 0; r < 3; r++ ) T.objFrame[4 * r + c] = (float)col[r];
		}
		for( int r = 0; r < 3; r++ ) T.objFrame[4 * r + 3] = (float)o[r];
	}
	return g;
}

// a moving surface's time keys (surface_t::timeKey), as 3 x 4 rows; a sphere's as
//  [s I | T c - s c], s = T[0][0] (see GpuMotion)
int GpuSceneBuilder::addMotion( surface_t* s, const gmVector3* c ){
	const int whole = c && s->turnsNormals() ? addMotion( s, nullptr ) : -1;
	GpuMotion mo;
	mo.look = whole >= 0 ? whole : (int)motions.size();
	mo.first = (int)( motionKeys.size() / 12 );
	mo.nKeys = s->numTimeKeys();
	mo.turns = c ? 0 : s->turnsNormals();
	for( int k = 0; k < mo.nKeys; k++ ){
		const gmMatrix4 T = s->timeKey( k );
		for( int r = 0; r < 3; r++ )
			for( int col = 0; col < 4; col++ ){
				double v;
				if( !c ) v = T[r][col];
				else{
					const double sc = T[0][0];
					if( col < 3 ) v = r == col ? sc : 0.0;
					else{
						double tc = T[r][3];
						for( int j = 0; j < 3; j++ ) tc += T[r][j] * (*c)[j];
						v = tc - sc * (*c)[r];
					}
				}
				motionKeys.push_back( (float)v );
			}
	}
	motions.push_back( mo );
	return (int)motions.size() - 1;
}

void GpuSceneBuilder::build( Scene& scene ){
	spectral = scene.spectralOn;

	for( int a = 0; a < 3; a++ ){
		casterLo[a] = sceneLo[a] = std::numeric_limits<double>::infinity();
		casterHi[a] = sceneHi[a] = -casterLo[a];
	}
	std::vector<GpuTriTex> tt;		// per triangle, kept if any material wants it
	// a keyed mesh's triangle: its corners and corner normals at every key (key-major, 6
	//  float3 per key), by triangle until the sort (keyOf[i] indexes keyData; -1: none)
	std::vector<int> keyOf;
	std::vector<std::vector<float3>> keyData;
	int index = 0, strandBase = 0;
	for( surface_t* s : *scene.getSurfaceList() ){
		const int surf = index++;
		materials.push_back( exportMaterial( s, scene ) );
		const char* kind = s->name();
		const int vkeys = s->numVertexKeys();
		surfDeforming.push_back( !strcmp( kind, "polygon" ) && ( ( (polygon*)s )->isDeforming() || vkeys > 1 ) );
		if( s->movesWithTime() && vkeys <= 1 ){
			gmVector3 c;
			if( !strcmp( kind, "sphere" ) ) c = ( (sphere*)s )->getCenter();
			materials.back().motion = addMotion( s, !strcmp( kind, "sphere" ) ? &c : nullptr );
			if( strcmp( kind, "sphere" ) && strcmp( kind, "polygon" ) )
				note( std::string( "motion blur on a '" ) + kind + "' (drawn where it is at t = 0)", "D" );
		}
		if( !strcmp( kind, "sphere" ) ){
			sphere* sp = (sphere*)s;
			GpuSphere g;
			g.center = F3( sp->getCenter() );
			g.radius = (float)sp->getRadius();
			g.surface = surf;
			spheres.push_back( g );
			bound( sceneLo, sceneHi, g.center, g.radius );
			if( materials.back().causticCaster ) bound( casterLo, casterHi, g.center, g.radius );
		}
		else if( !strcmp( kind, "polygon" ) ){
			polygon* poly = (polygon*)s;
			if( s->getMaterial()->hasEdges() && poly->getEdgePoly() )
				shells.emplace_back( poly->getEdgePoly(), surf );
			for( int f = 0; f < poly->getNumFaces(); f++ ){
				plane* face = poly->getFacePtr( f );
				const int nv = face->getNumVertices();
				if( nv < 3 ) continue;
				const gmVector3 n = face->getNormal();
				const gmVector3* cn = nv == 3 ? face->getCornerNormals() : nullptr;
				// texture data: UVs and tangents (triangles), a legacy texture's quad
				GpuTriTex x;
				memset( &x, 0, sizeof( x ) );
				if( nv == 3 && face->getCornerUVs() ){
					const double* uv = face->getCornerUVs();
					x.has = TRI_UV;
					x.uv0 = make_float2( (float)uv[0], (float)uv[1] );
					x.uv1 = make_float2( (float)uv[2], (float)uv[3] );
					x.uv2 = make_float2( (float)uv[4], (float)uv[5] );
					if( const gmVector3* ct = face->getCornerTangents() ){
						x.has |= TRI_TANGENT;
						x.t0 = F3( ct[0] );  x.t1 = F3( ct[1] );  x.t2 = F3( ct[2] );
						x.tSign = (float)face->getTangentSign();
					}
				}
				if( nv == 4 ){
					gmVector4 p0 = face->getVertex( 0 ), a = face->getVertex( 1 ) - p0, b = face->getVertex( 3 ) - p0;
					x.has = TRI_QUAD;
					x.t0 = F3( FourToThree( &p0 ) );
					x.t1 = F3( FourToThree( &a ) );
					x.t2 = F3( FourToThree( &b ) );
				}
				std::vector<gmVector3> vs( nv );
				for( int k = 0; k < nv; k++ ){ gmVector4 v = face->getVertex( k );  vs[k] = FourToThree( &v ); }
				for( const std::array<int, 3>& tri : triangulate( vs, n ) ){
					GpuTriangle t;
					memset( &t, 0, sizeof( t ) );
					t.v0 = F3( vs[tri[0]] );  t.v1 = F3( vs[tri[1]] );  t.v2 = F3( vs[tri[2]] );
					t.n = F3( n );
					if( cn ){
						t.smooth = 1;
						t.n0 = F3( cn[0] );  t.n1 = F3( cn[1] );  t.n2 = F3( cn[2] );
					}
					t.surface = surf;
					triangles.push_back( t );
					tt.push_back( x );
					keyOf.push_back( -1 );
					if( vkeys > 1 && nv == 3 ){		// a mesh triangle: tri is { 0, 1, 2 }
						std::vector<float3> kd;
						kd.reserve( (size_t)vkeys * 6 );
						for( int k = 0; k < vkeys; k++ ){
							for( int c = 0; c < 3; c++ ) kd.push_back( F3( poly->keyCorner( f, tri[c], k ) ) );
							for( int c = 0; c < 3; c++ ) kd.push_back( cn ? F3( poly->keyCornerNormal( f, tri[c], k ) ) : make_float3( 0, 0, 0 ) );
						}
						keyOf.back() = (int)keyData.size();
						keyData.push_back( std::move( kd ) );
						for( int k = 1; k < vkeys; k++ )		// the scene's bounds over the shutter
							for( int c = 0; c < 3; c++ ) bound( sceneLo, sceneHi, keyData.back()[6 * k + c], 0.0f );
					}
					const bool caster = materials.back().causticCaster;
					for( const float3& v : { t.v0, t.v1, t.v2 } ){
						bound( sceneLo, sceneHi, v, 0.0f );
						if( caster ) bound( casterLo, casterHi, v, 0.0f );
					}
				}
			}
		}
		else if( !strcmp( kind, "hair" ) ){
			// hair.cc's curves as they are: the same control points, radii and segments
			hairSurface* hs = (hairSurface*)s;
			const std::vector<float>* cp = hs->curvePoints();
			const std::vector<unsigned>* seg = hs->curveSegments();
			const std::vector<int>* str = hs->curveSegmentStrands();
			if( !cp || !seg || !str ) continue;		// no strands (built without Embree)
			for( int k = 0; k < std::max( 1, vkeys ); k++ ){		// (gatherAccelPrims)
				double at[2][3];
				if( vkeys > 1 ) hs->keyBounds( k, at[0], at[1] );
				else for( int a = 0; a < 3; a++ ){ at[0][a] = hs->boundsLo()[a];  at[1][a] = hs->boundsHi()[a]; }
				for( const double* b : at ){
					const float3 v = make_float3( (float)b[0], (float)b[1], (float)b[2] );
					bound( sceneLo, sceneHi, v, 0.0f );
					if( materials.back().causticCaster ) bound( casterLo, casterHi, v, 0.0f );
				}
			}
			const unsigned base = (unsigned)curvePoints.size();
			curveBlocks.push_back( std::make_pair( hs, base ) );
			for( size_t k = 0; k + 3 < cp->size(); k += 4 )
				curvePoints.push_back( make_float4( (*cp)[k], (*cp)[k + 1], (*cp)[k + 2], (*cp)[k + 3] ) );
			// a `curves` file's colours (hair.h); blocks without get x = -1
			const std::vector<float>* cc = hs->curveColors();
			if( cc && !cc->empty() ){
				curveColors.resize( base, make_float3( -1.0f, 0.0f, 0.0f ) );
				for( size_t k = 0; k + 2 < cc->size(); k += 3 )
					curveColors.push_back( make_float3( (*cc)[k], (*cc)[k + 1], (*cc)[k + 2] ) );
			}
			if( !curveColors.empty() ) curveColors.resize( curvePoints.size(), make_float3( -1.0f, 0.0f, 0.0f ) );
			for( size_t k = 0; k < seg->size(); k++ ){
				GpuCurveSeg c;
				c.first = base + (*seg)[k];
				c.strand = strandBase + (*str)[k];
				c.surface = surf;
				curveSegs.push_back( c );
			}
			strandBase += hs->numStrands();
		}
		else
			note( std::string( "surface type '" ) + kind + "'", "D" );
	}
	finishCurveKeys();

	// edge lines (polygon::getEdgePoly): the shell, its faces pushed out by the edge width,
	//  shaded with its own material (the edge colour). accel.h: shadow rays see it; a
	//  closest hit takes it only where the ray misses its polygon (programs.cu traceClosest)
	shellBase = (int)triangles.size();
	for( const std::pair<polygon*, int>& sh : shells ){
		GpuMaterial g = exportMaterial( sh.first, scene );
		g.w.shellOwner = sh.second;
		// a shell moves with its owner's motion where that turns the normals (surfaces.cc copies it then; not a shift by time_xform: t-5a2de7)
		if( sh.first->movesWithTime() ) g.motion = addMotion( sh.first, nullptr );
		materials.push_back( g );
		const int surf = (int)materials.size() - 1;
		numShells++;
		for( int f = 0; f < sh.first->getNumFaces(); f++ ){
			plane* face = sh.first->getFacePtr( f );
			const int nv = face->getNumVertices();
			if( nv < 3 ) continue;
			const gmVector3 n = face->getNormal();
			std::vector<gmVector3> vs( nv );
			for( int k = 0; k < nv; k++ ){ gmVector4 v = face->getVertex( k );  vs[k] = FourToThree( &v ); }
			for( const std::array<int, 3>& tri : triangulate( vs, n ) ){
				GpuTriangle t;
				memset( &t, 0, sizeof( t ) );
				t.v0 = F3( vs[tri[0]] );  t.v1 = F3( vs[tri[1]] );  t.v2 = F3( vs[tri[2]] );
				t.n = F3( n );
				t.surface = surf;
				triangles.push_back( t );
				GpuTriTex x;
				memset( &x, 0, sizeof( x ) );
				tt.push_back( x );
				keyOf.push_back( -1 );
				for( const float3& v : { t.v0, t.v1, t.v2 } ) bound( sceneLo, sceneHi, v, 0.0f );
			}
		}
	}

	// still first, then each moving surface's (by motion index); shells after the rest
	{
		auto key = [&]( size_t i ){
			return std::make_pair( (int)i >= shellBase, materials[triangles[i].surface].motion );
		};
		std::vector<size_t> order( triangles.size() );
		for( size_t i = 0; i < order.size(); i++ ) order[i] = i;
		std::stable_sort( order.begin(), order.end(), [&]( size_t a, size_t b ){ return key( a ) < key( b ); } );
		std::vector<GpuTriangle> t2;
		std::vector<GpuTriTex> tt2;
		std::vector<int> k2;
		t2.reserve( triangles.size() );  tt2.reserve( tt.size() );  k2.reserve( keyOf.size() );
		for( size_t i : order ){ t2.push_back( triangles[i] );  tt2.push_back( tt[i] );  k2.push_back( keyOf[i] ); }
		triangles.swap( t2 );  tt.swap( tt2 );  keyOf.swap( k2 );
		std::stable_sort( spheres.begin(), spheres.end(), [&]( const GpuSphere& a, const GpuSphere& b ){
			return materials[a.surface].motion < materials[b.surface].motion;
		} );
	}

	// a polygon that owns an edge shell: its own triangles, one run after the sort (still
	//  surfaces keep their order, a moving one is its own motion run), for the brute loop's
	//  "own faces" query (programs.cu traceClosest)
	for( GpuMaterial& m : materials ){ m.w.triFirst = 0;  m.w.triCount = 0; }
	for( int i = 0; i < shellBase; i++ ){
		GpuWhitted& w = materials[triangles[i].surface].w;
		if( w.triCount == 0 ) w.triFirst = i;
		w.triCount++;
	}

	// faces of two objects in one plane: the opaque one is hit there, else the first listed, as on the CPU
	{
		const auto from = std::chrono::steady_clock::now();
		std::vector<int> motionOf( materials.size() );
		std::vector<char> clear( materials.size() );
		for( size_t i = 0; i < materials.size(); i++ ){
			motionOf[i] = materials[i].motion;
			clear[i] = materials[i].glass.on || materials[i].kind == MAT_SHEET;		// (accel.h isClear)
		}
		std::vector<char> keyed( shellBase );
		for( int i = 0; i < shellBase; i++ ) keyed[i] = keyOf[i] >= 0;
		const tieFaces::Found got = tieFaces::find( triangles, (size_t)shellBase, motionOf, keyed, clear, motions, motionKeys, ties, tieKept );
		const double ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - from ).count();
		if( got.triangles || ms > 100.0 )
			std::cerr << "gpu: faces in one plane: " << got.triangles << " triangles lie in faces of other objects, which are hit there: the opaque one, else the one listed first (at most "
				<< got.most << " to look at), " << ms << " ms"
				<< ( tieKept && tieKept->again ? " (" + std::to_string( tieKept->again ) + " pairs of objects as in the last picture, " + std::to_string( tieKept->searched ) + " searched)" : std::string() ) << std::endl;
	}

	if( wantTriTex ) triTex.swap( tt );

	// keyed meshes: their triangles are one run (still surfaces keep their order), so a
	//  surface's keys are its run's triangles at each key
	for( size_t si = 0; si < materials.size(); si++ ){
		GpuMaterial& m = materials[si];
		if( m.w.triCount <= 0 || m.w.shellOwner >= 0 || keyOf[m.w.triFirst] < 0 ) continue;
		GpuDeform d;
		d.first = (int)deformVerts.size();
		d.nKeys = (int)( keyData[keyOf[m.w.triFirst]].size() / 6 );
		d.triFirst = m.w.triFirst;  d.triCount = m.w.triCount;
		d.smooth = triangles[m.w.triFirst].smooth;
		for( int k = 0; k < d.nKeys; k++ )
			for( int i = d.triFirst; i < d.triFirst + d.triCount; i++ ){
				const std::vector<float3>& kd = keyData[keyOf[i]];
				for( int c = 0; c < 3; c++ ){ deformVerts.push_back( kd[6 * k + c] );  deformNormals.push_back( kd[6 * k + 3 + c] ); }
			}
		surfDeform.resize( materials.size(), -1 );
		surfDeform[si] = (int)deforms.size();
		deforms.push_back( d );
	}

	// traced caustics: the mirror prims (as Hit names them, after the sort) and the glass
	//  objects' centres (path.cc buildMnee). mrt-125: a moving one's box holds it at every shutter key, as the CPU's AccelPrim bounds do
	{
		std::map<int, std::pair<float3, float3> > box;
		// the box lo .. hi of the points q (each with r about it), grown to hold them under every key of motion mo (addMotion's 3 x 4 rows; a sphere's
		//  keys move its centre and scale its radius by the first number)
		auto alongKeys = [&]( int mo, std::initializer_list<float3> q, float r, float3& lo, float3& hi ){
			for( int k = 0; mo >= 0 && k < motions[mo].nKeys; k++ ){
				const float* M = &motionKeys[12 * ( motions[mo].first + k )];
				const float rk = std::fabs( M[0] ) * r;
				for( const float3& a : q ){
					const float3 c = make_float3( M[0] * a.x + M[1] * a.y + M[2] * a.z + M[3], M[4] * a.x + M[5] * a.y + M[6] * a.z + M[7], M[8] * a.x + M[9] * a.y + M[10] * a.z + M[11] );
					lo = make_float3( std::min( lo.x, c.x - rk ), std::min( lo.y, c.y - rk ), std::min( lo.z, c.z - rk ) );
					hi = make_float3( std::max( hi.x, c.x + rk ), std::max( hi.y, c.y + rk ), std::max( hi.z, c.z + rk ) );
				}
			}
		};
		std::vector<GpuMneeMirror> flatOnes;
		std::vector<char> flats;		// by surface
		{
			std::set<surface_t*> in;
			for( size_t i = 0; i < scene.mneeFlats.size(); i++ ) in.insert( scene.mneeMirrors[i].surf );
			for( surface_t* s : *scene.getSurfaceList() ) flats.push_back( in.count( s ) != 0 );
		}
		auto grow = [&]( int surf, float3 lo, float3 hi ){
			auto it = box.find( surf );
			if( it == box.end() ){ box[surf] = std::make_pair( lo, hi );  return; }
			float3& a = it->second.first;  float3& b = it->second.second;
			a = make_float3( std::min( a.x, lo.x ), std::min( a.y, lo.y ), std::min( a.z, lo.z ) );
			b = make_float3( std::max( b.x, hi.x ), std::max( b.y, hi.y ), std::max( b.z, hi.z ) );
		};
		for( int i = 0; i < shellBase; i++ ){
			const GpuTriangle& t = triangles[i];
			const GpuMaterial& gm = materials[t.surface];
			if( !gm.mneeGlass && !gm.mneeMirror && !( gm.mneeChain & CHAIN_FLAT ) ) continue;
			float3 lo = make_float3( std::min( { t.v0.x, t.v1.x, t.v2.x } ), std::min( { t.v0.y, t.v1.y, t.v2.y } ), std::min( { t.v0.z, t.v1.z, t.v2.z } ) );
			float3 hi = make_float3( std::max( { t.v0.x, t.v1.x, t.v2.x } ), std::max( { t.v0.y, t.v1.y, t.v2.y } ), std::max( { t.v0.z, t.v1.z, t.v2.z } ) );
			alongKeys( gm.motion, { t.v0, t.v1, t.v2 }, 0.0f, lo, hi );
			if( gm.mneeGlass ) grow( t.surface, lo, hi );
			else{ GpuMneeMirror mm;  mm.kind = 0;	// programs.cu HIT_TRIANGLE
			  mm.prim = (unsigned)i;  mm.lo = lo;  mm.hi = hi;
			  // (the CPU's choice of the flat ones, Scene::buildMnee; a face of more corners is several of them here)
			  if( t.surface < (int)flats.size() && flats[t.surface] ){
				GpuMneeFlat f;
				f.a = t.v0;  f.b = t.v1;  f.c = t.v2;  f.n = normalize( t.n );
				f.R = gm.kind == MAT_SHEET ? 0.1f : ( gm.reflect.x + gm.reflect.y + gm.reflect.z ) / 3.0f;
				mneeFlats.push_back( f );  flatOnes.push_back( mm );
			  }
			  else mneeMirrors.push_back( mm ); }
		}
		mneeMirrors.insert( mneeMirrors.begin(), flatOnes.begin(), flatOnes.end() );
		for( size_t i = 0; i < spheres.size(); i++ ){
			const GpuSphere& sp = spheres[i];
			const GpuMaterial& gm = materials[sp.surface];
			if( !gm.mneeGlass && !gm.mneeMirror ) continue;
			const float r = sp.radius;
			float3 lo = make_float3( sp.center.x - r, sp.center.y - r, sp.center.z - r );
			float3 hi = make_float3( sp.center.x + r, sp.center.y + r, sp.center.z + r );
			alongKeys( gm.motion, { sp.center }, r, lo, hi );
			if( gm.mneeGlass ) grow( sp.surface, lo, hi );
			else{ GpuMneeMirror mm;  mm.kind = 1;	// programs.cu HIT_SPHERE
			  mm.prim = (unsigned)i;  mm.lo = lo;  mm.hi = hi;  mneeMirrors.push_back( mm ); }
		}
		for( auto& b : box ){		// std::map: surface order
			const float3 lo = b.second.first, hi = b.second.second;
			GpuMneeGlass g;
			g.c = make_float3( 0.5f * ( lo.x + hi.x ), 0.5f * ( lo.y + hi.y ), 0.5f * ( lo.z + hi.z ) );
			const float dx = hi.x - lo.x, dy = hi.y - lo.y, dz = hi.z - lo.z;
			g.r = 0.5f * std::sqrt( dx * dx + dy * dy + dz * dz );		// path.cc buildMnee's radius
			g.surf = b.first;
			mneeGlass.push_back( g );
		}
	}

	for( Light* l : *scene.getLightList() ){
		GpuLight g;
		memset( &g, 0, sizeof( g ) );
		g.directional = l->identity == DIR_LIGHT;
		g.shape = l->shape == Light::RECT ? LIGHT_RECT : l->shape == Light::SPHERE ? LIGHT_SPHERE : LIGHT_POINT;
		g.position = F3( l->position );  g.direction = F3( l->direction );
		g.color = F3( l->getColor() );
		g.normal = F3( l->normal );  g.rectU = F3( l->rectU );  g.rectV = F3( l->rectV );
		g.width = (float)l->width;  g.height = (float)l->height;  g.radius = (float)l->radius;
		g.falloffDist = (float)l->falloffDist;
		g.grid = l->grid;
		g.spot = l->isSpot;
		g.spotDir = F3( l->spotDir );
		g.spotCosOuter = (float)l->spotCosOuter;  g.spotCosInner = (float)l->spotCosInner;
		g.traced = l->traced;
		g.refD2 = (float)l->refD2;
		g.stands = l->standsIn();
		g.forFire = l->forFire ? 1 : 0;
		lights.push_back( g );
	}

	lightTop = std::max( scene.lamp.top, scene.lensLamps.top );
	if( scene.env ) lightTop = std::max( lightTop, scene.env->top() );
	// (every lamp a mirror may show, also one outside the picture or that no lamp path starts from)
	for( ::Light* l : scene.lightsInScene ) if( l->isArea() ){ const gmVector3 Le = lampRadianceOf( l );  lightTop = std::max( { lightTop, Le[0], Le[1], Le[2] } ); }
	memset( &lamps, 0, sizeof( lamps ) );
	if( scene.lamp.on ){
		const LampTracer& T = scene.lamp;
		lamps.on = 1;
		throughWax = T.wax;
		everywhere = true;
		lamps.allGlass = T.allGlass;
		auto f = []( const mrt::mnee::D3& v ){ return make_float3( (float)v.x, (float)v.y, (float)v.z ); };
		lampAll = { (float)T.aimShare, T.gloss ? 1 : 0, 0, 0, (float)T.each, (float)T.envShare, f( T.envC ), (float)T.envR, T.behind ? 1 : 0, (float)( 1.0 - T.bareShare ), (int)T.bare.size(),
			(float)( 1.0 - T.bareShare - T.gasShare ), (float)T.gasShare, (int)T.gas.size(), T.gasProxied ? 1 : 0, nullptr, T.spare, (float)T.sunAim, (int)T.sunTargets.size(), T.balls, (float)T.eyeFog };		// (gas: gpuRender)
		for( int k = 0; k < learn::KINDS; k++ ){		// mrt-203
			for( const LampAim& a : T.aims[k].tree ) lampAims.push_back( { f( a.c ), (float)a.r, (float)a.p, a.skip } );
			lampAll.aims[k] = nullptr;  lampAll.numAims[k] = (int)T.aims[k].tree.size();  lampAll.aimed[k] = (float)T.aims[k].share;  lampAll.aimsOn[k] = T.aims[k].on ? 1 : 0;
		}
		lamps.cam = { f( T.cam.eye ), f( T.cam.U ), f( T.cam.Vv ), f( T.cam.W ), (float)T.cam.llu, (float)T.cam.llv,
			(float)T.cam.ru, (float)T.cam.rv, (float)T.cam.wr, T.cam.w, T.cam.h, (float)T.cam.ds };
		static_cast<lamp::Cam<float3, float>&>( lampCam ) = lamps.cam;
		lampCam.lens = T.cam.lens;  lampCam.radius = (float)T.cam.radius;  lampCam.focus = (float)T.cam.focus;
		lampCam.blades = T.cam.blades;  lampCam.bladeRot = (float)T.cam.bladeRot;
		lampCam.filmScale = (float)T.cam.filmScale;  lampCam.gain = (float)T.cam.gain;  lampCam.dens = (float)T.cam.dens;
		lampCam.turn = T.cam.turn;  lampCam.least = (float)T.cam.least;
		lampCam.halfDiag = (float)T.cam.halfDiag;  lampCam.catEye = (float)T.cam.catEye;  lampCam.distort = (float)T.cam.distort;  lampCam.fault = T.cam.fault;		// mrt-211
		lamps.emitShare = (float)( T.emitPower / T.total );
		for( const LampTarget& t : T.targets ) lampTargets.push_back( { f( t.c ), (float)t.r, (float)t.p } );
		for( const LampTarget& t : T.sunTargets ) lampTargets.push_back( { f( t.c ), (float)t.r, (float)t.p } );		// mrt-203: then a sun's
		int li = 0;
		for( Light* l : *scene.getLightList() ){
			lampLightPA.push_back( (float)scene.lampDensity( l ) );
			for( size_t i = 0; i < T.lights.size(); i++ )
				if( T.lights[i] == l ) lampLights.push_back( { li, (float)( T.lightPower[i] / T.total ), lampLightPA.back() } );
			li++;
		}
		std::sort( lampLights.begin(), lampLights.end(), []( const GpuLampLight& a, const GpuLampLight& b ){ return a.upTo < b.upTo; } );
		for( size_t i = 0; i < T.bare.size(); i++ ){		// mrt-203: then the lights without a size
			int at = 0;
			for( Light* l : *scene.getLightList() ){ if( l == T.bare[i] ) break;  at++; }
			lampLights.push_back( { at, (float)( 1.0 - T.bareShare + T.bareShare * T.bareUpTo[i] ), lampLightPA[at] } );
		}
		lampSurf.assign( materials.size(), GpuLampSurf{ 0, 0.0f, 0.0f, 0.0f } );		// (an edge shell: none)
		auto lobed = [&]( ::material* m ){ return m->hasLobes(); };		// (never matt: lamp_paths.cc `lobed`)
		size_t i = 0;
		for( surface_t* s : *scene.getSurfaceList() ){
			::material* m = s->getMaterial();
			const GpuMaterial& g = materials[i];
			GpuLampSurf& o = lampSurf[i++];
			o.pA = (float)scene.lampDensity( s );
			if( T.passes( s ) ) o.bits = LAMP_GLASS | LAMP_AIMED | ( lampGlass( s ) ? LAMP_CLEAR : 0 ) | ( reliefFree( m ) ? LAMP_EVEN : 0 )
				| ( lampFrostWide( s ) ? LAMP_FROST : 0 );
			else if( g.kind == MAT_SHEET ) o.bits = lampPane( s ) ? LAMP_PANE : 0;		// mrt-211
			else if( g.kind == MAT_PHONG && !g.glass.on && !g.w.pathWhitted )
				o.bits = LAMP_BASE | ( m->getSpecularStrength() <= 0.0 && !m->hasSubsurface() && !lobed( m ) ? LAMP_MATT
					: !m->hasSubsurface() || m->subsurfaceWalk() ? LAMP_GLOSSY : 0 )
					| ( T.wax && lampWax( s ) ? LAMP_WAX : 0 )
					| ( reliefFree( m ) ? LAMP_EVEN : 0 )
					| ( lampMirror( s ) ? LAMP_MIRROR : 0 )
					| ( lampReliefMirror( s ) ? LAMP_RELIEF : 0 )
					| ( lampRough( s ) ? LAMP_ROUGH : 0 );
			else if( ( g.kind == MAT_METAL || g.kind == MAT_LAYERED )
					&& !g.glass.on && !g.w.pathWhitted )
				o.bits = LAMP_GLOSSY | ( reliefFree( m ) ? LAMP_EVEN : 0 );		// mrt-169
			else if( g.kind == MAT_HAIR ) o.bits = 0;		// (they end there)
			else if( g.kind == MAT_CLOTH ) o.bits = LAMP_GLOSSY | ( reliefFree( m ) ? LAMP_EVEN : 0 );		// mrt-207 (surface.h SHEET)
			if( scene.spectralOn && ( o.bits & LAMP_BASE || g.kind == MAT_CLOTH ) && ( o.bits & LAMP_GLOSSY ) && lampAnyBody( m ) ) o.bits |= LAMP_BODY;		// mrt-202 (cloth: a dyed one, black at a path's wavelengths)
			if( T.gloss && ( o.bits & LAMP_BASE ) && ( o.bits & LAMP_GLOSSY ) ) onFromGloss = true;
			// mrt-193: the lamp images' points go by its mirror share, sharp or narrow (the CPU's own question; the card's bounce there is MAT_PHONG's mirror lobe)
			if( scene.lampImages.on && g.kind == MAT_PHONG && scene.lampImagePasses( s ) ){
				o.bits |= LAMP_IMAGE_MIRROR;
			}
			// and by a narrow lobe of its body (lamp_paths.h lampPlainPick, lampPointPick: the camera's chance of the mirror share beside it, and the points')
			if( scene.lampImages.on && scene.lampImageBodyOn( s ) && ( o.bits & ( LAMP_BASE | LAMP_GLOSSY ) ) ){
				o.bits |= LAMP_IMAGE_BODY;
				o.pick = (float)lampPlainPick( m, scene.settings.tonemap != TONEMAP_NONE, true );
				o.pm = (float)lampPointPick( m, scene.lampImagePasses( s ), true );
			}
			if( ( ( scene.lampImages.on && scene.lampImages.glow ) || scene.lampThin.on ) && scene.lampImageGlow( s ) ) o.bits |= LAMP_IMAGE_GLOW;		// mrt-211
			if( scene.lampThin.on && lampThinGoes( s ) ) o.bits |= LAMP_THIN;		// mrt-202
		}
		i = 0;
		for( surface_t* s : *scene.getSurfaceList() ){ if( s->movesWithTime() && s->getMaterial()->hasEmission() && scene.lampStarts( s ) ) lampSurf[i].bits |= LAMP_MOVES;  i++; }		// mrt-206
		lampImages = scene.lampImages;
	}

	if( scene.lensLamps.on ){		// mrt-181
		const LensLamps& T = scene.lensLamps;
		auto f = []( const mrt::mnee::D3& v ){ return make_float3( (float)v.x, (float)v.y, (float)v.z ); };
		static_cast<lamp::Cam<float3, float>&>( lampCam ) = { f( T.cam.eye ), f( T.cam.U ), f( T.cam.Vv ), f( T.cam.W ), (float)T.cam.llu, (float)T.cam.llv,
			(float)T.cam.ru, (float)T.cam.rv, (float)T.cam.wr, T.cam.w, T.cam.h, (float)T.cam.ds };		// (the lamp paths' own, if they are on)
		lampCam.lens = T.cam.lens;  lampCam.radius = (float)T.cam.radius;  lampCam.focus = (float)T.cam.focus;
		lampCam.blades = T.cam.blades;  lampCam.bladeRot = (float)T.cam.bladeRot;
		lampCam.filmScale = (float)T.cam.filmScale;  lampCam.gain = (float)T.cam.gain;  lampCam.dens = (float)T.cam.dens;
		lampCam.turn = T.cam.turn;  lampCam.least = (float)T.cam.least;
		lampCam.halfDiag = (float)T.cam.halfDiag;  lampCam.catEye = (float)T.cam.catEye;  lampCam.distort = (float)T.cam.distort;  lampCam.fault = T.cam.fault;		// mrt-211
		lensLamps.on = 1;
		lensPick = T.picks;
		lensLamps.numPicks = (int)T.picks.size();
		lensLamps.perPixel = (float)T.perPixel;
		for( size_t i = 0; i < T.lamps.size(); i++ ){
			const LensLamps::Lamp& l = T.lamps[i];
			lensLamp.push_back( { -1, -1, F3( l.c ), F3( l.Le ), (float)l.r, (float)l.area, (float)l.p } );
		}
		lensOfSurf.assign( materials.size(), -1 );		// (an edge shell: none)
		size_t i = 0;
		for( surface_t* s : *scene.getSurfaceList() ){
			const int k = T.of( s );
			if( k >= 0 ) lensLamp[k].surf = (int)i;
			lensOfSurf[i++] = k;
		}
		for( Light* l : *scene.getLightList() ){
			const int k = T.of( l );
			if( k >= 0 ) lensLamp[k].light = (int)lensOfLight.size();
			lensOfLight.push_back( k );
		}
	}

	// the emitters exactly as Scene::buildEmitters chose them; one that moves (a sphere): b.y, its motion
	std::map<const surface_t*, int> motionOf;
	int at = 0;
	for( surface_t* s : *scene.getSurfaceList() ) motionOf[s] = materials[at++].motion;
	for( const Emitter& e : scene.emitters ){
		GpuEmitter g;
		g.sphere = e.sphere;
		g.a = F3( e.a );  g.b = F3( e.b );  g.c = F3( e.c );
		if( e.moves ) g.b.y = 1.0f + motionOf[e.surface];
		g.emission = F3( e.emission );
		g.star = scene.starSampled( e.surface );
		g.lamps = scene.lampStarts( e.surface );
		g.glows = scene.lampImages.on && scene.lampImages.glow && scene.lampImageGlow( e.surface );
		g.pdfA = (float)scene.emitterPdfArea( e.surface, e.moves ? 0.0 : Scene::NO_TIME );
		g.lampPA = scene.lamp.on ? (float)scene.lampDensity( e.surface ) : 0.0f;
		emitters.push_back( g );
	}
	for( double c : scene.emitterCdf ) emitterCdf.push_back( (float)c );
	emitterPower = (float)scene.emitterPower;

	if( EnvMap* E = scene.env ){
		envRgb.assign( E->rgb.begin(), E->rgb.end() );
		envFunc.assign( E->func.begin(), E->func.end() );
		envCond.assign( E->condCdf.begin(), E->condCdf.end() );
		envMarg.assign( E->margCdf.begin(), E->margCdf.end() );
		env.w = E->w;  env.h = E->h;
		env.funcInt = (float)E->funcInt;
		env.intensity = (float)E->intensity;
		env.cosR = (float)E->cosR;  env.sinR = (float)E->sinR;
	}
	exportGroupC( scene );
	// ... a light without a size, by what a white surface sends on of it from the scene's far end, and glowing gas
	double far2 = 0.0;
	for( int k = 0; k < 3; k++ ) far2 += ( sceneHi[k] - sceneLo[k] ) * ( sceneHi[k] - sceneLo[k] );
	for( ::Light* l : scene.lightsInScene ) if( !l->isArea() ){
		const gmVector3 I = lampRadianceOf( l );
		lightTop = std::max( lightTop, std::max( { I[0], I[1], I[2] } ) / ( M_PI * ( l->far() || !( far2 > 0.0 ) ? 1.0 : far2 ) ) );
	}
	for( const GpuVolume& v : volumes ) if( v.emits ) lightTop = std::max( lightTop, (double)std::max( v.emission.x, std::max( v.emission.y, v.emission.z ) ) );
	report();
}

///////////// group C: spectra and media ///////////////////////////////////

// a curve of n values into the pool; its offset
int GpuSceneBuilder::addCurve( const float* v, int n ){
	const int at = (int)specPool.size();
	specPool.insert( specPool.end(), v, v + n );
	return at;
}

void GpuSceneBuilder::exportGroupC( Scene& scene ){
	const RenderSettings& rs = scene.settings;
	// spectral.h: everything the CPU's spectral path reads, built by the CPU code itself
	memset( &spec, 0, sizeof( spec ) );
	spec.draw = spec.shape = -1;
	spec.on = scene.spectralOn;
	spec.dyeLanes = true;
	if( scene.spectralOn ){
		static_assert( ::spectral::N == SPEC_N, "groupc_types.h's curve length is spectral.h's" );
		const ::spectral::Reference& ref = ::spectral::reference();
		spec.white = addCurve( ref.white.v, SPEC_N );
		for( int c = 0; c < 3; c++ ) spec.k[c] = (float)ref.k[c];
		const ::spectral::Upsampler up;		// the same as ::spectral::reflectance's
		for( int c = 0; c < 3; c++ ) spec.band[c] = addCurve( up.b[c].v, SPEC_N );
		for( int i = 0; i < 3; i++ )
			for( int j = 0; j < 3; j++ ) spec.Minv[3 * i + j] = (float)up.Minv[i][j];
		if( const ::spectral::LampDraw* d = scene.getLampDraw() ) {
			spec.eye = d->eye;
			spec.draw = addCurve( d->camera.data(), lampdraw::SIZE );
			if( scene.loneShaped() ) spec.shape = addCurve( d->shape.data(), lampdraw::N );		// mrt-202
		}
		for( Light* l : *scene.getLightList() ){
			const ::spectral::Curve* S = l->getSpectrum();
			lightSpd.push_back( S ? addCurve( S->v, SPEC_N ) : -1 );
			lightBase.push_back( F3( l->getBase() ) );
		}
		int filmed = 0;
		for( surface_t* s : *scene.getSurfaceList() ){
			::material* m = s->getMaterial();
			GpuMatSpectral g;
			g.refl = m->getReflectance() ? addCurve( m->getReflectance()->v, SPEC_N ) : -1;
			g.absorb = m->getAbsorption() ? addCurve( m->getAbsorption()->v, SPEC_N ) : -1;
			g.fluor = -1;
			if( const ::spectral::Fluorescence* F = m->getFluorescence() ){
				GpuFluor f;
				f.a = addCurve( F->a.v, SPEC_N );
				f.e = addCurve( F->e.v, SPEC_N );
				std::vector<float> seg( F->seg, F->seg + SPEC_N ), cum( F->cum, F->cum + SPEC_N + 1 );
				f.seg = addCurve( seg.data(), SPEC_N );
				f.cum = addCurve( cum.data(), SPEC_N + 1 );
				f.yield = (float)F->yield;
				const float* const from = scene.getLampDraw() ? scene.getLampDraw()->dye( F ) : nullptr;		// mrt-185
				f.draw = from ? addCurve( from, lampdraw::SIZE ) : -1;
				g.fluor = (int)fluors.size();
				fluors.push_back( f );
			}
			matSpec.push_back( g );
			filmed += m->isMetal() && m->hasThinFilm();
		}
		if( !scene.lampDyes.empty() ) lampDyes = addCurve( scene.lampDyes.data(), lampdraw::SIZE );		// mrt-202
		for( int k = 0; k < numShells; k++ ) matSpec.push_back( GpuMatSpectral{ -1, -1, -1 } );	// edge shells
		cerr << "gpu: spectral: " << specPool.size() << " curve values, " << fluors.size() << " dye(s), " << filmed << " film(s) over a metal by wavelength" << endl;
	}
	// the fog and the volumes (Scene::buildFog chose the fog's box)
	memset( &media, 0, sizeof( media ) );
	media.on = scene.mediaOn;
	media.fog = scene.fogOn;
	media.beerBits = scene.beerOn ? glassInBits( (unsigned)materials.size() ) : 0;		// mrt-203
	if( scene.beerOn ) for( const std::pair<gmVector3, gmVector3>& b : scene.beerBox ){ beerBox.push_back( F3( b.first ) );  beerBox.push_back( F3( b.second ) ); }
	media.numBeerBox = (int)( beerBox.size() / 2 );
	if( scene.fogOn ){
		media.fogDensity = (float)rs.fogDensity;
		media.fogG = (float)rs.fogG;
		media.fogColor = F3( rs.fogColor );
		media.fogLo = make_float3( (float)scene.fogLo[0], (float)scene.fogLo[1], (float)scene.fogLo[2] );
		media.fogHi = make_float3( (float)scene.fogHi[0], (float)scene.fogHi[1], (float)scene.fogHi[2] );
	}
	bool fire = false;
	for( const Volume& v : scene.volumes ){
		GpuVolume g;
		memset( &g, 0, sizeof( g ) );
		g.shape = v.shape == Volume::SPHERE ? VOL_SPHERE : v.shape == Volume::TEARDROP ? VOL_TEARDROP : VOL_BOX;
		g.lo = F3( v.lo );  g.hi = F3( v.hi );  g.centre = F3( v.centre );
		g.radius = (float)v.radius;  g.density = (float)v.density;
		g.albedo = F3( v.albedo );  g.g = (float)v.g;
		g.emission = F3( v.emission );  g.emits = v.emits;  g.lightProxy = v.lightProxy;
		g.tBase = (float)v.tBase;  g.tTop = (float)v.tTop;  g.tNoise = (float)v.tNoise;  g.planck = v.planck;
		g.noise = v.noise;  g.octaves = v.octaves;
		g.noiseScale = (float)v.noiseScale;  g.turbulence = (float)v.turbulence;  g.threshold = (float)v.threshold;
		g.offset = F3( v.offset );  g.stretch = F3( v.stretch );
		g.taperTop = (float)v.taperTop;
		g.sheetT = (float)v.sheetT;  g.sheetW = (float)v.sheetW;  g.sheetFill = (float)v.sheetFill;
		g.edge = (float)v.edge;  g.heightFalloff = (float)v.heightFalloff;  g.taper = (float)v.taper;
		g.height = (float)v.height;  g.swayX = (float)v.swayX;  g.swayZ = (float)v.swayZ;  g.shell = (float)v.shell;
		g.coneR = (float)v.coneR;  g.coneH = (float)v.coneH;  g.coneDim = (float)v.coneDim;
		g.rim = F3( v.rim );
		g.nGlow = (int)v.glowStops.size();
		for( const std::pair<double, gmVector3>& s : v.glowStops ) glowStops.push_back( { F3( s.second ), (float)s.first } );
		if( v.tBase > 0.0 ) fire = true;
		g.spd = scene.glowHued && v.emits && v.bySpectrum() ? addCurve( v.curve().v, SPEC_N ) : -1;		// mrt-201
		volumes.push_back( g );
	}
	media.numVolumes = (int)volumes.size();
	for( const GpuVolume& g : volumes ) if( g.emits && rs.glowAlongRay ) media.glowAlongRay = 1;
	media.hued = scene.glowHued;
	for( size_t i = 0; ( scene.gasAimed || scene.lamp.gasShare > 0.0 ) && i < scene.gasGrids.size(); i++ ){		// mrt-167: aimed at; mrt-203: or for lamp paths
		glowGrids.push_back( scene.gasGrids[i] );
		glowData.insert( glowData.end(), scene.glowGridData[i].begin(), scene.glowGridData[i].end() );
	}
	media.numGrids = scene.gasAimed ? (int)glowGrids.size() : 0;
	if( fire ){		// spectrum.h blackbodyRGB's table, as the CPU builds it
		const spectrum::BlackbodyTable& bb = spectrum::blackbodyTable();
		static_assert( spectrum::BlackbodyTable::N == BLACKBODY_N, "groupc_types.h's table size is spectrum.h's" );
		blackbody.clear();
		for( int i = 0; i < BLACKBODY_N; i++ )
			blackbody.insert( blackbody.end(), { bb.rgb[i][0], bb.rgb[i][1], bb.rgb[i][2], bb.lnPeak[i] } );
	}
	if( media.on )
		cerr << "gpu: media: " << ( media.fog ? "fog, " : "" ) << volumes.size() << " volume(s)" << ( fire ? ", fire" : "" )
			<< ( media.numGrids ? ", aimed at" : "" ) << endl;
}

void GpuSceneBuilder::report( void ){
	cerr << "gpu: " << triangles.size() << " triangles, " << spheres.size() << " spheres, ";
	if( !curveSegs.empty() ) cerr << curveSegs.size() << " hair curve segments, ";
	cerr << lights.size()
		<< " lights, " << emitters.size() << " emitters" << ( env.w ? ", environment " : "" );
	if( env.w ) cerr << env.w << " x " << env.h;
	cerr << endl;
	for( auto& m : missing )
		cerr << "gpu: NOT ON THE GPU YET (feature group " << m.second << "): " << m.first
			<< "; drawn with its plain base material" << endl;
}

///////////// OptiX //////////////////////////////////////////////////////

template<class T> struct SbtRecord {
	__align__( OPTIX_SBT_RECORD_ALIGNMENT ) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
	T data;
};
struct Empty { int unused; };

// mrt-116: OptiX's disk cache reports each module it looks up at level 4 ("Cache hit" /
//  "Cache miss"); counted for the "pipeline" line, so a log says whether the JIT ran.
//  MRT_GPU_TRACE=1 also prints OptiX's level 3-4 messages (the cache's file and sizes).
static std::atomic<int> gCacheHits{ 0 }, gCacheMisses{ 0 };
static bool hasNoCase( const char* s, const char* w ){
	for( const size_t n = strlen( w ); *s; s++ ) if( !strncasecmp( s, w, n ) ) return true;
	return false;
}
static void optixLog( unsigned level, const char* tag, const char* msg, void* ){
	if( level <= 2 ){ cerr << "gpu: optix [" << tag << "] " << msg << endl;  return; }
	if( hasNoCase( msg, "cache hit" ) ) gCacheHits++;
	else if( hasNoCase( msg, "cache miss" ) ) gCacheMisses++;
	if( getenv( "MRT_GPU_TRACE" ) ) cerr << "gpu: optix [" << tag << "] " << msg << endl;
}

// The strands' shutter keys (hair.h): all blocks go into one GAS, which has one number of
//  keys, so every block is given at the most keys any block has: a block with fewer (or
//  none) at those times, blended between its own keys (exact when its keys are among them,
//  as when every block follows the same mesh)
void GpuSceneBuilder::finishCurveKeys( void ){
	curvePointCount = curvePoints.size();
	curveKeys = 1;
	for( const auto& b : curveBlocks ) curveKeys = std::max( curveKeys, b.first->numVertexKeys() );
	if( curveKeys < 2 ) return;
	const size_t n = curvePointCount;
	curvePoints.resize( n * curveKeys );
	for( const auto& b : curveBlocks ){
		const int kb = std::max( 1, b.first->numVertexKeys() );
		const size_t count = b.first->curvePoints()->size() / 4;
		for( int k = 1; k < curveKeys; k++ ){
			const double x = kb > 1 ? (double)k / ( curveKeys - 1 ) * ( kb - 1 ) : 0.0;
			const int i = std::min( std::max( 0, kb - 2 ), (int)x );
			const float f = kb > 1 ? (float)( x - i ) : 0.0f;
			const std::vector<float>& A = *b.first->curvePoints( i );
			const std::vector<float>& Bk = *b.first->curvePoints( kb > 1 ? i + 1 : 0 );
			for( size_t j = 0; j < count; j++ )
				curvePoints[ n * k + b.second + j ] = make_float4( A[4*j] + ( Bk[4*j] - A[4*j] ) * f,
					A[4*j+1] + ( Bk[4*j+1] - A[4*j+1] ) * f, A[4*j+2] + ( Bk[4*j+2] - A[4*j+2] ) * f, A[4*j+3] );
		}
	}
}

// a GAS over one build input; out keeps its memory. keys > 1: a motion GAS (a keyed
//  mesh's triangles, GpuDeform: the build input has a vertex buffer per key, spread
//  evenly over the shutter, time 0..1). It is built with room to spare and then packed: the same
//  tree, in the bytes it takes (not the instances' own, a handful, built anew for every picture)
static bool buildGas( OptixDeviceContext ctx, const OptixBuildInput& in, DevBuf& out, OptixTraversableHandle& handle,
		unsigned keys = 1 ){
	OptixAccelBuildOptions opt = {};
	const bool pack = in.type != OPTIX_BUILD_INPUT_TYPE_INSTANCES;
	opt.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | ( pack ? OPTIX_BUILD_FLAG_ALLOW_COMPACTION : OPTIX_BUILD_FLAG_NONE );
	opt.operation = OPTIX_BUILD_OPERATION_BUILD;
	if( keys > 1 ){
		opt.motionOptions.numKeys = (unsigned short)keys;
		opt.motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
		opt.motionOptions.timeBegin = 0.0f;
		opt.motionOptions.timeEnd = 1.0f;
	}
	OptixAccelBufferSizes sizes;
	OPTIX_CHECK( optixAccelComputeMemoryUsage( ctx, &opt, &in, 1, &sizes ) );
	DevBuf temp, dPacked;
	if( !temp.alloc( sizes.tempSizeInBytes ) || !out.alloc( sizes.outputSizeInBytes ) || ( pack && !dPacked.alloc( sizeof( size_t ) ) ) ){
		cerr << "gpu: out of device memory building the acceleration structure" << endl;
		return false;
	}
	OptixAccelEmitDesc ask = { dPacked.dptr(), OPTIX_PROPERTY_TYPE_COMPACTED_SIZE };
	OPTIX_CHECK( optixAccelBuild( ctx, 0, &opt, &in, 1, temp.dptr(), temp.bytes, out.dptr(), out.bytes, &handle, pack ? &ask : nullptr, pack ? 1 : 0 ) );
	CUDA_CHECK( cudaDeviceSynchronize() );
	temp.alloc( 0 );
	size_t bytes = out.bytes;
	if( pack ) CUDA_CHECK( cudaMemcpy( &bytes, dPacked.p, sizeof( bytes ), cudaMemcpyDeviceToHost ) );
	if( bytes < out.bytes ){
		DevBuf packed;
		if( !packed.alloc( bytes ) ){
			cerr << "gpu: out of device memory packing the acceleration structure" << endl;
			return false;
		}
		OPTIX_CHECK( optixAccelCompact( ctx, 0, handle, packed.dptr(), packed.bytes, &handle ) );
		CUDA_CHECK( cudaDeviceSynchronize() );
		std::swap( out.p, packed.p );  std::swap( out.bytes, packed.bytes );
	}
	if( getenv( "MRT_GPU_TRACE" ) )
		cerr << "gpu: [trace] GAS " << sizes.outputSizeInBytes << " bytes (temp " << sizes.tempSizeInBytes
		     << "), " << keys << " motion key(s), packed " << out.bytes << endl;
	return true;
}

// Scene::buildCausticMap on the GPU: the same sources, photon counts and aiming, each
//  source's photons in launches short enough for the watchdog; stored photons come back
//  to the host, CausticMap::build balances them (the CPU's own kd-tree), and they go
//  back up for the gather (photon.h). P.caustics.n stays 0 if there are none.
static bool buildCaustics( Scene& scene, const GpuSceneBuilder& B, LaunchParams& P, OptixPipeline pipeline,
		OptixShaderBindingTable sbt, const DevBuf& dRgPhotons, DevBuf& dParams, size_t paramsSize, DevBuf& dPhotons ){
	const RenderSettings& rs = scene.settings;
	P.causticFallback = scene.causticFallbackOn() ? 1 : 0;
	bool skips;
	if( const char* why = scene.causticMapNot( skips ) ){
		if( why[0] ) cerr << why << endl;
		return true;
	}
	const long N = scene.causticMapPhotons();
	const auto t0 = std::chrono::steady_clock::now();
	GpuPhotonEmit& E = P.emit;
	double tc[3], d2 = 0.0, s2 = 0.0;
	for( int a = 0; a < 3; a++ ){
		tc[a] = 0.5 * ( B.casterLo[a] + B.casterHi[a] );
		d2 += ( B.casterHi[a] - B.casterLo[a] ) * ( B.casterHi[a] - B.casterLo[a] );
		s2 += ( B.sceneHi[a] - B.sceneLo[a] ) * ( B.sceneHi[a] - B.sceneLo[a] );
	}
	const double tr = 0.5 * sqrt( d2 ), sceneR = 0.5 * sqrt( s2 );
	const double rMax = rs.causticRadius > 0.0 ? rs.causticRadius : 0.05 * tr;
	const int numLights = (int)B.lights.size();
	const int numSources = numLights + ( scene.stillEmitters() ? 1 : 0 );
	const long perSource = std::max( 1L, N / numSources );
	E.tc = make_float3( (float)tc[0], (float)tc[1], (float)tc[2] );
	E.tr = (float)tr;  E.sceneR = (float)sceneR;
	E.perSource = (unsigned long long)perSource;
	// The store starts at a quarter of the photons (most never reach a diffuse surface
	//  through a caster) and doubles whenever a batch overflows it; that batch is then
	//  traced again (its photons are seeded by index: the same photons). Nothing is
	//  dropped, so no light loses its caustic; only past MAX_STORED would one.
	const size_t MAX_STORED = 1u << 30;
	size_t cap = (size_t)std::min( (long)MAX_STORED, perSource * numSources / 4 + 65536 );
	DevBuf dOut, dCount;
	if( !dOut.alloc( cap * sizeof( GpuPhoton ) ) || !dCount.alloc( sizeof( unsigned ) ) ){
		cerr << "gpu: out of device memory (photons)" << endl;
		return false;
	}
	CUDA_CHECK( cudaMemset( dCount.p, 0, sizeof( unsigned ) ) );
	E.out = dOut.as<GpuPhoton>();  E.count = dCount.as<unsigned>();  E.capacity = (unsigned)cap;
	unsigned before = 0;		// photons stored before this batch
	sbt.raygenRecord = dRgPhotons.dptr();
	unsigned batch = 1u << 16;
	for( int src = 0; src < numSources; src++ ){
		if( skips && src < numLights && B.lampLightPA[src] > 0.0f ) continue;		// (none of its photons would be kept)
		E.source = src;
		for( unsigned long long first = 0; first < (unsigned long long)perSource; ){
			E.first = first;
			const unsigned n = (unsigned)std::min( (unsigned long long)batch, (unsigned long long)perSource - first );
			CUDA_CHECK( cudaMemcpy( dParams.p, &P, sizeof( P ), cudaMemcpyHostToDevice ) );
			const auto l0 = std::chrono::steady_clock::now();
			OPTIX_CHECK( optixLaunch( pipeline, 0, dParams.dptr(), paramsSize, &sbt, n, 1, 1 ) );
			CUDA_CHECK( cudaDeviceSynchronize() );
			const double ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - l0 ).count();
			unsigned now = 0;
			CUDA_CHECK( cudaMemcpy( &now, dCount.p, sizeof( unsigned ), cudaMemcpyDeviceToHost ) );
			if( now > cap && cap < MAX_STORED ){
				// full: a store twice the size (at least this batch's need again), the
				//  photons so far copied over, and the batch traced again
				const size_t grown = std::min( MAX_STORED, std::max( 2 * cap, (size_t)now + ( (size_t)now - before ) ) );
				DevBuf bigger;
				if( !bigger.alloc( grown * sizeof( GpuPhoton ) ) ){
					cerr << "gpu: out of device memory (photons: " << grown << ")" << endl;
					return false;
				}
				CUDA_CHECK( cudaMemcpy( bigger.p, dOut.p, (size_t)before * sizeof( GpuPhoton ), cudaMemcpyDeviceToDevice ) );
				std::swap( dOut.p, bigger.p );  std::swap( dOut.bytes, bigger.bytes );
				cerr << "caustics: photon store full at " << cap << "; grown to " << grown << endl;
				cap = grown;
				E.out = dOut.as<GpuPhoton>();  E.capacity = (unsigned)cap;
				CUDA_CHECK( cudaMemcpy( dCount.p, &before, sizeof( unsigned ), cudaMemcpyHostToDevice ) );
				continue;
			}
			before = std::min( now, (unsigned)cap );
			first += n;
			if( ms < 250.0 * BAND_SECONDS && n == batch && batch < ( 1u << 24 ) ) batch *= 2;
			else if( ms > 1000.0 * BAND_SECONDS && batch > 1024 ) batch /= 2;
		}
	}
	unsigned stored = 0;
	CUDA_CHECK( cudaMemcpy( &stored, dCount.p, sizeof( unsigned ), cudaMemcpyDeviceToHost ) );
	if( stored > cap ){
		cerr << "caustics: " << stored << " photons stored, room for " << cap << "; the rest dropped" << endl;
		stored = (unsigned)cap;
	}
	const double tTrace = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
	CausticMap map( std::max( 1, rs.causticK ), rMax );
	static_assert( sizeof( Photon ) == sizeof( GpuPhoton ), "photon.h's Photon and types.h's GpuPhoton share a layout" );
	map.photons.resize( stored );
	if( stored )
		CUDA_CHECK( cudaMemcpy( map.photons.data(), dOut.p, (size_t)stored * sizeof( GpuPhoton ), cudaMemcpyDeviceToHost ) );
	map.build();
	if( map.k > PHOTON_K_MAX )
		cerr << "caustics: caustic_k " << map.k << " is more than the GPU's " << PHOTON_K_MAX << "; using " << PHOTON_K_MAX << endl;
	if( !dPhotons.alloc( (size_t)stored * sizeof( GpuPhoton ) ) ){
		cerr << "gpu: out of device memory (photon map)" << endl;
		return false;
	}
	if( stored )
		CUDA_CHECK( cudaMemcpy( dPhotons.p, map.photons.data(), (size_t)stored * sizeof( GpuPhoton ), cudaMemcpyHostToDevice ) );
	P.caustics.photons = dPhotons.as<GpuPhoton>();
	P.caustics.n = (int)stored;
	P.caustics.k = std::min( map.k, (int)PHOTON_K_MAX );
	P.caustics.rMax = (float)rMax;
	memset( &P.emit, 0, sizeof( P.emit ) );
	cerr << "caustics: " << perSource * numSources << " photons from " << numSources << " source(s), "
		<< stored << " stored, k " << map.k << ", radius " << rMax << ", in "
		<< std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count()
		<< " ms (traced on the GPU in " << (int)tTrace << " ms)" << endl;
	return true;
}

// mrt-209: the switches that a launch hands on as they are (switchesOf), each by its LaunchParams' name: what picks a way in the
//  code, and is the same in every launch of a picture. No number of the scene's: each other value is a program of its own
struct Switches {
	int fireOnce = 0;				// Scene::fireOnce: has it a fire that lamps stand for?
	int fogRays = 0;				// only the programs of `all`: fogRays.on
	bool operator==( const Switches& o ) const { return fireOnce == o.fireOnce && fogRays == o.fogRays; }
};
// a compiled pipeline: the module, its program groups and the linked pipeline, for one
//  (motion blur, hair, trace depth); mray --sequence keeps them from frame to frame
struct PipeSet {
	bool motion = false, curves = false;
	bool curveMotion = false;	// mrt-194: the strands have shutter keys (the curve module's own motion blur)
	bool wax = false;		// mrt-173: lamp paths through wax (MRT_LAMP_WAX)
	bool gloss = false;		// mrt-176: and on from glossy and waxy surfaces (MRT_LAMP_GLOSS)
	bool lens = false;		// mrt-171, 202: lens_lamps or a traced lens's colours without lamp paths (MRT_LAMP_LENS without `all`)
	bool stars = false;		// mrt-85: the raygen with the stars (__raygen__renderStars)
	bool glare = false;		// mrt-92: with the veiling glare (__raygen__renderGlare, ...StarsGlare)
	bool split = false;		// mrt-168: both ways at glass (the MRT_GLASS_SPLIT IR)
	bool join = false;		// mrt-182: and the lamp images (MRT_MESH_JOIN, named for mrt-174's join through glass, gone)
	bool all = false;		// mrt-180: lamp paths towards everything (MRT_LAMP_ALL; with split and join)
	bool rough = false;		// mrt-184: light samples for rough mirrors (MRT_GLOSS_LIGHTS)
	bool spec = false;		// mrt-201: `all` in a spectral scene (MRT_LAMP_SPECTRAL)
	bool aim = false;		// mrt-186: glare_aimed, and wavelengths shared over the pixel (MRT_CAMERA_AIM)
	unsigned depth = 1;
	// mrt-209 (boundOf): what this program was told of its launches, so that the code of the rest is left out
	bool bound = false;		// MRT_GPU_BOUND
	bool shells = false;	// the scene has edge shells
	Switches ways;			// (all 0 without `bound`)
	OptixModule module = nullptr, sphereModule = nullptr, curveModule = nullptr;
	OptixProgramGroup groups[20] = {};
	std::vector<unsigned> used;
	OptixPipeline pipeline = nullptr;
	OptixPipeline images = nullptr;		// mrt-199: the film points' launches alone (only join), linked from the same module
	void destroy( void ){
		if( pipeline ) optixPipelineDestroy( pipeline );
		if( images ) optixPipelineDestroy( images );
		images = nullptr;
		for( unsigned g : used ) if( groups[g] ) optixProgramGroupDestroy( groups[g] );
		if( module ) optixModuleDestroy( module );
		pipeline = nullptr;  module = nullptr;  used.clear();
	}
};
// mray --sequence keeps the scene on the device from frame to frame (GpuRenderOptions::warm).
//  A triangle or sphere run's GAS is kept with the exact bytes it was built from, and the next
//  frame's run in the same place reuses it when its bytes are the same (a `deforming` mesh is
//  a run of its own, mesh.h, so a character changing shape rebuilds only its own GAS; the
//  IAS over the runs is rebuilt each frame, it is a handful of instances). The way Cycles and
//  the OptiX samples do it: a GAS per geometry, rebuilt only when that geometry changes.
struct WarmGas {
	std::vector<unsigned char> key;			// kind, flags, then the build input's bytes
	std::shared_ptr<DevBuf> gas;
	OptixTraversableHandle h = 0;
};
//  The scene's data arrays (triangles, materials, images, ...) are kept by name with a host
//  copy of what was sent: the same bytes again send nothing, the same size sends only the
//  MiB that differ (a deforming mesh's triangles in the middle of the scene's), anything else
//  goes up anew. An image_texture never changes once loaded, so it is kept by its number
//  (image_texture::id) and level count instead, with no host copy.
//  The hair's two GASes are kept while the curve arrays are the last frame's bytes, and the
//  subsurface walk's GASes while the triangles, the mesh keys and the surfaces that walk are.
struct WarmData {
	std::vector<unsigned char> host;
	std::shared_ptr<DevBuf> dev;
};
// a scene data array on the device: its own (one frame) or WarmGpu::data's (warm)
struct SceneBuf {
	std::shared_ptr<DevBuf> d;
	template<class T> T* as( void ) const { return d ? d->as<T>() : nullptr; }
};
struct WarmHair {
	DevBuf gas, gasIn;			// the curves, and the boxes of the inside query
	OptixTraversableHandle h = 0, hIn = 0;
};
struct WarmWalk {
	std::vector<int> key;		// per walking surface: triFirst, triCount, its keys' first vertex and number
	std::deque<DevBuf> gas;
	std::vector<std::pair<OptixTraversableHandle, int>> inst;	// (GAS, first triangle)
};
// the warm state of GpuRenderOptions::warm: the context and the pipelines made so far, and
//  the last frame's scene on the device
struct WarmGpu {
	OptixDeviceContext ctx = nullptr;
	cudaDeviceProp prop = {};
	std::deque<PipeSet> pipes;		// a deque: pointers to its entries stay valid
	std::vector<WarmGas> gas;		// the last frame's triangle and sphere runs, in order
	std::map<std::string, WarmData> data;
	std::map<std::pair<uint64_t, int>, std::shared_ptr<DevBuf>> images;	// (image's id, levels)
	WarmHair hair;
	WarmWalk walk;
	// did the last frame send these very bytes under that name? (before put() sends this one's)
	template<class T> bool sent( const char* name, const std::vector<T>& v ) const {
		auto it = data.find( name );
		return it != data.end() && it->second.dev && it->second.host.size() == v.size() * sizeof( T )
			&& ( v.empty() || !memcmp( it->second.host.data(), v.data(), v.size() * sizeof( T ) ) );
	}
};

// optixModuleCreate as tasks (mrt-179): MRT_GPU_COMPILE_THREADS=N of them at once, but none is started beside another
//  while this process holds over MRT_GPU_COMPILE_MB megabytes (they need a lot of memory); with MRT_GPU_COMPILE_DIR=DIR each
//  finished task's output is a file there, so a compile that is stopped goes on from them the next time. OptiX
//  names a task by its key (the code, the options); the file has the whole key before the output
static OptixResult compileModule( OptixDeviceContext ctx, const OptixModuleCompileOptions* modOpt, const OptixPipelineCompileOptions* pipeOpt,
		const char* ir, size_t irLen, char* log, size_t* logSize, OptixModule* module ){
	const char* asked = getenv( "MRT_GPU_COMPILE_THREADS" );
	const char* dir = getenv( "MRT_GPU_COMPILE_DIR" );
	const int threads = asked ? std::min( 64, atoi( asked ) ) : 0;
	const long most = getenv( "MRT_GPU_COMPILE_MB" ) ? atol( getenv( "MRT_GPU_COMPILE_MB" ) ) : 0;
	auto held = []{ std::ifstream f( "/proc/self/statm" );  long all = 0, res = 0;  f >> all >> res;  return res * ( sysconf( _SC_PAGESIZE ) / 1024 ) / 1024; };
	if( threads < 1 ) return optixModuleCreate( ctx, modOpt, pipeOpt, ir, irLen, log, logSize, module );
	const auto t0 = std::chrono::steady_clock::now();
	auto since = []( std::chrono::steady_clock::time_point t ){ return std::chrono::duration<double>( std::chrono::steady_clock::now() - t ).count(); };
	OptixTask first = nullptr;
	const OptixResult made = optixModuleCreateWithTasks( ctx, modOpt, pipeOpt, ir, irLen, log, logSize, module, &first );
	if( made != OPTIX_SUCCESS ) return made;
	std::mutex lock;
	std::condition_variable more;
	std::vector<OptixTask> todo;
	if( first ) todo.push_back( first );
	int busy = 0, done = 0, read = 0, unsaved = 0;
	double longest = 0.0, work = 0.0;
	OptixResult bad = OPTIX_SUCCESS;
	auto run = [&]( OptixTask task ){
		const auto t1 = std::chrono::steady_clock::now();
		enum { MOST = 64 };
		OptixTask next[MOST];
		unsigned made = 0;
		std::string key, name, was;
		size_t size = 0;
		OptixResult named = OPTIX_SUCCESS;
		if( dir && ( named = optixTaskGetSerializationKey( task, nullptr, &size ) ) == OPTIX_SUCCESS && size ){
			key.resize( size );
			if( optixTaskGetSerializationKey( task, &key[0], &size ) != OPTIX_SUCCESS ) key.clear();
		}
		if( !key.empty() ){
			uint64_t h[2] = { 0xcbf29ce484222325ULL, 0x9e3779b97f4a7c15ULL };
			for( unsigned char c : key ) for( uint64_t& x : h ) x = ( x ^ c ) * 0x100000001b3ULL;
			char n[48];
			snprintf( n, sizeof( n ), "/%016llx%016llx", (unsigned long long)h[0], (unsigned long long)h[1] );
			name = std::string( dir ) + n;
			std::ifstream f( name, std::ios::binary );
			was.assign( std::istreambuf_iterator<char>( f ), std::istreambuf_iterator<char>() );
		}
		bool had = false, saved = false;
		OptixResult r = OPTIX_SUCCESS;
		if( was.size() > key.size() && !key.empty() && !was.compare( 0, key.size(), key ) )
			had = optixTaskDeserializeOutput( task, was.data() + key.size(), was.size() - key.size(), next, MOST, &made ) == OPTIX_SUCCESS;
		if( !had && modOpt->numBoundValues && !name.empty() )		// (mrt-209: a picture whose set of constants was never compiled)
			cerr << "gpu: no stored program for these constants, " << name << ": OptiX takes it from its cache or compiles it now" << endl;
		if( !had ){
			made = 0;
			r = optixTaskExecute( task, next, MOST, &made );
			size = 0;
			if( r == OPTIX_SUCCESS && !key.empty() && optixTaskSerializeOutput( task, nullptr, &size ) == OPTIX_SUCCESS && size ){
				std::string out( size, 0 );
				if( optixTaskSerializeOutput( task, &out[0], &size ) == OPTIX_SUCCESS ){
					const std::string part = name + ".part" + std::to_string( (long)getpid() );		// (whole or not there at all)
					std::ofstream f( part, std::ios::binary );
					f << key << out;
					f.close();
					saved = f && !rename( part.c_str(), name.c_str() );
				}
			}
		}
		std::lock_guard<std::mutex> g( lock );
		const double t = since( t1 );
		if( r != OPTIX_SUCCESS && bad == OPTIX_SUCCESS ) bad = r;
		done++;  read += had;  work += t;  longest = std::max( longest, t );
		unsaved += dir && !had && !saved;
		todo.insert( todo.end(), next, next + made );
		if( t > 5.0 || made > 1 ) cerr << "gpu: compile: task " << done << ( had ? " read back" : saved ? " done and saved" : " done" ) << ", " << t << " s, gave "
			<< made << " more; " << todo.size() << " wait, " << busy - 1 << " run, " << held() << " MB, key " << key.size() << ( named == OPTIX_SUCCESS ? "" : optixGetErrorName( named ) ) << ", " << since( t0 ) << " s so far" << endl;
	};
	auto worker = [&](){
		std::unique_lock<std::mutex> g( lock );
		for( ;; ){
			while( !( todo.empty() ? !busy : !busy || !most || held() < most ) ) more.wait_for( g, std::chrono::seconds( 2 ) );
			if( todo.empty() ) break;		// none waits, and none runs that could make one
			const OptixTask task = todo.back();
			todo.pop_back();
			busy++;
			g.unlock();
			run( task );
			g.lock();
			busy--;
			more.notify_all();
		}
	};
	std::vector<std::thread> pool;
	for( int i = 1; i < threads; i++ ) pool.emplace_back( worker );
	worker();
	for( std::thread& t : pool ) t.join();
	cerr << "gpu: compiled as " << done << " tasks (" << read << " read back, " << unsaved << " not saved) by " << threads << " threads: " << since( t0 )
		<< " s, " << work << " s of work, the longest " << longest << " s" << endl;
	if( bad != OPTIX_SUCCESS ) return bad;
	OptixModuleCompileState state;
	const OptixResult asks = optixModuleGetCompilationState( *module, &state );
	return asks != OPTIX_SUCCESS ? asks : state == OPTIX_MODULE_COMPILE_STATE_COMPLETED ? OPTIX_SUCCESS : OPTIX_ERROR_INTERNAL_ERROR;
}

// mrt-209: launch parameters that are the same in every launch of a program, given to OptiX as constants (optix_types.h
//  OptixModuleCompileBoundValueEntry: it puts them in the place of the loads and takes out the code that they rule out). The
//  code for hair, for edge shells, for spectra and of switches that are off is in every program; a picture without them
//  carried it along: a loop round each optixTrace, and all that lives across it.
//  The normal way; MRT_GPU_BOUND=0 (environment) turns it off: one program for every value of the switches, slower, and with
//  motion and lamp paths together it did not compile within 14 GB of memory
static bool boundOn( void ){
	const char* e = getenv( "MRT_GPU_BOUND" );
	return !e || strcmp( e, "0" );
}
// as gpuRender sets them in LaunchParams (boundHolds compares the two at each launch)
static Switches switchesOf( const Scene& scene, bool everywhere, bool lamps ){
	Switches w;
	w.fireOnce = scene.fireOnce ? 1 : 0;
	w.fogRays = everywhere && lamps && scene.merges.on && scene.merges.rays && scene.merges.classes() ? 1 : 0;
	return w;
}
struct Bound { size_t at, bytes;  const char* name; };
// which ones, for this kind of program, and in V their values. Only what the PipeSet itself says: programs are kept by it
//  (WarmGas's frames). fogRays: only the programs of `all` have that member
static std::vector<Bound> boundOf( const PipeSet& P, LaunchParams& V ){
	std::vector<Bound> b;
	memset( &V, 0, sizeof( V ) );
	if( !P.bound ) return b;
#define BIND( member, value ) do{ V.member = value;  b.push_back( { offsetof( LaunchParams, member ), sizeof( V.member ), #member } ); }while( 0 )
	if( !P.curves ){
		BIND( curveInside, 0 );
		BIND( numHairBoxes, 0 );
	}
	if( !P.shells ) BIND( hasShells, 0 );
	if( P.all ) BIND( spectral.on, P.spec ? 1 : 0 );		// (the other programs run both sorts of scene)
	BIND( fireOnce, P.ways.fireOnce );
	if( P.all ) BIND( fogRays.on, P.ways.fogRays );
#undef BIND
	return b;
}
// does a launch say what its program was compiled for? A wrong constant is a wrong picture without a word, so each launch is asked
static bool boundHolds( const std::vector<Bound>& b, const LaunchParams& V, const LaunchParams& L ){
	for( const Bound& e : b )
		if( memcmp( (const char*)&V + e.at, (const char*)&L + e.at, e.bytes ) ){
			cerr << "gpu: the program was compiled for another value of LaunchParams::" << e.name << " than this launch has (MRT_GPU_BOUND)" << endl;
			return false;
		}
	return true;
}

static bool makePipeline( OptixDeviceContext ctx, PipeSet& P, bool trace ){
	auto stage = [&]( const char* what ){ if( trace ) cerr << "gpu: [trace] " << what << endl; };
	OptixModuleCompileOptions modOpt = {};
	modOpt.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
	modOpt.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
	modOpt.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
	const OptixModuleCompileOptions curveOpt = modOpt;		// (OptiX's own curve module reads no launch parameters)
	LaunchParams boundTo;
	std::vector<OptixModuleCompileBoundValueEntry> boundValues;
	for( const Bound& e : boundOf( P, boundTo ) ) boundValues.push_back( { e.at, e.bytes, (const char*)&boundTo + e.at, e.name } );
	if( !boundValues.empty() ){
		modOpt.boundValues = boundValues.data();
		modOpt.numBoundValues = (unsigned)boundValues.size();
		cerr << "gpu: the program is compiled for";
		for( const auto& e : boundValues ){
			cerr << " " << e.annotation << "=" << *(const int*)e.boundValuePtr;
		}
		cerr << " as constants (MRT_GPU_BOUND)" << endl;
	}
	OptixPipelineCompileOptions pipeOpt = {};
	// motion blur: instance -> motion transform -> GAS, and every trace carries its time
	pipeOpt.usesMotionBlur = P.motion;
	pipeOpt.traversableGraphFlags = P.motion ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY
	                                          : OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
	pipeOpt.numPayloadValues = 5;
	pipeOpt.numAttributeValues = 2;
	pipeOpt.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
	pipeOpt.pipelineLaunchParamsVariableName = "params";
	// spheres are custom primitives (__intersection__sphere), as is the hair's inside query
	pipeOpt.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM
		| ( P.curves ? OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CUBIC_BSPLINE : 0 );
	// mrt-135: the motion pipeline compiles the motion IR (programs.cu with MRT_MESH_KEYS:
	//  meshes with vertex keys, mesh.h motion_file, and tangents that move); the static one
	//  the IR without that code, so a scene without motion runs exactly the code it ran
	//  before (gpu README; topics/gpu-byte-identity-merged-branch-codegen)
	// the same again for both ways at glass (mrt-168: a path-traced scene with glass): every other scene runs
	//  the IR without it
	const struct { const unsigned char* ir; size_t len; } irs[2][2] = {		// [split][motion]
		{ { mrt_programs_ir, mrt_programs_ir_len }, { mrt_programs_motion_ir, mrt_programs_motion_ir_len } },
		{ { mrt_programs_split_ir, mrt_programs_split_ir_len }, { mrt_programs_motion_split_ir, mrt_programs_motion_split_ir_len } } };
	const struct { const unsigned char* ir; size_t len; } allIrs[2][2] = {		// [stars, glare or diffraction][motion]
		{ { mrt_programs_split_wax_gloss_join_all_ir, mrt_programs_split_wax_gloss_join_all_ir_len },
		  { mrt_programs_motion_split_wax_gloss_join_all_ir, mrt_programs_motion_split_wax_gloss_join_all_ir_len } },
		{ { mrt_programs_split_wax_gloss_join_all_lens_ir, mrt_programs_split_wax_gloss_join_all_lens_ir_len },
		  { mrt_programs_motion_split_wax_gloss_join_all_lens_ir, mrt_programs_motion_split_wax_gloss_join_all_lens_ir_len } } };
	const struct { const unsigned char* ir; size_t len; } eyeIrs[2][2] = {		// [stars, glare or diffraction][motion]
		{ { mrt_programs_split_wax_gloss_eye_ir, mrt_programs_split_wax_gloss_eye_ir_len }, { mrt_programs_motion_split_wax_gloss_eye_ir, mrt_programs_motion_split_wax_gloss_eye_ir_len } },
		{ { mrt_programs_split_wax_gloss_eye_lens_ir, mrt_programs_split_wax_gloss_eye_lens_ir_len }, { mrt_programs_motion_split_wax_gloss_eye_lens_ir, mrt_programs_motion_split_wax_gloss_eye_lens_ir_len } } };
	const bool lens = P.stars || P.glare || P.aim;
	const struct { const unsigned char* ir; size_t len; } specIrs[2][2] = {		// [stars, glare or diffraction][motion]
		{ { mrt_programs_split_wax_gloss_join_all_spec_ir, mrt_programs_split_wax_gloss_join_all_spec_ir_len },
		  { mrt_programs_motion_split_wax_gloss_join_all_spec_ir, mrt_programs_motion_split_wax_gloss_join_all_spec_ir_len } },
		{ { mrt_programs_split_wax_gloss_join_all_lens_spec_ir, mrt_programs_split_wax_gloss_join_all_lens_spec_ir_len },
		  { mrt_programs_motion_split_wax_gloss_join_all_lens_spec_ir, mrt_programs_motion_split_wax_gloss_join_all_lens_spec_ir_len } } };
	if( P.spec && !P.all ){
		cerr << "gpu: no program has spectra's lamp paths without all the others' code" << endl;
		return false;
	}
	const struct { const unsigned char* ir; size_t len; } roughIrs[2] = {		// [motion], with split
		{ mrt_programs_split_rough_ir, mrt_programs_split_rough_ir_len }, { mrt_programs_motion_split_rough_ir, mrt_programs_motion_split_rough_ir_len } };
	const struct { const unsigned char* ir; size_t len; } aimIrs[2][2] = {		// [rough][motion], all with split
		{ { mrt_programs_split_aim_ir, mrt_programs_split_aim_ir_len }, { mrt_programs_motion_split_aim_ir, mrt_programs_motion_split_aim_ir_len } },
		{ { mrt_programs_split_rough_aim_ir, mrt_programs_split_rough_aim_ir_len }, { mrt_programs_motion_split_rough_aim_ir, mrt_programs_motion_split_rough_aim_ir_len } } };
	// (mrt-193: lamp paths always go everywhere, so their code comes only with `all`; `lens` without it: lens_lamps or the lens's colours)
	if( !P.all && ( P.join || P.wax || P.gloss ) ){
		cerr << "gpu: no program has the lamp paths' code without lamp_paths_everywhere's (mrt-193)" << endl;
		return false;
	}
	const unsigned char* ir = P.spec ? specIrs[lens][P.motion].ir : P.all ? allIrs[lens][P.motion].ir : P.lens ? eyeIrs[lens][P.motion].ir : P.aim ? aimIrs[P.rough][P.motion].ir : P.rough ? roughIrs[P.motion].ir : irs[P.split][P.motion].ir;
	const size_t irLen = P.spec ? specIrs[lens][P.motion].len : P.all ? allIrs[lens][P.motion].len : P.lens ? eyeIrs[lens][P.motion].len : P.aim ? aimIrs[P.rough][P.motion].len : P.rough ? roughIrs[P.motion].len : irs[P.split][P.motion].len;
	char log[4096];
	size_t logSize = sizeof( log );
	OPTIX_CHECK( compileModule( ctx, &modOpt, &pipeOpt, (const char*)ir, irLen,
		log, &logSize, &P.module ) );
	stage( "module compiled" );
	if( P.curves ){
		OptixBuiltinISOptions cOpt = {};
		cOpt.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BSPLINE;
		cOpt.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
		cOpt.curveEndcapFlags = OPTIX_CURVE_ENDCAP_ON;	// as the curve GAS
		cOpt.usesMotionBlur = P.curveMotion ? 1 : 0;
		OPTIX_CHECK( optixBuiltinISModuleGet( ctx, &curveOpt, &pipeOpt, &cOpt, &P.curveModule ) );
	}

	// 0 raygen, 1-2 miss, 3-4 triangle and sphere hits, 5 the photon raygen (group A),
	//  6-7 the hair's curve hits and its inside query (group B), 8 Whitted's miss and
	//  9-11 its closest-hit on triangles, spheres, curves (group D: ray type 1), 12 the
	//  traced caustics' continuation callable (mnee.cuh; SBT callable 0), 13 a surface
	//  vertex's direct light (programs.cu __continuation_callable__direct; SBT callable 1),
	//  14 the raygen of the paths from the lamps (mrt-160), 15 the light in fog (mrt-207; SBT callable 3), 16 the camera's
	//  first point joined to a lit place (mrt-212; SBT callable 4), 17 a ray aimed at glowing gas (mrt-167; SBT callable 2), 18 the film
	//  points' own raygen (mrt-199; only P.join)
	OptixProgramGroupDesc desc[20] = {};
	desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
	desc[0].raygen.module = P.module;
	desc[0].raygen.entryFunctionName = lens && ( P.all || P.lens ) ? "__raygen__renderStarsGlare"		// (the only one there: programs.cu)
		: P.glare ? ( P.stars ? "__raygen__renderStarsGlare" : "__raygen__renderGlare" )
		: P.stars ? "__raygen__renderStars" : "__raygen__render";
	desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
	desc[1].miss.module = P.module;  desc[1].miss.entryFunctionName = "__miss__radiance";
	desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
	desc[2].miss.module = P.module;  desc[2].miss.entryFunctionName = "__miss__shadow";
	desc[3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
	desc[3].hitgroup.moduleCH = P.module;  desc[3].hitgroup.entryFunctionNameCH = "__closesthit__triangle";
	desc[3].hitgroup.moduleAH = P.module;  desc[3].hitgroup.entryFunctionNameAH = "__anyhit__triangle";
	desc[4].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
	desc[4].hitgroup.moduleCH = P.module;  desc[4].hitgroup.entryFunctionNameCH = "__closesthit__sphere";
	desc[4].hitgroup.moduleAH = P.module;  desc[4].hitgroup.entryFunctionNameAH = "__anyhit__sphere";
	desc[4].hitgroup.moduleIS = P.module;  desc[4].hitgroup.entryFunctionNameIS = "__intersection__sphere";
	desc[5].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;		// caustic photons (photon.h)
	desc[5].raygen.module = P.module;  desc[5].raygen.entryFunctionName = "__raygen__photons";
	desc[6].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
	desc[6].hitgroup.moduleCH = P.module;  desc[6].hitgroup.entryFunctionNameCH = "__closesthit__curve";
	desc[6].hitgroup.moduleAH = P.module;  desc[6].hitgroup.entryFunctionNameAH = "__anyhit__curve";
	desc[6].hitgroup.moduleIS = P.curveModule;  desc[6].hitgroup.entryFunctionNameIS = nullptr;
	desc[7].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;		// the hair's inside query: intersection only
	desc[7].hitgroup.moduleIS = P.module;  desc[7].hitgroup.entryFunctionNameIS = "__intersection__curveInside";
	desc[8].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
	desc[8].miss.module = P.module;  desc[8].miss.entryFunctionName = "__miss__whitted";
	desc[9].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
	desc[9].hitgroup.moduleCH = P.module;  desc[9].hitgroup.entryFunctionNameCH = "__closesthit__whitted";
	desc[10].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
	desc[10].hitgroup.moduleCH = P.module;  desc[10].hitgroup.entryFunctionNameCH = "__closesthit__whitted";
	desc[10].hitgroup.moduleIS = P.module;  desc[10].hitgroup.entryFunctionNameIS = "__intersection__sphere";
	desc[11].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
	desc[11].hitgroup.moduleCH = P.module;  desc[11].hitgroup.entryFunctionNameCH = "__closesthit__whitted";
	desc[11].hitgroup.moduleIS = P.curveModule;  desc[11].hitgroup.entryFunctionNameIS = nullptr;
	desc[12].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
	desc[12].callables.moduleCC = P.module;  desc[12].callables.entryFunctionNameCC = "__continuation_callable__mnee";
	desc[13].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
	desc[13].callables.moduleCC = P.module;  desc[13].callables.entryFunctionNameCC = "__continuation_callable__direct";
	desc[14].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
	desc[14].raygen.module = P.module;  desc[14].raygen.entryFunctionName = "__raygen__lamps";
	desc[15].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
	desc[15].callables.moduleCC = P.module;  desc[15].callables.entryFunctionNameCC = "__continuation_callable__fog";
	desc[16].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
	desc[16].callables.moduleCC = P.module;  desc[16].callables.entryFunctionNameCC = "__continuation_callable__near";
	desc[17].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
	desc[17].callables.moduleCC = P.module;  desc[17].callables.entryFunctionNameCC = "__continuation_callable__glow";
	desc[18].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
	desc[18].raygen.module = P.module;  desc[18].raygen.entryFunctionName = "__raygen__images";
	// without hair, the curve groups are left out (6, 7, 11 unused)
	P.used = { 0, 1, 2, 3, 4, 5, 8, 9, 10, 12, 13, 14, 15, 16, 17 };
	desc[19].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;		// mrt-212: the lamp paths' hits in the fog along a ray (GpuFogRays)
	desc[19].hitgroup.moduleIS = P.module;  desc[19].hitgroup.entryFunctionNameIS = "__intersection__fogRay";
	desc[19].hitgroup.moduleAH = P.module;  desc[19].hitgroup.entryFunctionNameAH = "__anyhit__fogRay";
	if( P.join ) P.used.push_back( 18 );
	if( P.all ) P.used.push_back( 19 );
	if( P.curves ){ P.used.push_back( 6 );  P.used.push_back( 7 );  P.used.push_back( 11 ); }
	OptixProgramGroupOptions pgOpt = {};
	for( unsigned g : P.used ){
		logSize = sizeof( log );
		OPTIX_CHECK( optixProgramGroupCreate( ctx, &desc[g], 1, &pgOpt, log, &logSize, &P.groups[g] ) );
	}
	stage( "program groups created" );
	std::vector<OptixProgramGroup> linked;
	for( unsigned g : P.used ) linked.push_back( P.groups[g] );

	// Whitted recurses from closest-hit: castRay down to recDepth 10, then a shadow ray
	//  or probe from the deepest hit (the path tracer alone traces from raygen only)
	const unsigned traceDepth = P.depth;
	// optix_host.h, optixPipelineSetStackSize: "For IAS -> MT (motion transform) -> GAS, the maxTraversableGraphDepth is three"
	const unsigned graphDepth = P.motion ? 3 : 2;
	OptixPipelineLinkOptions linkOpt = {};
	linkOpt.maxTraceDepth = traceDepth;
	logSize = sizeof( log );
	OPTIX_CHECK( optixPipelineCreate( ctx, &pipeOpt, &linkOpt, linked.data(), (unsigned)linked.size(), log, &logSize, &P.pipeline ) );
	stage( "pipeline created" );
	{
		OptixStackSizes ss = {};
		for( OptixProgramGroup g : linked ) OPTIX_CHECK( optixUtilAccumulateStackSizes( g, &ss, P.pipeline ) );
		unsigned dcTrav, dcState, cont;
		OPTIX_CHECK( optixUtilComputeStackSizes( &ss, traceDepth, 1, 0, &dcTrav, &dcState, &cont ) );		// raygen -> one callable
		OPTIX_CHECK( optixPipelineSetStackSize( P.pipeline, dcTrav, dcState, cont, graphDepth ) );
		cerr << "gpu: camera's pipeline: continuation stack " << cont << " B a thread (raygen " << ss.cssRG << ", callable " << ss.cssCC << ")" << endl;
	}
	// mrt-199: a second pipeline for the film points' launches, of the same module's program groups: their raygen
	//  (__raygen__images), the misses and the hits they trace into, no callable. Tracing from the raygen alone, depth 1
	if( P.join ){
		std::vector<OptixProgramGroup> few{ P.groups[18], P.groups[1], P.groups[2], P.groups[3], P.groups[4] };
		if( P.curves ){ few.push_back( P.groups[6] );  few.push_back( P.groups[7] ); }
		OptixPipelineLinkOptions fewOpt = {};
		fewOpt.maxTraceDepth = 1;
		logSize = sizeof( log );
		OPTIX_CHECK( optixPipelineCreate( ctx, &pipeOpt, &fewOpt, few.data(), (unsigned)few.size(), log, &logSize, &P.images ) );
		OptixStackSizes ss = {};
		for( OptixProgramGroup g : few ) OPTIX_CHECK( optixUtilAccumulateStackSizes( g, &ss, P.images ) );
		unsigned dcTrav, dcState, cont;
		OPTIX_CHECK( optixUtilComputeStackSizes( &ss, 1, 0, 0, &dcTrav, &dcState, &cont ) );
		OPTIX_CHECK( optixPipelineSetStackSize( P.images, dcTrav, dcState, cont, graphDepth ) );
		// mrt-199 (measuring): the raygen's continuation stack is what a lane keeps across a trace (saved before, read back after)
		cerr << "gpu: lamp images' pipeline: continuation stack " << cont << " B a thread (raygen " << ss.cssRG << ", closest hit " << ss.cssCH << ", miss " << ss.cssMS
			<< ", any hit " << ss.cssAH << ", intersection " << ss.cssIS << ")" << ( logSize > 1 ? "; optix: " : "" ) << ( logSize > 1 ? log : "" ) << endl;
		stage( "film points' pipeline created" );
	}
	return true;
}

// mrt-223: the box round ONE segment's tube, for the inside query. It used to go round the 4 control points, which lie far outside a uniform
//  B-spline's segment: in long hair a point was in hundreds of such boxes, each of them a search for the strand's wall.
// It holds every point the query can find in this segment:
//  - on [0,1] the segment is the cubic Bezier curve of the points z below (the B-spline's own change of basis); its weights there are none
//    negative and sum to 1, so the centre line stays between the least and the greatest z, axis by axis;
//  - the radius goes by the B-spline's weights, also none negative with the sum 1: never above the widest of the 4;
//  - hair::tubeDistance( x ) < 0 says that x is nearer to a centre c(u), u in [0,1], than the radius there: on every axis within r of it.
//    (the walk to a neighbour in strandDepth ends in the segment that holds x, whose own box this is; the discs at a strand's ends only take away);
//  - rounding: z, c(u) and the blend of two shutter keys are sums of products of coordinates no greater than M with weights that sum to 1. The errors
//    of the weights (15 units), of the sums (6) and of the blend (3) stay under 32 units of 2^-24 M; the radius' own under the 1 %.
//  Between two shutter keys z, M and the box are blended by the same straight line, so all of it holds there too
static OptixAabb strandBox( const float4* p ){
	float r = 0.0f, lo[3], hi[3];
	for( int k = 0; k < 4; k++ ) r = std::max( r, p[k].w );
	for( int axis = 0; axis < 3; axis++ ){
		double q[4], M = 0.0;
		for( int k = 0; k < 4; k++ ){ q[k] = axis == 0 ? p[k].x : axis == 1 ? p[k].y : p[k].z;  M = std::max( M, std::fabs( q[k] ) ); }
		const double z[4] = { ( q[0] + 4 * q[1] + q[2] ) / 6, ( 2 * q[1] + q[2] ) / 3, ( q[1] + 2 * q[2] ) / 3, ( q[1] + 4 * q[2] + q[3] ) / 6 };
		const double grow = 1.01 * r + M / ( 1 << 19 );
		lo[axis] = std::nextafter( (float)( *std::min_element( z, z + 4 ) - grow ), -INFINITY );
		hi[axis] = std::nextafter( (float)( *std::max_element( z, z + 4 ) + grow ), INFINITY );
	}
	return { lo[0], lo[1], lo[2], hi[0], hi[1], hi[2] };
}

// mrt-206 (hair_box.h): LaunchParams::hairBoxes, from every shutter key's points
static void hairBoxesOf( const GpuSceneBuilder& B, LaunchParams& P ){
	P.numHairBoxes = 0;
	if( !P.curveInside ) return;
	std::map<int, std::pair<HairBox, float> > of;		// a hair surface's points, and its widest radius
	auto at = of.end();
	for( size_t key = 0; key < (size_t)B.curveKeys; key++ ) for( const GpuCurveSeg& c : B.curveSegs ){
		if( at == of.end() || at->first != c.surface ) at = of.emplace( c.surface, std::make_pair( HairBox{ f3( 1e30f ), f3( -1e30f ) }, 0.0f ) ).first;
		for( int k = 0; k < 4; k++ ){
			const float4& q = B.curvePoints[key * B.curvePointCount + c.first + k];
			at->second.first = hairBoxOf( at->second.first, HairBox{ f3( q.x, q.y, q.z ), f3( q.x, q.y, q.z ) } );
			at->second.second = std::max( at->second.second, q.w );
		}
	}
	std::vector<HairBox> boxes;
	for( const auto& s : of ) boxes.push_back( grownHairBox( s.second.first, s.second.second ) );
	joinHairBoxes( boxes );
	P.numHairBoxes = (int)boxes.size();
	std::copy( boxes.begin(), boxes.end(), P.hairBoxes );
	cerr << "gpu: hair: a ray asks whether it starts inside a strand in " << boxes.size() << " box(es) round " << of.size() << " hair surface(s)" << endl;
}

// mrt-223 (near_set.h): what of the scene a ray from far off is asked for by a new start, one Thing a surface, from the numbers the trees are built of
static nearset::Set nearSetOf( const GpuSceneBuilder& B ){
	std::vector<nearset::Thing> things( B.materials.size() );
	auto moved = [&]( int surf, const float3& lo, const float3& hi ){		// a box, at every key of its surface's motion
		const int mo = B.materials[surf].motion;
		nearset::Thing& t = things[surf];
		if( mo < 0 ){ t.grow( lo.x, lo.y, lo.z );  t.grow( hi.x, hi.y, hi.z );  return; }
		const GpuMotion& m = B.motions[mo];
		for( int k = 0; k < m.nKeys; k++ ) for( int c = 0; c < 8; c++ ){
			const float* M = &B.motionKeys[12 * ( m.first + k )];
			const double x = c & 1 ? hi.x : lo.x, y = c & 2 ? hi.y : lo.y, z = c & 4 ? hi.z : lo.z;
			t.grow( M[0] * x + M[1] * y + M[2] * z + M[3], M[4] * x + M[5] * y + M[6] * z + M[7], M[8] * x + M[9] * y + M[10] * z + M[11] );
		}
	};
	auto lowest = []( const float3& a, const float3& b ){ return f3( std::min( a.x, b.x ), std::min( a.y, b.y ), std::min( a.z, b.z ) ); };
	auto highest = []( const float3& a, const float3& b ){ return f3( std::max( a.x, b.x ), std::max( a.y, b.y ), std::max( a.z, b.z ) ); };
	const size_t shells = std::min( B.triangles.size(), (size_t)std::max( 0, B.shellBase ) );
	std::vector<std::pair<float3, float3> > own( things.size(), std::make_pair( f3( 1e30f ), f3( -1e30f ) ) );
	for( size_t i = 0; i < shells; i++ ){
		const GpuTriangle& t = B.triangles[i];
		std::pair<float3, float3>& b = own[t.surface];
		b.first = lowest( b.first, lowest( t.v0, lowest( t.v1, t.v2 ) ) );  b.second = highest( b.second, highest( t.v0, highest( t.v1, t.v2 ) ) );
	}
	for( const GpuDeform& d : B.deforms ) for( size_t i = 0; i < 3 * (size_t)d.triCount * d.nKeys; i++ ){
		std::pair<float3, float3>& b = own[B.triangles[d.triFirst].surface];
		b.first = lowest( b.first, B.deformVerts[d.first + i] );  b.second = highest( b.second, B.deformVerts[d.first + i] );
	}
	for( const GpuSphere& q : B.spheres ){
		std::pair<float3, float3>& b = own[q.surface];
		b.first = lowest( b.first, q.center - f3( q.radius ) );  b.second = highest( b.second, q.center + f3( q.radius ) );
	}
	for( size_t i = 0; i < own.size(); i++ ) if( own[i].first.x <= own[i].second.x ) moved( (int)i, own[i].first, own[i].second );
	std::vector<float> wide( things.size(), 0.0f );
	for( size_t key = 0; key < (size_t)B.curveKeys; key++ ) for( const GpuCurveSeg& c : B.curveSegs ) for( int k = 0; k < 4; k++ ){
		const float4& q = B.curvePoints[key * B.curvePointCount + c.first + k];
		const double r = 1.01 * q.w;
		things[c.surface].grow( q.x - r, q.y - r, q.z - r );  things[c.surface].grow( q.x + r, q.y + r, q.z + r );
		wide[c.surface] = std::max( wide[c.surface], q.w );
	}
	const double reach = nearset::reachOf( things ), under = nearset::smallUnder( reach );
	for( size_t i = 0; i < shells; i++ ){
		const GpuTriangle& t = B.triangles[i];
		const float3 s = highest( t.v0, highest( t.v1, t.v2 ) ) - lowest( t.v0, lowest( t.v1, t.v2 ) );
		things[t.surface].smallOne( std::max( s.x, std::max( s.y, s.z ) ), under );
	}
	for( size_t i = 0; i < things.size(); i++ ){ if( wide[i] > 0.0f ) things[i].strands( wide[i] );  else things[i].meshDone(); }
	nearset::Set S = nearset::make( things, reach );
	// all strands are one tree: all of them or none
	for( const GpuCurveSeg& c : B.curveSegs ) if( !S.boxes.empty() && !S.in[c.surface] ){ S.off = "a strand lies in no box";  S.boxes.clear();  S.in.assign( S.in.size(), 0 ); }
	if( S.off ) cerr << "gpu: warning: near set: " << S.off << ": every ray goes whole" << endl;
	if( !S.boxes.empty() ){
		cerr << "gpu: near set: the scene reaches " << reach << "; " << S.fine << " fine object(s), all in " << S.boxes.size() << " box(es), " << S.held << " object(s) in them; a ray from over " << S.far << " off asks for those from the box's edge on, for all else by the way there" << endl;
		for( const nearset::Box& b : S.boxes ) cerr << "gpu: near set: box (" << b.lo[0] << " " << b.lo[1] << " " << b.lo[2] << ") to (" << b.hi[0] << " " << b.hi[1] << " " << b.hi[2] << ")" << endl;
	}
	return S;
}

// mray.cc refineTile's test, between the passes: a pixel takes the rest of its samples
//  if its own first samples differ, or its mean differs from a neighbour's, or the
//  pilot's sample variance pooled over the window around it says an unrefined pixel
//  would be noisier than the threshold (mray.cc pilotNoise, mrt-106)
static bool refineFlags( const DevBuf& dAccum, const DevBuf& dLo, const DevBuf& dHi, const DevBuf& dSq,
		DevBuf& dRefine, unsigned nx, unsigned ny, double thr, size_t& count ){
	const size_t n = (size_t)nx * ny;
	std::vector<float4> acc( n ), lo( n ), hi( n ), sq( n );
	CUDA_CHECK( cudaMemcpy( acc.data(), dAccum.p, n * sizeof( float4 ), cudaMemcpyDeviceToHost ) );
	CUDA_CHECK( cudaMemcpy( lo.data(), dLo.p, n * sizeof( float4 ), cudaMemcpyDeviceToHost ) );
	CUDA_CHECK( cudaMemcpy( hi.data(), dHi.p, n * sizeof( float4 ), cudaMemcpyDeviceToHost ) );
	CUDA_CHECK( cudaMemcpy( sq.data(), dSq.p, n * sizeof( float4 ), cudaMemcpyDeviceToHost ) );
	auto md = []( double ax, double ay, double az, double bx, double by, double bz ){
		return std::max( { fabs( ax - bx ), fabs( ay - by ), fabs( az - bz ) } );
	};
	std::vector<double> m( 3 * n );
	for( size_t i = 0; i < n; i++ ){
		const double w = acc[i].w > 0.0f ? acc[i].w : 1.0;
		m[3*i] = acc[i].x / w;  m[3*i+1] = acc[i].y / w;  m[3*i+2] = acc[i].z / w;
	}
	auto nd = [&]( size_t i, size_t j ){ return md( m[3*i], m[3*i+1], m[3*i+2], m[3*j], m[3*j+1], m[3*j+2] ) > thr; };
	// each pixel's pilot sample variance (mray.cc renderTile's baseVar), from the sums
	std::vector<double> v( 3 * n );
	for( size_t i = 0; i < n; i++ ){
		const double w = acc[i].w;
		if( w < 2.0 ) continue;
		const double s[3] = { acc[i].x, acc[i].y, acc[i].z }, q[3] = { sq[i].x, sq[i].y, sq[i].z };
		for( int ch = 0; ch < 3; ch++ ) v[3*i+ch] = std::max( 0.0, ( q[ch] - s[ch] * s[ch] / w ) / ( w - 1.0 ) );
	}
	const int R = 4;		// mray.cc WINDOW_R
	auto pilotNoise = [&]( unsigned px, unsigned py ){
		const int x0 = std::max( 0, (int)px - R ), x1 = std::min( (int)nx - 1, (int)px + R ),
				  y0 = std::max( 0, (int)py - R ), y1 = std::min( (int)ny - 1, (int)py + R );
		double t[3] = { 0.0, 0.0, 0.0 };
		for( int y = y0; y <= y1; y++ )
			for( int x = x0; x <= x1; x++ )
				for( int ch = 0; ch < 3; ch++ ) t[ch] += v[3 * ( x + (size_t)y * nx ) + ch];
		const double k = ( x1 - x0 + 1 ) * ( y1 - y0 + 1 );
		return sqrt( std::max( { t[0], t[1], t[2] } ) / ( k * ADAPT_BASE ) );
	};
	std::vector<unsigned char> f( n );
	count = 0;
	for( unsigned py = 0; py < ny; py++ )
		for( unsigned px = 0; px < nx; px++ ){
			const size_t i = px + (size_t)py * nx;
			bool r = md( lo[i].x, lo[i].y, lo[i].z, hi[i].x, hi[i].y, hi[i].z ) > thr;
			if( !r && px > 0 )      r = nd( i, i - 1 );
			if( !r && px + 1 < nx ) r = nd( i, i + 1 );
			if( !r && py > 0 )      r = nd( i, i - nx );
			if( !r && py + 1 < ny ) r = nd( i, i + nx );
			if( !r ) r = pilotNoise( px, py ) > thr;
			f[i] = r;
			count += r;
		}
	CUDA_CHECK( cudaMemcpy( dRefine.p, f.data(), n, cudaMemcpyHostToDevice ) );
	return true;
}

// mray.cc noiseRound on the device's sums: a pixel goes on while it or a neighbour is
//  over the target (Cycles' error, Dammertz et al. 2010). dAccum/dAccumA: the decision
//  buffer's sums (all, even half; mrt-106), never the image's. active: how many go on
static bool noiseRoundGpu( const DevBuf& dAccum, const DevBuf& dAccumA, DevBuf& dActive,
		unsigned nx, unsigned ny, double target, size_t& active ){
	const size_t n = (size_t)nx * ny;
	std::vector<float4> acc( n ), half( n );
	std::vector<unsigned char> act( n );
	CUDA_CHECK( cudaMemcpy( acc.data(), dAccum.p, n * sizeof( float4 ), cudaMemcpyDeviceToHost ) );
	CUDA_CHECK( cudaMemcpy( half.data(), dAccumA.p, n * sizeof( float4 ), cudaMemcpyDeviceToHost ) );
	CUDA_CHECK( cudaMemcpy( act.data(), dActive.p, n, cudaMemcpyDeviceToHost ) );
	std::vector<unsigned char> over( n, 0 );
	for( size_t i = 0; i < n; i++ ){
		if( !act[i] || acc[i].w <= 0.0f || half[i].w <= 0.0f ) continue;
		const double Ir = acc[i].x / acc[i].w, Ig = acc[i].y / acc[i].w, Ib = acc[i].z / acc[i].w;
		const double Ar = half[i].x / half[i].w, Ag = half[i].y / half[i].w, Ab = half[i].z / half[i].w;
		const double err = ( fabs( Ir - Ar ) + fabs( Ig - Ag ) + fabs( Ib - Ab ) ) / ( 0.0001 + sqrt( std::max( 0.0, Ir + Ig + Ib ) ) );
		over[i] = err > target;
	}
	active = 0;
	for( unsigned py = 0; py < ny; py++ )
		for( unsigned px = 0; px < nx; px++ ){
			const size_t i = px + (size_t)py * nx;
			bool on = false;
			for( int dy = -1; dy <= 1 && !on; dy++ )
				for( int dx = -1; dx <= 1 && !on; dx++ ){
					const int qx = (int)px + dx, qy = (int)py + dy;
					if( qx < 0 || qy < 0 || qx >= (int)nx || qy >= (int)ny ) continue;
					on = over[qx + (size_t)qy * nx];
				}
			act[i] = act[i] && on;
			active += act[i];
		}
	CUDA_CHECK( cudaMemcpy( dActive.p, act.data(), n, cudaMemcpyHostToDevice ) );
	return true;
}

std::shared_ptr<GpuSceneBuilder> gpuLayout( Scene& scene, bool sequence ){
	auto B = std::make_shared<GpuSceneBuilder>();
	static tieFaces::Kept tieKept;
	if( sequence ) B->tieKept = &tieKept;
	B->build( scene );
	clocklog::mark( "the scene laid out for the card" );
	return B;
}

bool gpuRender( Scene& scene, const GpuCameraIn& camIn, const GpuRenderOptions& opt,
		std::vector<gmVector3>& image, std::vector<gmVector3>& aovAlbedo,
		std::vector<gmVector3>& aovNormal, std::vector<float>& aovInk ){
	using clock = std::chrono::steady_clock;
	const auto t0 = clock::now();
	auto ms = []( clock::time_point a ){ return std::chrono::duration<double, std::milli>( clock::now() - a ).count(); };

	// MRT_GPU_TRACE=1: a line at each stage of the set-up (to find where it stops)
	const bool trace = getenv( "MRT_GPU_TRACE" ) != nullptr;
	// (with what the card's memory holds, once there is a card: the rest of what is in use is OptiX's, CUDA's and other programs')
	bool cardUp = false;
	auto cardHolds = [&]() -> std::string {
		size_t room = 0, all = 0;
		if( !cardUp || cudaMemGetInfo( &room, &all ) != cudaSuccess ) return "";
		return "; the card: " + std::to_string( ( all - room ) >> 20 ) + " MiB in use, " + std::to_string( room >> 20 ) + " free, " + std::to_string( DevBuf::all >> 20 ) + " in this program's buffers";
	};
	auto stage = [&]( const std::string& what ){ if( trace ) cerr << "gpu: [trace] " << what << cardHolds() << endl; };
	// the Whitted integrator (group D): castRay per camera sample (programs.cu, whitted.cuh)
	const bool whitted = scene.settings.integrator != INTEGRATOR_PATH;
	const std::shared_ptr<GpuSceneBuilder> layout = opt.layout ? opt.layout : gpuLayout( scene, opt.warm );
	GpuSceneBuilder& B = *layout;
	// Whitted's shadow rays are occluded(): a thin-walled sheet blocks them as anything does
	if( whitted ) B.thinShells = 0;
	// calcPointColor runs (Whitted, or path.cc's Whitted branch): ray type 1 recurses
	bool needWhitted = whitted;
	for( const GpuMaterial& m : B.materials ) if( m.w.pathWhitted ) needWhitted = true;
	if( B.triangles.empty() && B.spheres.empty() && B.curveSegs.empty() ){
		cerr << "gpu: nothing to render (no triangles, spheres or hair)" << endl;
		return false;
	}

	stage( "scene exported" );
	// CUDA and OptiX (opt.warm: once per process, kept for the next frame)
	static WarmGpu warm;
	OptixDeviceContext ctx = warm.ctx;
	cudaDeviceProp& prop = warm.prop;
	if( !ctx ){
		int devices = 0;
		if( cudaGetDeviceCount( &devices ) != cudaSuccess || devices == 0 ){
			cerr << "gpu: no CUDA device (" << cudaGetErrorString( cudaGetLastError() ) << ")" << endl;
			return false;
		}
		CUDA_CHECK( cudaFree( 0 ) );
		CUDA_CHECK( cudaGetDeviceProperties( &prop, 0 ) );
		{
			const OptixResult r = optixInit();
			if( r != OPTIX_SUCCESS ){
				cerr << "gpu: optixInit() failed: " << optixGetErrorName( r ) << endl;
				if( r == OPTIX_ERROR_LIBRARY_NOT_FOUND || r == OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND )
					cerr << "gpu: the driver's OptiX library libnvoptix.so.1 was not found or is a stub. Under WSL2 the\n"
						"     Windows driver ships only a loader; see src/gpu/README.md (\"WSL2\")" << endl;
				return false;
			}
		}
		OptixDeviceContextOptions ctxOpt = {};
		ctxOpt.logCallbackFunction = optixLog;
		ctxOpt.logCallbackLevel = 4;
		OPTIX_CHECK( optixDeviceContextCreate( 0, &ctxOpt, &ctx ) );
		if( opt.warm ) warm.ctx = ctx;
		// mrt-116: the disk cache holds one compiled module per build and pipeline variant,
		//  ~160 MB each, and OptiX's default size kept only ~9 of them (1.4 GB), so a few
		//  builds or variants evicted each other. Room for ~25; OPTIX_CACHE_MAXSIZE still rules
		//  (OptiX ignores this call when it is set; 0 turns the cache off, for a cold JIT).
		if( !getenv( "OPTIX_CACHE_MAXSIZE" ) ){
			const OptixResult r = optixDeviceContextSetCacheDatabaseSizes( ctx, size_t( 4 ) << 30, size_t( 6 ) << 30 );
			if( r != OPTIX_SUCCESS ) cerr << "gpu: optix disk cache size not set: " << optixGetErrorName( r ) << endl;
		}
		if( trace ){
			char where[1024] = "";
			size_t lo = 0, hi = 0;
			int on = 0;
			optixDeviceContextGetCacheEnabled( ctx, &on );
			optixDeviceContextGetCacheLocation( ctx, where, sizeof( where ) );
			optixDeviceContextGetCacheDatabaseSizes( ctx, &lo, &hi );
			cerr << "gpu: [trace] optix disk cache " << ( on ? "on" : "off" ) << ", " << where << ", sizes "
				<< ( lo >> 20 ) << " / " << ( hi >> 20 ) << " MiB" << endl;
		}
	}
	// a single frame gives everything back at the end
	struct CtxGuard{ OptixDeviceContext c; ~CtxGuard(){ if( c ) optixDeviceContextDestroy( c ); } } ctxGuard{ opt.warm ? nullptr : ctx };
	clocklog::mark( "CUDA and OptiX started" );
	const double tInit = ms( t0 );		// scene export + CUDA and OptiX start-up (seconds under WSL2 at times)

	// geometry: a triangle GAS, a sphere GAS, a hair-curve GAS and the hair's inside
	//  query (a box per curve segment) under one IAS (instance 0-3 -> SBT records 0-3)
	DevBuf dInstances, ias;
	OptixTraversableHandle hTop = 0;
	WarmHair ownHair;
	WarmHair& hair = opt.warm ? warm.hair : ownHair;
	WarmWalk ownWalk;
	WarmWalk& walk = opt.warm ? warm.walk : ownWalk;
	const bool hasCurves = !B.curveSegs.empty();
	// hair.cc's curves are Embree round B-splines, open at both ends, which hair.cc closes with flat discs
	const unsigned curveEndcaps = OPTIX_CURVE_ENDCAP_ON;
	// any-hit only with thin-walled sheets (shadow rays pass them; programs.cu
	//  shadowAnyHit), once per primitive so a sheet's 1 - R is taken once per crossing
	const unsigned geomFlags = B.thinShells ? OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL
	                                        : OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
	// triangles and spheres in runs of the same (shell, motion): a GAS each, a moving
	//  run under an OptixMatrixMotionTransform of its surface's keys (time 0..1)
	struct Run { size_t first, count; int motion; bool shell, sphere; OptixTraversableHandle h; int deform; };
	std::vector<Run> runs;
	const nearset::Set nearSet = nearSetOf( B );		// mrt-223: its objects and the others are never in one tree
	// a deforming mesh's triangles are a run of their own (WarmGas)
	auto ownRun = [&]( size_t j ){
		const int a = B.triangles[j - 1].surface, b = B.triangles[j].surface;
		return a != b && ( B.surfDeforming[a] || B.surfDeforming[b] || nearSet.in[a] != nearSet.in[b] );
	};
	for( size_t i = 0; i < B.triangles.size(); ){
		const bool shell = (int)i >= B.shellBase;
		const int mo = B.materials[B.triangles[i].surface].motion;
		size_t j = i + 1;
		while( j < B.triangles.size() && ( (int)j >= B.shellBase ) == shell && B.materials[B.triangles[j].surface].motion == mo
				&& !ownRun( j ) ) j++;
		runs.push_back( Run{ i, j - i, mo, shell, false, 0, B.deformOf( B.triangles[i].surface ) } );
		i = j;
	}
	for( size_t i = 0; i < B.spheres.size(); ){
		const int mo = B.materials[B.spheres[i].surface].motion;
		size_t j = i + 1;
		while( j < B.spheres.size() && B.materials[B.spheres[j].surface].motion == mo && nearSet.in[B.spheres[j].surface] == nearSet.in[B.spheres[i].surface] ) j++;
		runs.push_back( Run{ i, j - i, mo, false, true, 0, -1 } );
		i = j;
	}
	cardUp = true;
	stage( "OptiX up" );
	const bool hasMotion = !B.motions.empty() || !B.deforms.empty() || B.curveKeys > 1 || scene.camMotion.on();		// (mrt-209: the camera's own movement too)
	std::deque<DevBuf> runBufs;		// motion transforms
	std::vector<WarmGas> gasNow;	// this frame's runs (warm: kept for the next)
	gasNow.reserve( runs.size() );
	size_t gasKept = 0;
	const unsigned shellFlags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
	for( Run& R : runs ){
		OptixBuildInput in = {};
		std::vector<float3> v;
		WarmGas& W = gasNow.emplace_back();
		DevBuf corners;		// or the spheres' boxes: needed for the build only
		W.gas = std::make_shared<DevBuf>();
		// the cache key: what kind of run, its flags, then the bytes the GAS is built from.
		//  Kept: compared in place and moved over, so a big static run is not copied each frame.
		const size_t at = gasNow.size() - 1;
		bool kept = false;
		auto keyOf = [&]( const void* p, size_t bytes ){
			if( !opt.warm ) return;
			const unsigned char head[3] = { (unsigned char)( R.sphere ? 1 : R.deform >= 0 ? 2 : 0 ), (unsigned char)R.shell, (unsigned char)B.thinShells };
			if( at < warm.gas.size() ){
				const std::vector<unsigned char>& k = warm.gas[at].key;
				kept = k.size() == 3 + bytes && !memcmp( k.data(), head, 3 ) && ( !bytes || !memcmp( k.data() + 3, p, bytes ) );
				if( kept ) return;
			}
			W.key.assign( head, head + 3 );
			W.key.insert( W.key.end(), (const unsigned char*)p, (const unsigned char*)p + bytes );
		};
		auto reuse = [&]( void ){ return kept; };
		CUdeviceptr vb;
		std::vector<CUdeviceptr> vbKeys;		// a keyed mesh's run: a vertex buffer per key
		unsigned gasKeys = 1;
		if( !R.sphere ){
			v.reserve( R.count * 3 );
			for( size_t i = R.first; i < R.first + R.count; i++ ){
				const GpuTriangle& t = B.triangles[i];
				v.push_back( t.v0 );  v.push_back( t.v1 );  v.push_back( t.v2 );
			}
			if( R.deform >= 0 ){		// keys 1..: the run's triangles there, after key 0's
				const GpuDeform& d = B.deforms[R.deform];
				gasKeys = (unsigned)d.nKeys;
				v.insert( v.end(), B.deformVerts.begin() + d.first + 3 * (size_t)d.triCount,
					B.deformVerts.begin() + d.first + 3 * (size_t)d.triCount * d.nKeys );
			}
			keyOf( v.data(), v.size() * sizeof( float3 ) );
			if( reuse() ){ W = std::move( warm.gas[at] );  R.h = W.h;  gasKept++; }	// (a moved-from entry never matches: no key)
			else if( !corners.upload( v ) ){ cerr << "gpu: out of device memory (triangles)" << endl;  return false; }
			vb = corners.dptr();
			for( unsigned k = 0; k < gasKeys; k++ ) vbKeys.push_back( vb + k * R.count * 3 * sizeof( float3 ) );
			in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
			in.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
			in.triangleArray.vertexStrideInBytes = sizeof( float3 );
			in.triangleArray.numVertices = (unsigned)( R.count * 3 );
			in.triangleArray.vertexBuffers = gasKeys > 1 ? vbKeys.data() : &vb;
			in.triangleArray.flags = R.shell ? &shellFlags : &geomFlags;
			in.triangleArray.numSbtRecords = 1;
		}
		else{
			// custom primitives: a box per sphere (at t = 0; a moving run is under its transform)
			std::vector<OptixAabb> boxes;
			for( size_t i = R.first; i < R.first + R.count; i++ ){
				const float3 c = B.spheres[i].center;
				const float r = B.spheres[i].radius * ( 1.0f + 1e-6f ) + 1e-7f;
				boxes.push_back( OptixAabb{ c.x - r, c.y - r, c.z - r, c.x + r, c.y + r, c.z + r } );
			}
			keyOf( boxes.data(), boxes.size() * sizeof( OptixAabb ) );
			if( reuse() ){ W = std::move( warm.gas[at] );  R.h = W.h;  gasKept++; }	// (a moved-from entry never matches: no key)
			else if( !corners.upload( boxes ) ){ cerr << "gpu: out of device memory (spheres)" << endl;  return false; }
			vb = corners.dptr();
			in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
			in.customPrimitiveArray.aabbBuffers = &vb;
			in.customPrimitiveArray.numPrimitives = (unsigned)boxes.size();
			in.customPrimitiveArray.flags = &geomFlags;
			in.customPrimitiveArray.numSbtRecords = 1;
		}
		if( !R.h ){
			if( !buildGas( ctx, in, *W.gas, R.h, gasKeys ) ) return false;
			W.h = R.h;
		}
		if( R.motion >= 0 ){
			const GpuMotion& mo = B.motions[R.motion];
			const size_t bytes = sizeof( OptixMatrixMotionTransform ) + ( mo.nKeys - 2 ) * 12 * sizeof( float );
			std::vector<char> host( bytes, 0 );
			OptixMatrixMotionTransform* mt = (OptixMatrixMotionTransform*)host.data();
			mt->child = R.h;
			mt->motionOptions.numKeys = (unsigned short)mo.nKeys;
			mt->motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
			mt->motionOptions.timeBegin = 0.0f;
			mt->motionOptions.timeEnd = 1.0f;
			memcpy( mt->transform, &B.motionKeys[12 * mo.first], 12 * sizeof( float ) * mo.nKeys );
			DevBuf& dm = runBufs.emplace_back();
			if( !dm.upload( host ) ) return false;
			OPTIX_CHECK( optixConvertPointerToTraversableHandle( ctx, dm.dptr(), OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM, &R.h ) );
		}
	}
	if( opt.warm ) warm.gas = std::move( gasNow );
	const bool hairKept = opt.warm && hasCurves && hair.h && hair.hIn
		&& warm.sent( "CurvePts", B.curvePoints ) && warm.sent( "CurveSegs", B.curveSegs );
	if( !hairKept ){		// the last frame's goes before this one's is built
		hair.h = hair.hIn = 0;
		hair.gas.alloc( 0 );  hair.gasIn.alloc( 0 );
	}
	if( hasCurves && !hairKept ){
		DevBuf dCurveVerts, dCurveWidths, dCurveIndex, dCurveBoxes;		// needed for the builds only
		// round cubic B-splines, the same control points and radii as hair.cc gives Embree.
		//  Any-hit stays on (the self-hit rule, __anyhit__curve)
		std::vector<float3> v;
		std::vector<float> w;
		std::vector<unsigned> idx;
		//  mrt-194: moving strands: a vertex buffer per shutter key (B.curvePoints holds the
		//  keys one after the other), the radii the same at every key
		const unsigned cKeys = (unsigned)B.curveKeys;
		const size_t nPts = B.curvePointCount;
		v.reserve( B.curvePoints.size() );  w.reserve( nPts );
		for( const float4& c : B.curvePoints ) v.push_back( make_float3( c.x, c.y, c.z ) );
		for( size_t i = 0; i < nPts; i++ ) w.push_back( B.curvePoints[i].w );
		for( const GpuCurveSeg& c : B.curveSegs ) idx.push_back( c.first );
		if( !dCurveVerts.upload( v ) || !dCurveWidths.upload( w ) || !dCurveIndex.upload( idx ) ){
			cerr << "gpu: out of device memory (hair)" << endl;
			return false;
		}
		std::vector<CUdeviceptr> vbs, wbs;
		for( unsigned k = 0; k < cKeys; k++ ){
			vbs.push_back( dCurveVerts.dptr() + k * nPts * sizeof( float3 ) );
			wbs.push_back( dCurveWidths.dptr() );
		}
		OptixBuildInput in = {};
		in.type = OPTIX_BUILD_INPUT_TYPE_CURVES;
		in.curveArray.curveType = OPTIX_PRIMITIVE_TYPE_ROUND_CUBIC_BSPLINE;
		in.curveArray.numPrimitives = (unsigned)idx.size();
		in.curveArray.vertexBuffers = vbs.data();
		in.curveArray.numVertices = (unsigned)nPts;
		in.curveArray.vertexStrideInBytes = sizeof( float3 );
		in.curveArray.widthBuffers = wbs.data();		// radii
		in.curveArray.widthStrideInBytes = sizeof( float );
		in.curveArray.indexBuffer = dCurveIndex.dptr();
		in.curveArray.indexStrideInBytes = sizeof( unsigned );
		in.curveArray.flag = OPTIX_GEOMETRY_FLAG_NONE;
		in.curveArray.endcapFlags = curveEndcaps;
		if( !buildGas( ctx, in, hair.gas, hair.h, cKeys ) ) return false;

		// the inside query: OptiX's curves never report the strand a ray starts inside,
		//  Embree's report its far wall (hair.cc). A box per segment (strandBox), and
		//  __intersection__curveInside finds that wall (programs.cu traceClosestAs)
		//  (moving strands: the segment's box at every key; between keys its points move in
		//  straight lines, so the blended boxes hold them)
		std::vector<OptixAabb> boxes;
		boxes.reserve( B.curveSegs.size() * cKeys );
		for( unsigned key = 0; key < cKeys; key++ )
		for( const GpuCurveSeg& c : B.curveSegs ) boxes.push_back( strandBox( &B.curvePoints[key * nPts + c.first] ) );
		if( !dCurveBoxes.upload( boxes ) ){
			cerr << "gpu: out of device memory (hair)" << endl;
			return false;
		}
		std::vector<CUdeviceptr> bbs;
		for( unsigned k = 0; k < cKeys; k++ ) bbs.push_back( dCurveBoxes.dptr() + k * B.curveSegs.size() * sizeof( OptixAabb ) );
		const unsigned boxFlag = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
		OptixBuildInput bin = {};
		bin.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
		bin.customPrimitiveArray.aabbBuffers = bbs.data();
		bin.customPrimitiveArray.numPrimitives = (unsigned)B.curveSegs.size();
		bin.customPrimitiveArray.strideInBytes = sizeof( OptixAabb );
		bin.customPrimitiveArray.flags = &boxFlag;
		bin.customPrimitiveArray.numSbtRecords = 1;
		if( !buildGas( ctx, bin, hair.gasIn, hair.hIn, cKeys ) ) return false;
	}
	// the subsurface random walk's boundary (Scene::checkIntersectionsOn: its own surface
	//  alone). A still polygon with walk SSS gets its triangles in a GAS of their own,
	//  under an instance on mask 8 that no other trace includes, so scenes without it keep
	//  the same instances; programs.cu sssWalk traces mask 8 alone (moving polygons and
	//  spheres keep the scene trace there). Rebuilt when any
	//  triangle or key changed: walk SSS on a deforming mesh changes shape with it
	std::vector<int> walkKey;
	for( GpuMaterial& m : B.materials ){
		m.sssInst = m.sss > 0.0f && m.sssWalk && m.motion < 0 && m.w.shellOwner < 0 && m.w.triCount > 0 ? 1 : 0;
		if( !m.sssInst ) continue;
		const int dk = B.deformOf( (int)( &m - B.materials.data() ) );
		walkKey.insert( walkKey.end(), { m.w.triFirst, m.w.triCount, dk >= 0 ? B.deforms[dk].first : -1, dk >= 0 ? B.deforms[dk].nKeys : 1 } );
	}
	const bool walkKept = opt.warm && walk.key == walkKey && ( walkKey.empty()
		|| ( warm.sent( "Tri", B.triangles ) && warm.sent( "DeformVerts", B.deformVerts ) ) );
	if( !walkKept ){
		walk.gas.clear();
		walk.inst.clear();
		walk.key.swap( walkKey );
	}
	for( GpuMaterial& m : B.materials ){
		if( !m.sssInst || walkKept ) continue;
		std::vector<float3> v;
		v.reserve( (size_t)m.w.triCount * 3 );
		for( int i = m.w.triFirst; i < m.w.triFirst + m.w.triCount; i++ ){
			const GpuTriangle& t = B.triangles[i];
			v.push_back( t.v0 );  v.push_back( t.v1 );  v.push_back( t.v2 );
		}
		unsigned walkKeys = 1;		// a keyed mesh: a motion GAS, as its scene run
		const int dk = B.deformOf( (int)( &m - B.materials.data() ) );
		if( dk >= 0 ){
			const GpuDeform& d = B.deforms[dk];
			walkKeys = (unsigned)d.nKeys;
			v.insert( v.end(), B.deformVerts.begin() + d.first + 3 * (size_t)d.triCount,
				B.deformVerts.begin() + d.first + 3 * (size_t)d.triCount * d.nKeys );
		}
		DevBuf vin;		// needed for the build only
		if( !vin.upload( v ) ){ cerr << "gpu: out of device memory (subsurface walk)" << endl;  return false; }
		CUdeviceptr vb = vin.dptr();
		std::vector<CUdeviceptr> vbKeys;
		for( unsigned k = 0; k < walkKeys; k++ ) vbKeys.push_back( vb + k * (size_t)m.w.triCount * 3 * sizeof( float3 ) );
		const unsigned walkFlags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
		OptixBuildInput in = {};
		in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
		in.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
		in.triangleArray.vertexStrideInBytes = sizeof( float3 );
		in.triangleArray.numVertices = (unsigned)m.w.triCount * 3;
		in.triangleArray.vertexBuffers = walkKeys > 1 ? vbKeys.data() : &vb;
		in.triangleArray.flags = &walkFlags;
		in.triangleArray.numSbtRecords = 1;
		OptixTraversableHandle h = 0;
		if( !buildGas( ctx, in, walk.gas.emplace_back(), h, walkKeys ) ) return false;
		walk.inst.push_back( std::make_pair( h, m.w.triFirst ) );
	}
	// instances: SBT offset by geometry type (two records each: ray type 0 and Whitted's
	//  ray type 1): 0 triangles, 2 spheres, 4 curves, 6 the curves' inside query. The
	//  instance id indexes instBase (its first primitive). Masks: 1 the scene, 2 the hair's
	//  inside query alone (its own trace), 4 the edge shells (shadow rays and traceClosest),
	//  8 the subsurface walk's own surfaces (above); mrt-223: 16 the scene without the near set (programs.cu firstPiece), 32 the near set
	stage( "triangle and sphere runs built" );
	std::vector<int> instBase;
	{
		std::vector<OptixInstance> inst;
		const float identity[12] = { 1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0 };
		auto add = [&]( OptixTraversableHandle h, unsigned sbt, unsigned mask, int base ){
			OptixInstance I = {};
			memcpy( I.transform, identity, sizeof( identity ) );
			I.instanceId = (unsigned)instBase.size();  I.sbtOffset = sbt;  I.visibilityMask = mask;
			I.flags = OPTIX_INSTANCE_FLAG_NONE;
			I.traversableHandle = h;
			inst.push_back( I );
			instBase.push_back( base );
		};
		for( const Run& R : runs ) add( R.h, R.sphere ? 2 : 0, R.shell ? 4 : nearSet.in[R.sphere ? B.spheres[R.first].surface : B.triangles[R.first].surface] ? 1 | 32 : 1 | 16, (int)R.first );
		if( hair.h ) add( hair.h, 4, 1 | 32, 0 );
		if( hair.hIn ) add( hair.hIn, 6, 2, 0 );
		for( const auto& w : walk.inst ) add( w.first, 0, 8, w.second );
		if( !dInstances.upload( inst ) ) return false;
		OptixBuildInput in = {};
		in.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
		in.instanceArray.instances = dInstances.dptr();
		in.instanceArray.numInstances = (unsigned)inst.size();
		if( !buildGas( ctx, in, ias, hTop ) ) return false;
	}
	stage( "instances built" );
	clocklog::mark( "the card's trees" );
	const double tBuild = ms( t0 ) - tInit;

	// module, program groups, pipeline (opt.warm: kept for the next frame that needs the same)
	const unsigned traceDepth = needWhitted ? 13 : 1;
	PipeSet ownPipe;
	PipeSet* ps = nullptr;
	// mrt-92: the glare raygens only with glare (a GpuCamera::glare table to read)
	const bool glare = camIn.glareF > 0.0 && camIn.glare && camIn.glare->n > 0;
	// mrt-171, 181, 202: lamp paths and lamps joined to a camera with a lens, and a ray's wavelengths each in the pixel it lands
	//  in; the program of `everywhere` has it too
	const bool lampLens = ( B.lampCam.lens != 0 || camIn.lensWide ) && !B.everywhere;
	const bool wax = B.throughWax && !lampLens, gloss = B.onFromGloss && !lampLens;		// (makePipeline: a lens's program has them)
	// mrt-168: both ways at glass, when the path tracer meets glass or a thin-walled sheet
	bool bothWays = false;
	if( !whitted )
		for( const GpuMaterial& m : B.materials ) if( m.glass.on || m.kind == MAT_SHEET ) bothWays = true;
	const bool imaging = B.lampImages.on;		// mrt-182, in the same programs
	if( imaging ) bothWays = true;		// (mrt-212: by sharp mirrors alone too)
	const bool joining = imaging;		// mrt-174's programs (MRT_MESH_JOIN), which have the lamp images
	// mrt-180: one program with every switch's code (LaunchParams::lampAll says which are on)
	const bool everywhere = B.everywhere;
	const bool joinCode = joining || everywhere;
	const bool lampSpec = everywhere && B.spectral;		// mrt-201
	// mrt-184: light samples for rough mirrors, when the path tracer meets one. Their IRs have the code
	//  of both ways at glass (never run without glass), and the wax's only with the gloss's. The programs
	//  of `everywhere` and of a lens have it, with all the others
	bool roughLights = false;
	if( !whitted && scene.settings.glossLightSamples )
		for( const GpuMaterial& m : B.materials )
			if( m.kind == MAT_PHONG && !m.glass.on && !m.w.pathWhitted && m.gloss > 0.0f && fmaxf( m.reflect.x, fmaxf( m.reflect.y, m.reflect.z ) ) > 0.0f ) roughLights = true;
	if( roughLights && !everywhere && !lampLens ) bothWays = true;
	// mrt-186: glare_aimed, and with diffraction the wavelengths shared over the pixel. Their IRs have the code of both ways at glass, and none
	//  of the lamp paths' (the program of `everywhere` for a camera with stars, glare or diffraction has both)
	bool aim = !whitted && ( ( glare && camIn.glareAimed ) || ( camIn.diffract && camIn.psfSums ) );
	if( aim && !everywhere && !lampLens ){
		if( joining || B.throughWax ){
			cerr << "glare_aimed, and a ray's wavelengths shared over the pixel: off (with --gpu they need lamp_paths off here)" << endl;
			aim = false;
		}
		else bothWays = true;
	}
	const bool bound = boundOn(), boundShells = bound && B.shellBase < (int)B.triangles.size(), lampsOn = B.lamps.on != 0;		// mrt-209 (boundOf)
	const Switches ways = bound ? switchesOf( scene, everywhere, lampsOn ) : Switches();
	for( PipeSet& w : warm.pipes )
		if( w.bound == bound && w.shells == boundShells && w.ways == ways && w.motion == hasMotion && w.curves == hasCurves && w.curveMotion == ( B.curveKeys > 1 ) && w.depth == traceDepth && w.stars == camIn.stars
				&& w.glare == glare && w.split == bothWays && w.join == joinCode && w.all == everywhere && w.spec == lampSpec && w.lens == lampLens && w.rough == roughLights && w.aim == aim && w.wax == wax && w.gloss == gloss ) ps = &w;
	if( !ps ){
		ownPipe.motion = hasMotion;  ownPipe.curves = hasCurves;  ownPipe.curveMotion = B.curveKeys > 1;  ownPipe.depth = traceDepth;  ownPipe.stars = camIn.stars;
		ownPipe.glare = glare;  ownPipe.split = bothWays;  ownPipe.join = joinCode;  ownPipe.all = everywhere;  ownPipe.spec = lampSpec;  ownPipe.lens = lampLens;  ownPipe.rough = roughLights;  ownPipe.aim = aim;  ownPipe.wax = wax;  ownPipe.gloss = gloss;
		ownPipe.bound = bound;  ownPipe.shells = boundShells;  ownPipe.ways = ways;
		if( !makePipeline( ctx, ownPipe, trace ) ) return false;
		if( opt.warm ){ warm.pipes.push_back( ownPipe );  ps = &warm.pipes.back(); }
		else ps = &ownPipe;
	}
	// a single frame destroys its pipeline at the end, as it leaves (warm ones stay)
	struct PipeGuard{ PipeSet* p; ~PipeGuard(){ if( p ) p->destroy(); } } pipeGuard{ opt.warm ? nullptr : ps };
	const OptixPipeline pipeline = ps->pipeline;
	OptixProgramGroup* groups = ps->groups;
	const std::vector<unsigned>& used = ps->used;

	// the shader binding table: no per-record data (everything is in LaunchParams).
	//  Hit records in pairs per instance: ray type 0, ray type 1 (Whitted)
	SbtRecord<Empty> rg, rgPhotons, rgLamps, rgImages, ms3[3], hg[12];
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[0], &rg ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[5], &rgPhotons ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[14], &rgLamps ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[1], &ms3[0] ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[2], &ms3[1] ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[8], &ms3[2] ) );
	for( unsigned g : used ) if( g >= 3 && g != 5 && g != 8 && g < 12 ) OPTIX_CHECK( optixSbtRecordPackHeader( groups[g], &hg[g] ) );
	// by SBT offset: 0 triangles, 2 spheres, 4 curves, 6 the curves' inside query
	//  (without hair, 4-7 are unused triangle copies)
	std::vector<SbtRecord<Empty>> hitRecords{ hg[3], hg[9], hg[4], hg[10] };
	if( hasCurves ){ hitRecords.push_back( hg[6] );  hitRecords.push_back( hg[11] );
	                 hitRecords.push_back( hg[7] );  hitRecords.push_back( hg[7] ); }
	else for( int k = 0; k < 2; k++ ){ hitRecords.push_back( hg[3] );  hitRecords.push_back( hg[9] ); }
	std::vector<SbtRecord<Empty>> cc( 5 );		// by SBT index: 0 mnee, 1 direct, 2 glow, 3 fog, 4 near
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[12], &cc[0] ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[13], &cc[1] ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[17], &cc[2] ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[15], &cc[3] ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[16], &cc[4] ) );
	if( joinCode ) OPTIX_CHECK( optixSbtRecordPackHeader( groups[18], &rgImages ) );
	const unsigned fogRaySbt = (unsigned)hitRecords.size();		// mrt-212: after all others
	if( everywhere ){
		SbtRecord<Empty> r;
		OPTIX_CHECK( optixSbtRecordPackHeader( groups[19], &r ) );
		hitRecords.push_back( r );
	}
	DevBuf dRg, dRgPhotons, dRgLamps, dRgImages, dMs, dHg, dCc;
	if( !dRg.upload( std::vector<SbtRecord<Empty>>{ rg } ) || !dRgPhotons.upload( std::vector<SbtRecord<Empty>>{ rgPhotons } )
			|| !dRgLamps.upload( std::vector<SbtRecord<Empty>>{ rgLamps } ) || ( joinCode && !dRgImages.upload( std::vector<SbtRecord<Empty>>{ rgImages } ) )
			|| !dMs.upload( std::vector<SbtRecord<Empty>>{ ms3[0], ms3[1], ms3[2] } ) || !dHg.upload( hitRecords )
			|| !dCc.upload( cc ) )
		return false;
	stage( "pipeline linked" );
	// mrt-199: the film points' own pipeline's table: its raygen, and where a record's group is not in that pipeline
	//  (Whitted's, ray type 1, which the points never trace) the same kind of hit or miss of ray type 0
	DevBuf dMsImages, dHgImages;
	if( joinCode ){
		std::vector<SbtRecord<Empty>> hitFew{ hg[3], hg[3], hg[4], hg[4] };
		if( hasCurves ){ hitFew.push_back( hg[6] );  hitFew.push_back( hg[6] );  hitFew.push_back( hg[7] );  hitFew.push_back( hg[7] ); }
		else for( int k = 0; k < 2; k++ ){ hitFew.push_back( hg[3] );  hitFew.push_back( hg[3] ); }
		if( !dMsImages.upload( std::vector<SbtRecord<Empty>>{ ms3[0], ms3[1], ms3[0] } ) || !dHgImages.upload( hitFew ) ) return false;
	}
	OptixShaderBindingTable sbt = {};
	sbt.raygenRecord = dRg.dptr();
	sbt.missRecordBase = dMs.dptr();
	sbt.missRecordStrideInBytes = sizeof( SbtRecord<Empty> );
	sbt.missRecordCount = 3;
	sbt.hitgroupRecordBase = dHg.dptr();
	sbt.hitgroupRecordStrideInBytes = sizeof( SbtRecord<Empty> );
	sbt.hitgroupRecordCount = (unsigned)hitRecords.size();
	sbt.callablesRecordBase = dCc.dptr();
	sbt.callablesRecordStrideInBytes = sizeof( SbtRecord<Empty> );
	sbt.callablesRecordCount = (unsigned)cc.size();
	clocklog::mark( "the card's programs" );
	const double tPipeline = ms( t0 ) - tInit - tBuild;
	// mrt-199: MRT_GPU_LOCK=FILE: wait for an exclusive flock on FILE here, after the first compile (CPU work, up to a quarter
	//  of an hour on a loaded machine) and before anything is traced; held until the process ends. So one card job at a
	//  time, without holding the card's lock through a compile
	//  (once a process: a second open file's flock would wait for the first, in a sequence of frames)
	static int lockFd = -1;
	// mrt-199: MRT_GPU_COMPILE_ONLY=1: stop here, the compile done and kept (MRT_GPU_COMPILE_DIR's files, OptiX's disk cache), so
	//  a build's first compile is had without the card's lock and nothing is traced (before here only the scene's GAS builds)
	if( getenv( "MRT_GPU_COMPILE_ONLY" ) && !strcmp( getenv( "MRT_GPU_COMPILE_ONLY" ), "1" ) ){
		cerr << "gpu: MRT_GPU_COMPILE_ONLY=1: compiled in " << (int)tPipeline << " ms (OptiX cache hits " << gCacheHits.load() << ", misses " << gCacheMisses.load() << "), nothing traced" << endl;
		std::exit( 0 );
	}
	if( const char* lockFile = getenv( "MRT_GPU_LOCK" ); lockFile && lockFd < 0 ){
		const double tAsk = ms( t0 );
		lockFd = open( lockFile, O_RDWR | O_CREAT | O_APPEND, 0666 );
		if( lockFd < 0 || flock( lockFd, LOCK_EX ) != 0 ){ cerr << "gpu: MRT_GPU_LOCK=" << lockFile << ": no lock" << endl;  return false; }
		cerr << "gpu: the card's lock " << lockFile << " after " << (int)( ms( t0 ) - tAsk ) << " ms" << endl;
	}

	// scene data (warm: WarmData, only what changed is sent) and outputs
	size_t sceneBytes = 0, sentBytes = 0;
	const bool sums = getenv( "MRT_SCENE_SUM" ) != nullptr;		// a checksum of each array the card gets, to compare two ways of loading a scene
	auto put = [&]( SceneBuf& out, const std::string& name, const auto& vec ) -> bool {
		const unsigned char* src = (const unsigned char*)vec.data();
		const size_t bytes = vec.size() * sizeof( vec[0] );
		if( sums && name != "Images" ){		// (that one holds places on the card; the pictures go by their files)
			pieces::Key k;
			k.bytes( src, bytes );
			char hex[20];
			snprintf( hex, sizeof hex, "%016llx", (unsigned long long)k.h );
			cerr << "gpu: [sum] " << name << " " << bytes << " bytes " << hex << endl;
		}
		sceneBytes += bytes;
		WarmData* w = opt.warm ? &warm.data[name] : nullptr;
		if( w && w->dev && w->host.size() == bytes ){
			const size_t CHUNK = (size_t)1 << 20;
			for( size_t o = 0; o < bytes; o += CHUNK ){
				const size_t n = std::min( CHUNK, bytes - o );
				if( !memcmp( &w->host[o], src + o, n ) ) continue;
				if( cudaMemcpy( (char*)w->dev->p + o, src + o, n, cudaMemcpyHostToDevice ) != cudaSuccess ){
					w->dev.reset();  w->host.clear();		// half sent: forget it
					return false;
				}
				memcpy( &w->host[o], src + o, n );
				sentBytes += n;
			}
			out.d = w->dev;
			return true;
		}
		if( w ){ w->dev.reset();  w->host.clear(); }		// the old size's buffer goes first
		auto d = std::make_shared<DevBuf>();
		if( !d->alloc( bytes ) || ( bytes && cudaMemcpy( d->p, src, bytes, cudaMemcpyHostToDevice ) != cudaSuccess ) )
			return false;
		sentBytes += bytes;
		if( w ){ w->dev = d;  w->host.assign( src, src + bytes ); }
		out.d = d;
		return true;
	};
	SceneBuf dCurveSegs, dCurvePts, dCurveCols, dLobes, dPerm;
	const int* perm = perlinPermutation();
	if( !put( dCurveSegs, "CurveSegs", B.curveSegs ) || !put( dCurvePts, "CurvePts", B.curvePoints )
			|| !put( dCurveCols, "CurveCols", B.curveColors ) || !put( dLobes, "Lobes", B.lobeTables )
			|| !put( dPerm, "Perm", std::vector<int>( perm, perm + 512 ) ) ){
		cerr << "gpu: out of device memory (hair data)" << endl;
		return false;
	}
	SceneBuf dTies, dMat, dTri, dSph, dLights, dEmit, dCdf, dEnvRgb, dEnvFunc, dEnvCond, dEnvMarg;
	DevBuf dAccum, dAlb, dNor, dParams;
	if( !put( dMat, "Mat", B.materials ) || !put( dTri, "Tri", B.triangles ) || !put( dTies, "Ties", B.ties ) || !put( dSph, "Sph", B.spheres )
			|| !put( dLights, "Lights", B.lights ) || !put( dEmit, "Emit", B.emitters ) || !put( dCdf, "Cdf", B.emitterCdf )
			|| !put( dEnvRgb, "EnvRgb", B.envRgb ) || !put( dEnvFunc, "EnvFunc", B.envFunc ) || !put( dEnvCond, "EnvCond", B.envCond )
			|| !put( dEnvMarg, "EnvMarg", B.envMarg ) ){
		cerr << "gpu: out of device memory (scene data)" << endl;
		return false;
	}
	// group A: images, solid textures, the triangles' texture data, spectrum.h's table
	std::vector<SceneBuf> dImageData( B.images.size() );
	// an image_texture's levels in one buffer (GpuImage::off), as image_texture::packLevel keeps
	//  them, sent a piece at a time
	std::vector<unsigned char> piece;
	auto putImage = [&]( SceneBuf& out, const GpuImage& g, const image_texture* t ) -> bool {
		const int last = g.levels - 1;
		const size_t bytes = g.off[last] + (size_t)g.lw[last] * g.lh[last] * 3 * ( last ? g.formSmall : g.form );
		sceneBytes += bytes;
		const auto key = std::make_pair( t->id, g.levels );
		if( opt.warm ){
			auto it = warm.images.find( key );
			if( it != warm.images.end() ){ out.d = it->second;  return true; }
		}
		auto d = std::make_shared<DevBuf>();
		if( !d->alloc( bytes ) ) return false;
		const size_t PIECE = (size_t)1 << 20;		// values
		piece.resize( PIECE * sizeof( float ) );
		for( int l = 0; l < g.levels; l++ ){
			const size_t n = (size_t)g.lw[l] * g.lh[l] * 3, wide = l ? g.formSmall : g.form;
			for( size_t o = 0; o < n; o += PIECE ){
				const size_t m = std::min( PIECE, n - o );
				t->packLevel( l, o, m, piece.data() );
				if( cudaMemcpy( d->as<unsigned char>() + g.off[l] + o * wide, piece.data(), m * wide,
						cudaMemcpyHostToDevice ) != cudaSuccess ) return false;
			}
		}
		sentBytes += bytes;
		if( opt.warm ) warm.images[key] = d;
		out.d = d;
		return true;
	};
	// images the last frame used and this one does not: freed before the new ones go up
	for( auto it = warm.images.begin(); it != warm.images.end(); ){
		bool used = false;
		for( size_t i = 0; i < B.images.size(); i++ )
			if( B.imageTex[i] && B.imageTex[i]->id == it->first.first && B.images[i].levels == it->first.second ) used = true;
		it = used ? std::next( it ) : warm.images.erase( it );
	}
	for( size_t i = 0; i < B.images.size(); i++ ){
		if( B.imageTex[i] ) warm.data.erase( "image " + std::to_string( i ) );	// a PPM had this place last frame
		const bool sent = B.imageTex[i] ? putImage( dImageData[i], B.images[i], B.imageTex[i] )
			: put( dImageData[i], "image " + std::to_string( i ), B.imageData[i] );
		if( !sent ){ cerr << "gpu: out of device memory (textures)" << endl;  return false; }
		B.images[i].px = dImageData[i].as<unsigned char>();
	}
	std::vector<float> lambdaW( spectrum::BINS * 3 ), lambdaCdf( spectrum::BINS + 1 );
	{
		const spectrum::Table& t = spectrum::table();
		for( int i = 0; i < spectrum::BINS; i++ )
			for( int c = 0; c < 3; c++ ) lambdaW[3 * i + c] = (float)t.w[i][c];
		for( int i = 0; i <= spectrum::BINS; i++ ) lambdaCdf[i] = (float)t.cdf[i];
	}
	static_assert( spectrum::BINS == LAMBDA_BINS, "glass.h's table size is spectrum.h's" );
	SceneBuf dImages, dProcStops, dProcs, dTriTex, dLambdaW, dLambdaCdf;
	bool sent = put( dProcStops, "ProcStops", B.procStops );
	const GpuStop* ramp = dProcStops.as<GpuStop>();
	for( GpuProcTex& g : B.procs ){ g.stops = ramp;  ramp += g.nStops; }
	if( !sent || !put( dImages, "Images", B.images ) || !put( dProcs, "Procs", B.procs ) || !put( dTriTex, "TriTex", B.triTex )
			|| !put( dLambdaW, "LambdaW", lambdaW ) || !put( dLambdaCdf, "LambdaCdf", lambdaCdf ) ){
		cerr << "gpu: out of device memory (textures)" << endl;
		return false;
	}
	stage( "scene data sent" );
	const size_t numPix = (size_t)camIn.numX * camIn.numY;
	const size_t aovPix = opt.wantAov ? numPix : 0;		// albedo, normals and ink: only for who asks (programs.cu writes them with wantAov alone)
	if( !dAccum.alloc( numPix * sizeof( float4 ) ) || !dAlb.alloc( aovPix * sizeof( float4 ) )
			|| !dNor.alloc( aovPix * sizeof( float4 ) ) || !dParams.alloc( sizeof( LaunchParams ) ) ){
		cerr << "gpu: out of device memory (image)" << endl;
		return false;
	}
	CUDA_CHECK( cudaMemset( dAccum.p, 0, dAccum.bytes ) );
	if( aovPix ){
		CUDA_CHECK( cudaMemset( dAlb.p, 0, dAlb.bytes ) );
		CUDA_CHECK( cudaMemset( dNor.p, 0, dNor.bytes ) );
	}

	LaunchParams P;
	memset( &P, 0, sizeof( P ) );
	LaunchParams boundTo;		// mrt-209
	const std::vector<Bound> boundValues = boundOf( *ps, boundTo );
	P.accum = dAccum.as<float4>();  P.aovAlbedo = dAlb.as<float4>();  P.aovNormal = dNor.as<float4>();
	// what each pixel of a camera launch has on the card while it is traced: the rays that wait at glass and in glowing gas,
	//  its finds by way of sheets, the glare's first pass's hits. There is room for launches of POOL_PIXELS pixels at first
	//  (8 rows at least). With a longer limit on a launch the camera may ask for up to 8 times as many. That room is taken when a launch
	//  asks for it (launchRows), and only as far as a sixteenth of the card stays free. Taken here, before the stacks, the places and the lamp hits
	//  had theirs, it filled the card
	const double mostMs = launchMost(), fewMs = mostMs > 1000.0 * BAND_SECONDS ? 0.45 * mostMs : 0.25 * mostMs;		// longer than most: smaller launches; under few: larger ones
	const size_t waitBytes = bothWays ? split::MAX_WAITING * ( joinCode ? (size_t)JOIN_BRANCH_BYTES : (size_t)split::BRANCH_BYTES ) : 0;
	const size_t glowBytes = B.media.numGrids ? GLOW_WAIT * sizeof( GpuGlowRay ) : 0;
	auto bandOf = [&]( unsigned pixels ) -> unsigned { return !waitBytes && !glowBytes ? camIn.numY : std::min( camIn.numY, std::max( 8u, pixels / std::max( 1u, camIn.numX ) ) ); };
	const unsigned startBand = bandOf( split::POOL_PIXELS ), maxBand = bandOf( mostMs > 1000.0 * BAND_SECONDS ? split::POOL_PIXELS * 8 : split::POOL_PIXELS );
	unsigned roomBand = 0, roomMost = 0;		// the rows there is room for, now and at most so far
	unsigned findBand = 0;		// the finds by way of sheets have room for those of so many rows, even while the launches are smaller: a full list loses them
	DevBuf dSplit, dGlowRays, dThinFinds, dThinRays, dAimHits;
	bool thinViews = false, aiming = false;		// (whether the last three are wanted: below)
	const size_t thinEach = bothWays ? 4 : 1;		// (a sample that follows both ways at the sheets finds the lamp more than once)
	auto thinCapOf = [&]( unsigned rows ) -> size_t { return std::max<size_t>( 65536, thinEach * camIn.numX * rows ); };
	auto roomBytes = [&]( unsigned rows ) -> size_t {
		return (size_t)camIn.numX * rows * ( waitBytes + glowBytes + ( thinViews ? sizeof( GpuThinRay ) : 0 ) + ( aiming ? sizeof( optics::AimHit ) : 0 ) )
			+ ( thinViews ? thinCapOf( std::max( rows, findBand ) ) * sizeof( thin::Find ) : 0 );
	};
	auto launchRoom = [&]( unsigned rows ) -> bool {
		const size_t pixels = (size_t)camIn.numX * rows;
		roomBand = rows;
		if( !dSplit.alloc( pixels * waitBytes ) || !dGlowRays.alloc( pixels * glowBytes )
				|| ( thinViews && ( !dThinFinds.alloc( thinCapOf( std::max( rows, findBand ) ) * sizeof( thin::Find ) ) || !dThinRays.alloc( pixels * sizeof( GpuThinRay ) ) ) )
				|| ( aiming && !dAimHits.alloc( pixels * sizeof( optics::AimHit ) ) ) ) return false;
		roomMost = std::max( roomMost, rows );
		return true;
	};
	// where they are now, for a launch that has them
	auto launchRoomIn = [&]( LaunchParams& L ){
		L.splitPool = dSplit.p;
		L.media.glowRays = dGlowRays.as<GpuGlowRay>();
		if( L.lampSeen.thinFinds ){
			L.lampSeen.thinFinds = dThinFinds.as<thin::Find>();  L.lampSeen.thinRays = dThinRays.as<GpuThinRay>();
			L.lampSeen.thinCap = (unsigned)thinCapOf( std::max( roomBand, findBand ) );
		}
		if( L.camAim.hits ) L.camAim.hits = dAimHits.as<optics::AimHit>();
	};
	static_assert( alignof( LaunchParams ) == 8, "the shorter ones end where the next member starts" );
	const size_t paramsSize = hasMotion ? sizeof( LaunchParams ) : lampSpec ? offsetof( LaunchParams, camMotion ) : everywhere || lampLens ? offsetof( LaunchParams, lampSpec ) : aim ? offsetof( LaunchParams, lampCam )
		: joining ? offsetof( LaunchParams, lampAll ) : bothWays ? offsetof( LaunchParams, join ) : offsetof( LaunchParams, splitPool );
	if( !launchRoom( startBand ) ){
		cerr << "gpu: out of device memory (the rays that wait at glass and in gas)" << endl;
		return false;
	}
	P.splitPool = dSplit.p;
	stage( "room for the waiting rays of " + std::to_string( startBand ) + " rows, " + std::to_string( dSplit.bytes >> 20 ) + " MiB" );
	// up to `rows` rows, as far as a sixteenth of the card stays free, and a little more, for the store of lamp hits is held against that
	//  sixteenth anew in each pass (mergeFits). False: an error; roomBand says how many there are
	auto moreRoom = [&]( unsigned rows ) -> bool {
		size_t room = 0, all = 0;
		CUDA_CHECK( cudaMemGetInfo( &room, &all ) );
		const size_t have = dSplit.bytes + dGlowRays.bytes + dThinFinds.bytes + dThinRays.bytes + dAimHits.bytes, keep = all / 16 + all / 256;
		const unsigned had = roomBand;
		unsigned fit = rows;
		while( fit > had && roomBytes( fit ) + keep > room + have ) fit--;
		if( fit <= had ) return true;
		if( !launchRoom( fit ) && !launchRoom( had ) ){
			cerr << "gpu: out of device memory (a launch of " << fit << " rows)" << endl;
			return false;
		}
		launchRoomIn( P );
		stage( "a launch asks for " + std::to_string( rows ) + " rows: room for " + std::to_string( roomBand ) + ", waiting rays " + std::to_string( dSplit.bytes >> 20 ) + " MiB" );
		return true;
	};
	// before `bytes` more are taken for something else: the room beyond the first goes back where they would leave less than a sixteenth free
	auto roomBack = [&]( size_t bytes ) -> bool {
		size_t room = 0, all = 0;
		if( roomBand <= startBand && findBand <= startBand ) return true;
		CUDA_CHECK( cudaMemGetInfo( &room, &all ) );
		if( bytes + all / 16 <= room ) return true;
		findBand = 0;
		if( !launchRoom( startBand ) ){
			cerr << "gpu: out of device memory (the rays that wait at glass and in gas)" << endl;
			return false;
		}
		launchRoomIn( P );
		stage( "the waiting rays' room back to " + std::to_string( startBand ) + " rows" );
		return true;
	};
	P.lampAll = B.lampAll;
	P.lampAll.split = bothWays ? 1 : 0;
	P.lampAll.rough = roughLights ? 1 : 0;
	P.sampleCount = std::max( 1, opt.samples );
	P.seed = opt.seed;
	P.stratify = 1;
	P.wantAov = opt.wantAov;
	GpuCamera& C = P.cam;
	C.numX = camIn.numX;  C.numY = camIn.numY;
	C.ru = (float)camIn.ru;  C.rv = (float)camIn.rv;  C.llu = (float)camIn.llu;  C.llv = (float)camIn.llv;
	C.wr = (float)camIn.wr;  C.halfDiag = (float)camIn.halfDiag;  C.distortion = (float)camIn.distortion;
	C.eye = F3( camIn.eye );  C.U = F3( camIn.U );  C.V = F3( camIn.V );  C.W = F3( camIn.W );
	C.aperture = (float)camIn.aperture;  C.focusDist = (float)camIn.focusDist;
	C.bladeRot = (float)camIn.bladeRot;  C.blades = camIn.blades;  C.catEye = (float)camIn.catEye;
	// mrt-76: the traced lens and the diffraction table (traced_camera.h)
	C.traced = camIn.traced;  C.diffract = camIn.diffract;  C.pickLambda = camIn.pickLambda;
	C.filmScale = (float)camIn.filmScale;  C.diffD = (float)camIn.diffD;
	C.hero = camIn.hero;  C.stars = camIn.stars;  C.kPsf = (float)camIn.kPsf;
	if( camIn.traced && camIn.lens ) C.lens = *camIn.lens;
	DevBuf dPsfRow, dPsfCol;
	if( camIn.diffract && camIn.psf ){
		if( !dPsfRow.upload( camIn.psf->rowCdf ) || !dPsfCol.upload( camIn.psf->colCdf ) ){
			cerr << "gpu: out of device memory (diffraction table)" << endl;
			return false;
		}
		C.psfRow = dPsfRow.as<float>();  C.psfCol = dPsfCol.as<float>();
		C.psfN = camIn.psf->n;  C.psfPerUnit = camIn.psf->perUnit;
	}
	// mrt-92: veiling glare and its table (traced_camera.h GlareTable)
	DevBuf dGlCdf, dGlH, dGlDens;
	if( glare ){
		if( !dGlCdf.upload( camIn.glare->cdf ) || !dGlH.upload( camIn.glare->h ) || !dGlDens.upload( camIn.glare->dens ) ){
			cerr << "gpu: out of device memory (glare table)" << endl;
			return false;
		}
		C.glareF = (float)camIn.glareF;  C.glareNee = camIn.glareNee ? 1 | ( scene.glareSkyOn() ? 2 : 0 ) : 0;
		C.glCdf = dGlCdf.as<float>();  C.glH = dGlH.as<float>();  C.glDens = dGlDens.as<float>();
		C.glN = camIn.glare->n;  C.glA = camIn.glare->a;  C.glDs = camIn.glare->ds;
	}
	DevBuf dPsfSums;
	if( aim && camIn.diffract && camIn.psfSums ){		// mrt-186
		if( !dPsfSums.upload( *camIn.psfSums ) ){ cerr << "gpu: out of device memory (the diffraction pattern's sums)" << endl;  return false; }
		P.camAim.psfSums = dPsfSums.as<double>();
	}
	P.handle = hTop;
	P.materials = dMat.as<GpuMaterial>();
	P.triangles = dTri.as<GpuTriangle>();
	P.ties = B.ties.empty() ? nullptr : dTies.as<int>();
	P.spheres = dSph.as<GpuSphere>();
	P.curveSegs = dCurveSegs.as<GpuCurveSeg>();
	P.curvePoints = dCurvePts.as<float4>();
	P.curveColors = B.curveColors.empty() ? nullptr : dCurveCols.as<float3>();
	P.lobeTables = B.lobeTables.empty() ? nullptr : dLobes.as<float>();
	P.curveKeys = B.curveKeys;
	P.curvePointCount = (int)B.curvePointCount;
	P.perm = dPerm.as<int>();
	P.thinShells = B.thinShells;
	P.curveInside = hair.hIn ? 1 : 0;
	hairBoxesOf( B, P );
	P.numNearBoxes = (int)nearSet.boxes.size();
	std::copy( nearSet.boxes.begin(), nearSet.boxes.end(), P.nearBoxes );
	P.nearFar = (float)nearSet.far;  P.nearBack = (float)nearSet.back;
	P.lights = dLights.as<GpuLight>();  P.numLights = (int)B.lights.size();  P.fireOnce = scene.fireOnce ? 1 : 0;
	P.emitters = dEmit.as<GpuEmitter>();  P.emitterCdf = dCdf.as<float>();
	P.numEmitters = (int)B.emitters.size();  P.emitterPower = B.emitterPower;
	P.env = B.env;
	P.env.rgb = dEnvRgb.as<float>();  P.env.func = dEnvFunc.as<float>();
	P.env.condCdf = dEnvCond.as<float>();  P.env.margCdf = dEnvMarg.as<float>();
	P.envVisible = scene.settings.envVisible;
	P.numTraced = 0;
	for( const GpuLight& g : B.lights ) P.numTraced += g.traced ? 1 : 0;
	P.lightSampling = scene.settings.lightSampling;
	P.maxBounces = RenderSettings::PATH_SAFETY;
	P.maxVertices = RenderSettings::PATH_SAFETY;
	P.shadowRays = scene.shadowRays;		// mrt-223 (learnAims, before this)
	DevBuf dCut;		// the paths the safety limit cut: their number (unsigned), their throughput (float)
	P.cutPaths = nullptr;  P.cutLeft = nullptr;
	if( !whitted ){
		if( !dCut.alloc( 8 ) ){ cerr << "gpu: out of device memory (path count)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dCut.p, 0, dCut.bytes ) );
		P.cutPaths = dCut.as<unsigned>();  P.cutLeft = dCut.as<float>() + 1;
	}
	P.linear = scene.settings.tonemap != TONEMAP_NONE;
	P.bgBottom = F3( scene.backgroundToward( gmVector3( 0, -1, 0 ) ) );
	P.bgTop = F3( scene.backgroundToward( gmVector3( 0, 1, 0 ) ) );
	P.lambdaW = dLambdaW.as<float>();  P.lambdaCdf = dLambdaCdf.as<float>();
	P.images = dImages.as<GpuImage>();
	P.texFilter = texfilter::enabled ? 1 : 0;
	P.spectralLanes = scene.spectralLanes();		// mrt-102: hero-wavelength lanes (1: the hero alone)
	P.shadingPhong = scene.settings.shadingPhong ? 1 : 0;
	P.procTex = dProcs.as<GpuProcTex>();
	P.triTex = B.triTex.empty() ? nullptr : dTriTex.as<GpuTriTex>();
	// group C: the spectral pool and tables, the media
	SceneBuf dSpecPool, dLightSpd, dLightBase, dMatSpec, dFluors, dGlowStops, dVolumes, dBlackbody;
	sent = put( dGlowStops, "GlowStops", B.glowStops );
	const GpuStop* glow = dGlowStops.as<GpuStop>();
	for( GpuVolume& g : B.volumes ){ g.glow = glow;  glow += g.nGlow; }
	if( !sent || !put( dSpecPool, "SpecPool", B.specPool ) || !put( dLightSpd, "LightSpd", B.lightSpd ) || !put( dLightBase, "LightBase", B.lightBase )
			|| !put( dMatSpec, "MatSpec", B.matSpec ) || !put( dFluors, "Fluors", B.fluors ) || !put( dVolumes, "Volumes", B.volumes )
			|| !put( dBlackbody, "Blackbody", B.blackbody ) ){
		cerr << "gpu: out of device memory (spectra, volumes)" << endl;
		return false;
	}
	P.spectral = B.spec;
	P.spectral.pool = dSpecPool.as<float>();
	P.spectral.lightSpd = dLightSpd.as<int>();
	P.spectral.lightBase = dLightBase.as<float3>();
	P.spectral.mat = dMatSpec.as<GpuMatSpectral>();
	P.spectral.fluors = dFluors.as<GpuFluor>();
	P.media = B.media;
	P.media.volumes = dVolumes.as<GpuVolume>();
	P.media.blackbody = dBlackbody.as<float>();
	SceneBuf dBeerBox;		// mrt-203
	if( !put( dBeerBox, "BeerBox", B.beerBox ) ){
		cerr << "gpu: out of device memory (the glasses' boxes)" << endl;
		return false;
	}
	P.media.beerBox = dBeerBox.as<float3>();
	DevBuf dBeerCut;		// (GpuMedia::beerCut)
	P.media.beerCut = nullptr;
	if( P.media.beerBits ){
		if( !dBeerCut.alloc( 2 * sizeof( unsigned ) ) ){ cerr << "gpu: out of device memory (glass count)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dBeerCut.p, 0, dBeerCut.bytes ) );
		P.media.beerCut = dBeerCut.as<unsigned>();
	}
	// mrt-167: the grids of the glowing gas, their tables behind one another
	SceneBuf dGlowGrids, dGlowData;
	bool gridsUp = put( dGlowData, "GlowData", B.glowData );
	size_t gridAt = 0;
	for( GlowGrid& g : B.glowGrids ){
		const size_t nx = g.n[0], ny = g.n[1], nz = g.n[2], cdfs = ( ny + 1 ) + ny * ( nz + 1 ) + ny * nz * ( nx + 1 );
		g.cdf = dGlowData.as<float>() + gridAt;
		g.rho = g.cdf + cdfs;
		gridAt += cdfs + nx * ny * nz;
	}
	gridsUp = gridsUp && put( dGlowGrids, "GlowGrids", B.glowGrids );
	if( !gridsUp ){
		cerr << "gpu: out of device memory (the glowing gas)" << endl;
		return false;
	}
	P.media.grids = P.lampAll.gas = dGlowGrids.as<GlowGrid>();
	P.media.glowRays = dGlowRays.as<GpuGlowRay>();
	// group D: Whitted, NPR
	SceneBuf dLaminae, dHatches, dStipples;
	DevBuf dInk;
	sent = put( dLaminae, "Laminae", B.laminae );
	const GpuLamina* lam = dLaminae.as<GpuLamina>();
	for( GpuHatch& g : B.hatches ){ g.laminae = lam;  lam += g.n; }
	if( !sent || !put( dHatches, "Hatches", B.hatches ) || !put( dStipples, "Stipples", B.stipples ) || !dInk.alloc( aovPix * sizeof( float ) ) ){
		cerr << "gpu: out of device memory (hatching)" << endl;
		return false;
	}
	if( aovPix ) CUDA_CHECK( cudaMemset( dInk.p, 0, dInk.bytes ) );
	P.whitted = whitted;
	P.bgW = F3( scene.getBGColor() );
	{
		gmVector3 e = camIn.eye;
		const double l = e.length();
		P.eyeN = l > 0.0 ? F3( e / l ) : f3( 0 );	// calcPhongColor's eye.normalize()
	}
	P.hatches = dHatches.as<GpuHatch>();
	P.stipples = dStipples.as<GpuStipple>();
	P.aovInk = dInk.as<float>();
	P.nGrid = std::max( 1, (int)std::lround( std::sqrt( (double)P.sampleCount ) ) );
	// mray.cc's adaptive sampling (unbiased since mrt-104, mray.cc renderTile's header):
	//  a pilot of ADAPT_BASE samples per pixel (one per quadrant of the grid) from its own
	//  seed decides, and is then cleared; every pixel then takes its own samples, all of
	//  them where the pilot's samples or its neighbours' pilots disagree by more than the
	//  threshold, else the first ADAPT_BASE
	P.adaptive = opt.adaptive && P.sampleCount > ADAPT_BASE;
	// mrt-76 noise-target sampling: rounds of 16, 32, 64 ... samples up to noiseMax,
	//  refine = the pixels still going (mray.cc renderNoiseTarget). mrt-106: the error
	//  test reads a decision buffer (dDec, its even half dDecA) that a second launch per
	//  sample fills from the pilot seed and that never reaches the image. programs.cu
	//  still sums the image's even half into accumA (dAccumA); nothing reads it
	P.noiseMode = opt.noiseTarget > 0.0;
	DevBuf dAccumA, dDec, dDecA;
	if( P.noiseMode ){
		P.adaptive = 0;
		P.sampleCount = std::max( 16, opt.noiseMax );
		if( !dAccumA.alloc( numPix * sizeof( float4 ) ) || !dDec.alloc( numPix * sizeof( float4 ) )
				|| !dDecA.alloc( numPix * sizeof( float4 ) ) ){ cerr << "gpu: out of device memory (noise target)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dAccumA.p, 0, dAccumA.bytes ) );
		CUDA_CHECK( cudaMemset( dDec.p, 0, dDec.bytes ) );
		CUDA_CHECK( cudaMemset( dDecA.p, 0, dDecA.bytes ) );
		P.accumA = dAccumA.as<float4>();
	}
	// film_grains (mrt-96): the samples by film position (mray.cc filmSample)
	DevBuf dFilm;
	if( opt.filmSamples && opt.filmSamples->on() ){
		if( !dFilm.alloc( opt.filmSamples->cells.size() * sizeof( float ) ) ){ cerr << "gpu: out of device memory (film samples)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dFilm.p, 0, dFilm.bytes ) );
		P.filmCells = dFilm.as<float4>();
		P.filmK = opt.filmSamples->K;
	}
	DevBuf dLo, dHi, dSq, dRefine;
	if( P.adaptive ){
		if( !dLo.alloc( numPix * sizeof( float4 ) ) || !dHi.alloc( numPix * sizeof( float4 ) )
				|| !dSq.alloc( numPix * sizeof( float4 ) ) || !dRefine.alloc( numPix ) ){
			cerr << "gpu: out of device memory (adaptive)" << endl;
			return false;
		}
		P.sampleLo = dLo.as<float4>();  P.sampleHi = dHi.as<float4>();  P.sampleSq = dSq.as<float4>();
		P.refine = dRefine.as<unsigned char>();
	}
	if( P.noiseMode ){
		if( !dRefine.alloc( numPix ) ){ cerr << "gpu: out of device memory (noise target)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dRefine.p, 1, numPix ) );
		P.refine = dRefine.as<unsigned char>();
	}
	P.shellBase = B.shellBase;
	// traced caustics (path.cc mneeDirect; programs.cu): on as the CPU decided (Scene::buildMnee)
	SceneBuf dMneeMirrors, dMneeFlats, dMneeGlass;
	P.mneeOn = 0;
	P.mneeDisp = 0;
	P.mneeRough = 0;
	if( scene.mneeActive() ){
		if( !put( dMneeMirrors, "MneeMirrors", B.mneeMirrors ) || !put( dMneeFlats, "MneeFlats", B.mneeFlats ) || !put( dMneeGlass, "MneeGlass", B.mneeGlass ) ){
			cerr << "gpu: out of device memory (traced caustics)" << endl;
			return false;
		}
		P.mneeOn = 1;
		P.mneeMirrors = dMneeMirrors.as<GpuMneeMirror>();
		P.numMneeMirrors = (int)B.mneeMirrors.size();
		P.mneeFlats = dMneeFlats.as<GpuMneeFlat>();
		P.numMneeFlats = (int)B.mneeFlats.size();
		P.mneeGlass = dMneeGlass.as<GpuMneeGlass>();
		P.numMneeGlass = (int)B.mneeGlass.size();
		P.mneeDisp = scene.mneeDispersive() ? 1 : 0;
		P.mneeRough = scene.mneeRoughGlass() ? 1 : 0;
	}
	// paths from the lamps (mrt-160, programs.cu __raygen__lamps): on as the CPU decided
	SceneBuf dLampSurf, dLampPA, dLampLights, dLampTargets, dLampAims;
	DevBuf dLampOut;
	P.lamp = B.lamps;  P.lamp.step = 1;
	P.merge.brings = LAMP_HITS | LAMP_PLACES | LAMP_PICTURE;		// (without merging too: lampAdd)
	P.lamp.reorder = !hasMotion ? 1 : 0;		// mrt-193 (GpuLamps::reorder: the camera's paths read it too); the motion programs do not (traceClosestAs)
	if( P.lamp.on ){
		if( !put( dLampSurf, "LampSurf", B.lampSurf ) || !put( dLampPA, "LampPA", B.lampLightPA ) || !put( dLampLights, "LampLights", B.lampLights )
				|| !put( dLampTargets, "LampTargets", B.lampTargets ) || !put( dLampAims, "LampAims", B.lampAims ) || !dLampOut.alloc( numPix * 3 * sizeof( long long ) ) ){
			cerr << "gpu: out of device memory (lamp paths)" << endl;
			return false;
		}
		P.lamp.surf = dLampSurf.as<GpuLampSurf>();
		P.lamp.lightPA = dLampPA.as<float>();
		P.lamp.lights = dLampLights.as<GpuLampLight>();  P.lamp.numLights = (int)B.lampLights.size() - B.lampAll.numBare;
		P.lamp.targets = dLampTargets.as<GpuLampTarget>();  P.lamp.numTargets = (int)B.lampTargets.size() - B.lampAll.numSun;
		P.lamp.out = dLampOut.as<long long>();
		P.lampAll.aims[0] = dLampAims.as<GpuLampAim>();
		for( int k = 1; k < learn::KINDS; k++ ) P.lampAll.aims[k] = P.lampAll.aims[k - 1] + P.lampAll.numAims[k - 1];
	}
	// light that is no finite number, counted (programs.cu countBad; the programs of `everywhere`)
	DevBuf dJoinCounts;
	if( everywhere ){
		if( !dJoinCounts.alloc( JOIN_COUNTS * sizeof( unsigned long long ) ) ){ cerr << "gpu: out of device memory (counts)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dJoinCounts.p, 0, dJoinCounts.bytes ) );
		P.join.counts = dJoinCounts.as<unsigned long long>();
	}
	// lamps seen through glass alone (mrt-182, mesh_join.cuh)
	SceneBuf dImageOpen, dImagePixels;
	DevBuf dImageCounts, dImagePixSum, dImageState, dImageLanes, dImageMarks, dImageTurn, dImageOrder, dImageJobRays;
	// mrt-199: the jobs dealt to the lanes from a list (GpuImages::order): pixels in Z order, so that the jobs at work at a time
	//  lie in a compact patch of the picture and not along two rows; the counting points' with the marked cells' jobs first (the
	//  longest first: the last ones dealt are short). Each lane takes the next as it comes. The picture is the same for any order: a
	//  job's points are traced by one lane, in their order, with its own random numbers. The counting jobs go the costliest
	//  first (by their points and the rays a marking point of their pixel took: buckets of 2x, each in the order above), so that the
	//  last jobs dealt are short and the card does not run with a few long jobs alone at the end
	// the open pixels' numbers (lampimage::Table::pixels) in Z order of their place
	auto imageZ = [&]( const lampimage::Table& T, size_t w ){
		auto spread16 = []( uint32_t v ){ v &= 0xffff;  v = ( v | ( v << 8 ) ) & 0x00ff00ff;  v = ( v | ( v << 4 ) ) & 0x0f0f0f0f;
			v = ( v | ( v << 2 ) ) & 0x33333333;  return ( v | ( v << 1 ) ) & 0x55555555; };
		std::vector<std::pair<uint32_t, unsigned>> z( T.pixels.size() );
		for( size_t q = 0; q < z.size(); q++ ) z[q] = { spread16( (uint32_t)( T.pixels[q] % w ) ) | ( spread16( (uint32_t)( T.pixels[q] / w ) ) << 1 ), (unsigned)q };
		std::sort( z.begin(), z.end() );
		std::vector<unsigned> qs( z.size() );
		for( size_t i = 0; i < z.size(); i++ ) qs[i] = z[i].second;
		return qs;
	};
	P.lampSeen = {};
	size_t imageLanes = 0;
	if( imaging ){
		const lampimage::Table& T = B.lampImages;
		// mrt-193 (types.h): a job is points of one cell; with 1 cell, the jobs of before the cells. mrt-199: each point has its own
		//  random numbers, so a job may hold any number of them: jobPoints (64: 480
		//  wine, 10.19 s against 12.36 at 256 and 27.38 at 2048), so that the long jobs no longer hold the card at the end of the
		//  phase. With very many points it doubles until the jobs are at most 2^28 (the order and the jobs' rays, 4 B a job each;
		//  the picture is the same for every size)
		const int cc = T.cells * T.cells;
		int jobPoints = 64;
		while( jobPoints < (int)IMAGE_JOB && T.pixels.size() * cc * (size_t)( ( T.full + jobPoints - 1 ) / jobPoints ) > (size_t)1 << 28 ) jobPoints = std::min( 2 * jobPoints, (int)IMAGE_JOB );
		const int parts = ( T.full + jobPoints - 1 ) / jobPoints, each = cc * parts;
		const size_t jobs = T.pixels.size() * each;
		if( jobs >= (size_t)1 << 30 ){ cerr << "gpu: lamp images: too many points" << endl;  return false; }
		imageLanes = std::min( jobs, IMAGE_LANES );
		if( !put( dImageOpen, "ImageOpen", T.open ) || !put( dImagePixels, "ImagePixels", T.pixels ) || !dImageCounts.alloc( IMAGE_COUNTS * sizeof( unsigned long long ) )
				|| !dImageState.alloc( 2 * sizeof( unsigned ) ) || !dImageLanes.alloc( imageLanes * IMAGE_LANE_BYTES )
				|| !dImagePixSum.alloc( T.pixels.size() * 3 * sizeof( unsigned long long ) )
				|| !dImageMarks.alloc( ( T.open.size() * cc + 3 ) & ~(size_t)3 ) || !dImageOrder.alloc( jobs * sizeof( unsigned ) ) ){
			cerr << "gpu: out of device memory (lamp images)" << endl;
			return false;
		}
		CUDA_CHECK( cudaMemset( dImageCounts.p, 0, dImageCounts.bytes ) );
		CUDA_CHECK( cudaMemset( dImageMarks.p, 0, dImageMarks.bytes ) );
		P.lampSeen = { 1, 0, (float)T.n, (float)T.limit, T.points, 0, (unsigned)jobs, each, dImageOpen.as<char>(), dImagePixels.as<int>(),
			dImageCounts.as<unsigned long long>(), dImageState.as<unsigned>(), dImageLanes.as<char>(), dImagePixSum.as<unsigned long long>(),
			T.cells, T.full, T.few, parts, T.markEach, 0, dImageMarks.as<unsigned char>(), 1,
			T.sky ? (float)( T.white * T.perPixel( false ) ) : 0.0f, (float)( T.white * T.perPixel( false ) ) };
		P.lampSeen.jobPoints = jobPoints;
		P.lampSeen.bodies = T.bodies ? 1 : 0;  P.lampSeen.fullB = T.fullB;  P.lampSeen.markEachB = T.markEachB;
		P.lampSeen.white = (float)T.white;
		P.lampSeen.disperses = scene.lampsDisperse();
		P.lampSeen.lens = T.camRay ? 1 : 0;		// mrt-212
		P.lampSeen.glare = T.turn ? 1 : 0;
		if( T.turn || T.parts ){		// mrt-211 (mesh_join.cuh imageTurn): what the glare sends to other pixels, or (mrt-212) a traced lens
			static_assert( (int)IMAGE_TURN_MOST == lampimage::TURN_MOST, "shared/types.h has lamp_image.h's" );
			if( T.turn && !glare ){ cerr << "gpu: lamp images: glare without its table" << endl;  return false; }
			if( !dImageTurn.alloc( T.open.size() * 3 * sizeof( unsigned long long ) ) ){ cerr << "gpu: out of device memory (lamp images' other pixels)" << endl;  return false; }
			P.lampSeen.turnSum = dImageTurn.as<unsigned long long>();
			P.lampSeen.turnUnit = T.turnUnit;
			P.lampSeen.turnPart = (float)( T.white / lampimage::LIMIT * lampimage::TURN_STEP );
		}
		cerr << "gpu: lamp images: " << jobPoints << " points a job, each point its own random numbers, the light summed by pixel in fixed point" << endl;
		cerr << "gpu: lamp images: " << ( dImagePixSum.bytes + dImageLanes.bytes + dImageMarks.bytes + dImageOrder.bytes + dImageTurn.bytes ) / 1048576.0 << " MiB on the device" << endl;
		// mrt-199: each marking job's rays, for the counting jobs' order
		if( !dImageJobRays.alloc( jobs * sizeof( unsigned ) ) ){ cerr << "gpu: out of device memory (lamp images' job rays)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dImageJobRays.p, 0, dImageJobRays.bytes ) );
		P.lampSeen.jobRays = dImageJobRays.as<unsigned>();
	}
	// mrt-202: the marks of lamp_thin.h, read by the camera's paths; their points are the CPU's, and in the picture below
	SceneBuf dThinLeaves, dThinAt, dThinLights;
	DevBuf dThinCount;
	std::vector<thin::Find> thinFinds;
	std::vector<gmVector3> thinPic;		// their light, worked off THIN_AT_ONCE and a launch's at a time: a wide lamp in a pane fills the memory otherwise
	size_t thinLost = 0, thinDone = 0;
	double thinMs = 0.0;
	const size_t THIN_AT_ONCE = 1u << 21;
	if( scene.lampThinOn() ){
		const lampthin::Table& T = scene.lampThinTable();
		if( !everywhere ){ cerr << "gpu: lamp images, sheets and films: they need the lamp paths' programs" << endl;  return false; }
		if( T.views ){		// a lens or motion: the camera's finds go to the CPU, launch by launch
			std::vector<GpuThinLight> lights;
			std::map<const Light*, int> number;
			for( Light* l : *scene.getLightList() ) number.emplace( l, (int)number.size() );
			for( const lampthin::Light& l : T.lights ) lights.push_back( { l.far ? -1 : number.at( (const Light*)l.lamp ), l.far ? F3( l.at ) : f3( 0 ), (float)sin( l.r ) } );
			thinViews = true;
			size_t room = 0, all = 0;
			CUDA_CHECK( cudaMemGetInfo( &room, &all ) );
			for( findBand = maxBand; findBand > startBand && roomBytes( roomBand ) + all / 16 > room + dSplit.bytes + dGlowRays.bytes; ) findBand = std::max( startBand, findBand / 2 );
			if( !put( dThinLights, "ThinLights", lights ) || !launchRoom( roomBand ) || !dThinCount.alloc( sizeof( unsigned ) ) ){
				cerr << "gpu: out of device memory (lamp images, sheets and films)" << endl;
				return false;
			}
			CUDA_CHECK( cudaMemset( dThinCount.p, 0, dThinCount.bytes ) );
			P.lampSeen.thinFinds = dThinFinds.as<thin::Find>();
			launchRoomIn( P );
			P.lampSeen.thinCount = dThinCount.as<unsigned>();
			P.lampSeen.thinLights = dThinLights.as<GpuThinLight>();  P.lampSeen.thinNumLights = (int)lights.size();
		}
		else if( !put( dThinLeaves, "ThinLeaves", T.leaves ) || !put( dThinAt, "ThinAt", T.at ) ){ cerr << "gpu: out of device memory (lamp images, sheets and films)" << endl;  return false; }
		P.lampSeen.thinLeaves = dThinLeaves.as<thin::Leaf>();
		P.lampSeen.thinAt = dThinAt.as<unsigned>();
		P.lampSeen.thinN = (float)T.n;
		P.lampSeen.thinTurned = T.turn ? 1 : 0;
	}
	// mrt-181: the lamps seen through the lens
	SceneBuf dLensLamp, dLensPick, dLensOfSurf, dLensOfLight;
	DevBuf dLensOut;
	if( B.lensLamps.on ){
		if( !put( dLensLamp, "LensLamp", B.lensLamp ) || !put( dLensPick, "LensPick", B.lensPick ) || !put( dLensOfSurf, "LensOfSurf", B.lensOfSurf ) || !put( dLensOfLight, "LensOfLight", B.lensOfLight )
				|| !dLensOut.alloc( numPix * 3 * sizeof( long long ) ) ){
			cerr << "gpu: out of device memory (lens lamps)" << endl;
			return false;
		}
		B.lensLamps.lamps = dLensLamp.as<GpuLensLamp>();
		B.lensLamps.picks = dLensPick.as<lenslamps::Pick>();
		B.lensLamps.ofSurf = dLensOfSurf.as<int>();
		B.lensLamps.ofLight = dLensOfLight.as<int>();
		B.lensLamps.out = dLensOut.as<long long>();
	}
	P.lampCam = B.lampCam;		// mrt-171
	// mrt-209: a camera that moves while the shutter is open (Scene::camMotion): its shutter keys, and a moving lens at
	//  LENS_TIMES times (gpu/shared/cam_now.h)
	DevBuf dCamKeys, dCamLenses;
	P.camMotion = GpuCamMotion();
	if( scene.camMotion.on() ){
		const CamMotion& M = scene.camMotion;
		auto f = []( const mrt::mnee::D3& v ){ return make_float3( (float)v.x, (float)v.y, (float)v.z ); };
		std::vector<GpuCamPose> keys;
		for( const CamPose& p : M.keys )
			keys.push_back( { f( p.eye ), f( p.U ), f( p.Vv ), f( p.W ), (float)p.llu, (float)p.llv, (float)p.ru, (float)p.rv, (float)p.wr, (float)p.halfDiag,
				(float)p.aperture, (float)p.focus, (float)p.filmScale, (float)p.kPsf } );
		std::vector<GpuLensNow> lenses;
		if( M.lensMoves() ){
			const LampCam* joined = scene.joinedCam();
			lenses.resize( LENS_TIMES );
			for( int k = 0; k < LENS_TIMES; k++ ){
				const double t = ( k + 0.5 ) / LENS_TIMES;
				const CamPose& p = M.at( t );
				GpuLensNow& L = lenses[k];
				L.lens = M.lensAt( t );
				L.llu = (float)p.llu;  L.llv = (float)p.llv;  L.ru = (float)p.ru;  L.rv = (float)p.rv;  L.wr = (float)p.wr;
				L.halfDiag = (float)p.halfDiag;  L.filmScale = (float)p.filmScale;  L.kPsf = (float)p.kPsf;
				L.gain = L.dens = 1.0f;
				if( joined && joined->lens == lamp::LENS_TRACED ){
					LampCam moved;
					const LampCam& c = M.camAt( *joined, t, moved );
					L.gain = (float)c.gain;  L.dens = (float)c.dens;
				}
			}
		}
		if( !dCamKeys.upload( keys ) || ( !lenses.empty() && !dCamLenses.upload( lenses ) ) ){
			cerr << "gpu: out of device memory (the camera's shutter keys)" << endl;
			return false;
		}
		P.camMotion.n = (int)keys.size();
		P.camMotion.keys = dCamKeys.as<GpuCamPose>();
		P.camMotion.lenses = lenses.empty() ? nullptr : dCamLenses.as<GpuLensNow>();
		cerr << "gpu: the camera moves while the shutter is open: every ray takes it where it is at its own time" << endl;
	}
	P.lensLamps = B.lensLamps;
	P.hasShells = B.shellBase < (int)B.triangles.size();
	P.inkOn = 0;
	for( const GpuMaterial& gm : B.materials ) P.inkOn |= gm.w.ink;
	if( everywhere && ( whitted || P.inkOn ) ){		// (Scene::buildLampPaths rules it out: programs.cu renderSample leaves it out)
		cerr << "gpu: no program has lamp paths with " << ( whitted ? "the Whitted integrator" : "ink lines" ) << endl;
		return false;
	}
	SceneBuf dMotions, dMotionKeys, dInstBase;
	if( !put( dMotions, "Motions", B.motions ) || !put( dMotionKeys, "MotionKeys", B.motionKeys ) || !put( dInstBase, "InstBase", instBase ) ){
		cerr << "gpu: out of device memory (motion)" << endl;
		return false;
	}
	P.motions = dMotions.as<GpuMotion>();
	P.motionKeys = dMotionKeys.as<float>();
	SceneBuf dDeforms, dDeformVerts, dDeformNormals, dSurfDeform;
	if( !put( dDeforms, "Deforms", B.deforms ) || !put( dDeformVerts, "DeformVerts", B.deformVerts )
			|| !put( dDeformNormals, "DeformNormals", B.deformNormals ) || !put( dSurfDeform, "SurfDeform", B.surfDeform ) ){
		cerr << "gpu: out of device memory (mesh motion keys)" << endl;
		return false;
	}
	P.deforms = dDeforms.as<GpuDeform>();
	P.deformVerts = dDeformVerts.as<float3>();
	P.deformNormals = dDeformNormals.as<float3>();
	P.surfDeform = dSurfDeform.as<int>();
	P.instBase = dInstBase.as<int>();

	// the caustic photon map: photons traced here, balanced on the host (CausticMap::build)
	DevBuf dPhotons;
	stage( "launch parameters set" );
	if( ps->bound && everywhere ){		// (set with the store below, after the photons: their program was told of them too)
		P.fogRays.on = ps->ways.fogRays;
	}
	if( !boundHolds( boundValues, boundTo, P ) ) return false;		// (the photons' launches)
	if( !whitted && !buildCaustics( scene, B, P, pipeline, sbt, dRgPhotons, dParams, paramsSize, dPhotons ) )
		return false;
	stage( "caustics done" );

	// mrt-116: whether the module came from OptiX's disk cache (a warm frame reuses its pipeline)
	const int hits = gCacheHits.exchange( 0 ), misses = gCacheMisses.exchange( 0 );
	const char* cached = misses ? " (JIT, cache miss)" : hits ? " (cache hit)" : "";
	cerr << "gpu: " << prop.name << ", " << ( prop.totalGlobalMem >> 20 ) << " MiB; start-up " << (int)tInit << " ms, accel " << (int)tBuild
		<< " ms, pipeline " << (int)tPipeline << " ms" << cached << "; " << ( P.adaptive ? "up to " : "" ) << P.sampleCount
		<< " samples per pixel (" << ( P.adaptive ? "adaptive" : "fixed" ) << ")" << endl;
	if( opt.warm ){
		char mib[64];
		snprintf( mib, sizeof( mib ), "%.2f of %.2f MiB", sentBytes / 1048576.0, sceneBytes / 1048576.0 );
		cerr << "gpu: warm: " << ( runs.size() - gasKept ) << " of " << runs.size() << " triangle/sphere acceleration structures built, "
			<< gasKept << " kept; " << ( hasCurves ? hairKept ? "hair kept; " : "hair built; " : "" )
			<< ( walk.inst.empty() ? "" : walkKept ? "subsurface kept; " : "subsurface built; " ) << mib << " of scene data sent" << endl;
	}

	// one launch per camera sample, in bands of rows short enough for the watchdog
	clocklog::mark( "data sent to the card" );
	if( opt.sent ){
		B.sent();
		opt.sent();
		clocklog::mark( "memory given back" );
	}
	const auto tRender = clock::now();
	// the first launch is small (a long first launch could already trip the watchdog)
	const unsigned rowBand = std::min( maxBand, std::max( 8u, 32768u / std::max( 1u, camIn.numX ) ) );
	cudaEvent_t e0, e1;
	CUDA_CHECK( cudaEventCreate( &e0 ) );
	CUDA_CHECK( cudaEventCreate( &e1 ) );
	// one launch of `lanes` x `rows` threads, waited for and timed. With MRT_GPU_TRACE=1 a line BEFORE the first launch of each kind of work and
	//  before one whenever TRACE_EVERY has passed since the last line, so that the end of a stopped run's log says where it stood; done: how
	//  much of this work the picture has
	const double TRACE_EVERY = 5000.0;		// ms
	unsigned long long launches = 0;
	double launchLongest = 0.0;
	std::string launchLongestWork;
	std::set<std::string> launchWorks;
	auto lastTrace = clock::now();
#ifdef MRT_STEP_CLOCK
	// mrt-223, to measure only: programs.cu stepTook. MRT_STEP_SLOW: the ticks from which a step is listed, MRT_STEP_OUT: the file for the list
	constexpr unsigned STEP_ROWS = 2 * 8, STEP_THREADS = 1u << 22, STEP_LISTED = 1u << 16;
	DevBuf dStepSums, dStepMost, dStepTraced, dStepNum, dStepRays;
	if( !dStepSums.alloc( STEP_ROWS * 2 * 8 ) || !dStepMost.alloc( STEP_ROWS * 8 ) || !dStepTraced.alloc( (size_t)STEP_THREADS * 8 ) || !dStepNum.alloc( 4 ) || !dStepRays.alloc( (size_t)STEP_LISTED * 4 * STEP_NUMBERS ) ){ cerr << "gpu: out of device memory (the step clock)" << endl;  return false; }
	for( DevBuf* b : { &dStepSums, &dStepMost, &dStepTraced, &dStepNum, &dStepRays } ) CUDA_CHECK( cudaMemset( b->p, 0, b->bytes ) );
	P.stepClock = GpuStepClock{ dStepSums.as<unsigned long long>(), dStepMost.as<unsigned long long>(), dStepTraced.as<unsigned long long>(), STEP_THREADS,
		getenv( "MRT_STEP_SLOW" ) ? atoll( getenv( "MRT_STEP_SLOW" ) ) : 1ll << 24, dStepNum.as<unsigned>(), STEP_LISTED, dStepRays.as<float>(), 0, 0u };
	auto stepSay = [&]( void ) -> bool {
		static const char* const kinds[8] = { "nearest hit, everything", "nearest hit, the far piece", "is it seen, everything", "is it seen, the far piece", "inside a strand", "edge shells", "walk under the skin", "all but its rays" };
		unsigned long long sum[STEP_ROWS * 2], most[STEP_ROWS];
		unsigned n = 0;
		CUDA_CHECK( cudaMemcpy( sum, dStepSums.p, sizeof( sum ), cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemcpy( most, dStepMost.p, sizeof( most ), cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemcpy( &n, dStepNum.p, 4, cudaMemcpyDeviceToHost ) );
		for( unsigned i = 0; i < STEP_ROWS; i++ ) if( sum[2 * i + 1] )
			cerr << "gpu: step clock, " << ( i < 8 ? "camera" : "lamps" ) << ", " << kinds[i % 8] << ": " << sum[2 * i + 1] << " times, " << (double)sum[2 * i] / 1e9 << " G ticks, the mean " << (double)sum[2 * i] / (double)sum[2 * i + 1] << ", the longest " << most[i] << endl;
		cerr << "gpu: step clock: " << n << " steps over " << P.stepClock.slow << " ticks" << endl;
		if( const char* out = getenv( "MRT_STEP_OUT" ) ){
			std::vector<float> r( STEP_NUMBERS * (size_t)std::min( n, STEP_LISTED ) );
			if( !r.empty() ) CUDA_CHECK( cudaMemcpy( r.data(), dStepRays.p, r.size() * 4, cudaMemcpyDeviceToHost ) );
			std::ofstream( out, std::ios::binary ).write( (const char*)r.data(), (std::streamsize)( r.size() * 4 ) );
		}
		return true;
	};
#endif
	auto timedLaunch = [&]( const LaunchParams& L, OptixPipeline pipe, const OptixShaderBindingTable& table, unsigned lanes, unsigned rows, const char* work, double done, float& launchMs ) -> bool {
		if( trace && ( launchWorks.insert( work ).second || ms( lastTrace ) >= TRACE_EVERY ) ){
			lastTrace = clock::now();
			cerr << "gpu: [trace] " << (int)( ms( tRender ) / 1000.0 ) << " s: " << work << ", " << 100.0 * done << "% done; " << launches << " launches";
			if( launches ) cerr << ", the longest " << (int)launchLongest << " ms (" << launchLongestWork << ")";
			cerr << "; now one of " << lanes << " x " << rows << cardHolds() << endl;
		}
		if( !boundHolds( boundValues, boundTo, L ) ) return false;
#ifdef MRT_STEP_CLOCK
		LaunchParams S = L;
		S.stepClock.launch = (unsigned)launches;  S.stepClock.lamps = strstr( work, "lamp paths" ) ? 1 : 0;
		CUDA_CHECK( cudaMemcpy( dParams.p, &S, sizeof( S ), cudaMemcpyHostToDevice ) );
#else
		CUDA_CHECK( cudaMemcpy( dParams.p, &L, sizeof( L ), cudaMemcpyHostToDevice ) );
#endif
		CUDA_CHECK( cudaEventRecord( e0 ) );
		OPTIX_CHECK( optixLaunch( pipe, 0, dParams.dptr(), paramsSize, &table, lanes, rows, 1 ) );
		CUDA_CHECK( cudaEventRecord( e1 ) );
		CUDA_CHECK( cudaEventSynchronize( e1 ) );
		CUDA_CHECK( cudaEventElapsedTime( &launchMs, e0, e1 ) );
		launches++;
		if( launchMs > launchLongest ){ launchLongest = launchMs;  launchLongestWork = work; }
#ifdef MRT_STEP_CLOCK
		cerr << "gpu: step clock: launch " << launches - 1 << ", " << work << ", " << lanes << " x " << rows << " from row " << L.rowStart << ": " << launchMs << " ms" << endl;
#endif
		return true;
	};
	int lastPct = -1;
	size_t refined = 0;
	// lamp paths, lampPathsEach() a camera sample, `count` of these a pixel (mray.cc traceLampPaths): their picture
	std::vector<gmVector3> lampPic;
	size_t lampStretch = 1 << 18;		// paths a launch, as `band`
	// the integer picture of `total` lamp paths, in lampPic
	auto lampRead = [&]( unsigned long long total ) -> bool {
		std::vector<long long> sums( numPix * 3 );
		CUDA_CHECK( cudaMemcpy( sums.data(), dLampOut.p, dLampOut.bytes, cudaMemcpyDeviceToHost ) );
		lampPic.resize( numPix );
		const double scale = (double)P.lamp.unit / (double)total;
		for( size_t i = 0; i < numPix; i++ )
			lampPic[i] = gmVector3( (double)sums[3 * i], (double)sums[3 * i + 1], (double)sums[3 * i + 2] ) * scale;
		return true;
	};
	// mrt-193 (merge.h, mray.cc renderMerged): lamp paths merged with the camera's. A pass: its lamp paths first, whose
	//  kept hits fill the store on the card (GpuMerge), then one camera sample a pixel, which looks in it. The paths
	//  are the same ones, by their numbers, as when they are all traced after the camera's samples
	const bool merging = scene.merges.on && P.lamp.on && everywhere;
	P.lampSpec = { nullptr, -1.0f, B.lampDyes, nullptr };
	const unsigned long long mergeEach = (unsigned long long)numPix * scene.lampPathsEach();		// lamp paths a pass
	DevBuf dMergeHits, dMergeHead, dMergeCount, dMergeCounts, dMergeLanes;
	unsigned long long mergeKept = 0;
	DevBuf dPlaces, dPlacePath, dPlaceOrder, dPlaceCount, dPlaceLanes;		// mrt-212 (near_join.h): merge::Store's places, for the camera's first point
	unsigned long long placesKept[nearjoin::LISTS] = {};
	std::vector<unsigned> placePath, placeOrder, placeFirst;
	DevBuf dMergeAsked, dMergeLooked;		// mrt-229 (GpuMerge::asked, looked): only where the card has no room for all hits
	bool mergeSized = false;		// the store has its first size (mergePass)
	int mergeGrown = 0;
	double mergeMs = 0.0, againMs = 0.0, storeMs = 0.0, placesMs = 0.0;		// (the lamp paths' launches, those of them made twice; the store emptied, asked and enlarged; the places' order)
	LaunchSize pathSize, placeSize;
	// room for `cap` hits, and a bucket each at least
	auto mergeBytes = [&]( unsigned long long cap, unsigned size ) -> size_t { return (size_t)cap * ( sizeof( GpuMergeHit ) + ( lampSpec ? sizeof( float4 ) : 0 ) ) + (size_t)size * sizeof( int ); };
	auto mergeRoom = [&]( unsigned long long cap ) -> bool {
		cap = std::min<unsigned long long>( std::max<unsigned long long>( cap, 1024 ), 1ull << 30 );
		unsigned size = 1024;
		while( size < cap ) size <<= 1;
		if( !dMergeHits.alloc( (size_t)cap * sizeof( GpuMergeHit ) ) || ( dMergeHead.bytes != (size_t)size * sizeof( int ) && !dMergeHead.alloc( (size_t)size * sizeof( int ) ) ) ){
			cerr << "gpu: out of device memory (--merge: a store of " << cap << " hits)" << endl;
			return false;
		}
		if( lampSpec ){		// mrt-201: each hit's lanes
			if( !dMergeLanes.alloc( (size_t)cap * sizeof( float4 ) ) ){
				cerr << "gpu: out of device memory (--merge: the lanes of " << cap << " hits)" << endl;
				return false;
			}
			P.lampSpec.hitLanes = dMergeLanes.as<float4>();
		}
		P.merge.hits = dMergeHits.as<GpuMergeHit>();  P.merge.head = dMergeHead.as<int>();
		P.merge.cap = (unsigned)cap;  P.merge.mask = size - 1;
		CUDA_CHECK( cudaMemset( dMergeHead.p, 0xFF, dMergeHead.bytes ) );		// (no lists before the first pass: glare_aimed's camera pass)
		return true;
	};
	// mrt-229: would so many hits leave a sixteenth of the card free, for what the picture still needs? (Past the end of its memory Windows
	//  moves it out and back, and a picture takes several times as long)
	auto mergeWants = [&]( unsigned long long cap ) -> size_t {		// (the store as it is: its own buckets)
		return mergeBytes( cap, cap == P.merge.cap ? (unsigned)( dMergeHead.bytes / sizeof( int ) ) : (unsigned)std::min<unsigned long long>( 2 * cap, 1ull << 30 ) );
	};
	auto mergeHas = [&]() -> size_t { return dMergeHits.bytes + dMergeHead.bytes + dMergeLanes.bytes; };
	auto mergeFits = [&]( unsigned long long cap ) -> bool {
		size_t room = 0, all = 0;
		CUDA_CHECK( cudaMemGetInfo( &room, &all ) );
		if( const char* e = getenv( "MRT_GPU_ROOM" ) ) return mergeBytes( cap, 0 ) <= (size_t)atoll( e ) << 20;		// (to try it out: so many MiB for the hits)
		return mergeWants( cap ) + all / 16 <= room + mergeHas();
	};
	// ... if not: the camera walks first and says which cells it looks in (GpuMerge::asked): a byte a pixel and more, so that few cells share
	//  a bit. The store starts again at a quarter of a hit a pixel
	auto mergeAsks = [&]( unsigned long long cap ) -> bool {
		cerr << "gpu merge: the card has no room for " << cap << " lamp hits (" << mergeBytes( cap, 0 ) / ( 1024 * 1024 ) << " MiB): the camera walks first, and those near its looks are kept" << endl;
		size_t bits = 1024;
		while( bits < 8 * numPix && bits < ( (size_t)1 << 31 ) ) bits <<= 1;
		if( !mergeRoom( numPix / 4 ) || !dMergeAsked.alloc( bits / 8 ) || !dMergeLooked.alloc( numPix * sizeof( unsigned ) ) ){
			cerr << "gpu: out of device memory (--merge: the cells that the camera looks in)" << endl;
			return false;
		}
		P.merge.asked = dMergeAsked.as<unsigned>();  P.merge.askedMask = (unsigned)( bits - 1 );
		P.merge.looked = dMergeLooked.as<unsigned>();
		return true;
	};
	auto placeRoom = [&]( unsigned long long cap ) -> bool {
		cap = std::min<unsigned long long>( std::max<unsigned long long>( cap, 1024 ), 1ull << 28 );
		if( !roomBack( (size_t)cap * ( sizeof( GpuPlace ) + 2 * sizeof( unsigned ) + ( lampSpec ? sizeof( float4 ) : 0 ) ) ) ) return false;
		if( !dPlaces.alloc( (size_t)cap * sizeof( GpuPlace ) ) || !dPlacePath.alloc( (size_t)cap * sizeof( unsigned ) ) || !dPlaceOrder.alloc( (size_t)cap * sizeof( unsigned ) ) ){
			cerr << "gpu: out of device memory (" << cap << " places that lamp paths lit)" << endl;
			return false;
		}
		if( lampSpec ){		// mrt-202: each place's lanes
			if( !dPlaceLanes.alloc( (size_t)cap * sizeof( float4 ) ) ){
				cerr << "gpu: out of device memory (the lanes of " << cap << " places that lamp paths lit)" << endl;
				return false;
			}
			P.lampSpec.placeLanes = dPlaceLanes.as<float4>();
		}
		P.places.at = dPlaces.as<GpuPlace>();  P.places.path = dPlacePath.as<unsigned>();  P.places.order = dPlaceOrder.as<unsigned>();
		P.places.cap = (unsigned)cap;
		return true;
	};
	// mrt-212 (GpuFogRays): the fog's hits a second time, as boxes, and the tree over them, built anew each pass. All that is there for
	//  them may take FOG_RAYS_MOST bytes: over that the picture stops. It is never drawn without them
	DevBuf dFogBox, dFogHit, dFogCount, dFogTree, dFogRoom, dFogTop, dFogInst;
	unsigned long long fogKept = 0, fogMost = 0;
	double fogMs = 0.0;
	const size_t FOG_RAYS_MOST = 2000000000;
	auto fogRoom = [&]( unsigned long long cap ) -> bool {
		cap = std::min<unsigned long long>( std::max<unsigned long long>( cap, 1024 ), 1ull << 29 );		// (OptiX: boxes in one tree)
		if( !roomBack( (size_t)cap * ( sizeof( OptixAabb ) + sizeof( unsigned ) ) ) ) return false;
		if( !dFogBox.alloc( (size_t)cap * sizeof( OptixAabb ) ) || !dFogHit.alloc( (size_t)cap * sizeof( unsigned ) ) ){
			cerr << "gpu: out of device memory (" << cap << " lamp hits in the fog)" << endl;
			return false;
		}
		P.fogRays.box = dFogBox.as<float>();  P.fogRays.hit = dFogHit.as<unsigned>();
		P.fogRays.cap = (unsigned)cap;
		return true;
	};
	// what the tree over n hits is made of, and its sizes. False, and said so: with room for `cap` boxes it is over the limit. Asked before any
	//  of it is asked of the card (no box is read here)
	CUdeviceptr fogBoxes = 0;
	const unsigned fogFlag = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;		// (each hit counts once)
	auto fogFits = [&]( unsigned n, unsigned long long cap, OptixBuildInput& in, OptixAccelBuildOptions& how, OptixAccelBufferSizes& sizes ) -> bool {
		fogBoxes = dFogBox.dptr();
		in = {};
		in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
		in.customPrimitiveArray.aabbBuffers = &fogBoxes;
		in.customPrimitiveArray.numPrimitives = n;
		in.customPrimitiveArray.strideInBytes = sizeof( OptixAabb );
		in.customPrimitiveArray.flags = &fogFlag;
		in.customPrimitiveArray.numSbtRecords = 1;
		how = {};
		how.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD;
		how.operation = OPTIX_BUILD_OPERATION_BUILD;
		OPTIX_CHECK( optixAccelComputeMemoryUsage( ctx, &how, &in, 1, &sizes ) );
		const size_t hits = (size_t)n * ( sizeof( GpuMergeHit ) + ( lampSpec ? sizeof( float4 ) : 0 ) ), room = (size_t)cap * ( sizeof( OptixAabb ) + sizeof( unsigned ) ), all = hits + room + sizes.outputSizeInBytes + sizes.tempSizeInBytes;
		if( n > fogMost ){
			fogMost = n;
			const double mb = 1.0 / ( 1024.0 * 1024.0 );
			cerr << "gpu merge: fog along the camera's rays: " << n << " hits in this pass, " << hits * mb << " MiB; their boxes " << room * mb
				<< " MiB; the tree " << sizes.outputSizeInBytes * mb << " MiB; its work room " << sizes.tempSizeInBytes * mb << " MiB" << endl;
		}
		if( all > FOG_RAYS_MOST ){
			cerr << "gpu: STOPPED: the lamp paths' hits in the fog need " << all / 1e9 << " GB of the card's memory in one pass, over the limit of " << FOG_RAYS_MOST / 1e9
				<< " GB (" << n << " hits). A smaller picture needs less" << endl;
			return false;
		}
		return true;
	};
	auto fogTree = [&]( unsigned n ) -> bool {
		P.fogRays.tree = 0;
		fogKept += n;
		if( n == 0 ) return true;
		const auto t = std::chrono::steady_clock::now();
		OptixBuildInput in;
		OptixAccelBuildOptions how;
		OptixAccelBufferSizes sizes;
		if( !fogFits( n, P.fogRays.cap, in, how, sizes ) ) return false;
		if( ( dFogTree.bytes < sizes.outputSizeInBytes || dFogRoom.bytes < sizes.tempSizeInBytes ) && !roomBack( ( sizes.outputSizeInBytes + sizes.tempSizeInBytes ) / 16 * 17 ) ) return false;
		if( ( dFogTree.bytes < sizes.outputSizeInBytes && !dFogTree.alloc( sizes.outputSizeInBytes + sizes.outputSizeInBytes / 16 ) )
				|| ( dFogRoom.bytes < sizes.tempSizeInBytes && !dFogRoom.alloc( sizes.tempSizeInBytes + sizes.tempSizeInBytes / 16 ) ) ){
			cerr << "gpu: out of device memory (the tree over " << n << " lamp hits in the fog)" << endl;
			return false;
		}
		OptixTraversableHandle h = 0;
		OPTIX_CHECK( optixAccelBuild( ctx, 0, &how, &in, 1, dFogRoom.dptr(), dFogRoom.bytes, dFogTree.dptr(), dFogTree.bytes, &h, nullptr, 0 ) );
		// (under one instance, as the scene's: the pipeline traces no bare tree)
		OptixInstance I = {};
		const float identity[12] = { 1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0 };
		memcpy( I.transform, identity, sizeof( identity ) );
		I.sbtOffset = fogRaySbt;  I.visibilityMask = 1;
		I.flags = OPTIX_INSTANCE_FLAG_NONE;
		I.traversableHandle = h;
		if( !dFogInst.upload( std::vector<OptixInstance>{ I } ) ) return false;
		OptixBuildInput top = {};
		top.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
		top.instanceArray.instances = dFogInst.dptr();
		top.instanceArray.numInstances = 1;
		if( !buildGas( ctx, top, dFogTop, P.fogRays.tree ) ) return false;		// (and waits for both)
		fogMs += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t ).count();
		return true;
	};
	if( merging && ( P.adaptive || P.noiseMode ) ){
		// (mray.cc rules these out: a pilot pass would trace a pass's lamp paths twice)
		cerr << "gpu: --merge: not with adaptive or noise-target sampling" << endl;
		return false;
	}
	if( merging ){
		const ::merge::Store& S = scene.merges;
		const unsigned long long zero[MERGE_COUNTS] = {};
		if( !mergeRoom( 0 ) || !dMergeCount.alloc( sizeof( unsigned ) ) || !dMergeCounts.alloc( sizeof( zero ) ) ){
			cerr << "gpu: out of device memory (--merge)" << endl;
			return false;
		}
		CUDA_CHECK( cudaMemcpy( dMergeCounts.p, zero, sizeof( zero ), cudaMemcpyHostToDevice ) );
		P.merge.count = dMergeCount.as<unsigned>();  P.merge.counts = dMergeCounts.as<unsigned long long>();
		P.merge.ref = (float)S.ref;  P.merge.eye = make_float3( (float)S.eye[0], (float)S.eye[1], (float)S.eye[2] );
		P.merge.paths = (float)mergeEach;
		P.merge.widest = S.classes() ? 1 : 0;
		P.merge.passTime = -1.0f;
		P.merge.passLambda = 0.0f;
		P.fogRays.on = S.rays && S.classes() && everywhere ? 1 : 0;
		if( P.fogRays.on ){
			if( !dFogCount.alloc( sizeof( unsigned ) ) || !fogRoom( mergeEach / 16 ) ) return false;
			P.fogRays.count = dFogCount.as<unsigned>();
		}
		pathSize.start( mostMs, 0.0, (size_t)1 << 18, 1024, (size_t)1 << 28 );
		placeSize.start( mostMs, 0.0, (size_t)1 << 18, 1024, (size_t)1 << 28 );
		// mrt-212 (mray.cc renderMerged)
		P.places.every = (unsigned)scene.lampPathsEach() * nearjoin::THIN;
		P.places.ask = (float)scene.nearAsk();
		P.places.paths = (float)( ( mergeEach + P.places.every - 1 ) / P.places.every );
		if( P.places.ask > 0.0f ){
			if( !dPlaceCount.alloc( sizeof( unsigned ) ) || !placeRoom( 2 * (unsigned long long)P.places.paths ) ) return false;
			P.places.count = dPlaceCount.as<unsigned>();
		}
	}
	// pass k's lamp paths, each or, for its places alone, one in P.places.every. brings: LampBrings
	auto mergeLamps = [&]( int k, int brings ) -> bool {
		const bool few = brings == LAMP_PLACES, again = !few && !( brings & LAMP_PICTURE );
		const unsigned step = few ? P.places.every : 1u;
		const unsigned long long from = (unsigned long long)k * mergeEach, count = ( mergeEach + step - 1 ) / step;
		LaunchSize& size = few ? placeSize : pathSize;
		sbt.raygenRecord = dRgLamps.dptr();
		size.begin( count );
		for( unsigned long long at = 0; size.more(); ){
			LaunchParams L = P;
			L.lamp.first = from + at * step;  L.lamp.step = step;  L.merge.brings = brings;
			const unsigned long long w = size.next();
			float launchMs = 0.0f;
			if( !timedLaunch( L, pipeline, sbt, (unsigned)w, 1, few ? "lamp paths, for their places" : again ? "lamp paths again" : "lamp paths", ( k + (double)at / (double)count ) / (double)P.sampleCount, launchMs ) ) return false;
			at += w;  mergeMs += launchMs;
			if( again ) againMs += launchMs;
			size.took( launchMs );
		}
		size.end( P.sampleCount - ( k + 1 ) );
		sbt.raygenRecord = dRg.dptr();
		return true;
	};
	// before the camera's sample k: the pass's radius, its lamp paths, their hits in the store
	// the pass's places by their list (near_join.h) and their lamp paths: a path's own are in its order already, for one thread leaves them
	auto placesInOrder = [&]( unsigned n ) -> bool {
		P.places.num[0] = P.places.num[1] = 0;
		if( n == 0 ) return true;
		placePath.resize( n );  placeOrder.resize( n );
		CUDA_CHECK( cudaMemcpy( placePath.data(), dPlacePath.p, (size_t)n * sizeof( unsigned ), cudaMemcpyDeviceToHost ) );
		const size_t row = (size_t)P.places.paths + 1;		// (a list's paths, and one for safety)
		auto at = [&]( unsigned path ){ return ( path & PLACE_OTHER ? row : 0 ) + std::min<size_t>( path & ~PLACE_OTHER, row - 1 ); };
		placeFirst.assign( 2 * row + 1, 0 );
		for( unsigned i = 0; i < n; i++ ) placeFirst[at( placePath[i] ) + 1]++;
		for( size_t i = 1; i < placeFirst.size(); i++ ) placeFirst[i] += placeFirst[i - 1];
		P.places.num[0] = (unsigned)placeFirst[row];  P.places.num[1] = n - P.places.num[0];
		for( unsigned i = 0; i < n; i++ ) placeOrder[placeFirst[at( placePath[i] )]++] = i;
		CUDA_CHECK( cudaMemcpy( dPlaceOrder.p, placeOrder.data(), (size_t)n * sizeof( unsigned ), cudaMemcpyHostToDevice ) );
		for( int l = 0; l < nearjoin::LISTS; l++ ) placesKept[l] += P.places.num[l];
		return true;
	};
	//  camera: its walk before the lamp paths, where the store asks for one
	auto mergePass = [&]( int k, auto&& camera ) -> bool {
		const bool near = P.places.ask > 0.0f;
		for( int l = 0; l < nearjoin::LISTS; l++ )		// (merge::Store::begin: the pass's before)
			P.places.K[l] = !near ? 0.0f : k == 0 ? 1.0f / 3.0f : P.places.num[l] ? P.places.paths / (float)P.places.num[l] : 0.0f;
		P.places.first = (unsigned long long)k * mergeEach;
		const ::merge::Store& S = scene.merges;
		const double coef = S.c0 * S.pix * std::pow( (double)( k + 1 ), -1.0 / 6.0 );		// merge::Store::begin
		if( !scene.passUs.empty() ){		// mrt-201: the pass's wavelengths, the camera's and the lamp paths' (mray.cc renderMerged)
			if( scene.isSpectralOn() ) P.lampSpec.passU = (float)scene.passUs[k];
			else{		// mrt-203: one, for the paths through dispersive glass (Scene::setPassU)
				gmVector3 colour;
				P.merge.passLambda = (float)spectrum::sampleWavelength( scene.passUs[k], colour );
				P.merge.passColour = F3( colour );
			}
		}
		if( !scene.passTimes.empty() ){		// mrt-206: and its time in the shutter, where something moves
			P.merge.passTime = (float)scene.passTimes[k];
			if( scene.camMotion.on() ) P.merge.eye = F3( scene.eyeAt( scene.passTimes[k] ) );		// mrt-209 (mray.cc renderMerged)
		}
		P.merge.coef = (float)coef;  P.merge.inv0 = (float)( 1.0 / ( 2.0 * coef * S.ref ) );
		// the lamp paths, until all that is kept of them has room: `todo` is what they still have to bring
		int todo = LAMP_HITS | LAMP_PICTURE | ( near ? LAMP_PLACES : 0 );
		bool asked = false;
		for( int turn = 0; ; turn++ ){
			unsigned kept = 0, places = 0, fog = 0;
			const bool start = !mergeSized;		// (its size: below)
			const bool first = P.merge.asked && !asked;		// (the camera's walk is still to come, and it needs the places alone)
			const int brings = start || first ? todo & LAMP_PLACES : todo;
			if( brings ){
				auto t = clock::now();
				if( P.fogRays.on ) CUDA_CHECK( cudaMemcpy( dFogCount.p, &fog, sizeof( fog ), cudaMemcpyHostToDevice ) );
				CUDA_CHECK( cudaMemcpy( dMergeCount.p, &kept, sizeof( kept ), cudaMemcpyHostToDevice ) );
				if( near ) CUDA_CHECK( cudaMemcpy( dPlaceCount.p, &places, sizeof( places ), cudaMemcpyHostToDevice ) );
				CUDA_CHECK( cudaMemset( dMergeHead.p, 0xFF, dMergeHead.bytes ) );
				CUDA_CHECK( cudaDeviceSynchronize() );		// (its time is its own)
				storeMs += ms( t );
				if( !mergeLamps( k, brings ) ) return false;
				todo &= ~( brings & LAMP_PICTURE );
				t = clock::now();
				CUDA_CHECK( cudaMemcpy( &kept, dMergeCount.p, sizeof( kept ), cudaMemcpyDeviceToHost ) );
				if( near ) CUDA_CHECK( cudaMemcpy( &places, dPlaceCount.p, sizeof( places ), cudaMemcpyDeviceToHost ) );
				if( P.fogRays.on ) CUDA_CHECK( cudaMemcpy( &fog, dFogCount.p, sizeof( fog ), cudaMemcpyDeviceToHost ) );
				storeMs += ms( t );
			}
			// some were lost: the same paths again, with room for them all
			const bool more = kept > P.merge.cap || places > P.places.cap || fog > P.fogRays.cap;
			if( more && turn > 4 ){
				cerr << "gpu: --merge: pass " << k << " kept " << kept << " hits, " << places << " places and " << fog << " hits in the fog, more than the " << P.merge.cap << ", " << P.places.cap << " and " << P.fogRays.cap << " of the store made for them" << endl;
				return false;
			}
			if( ( brings & LAMP_PLACES ) && places <= P.places.cap ){
				const auto t = clock::now();
				if( !placesInOrder( places ) ) return false;
				placesMs += ms( t );
				todo &= ~LAMP_PLACES;
			}
			const auto t = clock::now();
			if( P.fogRays.on && fog > 0 && more ){		// (before any larger store: over the limit it ends here)
				const unsigned long long cap = fog > P.fogRays.cap ? (unsigned long long)fog + fog / 4 : P.fogRays.cap;
				OptixBuildInput in;
				OptixAccelBuildOptions how;
				OptixAccelBufferSizes sizes;
				if( !fogFits( fog, cap, in, how, sizes ) || ( fog > P.fogRays.cap && !fogRoom( cap ) ) ) return false;
			}
			if( places > P.places.cap && !placeRoom( (unsigned long long)places + places / 4 ) ) return false;
			// does the store fit? Only now is it known what is free: the places have their room, and OptiX took its stacks with the first launch.
			//  Its first size: a quarter of a hit a lamp path
			const unsigned long long cap = start ? mergeEach / 4 : kept > P.merge.cap ? (unsigned long long)kept + kept / 4 : P.merge.cap;
			bool fits = mergeFits( cap );
			if( !fits ){		// (the camera's larger launches give way first)
				const size_t wants = mergeWants( cap ), has = mergeHas();
				if( !roomBack( wants > has ? wants - has : 0 ) ) return false;
				fits = mergeFits( cap );
			}
			fits |= P.merge.asked != nullptr;
			if( !( !fits ? mergeAsks( cap ) : cap > P.merge.cap ? mergeRoom( cap ) : true ) ) return false;
			if( start || more || !fits ) stage( "the store of lamp hits: " + std::to_string( P.merge.cap ) + " hits, " + std::to_string( ( dMergeHits.bytes + dMergeHead.bytes + dMergeLanes.bytes ) >> 20 ) + " MiB; the near join's places: " + std::to_string( ( dPlaces.bytes + dPlacePath.bytes + dPlaceOrder.bytes + dPlaceLanes.bytes ) >> 20 ) );
			mergeSized = true;
			if( more ) mergeGrown++;
			if( start || more || !fits ){ storeMs += ms( t );  continue; }
			if( first ){
				CUDA_CHECK( cudaMemset( dMergeAsked.p, 0, dMergeAsked.bytes ) );
				CUDA_CHECK( cudaMemset( dMergeLooked.p, 0, dMergeLooked.bytes ) );
				if( !camera( WALK_ASKS ) ) return false;
				asked = true;
				continue;
			}
			mergeKept += kept;
			return !P.fogRays.on || fogTree( fog );
		}
	};
	auto traceLamps = [&]( unsigned long long count ) -> bool {
		CUDA_CHECK( cudaMemset( dLampOut.p, 0, dLampOut.bytes ) );
		const unsigned long long total = count * numPix * scene.lampPathsEach();
		P.lamp.unit = (float)scene.lampUnit( (double)total );
		sbt.raygenRecord = dRgLamps.dptr();
		for( unsigned long long at = 0; at < total; ){
			LaunchParams L = P;
			L.lamp.first = at;
			const unsigned long long w = std::min<unsigned long long>( lampStretch, total - at );
			float launchMs = 0.0f;
			if( !timedLaunch( L, pipeline, sbt, (unsigned)w, 1, "lamp paths", (double)at / (double)total, launchMs ) ) return false;
			at += w;
			if( launchMs > mostMs && lampStretch > 1024 ) lampStretch /= 2;
			else if( launchMs < fewMs && w == lampStretch && lampStretch < ( (size_t)1 << 28 ) ) lampStretch *= 2;
		}
		sbt.raygenRecord = dRg.dptr();
		return lampRead( total );
	};
	// lamps seen through glass alone (mrt-182): what the pixels' own points bring, into imagePic
	std::vector<gmVector3> imagePic;
	int imageLaunches = 0;
	// launches over the points until all of L's jobs are done (mrt-193: the marking points' jobs too)
	auto launchImages = [&]( LaunchParams& L ) -> bool {
		CUDA_CHECK( cudaMemset( dImageState.p, 0, dImageState.bytes ) );
		CUDA_CHECK( cudaMemset( dImageLanes.p, 0, dImageLanes.bytes ) );
		// mrt-199: their own raygen (mesh_join.cuh __raygen__images; the callable of before, MRT_IMAGE_CC, is gone), in a
		//  pipeline of their own
		sbt.raygenRecord = dRgImages.dptr();
		const bool apart = ps->images != nullptr;
		OptixShaderBindingTable sbtFew = sbt;
		if( apart ){
			sbtFew.missRecordBase = dMsImages.dptr();  sbtFew.hitgroupRecordBase = dHgImages.dptr();
			sbtFew.callablesRecordBase = 0;  sbtFew.callablesRecordStrideInBytes = 0;  sbtFew.callablesRecordCount = 0;
		}
		static bool told = false;
		if( !told ){ told = true;  cerr << "gpu: lamp images: their points by their own raygen"
			<< ( apart ? ", in a pipeline of their own" : ", in the camera's pipeline" ) << endl; }
		L.lampSeen.run = 1;
		L.lampSeen.rays = 32;		// by the time a launch takes, as `band`
		const unsigned dealt = L.lampSeen.order ? L.lampSeen.orderCount : L.lampSeen.jobs;		// (mrt-199: the jobs to hand out)
		for( unsigned state[2] = { 0, 1 }; state[1] || state[0] < dealt; imageLaunches++ ){
			float launchMs = 0.0f;
			CUDA_CHECK( cudaMemset( dImageState.as<unsigned>() + 1, 0, sizeof( unsigned ) ) );
			if( !timedLaunch( L, apart ? ps->images : pipeline, apart ? sbtFew : sbt, (unsigned)imageLanes, 1, L.lampSeen.order ? "lamp images' points, in order" : "lamp images' points",
				dealt ? std::min( 1.0, (double)state[0] / dealt ) : 1.0, launchMs ) ) return false;
			CUDA_CHECK( cudaMemcpy( state, dImageState.p, sizeof( state ), cudaMemcpyDeviceToHost ) );
			if( launchMs > mostMs && L.lampSeen.rays > 8 ) L.lampSeen.rays /= 2;
			else if( launchMs < fewMs && L.lampSeen.rays < 1 << 14 ) L.lampSeen.rays *= 2;
		}
		sbt.raygenRecord = dRg.dptr();
		return true;
	};
	// mrt-193 (lamp_image.h, Scene::markLampImages): the marking points, now: the camera's weight reads the marks from its first sample on
	unsigned long long imageMarkRays = 0, imageMarkPoints = 0, imageCellsMarked = 0;
	int imageMarkLaunches = 0;
	double imageMarkMs = 0.0;		// (in tCamera below; taken out where the camera's time is reported)
	std::vector<unsigned char> imageMarksHost;		// mrt-199: the marks as the counting points read them, for their order
	std::vector<float> imageRaysAPoint;			// mrt-199: by open pixel (T.pixels), the rays a marking point of it took
	auto imageJobRays = [&]( unsigned count, std::vector<unsigned>& r ) -> bool {		// GpuImages::jobRays
		r.resize( count );
		CUDA_CHECK( cudaMemcpy( r.data(), dImageJobRays.p, count * sizeof( unsigned ), cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemset( dImageJobRays.p, 0, dImageJobRays.bytes ) );
		return true;
	};
	if( imaging ){
		const lampimage::Table& T = B.lampImages;
		const size_t w = (size_t)P.lamp.cam.w, h = T.open.size() / w;
		static_assert( (int)IMAGE_MARK_BODY == lampimage::MARK_BODY && (int)IMAGE_MARK_FULL == lampimage::MARK_FULL, "shared/types.h has lamp_image.h's" );
		std::vector<unsigned char> marks( T.open.size() * T.cells * T.cells, lampimage::MARK_FULL );
		if( T.few < T.full || T.bodies ){		// (else every cell is full whatever its mark: no marking points)
			std::fill( marks.begin(), marks.end(), 0 );
			const double tMark = ms( tRender );
			LaunchParams L = P;
			L.lampSeen.marking = 1;
			L.lampSeen.jobsEach = ( std::max( T.markEach, T.bodies ? T.markEachB : 0 ) + P.lampSeen.jobPoints - 1 ) / P.lampSeen.jobPoints;
			L.lampSeen.jobs = (unsigned)( T.pixels.size() * L.lampSeen.jobsEach );
			// mrt-199: in their own order
			std::vector<unsigned> order;
			order.reserve( L.lampSeen.jobs );
			for( unsigned q : imageZ( T, w ) ) for( int r = 0; r < L.lampSeen.jobsEach; r++ ) order.push_back( q * L.lampSeen.jobsEach + r );
			CUDA_CHECK( cudaMemcpy( dImageOrder.p, order.data(), order.size() * sizeof( unsigned ), cudaMemcpyHostToDevice ) );
			L.lampSeen.order = dImageOrder.as<unsigned>();  L.lampSeen.orderCount = L.lampSeen.jobs;
			if( !launchImages( L ) ) return false;
			CUDA_CHECK( cudaMemcpy( marks.data(), dImageMarks.p, marks.size(), cudaMemcpyDeviceToHost ) );
			CUDA_CHECK( cudaMemcpy( &imageMarkRays, dImageCounts.as<unsigned long long>() + IMAGE_RAYS, sizeof( imageMarkRays ), cudaMemcpyDeviceToHost ) );
			for( int pixel : T.pixels ) imageMarkPoints += T.marking( T.open[pixel] );
			imageMarkLaunches = imageLaunches;
			const uint64_t found = lampimage::markedCells( T, marks, w );
			lampimage::spread( T, marks, w, h );
			cerr << "lamp images: " << lampimage::markedCells( T, marks, w ) << " of " << T.pixels.size() * T.cells * T.cells << " cells marked (in " << found
				<< " a marking point found a light, the others are beside one), " << imageMarkRays << " rays in " << imageLaunches << " launches, " << (int)( imageMarkMs = ms( tRender ) - tMark ) << " ms" << endl;
			std::vector<unsigned> jr;
			if( !imageJobRays( L.lampSeen.jobs, jr ) ) return false;
			if( !jr.empty() ){
				imageRaysAPoint.assign( T.pixels.size(), 0.0f );
				for( size_t q = 0; q < T.pixels.size(); q++ ){
					double sum = 0.0;
					for( int r = 0; r < L.lampSeen.jobsEach; r++ ) sum += jr[q * L.lampSeen.jobsEach + r];
					imageRaysAPoint[q] = (float)( sum / T.marking( T.open[T.pixels[q]] ) );
				}
			}
		}
		CUDA_CHECK( cudaMemcpy( dImageMarks.p, marks.data(), marks.size(), cudaMemcpyHostToDevice ) );
		imageCellsMarked = lampimage::markedCells( T, marks, w );
		imageMarksHost.swap( marks );
	}
	auto traceImages = [&]() -> bool {
		LaunchParams L = P;
		// mrt-199: the jobs that have points, those of marked cells first (the long ones, which then share warps), each kind in
		//  the order of before, by pixel and cell; a job without points is not dealt and brings 0
		const lampimage::Table& T = B.lampImages;
		const size_t w = (size_t)P.lamp.cam.w;
		const int cc = T.cells * T.cells, parts = L.lampSeen.parts, each = L.lampSeen.jobsEach;
		std::vector<unsigned> order, rest;
		order.reserve( T.pixels.size() * cc );		// (mrt-199: the slots are many more than the jobs listed)
		for( unsigned q : imageZ( T, w ) ){
			const size_t pixel = (size_t)T.pixels[q];
			for( int c = 0; c < cc; c++ ){
				const int mark = imageMarksHost[( pixel % w * T.cells + c % T.cells ) + ( pixel / w * T.cells + c / T.cells ) * ( w * T.cells )];
				const int count = T.inCell( mark, T.open[pixel] );
				for( int r = 0; r < parts; r++ ) if( r * L.lampSeen.jobPoints < count ) ( mark & lampimage::MARK_FULL ? order : rest ).push_back( (unsigned)( q * each + c * parts + r ) );
			}
		}
		cerr << "gpu: lamp images: " << order.size() << " jobs of cells marked by a lamp through glass or a mirror, then " << rest.size() << " others, of " << L.lampSeen.jobs << ", pixels in Z order, "
			<< "each lane the next" << endl;
		order.insert( order.end(), rest.begin(), rest.end() );
		if( !imageRaysAPoint.empty() ){		// the costliest first, in buckets of 2x, each in the order above
			std::vector<std::pair<int, unsigned>> key( order.size() );
			int most = 0;
			for( size_t i = 0; i < order.size(); i++ ){
				const unsigned jb = order[i], q = jb / each;
				const int c = (int)( jb % each ) / parts, r = (int)( jb % each ) % parts;
				const size_t pixel = (size_t)T.pixels[q];
				const int count = T.inCell( imageMarksHost[( pixel % w * T.cells + c % T.cells ) + ( pixel / w * T.cells + c / T.cells ) * ( w * T.cells )], T.open[pixel] );
				const double cost = (double)std::min( L.lampSeen.jobPoints, count - r * L.lampSeen.jobPoints ) * imageRaysAPoint[q];
				const int b = cost < 1.0 ? 0 : 1 + (int)std::log2( cost );
				key[i] = { -b, jb };
				most = std::max( most, b );
			}
			std::stable_sort( key.begin(), key.end(), []( const std::pair<int, unsigned>& x, const std::pair<int, unsigned>& y ){ return x.first < y.first; } );
			for( size_t i = 0; i < order.size(); i++ ) order[i] = key[i].second;
			cerr << "gpu: lamp images: the counting jobs the costliest first (their points x the rays of their pixel's marking points; the first about 2^"
				<< most - 1 << " rays)" << endl;
		}
		CUDA_CHECK( cudaMemcpy( dImageOrder.p, order.data(), order.size() * sizeof( unsigned ), cudaMemcpyHostToDevice ) );
		L.lampSeen.order = dImageOrder.as<unsigned>();  L.lampSeen.orderCount = (unsigned)order.size();
		CUDA_CHECK( cudaMemset( dImagePixSum.p, 0, dImagePixSum.bytes ) );
		if( dImageTurn.p ) CUDA_CHECK( cudaMemset( dImageTurn.p, 0, dImageTurn.bytes ) );
		L.lampSeen.jobRays = nullptr;		// (only the marking jobs' are read)
		if( !launchImages( L ) ) return false;
		imagePic.assign( numPix, gmVector3() );
		// mrt-199: the pixels' sums in fixed point (2^-32): the same whatever the jobs and their order
		std::vector<unsigned long long> sum( B.lampImages.pixels.size() * 3 );
		CUDA_CHECK( cudaMemcpy( sum.data(), dImagePixSum.p, dImagePixSum.bytes, cudaMemcpyDeviceToHost ) );
		for( size_t q = 0; q < B.lampImages.pixels.size(); q++ )
			imagePic[B.lampImages.pixels[q]] = gmVector3( sum[3 * q] * 0x1p-32, sum[3 * q + 1] * 0x1p-32, sum[3 * q + 2] * 0x1p-32 );
		if( dImageTurn.p ){		// mrt-211: 1 - F stays (Scene::lampImagePixel), the rest is where the glare sent it (mray.cc joinLampImages)
			std::vector<unsigned long long> turned( B.lampImages.open.size() * 3 );
			CUDA_CHECK( cudaMemcpy( turned.data(), dImageTurn.p, dImageTurn.bytes, cudaMemcpyDeviceToHost ) );
			for( size_t i = 0; i < imagePic.size(); i++ )
				imagePic[i] = imagePic[i] * ( B.lampImages.turn ? 1.0 - camIn.glareF : 1.0 ) + gmVector3( (double)turned[3 * i], (double)turned[3 * i + 1], (double)turned[3 * i + 2] ) * B.lampImages.turnUnit;
		}
		return true;
	};
	unsigned long long camLaunches = 0;
	double camMs = 0.0, camLongest = 0.0;
	// one camera sample of every pixel, band by band; after( L ) after each. Or (mrt-209) of the pixels in L.noise.list, by
	//  rows of the list, whose bands have a height of their own: these are the costly pixels. So have the glare's first
	//  pass's, which have no lamp paths to look for
	LaunchSize camSize, listSize, aimSize, takeSize;
	unsigned long long listLaunches = 0;
	bool listLed = false;
	camSize.start( mostMs, P.adaptive || P.noiseMode ? fewMs : 0.0, rowBand, 8, maxBand );		// (those two finish pixels early: no two passes are alike)
	listSize.start( mostMs, fewMs, rowBand, 8, maxBand );		// (nor are two lists)
	takeSize.start( mostMs, fewMs, rowBand, 8, maxBand );		// (the second of two walks: few samples a row)
	aimSize.start( mostMs, 0.0, rowBand, 8, maxBand );
	auto launchRows = [&]( LaunchParams& L, auto&& after ) -> bool {
		const unsigned rows = L.noise.list ? ( L.noise.listed + camIn.numX - 1 ) / camIn.numX : camIn.numY;
		LaunchSize& size = L.merge.walk == WALK_TAKES ? takeSize : L.noise.list ? listSize : L.camAim.hits ? aimSize : camSize;
		const int passes = L.camAim.hits ? optics::aimPassSamples( P.sampleCount ) : L.pilot ? ADAPT_BASE : P.sampleCount;
		const char* const work = L.merge.walk == WALK_TAKES ? "camera paths, those that looked for lamp hits" : L.camAim.hits ? "the glare's first pass" : L.pilot ? "the pilot's camera paths" : L.noise.list ? "camera paths, the noisy pixels' extra ones" : "camera paths";
		if( L.noise.list && L.merge.walk != WALK_TAKES ){		// (where one long path takes the time, a list's launches may be as long as the camera's own)
			size.most = std::max( mostMs, LaunchSize::HARDLY * camSize.usual );
			size.few = std::max( fewMs, 0.5 * camSize.usual );
			if( camSize.settled && !listLed ){ listLed = true;  size.now = std::max( size.now, camSize.now / 4 ); }		// (its pixels are the dearer ones)
		}
		size.begin( rows );
		for( unsigned row = 0; size.more(); row += L.rowCount ){
			if( size.next() > roomBand ){		// (moreRoom: as many as there is room for)
				if( !moreRoom( (unsigned)size.next() ) ) return false;
				if( size.next() > roomBand ){ size.limit( roomBand );  if( row == 0 ) size.begin( rows ); }
			}
			launchRoomIn( L );
			L.rowStart = row;
			L.rowCount = (unsigned)size.next();
			float launchMs = 0.0f;
			if( !timedLaunch( L, pipeline, sbt, camIn.numX, L.rowCount, work, ( L.sampleIndex + (double)row / rows ) / passes, launchMs ) ) return false;
			if( !after( L ) ) return false;
			size.took( launchMs );
			listLaunches += L.noise.list ? 1 : 0;
			camLaunches++;  camMs += launchMs;  camLongest = std::max( camLongest, (double)launchMs );
		}
		size.end( passes - 1 - (int)L.sampleIndex );
		return true;
	};
	auto thinWork = [&](){
		const auto t = clock::now();
		if( thinPic.empty() ) thinPic.assign( numPix, gmVector3() );
		scene.lampThinFinds( thinFinds, thinPic );
		thinDone += thinFinds.size();
		thinFinds.clear();
		thinMs += ms( t );
	};
	// mrt-202: the launch's finds by way of sheets and films behind a lens or with motion; not those of samples that only decide
	auto thinDrain = [&]( bool keep ) -> bool {
		if( !P.lampSeen.thinFinds ) return true;
		unsigned n = 0;
		CUDA_CHECK( cudaMemcpy( &n, dThinCount.p, sizeof( n ), cudaMemcpyDeviceToHost ) );
		if( !n ) return true;
		CUDA_CHECK( cudaMemset( dThinCount.p, 0, dThinCount.bytes ) );
		if( !keep ) return true;
		const size_t had = thinFinds.size(), got = std::min( n, P.lampSeen.thinCap );
		thinLost += n - got;
		thinFinds.resize( had + got );
		CUDA_CHECK( cudaMemcpy( thinFinds.data() + had, dThinFinds.p, got * sizeof( thin::Find ), cudaMemcpyDeviceToHost ) );
		if( thinFinds.size() >= THIN_AT_ONCE ) thinWork();
		return true;
	};
	// mrt-186, `glare_aimed`: the first pass (mray.cc glareFirstPass)
	DevBuf dAimSum, dAimOwn, dAimShare;
	if( aim && glare && camIn.glareAimed ){
		const auto tAim = clock::now();
		std::vector<optics::AimHit> hits;
		aiming = true;
		if( !launchRoom( startBand ) ){ cerr << "gpu: out of device memory (glare_aimed)" << endl;  return false; }
		launchRoomIn( P );
		LaunchParams L = P;
		L.lampSeen.thinFinds = nullptr;		// (it only looks: the light by way of sheets stays in what it sees)
		L.seed = P.seed ^ AIM_SEED;
		L.adaptive = 0;  L.wantAov = 0;
		L.camAim.hits = dAimHits.as<optics::AimHit>();
		AimMap map;
		map.start();
		const int passes = optics::aimPassSamples( P.sampleCount );
		for( int k = 0; k < passes; k++ ){
			L.sampleIndex = k;
			if( !launchRows( L, [&]( const LaunchParams& B ) -> bool {
				const size_t n = (size_t)B.rowCount * camIn.numX;
				hits.resize( std::max( hits.size(), n ) );
				CUDA_CHECK( cudaMemcpy( hits.data(), dAimHits.p, n * sizeof( hits[0] ), cudaMemcpyDeviceToHost ) );
				map.add( hits.data(), n );
				return true;
			} ) ) return false;
		}
		aiming = false;  dAimHits.alloc( 0 );
		map.build();
		if( !dAimSum.upload( map.sum ) || !dAimOwn.upload( map.own ) || !dAimShare.alloc( numPix * sizeof( float ) ) ){
			cerr << "gpu: out of device memory (glare_aimed)" << endl;
			return false;
		}
		CUDA_CHECK( cudaMemset( dAimShare.p, 0, dAimShare.bytes ) );
		if( imaging ){		// mrt-211 (mray.cc glareFirstPass, forgetLight): what this pass found is not in the picture
			unsigned long long c[IMAGE_COUNTS] = {};
			c[IMAGE_RAYS] = imageMarkRays;		// (the marking points', before it)
			CUDA_CHECK( cudaMemcpy( dImageCounts.p, c, sizeof( c ), cudaMemcpyHostToDevice ) );
		}
		P.camAim.sum = dAimSum.as<float>();  P.camAim.own = dAimOwn.as<float>();  P.camAim.share = dAimShare.as<float>();
		cerr << "glare_aimed: a first pass of " << passes << " samples per pixel, " << map.rays << " rays kept, " << (int)ms( tAim ) << " ms" << endl;
	}
	// mrt-181: the joins to the lamps seen through the lens (mray.cc joinLensLamps), added to lensPic
	std::vector<gmVector3> lensPic;
	auto joinLensLamps = [&]( unsigned long long count ) -> bool {
		CUDA_CHECK( cudaMemset( dLensOut.p, 0, dLensOut.bytes ) );
		const unsigned long long total = scene.lensLampJoins( count * numPix );
		LaunchParams L = P;
		GpuLensLamps& T = L.lensLamps;
		T.unit = (float)scene.lensLampUnit( (double)total );
		scene.lensLampShift( P.seed, T.shift );
		T.joining = 1;
		sbt.raygenRecord = dRgLamps.dptr();
		size_t stretch = 1 << 18;		// joins a launch, as lampStretch
		for( unsigned long long at = 0; at < total; ){
			const unsigned long long w = std::min<unsigned long long>( stretch, total - at );
			float launchMs = 0.0f;
			T.first = at;
			if( !timedLaunch( L, pipeline, sbt, (unsigned)w, 1, "the lamps' joins to the lens", (double)at / (double)total, launchMs ) ) return false;
			at += w;
			if( launchMs > mostMs && stretch > 1024 ) stretch /= 2;
			else if( launchMs < fewMs && w == stretch && stretch < ( (size_t)1 << 28 ) ) stretch *= 2;
		}
		sbt.raygenRecord = dRg.dptr();
		std::vector<long long> sums( numPix * 3 );
		CUDA_CHECK( cudaMemcpy( sums.data(), dLensOut.p, dLensOut.bytes, cudaMemcpyDeviceToHost ) );
		lensPic.resize( numPix );
		const double scale = (double)T.unit / (double)total;
		for( size_t i = 0; i < numPix; i++ )
			lensPic[i] = gmVector3( (double)sums[3 * i], (double)sums[3 * i + 1], (double)sums[3 * i + 2] ) * scale;
		return true;
	};
	// mrt-202: a ray's wavelengths in the pixels they land in (LaunchParams::lensWide)
	DevBuf dWideOut;
	double wideUnit = 0.0;
	if( camIn.lensWide ){
		// one step: a pixel may reach 2^20 times the brightest light's radiance before its 63 bits are full
		double top = B.lightTop;
		for( const GpuEmitter& e : B.emitters ) top = std::max( top, (double)std::max( e.emission.x, std::max( e.emission.y, e.emission.z ) ) );
		for( const float3& c : { P.bgBottom, P.bgTop } ) top = std::max( top, (double)std::max( c.x, std::max( c.y, c.z ) ) );
		wideUnit = ( top > 0.0 ? top : 1.0 ) * P.sampleCount * std::ldexp( 1.0, -43 );
		if( !dWideOut.alloc( numPix * 3 * sizeof( long long ) ) ){ cerr << "gpu: out of device memory (the lens's colours)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dWideOut.p, 0, dWideOut.bytes ) );
		P.lensWide.out = dWideOut.as<long long>();  P.lensWide.unit = (float)wideUnit;
	}
	// mrt-209 (noise_samples.h): each pass, 1 to rule.most samples a pixel by the noise around it in the passes before
	noise::Plan more;
	DevBuf dMoreCount, dMoreList, dMoreFirst, dMoreHad;
	std::vector<float4> moreFirst, moreSecond, moreSum, moreNow;	// each pixel's first sample of the pass; its second, where all take two; the sums before that one and after
	std::vector<unsigned> moreListed;			// [s]: the pixels that take more than s samples, the first so many of the list
	double moreMs = 0.0;
	if( opt.noise.most > 1 && !P.noiseMode && !P.adaptive ){
		more.begin( (int)camIn.numX, (int)camIn.numY, P.sampleCount, opt.noise );
		if( !dMoreCount.alloc( numPix ) || !dMoreList.alloc( numPix * sizeof( unsigned ) ) || !dMoreFirst.alloc( numPix * sizeof( float4 ) ) || !dMoreHad.alloc( numPix * sizeof( unsigned ) ) ){ cerr << "gpu: out of device memory (noise samples)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dMoreCount.p, 1, numPix ) );
		P.noise.count = dMoreCount.as<unsigned char>();
		P.noise.first = dMoreFirst.as<float4>();
		CUDA_CHECK( cudaMemset( dMoreHad.p, 0, dMoreHad.bytes ) );
		P.noise.had = dMoreHad.as<unsigned>();  P.noise.extras = noise::extrasMost( more.rule, P.sampleCount );
		moreFirst.resize( numPix );
	}
	// the plan's counts and their list to the card
	auto moreSend = [&]() -> bool {
		const int most = more.rule.most;
		std::vector<unsigned> at( most + 1, 0 ), list( numPix );		// the longest counts first, each kind in the picture's order
		std::vector<unsigned char> count( numPix );
		for( size_t i = 0; i < numPix; i++ ) at[count[i] = (unsigned char)more.samples( i )]++;
		moreListed.assign( most, 0 );
		for( int s = most - 1; s >= 1; s-- ) moreListed[s] = at[s + 1] + ( s + 1 < most ? moreListed[s + 1] : 0 );
		for( int c = 1; c <= most; c++ ) at[c] = c < most ? moreListed[c] : 0;
		for( size_t i = 0; i < numPix; i++ ) list[at[count[i]]++] = (unsigned)i;
		CUDA_CHECK( cudaMemcpy( dMoreCount.p, count.data(), numPix, cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( dMoreList.p, list.data(), numPix * sizeof( unsigned ), cudaMemcpyHostToDevice ) );
		cerr << "gpu: noise samples: from pass " << more.done << " on " << more.perPass() << " a pixel on average, " << 100.0 * more.atMost() << "% take " << most << endl;
		return true;
	};
	// the pass is made: its first samples to the plan
	auto moreCounts = [&]() -> bool {
		if( !more.asks() ){ more.idle();  return true; }
		const auto t = clock::now();
		CUDA_CHECK( cudaMemcpy( moreFirst.data(), dMoreFirst.p, dMoreFirst.bytes, cudaMemcpyDeviceToHost ) );
		const bool two = more.pair();
		const bool changed = more.add( [&]( size_t i, float* c ){ c[0] = moreFirst[i].x;  c[1] = moreFirst[i].y;  c[2] = moreFirst[i].z; },
			[&]( size_t i, float* c ){ c[0] = moreSecond[i].x;  c[1] = moreSecond[i].y;  c[2] = moreSecond[i].z; } );
		if( ( changed || two != more.pair() ) && !moreSend() ) return false;
		moreMs += ms( t );
		return true;
	};
	// mrt-195 (pieces.h): the light of the passes since the last piece, saved as one; then the sums start again at 0
	int pieceOf = -1, passesMade = 0;		// the piece being made; the passes traced here (the reports')
	double piecesMs = 0.0;
	auto savePiece = [&]() -> bool {
		const auto t = clock::now();
		const int passes = opt.pieces->to( pieceOf ) - opt.pieces->from( pieceOf );
		std::vector<float4> sum( numPix );
		CUDA_CHECK( cudaMemcpy( sum.data(), dAccum.p, dAccum.bytes, cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemset( dAccum.p, 0, dAccum.bytes ) );
		std::vector<long long> wide( P.lensWide.out ? numPix * 3 : 0 );
		if( P.lensWide.out ){
			CUDA_CHECK( cudaMemcpy( wide.data(), dWideOut.p, dWideOut.bytes, cudaMemcpyDeviceToHost ) );
			CUDA_CHECK( cudaMemset( dWideOut.p, 0, dWideOut.bytes ) );
		}
		if( merging ){
			if( !lampRead( (unsigned long long)passes * mergeEach ) ) return false;
			CUDA_CHECK( cudaMemset( dLampOut.p, 0, dLampOut.bytes ) );
		}
		std::vector<gmVector3> piece( numPix );
		for( size_t i = 0; i < numPix; i++ ){
			const double n = sum[i].w > 0.0f ? sum[i].w : 1.0;
			piece[i] = gmVector3( sum[i].x / n, sum[i].y / n, sum[i].z / n );
			if( !wide.empty() ) piece[i] += gmVector3( (double)wide[3 * i], (double)wide[3 * i + 1], (double)wide[3 * i + 2] ) * ( (double)P.lensWide.unit / passes );
			if( merging ) piece[i] += lampPic[i];
		}
		if( !opt.pieces->save( pieceOf, piece ) ) return false;
		if( more.on() && pieceOf + 1 < opt.pieces->count() ){		// (mrt-223: what the next piece's counts hang on)
			pieces::Set::Counts had( numPix ), places( P.places.num, P.places.num + nearjoin::LISTS );
			CUDA_CHECK( cudaMemcpy( had.data(), dMoreHad.p, dMoreHad.bytes, cudaMemcpyDeviceToHost ) );
			if( !opt.pieces->savePlan( pieceOf + 1, more, had, places ) ) return false;
		}
		piecesMs += ms( t );
		cerr << "pieces: " << opt.pieces->path( pieceOf ) << " saved" << endl;
		return true;
	};
	if( opt.pieces && ( P.adaptive || P.noiseMode || P.filmCells || opt.wantAov || ( P.lamp.on && !merging ) ) ){
		cerr << "gpu: --pieces: not with adaptive or noise-target sampling, film grains, AOVs or lamp paths without merging" << endl;
		return false;
	}
	int goOn = 0;		// mrt-223: with noise samples the pieces are made in their order, from this one on (pieces.h)
	if( opt.pieces && more.on() ){
		pieces::Set::Counts had( numPix, 0 ), places( nearjoin::LISTS, 0 );
		goOn = opt.pieces->goOn( more, had, places );
		if( goOn > 0 && goOn < opt.pieces->count() ){
			if( !moreSend() ) return false;
			CUDA_CHECK( cudaMemcpy( dMoreHad.p, had.data(), dMoreHad.bytes, cudaMemcpyHostToDevice ) );
			for( int l = 0; l < nearjoin::LISTS; l++ ) P.places.num[l] = places[l];
		}
	}
	const double takenBefore = more.taken;
	size_t active = numPix;
	double sampled = 0.0;		// noise mode: samples taken, all pixels
	// adaptive: launches 0 .. ADAPT_BASE-1 are the pilot, then the pixels' own samples 0 ..
	const int pilotN = P.adaptive ? ADAPT_BASE : 0;
	const unsigned long long seed = P.seed;
	if( merging ){		// (traceLamps' start: the lamp paths' picture grows pass by pass)
		CUDA_CHECK( cudaMemset( dLampOut.p, 0, dLampOut.bytes ) );
		P.lamp.unit = (float)scene.lampUnit( (double)( (unsigned long long)P.sampleCount * mergeEach ) );
	}
	// a pass's camera samples: one of every pixel, and the extra ones (mrt-209): a launch for the first of every pixel that takes one, one for
	//  the second, .. walk: CameraWalk; in the second of two walks only the samples that looked for lamp hits go, each in its launch
	auto camera = [&]( int walk ) -> bool {
		LaunchParams L = P;
		L.merge.walk = walk;  L.merge.sample = 0;
		if( more.on() && walk != WALK_TAKES ){
			CUDA_CHECK( cudaMemset( dMoreFirst.p, 0, dMoreFirst.bytes ) );
			if( more.pair() ) moreSecond.assign( numPix, make_float4( 0.0f, 0.0f, 0.0f, 0.0f ) );
		}
		if( !launchRows( L, [&]( const LaunchParams& ){ return thinDrain( !P.pilot ); } ) ) return false;
		if( !more.on() ) return true;
		for( int s = 1; s < (int)moreListed.size() && moreListed[s] > 0; s++ ){
			L.seed = noise::extraSeed( P.seed );
			L.noise.list = dMoreList.as<unsigned>();  L.noise.listed = moreListed[s];  L.noise.seed = P.seed;
			L.merge.sample = s;
			const bool two = s == 1 && more.pair();		// (what this launch adds to the sums is each pixel's second sample, over its count)
			if( two ){
				moreSum.resize( numPix );  moreNow.resize( numPix );
				CUDA_CHECK( cudaMemcpy( moreSum.data(), dAccum.p, dAccum.bytes, cudaMemcpyDeviceToHost ) );
			}
			if( !launchRows( L, [&]( const LaunchParams& ){ return thinDrain( true ); } ) ) return false;
			if( two ){
				CUDA_CHECK( cudaMemcpy( moreNow.data(), dAccum.p, dAccum.bytes, cudaMemcpyDeviceToHost ) );
				for( size_t i = 0; i < numPix; i++ ){
					const float m = (float)more.samples( i );
					moreSecond[i].x += m * ( moreNow[i].x - moreSum[i].x );  moreSecond[i].y += m * ( moreNow[i].y - moreSum[i].y );  moreSecond[i].z += m * ( moreNow[i].z - moreSum[i].z );
				}
			}
		}
		return true;
	};
	for( int j = 0; j < pilotN + P.sampleCount; j++ ){
		const int k = j < pilotN ? j : j - pilotN;
		if( opt.pieces && k % opt.pieces->each == 0 ) pieceOf = ( more.on() ? k / opt.pieces->each < goOn : opt.pieces->have( k / opt.pieces->each ) ) ? -1 : k / opt.pieces->each;
		if( opt.pieces && pieceOf < 0 ) continue;		// (on disk)
		passesMade++;
		P.sampleIndex = k;
		P.pilot = j < pilotN;
		P.seed = P.pilot ? opt.pilotSeed : seed;
		if( merging && !mergePass( k, camera ) ) return false;
		// noise mode: at 16, 32, 64 ... the error test (mray.cc noiseRound) decides who goes on
		if( P.noiseMode && k >= 16 && ( k & ( k - 1 ) ) == 0 ){
			if( !noiseRoundGpu( dDec, dDecA, dRefine, camIn.numX, camIn.numY, opt.noiseTarget, active ) ) return false;
			if( active == 0 ) break;
		}
		if( P.noiseMode ) sampled += (double)active;
		if( P.adaptive && j == pilotN ){
			if( !refineFlags( dAccum, dLo, dHi, dSq, dRefine, camIn.numX, camIn.numY, opt.threshold, refined ) )
				return false;
			// the pilot only decides: none of it stays in the image
			CUDA_CHECK( cudaMemset( dAccum.p, 0, dAccum.bytes ) );
			if( aovPix ){
				CUDA_CHECK( cudaMemset( dAlb.p, 0, dAlb.bytes ) );
				CUDA_CHECK( cudaMemset( dNor.p, 0, dNor.bytes ) );
				CUDA_CHECK( cudaMemset( dInk.p, 0, dInk.bytes ) );
			}
			if( P.filmCells ) CUDA_CHECK( cudaMemset( dFilm.p, 0, dFilm.bytes ) );
		}
		// noise mode: the image's sample k, then the decision buffer's (mray.cc noiseTile):
		//  same k and active pixels, the pilot seed, its own sums, no AOVs or film cells
		if( P.noiseMode ){
			LaunchParams L = P;
			if( !launchRows( L, [&]( const LaunchParams& ){ return thinDrain( true ); } ) ) return false;
			L = P;
			L.seed = opt.pilotSeed;
			L.accum = dDec.as<float4>();  L.accumA = dDecA.as<float4>();
			L.wantAov = 0;  L.filmCells = nullptr;
			if( !launchRows( L, [&]( const LaunchParams& ){ return thinDrain( false ); } ) ) return false;
		}
		else if( !camera( P.merge.asked ? WALK_TAKES : WALK_WHOLE ) ) return false;
		if( more.on() && !moreCounts() ) return false;
		if( opt.pieces && k + 1 == opt.pieces->to( pieceOf ) && !savePiece() ) return false;
		int pct = 100 * ( j + 1 ) / ( pilotN + P.sampleCount );
		if( pct / 25 != lastPct / 25 ){ cerr << "gpu render: " << pct << "%" << endl;  lastPct = pct; }
	}
	P.seed = seed;
	const double tCamera = ms( tRender );
	const double perPixel = more.on() ? ( more.taken - takenBefore ) / (double)numPix : opt.pieces ? passesMade : P.sampleCount;		// (samples, for the reports)
	if( opt.pieces ) cerr << "pieces: " << passesMade << " of " << P.sampleCount << " passes made now, the others were on disk; reading back and saving " << (int)piecesMs << " ms" << endl;
	if( more.on() ) cerr << "gpu: noise samples: " << perPixel << " a pixel on average in " << passesMade << " passes, at most " << more.rule.most
		<< " a pass, for a grain of " << more.rule.goal << "; the counting " << (int)moreMs << " ms" << endl;
	if( P.lamp.on && !opt.pieces && !( merging ? lampRead( (unsigned long long)P.sampleCount * mergeEach ) : traceLamps( P.sampleCount ) ) ) return false;
	if( merging && passesMade ){
		unsigned long long c[MERGE_COUNTS];
		CUDA_CHECK( cudaMemcpy( c, dMergeCounts.p, sizeof( c ), cudaMemcpyDeviceToHost ) );
		const double n = (double)numPix * perPixel, asked = (double)c[MERGE_ASKED];
		cerr << "gpu merge: rad " << scene.merges.c0 << " pixel widths at the first pass, " << scene.merges.c0 * std::pow( (double)P.sampleCount, -1.0 / 6.0 ) << " at the last; "
			<< (double)mergeKept / passesMade << " lamp hits kept a pass, " << asked / n << " of the camera's samples looked, "
			<< ( asked > 0.0 ? (double)c[MERGE_TAKEN] / asked : 0.0 ) << " hits taken a look, of " << ( asked > 0.0 ? (double)c[MERGE_TRIED] / asked : 0.0 )
			<< " in " << ( asked > 0.0 ? (double)c[MERGE_CELLS] / asked : 0.0 ) << " cells" << endl;
		cerr << "gpu merge: where a walk through wax comes out: " << (double)c[MERGE_WAX_ASKED] / n
			<< " of the camera's samples looked, " << ( c[MERGE_WAX_ASKED] ? (double)c[MERGE_WAX_TAKEN] / (double)c[MERGE_WAX_ASKED] : 0.0 ) << " hits taken a look" << endl;
		cerr << "gpu merge: past narrow surfaces, at the path's widest" << ": "
			<< (double)c[MERGE_LATER_ASKED] / n << " looks a camera sample, " << ( c[MERGE_LATER_ASKED] ? (double)c[MERGE_LATER_TAKEN] / (double)c[MERGE_LATER_ASKED] : 0.0 ) << " hits taken a look" << endl;
		if( scene.isSpectralOn() ) cerr << "gpu lamp paths: with spectra, met a pass: metal or layers " << (double)c[MERGE_LANES_LAYER] / passesMade << ", wax or skin " << (double)c[MERGE_LANES_BODY] / passesMade
			<< ", dyes that gave out light " << (double)c[MERGE_LANES_DYE] / passesMade << ", fog or volumes " << (double)c[MERGE_LANES_FOG] / passesMade << ", dispersive glass " << (double)c[MERGE_LANES_RAINBOW] / passesMade << endl;		// (mrt-202, LampLaneCounts)
		cerr << "gpu merge: the store: " << P.merge.cap << " hits, " << ( dMergeHits.bytes + dMergeHead.bytes + dMergeLanes.bytes ) / ( 1024 * 1024 ) << " MiB" << ( P.merge.asked ? ", of the hits near the camera's looks alone" : "" ) << ", enlarged " << mergeGrown
			<< " times; the passes' lamp paths " << (long long)mergeMs << " ms" << endl;
		// (what can be told from here. The looks into the store and the near join's rays are inside the camera's launches)
		cerr << "gpu merge: times: the lamp paths, their hits put in the store as they go, " << mergeMs << " ms, of it " << againMs << " ms a second time for a larger store; the store emptied and enlarged "
			<< storeMs << " ms; the near join's places put in order " << placesMs << " ms; the fog's trees " << fogMs << " ms" << endl;
		cerr << "gpu: launch size, lamp paths: " << pathSize.say( 1.0 / scene.lampPathsEach(), "paths" ) << endl;
		if( P.fogRays.on ) cerr << "gpu merge: in the fog and the volumes, along whole rays behind highlights" << ": " << (double)c[MERGE_RAYS_ASKED] / n << " looks a camera sample, "
			<< ( c[MERGE_RAYS_ASKED] ? (double)c[MERGE_RAYS_TAKEN] / (double)c[MERGE_RAYS_ASKED] : 0.0 ) << " hits taken a look, of " << (double)fogKept / passesMade << " kept a pass, at most " << fogMost
			<< "; the trees took " << (long long)fogMs << " ms" << endl;
		if( P.places.ask > 0.0f ) cerr << "gpu merge: first points close to the eye: " << (double)placesKept[nearjoin::EVEN] / passesMade << " lit places on matt surfaces and in fog and " << (double)placesKept[nearjoin::OTHER] / passesMade << " on others kept a pass (" << ( dPlaces.bytes + dPlacePath.bytes + dPlaceOrder.bytes + dPlaceLanes.bytes ) / ( 1024 * 1024 )
			<< " MiB), " << (double)c[MERGE_NEAR_ASKED] / n << " joins tried a camera sample, " << ( c[MERGE_NEAR_ASKED] ? (double)c[MERGE_NEAR_LIT] / (double)c[MERGE_NEAR_ASKED] : 0.0 ) << " of those brought light" << endl;
		else cerr << "gpu merge: first points close to the eye are not joined to lit places (it needs lamp paths)" << endl;
	}
	// mrt-195: made once a picture: with pieces a file of its own
	const bool once = !opt.pieces || !opt.pieces->have( -1 );
	if( once && B.lensLamps.on && !joinLensLamps( P.sampleCount ) ) return false;
	const double tLamps = ms( tRender );
	if( once && imaging ){		// (lampImageReport)
		if( !traceImages() ) return false;
		unsigned long long c[IMAGE_COUNTS];
		CUDA_CHECK( cudaMemcpy( c, dImageCounts.p, dImageCounts.bytes, cudaMemcpyDeviceToHost ) );
		const double n = P.lampSeen.n * 1024.0;
		cerr << "lamp images: the lamps' light through glass alone, unweighted: by the camera's paths " << c[IMAGE_BY_CAMERA] / n << " (" << c[IMAGE_FINDS] << " finds), by the points "
			<< c[IMAGE_BY_POINTS] / 1048576.0 << " (" << c[IMAGE_HITS] << "); in pixels without points " << c[IMAGE_MISSED] / n << " (" << c[IMAGE_MISSES] << " finds, " << c[IMAGE_STRONG] << " of them over the limit)" << endl;
		cerr << "gpu: lamp images: " << c[IMAGE_RAYS] - imageMarkRays << " rays in " << imageLaunches - imageMarkLaunches << " launches of " << imageLanes << " lanes, " << (int)( ms( tRender ) - tLamps )
			<< " ms; the marking points before the camera's samples: " << imageMarkRays << " rays in " << imageMarkLaunches << " launches, " << (int)imageMarkMs << " ms" << endl;
		// mrt-193: the ways that hold a sharp mirror share (not in the line above), then both kinds as they are in the picture
		cerr << "lamp images: the lamps' light by a sharp mirror share, with glass or without, unweighted: by the camera's paths " << c[IMAGE_BY_CAMERA_M] / n << " (" << c[IMAGE_FINDS_M]
				<< " finds), by the points " << c[IMAGE_BY_POINTS_M] / 1048576.0 << " (" << c[IMAGE_HITS_M] << ")" << endl;
		if( P.lampSeen.bodies )
			cerr << "lamp images: all light by a narrow lobe of a metal, a coat, a plastic or a highlight, in marked cells: by the points unweighted " << c[IMAGE_BY_POINTS_B] / 4294967296.0 << " (" << c[IMAGE_HITS_B]
				<< "), with their weights " << c[IMAGE_POINTS_WEIGHED_B] / 4294967296.0 << "; the rest of it by the camera's bounce and light samples" << endl;
		if( P.lampSeen.skyLeast > 0.0f )
			cerr << "lamp images: the environment map by those ways, unweighted: by the camera's paths " << c[IMAGE_BY_CAMERA_S] / 4294967296.0 << " (" << c[IMAGE_FINDS_S]
				<< " finds), by the points " << c[IMAGE_BY_POINTS_S] / 4294967296.0 << " (" << c[IMAGE_HITS_S] << ")" << endl;
		if( B.lampImages.glow )
			cerr << "lamp images: glowing surfaces by those ways, unweighted: by the camera's paths " << c[IMAGE_BY_CAMERA_G] / 4294967296.0 << " (" << c[IMAGE_FINDS_G]
				<< " finds), by the points " << c[IMAGE_BY_POINTS_G] / 4294967296.0 << " (" << c[IMAGE_HITS_G] << ")" << endl;
		if( P.lampSeen.glare )		// mrt-211
			cerr << "lamp images: of all of it, turned by the glare by over 5 degrees, unweighted: by the camera's paths " << c[IMAGE_BY_CAMERA_T] / 4294967296.0 << ", by the points "
				<< c[IMAGE_BY_POINTS_T] / 4294967296.0 << "; " << c[IMAGE_PARTS] << " parts given out (" << (double)c[IMAGE_PARTS] / std::max( 1ull, c[IMAGE_RAYS] - imageMarkRays )
				<< " for each of the counting points' rays), " << c[IMAGE_PARTS_LOST] << " of them outside the picture, " << c[IMAGE_PARTS_CUT] << " finds in the most parts there may be ("
				<< lampimage::TURN_MOST << ")" << endl;
		// (all kinds, as the CPU's line: mrt-203)
		//  And the points' picture as it is added below: under glare the sums above take 1 - F and the turned parts' steps for granted
		double pictured = 0.0;
		for( const gmVector3& v : imagePic ) pictured += ( v[0] + v[1] + v[2] ) / 3.0;
		const double camWeighed = c[IMAGE_CAM_WEIGHED] / ( n * 1024.0 ) + c[IMAGE_CAM_WEIGHED_F] / 4294967296.0, pointsWeighed = c[IMAGE_POINTS_WEIGHED] / 1048576.0 + c[IMAGE_POINTS_WEIGHED_F] / 4294967296.0;
		cerr << "lamp images: the same with their weights: the camera's " << camWeighed << " + the points' " << pointsWeighed << " = " << camWeighed + pointsWeighed << ", against "
			<< ( c[IMAGE_BY_POINTS] + c[IMAGE_BY_POINTS_M] ) / 1048576.0 + ( c[IMAGE_BY_POINTS_S] + c[IMAGE_BY_POINTS_G] ) / 4294967296.0 << "; summed over their picture itself, the points' " << pictured << endl;
		// mrt-193: the cells, as Scene::lampImageReport
		const lampimage::Table& T = B.lampImages;
		const double cellsAll = (double)T.pixels.size() * T.cells * T.cells, all = (double)T.pixels.size() * T.points;
		const double marked = imageCellsMarked / cellsAll;
		unsigned long long counting = 0;
		for( int pixel : T.pixels ){		// (by its kind: Table::inCell)
			const size_t w = (size_t)P.lamp.cam.w, x = pixel % w, y = pixel / w;
			for( int i = 0; i < T.cells * T.cells; i++ )
				counting += T.inCell( imageMarksHost[( x * T.cells + i % T.cells ) + ( y * T.cells + i / T.cells ) * ( w * T.cells )], T.open[pixel] );
		}
		cerr << "lamp images: " << imageCellsMarked << " of " << (unsigned long long)cellsAll << " cells marked (" << marked << "); marking points " << imageMarkPoints << " (" << imageMarkRays
			<< " rays), counting points " << counting << " (" << c[IMAGE_RAYS] - imageMarkRays << " rays): " << ( imageMarkPoints + counting ) / all << " of the " << (unsigned long long)all
			<< " points of full cells" << endl;
	}
#ifdef MRT_STEP_CLOCK
	if( !stepSay() ) return false;
#endif
	cerr << "gpu: launch size, the camera's: " << camSize.say( camIn.numX, "rows" ) << endl;
	if( listLaunches ) cerr << "gpu: launch size, the noisy pixels' extra samples: " << listSize.say( camIn.numX, "rows" ) << endl;
	if( dJoinCounts.p ){
		cerr << "gpu: camera paths " << (int)( tCamera - imageMarkMs ) << " ms, lamp paths " << (int)( tLamps - tCamera ) << " ms; the camera's in " << camLaunches << " launches of up to "
			<< roomMost << " rows, " << (long long)camMs << " ms, the longest " << (int)camLongest << " ms" << endl;
		unsigned long long c[JOIN_COUNTS];
		CUDA_CHECK( cudaMemcpy( c, dJoinCounts.p, dJoinCounts.bytes, cudaMemcpyDeviceToHost ) );
		cerr << "gpu: light that is no finite number: " << c[JOIN_BAD_LAMP] << " times from a lamp path, " << c[JOIN_BAD_CAMERA] << " from a camera sample" << endl;
	}
	cudaEventDestroy( e0 );  cudaEventDestroy( e1 );
	clocklog::mark( "drawn" );
	const double tTrace = ms( tRender );
	if( P.noiseMode )
		cerr << "gpu: noise target " << opt.noiseTarget << ": " << sampled / numPix << " samples per pixel on average (and as many decision samples); "
			<< active << " pixels still going at " << P.sampleCount << endl;
	if( P.adaptive )
		cerr << "gpu: " << refined << " of " << numPix << " pixels (" << ( 100.0 * refined / numPix ) << "%) took all "
			<< P.sampleCount << " samples" << endl;

	if( P.cutPaths ){
		struct { unsigned paths; float left; } cut = { 0, 0.0f };
		CUDA_CHECK( cudaMemcpy( &cut, dCut.p, dCut.bytes, cudaMemcpyDeviceToHost ) );
		if( cut.paths )
			cerr << "gpu: warning: " << cut.paths << " paths were cut at the safety limit of " << RenderSettings::PATH_SAFETY
				<< " vertices; they still carried a throughput of " << cut.left / cut.paths << " on average, and where they are part of the picture that light is missing" << endl;
	}
	if( P.media.beerCut ){
		unsigned n[2] = { 0, 0 };
		CUDA_CHECK( cudaMemcpy( n, dBeerCut.p, sizeof( n ), cudaMemcpyDeviceToHost ) );
		if( n[0] || n[1] )
			cerr << "gpu: warning: " << n[0] << " searches for the glasses round a point stopped at their 64th face, " << n[1]
				<< " at 16 glasses entered at once: a glass whose far side lies behind that is not known there, and what it absorbs is missing" << endl;
	}

	if( opt.pieces ){
		if( once ){
			std::vector<gmVector3> still( numPix, gmVector3( 0, 0, 0 ) );
			for( size_t i = 0; i < numPix; i++ ){
				if( imaging ) still[i] += imagePic[i];
				if( scene.lampThinOn() ) still[i] += scene.lampThinPicture()[i];		// mrt-202
				if( B.lensLamps.on ) still[i] += lensPic[i];
			}
			if( !opt.pieces->save( -1, still ) ) return false;
		}
		if( !opt.pieces->picture( image ) ) return false;
		if( more.on() ) opt.pieces->dropPlans();
		cerr << "gpu: traced in " << (int)tTrace << " ms (" << ( (double)numPix * perPixel / ( tTrace * 1e3 ) )
			<< " M samples/s); total on the GPU " << (int)ms( t0 ) << " ms" << endl;
		return true;
	}

	// back into mray's buffers
	std::vector<float4> acc( numPix ), alb, nor;
	std::vector<float> ink;
	CUDA_CHECK( cudaMemcpy( acc.data(), dAccum.p, dAccum.bytes, cudaMemcpyDeviceToHost ) );
	if( P.filmCells )
		CUDA_CHECK( cudaMemcpy( opt.filmSamples->cells.data(), dFilm.p, dFilm.bytes, cudaMemcpyDeviceToHost ) );
	if( opt.wantAov ){
		alb.resize( numPix );  nor.resize( numPix );
		CUDA_CHECK( cudaMemcpy( alb.data(), dAlb.p, dAlb.bytes, cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemcpy( nor.data(), dNor.p, dNor.bytes, cudaMemcpyDeviceToHost ) );
		ink.resize( numPix );
		CUDA_CHECK( cudaMemcpy( ink.data(), dInk.p, dInk.bytes, cudaMemcpyDeviceToHost ) );
	}
	std::vector<long long> wide;		// mrt-202
	if( P.lensWide.out ){
		wide.resize( numPix * 3 );
		CUDA_CHECK( cudaMemcpy( wide.data(), dWideOut.p, dWideOut.bytes, cudaMemcpyDeviceToHost ) );
	}
	if( P.lampSeen.thinFinds ){
		thinWork();
		scene.lampThinReport();
		cerr << "gpu: lamp images, sheets and films: " << thinDone << " finds of the camera's given their part by the CPU, " << (int)thinMs << " ms" << endl;
		if( thinLost ) cerr << "gpu: lamp images, sheets and films: WARNING: " << thinLost << " finds did not fit and are missing in the picture" << endl;
	}
	image.assign( numPix, gmVector3() );
	for( size_t i = 0; i < numPix; i++ ){
		const double n = acc[i].w > 0.0f ? acc[i].w : 1.0;
		image[i] = gmVector3( acc[i].x / n, acc[i].y / n, acc[i].z / n );
		if( !wide.empty() ) image[i] += gmVector3( (double)wide[3 * i], (double)wide[3 * i + 1], (double)wide[3 * i + 2] ) * ( (double)P.lensWide.unit / P.sampleCount );
		if( P.lamp.on ) image[i] += lampPic[i];
		if( imaging ) image[i] += imagePic[i];
		if( scene.lampThinOn() ) image[i] += scene.lampThinPicture()[i];		// mrt-202
		if( !thinPic.empty() ) image[i] += thinPic[i] / n;
		if( B.lensLamps.on ) image[i] += lensPic[i];
		if( opt.wantAov ){
			aovAlbedo[i] = gmVector3( alb[i].x / n, alb[i].y / n, alb[i].z / n );
			aovNormal[i] = gmVector3( nor[i].x / n, nor[i].y / n, nor[i].z / n );
			aovInk[i] = (float)( ink[i] / n );
		}
	}

	cerr << "gpu: traced in " << (int)tTrace << " ms (" << ( (double)numPix * perPixel / ( tTrace * 1e3 ) )
		<< " M samples/s); total on the GPU " << (int)ms( t0 ) << " ms" << endl;
	return true;
}
