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
#include "shared/photon.h"

#include <cstddef>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>

#include "scene.h"
#include "guiding.h"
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
// ... and with the code of a switch, for the pictures that use it: MRT_GLASS_SPLIT (mrt-168),
//  MRT_LAMP_WAX (mrt-173), or both; MRT_LAMP_GLOSS (mrt-176) has the wax's too
extern "C" unsigned char mrt_programs_split_ir[], mrt_programs_motion_split_ir[], mrt_programs_wax_ir[],
	mrt_programs_motion_wax_ir[], mrt_programs_split_wax_ir[], mrt_programs_motion_split_wax_ir[];
// ... and MRT_MESH_JOIN (mrt-174), with MRT_GLASS_SPLIT
extern "C" unsigned char mrt_programs_split_join_ir[], mrt_programs_motion_split_join_ir[],
	mrt_programs_split_wax_join_ir[], mrt_programs_motion_split_wax_join_ir[], mrt_programs_split_wax_gloss_join_ir[],
	mrt_programs_motion_split_wax_gloss_join_ir[];
extern "C" unsigned int mrt_programs_split_join_ir_len, mrt_programs_motion_split_join_ir_len,
	mrt_programs_split_wax_join_ir_len, mrt_programs_motion_split_wax_join_ir_len, mrt_programs_split_wax_gloss_join_ir_len,
	mrt_programs_motion_split_wax_gloss_join_ir_len;
extern "C" unsigned int mrt_programs_split_ir_len, mrt_programs_motion_split_ir_len, mrt_programs_wax_ir_len,
	mrt_programs_motion_wax_ir_len, mrt_programs_split_wax_ir_len, mrt_programs_motion_split_wax_ir_len;
extern "C" unsigned char mrt_programs_wax_gloss_ir[], mrt_programs_motion_wax_gloss_ir[], mrt_programs_split_wax_gloss_ir[],
	mrt_programs_motion_split_wax_gloss_ir[];
extern "C" unsigned int mrt_programs_wax_gloss_ir_len, mrt_programs_motion_wax_gloss_ir_len, mrt_programs_split_wax_gloss_ir_len,
	mrt_programs_motion_split_wax_gloss_ir_len;

// ... and MRT_LAMP_ALL (mrt-180, `lamp_paths_everywhere`), with all of those
extern "C" unsigned char mrt_programs_split_wax_gloss_join_all_lens_ir[], mrt_programs_motion_split_wax_gloss_join_all_lens_ir[];
extern "C" unsigned int mrt_programs_split_wax_gloss_join_all_lens_ir_len, mrt_programs_motion_split_wax_gloss_join_all_lens_ir_len;
extern "C" unsigned char mrt_programs_split_wax_gloss_join_all_ir[], mrt_programs_motion_split_wax_gloss_join_all_ir[];
extern "C" unsigned int mrt_programs_split_wax_gloss_join_all_ir_len, mrt_programs_motion_split_wax_gloss_join_all_ir_len;
// ... and MRT_GLOSS_LIGHTS (mrt-184), with MRT_GLASS_SPLIT
extern "C" unsigned char mrt_programs_split_rough_ir[], mrt_programs_motion_split_rough_ir[], mrt_programs_split_wax_gloss_rough_ir[], mrt_programs_motion_split_wax_gloss_rough_ir[], mrt_programs_split_join_rough_ir[], mrt_programs_motion_split_join_rough_ir[], mrt_programs_split_wax_gloss_join_rough_ir[], mrt_programs_motion_split_wax_gloss_join_rough_ir[];
extern "C" unsigned int mrt_programs_split_rough_ir_len, mrt_programs_motion_split_rough_ir_len, mrt_programs_split_wax_gloss_rough_ir_len, mrt_programs_motion_split_wax_gloss_rough_ir_len, mrt_programs_split_join_rough_ir_len, mrt_programs_motion_split_join_rough_ir_len, mrt_programs_split_wax_gloss_join_rough_ir_len, mrt_programs_motion_split_wax_gloss_join_rough_ir_len;

// ... and MRT_CAMERA_AIM (mrt-186), with MRT_GLASS_SPLIT
extern "C" unsigned char mrt_programs_split_aim_ir[], mrt_programs_motion_split_aim_ir[], mrt_programs_split_rough_aim_ir[], mrt_programs_motion_split_rough_aim_ir[];
extern "C" unsigned int mrt_programs_split_aim_ir_len, mrt_programs_motion_split_aim_ir_len, mrt_programs_split_rough_aim_ir_len, mrt_programs_motion_split_rough_aim_ir_len;
// ... and MRT_LAMP_LENS (mrt-171, 181), with split, wax and gloss
extern "C" unsigned char mrt_programs_split_wax_gloss_eye_ir[], mrt_programs_motion_split_wax_gloss_eye_ir[], mrt_programs_split_wax_gloss_eye_lens_ir[], mrt_programs_motion_split_wax_gloss_eye_lens_ir[];
extern "C" unsigned int mrt_programs_split_wax_gloss_eye_ir_len, mrt_programs_motion_split_wax_gloss_eye_ir_len, mrt_programs_split_wax_gloss_eye_lens_ir_len, mrt_programs_motion_split_wax_gloss_eye_lens_ir_len;

static const double BAND_SECONDS = 0.25;
// MRT_GPU_LAUNCH_MS (environment, mrt-179): that limit in milliseconds, at most 1200. Every launch waits for its longest path, so where
//  a few are very long (lamp_aim, mesh_join_fill) larger launches waste much less. Over 250 the camera's bands get room for more pixels too
static double launchMost( void ){
	const char* e = getenv( "MRT_GPU_LAUNCH_MS" );
	return e && atof( e ) > 0.0 ? std::min( 1200.0, std::max( 50.0, atof( e ) ) ) : 1000.0 * BAND_SECONDS;
}
// mrt-193, the card kept full. MRT_REORDER (environment, for measuring only): 0: the paths' threads are not put in order by
//  what they hit (programs.cu traceSorted: the same calls but optixReorder), to time one against the other. The picture is the same
static bool reorderOn( void ){
	const char* e = getenv( "MRT_REORDER" );
	return !e || strcmp( e, "0" ) != 0;
}
// MRT_IMAGE_LANES (environment, for a sweep): the most lanes the lamp images' points are traced in (mrt-182, traceImages), 131072
//  without it: 32 at least and 4194304 at most (each keeps IMAGE_LANE_BYTES on the device), up to a whole number of the 32
//  threads the card runs together. The lanes take the jobs as they come, and a job brings the same whatever lane had it
static size_t imageLaneMost( void ){
	const size_t usual = (size_t)1 << 17, most = (size_t)1 << 22;
	const char* e = getenv( "MRT_IMAGE_LANES" );
	if( !e ) return usual;
	char* end = nullptr;
	const long n = strtol( e, &end, 10 );
	if( end == e || *end || n < 1 ){
		cerr << "gpu: MRT_IMAGE_LANES=" << e << " is no number of lanes: " << usual << ", as without it" << endl;
		return usual;
	}
	return ( std::min( (size_t)n, most ) + 31 ) / 32 * 32;
}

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
	~DevBuf(){ if( p ) cudaFree( p ); }
	bool alloc( size_t n ){
		if( p ){ cudaFree( p );  p = nullptr; }
		bytes = n;
		return n == 0 || cudaMalloc( &p, n ) == cudaSuccess;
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
		std::vector<GpuTriTex>           triTex;		// empty: no triangle needs one
		bool                             wantTriTex = false;
		double                           casterLo[3], casterHi[3], sceneLo[3], sceneHi[3];
		int                              casters = 0;
		bool                             spectral = false;		// Scene::spectralOn
		// group C (groupc_types.h): the spectral pool and tables, the media
		std::vector<float>               specPool;
		std::vector<int>                 lightSpd;
		std::vector<float3>              lightBase;
		std::vector<GpuMatSpectral>      matSpec;
		std::vector<GpuFluor>            fluors;
		std::vector<GpuVolume>           volumes;
		std::vector<float>               blackbody;
		std::vector<GlowGrid>            glowGrids;		// mrt-167: Scene::glowGrids; pointers set by gpuRender
		std::vector<float>               glowData;		// each one's cdf and rho, one after the other
		GpuSpectral                      spec{};		// pointers set by gpuRender
		GpuMedia                         media{};
		double                           clampScale = 1.0;	// Scene::spectralClampScale
		// group D: hatch and stipple blocks (GpuWhitted indexes them)
		std::vector<GpuHatch>            hatches;
		std::vector<GpuStipple>          stipples;
		// edge lines on polygons: each shell's triangles follow the scene's, from shellBase
		int                              shellBase = 0, numShells = 0;
		// motion blur: per moving surface its keys (GpuMaterial::motion indexes motions).
		//  Triangles and spheres are ordered still first, then each moving surface's together
		//  (edge shells last), so each moving surface is one range under a motion transform
		std::vector<GpuMotion>           motions;
		std::vector<float>               motionKeys;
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
		std::vector<GpuMneeGlass>        mneeGlass;
		// mrt-160: the paths from the lamps (Scene::buildLampPaths); lamps.on == 0: none
		GpuLamps                         lamps;
		bool throughWax = false;		// mrt-173: they walk through wax (PipeSet::wax)
		bool onFromGloss = false;		// mrt-176: they go on from glossy and waxy surfaces (PipeSet::gloss)
		bool everywhere = false;		// mrt-180: they are sent towards everything (PipeSet::all), and how
		GpuLampAll lampAll = { 1.0f, 0, 0, 0, 1.0f };
		lamp::LensCam<float3, float>     lampCam = {};		// mrt-171: they join this lens (PipeSet::lens); lens 0: none
		GpuLensLamps                     lensLamps = {};	// mrt-181 (Scene::buildLensLamps): they need PipeSet::lens too
		std::vector<GpuLensLamp>         lensLamp;
		std::vector<lenslamps::Pick>     lensPick;
		std::vector<int>                 lensOfSurf, lensOfLight;
		std::vector<GpuLampSurf>         lampSurf;
		std::vector<float>               lampLightPA;
		std::vector<GpuLampLight>        lampLights;
		std::vector<GpuLampTarget>       lampTargets;
		std::vector<GpuLampBall>         lampBalls;
		// mrt-174: Scene::meshJoin's table (empty: off)
		std::vector<GpuJoinStart>        joinStarts;
		// mrt-179: Scene::lampAim (empty: off)
		std::vector<guiding::SNode> aimPlaces;
		std::vector<guiding::QNode> aimNodes;
		std::vector<int32_t> aimRoots;
		double aimLo[3], aimExt[3];
		std::vector<GpuJoinNode>         joinNodes;
		std::vector<int>                 joinFirst, joinOrder;
		double                           joinCell = 1.0;
		int                              joinNx = 0, joinNy = 0;
		lampimage::Table                 lampImages;		// mrt-182: Scene::lampImages

		void build( Scene& scene );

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
		void buildJoin( Scene& scene );
		int addCurve( const float* v, int n );
		void report( void );
};

// Scene::meshJoin's table for the device (mrt-174): in floats, its chains named by the surfaces' numbers
void GpuSceneBuilder::buildJoin( Scene& scene ){
	const meshjoin::Table& T = scene.meshJoin;
	std::map<const surface_t*, int> number;
	for( surface_t* s : *scene.getSurfaceList() ){ const int i = (int)number.size();  number[s] = i; }
	auto f = []( const gmVector3& v ){ return make_float3( (float)v[0], (float)v[1], (float)v[2] ); };
	std::map<uint64_t, unsigned long long> keys;
	for( const auto& v : T.via ) keys[v.first] = 0;
	joinFirst = T.first;  joinOrder = T.order;
	joinCell = T.cell;  joinNx = T.nx;  joinNy = T.ny;
	joinStarts.reserve( T.starts.size() );
	for( const meshjoin::Start& w : T.starts ){
		unsigned long long& key = keys[w.chain.key];
		if( !key ){
			const std::vector<surface_t*>& via = T.via.at( w.chain.key );
			for( int i = 0; i < w.chain.len; i++ ) key = joinKey( key, number[via[i]], w.chain.bits >> i & 1 );
		}
		joinStarts.push_back( { key, f( w.p ), f( w.dp[0] ), f( w.dp[1] ), (float)w.fx, (float)w.fy, (float)w.off[0], (float)w.off[1],
			(float)w.often, w.chain.bits, w.chain.len, number[w.s] } );
	}
	for( const meshjoin::Node& n : T.nodes ){
		// boxes wider by what a float hit point is off its surface, by the size of all its
		//  coordinates: a box over a flat floor is as thin as nothing, and the card's hit points
		//  lie up to a few 1e-6 off it (on the card they then missed 1 in 80 such lookups)
		float lo[3], hi[3];
		double big = 1.0;
		for( int k = 0; k < 3; k++ ) big = std::max( big, std::max( fabs( n.lo[k] ), fabs( n.hi[k] ) ) );
		for( int k = 0; k < 3; k++ ){
			const double e = 1e-4 * big;
			lo[k] = (float)( n.lo[k] - e );  hi[k] = (float)( n.hi[k] + e );
		}
		joinNodes.push_back( { make_float3( lo[0], lo[1], lo[2] ), make_float3( hi[0], hi[1], hi[2] ), (float)n.often, n.left, n.count } );
	}
}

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
	g.w = t->width();  g.h = t->heightPx();  g.rgb = nullptr;
	g.levels = 1;  g.lw[0] = g.w;  g.lh[0] = g.h;  g.off[0] = 0;
	// texture filtering: the mip pyramid (image_texture::buildPyramid) after level 0
	if( texfilter::enabled ){
		const int L = std::min( (int)MIP_MAX, t->levels() );
		if( t->levels() > MIP_MAX )
			cerr << "gpu: image '" << t->path() << "' has " << t->levels() << " mip levels; the GPU keeps "
				<< MIP_MAX << " (the coarsest are dropped)" << endl;
		for( int l = 1; l < L; l++ ){
			g.lw[l] = t->levelWidth( l );  g.lh[l] = t->levelHeight( l );
			g.off[l] = g.off[l - 1] + (size_t)g.lw[l - 1] * g.lh[l - 1] * 3;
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
	g.w = w;  g.h = h;
	g.levels = 1;  g.lw[0] = w;  g.lh[0] = h;
	return addImageEntry( t, g, nullptr, std::move( rgb ) );
}
int GpuSceneBuilder::addProc( const procedural_texture& t ){
	GpuProcTex g;
	memset( &g, 0, sizeof( g ) );
	g.kind = (int)t._kind;  g.octaves = t._octaves;  g.axis = t._axis;
	g.scale = (float)t._scale;  g.turbulence = (float)t._turbulence;  g.rings = (float)t._rings;
	g.bump = (float)t._bump;  g.offset = F3( t._offset );
	if( t._ramp.size() > PROC_STOPS )
		note( "begin_texture with more than 16 ramp stops (the rest are dropped)", "A" );
	g.nStops = (int)std::min( t._ramp.size(), (size_t)PROC_STOPS );
	for( int i = 0; i < g.nStops; i++ ){ g.stopT[i] = (float)t._ramp[i].t;  g.stopC[i] = F3( t._ramp[i].c ); }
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
			if( hs->numOfLamina() > HATCH_LAMINA_MAX )
				note( "a hatch block with more than 8 laminae (the rest are dropped)", "D" );
			H.n = std::min( hs->numOfLamina(), (int)HATCH_LAMINA_MAX );
			for( int i = 0; i < H.n; i++ ){
				lamina* L = hs->getLamina( i );
				for( int c = 0; c < 4; c++ ) H.e[i][c] = (*L->_e)[c];
				H.a[i] = L->_a;  H.c[i] = L->_c;  H.d[i] = L->_d;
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
	if( !sheet && m->isDielectric() && m->getRefractIndex() > 0.0 && m->hasThinFilm() )
		note( "thin film on solid glass (thin_film without thin_walled): A's glass + B's film", "B" );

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
			g.emitPdfA = (float)( ( m->getEmission()[0] + m->getEmission()[1] + m->getEmission()[2] ) / 3.0 / scene.emitterPower );
		g.starSampled = scene.starSampled( s );
	}
	metal_params* mp = m->getMetal();
	g.metal = m->isMetal() ? 1 : 0;
	g.f0 = F3( mp->f0 );
	g.ax = (float)mp->ax;  g.ay = (float)mp->ay;
	g.hasTangent = mp->hasTangent;  g.tangent = F3( mp->tangent );
	g.hasBrushCenter = mp->hasBrushCenter;  g.brushCenter = F3( mp->brushCenter );
	layer_params* L = m->getLayers();
	g.plastic = L->plastic;
	g.ior = (float)L->ior;
	g.coat = (float)L->coat;  g.coatAlpha = (float)L->coatAlpha;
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
	}

	// group A: glass and dispersion (path.cc takes the glass branch for shaded materials only)
	g.glass.on = m->isDielectric() && m->getRefractIndex() > 0.0 && !sheet;	// a sheet is B's
	g.glass.ior = (float)m->getRefractIndex();
	g.glass.abbe = m->isDispersive() ? (float)m->getAbbe() : 0.0f;
	g.glass.blur = (float)m->getBlur();
	g.glass.ext = F3( m->getRefractExtinction() );
	g.causticCaster = isCausticCaster( m );
	g.mneeGlass = ::mneeGlass( m, scene.settings.glossCone ) ? 1 : 0;
	g.mneeMirror = !g.mneeGlass && ::mneeMirror( m ) ? 1 : 0;
	g.photonFallback = photonFallbackCaster( m, scene.settings.glossCone ) ? 1 : 0;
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
	GpuMotion mo;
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
			if( materials.back().causticCaster ){ casters++;  bound( casterLo, casterHi, g.center, g.radius ); }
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
					x.hasUV = 1;
					x.uv0 = make_float2( (float)uv[0], (float)uv[1] );
					x.uv1 = make_float2( (float)uv[2], (float)uv[3] );
					x.uv2 = make_float2( (float)uv[4], (float)uv[5] );
					if( const gmVector3* ct = face->getCornerTangents() ){
						x.hasTangent = 1;
						x.t0 = F3( ct[0] );  x.t1 = F3( ct[1] );  x.t2 = F3( ct[2] );
						x.tSign = (float)face->getTangentSign();
					}
				}
				if( nv == 4 ){
					gmVector4 p0 = face->getVertex( 0 ), a = face->getVertex( 1 ) - p0, b = face->getVertex( 3 ) - p0;
					x.quad = 1;
					x.q0 = F3( FourToThree( &p0 ) );
					x.qU = F3( FourToThree( &a ) );
					x.qV = F3( FourToThree( &b ) );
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
					if( caster ) casters++;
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
		// a shell moves only with motion_* keys (polygon.cc copies those, not time_xform)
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
	//  objects' centres (path.cc buildMnee; still geometry, motion ignored)
	{
		std::map<int, std::pair<float3, float3> > box;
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
			if( !gm.mneeGlass && !gm.mneeMirror ) continue;
			const float3 lo = make_float3( std::min( { t.v0.x, t.v1.x, t.v2.x } ), std::min( { t.v0.y, t.v1.y, t.v2.y } ), std::min( { t.v0.z, t.v1.z, t.v2.z } ) );
			const float3 hi = make_float3( std::max( { t.v0.x, t.v1.x, t.v2.x } ), std::max( { t.v0.y, t.v1.y, t.v2.y } ), std::max( { t.v0.z, t.v1.z, t.v2.z } ) );
			if( gm.mneeGlass ) grow( t.surface, lo, hi );
			else{ GpuMneeMirror mm;  mm.kind = 0;	// programs.cu HIT_TRIANGLE
			  mm.prim = (unsigned)i;  mm.lo = lo;  mm.hi = hi;  mneeMirrors.push_back( mm ); }
		}
		for( size_t i = 0; i < spheres.size(); i++ ){
			const GpuSphere& sp = spheres[i];
			const GpuMaterial& gm = materials[sp.surface];
			if( !gm.mneeGlass && !gm.mneeMirror ) continue;
			const float r = sp.radius;
			const float3 lo = make_float3( sp.center.x - r, sp.center.y - r, sp.center.z - r );
			const float3 hi = make_float3( sp.center.x + r, sp.center.y + r, sp.center.z + r );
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
		lights.push_back( g );
	}

	memset( &lamps, 0, sizeof( lamps ) );
	if( scene.lamp.on ){
		const LampTracer& T = scene.lamp;
		lamps.on = 1;
		throughWax = T.wax;
		everywhere = T.everywhere;
		lampAll = { (float)T.aimShare, T.gloss ? 1 : 0, 0, 0, (float)T.each };
		lamps.allGlass = T.allGlass;
		auto f = []( const mrt::mnee::D3& v ){ return make_float3( (float)v.x, (float)v.y, (float)v.z ); };
		lamps.cam = { f( T.cam.eye ), f( T.cam.U ), f( T.cam.Vv ), f( T.cam.W ), (float)T.cam.llu, (float)T.cam.llv,
			(float)T.cam.ru, (float)T.cam.rv, (float)T.cam.wr, T.cam.w, T.cam.h, (float)T.cam.ds };
		static_cast<lamp::Cam<float3, float>&>( lampCam ) = lamps.cam;
		lampCam.lens = T.cam.lens;  lampCam.radius = (float)T.cam.radius;  lampCam.focus = (float)T.cam.focus;
		lampCam.blades = T.cam.blades;  lampCam.bladeRot = (float)T.cam.bladeRot;
		lampCam.filmScale = (float)T.cam.filmScale;  lampCam.gain = (float)T.cam.gain;  lampCam.dens = (float)T.cam.dens;
		lampCam.turn = T.cam.turn;  lampCam.least = (float)T.cam.least;
		lamps.emitShare = (float)( T.emitPower / T.total );
		for( const LampTarget& t : T.targets ) lampTargets.push_back( { f( t.c ), (float)t.r, (float)t.p } );
		for( size_t b = 0; b < T.balls.size(); b++ )
			lampBalls.push_back( { { f( T.balls[b].c ), (float)T.balls[b].r, (float)T.balls[b].n }, -1, T.ballEmpty[b] && !scene.hasTracedLights(), (float)T.ballOneIn[b], T.ballUpTo[b] } );
		int li = 0;
		for( Light* l : *scene.getLightList() ){
			lampLightPA.push_back( (float)scene.lampDensity( l ) );
			for( size_t i = 0; i < T.lights.size(); i++ )
				if( T.lights[i] == l ) lampLights.push_back( { li, (float)( T.lightPower[i] / T.total ), lampLightPA.back() } );
			li++;
		}
		std::sort( lampLights.begin(), lampLights.end(), []( const GpuLampLight& a, const GpuLampLight& b ){ return a.upTo < b.upTo; } );
		lampSurf.assign( materials.size(), GpuLampSurf{ 0, 0.0f, -1 } );		// (an edge shell: none)
		// mrt-194, part 6: the card's lamp paths know skin's lobes and fuzz (programs.cu lampSkinPicks) but have
		//  not been run on a card yet: skin takes them only with MRT_SKIN_LAMP=1 until a card picture has been
		//  seen beside the CPU's (scenes/film_skin_lamp.ray). Else skin stays the camera's there (the same light)
		const char* skinEnv = getenv( "MRT_SKIN_LAMP" );
		const bool skinLamps = skinEnv && atoi( skinEnv ) != 0;
		auto cameraOnly = [&]( ::material* m ){ return skinLamps ? m->cameraOnly() : m->cameraOnlyCard(); };
		auto lobed = [&]( ::material* m ){ return m->hasLobes() && !scene.settings.shadingPhong; };		// (never matt: lamp_paths.cc `lobed`)
		size_t i = 0;
		for( surface_t* s : *scene.getSurfaceList() ){
			::material* m = s->getMaterial();
			const GpuMaterial& g = materials[i];
			GpuLampSurf& o = lampSurf[i++];
			o.pA = (float)scene.lampDensity( s );
			if( ( o.ball = T.ballOf( s ) ) >= 0 ) lampBalls[o.ball].surf = (int)i - 1;
			if( lampGlass( s ) ) o.bits = LAMP_GLASS | ( T.startsAt( s ) ? LAMP_AIMED : 0 );
			else if( g.kind == MAT_PHONG && !g.glass.on && !g.w.pathWhitted && !s->movesWithTime() && !cameraOnly( m ) )		// (mrt-194: material.h, the camera's paths' alone)
				o.bits = LAMP_BASE | ( m->getSpecularStrength() <= 0.0 && !m->hasSubsurface() && !lobed( m ) ? LAMP_MATT
					: !m->hasSubsurface() || m->subsurfaceWalk() ? LAMP_GLOSSY : 0 )
					| ( T.wax && lampWax( s ) ? LAMP_WAX : 0 )
					| ( reliefFree( m ) ? LAMP_EVEN : 0 )		// mrt-193 (path.cc waxLook: the CPU's own question)
					| ( T.everywhere && lampMirror( s, scene.settings.glossCone ) ? LAMP_MIRROR : 0 );
			else if( ( g.kind == MAT_METAL || ( g.kind == MAT_LAYERED && !scene.settings.layersWeighted ) ) && !m->hasThinFilm()
					&& !g.glass.on && !g.w.pathWhitted && !s->movesWithTime() && !cameraOnly( m ) )
				o.bits = LAMP_GLOSSY;		// mrt-169 (Scene::lampLayered)
			if( scene.meshJoin.on && ( o.bits & ( LAMP_MATT | LAMP_GLOSSY ) ) && scene.meshJoinable( s ) ) o.bits |= LAMP_JOIN;
			if( T.gloss && ( o.bits & LAMP_BASE ) && ( o.bits & LAMP_GLOSSY ) ) onFromGloss = true;
			// mrt-193: the lamp images' points go by its sharp mirror share (the CPU's own question; the card's bounce there is MAT_PHONG's mirror lobe)
			if( scene.lampImages.on && scene.lampImages.mirror && g.kind == MAT_PHONG && lampImageMirror( s ) ) o.bits |= LAMP_IMAGE_MIRROR;
		}
		if( scene.meshJoin.on ) buildJoin( scene );
		if( scene.lampAim ) scene.lampAim->flat( aimPlaces, aimNodes, aimRoots, aimLo, aimExt );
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

	// the emitters exactly as Scene::buildEmitters chose them
	for( const Emitter& e : scene.emitters ){
		GpuEmitter g;
		g.sphere = e.sphere;
		g.a = F3( e.a );  g.b = F3( e.b );  g.c = F3( e.c );
		g.emission = F3( e.emission );
		g.star = scene.starSampled( e.surface );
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
	spec.draw = -1;
	spec.on = scene.spectralOn;
	clampScale = scene.spectralOn ? scene.spectralClampScale : 1.0;
	if( scene.spectralOn ){
		static_assert( ::spectral::N == SPEC_N, "groupc_types.h's curve length is spectral.h's" );
		const ::spectral::Reference& ref = ::spectral::reference();
		spec.white = addCurve( ref.white.v, SPEC_N );
		for( int c = 0; c < 3; c++ ) spec.k[c] = (float)ref.k[c];
		const ::spectral::Upsampler up;		// the same as ::spectral::reflectance's
		for( int c = 0; c < 3; c++ ) spec.band[c] = addCurve( up.b[c].v, SPEC_N );
		for( int i = 0; i < 3; i++ )
			for( int j = 0; j < 3; j++ ) spec.Minv[3 * i + j] = (float)up.Minv[i][j];
		if( const ::spectral::LampDraw* d = scene.getLampDraw() ) spec.draw = addCurve( d->camera.data(), lampdraw::SIZE );
		for( Light* l : *scene.getLightList() ){
			const ::spectral::Curve* S = l->getSpectrum();
			lightSpd.push_back( S ? addCurve( S->v, SPEC_N ) : -1 );
			lightBase.push_back( F3( l->getBase() ) );
		}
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
		}
		for( int k = 0; k < numShells; k++ ) matSpec.push_back( GpuMatSpectral{ -1, -1, -1 } );	// edge shells
		cerr << "gpu: spectral: " << specPool.size() << " curve values, " << fluors.size() << " dye(s); clamp_indirect x " << clampScale << endl;
	}
	// the fog and the volumes (Scene::buildFog chose the fog's box)
	memset( &media, 0, sizeof( media ) );
	media.on = scene.mediaOn;
	media.fog = scene.fogOn;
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
		g.tBase = (float)v.tBase;  g.tTop = (float)v.tTop;  g.tNoise = (float)v.tNoise;
		g.noise = v.noise;  g.octaves = v.octaves;
		g.noiseScale = (float)v.noiseScale;  g.turbulence = (float)v.turbulence;  g.threshold = (float)v.threshold;
		g.offset = F3( v.offset );  g.stretch = F3( v.stretch );
		g.taperTop = (float)v.taperTop;
		g.sheetT = (float)v.sheetT;  g.sheetW = (float)v.sheetW;  g.sheetFill = (float)v.sheetFill;
		g.edge = (float)v.edge;  g.heightFalloff = (float)v.heightFalloff;  g.taper = (float)v.taper;
		g.height = (float)v.height;  g.swayX = (float)v.swayX;  g.swayZ = (float)v.swayZ;  g.shell = (float)v.shell;
		g.coneR = (float)v.coneR;  g.coneH = (float)v.coneH;  g.coneDim = (float)v.coneDim;
		g.rim = F3( v.rim );
		g.nGlow = std::min( (int)v.glowStops.size(), (int)VOL_GLOW_STOPS );
		if( (int)v.glowStops.size() > VOL_GLOW_STOPS )
			note( "a teardrop with more than 8 glow stops (the rest are dropped)", "C" );
		for( int i = 0; i < g.nGlow; i++ ){ g.glowT[i] = (float)v.glowStops[i].first;  g.glowC[i] = F3( v.glowStops[i].second ); }
		if( v.tBase > 0.0 ) fire = true;
		volumes.push_back( g );
	}
	media.numVolumes = (int)volumes.size();
	for( const GpuVolume& g : volumes ) if( g.emits && rs.glowAlongRay ) media.glowAlongRay = 1;
	for( size_t i = 0; media.glowAlongRay && i < scene.glowGrids.size(); i++ ){		// mrt-167
		glowGrids.push_back( scene.glowGrids[i] );
		glowData.insert( glowData.end(), scene.glowGridData[i].begin(), scene.glowGridData[i].end() );
	}
	media.numGrids = (int)glowGrids.size();
	if( fire ){		// spectrum.h blackbodyRGB's table, as the CPU builds it
		static const spectrum::BlackbodyTable bb;
		static_assert( spectrum::BlackbodyTable::N == BLACKBODY_N, "groupc_types.h's table size is spectrum.h's" );
		blackbody.assign( &bb.rgb[0][0], &bb.rgb[0][0] + 3 * BLACKBODY_N );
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
//  evenly over the shutter, time 0..1)
static bool buildGas( OptixDeviceContext ctx, const OptixBuildInput& in, DevBuf& out, OptixTraversableHandle& handle,
		unsigned keys = 1 ){
	OptixAccelBuildOptions opt = {};
	opt.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
	opt.operation = OPTIX_BUILD_OPERATION_BUILD;
	if( keys > 1 ){
		opt.motionOptions.numKeys = (unsigned short)keys;
		opt.motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
		opt.motionOptions.timeBegin = 0.0f;
		opt.motionOptions.timeEnd = 1.0f;
	}
	OptixAccelBufferSizes sizes;
	OPTIX_CHECK( optixAccelComputeMemoryUsage( ctx, &opt, &in, 1, &sizes ) );
	DevBuf temp;
	if( !temp.alloc( sizes.tempSizeInBytes ) || !out.alloc( sizes.outputSizeInBytes ) ){
		cerr << "gpu: out of device memory building the acceleration structure" << endl;
		return false;
	}
	OPTIX_CHECK( optixAccelBuild( ctx, 0, &opt, &in, 1, temp.dptr(), temp.bytes, out.dptr(), out.bytes, &handle, nullptr, 0 ) );
	CUDA_CHECK( cudaDeviceSynchronize() );
	if( getenv( "MRT_GPU_TRACE" ) )
		cerr << "gpu: [trace] GAS " << sizes.outputSizeInBytes << " bytes (temp " << sizes.tempSizeInBytes
		     << "), " << keys << " motion key(s)" << endl;
	return true;
}

// Scene::buildCausticMap on the GPU: the same sources, photon counts and aiming, each
//  source's photons in launches short enough for the watchdog; stored photons come back
//  to the host, CausticMap::build balances them (the CPU's own kd-tree), and they go
//  back up for the gather (photon.h). P.caustics.n stays 0 if there are none.
static bool buildCaustics( Scene& scene, const GpuSceneBuilder& B, LaunchParams& P, OptixPipeline pipeline,
		OptixShaderBindingTable sbt, const DevBuf& dRgPhotons, DevBuf& dParams, size_t paramsSize, DevBuf& dPhotons ){
	const RenderSettings& rs = scene.settings;
	// traced: SMS instead, but for the casters it cannot solve (mrt-108,
	//  Scene::causticFallbackOn: caustic_photons of them, or CAUSTIC_FALLBACK_PHOTONS)
	const bool fallback = rs.causticsMode == CAUSTICS_TRACED && scene.causticFallbackOn();
	P.causticFallback = fallback ? 1 : 0;
	const long N = fallback && rs.causticPhotons <= 0 ? (long)Scene::CAUSTIC_FALLBACK_PHOTONS : rs.causticPhotons;
	if( N <= 0 || !( rs.causticsMode == CAUSTICS_PHOTONS || fallback ) ) return true;
	if( B.spectral ){
		cerr << "caustics: off in a scene with lamp spectra or spectral materials (as on the CPU)" << endl;
		return true;
	}
	if( !B.casters ){
		cerr << "caustics: no glass, liquid or mirror to aim photons at; off" << endl;
		return true;
	}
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
	const int numSources = numLights + ( B.emitters.empty() ? 0 : 1 );
	if( numSources == 0 ){
		cerr << "caustics: no lights; off" << endl;
		return true;
	}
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

// a compiled pipeline: the module, its program groups and the linked pipeline, for one
//  (motion blur, hair, trace depth); mray --sequence keeps them from frame to frame
struct PipeSet {
	bool motion = false, curves = false;
	bool curveMotion = false;	// mrt-194: the strands have shutter keys (the curve module's own motion blur)
	bool wax = false;		// mrt-173: lamp paths through wax (MRT_LAMP_WAX)
	bool gloss = false;		// mrt-176: and on from glossy and waxy surfaces (MRT_LAMP_GLOSS)
	bool lens = false;		// mrt-171: lamp paths join a camera with a lens (MRT_LAMP_LENS), without `all`
	bool stars = false;		// mrt-85: the raygen with the stars (__raygen__renderStars)
	bool glare = false;		// mrt-92: with the veiling glare (__raygen__renderGlare, ...StarsGlare)
	bool split = false;		// mrt-168: both ways at glass (the MRT_GLASS_SPLIT IR)
	bool join = false;		// mrt-174: and lamp paths joined through glass (MRT_MESH_JOIN)
	bool all = false;		// mrt-180: lamp paths towards everything (MRT_LAMP_ALL; with split and join)
	bool rough = false;		// mrt-184: light samples for rough mirrors (MRT_GLOSS_LIGHTS)
	bool aim = false;		// mrt-186: glare_aimed, glare_wavelengths (MRT_CAMERA_AIM)
	unsigned depth = 1;
	OptixModule module = nullptr, sphereModule = nullptr, curveModule = nullptr;
	OptixProgramGroup groups[19] = {};
	std::vector<unsigned> used;
	OptixPipeline pipeline = nullptr;
	OptixPipeline images = nullptr;		// mrt-199: the film points' launches alone (only join), linked from the same module
	// mrt-199 (MRT_IMAGE_REGS=N, to time it): the points' groups (18 raygen, 1-2 misses, 3-4 hits) from a second module of the same
	//  IR compiled with maxRegisterCount N (OptiX 9.1 guide 6.3: compile options may differ between modules); 0: none
	int imageRegs = 0;
	OptixModule imageModule = nullptr;
	OptixProgramGroup imageGroups[19] = {};
	void destroy( void ){
		if( pipeline ) optixPipelineDestroy( pipeline );
		if( images ) optixPipelineDestroy( images );
		images = nullptr;
		for( OptixProgramGroup& g : imageGroups ) if( g ){ optixProgramGroupDestroy( g );  g = nullptr; }
		if( imageModule ) optixModuleDestroy( imageModule );
		imageModule = nullptr;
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
	std::shared_ptr<DevBuf> input, gas;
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

static bool makePipeline( OptixDeviceContext ctx, PipeSet& P, bool trace ){
	auto stage = [&]( const char* what ){ if( trace ) cerr << "gpu: [trace] " << what << endl; };
	OptixModuleCompileOptions modOpt = {};
	modOpt.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
	modOpt.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
	modOpt.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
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
	// the same again for both ways at glass (mrt-168: a path-traced scene with glass) and for the
	//  lamp paths' walk through wax (mrt-173), alone and together: every other scene runs the IR
	//  without them
	const struct { const unsigned char* ir; size_t len; } irs[2][3][2] = {		// [split][none, wax, gloss][motion]
		{ { { mrt_programs_ir, mrt_programs_ir_len }, { mrt_programs_motion_ir, mrt_programs_motion_ir_len } },
		  { { mrt_programs_wax_ir, mrt_programs_wax_ir_len }, { mrt_programs_motion_wax_ir, mrt_programs_motion_wax_ir_len } },
		  { { mrt_programs_wax_gloss_ir, mrt_programs_wax_gloss_ir_len }, { mrt_programs_motion_wax_gloss_ir, mrt_programs_motion_wax_gloss_ir_len } } },
		{ { { mrt_programs_split_ir, mrt_programs_split_ir_len }, { mrt_programs_motion_split_ir, mrt_programs_motion_split_ir_len } },
		  { { mrt_programs_split_wax_ir, mrt_programs_split_wax_ir_len }, { mrt_programs_motion_split_wax_ir, mrt_programs_motion_split_wax_ir_len } },
		  { { mrt_programs_split_wax_gloss_ir, mrt_programs_split_wax_gloss_ir_len }, { mrt_programs_motion_split_wax_gloss_ir, mrt_programs_motion_split_wax_gloss_ir_len } } } };
	const struct { const unsigned char* ir; size_t len; } joinIrs[3][2] = {		// [none, wax, gloss][motion], all with split
		{ { mrt_programs_split_join_ir, mrt_programs_split_join_ir_len }, { mrt_programs_motion_split_join_ir, mrt_programs_motion_split_join_ir_len } },
		{ { mrt_programs_split_wax_join_ir, mrt_programs_split_wax_join_ir_len }, { mrt_programs_motion_split_wax_join_ir, mrt_programs_motion_split_wax_join_ir_len } },
		{ { mrt_programs_split_wax_gloss_join_ir, mrt_programs_split_wax_gloss_join_ir_len }, { mrt_programs_motion_split_wax_gloss_join_ir, mrt_programs_motion_split_wax_gloss_join_ir_len } } };
	const struct { const unsigned char* ir; size_t len; } allIrs[2][2] = {		// [stars or glare][motion]
		{ { mrt_programs_split_wax_gloss_join_all_ir, mrt_programs_split_wax_gloss_join_all_ir_len },
		  { mrt_programs_motion_split_wax_gloss_join_all_ir, mrt_programs_motion_split_wax_gloss_join_all_ir_len } },
		{ { mrt_programs_split_wax_gloss_join_all_lens_ir, mrt_programs_split_wax_gloss_join_all_lens_ir_len },
		  { mrt_programs_motion_split_wax_gloss_join_all_lens_ir, mrt_programs_motion_split_wax_gloss_join_all_lens_ir_len } } };
	const struct { const unsigned char* ir; size_t len; } eyeIrs[2][2] = {		// [stars or glare][motion]
		{ { mrt_programs_split_wax_gloss_eye_ir, mrt_programs_split_wax_gloss_eye_ir_len }, { mrt_programs_motion_split_wax_gloss_eye_ir, mrt_programs_motion_split_wax_gloss_eye_ir_len } },
		{ { mrt_programs_split_wax_gloss_eye_lens_ir, mrt_programs_split_wax_gloss_eye_lens_ir_len }, { mrt_programs_motion_split_wax_gloss_eye_lens_ir, mrt_programs_motion_split_wax_gloss_eye_lens_ir_len } } };
	const bool lens = P.stars || P.glare || P.aim;
	const int on = P.gloss ? 2 : P.wax ? 1 : 0;
	const struct { const unsigned char* ir; size_t len; } roughIrs[2][2][2] = {		// [join][gloss][motion], all with split
		{ { { mrt_programs_split_rough_ir, mrt_programs_split_rough_ir_len }, { mrt_programs_motion_split_rough_ir, mrt_programs_motion_split_rough_ir_len } },
		  { { mrt_programs_split_wax_gloss_rough_ir, mrt_programs_split_wax_gloss_rough_ir_len }, { mrt_programs_motion_split_wax_gloss_rough_ir, mrt_programs_motion_split_wax_gloss_rough_ir_len } } },
		{ { { mrt_programs_split_join_rough_ir, mrt_programs_split_join_rough_ir_len }, { mrt_programs_motion_split_join_rough_ir, mrt_programs_motion_split_join_rough_ir_len } },
		  { { mrt_programs_split_wax_gloss_join_rough_ir, mrt_programs_split_wax_gloss_join_rough_ir_len }, { mrt_programs_motion_split_wax_gloss_join_rough_ir, mrt_programs_motion_split_wax_gloss_join_rough_ir_len } } } };
	const struct { const unsigned char* ir; size_t len; } aimIrs[2][2] = {		// [rough][motion], all with split
		{ { mrt_programs_split_aim_ir, mrt_programs_split_aim_ir_len }, { mrt_programs_motion_split_aim_ir, mrt_programs_motion_split_aim_ir_len } },
		{ { mrt_programs_split_rough_aim_ir, mrt_programs_split_rough_aim_ir_len }, { mrt_programs_motion_split_rough_aim_ir, mrt_programs_motion_split_rough_aim_ir_len } } };
	const unsigned char* ir = P.all ? allIrs[lens][P.motion].ir : P.lens ? eyeIrs[lens][P.motion].ir : P.aim ? aimIrs[P.rough][P.motion].ir : P.rough ? roughIrs[P.join][P.gloss][P.motion].ir : P.join ? joinIrs[on][P.motion].ir : irs[P.split][on][P.motion].ir;
	const size_t irLen = P.all ? allIrs[lens][P.motion].len : P.lens ? eyeIrs[lens][P.motion].len : P.aim ? aimIrs[P.rough][P.motion].len : P.rough ? roughIrs[P.join][P.gloss][P.motion].len : P.join ? joinIrs[on][P.motion].len : irs[P.split][on][P.motion].len;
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
		OPTIX_CHECK( optixBuiltinISModuleGet( ctx, &modOpt, &pipeOpt, &cOpt, &P.curveModule ) );
	}

	// 0 raygen, 1-2 miss, 3-4 triangle and sphere hits, 5 the photon raygen (group A),
	//  6-7 the hair's curve hits and its inside query (group B), 8 Whitted's miss and
	//  9-11 its closest-hit on triangles, spheres, curves (group D: ray type 1), 12 the
	//  traced caustics' continuation callable (mnee.cuh; SBT callable 0), 13 a surface
	//  vertex's direct light (programs.cu __continuation_callable__direct; SBT callable 1),
	//  14 the raygen of the paths from the lamps (mrt-160), 15 their join to the camera through
	//  glass (mesh_join.cuh; SBT callable 3; only P.join), 16 film points' ways to the lamps (likewise; SBT callable 4),
	//  17 a ray aimed at glowing gas (mrt-167; SBT callable 2), 18 the film points' own raygen (mrt-199; only P.join)
	OptixProgramGroupDesc desc[19] = {};
	desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
	desc[0].raygen.module = P.module;
	desc[0].raygen.entryFunctionName = P.glare || ( ( P.all || P.lens ) && P.aim ) ? ( P.stars ? "__raygen__renderStarsGlare" : "__raygen__renderGlare" )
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
	desc[15].callables.moduleCC = P.module;  desc[15].callables.entryFunctionNameCC = "__continuation_callable__join";
	desc[16].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
	desc[16].callables.moduleCC = P.module;  desc[16].callables.entryFunctionNameCC = "__continuation_callable__image";
	desc[17].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
	desc[17].callables.moduleCC = P.module;  desc[17].callables.entryFunctionNameCC = "__continuation_callable__glow";
	desc[18].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
	desc[18].raygen.module = P.module;  desc[18].raygen.entryFunctionName = "__raygen__images";
	// without hair, the curve groups are left out (6, 7, 11 unused)
	P.used = { 0, 1, 2, 3, 4, 5, 8, 9, 10, 12, 13, 14, 17 };
	if( P.join ){ P.used.push_back( 15 );  P.used.push_back( 16 );  P.used.push_back( 18 ); }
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
	OptixPipelineLinkOptions linkOpt = {};
	linkOpt.maxTraceDepth = traceDepth;
	logSize = sizeof( log );
	OPTIX_CHECK( optixPipelineCreate( ctx, &pipeOpt, &linkOpt, linked.data(), (unsigned)linked.size(), log, &logSize, &P.pipeline ) );
	stage( "pipeline created" );
	{
		OptixStackSizes ss = {};
		for( OptixProgramGroup g : linked ) OPTIX_CHECK( optixUtilAccumulateStackSizes( g, &ss, P.pipeline ) );
		unsigned dcTrav, dcState, cont;
		OPTIX_CHECK( optixUtilComputeStackSizes( &ss, traceDepth, 1, 0, &dcTrav, &dcState, &cont ) );		// raygen -> mnee or direct callable
		OPTIX_CHECK( optixPipelineSetStackSize( P.pipeline, dcTrav, dcState, cont, 2 ) );
	}
	// mrt-199: a second pipeline for the film points' launches, of the same module's program groups: their raygen
	//  (__raygen__images), the misses and the hits they trace into, no callable. Tracing from the raygen alone, depth 1
	if( P.join ){
		std::vector<OptixProgramGroup> few{ P.groups[18], P.groups[1], P.groups[2], P.groups[3], P.groups[4] };
		// mrt-199 (MRT_IMAGE_REGS=N, to time it): those five groups from a second module, the same IR with at most N registers a thread
		//  (the raygen's registers bound how many lanes an SM holds; the same arithmetic, other register use). Not with hair (its
		//  curve groups would need a built-in intersection module of the same options)
		const char* regs = getenv( "MRT_IMAGE_REGS" );
		P.imageRegs = regs && !P.curves ? atoi( regs ) : 0;
		if( regs && P.curves ) cerr << "gpu: lamp images: MRT_IMAGE_REGS not used with hair" << endl;
		if( P.imageRegs > 0 ){
			OptixModuleCompileOptions regOpt = modOpt;
			regOpt.maxRegisterCount = P.imageRegs;
			logSize = sizeof( log );
			OPTIX_CHECK( compileModule( ctx, &regOpt, &pipeOpt, (const char*)ir, irLen, log, &logSize, &P.imageModule ) );
			for( unsigned g : { 18u, 1u, 2u, 3u, 4u } ){
				OptixProgramGroupDesc d = desc[g];
				if( d.kind == OPTIX_PROGRAM_GROUP_KIND_RAYGEN ) d.raygen.module = P.imageModule;
				else if( d.kind == OPTIX_PROGRAM_GROUP_KIND_MISS ) d.miss.module = P.imageModule;
				else{
					d.hitgroup.moduleCH = P.imageModule;  d.hitgroup.moduleAH = P.imageModule;
					if( d.hitgroup.moduleIS == P.module ) d.hitgroup.moduleIS = P.imageModule;
				}
				logSize = sizeof( log );
				OPTIX_CHECK( optixProgramGroupCreate( ctx, &d, 1, &pgOpt, log, &logSize, &P.imageGroups[g] ) );
			}
			few = { P.imageGroups[18], P.imageGroups[1], P.imageGroups[2], P.imageGroups[3], P.imageGroups[4] };
			cerr << "gpu: lamp images: their programs from a second module, at most " << P.imageRegs << " registers a thread (MRT_IMAGE_REGS)" << endl;
		}
		if( P.curves ){ few.push_back( P.groups[6] );  few.push_back( P.groups[7] ); }
		OptixPipelineLinkOptions fewOpt = {};
		fewOpt.maxTraceDepth = 1;
		logSize = sizeof( log );
		OPTIX_CHECK( optixPipelineCreate( ctx, &pipeOpt, &fewOpt, few.data(), (unsigned)few.size(), log, &logSize, &P.images ) );
		OptixStackSizes ss = {};
		for( OptixProgramGroup g : few ) OPTIX_CHECK( optixUtilAccumulateStackSizes( g, &ss, P.images ) );
		unsigned dcTrav, dcState, cont;
		OPTIX_CHECK( optixUtilComputeStackSizes( &ss, 1, 0, 0, &dcTrav, &dcState, &cont ) );
		OPTIX_CHECK( optixPipelineSetStackSize( P.images, dcTrav, dcState, cont, 2 ) );
		// mrt-199 (measuring): the raygen's continuation stack is what a lane keeps across a trace (saved before, read back after)
		cerr << "gpu: lamp images' pipeline: continuation stack " << cont << " B a thread (raygen " << ss.cssRG << ", closest hit " << ss.cssCH << ", miss " << ss.cssMS
			<< ", any hit " << ss.cssAH << ", intersection " << ss.cssIS << ")" << ( logSize > 1 ? "; optix: " : "" ) << ( logSize > 1 ? log : "" ) << endl;
		stage( "film points' pipeline created" );
	}
	return true;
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

bool gpuRender( Scene& scene, const GpuCameraIn& camIn, const GpuRenderOptions& opt,
		std::vector<gmVector3>& image, std::vector<gmVector3>& aovAlbedo,
		std::vector<gmVector3>& aovNormal, std::vector<float>& aovInk ){
	using clock = std::chrono::steady_clock;
	const auto t0 = clock::now();
	auto ms = []( clock::time_point a ){ return std::chrono::duration<double, std::milli>( clock::now() - a ).count(); };

	// MRT_GPU_TRACE=1: a line at each stage of the set-up (to find where it stops)
	const bool trace = getenv( "MRT_GPU_TRACE" ) != nullptr;
	auto stage = [&]( const char* what ){ if( trace ) cerr << "gpu: [trace] " << what << endl; };
	// the Whitted integrator (group D): castRay per camera sample (programs.cu, whitted.cuh)
	const bool whitted = scene.settings.integrator != INTEGRATOR_PATH;
	GpuSceneBuilder B;
	B.build( scene );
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
	// hair.cc's curves are Embree round B-splines, swept spheres with round ends
	const unsigned curveEndcaps = OPTIX_CURVE_ENDCAP_ON;
	// any-hit only with thin-walled sheets (shadow rays pass them; programs.cu
	//  shadowAnyHit), once per primitive so a sheet's 1 - R is taken once per crossing
	const unsigned geomFlags = B.thinShells ? OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL
	                                        : OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
	// triangles and spheres in runs of the same (shell, motion): a GAS each, a moving
	//  run under an OptixMatrixMotionTransform of its surface's keys (time 0..1)
	struct Run { size_t first, count; int motion; bool shell, sphere; OptixTraversableHandle h; int deform; };
	std::vector<Run> runs;
	// a deforming mesh's triangles are a run of their own (WarmGas)
	auto ownRun = [&]( size_t j ){
		const int a = B.triangles[j - 1].surface, b = B.triangles[j].surface;
		return a != b && ( B.surfDeforming[a] || B.surfDeforming[b] );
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
		while( j < B.spheres.size() && B.materials[B.spheres[j].surface].motion == mo ) j++;
		runs.push_back( Run{ i, j - i, mo, false, true, 0, -1 } );
		i = j;
	}
	stage( "OptiX up" );
	const bool hasMotion = !B.motions.empty() || !B.deforms.empty() || B.curveKeys > 1;
	std::deque<DevBuf> runBufs;		// motion transforms
	std::vector<WarmGas> gasNow;	// this frame's runs (warm: kept for the next)
	gasNow.reserve( runs.size() );
	size_t gasKept = 0;
	const unsigned shellFlags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
	for( Run& R : runs ){
		OptixBuildInput in = {};
		std::vector<float3> v;
		WarmGas& W = gasNow.emplace_back();
		W.input = std::make_shared<DevBuf>();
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
			else if( !W.input->upload( v ) ){ cerr << "gpu: out of device memory (triangles)" << endl;  return false; }
			vb = W.input->dptr();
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
			else if( !W.input->upload( boxes ) ){ cerr << "gpu: out of device memory (spheres)" << endl;  return false; }
			vb = W.input->dptr();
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
		//  Embree's report its far wall (hair.cc). A box per segment (its 4 control points
		//  grown by their widest radius: the B-spline stays in their hull), and
		//  __intersection__curveInside finds that wall (programs.cu insideStrand)
		//  (moving strands: the segment's box at every key; between keys its points move in
		//  straight lines, so the blended boxes hold them)
		std::vector<OptixAabb> boxes;
		boxes.reserve( B.curveSegs.size() * cKeys );
		for( unsigned key = 0; key < cKeys; key++ )
		for( const GpuCurveSeg& c : B.curveSegs ){
			OptixAabb b = { 1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f };
			float r = 0.0f;
			for( int k = 0; k < 4; k++ ) r = std::max( r, B.curvePoints[c.first + k].w );
			r *= 1.01f;
			for( int k = 0; k < 4; k++ ){
				const float4& q = B.curvePoints[key * nPts + c.first + k];
				b.minX = std::min( b.minX, q.x - r );  b.maxX = std::max( b.maxX, q.x + r );
				b.minY = std::min( b.minY, q.y - r );  b.maxY = std::max( b.maxY, q.y + r );
				b.minZ = std::min( b.minZ, q.z - r );  b.maxZ = std::max( b.maxZ, q.z + r );
			}
			boxes.push_back( b );
		}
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
	//  8 the subsurface walk's own surfaces (above)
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
		for( const Run& R : runs ) add( R.h, R.sphere ? 2 : 0, R.shell ? 4 : 1, (int)R.first );
		if( hair.h ) add( hair.h, 4, 1, 0 );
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
	const double tBuild = ms( t0 ) - tInit;

	// module, program groups, pipeline (opt.warm: kept for the next frame that needs the same)
	const unsigned traceDepth = needWhitted ? 13 : 1;
	PipeSet ownPipe;
	PipeSet* ps = nullptr;
	// mrt-92: the glare raygens only with glare (a GpuCamera::glare table to read)
	const bool glare = camIn.glareF > 0.0 && camIn.glare && camIn.glare->n > 0;
	// mrt-171, 181: lamp paths and lamps joined to a camera with a lens; the program of `everywhere` has it too
	const bool lampLens = B.lampCam.lens != 0 && !B.everywhere;
	const bool wax = B.throughWax && !lampLens, gloss = B.onFromGloss && !lampLens;		// (makePipeline: a lens's program has them)
	// mrt-168: both ways at glass, when the path tracer meets glass or a thin-walled sheet
	bool bothWays = false;
	if( !whitted && scene.settings.glassSplit )
		for( const GpuMaterial& m : B.materials ) if( m.glass.on || m.kind == MAT_SHEET ) bothWays = true;
	const bool imaging = bothWays && B.lampImages.on;		// mrt-182, in the same programs
	const bool joining = bothWays && ( !B.joinNodes.empty() || imaging );		// mrt-174
	// mrt-180: one program with every switch's code (LaunchParams::lampAll says which are on)
	const bool everywhere = B.everywhere;
	const bool joinCode = joining || everywhere;
	// mrt-184: light samples for rough mirrors, when the path tracer meets one. Their IRs have the code
	//  of both ways at glass (never run without glass), and the wax's only with the gloss's. The programs
	//  of `everywhere` and of a lens have it, with all the others
	bool roughLights = false;
	if( !whitted && scene.settings.glossLightSamples && !scene.settings.glossCone )
		for( const GpuMaterial& m : B.materials )
			if( m.kind == MAT_PHONG && m.gloss > 0.0f && fmaxf( m.reflect.x, fmaxf( m.reflect.y, m.reflect.z ) ) > 0.0f ) roughLights = true;
	if( roughLights && !everywhere && !lampLens ){
		bool glass = false;
		for( const GpuMaterial& m : B.materials ) if( m.glass.on || m.kind == MAT_SHEET ) glass = true;
		const char* needs = glass && !bothWays ? "glass_split on" : B.throughWax && !B.onFromGloss ? "gloss_lamp_paths on" : nullptr;
		if( needs ){ cerr << "gloss light samples: off (with --gpu they need " << needs << " here)" << endl;  roughLights = false; }
		else bothWays = true;
	}
	// mrt-186: glare_aimed, glare_wavelengths. Their IRs have the code of both ways at glass, and none
	//  of the lamp paths' (the program of `everywhere` for a camera with stars or glare has both)
	bool aim = !whitted && ( ( glare && camIn.glareAimed ) || ( camIn.diffract && camIn.psfSums ) );
	if( aim && !everywhere && !lampLens ){
		bool glass = false;
		for( const GpuMaterial& m : B.materials ) if( m.glass.on || m.kind == MAT_SHEET ) glass = true;
		if( ( glass && !bothWays ) || joining || B.throughWax ){
			cerr << "glare_aimed, glare_wavelengths: off (with --gpu they need " << ( joining || B.throughWax ? "lamp_paths off" : "glass_split on" ) << " here)" << endl;
			aim = false;
		}
		else bothWays = true;
	}
	for( PipeSet& w : warm.pipes )
		if( w.motion == hasMotion && w.curves == hasCurves && w.curveMotion == ( B.curveKeys > 1 ) && w.depth == traceDepth && w.stars == camIn.stars
				&& w.glare == glare && w.split == bothWays && w.join == joinCode && w.all == everywhere && w.lens == lampLens && w.rough == roughLights && w.aim == aim && w.wax == wax && w.gloss == gloss ) ps = &w;
	if( !ps ){
		ownPipe.motion = hasMotion;  ownPipe.curves = hasCurves;  ownPipe.curveMotion = B.curveKeys > 1;  ownPipe.depth = traceDepth;  ownPipe.stars = camIn.stars;
		ownPipe.glare = glare;  ownPipe.split = bothWays;  ownPipe.join = joinCode;  ownPipe.all = everywhere;  ownPipe.lens = lampLens;  ownPipe.rough = roughLights;  ownPipe.aim = aim;  ownPipe.wax = wax;  ownPipe.gloss = gloss;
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
	std::vector<SbtRecord<Empty>> cc( joinCode ? 5 : 3 );		// by SBT index: 0 mnee, 1 direct, 2 glow, 3 join, 4 image
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[12], &cc[0] ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[13], &cc[1] ) );
	OPTIX_CHECK( optixSbtRecordPackHeader( groups[17], &cc[2] ) );
	if( joinCode ){
		OPTIX_CHECK( optixSbtRecordPackHeader( groups[15], &cc[3] ) );
		OPTIX_CHECK( optixSbtRecordPackHeader( groups[16], &cc[4] ) );
		OPTIX_CHECK( optixSbtRecordPackHeader( ps->imageModule ? ps->imageGroups[18] : groups[18], &rgImages ) );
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
		SbtRecord<Empty> msFew[2] = { ms3[0], ms3[1] }, hgFew[5] = {};
		hgFew[3] = hg[3];  hgFew[4] = hg[4];
		if( ps->imageModule ){		// (MRT_IMAGE_REGS: the second module's groups; never with hair)
			OPTIX_CHECK( optixSbtRecordPackHeader( ps->imageGroups[1], &msFew[0] ) );
			OPTIX_CHECK( optixSbtRecordPackHeader( ps->imageGroups[2], &msFew[1] ) );
			OPTIX_CHECK( optixSbtRecordPackHeader( ps->imageGroups[3], &hgFew[3] ) );
			OPTIX_CHECK( optixSbtRecordPackHeader( ps->imageGroups[4], &hgFew[4] ) );
		}
		std::vector<SbtRecord<Empty>> hitFew{ hgFew[3], hgFew[3], hgFew[4], hgFew[4] };
		if( hasCurves ){ hitFew.push_back( hg[6] );  hitFew.push_back( hg[6] );  hitFew.push_back( hg[7] );  hitFew.push_back( hg[7] ); }
		else for( int k = 0; k < 2; k++ ){ hitFew.push_back( hgFew[3] );  hitFew.push_back( hgFew[3] ); }
		if( !dMsImages.upload( std::vector<SbtRecord<Empty>>{ msFew[0], msFew[1], msFew[0] } ) || !dHgImages.upload( hitFew ) ) return false;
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
	auto put = [&]( SceneBuf& out, const std::string& name, const auto& vec ) -> bool {
		const unsigned char* src = (const unsigned char*)vec.data();
		const size_t bytes = vec.size() * sizeof( vec[0] );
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
	SceneBuf dMat, dTri, dSph, dLights, dEmit, dCdf, dEnvRgb, dEnvFunc, dEnvCond, dEnvMarg;
	DevBuf dAccum, dAlb, dNor, dParams;
	if( !put( dMat, "Mat", B.materials ) || !put( dTri, "Tri", B.triangles ) || !put( dSph, "Sph", B.spheres )
			|| !put( dLights, "Lights", B.lights ) || !put( dEmit, "Emit", B.emitters ) || !put( dCdf, "Cdf", B.emitterCdf )
			|| !put( dEnvRgb, "EnvRgb", B.envRgb ) || !put( dEnvFunc, "EnvFunc", B.envFunc ) || !put( dEnvCond, "EnvCond", B.envCond )
			|| !put( dEnvMarg, "EnvMarg", B.envMarg ) ){
		cerr << "gpu: out of device memory (scene data)" << endl;
		return false;
	}
	// group A: images, solid textures, the triangles' texture data, spectrum.h's table
	std::vector<SceneBuf> dImageData( B.images.size() );
	// an image_texture's levels, as floats in one buffer (GpuImage::off), converted and sent
	//  a piece at a time
	std::vector<float> piece;
	auto putImage = [&]( SceneBuf& out, const GpuImage& g, const image_texture* t ) -> bool {
		const int last = g.levels - 1;
		const size_t bytes = ( g.off[last] + (size_t)g.lw[last] * g.lh[last] * 3 ) * sizeof( float );
		sceneBytes += bytes;
		const auto key = std::make_pair( t->id, g.levels );
		if( opt.warm ){
			auto it = warm.images.find( key );
			if( it != warm.images.end() ){ out.d = it->second;  return true; }
		}
		auto d = std::make_shared<DevBuf>();
		if( !d->alloc( bytes ) ) return false;
		piece.resize( (size_t)1 << 20 );
		for( int l = 0; l < g.levels; l++ ){
			const size_t n = (size_t)g.lw[l] * g.lh[l] * 3;
			for( size_t o = 0; o < n; o += piece.size() ){
				const size_t m = std::min( piece.size(), n - o );
				t->copyLevel( l, o, m, piece.data() );
				if( cudaMemcpy( d->as<float>() + g.off[l] + o, piece.data(), m * sizeof( float ),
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
		B.images[i].rgb = dImageData[i].as<float>();
	}
	std::vector<float> lambdaW( spectrum::BINS * 3 ), lambdaCdf( spectrum::BINS + 1 );
	{
		const spectrum::Table& t = spectrum::table();
		for( int i = 0; i < spectrum::BINS; i++ )
			for( int c = 0; c < 3; c++ ) lambdaW[3 * i + c] = (float)t.w[i][c];
		for( int i = 0; i <= spectrum::BINS; i++ ) lambdaCdf[i] = (float)t.cdf[i];
	}
	static_assert( spectrum::BINS == LAMBDA_BINS, "glass.h's table size is spectrum.h's" );
	SceneBuf dImages, dProcs, dTriTex, dLambdaW, dLambdaCdf;
	if( !put( dImages, "Images", B.images ) || !put( dProcs, "Procs", B.procs ) || !put( dTriTex, "TriTex", B.triTex )
			|| !put( dLambdaW, "LambdaW", lambdaW ) || !put( dLambdaCdf, "LambdaCdf", lambdaCdf ) ){
		cerr << "gpu: out of device memory (textures)" << endl;
		return false;
	}
	const size_t numPix = (size_t)camIn.numX * camIn.numY;
	if( !dAccum.alloc( numPix * sizeof( float4 ) ) || !dAlb.alloc( numPix * sizeof( float4 ) )
			|| !dNor.alloc( numPix * sizeof( float4 ) ) || !dParams.alloc( sizeof( LaunchParams ) ) ){
		cerr << "gpu: out of device memory (image)" << endl;
		return false;
	}
	CUDA_CHECK( cudaMemset( dAccum.p, 0, dAccum.bytes ) );
	CUDA_CHECK( cudaMemset( dAlb.p, 0, dAlb.bytes ) );
	CUDA_CHECK( cudaMemset( dNor.p, 0, dNor.bytes ) );

	LaunchParams P;
	memset( &P, 0, sizeof( P ) );
	P.accum = dAccum.as<float4>();  P.aovAlbedo = dAlb.as<float4>();  P.aovNormal = dNor.as<float4>();
	// mrt-168: the waiting branches' buffer, for launches of at most POOL_PIXELS pixels (8 rows
	//  at least). An IR without it has a shorter LaunchParams, and OptiX wants that one's size
	const double mostMs = launchMost(), fewMs = mostMs > 1000.0 * BAND_SECONDS ? 0.45 * mostMs : 0.25 * mostMs;		// longer than most: smaller launches; under few: larger ones
	const size_t glowBytes = B.media.numGrids ? GLOW_WAIT * sizeof( GpuGlowRay ) : 0;		// mrt-167: a pixel's waiting rays
	unsigned poolPixels = (unsigned)split::POOL_PIXELS;
	if( mostMs > 1000.0 * BAND_SECONDS ){		// (only if two thirds of the free memory hold it)
		size_t room = 0, all = 0;
		CUDA_CHECK( cudaMemGetInfo( &room, &all ) );
		while( poolPixels < (unsigned)split::POOL_PIXELS * 8 && (size_t)poolPixels * 2 * ( split::MAX_WAITING * (size_t)JOIN_BRANCH_BYTES + AIM_FAN_BYTES + glowBytes ) < room / 3 * 2 ) poolPixels *= 2;
	}
	const unsigned maxBand = !bothWays && !glowBytes ? camIn.numY
		: std::min( camIn.numY, std::max( 8u, poolPixels / std::max( 1u, camIn.numX ) ) );
	static_assert( alignof( LaunchParams ) == 8, "the shorter ones end where the next member starts" );
	const size_t paramsSize = everywhere || lampLens ? sizeof( LaunchParams ) : aim ? offsetof( LaunchParams, lampCam )
		: joining ? offsetof( LaunchParams, lampAll ) : bothWays ? offsetof( LaunchParams, join ) : offsetof( LaunchParams, splitPool );
	DevBuf dSplit;
	if( bothWays && !dSplit.alloc( (size_t)camIn.numX * maxBand * split::MAX_WAITING * ( joinCode ? (size_t)JOIN_BRANCH_BYTES : (size_t)split::BRANCH_BYTES ) ) ){
		cerr << "gpu: out of device memory (glass_split)" << endl;
		return false;
	}
	P.splitPool = dSplit.p;
	DevBuf dGlowRays;
	if( glowBytes && !dGlowRays.alloc( (size_t)camIn.numX * maxBand * glowBytes ) ){
		cerr << "gpu: out of device memory (aim_at_glow)" << endl;
		return false;
	}
	P.lampAll = B.lampAll;
	P.lampAll.split = bothWays ? 1 : 0;
	P.lampAll.rough = roughLights ? 1 : 0;
	// mrt-179: the aimed bounce's rays and its tree (aim.cuh)
	DevBuf dFans;
	SceneBuf dAimPlaces, dAimNodes, dAimRoots;
	if( !B.aimRoots.empty() && !everywhere ) cerr << "gpu: warning: lamp_aim is only on with lamp_paths_everywhere" << endl;
	if( everywhere && !B.aimRoots.empty() ){
		static_assert( sizeof( GpuAimPlace ) == sizeof( guiding::SNode ) && sizeof( GpuAimNode ) == sizeof( guiding::QNode ), "copied as they are" );
		if( !dFans.alloc( (size_t)camIn.numX * maxBand * AIM_FAN_BYTES ) || !put( dAimPlaces, "AimPlaces", B.aimPlaces )
				|| !put( dAimNodes, "AimNodes", B.aimNodes ) || !put( dAimRoots, "AimRoots", B.aimRoots ) ){
			cerr << "gpu: out of device memory (lamp_aim)" << endl;
			return false;
		}
		P.aim.on = 1;
		P.aim.places = dAimPlaces.as<GpuAimPlace>();  P.aim.nodes = dAimNodes.as<GpuAimNode>();  P.aim.roots = dAimRoots.as<int>();
		P.aim.lo = make_float3( (float)B.aimLo[0], (float)B.aimLo[1], (float)B.aimLo[2] );
		P.aim.ext = make_float3( (float)B.aimExt[0], (float)B.aimExt[1], (float)B.aimExt[2] );
		P.aim.fans = dFans.p;
	}
	P.sampleCount = std::max( 1, opt.samples );
	P.seed = opt.seed;
	P.stratify = !opt.stratify ? 0 : scene.settings.evenLightSamples ? 2 : 1;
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
		C.glareF = (float)camIn.glareF;  C.glareNee = camIn.glareNee;
		C.glCdf = dGlCdf.as<float>();  C.glH = dGlH.as<float>();  C.glDens = dGlDens.as<float>();
		C.glN = camIn.glare->n;  C.glA = camIn.glare->a;  C.glDs = camIn.glare->ds;
	}
	DevBuf dPsfSums;
	if( aim && camIn.diffract && camIn.psfSums ){		// mrt-186
		if( !dPsfSums.upload( *camIn.psfSums ) ){ cerr << "gpu: out of device memory (glare_wavelengths)" << endl;  return false; }
		P.camAim.psfSums = dPsfSums.as<double>();
	}
	P.handle = hTop;
	P.materials = dMat.as<GpuMaterial>();
	P.triangles = dTri.as<GpuTriangle>();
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
	P.lights = dLights.as<GpuLight>();  P.numLights = (int)B.lights.size();
	P.emitters = dEmit.as<GpuEmitter>();  P.emitterCdf = dCdf.as<float>();
	P.numEmitters = (int)B.emitters.size();  P.emitterPower = B.emitterPower;
	P.env = B.env;
	P.env.rgb = dEnvRgb.as<float>();  P.env.func = dEnvFunc.as<float>();
	P.env.condCdf = dEnvCond.as<float>();  P.env.margCdf = dEnvMarg.as<float>();
	P.envVisible = scene.settings.envVisible;
	P.numTraced = 0;
	for( const GpuLight& g : B.lights ) P.numTraced += g.traced ? 1 : 0;
	P.lightSampling = scene.settings.lightSampling;
	P.maxBounces = scene.settings.bounceLimit();
	P.maxVertices = scene.settings.vertexLimit();
	DevBuf dCut;		// the paths the safety limit cut: their number (unsigned), their throughput (float)
	P.cutPaths = nullptr;  P.cutLeft = nullptr;
	if( !whitted && scene.settings.maxBounces < 0 ){
		if( !dCut.alloc( 8 ) ){ cerr << "gpu: out of device memory (path count)" << endl;  return false; }
		CUDA_CHECK( cudaMemset( dCut.p, 0, dCut.bytes ) );
		P.cutPaths = dCut.as<unsigned>();  P.cutLeft = dCut.as<float>() + 1;
	}
	P.clampIndirect = (float)scene.settings.clampIndirect;
	P.linear = scene.settings.tonemap != TONEMAP_NONE;
	P.bgBottom = F3( scene.backgroundToward( gmVector3( 0, -1, 0 ) ) );
	P.bgTop = F3( scene.backgroundToward( gmVector3( 0, 1, 0 ) ) );
	P.lambdaW = dLambdaW.as<float>();  P.lambdaCdf = dLambdaCdf.as<float>();
	P.images = dImages.as<GpuImage>();
	P.texFilter = texfilter::enabled ? 1 : 0;
	P.glossCone = scene.settings.glossCone ? 1 : 0;
	P.layersWeighted = scene.settings.layersWeighted ? 1 : 0;
	P.spectralLanes = scene.spectralLanes();		// mrt-102: hero-wavelength lanes (1: the hero alone)
	P.shadingPhong = scene.settings.shadingPhong ? 1 : 0;
	P.procTex = dProcs.as<GpuProcTex>();
	P.triTex = B.triTex.empty() ? nullptr : dTriTex.as<GpuTriTex>();
	// group C: the spectral pool and tables, the media
	SceneBuf dSpecPool, dLightSpd, dLightBase, dMatSpec, dFluors, dVolumes, dBlackbody;
	if( !put( dSpecPool, "SpecPool", B.specPool ) || !put( dLightSpd, "LightSpd", B.lightSpd ) || !put( dLightBase, "LightBase", B.lightBase )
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
		cerr << "gpu: out of device memory (aim_at_glow)" << endl;
		return false;
	}
	P.media.grids = dGlowGrids.as<GlowGrid>();
	P.media.glowRays = dGlowRays.as<GpuGlowRay>();
	// a spectral scene's clamp is scaled as path.cc's (Scene::spectralClampScale)
	P.clampIndirect = (float)( scene.settings.clampIndirect * B.clampScale );
	// group D: Whitted, NPR
	SceneBuf dHatches, dStipples;
	DevBuf dInk;
	if( !put( dHatches, "Hatches", B.hatches ) || !put( dStipples, "Stipples", B.stipples ) || !dInk.alloc( numPix * sizeof( float ) ) ){
		cerr << "gpu: out of device memory (hatching)" << endl;
		return false;
	}
	CUDA_CHECK( cudaMemset( dInk.p, 0, dInk.bytes ) );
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
	SceneBuf dMneeMirrors, dMneeGlass;
	P.mneeOn = 0;
	P.mneeDisp = 0;
	P.mneeRough = 0;
	if( scene.mneeActive() ){
		if( !put( dMneeMirrors, "MneeMirrors", B.mneeMirrors ) || !put( dMneeGlass, "MneeGlass", B.mneeGlass ) ){
			cerr << "gpu: out of device memory (traced caustics)" << endl;
			return false;
		}
		P.mneeOn = 1;
		P.mneeMirrors = dMneeMirrors.as<GpuMneeMirror>();
		P.numMneeMirrors = (int)B.mneeMirrors.size();
		P.mneeGlass = dMneeGlass.as<GpuMneeGlass>();
		P.numMneeGlass = (int)B.mneeGlass.size();
		P.mneeDisp = scene.mneeDispersive() ? 1 : 0;
		P.mneeRough = scene.mneeRoughGlass() ? 1 : 0;
	}
	// paths from the lamps (mrt-160, programs.cu __raygen__lamps): on as the CPU decided
	SceneBuf dLampSurf, dLampPA, dLampLights, dLampTargets, dLampBalls;
	DevBuf dLampOut;
	P.lamp = B.lamps;
	P.lamp.reorder = reorderOn() ? 1 : 0;		// mrt-193 (GpuLamps::reorder: the camera's paths read it too)
	if( getenv( "MRT_REORDER" ) ){		// a measuring run: what ran, and whether this card reorders at all
		unsigned sorts = 0;
		const OptixResult r = optixDeviceContextGetProperty( ctx, OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING, &sorts, sizeof( sorts ) );
		cerr << "gpu: thread reordering " << ( P.lamp.reorder ? "on" : "off" ) << " (MRT_REORDER); the card "
			<< ( r != OPTIX_SUCCESS ? "does not say whether it reorders"
				: ( sorts & OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING_FLAG_STANDARD ) ? "reorders" : "does not reorder (optixReorder does nothing on it)" ) << endl;
	}
	if( P.lamp.on ){
		if( !put( dLampSurf, "LampSurf", B.lampSurf ) || !put( dLampPA, "LampPA", B.lampLightPA ) || !put( dLampLights, "LampLights", B.lampLights )
				|| !put( dLampTargets, "LampTargets", B.lampTargets ) || !put( dLampBalls, "LampBalls", B.lampBalls ) || !dLampOut.alloc( numPix * 3 * sizeof( long long ) ) ){
			cerr << "gpu: out of device memory (lamp paths)" << endl;
			return false;
		}
		P.lamp.surf = dLampSurf.as<GpuLampSurf>();
		P.lamp.lightPA = dLampPA.as<float>();
		P.lamp.lights = dLampLights.as<GpuLampLight>();  P.lamp.numLights = (int)B.lampLights.size();
		P.lamp.targets = dLampTargets.as<GpuLampTarget>();  P.lamp.numTargets = (int)B.lampTargets.size();
		P.lamp.balls = dLampBalls.as<GpuLampBall>();  P.lamp.numBalls = (int)B.lampBalls.size();
		P.lamp.out = dLampOut.as<long long>();
	}
	// joined to the camera through glass (mrt-174, mesh_join.cuh)
	SceneBuf dJoinStarts, dJoinFirst, dJoinOrder, dJoinNodes;
	DevBuf dJoinCounts, dJobs[2], dJobCount;		// (mrt-179: the lamp paths' trials, two queues in turn)
	enum { JOIN_QUEUE = 1 << 20 };
	if( joining && !B.joinNodes.empty() ){
		if( !put( dJoinStarts, "JoinStarts", B.joinStarts ) || !put( dJoinFirst, "JoinFirst", B.joinFirst ) || !put( dJoinOrder, "JoinOrder", B.joinOrder )
				|| !put( dJoinNodes, "JoinNodes", B.joinNodes ) || !dJoinCounts.alloc( JOIN_COUNTS * sizeof( unsigned long long ) ) ){
			cerr << "gpu: out of device memory (mesh_join)" << endl;
			return false;
		}
		CUDA_CHECK( cudaMemset( dJoinCounts.p, 0, dJoinCounts.bytes ) );
		P.join = { dJoinStarts.as<GpuJoinStart>(), dJoinFirst.as<int>(), dJoinOrder.as<int>(), dJoinNodes.as<GpuJoinNode>(),
			dJoinCounts.as<unsigned long long>(), (float)B.joinCell, B.joinNx, B.joinNy };
		const size_t sent = B.joinStarts.size() * sizeof( GpuJoinStart ) + ( B.joinFirst.size() + B.joinOrder.size() ) * sizeof( int ) + B.joinNodes.size() * sizeof( GpuJoinNode );
		for( DevBuf& q : dJobs ) if( !q.alloc( JOIN_QUEUE * sizeof( GpuJoinJob ) ) ){ cerr << "gpu: out of device memory (mesh_join's queue)" << endl;  return false; }
		if( !dJobCount.alloc( sizeof( unsigned ) ) ) return false;
		cerr << "gpu: mesh join: " << B.joinStarts.size() << " starts, " << sent / 1048576.0 << " MiB on the device" << endl;
	}
	// lamps seen through glass alone (mrt-182, mesh_join.cuh)
	SceneBuf dImageOpen, dImagePixels;
	DevBuf dImageCounts, dImageOut, dImagePixSum, dImageState, dImageLanes, dImageMarks, dImageClocks, dImageOrder, dImageJobRays, dImageSm;
	// mrt-199: the jobs dealt to the lanes from a list (GpuImages::order): pixels in Z order, so that the jobs at work at a time
	//  lie in a compact patch of the picture and not along two rows; the counting points' with the marked cells' jobs first (the
	//  longest first: the last ones dealt are short). Each lane takes the next as it comes. MRT_IMAGE_ORDER (to time them): 0 by
	//  number, as before; 2 the list in rounds (lane i takes i, i + width, ...). The picture is the same: a job's points are traced
	//  by one lane, in their order, with its own random numbers, whatever lane and whenever. 3: the counting jobs the costliest
	//  first (by their points and the rays a marking point of their pixel took: buckets of 2x, each in the order of 1), so that the
	//  last jobs dealt are short and the card does not run with a few long jobs alone at the end (the tail: imageTail).
	//  The default is 3 (measured, 480 wine, g4, o/j7.win: counting 27.65 s against 29.96 by 1, the same bytes)
	const int imageOrderMode = getenv( "MRT_IMAGE_ORDER" ) ? atoi( getenv( "MRT_IMAGE_ORDER" ) ) : 3;
	const bool imageOrder = imageOrderMode != 0;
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
		// mrt-193 (types.h): a job is up to IMAGE_JOB points of one cell; with 1 cell, the jobs of before the cells.
		//  mrt-199: each point its own random numbers (MRT_IMAGE_POINTSEED=0: the jobs', as before), and then jobPoints points a job
		//  (MRT_IMAGE_JOB, at most IMAGE_JOB): the long jobs no longer hold the card at the end of the phase
		const char* seedEnv = getenv( "MRT_IMAGE_POINTSEED" );
		const bool pointSeed = !( seedEnv && !strcmp( seedEnv, "0" ) );
		const int jobPoints = getenv( "MRT_IMAGE_JOB" ) ? std::max( 1, std::min( (int)IMAGE_JOB, atoi( getenv( "MRT_IMAGE_JOB" ) ) ) ) : (int)IMAGE_JOB;
		const int cc = T.cells * T.cells, parts = ( T.full + jobPoints - 1 ) / jobPoints, each = cc * parts;
		const size_t jobs = T.pixels.size() * each;
		if( jobs >= (size_t)1 << 30 ){ cerr << "gpu: lamp images: too many points" << endl;  return false; }
		imageLanes = std::min( jobs, imageLaneMost() );		// (mrt-193: MRT_IMAGE_LANES)
		if( !put( dImageOpen, "ImageOpen", T.open ) || !put( dImagePixels, "ImagePixels", T.pixels ) || !dImageCounts.alloc( IMAGE_COUNTS * sizeof( unsigned long long ) )
				|| !dImageState.alloc( 2 * sizeof( unsigned ) ) || !dImageLanes.alloc( imageLanes * IMAGE_LANE_BYTES )
				|| ( pointSeed ? !dImagePixSum.alloc( T.pixels.size() * 3 * sizeof( unsigned long long ) ) : !dImageOut.alloc( jobs * sizeof( float3 ) ) )
				|| !dImageMarks.alloc( T.open.size() * cc ) || ( imageOrder && !dImageOrder.alloc( jobs * sizeof( unsigned ) ) ) ){
			cerr << "gpu: out of device memory (lamp images)" << endl;
			return false;
		}
		CUDA_CHECK( cudaMemset( dImageCounts.p, 0, dImageCounts.bytes ) );
		CUDA_CHECK( cudaMemset( dImageMarks.p, 0, dImageMarks.bytes ) );
		P.lampSeen = { 1, 0, (float)T.n, (float)T.limit, T.points, 0, (unsigned)jobs, each, dImageOpen.as<char>(), dImagePixels.as<int>(),
			dImageCounts.as<unsigned long long>(), dImageState.as<unsigned>(), dImageLanes.as<char>(), dImageOut.as<float3>(),
			T.cells, T.full, T.few, parts, T.markEach, 0, dImageMarks.as<unsigned char>(), T.mirror ? 1 : 0 };
		P.lampSeen.jobPoints = jobPoints;  P.lampSeen.pointSeed = pointSeed ? 1 : 0;
		P.lampSeen.pixelSum = pointSeed ? dImagePixSum.as<unsigned long long>() : nullptr;
		if( pointSeed ) P.lampSeen.out = nullptr;
		cerr << "gpu: lamp images: " << jobPoints << " points a job, " << ( pointSeed ? "each point its own random numbers, the light summed by pixel in fixed point"
			: "the jobs' random numbers and float sums (MRT_IMAGE_POINTSEED=0)" ) << endl;
		cerr << "gpu: lamp images: " << ( dImageOut.bytes + dImagePixSum.bytes + dImageLanes.bytes + dImageMarks.bytes ) / 1048576.0 << " MiB on the device" << endl;
		// mrt-199 (measuring only): each lane's clock counts (types.h IMAGE_CLOCKS), reported by phase (imageClocks below)
		if( getenv( "MRT_IMAGE_CLOCKS" ) && !strcmp( getenv( "MRT_IMAGE_CLOCKS" ), "1" ) ){
			if( !dImageClocks.alloc( imageLanes * IMAGE_CLOCKS * sizeof( unsigned long long ) ) ){ cerr << "gpu: out of device memory (lamp images' clocks)" << endl;  return false; }
			CUDA_CHECK( cudaMemset( dImageClocks.p, 0, dImageClocks.bytes ) );
			P.lampSeen.clocks = dImageClocks.as<unsigned long long>();
			// and the lanes at work on each SM at once (mesh_join.cuh imageRun; 128 SMs at most, %smid & 127)
			if( !dImageSm.alloc( 256 * sizeof( unsigned ) ) ){ cerr << "gpu: out of device memory (lamp images' SM counts)" << endl;  return false; }
			CUDA_CHECK( cudaMemset( dImageSm.p, 0, dImageSm.bytes ) );
			P.lampSeen.smLanes = dImageSm.as<unsigned>();
		}
		// mrt-199: each job's rays (ORDER 3 reads the marking jobs'; with the clocks, both phases' are reported)
		if( imageOrderMode == 3 || P.lampSeen.clocks ){
			if( !dImageJobRays.alloc( jobs * sizeof( unsigned ) ) ){ cerr << "gpu: out of device memory (lamp images' job rays)" << endl;  return false; }
			CUDA_CHECK( cudaMemset( dImageJobRays.p, 0, dImageJobRays.bytes ) );
			P.lampSeen.jobRays = dImageJobRays.as<unsigned>();
		}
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
	P.lensLamps = B.lensLamps;
	P.hasShells = B.shellBase < (int)B.triangles.size();
	P.inkOn = 0;
	for( const GpuMaterial& gm : B.materials ) P.inkOn |= gm.w.ink;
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
	const auto tRender = clock::now();
	// the first launch is small (a long first launch could already trip the watchdog)
	unsigned band = std::min( maxBand, std::max( 8u, 32768u / std::max( 1u, camIn.numX ) ) );
	cudaEvent_t e0, e1;
	CUDA_CHECK( cudaEventCreate( &e0 ) );
	CUDA_CHECK( cudaEventCreate( &e1 ) );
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
	const unsigned long long mergeEach = (unsigned long long)numPix * scene.lampPathsEach();		// lamp paths a pass
	DevBuf dMergeHits, dMergeHead, dMergeCount, dMergeCounts;
	unsigned long long mergeKept = 0;
	int mergeGrown = 0;
	double mergeMs = 0.0;
	// room for `cap` hits, and a bucket each at least
	auto mergeRoom = [&]( unsigned long long cap ) -> bool {
		cap = std::min<unsigned long long>( std::max<unsigned long long>( cap, 1024 ), 1ull << 30 );
		unsigned size = 1024;
		while( size < cap ) size <<= 1;
		if( !dMergeHits.alloc( (size_t)cap * sizeof( GpuMergeHit ) ) || ( dMergeHead.bytes != (size_t)size * sizeof( int ) && !dMergeHead.alloc( (size_t)size * sizeof( int ) ) ) ){
			cerr << "gpu: out of device memory (--merge: a store of " << cap << " hits)" << endl;
			return false;
		}
		P.merge.hits = dMergeHits.as<GpuMergeHit>();  P.merge.head = dMergeHead.as<int>();
		P.merge.cap = (unsigned)cap;  P.merge.mask = size - 1;
		CUDA_CHECK( cudaMemset( dMergeHead.p, 0xFF, dMergeHead.bytes ) );		// (no lists before the first pass: glare_aimed's camera pass)
		return true;
	};
	if( merging && ( P.adaptive || P.noiseMode || ( joining && !B.joinNodes.empty() ) ) ){
		// (mray.cc rules these out: a pilot pass would trace a pass's lamp paths twice, and the join's queue is not set up here)
		cerr << "gpu: --merge: not with adaptive or noise-target sampling, nor with the join through glass meshes" << endl;
		return false;
	}
	if( merging ){
		const ::merge::Store& S = scene.merges;
		// MRT_MERGE_ROOM: the store's first size in hits (a test of its growing); else a quarter of a hit a lamp path
		const char* room = getenv( "MRT_MERGE_ROOM" );
		const unsigned long long zero[MERGE_COUNTS] = {};
		if( !mergeRoom( room ? strtoull( room, nullptr, 10 ) : mergeEach / 4 ) || !dMergeCount.alloc( sizeof( unsigned ) ) || !dMergeCounts.alloc( sizeof( zero ) ) ){
			cerr << "gpu: out of device memory (--merge)" << endl;
			return false;
		}
		CUDA_CHECK( cudaMemcpy( dMergeCounts.p, zero, sizeof( zero ), cudaMemcpyHostToDevice ) );
		P.merge.count = dMergeCount.as<unsigned>();  P.merge.counts = dMergeCounts.as<unsigned long long>();
		P.merge.ref = (float)S.ref;  P.merge.eye = make_float3( (float)S.eye[0], (float)S.eye[1], (float)S.eye[2] );
		P.merge.paths = (float)mergeEach;  P.merge.again = 0;
		P.merge.wax = S.wax ? 1 : 0;
	}
	// lamp paths from .. to - 1 of the picture's (again: a second time, for the store only: programs.cu lampAdd)
	auto mergeLamps = [&]( unsigned long long from, unsigned long long to, int again ) -> bool {
		sbt.raygenRecord = dRgLamps.dptr();
		for( unsigned long long at = from; at < to; ){
			LaunchParams L = P;
			L.lamp.first = at;  L.merge.again = again;
			const unsigned long long w = std::min<unsigned long long>( lampStretch, to - at );
			float launchMs = 0.0f;
			CUDA_CHECK( cudaMemcpy( dParams.p, &L, sizeof( L ), cudaMemcpyHostToDevice ) );
			CUDA_CHECK( cudaEventRecord( e0 ) );
			OPTIX_CHECK( optixLaunch( pipeline, 0, dParams.dptr(), paramsSize, &sbt, (unsigned)w, 1, 1 ) );
			CUDA_CHECK( cudaEventRecord( e1 ) );
			CUDA_CHECK( cudaEventSynchronize( e1 ) );
			CUDA_CHECK( cudaEventElapsedTime( &launchMs, e0, e1 ) );
			at += w;  mergeMs += launchMs;
			if( launchMs > mostMs && lampStretch > 1024 ) lampStretch /= 2;
			else if( launchMs < fewMs && w == lampStretch && lampStretch < ( (size_t)1 << 28 ) ) lampStretch *= 2;
		}
		sbt.raygenRecord = dRg.dptr();
		return true;
	};
	// before the camera's sample k: the pass's radius, its lamp paths, their hits in the store
	auto mergePass = [&]( int k ) -> bool {
		const ::merge::Store& S = scene.merges;
		const double coef = S.c0 * S.pix * std::pow( (double)( k + 1 ), -1.0 / 6.0 );		// merge::Store::begin
		P.merge.coef = (float)coef;  P.merge.inv0 = (float)( 1.0 / ( 2.0 * coef * S.ref ) );
		for( int again = 0; ; again++ ){
			unsigned kept = 0;
			CUDA_CHECK( cudaMemcpy( dMergeCount.p, &kept, sizeof( kept ), cudaMemcpyHostToDevice ) );
			CUDA_CHECK( cudaMemset( dMergeHead.p, 0xFF, dMergeHead.bytes ) );
			if( !mergeLamps( (unsigned long long)k * mergeEach, (unsigned long long)( k + 1 ) * mergeEach, again ) ) return false;
			CUDA_CHECK( cudaMemcpy( &kept, dMergeCount.p, sizeof( kept ), cudaMemcpyDeviceToHost ) );
			if( kept <= P.merge.cap ){ mergeKept += kept;  return true; }
			// some were lost: the same paths again into a store that holds them all, without their own picture
			if( again ){ cerr << "gpu: --merge: pass " << k << " kept " << kept << " hits the second time, more than the " << P.merge.cap << " of the first" << endl;  return false; }
			if( !mergeRoom( (unsigned long long)kept + kept / 4 ) ) return false;
			mergeGrown++;
		}
	};
	auto traceLamps = [&]( unsigned long long count ) -> bool {
		CUDA_CHECK( cudaMemset( dLampOut.p, 0, dLampOut.bytes ) );
		const unsigned long long total = count * numPix * scene.lampPathsEach();
		// mrt-179: the paths' trials of the mesh join's starts wait in a queue; a launch does one of each job, and those
		//  with more to ask go into the other queue. Which launch does a job changes nothing: the picture is a sum of integers
		const bool queue = joining && !B.joinNodes.empty();
		unsigned waiting = 0;
		int which = 0;
		unsigned long long jobRuns = 0, jobsDone = 0, launches = 0;
		double jobMs = 0.0, longest = 0.0, pathMs = 0.0, pathLongest = 0.0;
		size_t jobStretch = 1 << 16;
		auto counted = [&]( unsigned& n ) -> bool { CUDA_CHECK( cudaMemcpy( &n, dJobCount.p, sizeof( n ), cudaMemcpyDeviceToHost ) );  return true; };
		auto setCount = [&]( unsigned n ) -> bool { CUDA_CHECK( cudaMemcpy( dJobCount.p, &n, sizeof( n ), cudaMemcpyHostToDevice ) );  return true; };
		auto drain = [&]( unsigned upTo ) -> bool {
			while( waiting > upTo ){
				if( !setCount( 0 ) ) return false;
				for( size_t at = 0; at < waiting; ){
					LaunchParams L = P;
					const size_t w = std::min<size_t>( jobStretch, waiting - at );
					L.joinQueue = { dJobs[which].as<GpuJoinJob>() + at, dJobs[1 - which].as<GpuJoinJob>(), dJobCount.as<unsigned>(), JOIN_QUEUE, 1 };
					float launchMs = 0.0f;
					CUDA_CHECK( cudaMemcpy( dParams.p, &L, sizeof( L ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaEventRecord( e0 ) );
					OPTIX_CHECK( optixLaunch( pipeline, 0, dParams.dptr(), paramsSize, &sbt, (unsigned)w, 1, 1 ) );
					CUDA_CHECK( cudaEventRecord( e1 ) );
					CUDA_CHECK( cudaEventSynchronize( e1 ) );
					CUDA_CHECK( cudaEventElapsedTime( &launchMs, e0, e1 ) );
					at += w;  jobRuns++;  jobsDone += w;  jobMs += launchMs;  longest = std::max( longest, (double)launchMs );
					if( launchMs > mostMs && jobStretch > 4096 ) jobStretch /= 2;
					else if( launchMs < fewMs && w == jobStretch && jobStretch < JOIN_QUEUE ) jobStretch *= 2;
				}
				if( !counted( waiting ) ) return false;
				which = 1 - which;
			}
			return true;
		};
		P.lamp.unit = (float)scene.lampUnit( (double)total );
		sbt.raygenRecord = dRgLamps.dptr();
		for( unsigned long long at = 0; at < total; ){
			LaunchParams L = P;
			L.lamp.first = at;
			if( queue ){
				if( !setCount( waiting ) ) return false;
				L.joinQueue = { nullptr, dJobs[which].as<GpuJoinJob>(), dJobCount.as<unsigned>(), JOIN_QUEUE, 0 };
			}
			const unsigned long long w = std::min<unsigned long long>( lampStretch, total - at );
			float launchMs = 0.0f;
			CUDA_CHECK( cudaMemcpy( dParams.p, &L, sizeof( L ), cudaMemcpyHostToDevice ) );
			CUDA_CHECK( cudaEventRecord( e0 ) );
			OPTIX_CHECK( optixLaunch( pipeline, 0, dParams.dptr(), paramsSize, &sbt, (unsigned)w, 1, 1 ) );
			CUDA_CHECK( cudaEventRecord( e1 ) );
			CUDA_CHECK( cudaEventSynchronize( e1 ) );
			CUDA_CHECK( cudaEventElapsedTime( &launchMs, e0, e1 ) );
			at += w;
			launches++;  pathMs += launchMs;  pathLongest = std::max( pathLongest, (double)launchMs );
			bool full = false;
			if( queue ){
				if( !counted( waiting ) ) return false;
				full = waiting >= JOIN_QUEUE;		// (over it: the paths did the rest themselves)
				waiting = std::min<unsigned>( waiting, JOIN_QUEUE );
				if( waiting > JOIN_QUEUE / 2 && !drain( JOIN_QUEUE / 16 ) ) return false;
			}
			if( ( full || launchMs > mostMs ) && lampStretch > 1024 ) lampStretch /= 2;
			else if( launchMs < fewMs && w == lampStretch && lampStretch < ( (size_t)1 << 28 ) ) lampStretch *= 2;
		}
		if( !drain( 0 ) ) return false;
		if( queue ) cerr << "gpu: lamp paths in " << launches << " launches, " << (long long)pathMs << " ms, the longest " << (int)pathLongest << " ms; the join's trials: " << jobsDone << " in " << jobRuns << " launches, "
			<< (long long)jobMs << " ms, the longest " << (int)longest << " ms" << endl;
		sbt.raygenRecord = dRg.dptr();
		return lampRead( total );
	};
	// lamps seen through glass alone (mrt-182): what the pixels' own points bring, into imagePic
	std::vector<gmVector3> imagePic;
	int imageLaunches = 0;
	double imageTailMs = 0.0;		// mrt-199: of the launches' time, that of the launches begun with every job given out
	int imageTail = 0;
	// launches over the points until all of L's jobs are done (mrt-193: the marking points' jobs too)
	auto launchImages = [&]( LaunchParams& L ) -> bool {
		CUDA_CHECK( cudaMemset( dImageState.p, 0, dImageState.bytes ) );
		CUDA_CHECK( cudaMemset( dImageLanes.p, 0, dImageLanes.bytes ) );
		// mrt-199: their own raygen (mesh_join.cuh __raygen__images); MRT_IMAGE_CC=1 (to time one against the other): by the
		//  lamp paths' raygen and the continuation callable, as before
		const char* cc = getenv( "MRT_IMAGE_CC" );
		const bool byCallable = cc && !strcmp( cc, "1" );
		sbt.raygenRecord = byCallable ? dRgLamps.dptr() : dRgImages.dptr();
		// mrt-199: and in a pipeline of their own (MRT_IMAGE_PIPE=0: in the camera's, to time one against the other)
		const char* own = getenv( "MRT_IMAGE_PIPE" );
		//  (MRT_IMAGE_REGS: always apart, their raygen record being of the second module's group, which the camera's pipeline does not link)
		const bool apart = !byCallable && ( !( own && !strcmp( own, "0" ) ) || ps->imageModule ) && ps->images;
		OptixShaderBindingTable sbtFew = sbt;
		if( apart ){
			sbtFew.missRecordBase = dMsImages.dptr();  sbtFew.hitgroupRecordBase = dHgImages.dptr();
			sbtFew.callablesRecordBase = 0;  sbtFew.callablesRecordStrideInBytes = 0;  sbtFew.callablesRecordCount = 0;
		}
		L.lampSeen.reorder = !byCallable && getenv( "MRT_IMAGE_REORDER" ) && !strcmp( getenv( "MRT_IMAGE_REORDER" ), "1" );		// (mrt-199: mesh_join.cuh imageTrace)
		L.lampSeen.inlineLights = getenv( "MRT_IMAGE_INLINE_LIGHTS" ) && !strcmp( getenv( "MRT_IMAGE_INLINE_LIGHTS" ), "1" );		// (mrt-199: mesh_join.cuh imageNearestLight)
		L.lampSeen.direct = !byCallable && getenv( "MRT_IMAGE_DIRECT" ) && !strcmp( getenv( "MRT_IMAGE_DIRECT" ), "1" );		// (mrt-199: mesh_join.cuh imageRun)
		static bool told = false;
		if( !told ){ told = true;  cerr << "gpu: lamp images: their points by " << ( byCallable ? "the lamp paths' raygen and a callable (MRT_IMAGE_CC=1)" : "their own raygen" )
			<< ( apart ? ", in a pipeline of their own" : ", in the camera's pipeline" ) << ( L.lampSeen.reorder ? ", their threads put in order at each hit (MRT_IMAGE_REORDER=1)" : "" )
			<< ( L.lampSeen.inlineLights ? ", the lamps' test inlined (MRT_IMAGE_INLINE_LIGHTS=1)" : "" )
			<< ( L.lampSeen.direct ? ", a lane's state in place (MRT_IMAGE_DIRECT=1)" : "" )
			<< ( ps->imageModule ? ( byCallable ? ", MRT_IMAGE_REGS not used (by the callable)" : ", their programs from the second module (MRT_IMAGE_REGS)" ) : "" ) << endl; }
		L.lampSeen.run = 1;
		L.lampSeen.rays = 32;		// by the time a launch takes, as `band`
		const unsigned dealt = L.lampSeen.order ? L.lampSeen.orderCount : L.lampSeen.jobs;		// (mrt-199: the jobs to hand out)
		for( unsigned state[2] = { 0, 1 }; state[1] || state[0] < dealt; imageLaunches++ ){
			float launchMs = 0.0f;
			CUDA_CHECK( cudaMemset( dImageState.as<unsigned>() + 1, 0, sizeof( unsigned ) ) );
			CUDA_CHECK( cudaMemcpy( dParams.p, &L, sizeof( L ), cudaMemcpyHostToDevice ) );
			CUDA_CHECK( cudaEventRecord( e0 ) );
			OPTIX_CHECK( optixLaunch( apart ? ps->images : pipeline, 0, dParams.dptr(), paramsSize, apart ? &sbtFew : &sbt, (unsigned)imageLanes, 1, 1 ) );
			CUDA_CHECK( cudaEventRecord( e1 ) );
			CUDA_CHECK( cudaEventSynchronize( e1 ) );
			CUDA_CHECK( cudaEventElapsedTime( &launchMs, e0, e1 ) );
			if( state[0] >= dealt ){ imageTailMs += launchMs;  imageTail++; }
			CUDA_CHECK( cudaMemcpy( state, dImageState.p, sizeof( state ), cudaMemcpyDeviceToHost ) );
			if( launchMs > mostMs && L.lampSeen.rays > 8 ) L.lampSeen.rays /= 2;
			else if( launchMs < fewMs && L.lampSeen.rays < 1 << 14 ) L.lampSeen.rays *= 2;
		}
		sbt.raygenRecord = dRg.dptr();
		return true;
	};
	// mrt-199 (MRT_IMAGE_CLOCKS=1, measuring only): the lanes' clock counts of a phase, summed, then set to 0. Resident: the lanes
	//  at work on an SM at a time, on average, from the cycles counted over the phase's time at the clock the card reports
	auto imageClocks = [&]( const char* phase, double phaseMs ) -> bool {
		if( !dImageClocks.p ) return true;
		std::vector<unsigned long long> all( dImageClocks.bytes / sizeof( unsigned long long ) );
		CUDA_CHECK( cudaMemcpy( all.data(), dImageClocks.p, dImageClocks.bytes, cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemset( dImageClocks.p, 0, dImageClocks.bytes ) );
		double c[IMAGE_CLOCKS] = {};
		for( size_t i = 0; i < all.size(); i++ ) c[i % IMAGE_CLOCKS] += (double)all[i];
		int khz = 0, sms = 0;
		cudaDeviceGetAttribute( &khz, cudaDevAttrClockRate, 0 );  cudaDeviceGetAttribute( &sms, cudaDevAttrMultiProcessorCount, 0 );
		const double rays = std::max( 1.0, c[IMAGE_CLK_RAYS] ), cyc = std::max( 1.0, c[IMAGE_CLK_ALL] );
		cerr << "image clocks, " << phase << ": " << c[IMAGE_CLK_RAYS] << " rays, " << c[IMAGE_CLK_POINTS] << " points, " << c[IMAGE_CLK_CALLS] << " lane runs; lane cycles a ray "
			<< cyc / rays << ": trace " << c[IMAGE_CLK_TRACE] / cyc << ", lamps' tests " << c[IMAGE_CLK_LIGHTS] / cyc << ", the rest of the ray " << c[IMAGE_CLK_SHADE] / cyc
			<< ", outside imageRay " << 1.0 - ( c[IMAGE_CLK_TRACE] + c[IMAGE_CLK_LIGHTS] + c[IMAGE_CLK_SHADE] ) / cyc << "; lanes of 32 together, at the loop's top "
			<< c[IMAGE_CLK_ACTIVE] / rays << ", after the trace " << c[IMAGE_CLK_ACTIVE_TRACE] / rays << "; resident lanes an SM (at " << khz / 1000 << " MHz, " << sms << " SMs) "
			<< cyc / ( phaseMs * 1e-3 * khz * 1e3 * sms ) << "; tail launches " << imageTail << ", " << (int)imageTailMs << " ms" << endl;
		if( dImageSm.p ){		// the most lanes at work on an SM at once: the occupancy the points' raygen gets (its registers' limit)
			std::vector<unsigned> sm( 256 );
			CUDA_CHECK( cudaMemcpy( sm.data(), dImageSm.p, dImageSm.bytes, cudaMemcpyDeviceToHost ) );
			CUDA_CHECK( cudaMemset( dImageSm.p, 0, dImageSm.bytes ) );
			unsigned most = 0, least = ~0u, seen = 0;  double all = 0.0;
			for( int k = 0; k < 128; k++ ) if( sm[2 * k + 1] ){ most = std::max( most, sm[2 * k + 1] );  least = std::min( least, sm[2 * k + 1] );  all += sm[2 * k + 1];  seen++; }
			cerr << "image clocks, " << phase << ": the most lanes at work on an SM at once: " << most << " (least of the SMs " << ( seen ? least : 0 ) << ", mean "
				<< ( seen ? all / seen : 0.0 ) << ", over " << seen << " SMs)" << endl;
		}
		cerr << "image clocks, " << phase << ", points by rays (2^b to 2^(b+1)-1), b = 0..15:";
		for( int b = 0; b < 16; b++ ) cerr << " " << (unsigned long long)c[IMAGE_CLK_HIST + b];
		cerr << endl;
		imageTailMs = 0.0;  imageTail = 0;
		return true;
	};
	// mrt-193 (lamp_image.h, Scene::markLampImages): the marking points, now: the camera's weight reads the marks from its first sample on
	unsigned long long imageMarkRays = 0, imageMarkPoints = 0, imageCellsMarked = 0;
	int imageMarkLaunches = 0;
	double imageMarkMs = 0.0;		// (in tCamera below; taken out where the camera's time is reported)
	std::vector<unsigned char> imageMarksHost;		// mrt-199: the marks as the counting points read them, for their order
	std::vector<float> imageRaysAPoint;			// mrt-199 (ORDER 3): by open pixel (T.pixels), the rays a marking point of it took
	// mrt-199 (measuring): a phase's jobs by their rays (GpuImages::jobRays): the longest, and the share of all rays in the longest 1%, 0.1%
	auto imageJobRays = [&]( const char* phase, unsigned count, std::vector<unsigned>* keep ) -> bool {
		if( !dImageJobRays.p ) return true;
		std::vector<unsigned> r( count );
		CUDA_CHECK( cudaMemcpy( r.data(), dImageJobRays.p, count * sizeof( unsigned ), cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemset( dImageJobRays.p, 0, dImageJobRays.bytes ) );
		if( keep ) *keep = r;
		if( !P.lampSeen.clocks ) return true;
		std::sort( r.begin(), r.end(), std::greater<unsigned>() );
		double all = 0.0, top1 = 0.0, top01 = 0.0;
		for( size_t i = 0; i < r.size(); i++ ){ all += r[i];  if( i < r.size() / 100 ) top1 += r[i];  if( i < r.size() / 1000 ) top01 += r[i]; }
		cerr << "image job rays, " << phase << ": " << count << " jobs, the longest " << ( count ? r[0] : 0 ) << ", the 10th " << ( count > 10 ? r[9] : 0 )
			<< ", the 1000th " << ( count > 1000 ? r[999] : 0 ) << ", median " << ( count ? r[count / 2] : 0 ) << "; the longest 1% " << top1 / std::max( all, 1.0 )
			<< " of their rays, 0.1% " << top01 / std::max( all, 1.0 ) << endl;
		return true;
	};
	if( imaging ){
		const lampimage::Table& T = B.lampImages;
		const size_t w = (size_t)P.lamp.cam.w, h = T.open.size() / w;
		std::vector<unsigned char> marks( T.open.size() * T.cells * T.cells, 1 );
		if( T.few < T.full ){		// (else every cell is full whatever its mark: no marking points)
			const double tMark = ms( tRender );
			LaunchParams L = P;
			L.lampSeen.marking = 1;
			L.lampSeen.jobsEach = ( T.markEach + P.lampSeen.jobPoints - 1 ) / P.lampSeen.jobPoints;
			L.lampSeen.jobs = (unsigned)( T.pixels.size() * L.lampSeen.jobsEach );
			// mrt-199 (ORDER 3): a probe first, MRT_IMAGE_PROBE points a pixel (16 if asked; default 0), with random numbers of their own and
			//  marking nothing: the rays they take a point order the marking jobs as the marking points' order the counting ones.
			//  Its rays, launches and clocks are its own (reported, then taken out of the marking's). Off by default: it did not
			//  pay (measured, 480 wine, g4: marking 8.62 s with it, 8.20 without)
			std::vector<float> probeRays;
			const int probe = imageOrderMode == 3 && dImageJobRays.p ? ( getenv( "MRT_IMAGE_PROBE" ) ? atoi( getenv( "MRT_IMAGE_PROBE" ) ) : 0 ) : 0;
			if( probe > 0 ){
				const double tProbe = ms( tRender );
				LaunchParams Q = L;
				Q.lampSeen.probe = std::min( probe, P.lampSeen.jobPoints );  Q.lampSeen.jobsEach = 1;  Q.lampSeen.jobs = (unsigned)T.pixels.size();
				const std::vector<unsigned> zq = imageZ( T, w );
				CUDA_CHECK( cudaMemcpy( dImageOrder.p, zq.data(), zq.size() * sizeof( unsigned ), cudaMemcpyHostToDevice ) );
				Q.lampSeen.order = dImageOrder.as<unsigned>();  Q.lampSeen.orderCount = Q.lampSeen.jobs;  Q.lampSeen.rounds = 0;
				const int launches0 = imageLaunches;
				if( !launchImages( Q ) ) return false;
				unsigned long long probeRaysAll = 0;
				CUDA_CHECK( cudaMemcpy( &probeRaysAll, dImageCounts.as<unsigned long long>() + IMAGE_RAYS, sizeof( probeRaysAll ), cudaMemcpyDeviceToHost ) );
				CUDA_CHECK( cudaMemset( dImageCounts.p, 0, dImageCounts.bytes ) );
				if( dImageClocks.p ) CUDA_CHECK( cudaMemset( dImageClocks.p, 0, dImageClocks.bytes ) );
				if( dImageSm.p ) CUDA_CHECK( cudaMemset( dImageSm.p, 0, dImageSm.bytes ) );
				std::vector<unsigned> jr( Q.lampSeen.jobs );
				CUDA_CHECK( cudaMemcpy( jr.data(), dImageJobRays.p, jr.size() * sizeof( unsigned ), cudaMemcpyDeviceToHost ) );
				CUDA_CHECK( cudaMemset( dImageJobRays.p, 0, dImageJobRays.bytes ) );
				probeRays.resize( jr.size() );
				for( size_t q = 0; q < jr.size(); q++ ) probeRays[q] = (float)jr[q] / Q.lampSeen.probe;
				cerr << "gpu: lamp images: a probe of the marking points' cost, " << Q.lampSeen.probe << " points a pixel (MRT_IMAGE_PROBE): " << probeRaysAll << " rays in "
					<< imageLaunches - launches0 << " launches, " << (int)( ms( tRender ) - tProbe ) << " ms" << endl;
				imageLaunches = launches0;  imageTailMs = 0.0;  imageTail = 0;
			}
			if( imageOrder ){		// mrt-199: in their own order, dealt in rounds
				std::vector<unsigned> order;
				order.reserve( L.lampSeen.jobs );
				for( unsigned q : imageZ( T, w ) ) for( int r = 0; r < L.lampSeen.jobsEach; r++ ) order.push_back( q * L.lampSeen.jobsEach + r );
				if( !probeRays.empty() ){		// (ORDER 3: the costliest first, in buckets of 2x, each in Z order)
					std::vector<std::pair<int, unsigned>> key( order.size() );
					for( size_t i = 0; i < order.size(); i++ ){
						const unsigned q = order[i] / L.lampSeen.jobsEach;
						const int r = (int)( order[i] % L.lampSeen.jobsEach );
						const double cost = (double)std::min( L.lampSeen.jobPoints, T.markEach - r * L.lampSeen.jobPoints ) * probeRays[q];
						key[i] = { cost < 1.0 ? 0 : -1 - (int)std::log2( cost ), order[i] };
					}
					std::stable_sort( key.begin(), key.end(), []( const std::pair<int, unsigned>& x, const std::pair<int, unsigned>& y ){ return x.first < y.first; } );
					for( size_t i = 0; i < order.size(); i++ ) order[i] = key[i].second;
				}
				CUDA_CHECK( cudaMemcpy( dImageOrder.p, order.data(), order.size() * sizeof( unsigned ), cudaMemcpyHostToDevice ) );
				L.lampSeen.order = dImageOrder.as<unsigned>();  L.lampSeen.orderCount = L.lampSeen.jobs;  L.lampSeen.rounds = imageOrderMode == 2;
			}
			if( !launchImages( L ) ) return false;
			CUDA_CHECK( cudaMemcpy( marks.data(), dImageMarks.p, marks.size(), cudaMemcpyDeviceToHost ) );
			CUDA_CHECK( cudaMemcpy( &imageMarkRays, dImageCounts.as<unsigned long long>() + IMAGE_RAYS, sizeof( imageMarkRays ), cudaMemcpyDeviceToHost ) );
			imageMarkPoints = (unsigned long long)T.pixels.size() * T.markEach;
			imageMarkLaunches = imageLaunches;
			const uint64_t found = lampimage::markedCells( T, marks, w );
			lampimage::spread( marks, w * T.cells, h * T.cells );
			cerr << "lamp images: " << lampimage::markedCells( T, marks, w ) << " of " << T.pixels.size() * T.cells * T.cells << " cells marked (in " << found
				<< " a marking point found a lamp, the others touch one), " << imageMarkRays << " rays in " << imageLaunches << " launches, " << (int)( imageMarkMs = ms( tRender ) - tMark ) << " ms" << endl;
			if( !imageClocks( "marking", imageMarkMs ) ) return false;
			std::vector<unsigned> jr;
			if( !imageJobRays( "marking", L.lampSeen.jobs, imageOrderMode == 3 ? &jr : nullptr ) ) return false;
			if( !jr.empty() ){
				imageRaysAPoint.assign( T.pixels.size(), 0.0f );
				for( size_t q = 0; q < T.pixels.size(); q++ ){
					double sum = 0.0;
					for( int r = 0; r < L.lampSeen.jobsEach; r++ ) sum += jr[q * L.lampSeen.jobsEach + r];
					imageRaysAPoint[q] = (float)( sum / T.markEach );
				}
			}
		}
		CUDA_CHECK( cudaMemcpy( dImageMarks.p, marks.data(), marks.size(), cudaMemcpyHostToDevice ) );
		imageCellsMarked = lampimage::markedCells( T, marks, w );
		imageMarksHost.swap( marks );
	}
	auto traceImages = [&]() -> bool {
		LaunchParams L = P;
		if( imageOrder ){
			// mrt-199: the jobs that have points, those of marked cells first (the long ones, which then share warps), each kind in
			//  the order of before, by pixel and cell; a job without points is not dealt and brings 0
			const lampimage::Table& T = B.lampImages;
			const size_t w = (size_t)P.lamp.cam.w;
			const int cc = T.cells * T.cells, parts = L.lampSeen.parts, each = L.lampSeen.jobsEach;
			std::vector<unsigned> order, rest;
			order.reserve( L.lampSeen.jobs );
			for( unsigned q : imageZ( T, w ) ){
				const size_t pixel = (size_t)T.pixels[q];
				for( int c = 0; c < cc; c++ ){
					const bool mark = imageMarksHost[( pixel % w * T.cells + c % T.cells ) + ( pixel / w * T.cells + c / T.cells ) * ( w * T.cells )] != 0;
					const int count = mark ? T.full : T.few;
					for( int r = 0; r < parts; r++ ) if( r * L.lampSeen.jobPoints < count ) ( mark ? order : rest ).push_back( (unsigned)( q * each + c * parts + r ) );
				}
			}
			cerr << "gpu: lamp images: " << order.size() << " jobs of marked cells, then " << rest.size() << " others, of " << L.lampSeen.jobs << ", pixels in Z order, "
				<< ( imageOrderMode == 2 ? "in rounds" : "each lane the next" ) << endl;
			order.insert( order.end(), rest.begin(), rest.end() );
			if( imageOrderMode == 3 && !imageRaysAPoint.empty() ){		// the costliest first, in buckets of 2x, each in the order above
				std::vector<std::pair<int, unsigned>> key( order.size() );
				int most = 0;
				for( size_t i = 0; i < order.size(); i++ ){
					const unsigned jb = order[i], q = jb / each;
					const int c = (int)( jb % each ) / parts, r = (int)( jb % each ) % parts;
					const size_t pixel = (size_t)T.pixels[q];
					const int count = imageMarksHost[( pixel % w * T.cells + c % T.cells ) + ( pixel / w * T.cells + c / T.cells ) * ( w * T.cells )] ? T.full : T.few;
					const double cost = (double)std::min( L.lampSeen.jobPoints, count - r * L.lampSeen.jobPoints ) * imageRaysAPoint[q];
					const int b = cost < 1.0 ? 0 : 1 + (int)std::log2( cost );
					key[i] = { -b, jb };
					most = std::max( most, b );
				}
				std::stable_sort( key.begin(), key.end(), []( const std::pair<int, unsigned>& x, const std::pair<int, unsigned>& y ){ return x.first < y.first; } );
				for( size_t i = 0; i < order.size(); i++ ) order[i] = key[i].second;
				cerr << "gpu: lamp images: the counting jobs the costliest first (MRT_IMAGE_ORDER=3: their points x the rays of their pixel's marking points; the first about 2^"
					<< most - 1 << " rays)" << endl;
			}
			CUDA_CHECK( cudaMemcpy( dImageOrder.p, order.data(), order.size() * sizeof( unsigned ), cudaMemcpyHostToDevice ) );
			if( dImageOut.p ) CUDA_CHECK( cudaMemset( dImageOut.p, 0, dImageOut.bytes ) );
			L.lampSeen.order = dImageOrder.as<unsigned>();  L.lampSeen.orderCount = (unsigned)order.size();  L.lampSeen.rounds = imageOrderMode == 2;
		}
		if( dImagePixSum.p ) CUDA_CHECK( cudaMemset( dImagePixSum.p, 0, dImagePixSum.bytes ) );
		if( !launchImages( L ) ) return false;
		if( !imageJobRays( "counting", L.lampSeen.jobs, nullptr ) ) return false;
		imagePic.assign( numPix, gmVector3() );
		if( dImagePixSum.p ){		// mrt-199: the pixels' sums in fixed point (2^-32): the same whatever the jobs and their order
			std::vector<unsigned long long> sum( B.lampImages.pixels.size() * 3 );
			CUDA_CHECK( cudaMemcpy( sum.data(), dImagePixSum.p, dImagePixSum.bytes, cudaMemcpyDeviceToHost ) );
			for( size_t q = 0; q < B.lampImages.pixels.size(); q++ )
				imagePic[B.lampImages.pixels[q]] = gmVector3( sum[3 * q] * 0x1p-32, sum[3 * q + 1] * 0x1p-32, sum[3 * q + 2] * 0x1p-32 );
			return true;
		}
		std::vector<float3> brought( P.lampSeen.jobs );
		CUDA_CHECK( cudaMemcpy( brought.data(), dImageOut.p, dImageOut.bytes, cudaMemcpyDeviceToHost ) );
		for( size_t i = 0; i < brought.size(); i++ ) imagePic[B.lampImages.pixels[i / P.lampSeen.jobsEach]] += gmVector3( brought[i].x, brought[i].y, brought[i].z );
		return true;
	};
	unsigned long long camLaunches = 0;
	double camMs = 0.0, camLongest = 0.0;
	// one camera sample of every pixel, band by band; after( L ) after each
	auto launchRows = [&]( LaunchParams& L, auto&& after ) -> bool {
		for( unsigned row = 0; row < camIn.numY; ){
			L.rowStart = row;
			L.rowCount = std::min( band, camIn.numY - row );
			CUDA_CHECK( cudaMemcpy( dParams.p, &L, sizeof( L ), cudaMemcpyHostToDevice ) );
			CUDA_CHECK( cudaEventRecord( e0 ) );
			OPTIX_CHECK( optixLaunch( pipeline, 0, dParams.dptr(), paramsSize, &sbt, camIn.numX, L.rowCount, 1 ) );
			CUDA_CHECK( cudaEventRecord( e1 ) );
			CUDA_CHECK( cudaEventSynchronize( e1 ) );
			float launchMs = 0.0f;
			CUDA_CHECK( cudaEventElapsedTime( &launchMs, e0, e1 ) );
			if( !after( L ) ) return false;
			row += L.rowCount;
			camLaunches++;  camMs += launchMs;  camLongest = std::max( camLongest, (double)launchMs );
			if( launchMs > mostMs && band > 8 )
				band = std::max( 8u, band / 2 );
			else if( launchMs < fewMs && L.rowCount == band && band < maxBand )
				band = std::min( maxBand, band * 2 );
		}
		return true;
	};
	// mrt-186, `glare_aimed`: the first pass (mray.cc glareFirstPass)
	DevBuf dAimHits, dAimSum, dAimOwn, dAimShare;
	if( aim && glare && camIn.glareAimed ){
		const auto tAim = clock::now();
		std::vector<optics::AimHit> hits( (size_t)maxBand * camIn.numX );
		if( !dAimHits.alloc( hits.size() * sizeof( hits[0] ) ) ){ cerr << "gpu: out of device memory (glare_aimed)" << endl;  return false; }
		LaunchParams L = P;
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
				CUDA_CHECK( cudaMemcpy( hits.data(), dAimHits.p, n * sizeof( hits[0] ), cudaMemcpyDeviceToHost ) );
				map.add( hits.data(), n );
				return true;
			} ) ) return false;
		}
		map.build();
		if( !dAimSum.upload( map.sum ) || !dAimOwn.upload( map.own ) || !dAimShare.alloc( numPix * sizeof( float ) ) ){
			cerr << "gpu: out of device memory (glare_aimed)" << endl;
			return false;
		}
		CUDA_CHECK( cudaMemset( dAimShare.p, 0, dAimShare.bytes ) );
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
			CUDA_CHECK( cudaMemcpy( dParams.p, &L, sizeof( L ), cudaMemcpyHostToDevice ) );
			CUDA_CHECK( cudaEventRecord( e0 ) );
			OPTIX_CHECK( optixLaunch( pipeline, 0, dParams.dptr(), paramsSize, &sbt, (unsigned)w, 1, 1 ) );
			CUDA_CHECK( cudaEventRecord( e1 ) );
			CUDA_CHECK( cudaEventSynchronize( e1 ) );
			CUDA_CHECK( cudaEventElapsedTime( &launchMs, e0, e1 ) );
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
	size_t active = numPix;
	double sampled = 0.0;		// noise mode: samples taken, all pixels
	// adaptive: launches 0 .. ADAPT_BASE-1 are the pilot, then the pixels' own samples 0 ..
	const int pilotN = P.adaptive ? ADAPT_BASE : 0;
	const unsigned long long seed = P.seed;
	if( merging ){		// (traceLamps' start: the lamp paths' picture grows pass by pass)
		CUDA_CHECK( cudaMemset( dLampOut.p, 0, dLampOut.bytes ) );
		P.lamp.unit = (float)scene.lampUnit( (double)( (unsigned long long)P.sampleCount * mergeEach ) );
	}
	for( int j = 0; j < pilotN + P.sampleCount; j++ ){
		const int k = j < pilotN ? j : j - pilotN;
		P.sampleIndex = k;
		if( merging && !mergePass( k ) ) return false;
		P.pilot = j < pilotN;
		P.seed = P.pilot ? opt.pilotSeed : seed;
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
			CUDA_CHECK( cudaMemset( dAlb.p, 0, dAlb.bytes ) );
			CUDA_CHECK( cudaMemset( dNor.p, 0, dNor.bytes ) );
			CUDA_CHECK( cudaMemset( dInk.p, 0, dInk.bytes ) );
			if( P.filmCells ) CUDA_CHECK( cudaMemset( dFilm.p, 0, dFilm.bytes ) );
		}
		// noise mode: the image's sample k, then the decision buffer's (mray.cc noiseTile):
		//  same k and active pixels, the pilot seed, its own sums, no AOVs or film cells
		for( int pass = 0; pass < ( P.noiseMode ? 2 : 1 ); pass++ ){
			LaunchParams L = P;
			if( pass == 1 ){
				L.seed = opt.pilotSeed;
				L.accum = dDec.as<float4>();  L.accumA = dDecA.as<float4>();
				L.wantAov = 0;  L.filmCells = nullptr;
			}
			if( !launchRows( L, []( const LaunchParams& ){ return true; } ) ) return false;
		}
		int pct = 100 * ( j + 1 ) / ( pilotN + P.sampleCount );
		if( pct / 25 != lastPct / 25 ){ cerr << "gpu render: " << pct << "%" << endl;  lastPct = pct; }
	}
	P.seed = seed;
	const double tCamera = ms( tRender );
	if( P.lamp.on && !( merging ? lampRead( (unsigned long long)P.sampleCount * mergeEach ) : traceLamps( P.sampleCount ) ) ) return false;
	if( merging ){
		unsigned long long c[MERGE_COUNTS];
		CUDA_CHECK( cudaMemcpy( c, dMergeCounts.p, sizeof( c ), cudaMemcpyDeviceToHost ) );
		const double n = (double)numPix * P.sampleCount, asked = (double)c[MERGE_ASKED];
		cerr << "gpu merge: rad " << scene.merges.c0 << " pixel widths at the first pass, " << scene.merges.c0 * std::pow( (double)P.sampleCount, -1.0 / 6.0 ) << " at the last; "
			<< (double)mergeKept / P.sampleCount << " lamp hits kept a pass, " << asked / n << " of the camera's samples looked, "
			<< ( asked > 0.0 ? (double)c[MERGE_TAKEN] / asked : 0.0 ) << " hits taken a look, of " << ( asked > 0.0 ? (double)c[MERGE_TRIED] / asked : 0.0 )
			<< " in " << ( asked > 0.0 ? (double)c[MERGE_CELLS] / asked : 0.0 ) << " cells" << endl;
		cerr << "gpu merge: where a walk through wax comes out" << ( P.merge.wax ? "" : " (MRT_MERGE_WAX=0: not looked for)" ) << ": " << (double)c[MERGE_WAX_ASKED] / n
			<< " of the camera's samples looked, " << ( c[MERGE_WAX_ASKED] ? (double)c[MERGE_WAX_TAKEN] / (double)c[MERGE_WAX_ASKED] : 0.0 ) << " hits taken a look" << endl;
		cerr << "gpu merge: the store: " << P.merge.cap << " hits, " << ( dMergeHits.bytes + dMergeHead.bytes ) / ( 1024 * 1024 ) << " MiB, enlarged " << mergeGrown
			<< " times; the passes' lamp paths " << (long long)mergeMs << " ms" << endl;
	}
	if( B.lensLamps.on && !joinLensLamps( P.sampleCount ) ) return false;
	const double tLamps = ms( tRender );
	if( imaging ){		// (lampImageReport)
		if( !traceImages() ) return false;
		if( !imageClocks( "counting", ms( tRender ) - tLamps ) ) return false;
		unsigned long long c[IMAGE_COUNTS];
		CUDA_CHECK( cudaMemcpy( c, dImageCounts.p, dImageCounts.bytes, cudaMemcpyDeviceToHost ) );
		const double n = P.lampSeen.n * 1024.0;
		cerr << "lamp images: the lamps' light through glass alone, unweighted: by the camera's paths " << c[IMAGE_BY_CAMERA] / n << " (" << c[IMAGE_FINDS] << " finds), by the points "
			<< c[IMAGE_BY_POINTS] / 1048576.0 << " (" << c[IMAGE_HITS] << "); in pixels without points " << c[IMAGE_MISSED] / n << " (" << c[IMAGE_MISSES] << " finds, " << c[IMAGE_STRONG] << " of them over the limit)" << endl;
		cerr << "gpu: lamp images: " << c[IMAGE_RAYS] - imageMarkRays << " rays in " << imageLaunches - imageMarkLaunches << " launches of " << imageLanes << " lanes, " << (int)( ms( tRender ) - tLamps )
			<< " ms; the marking points before the camera's samples: " << imageMarkRays << " rays in " << imageMarkLaunches << " launches, " << (int)imageMarkMs << " ms" << endl;
		// mrt-193: the ways that hold a sharp mirror share (not in the line above), then both kinds as they are in the picture
		if( P.lampSeen.mirror )
			cerr << "lamp images: the lamps' light by a sharp mirror share, with glass or without, unweighted: by the camera's paths " << c[IMAGE_BY_CAMERA_M] / n << " (" << c[IMAGE_FINDS_M]
				<< " finds), by the points " << c[IMAGE_BY_POINTS_M] / 1048576.0 << " (" << c[IMAGE_HITS_M] << ")" << endl;
		else cerr << "lamp images: no points by a sharp mirror share (MRT_POINT_MIRROR=0): the camera's alone, as before" << endl;
		cerr << "lamp images: the same with their weights: the camera's " << c[IMAGE_CAM_WEIGHED] / ( n * 1024.0 ) << " + the points' " << c[IMAGE_POINTS_WEIGHED] / 1048576.0 << " = "
			<< c[IMAGE_CAM_WEIGHED] / ( n * 1024.0 ) + c[IMAGE_POINTS_WEIGHED] / 1048576.0 << ", against " << ( c[IMAGE_BY_POINTS] + c[IMAGE_BY_POINTS_M] ) / 1048576.0 << endl;
		// mrt-193: the cells, as Scene::lampImageReport
		const lampimage::Table& T = B.lampImages;
		const double cellsAll = (double)T.pixels.size() * T.cells * T.cells, all = (double)T.pixels.size() * T.points, part = (double)T.few / T.full;
		const double marked = imageCellsMarked / cellsAll;
		const unsigned long long counting = imageCellsMarked * T.full + ( (unsigned long long)cellsAll - imageCellsMarked ) * T.few;
		cerr << "lamp images: " << imageCellsMarked << " of " << (unsigned long long)cellsAll << " cells marked (" << marked << "); marking points " << imageMarkPoints << " (" << imageMarkRays
			<< " rays), counting points " << counting << " (" << c[IMAGE_RAYS] - imageMarkRays << " rays): " << ( imageMarkPoints + counting ) / all << " of the " << (unsigned long long)all
			<< " points of full cells; forecast, and of their rays (MRT_POINT_SHARE=1: its counting points'): " << imageMarkPoints / all + part + marked * ( 1.0 - part )
			<< " (marking + share + marked x (1 - share))" << endl;
	}
	if( joining && !B.joinNodes.empty() ){		// (meshJoinReport)
		cerr << "gpu: camera paths " << (int)( tCamera - imageMarkMs ) << " ms, lamp paths " << (int)( tLamps - tCamera ) << " ms; the camera's in " << camLaunches << " launches of up to "
			<< maxBand << " rows, " << (long long)camMs << " ms, the longest " << (int)camLongest << " ms" << endl;
		unsigned long long c[JOIN_COUNTS];
		CUDA_CHECK( cudaMemcpy( c, dJoinCounts.p, dJoinCounts.bytes, cudaMemcpyDeviceToHost ) );
		cerr << "mesh join: " << c[JOIN_ANSWERS] << " joined lamp paths; the camera's paths asked for " << c[JOIN_ASKED] << " of their own and "
			<< 100.0 * c[JOIN_FOUND] / std::max( 1ull, c[JOIN_ASKED] ) << "% were found (" << c[JOIN_NO_START] << " had no start, "
			<< c[JOIN_ASKED] - c[JOIN_FOUND] - c[JOIN_NO_START] << " no answer)" << endl;
		cerr << "mesh join: the shared light, unweighted: by the camera's paths " << c[JOIN_BY_CAMERA] / 1024.0
			<< ", by the lamp's " << c[JOIN_BY_LAMP] / 1024.0 / numPix << endl;
		if( everywhere ) cerr << "gpu: light that is no finite number: " << c[JOIN_BAD_LAMP] << " times from a lamp path, " << c[JOIN_BAD_CAMERA] << " from a camera sample" << endl;
	}
	cudaEventDestroy( e0 );  cudaEventDestroy( e1 );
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
	image.assign( numPix, gmVector3() );
	for( size_t i = 0; i < numPix; i++ ){
		const double n = acc[i].w > 0.0f ? acc[i].w : 1.0;
		image[i] = gmVector3( acc[i].x / n, acc[i].y / n, acc[i].z / n );
		if( P.lamp.on ) image[i] += lampPic[i];
		if( imaging ) image[i] += imagePic[i];
		if( B.lensLamps.on ) image[i] += lensPic[i];
		if( opt.wantAov ){
			aovAlbedo[i] = gmVector3( alb[i].x / n, alb[i].y / n, alb[i].z / n );
			aovNormal[i] = gmVector3( nor[i].x / n, nor[i].y / n, nor[i].z / n );
			aovInk[i] = (float)( ink[i] / n );
		}
	}

	cerr << "gpu: traced in " << (int)tTrace << " ms (" << ( (double)numPix * P.sampleCount / ( tTrace * 1e3 ) )
		<< " M samples/s); total on the GPU " << (int)ms( t0 ) << " ms" << endl;
	return true;
}
