// *****************************************************************************
//    file: gpu/programs.cu
// purpose: The OptiX programs of mray --gpu: one camera sample per pixel per launch,
//          path-traced by a port of Scene::tracePath (path.cc) in the ray-generation
//          program (a "megakernel"). Closest-hit programs only report what was hit;
//          shadow rays end at their first hit and run no closest-hit.
//
// The path loop follows path.cc line for line in what it does: next-event
// estimation at every vertex (each light, with its shadow_samples grid at the
// first hit; one emitter point; one environment direction), MIS by the balance
// heuristic with the bounce, Russian roulette after bounce 3, clamp_indirect, and
// the same sample dimensions. The feature groups (glass, media, spectra, hair,
// SSS, motion, the traced lens with its stars and glare...) are in gpu/README.md;
// what is not on the GPU yet is not here, and gpu_host.cc warns about it.
//
// Compiled by nvcc to OptiX-IR, embedded in mray (Makefile, GPU=1).
// *****************************************************************************

#include <optix.h>
#include "shared/hd.h"
#define MRT_FACETS_SWITCH		// (shared/facets.h bothEnds: below, after params)
#define MRT_MERGE_LIMIT_PARAM	// (shared/surface.h mergeLimit: likewise)
#include "shared/sampling.h"
#include "shared/pixel_plan.h"
#include "shared/types.h"
#include "shared/bsdf.h"
#include "shared/lights.h"
#include "shared/hair.h"
#include "shared/strand.h"
#include "shared/sss.h"
#include "shared/sss_walk.h"
#include "shared/glass.h"
#include "shared/glass_in.h"
#include "shared/glass_split.h"
#include "shared/fog_lamp.h"
#include "shared/texture.h"
#include "shared/photon.h"
#include "shared/spectral_gpu.h"
#include "shared/volume_gpu.h"

using namespace mrt;

extern "C" { __constant__ LaunchParams params; }
MRT_LW bool mrt::lw::bothEnds( void ){		// mrt-209
#if defined( __CUDA_ARCH__ )
	return params.facetsBothEnds != 0;
#else
	return false;		// (no program runs on the processor)
#endif
}
MRT_LW float mrt::surf::mergeLimit( void ){		// mrt-212
#if defined( __CUDA_ARCH__ )
	return params.mergeLimit;
#else
	return 25.0f;		// (no program runs on the processor)
#endif
}
#include "cam_now.cuh"		// mrt-209: the camera at a ray's time
// the programs that hold the code of several switches: LaunchParams::lampAll says which are on
#if defined( MRT_LAMP_ALL ) || defined( MRT_LAMP_LENS )
#define MRT_RUN_SWITCHES 1
#endif

// light samples: an emitter that moves is sampled where it is at the path's time (Scene::sampleEmitter)
#ifdef MRT_MESH_KEYS
#define EMITTER_TIME , ps.time
#define EMITTER_ALONE , nullptr, ps.time
#else
#define EMITTER_TIME
#define EMITTER_ALONE
#endif

enum { HIT_TRIANGLE = 0, HIT_SPHERE = 1, HIT_CURVE = 2, HIT_MISS = 0xffffffffu };

struct Hit {
	unsigned kind, prim;
	float t, b1, b2;
	float time;		// the ray's (motion blur)
};

// the hit primitive's index in triangles / spheres: the instance's first plus OptiX's
static __forceinline__ __device__ unsigned primIndex( void ){
	return optixGetPrimitiveIndex() + (unsigned)params.instBase[optixGetInstanceId()];
}

// skip: the hair segment the ray leaves (hair.h's hairSkip; -1: none). It goes in
//  payload 1, where __anyhit__curve reads it; closest-hit then overwrites it with the prim.
//  Only the curves run any-hit (triangles and spheres are built without it)
#ifdef MRT_MESH_KEYS
// mrt-194: a moving strand's segment (hair.h, shutter keys): its 4 control points where
//  they are at the ray's time, blended between the two keys around it, as Embree and
//  OptiX blend a curve's vertices between motion keys. Q: room for them
static __forceinline__ __device__ const float4* curveAt( unsigned first, float time, float4* Q ){
	const float4* A = params.curvePoints + first;
	if( params.curveKeys < 2 || !( time > 0.0f ) ) return A;
	const float x = fminf_( time, 1.0f ) * ( params.curveKeys - 1 );
	const int i = min( params.curveKeys - 2, (int)x );
	const float f = x - i;
	A += (size_t)i * params.curvePointCount;
	const float4* B = A + params.curvePointCount;
	for( int k = 0; k < 4; k++ )
		Q[k] = make_float4( A[k].x + ( B[k].x - A[k].x ) * f, A[k].y + ( B[k].y - A[k].y ) * f,
		                    A[k].z + ( B[k].z - A[k].z ) * f, A[k].w );
	return Q;
}
#endif

// a strand the ray starts inside (OptiX's curves never report it; hair.cc's Embree
//  curves report its far wall): a point query at o on mask 2, the segment boxes, whose
//  __intersection__curveInside leaves the nearest far wall in payloads 0, 3, 4
//  (t, prim, u; INF: o is in no strand, or only in the one it leaves). Asked as a step of traceClosestAs and visible
constexpr float INSIDE_REACH = 1e-20f;
static __forceinline__ __device__ bool maybeInsideStrand( float3 o ){
	return params.curveInside && nearHair( params.hairBoxes, params.numHairBoxes, o );		// (mrt-206: else no strand is there)
}

// mrt-206 (hair_far.h): a ray that comes to hair from far off asks for the nearest strand from the edge of each box on (none of the box's
//  strands is there), piece by piece on mask 32, and then for the rest of the scene, mask 16, by the whole ray. A piece: from `at`,
//  between `from` and `to`; `gone`: how far along the whole ray `at` is. The pieces go through the SAME optixTrace as the whole
//  ray, in a loop round it (tracePayloads, visible): OptiX inlines whatever traces, so a trace of their own stood beside every
//  ray of a program (41 more in __raygen__lamps, 23 in __raygen__render), and OptiX's compiler passed 14 GB of memory at either
struct StrandPieces {
	float3 at;
	float from, to, gone, next;
	int k;
	bool last;
};
static __forceinline__ __device__ void strandPiece( StrandPieces& f, float tmin, float tmax ){
	f.last = !( f.next < tmax - f.gone );
	f.from = fmaxf_( 0.0f, tmin - f.gone );
	f.to = f.last ? tmax - f.gone : f.next;
}
static __device__ __noinline__ bool strandPieces( StrandPieces& f, float3 o, float3 d, float tmin, float tmax ){
	f.next = farHair( params.hairBoxes, params.numHairBoxes, params.hairFar, o, d );
	if( !( f.next < tmax ) ) return false;
	f.at = o;  f.gone = 0.0f;  f.k = 1;
	strandPiece( f, tmin, tmax );
	return true;
}
// after a piece that met no strand: the next one; false: there is none
static __device__ __noinline__ bool strandNextPiece( StrandPieces& f, float3 o, float3 d, float tmin, float tmax ){
	if( f.last ) return false;
	f.gone += f.next;
	f.at = o + d * f.gone;
	f.next = f.k++ < HAIR_BOXES ? farHair( params.hairBoxes, params.numHairBoxes, params.hairFar, f.at, d ) : INF;
	strandPiece( f, tmin, tmax );
	return true;
}
// is it such a ray? f: its first piece
static __forceinline__ __device__ bool fromFarToHair( StrandPieces& f, float3 o, float3 d, float tmin, float tmax ){
	return params.numHairBoxes > 0 && strandPieces( f, o, d, tmin, tmax );
}

// The nearest hit in [tmin, tmax] on `mask` (1: the scene), as the payloads leave it. flags: the ray's; first: payload 0 as it starts
static __forceinline__ __device__ void tracePayloads( float3 o, float3 d, float tmin, float tmax, int skip, unsigned mask, float time, unsigned flags, unsigned first,
		unsigned& p0, unsigned& p1, unsigned& p2, unsigned& p3, unsigned& p4 ){
	StrandPieces f;
	const bool apart = mask == 1 && fromFarToHair( f, o, d, tmin, tmax );
	bool piece = apart;
	unsigned s0 = 0, s1 = 0, s2 = HIT_MISS, s3 = 0, s4 = 0;		// (the strand found by a piece)
	for( ;; ){
		p0 = first;  p1 = (unsigned)skip;  p2 = HIT_MISS;  p3 = 0;  p4 = 0;
		if( !piece || f.from < f.to )
			optixTrace( params.handle, piece ? f.at : o, d, piece ? f.from : tmin, piece ? f.to : tmax, time,
				OptixVisibilityMask( piece ? 32 : apart ? 16 : mask ), flags, 0, 1, 0, p0, p1, p2, p3, p4 );
		if( !piece ) break;
		if( p2 != HIT_MISS ){
			tmax = f.gone + __uint_as_float( p0 );
			s0 = __float_as_uint( tmax );  s1 = p1;  s2 = p2;  s3 = p3;  s4 = p4;
			piece = false;
		} else piece = strandNextPiece( f, o, d, tmin, tmax );
	}
	if( apart && p2 == HIT_MISS && s2 != HIT_MISS ){ p0 = s0;  p1 = s1;  p2 = s2;  p3 = s3;  p4 = s4; }
}

static __forceinline__ __device__ Hit hitOf( unsigned p0, unsigned p1, unsigned p2, unsigned p3, unsigned p4, float time ){
	Hit h;
	h.time = time;
	h.t = __uint_as_float( p0 );  h.prim = p1;  h.kind = p2;
	h.b1 = __uint_as_float( p3 );  h.b2 = __uint_as_float( p4 );
	return h;
}
static __forceinline__ __device__ Hit traceMask( float3 o, float3 d, float tmin, float tmax, int skip, unsigned mask, float time ){
	unsigned p0, p1, p2, p3, p4;
	tracePayloads( o, d, tmin, tmax, skip, mask, time, OPTIX_RAY_FLAG_NONE, 0, p0, p1, p2, p3, p4 );
	return hitOf( p0, p1, p2, p3, p4, time );
}

// the surface a hit is on (-1: a hair strand, never a polygon)
static __forceinline__ __device__ int hitSurface( const Hit& h ){
	return h.kind == HIT_TRIANGLE ? params.triangles[h.prim].surface
	     : h.kind == HIT_SPHERE ? params.spheres[h.prim].surface : -1;
}

// the surface a hit is on, hair included (accel.cc's object index: the scene's surface order)
static __forceinline__ __device__ int hitObject( const Hit& h ){
	return h.kind == HIT_CURVE ? params.curveSegs[h.prim].surface : hitSurface( h );
}

// past a hit at t, for walking a ray's hits one by one
static __forceinline__ __device__ float pastHit( float t ){
	return t + fmaxf( 1e-5f, fabsf( t ) * 2e-6f );
}

// surface_t::matrixAtTime and its inverse (defined with decodeHit, below)
static __forceinline__ __device__ void motionAt( int mo, float time, float M[12] );
static __forceinline__ __device__ float3 unmovePoint( const float M[12], float3 p );

// accel.cc's onlyA query: the nearest hit in [tmin, tmax] on polygon A's own faces (its
//  triangles, a brute loop: shell owners are small solids). A moving polygon is tested with
//  the ray moved back to t = 0, where its triangles are stored (t is unchanged by that).
//  ownFaceNearest also returns the hit (the triangle and its barycentrics, as traceMask's)
static __device__ bool ownFaceNearest( int A, float3 o, float3 d, float tmin, float tmax, float time, Hit& hit ){
	const GpuMaterial& m = params.materials[A];
	if( m.motion >= 0 && time > 0.0f ){
		float M[12];
		motionAt( m.motion, time, M );
		const float3 o2 = unmovePoint( M, o );
		d = unmovePoint( M, o + d ) - o2;
		o = o2;
	}
	hit.kind = HIT_MISS;  hit.time = time;
	float tHit = INF;
	for( int i = 0; i < m.w.triCount; i++ ){
		const GpuTriangle& T = params.triangles[m.w.triFirst + i];
		const float3 e1 = T.v1 - T.v0, e2 = T.v2 - T.v0;
		const float3 pv = cross( d, e2 );
		const float det = dot( e1, pv );
		if( det == 0.0f ) continue;
		const float inv = 1.0f / det;
		const float3 tv = o - T.v0;
		const float u = dot( tv, pv ) * inv;
		if( u < 0.0f || u > 1.0f ) continue;
		const float3 qv = cross( tv, e1 );
		const float v = dot( d, qv ) * inv;
		if( v < 0.0f || u + v > 1.0f ) continue;
		const float t = dot( e2, qv ) * inv;
		if( t >= tmin && t <= tmax && t < tHit ){
			tHit = t;
			hit.kind = HIT_TRIANGLE;  hit.prim = (unsigned)( m.w.triFirst + i );
			hit.t = t;  hit.b1 = u;  hit.b2 = v;
		}
	}
	return tHit < INF;
}

// the same for a sphere that bounds a random walk (sssWalk): from o, inside it, to where d meets its wall. Not
//  __intersection__sphere: that takes an origin within 1e-4 ( radius + |x| ) of the wall as on it and shows a ray
//  going out nothing, and a walk through skin has steps of that size (mrt-194: the ball of film_skin_lamp.ray, blue's
//  mean free path 0.3 mm, the band 0.03 mm: 11 % of the blue was lost). An origin rounded onto or past the wall
//  comes out where it is
static __forceinline__ __device__ float3 xformPoint( const float M[12], float3 p );
static __forceinline__ __device__ bool ownSphereOut( unsigned prim, float3 o, float3 d, float tmax, float time, float& tHit, float3& gn ){
	const GpuSphere& S = params.spheres[prim];
	float3 centre = S.center;
	float r = S.radius;
	const int mo = params.materials[S.surface].motion;
	if( mo >= 0 && time > 0.0f ){		// where decodeHit has it
		float M[12];
		motionAt( mo, time, M );
		centre = xformPoint( M, centre );
		r *= M[0];
	}
	const float3 oc = o - centre;
	const float a = dot( d, d ), b = dot( oc, d );
	if( !( a > 0.0f ) ) return false;
	const float3 f = oc - d * ( b / a );
	const float s = sqrtf( fmaxf_( 0.0f, a * ( r * r - dot( f, f ) ) ) );
	tHit = fmaxf_( 0.0f, b > 0.0f ? ( r * r - dot( oc, oc ) ) / ( b + s ) : ( s - b ) / a );
	if( !( tHit < tmax ) ) return false;
	gn = normalize( oc + d * tHit );
	return true;
}

static __device__ bool ownFacesHit( int A, float3 o, float3 d, float tmin, float tmax, float time, float& tHit ){
	Hit h;
	const bool any = ownFaceNearest( A, o, d, tmin, tmax, time, h );
	tHit = any ? h.t : INF;
	return any;
}

static __forceinline__ __device__ float3 abs3( float3 a ){ return f3( fabsf( a.x ), fabsf( a.y ), fabsf( a.z ) ); }
// Faces of two objects in one plane (tie_faces.h): a hit on a triangle that lies in faces of other objects that win over
//  its own (opaque over clear, else listed first) becomes the hit on the first of those that holds the point, as the CPU's tie rule has it (accel.h). Float alone
//  took either, and a ray that left a glass standing on a table was started again under the table. The distance stays.
//  Not inlined, and called only at such a triangle: every other ray pays for one look at the triangle it has hit
static __device__ __noinline__ unsigned tieFace( int at, unsigned prim, float3 o, float3 d, float tHit, float time, float& b1, float& b2 ){
	const int* H = params.ties + at;
	const float3 p = o + d * tHit;
	const float pu = H[0] == 0 ? p.y : p.x, pv0 = H[0] == 2 ? p.y : p.z;
	const int cu = min( H[1] - 1, max( 0, (int)( ( pu - __int_as_float( H[3] ) ) * __int_as_float( H[5] ) ) ) );
	const int cv = min( H[2] - 1, max( 0, (int)( ( pv0 - __int_as_float( H[4] ) ) * __int_as_float( H[6] ) ) ) );
	const int* C = H + TIE_HEAD + cv * H[1] + cu;
	for( int i = C[0]; i < C[1]; i++ ){
		const int q = params.ties[i];
		const GpuTriangle& T = params.triangles[q];
		const int mo = params.materials[T.surface].motion;
		float3 a = o, w = d;
		if( mo >= 0 && time > 0.0f ){		// (ownFaceNearest)
			float M[12];
			motionAt( mo, time, M );
			a = unmovePoint( M, o );
			w = unmovePoint( M, o + d ) - a;
		}
		const float3 e1 = T.v1 - T.v0, e2 = T.v2 - T.v0;
		const float3 pv = cross( w, e2 );
		const float det = dot( e1, pv );
		if( det == 0.0f ) continue;
		const float3 tv = a - T.v0;
		const float u = dot( tv, pv ) / det, v = dot( w, cross( tv, e1 ) ) / det;
		// no seam between two triangles of one face: as far out as a float's steps at o and p move the point, over the
		//  triangle's least height
		const float3 g = cross( e1, e2 ), e3 = e2 - e1;
		const float edge = sqrtf( fmaxf_( dot( e1, e1 ), fmaxf_( dot( e2, e2 ), dot( e3, e3 ) ) ) );
		const float e = 1e-6f + 2.5e-7f * ( max3( abs3( a ) ) + max3( abs3( p ) ) ) * edge / fmaxf_( length( g ), 1e-30f );
		if( !( u >= -e && v >= -e && u + v <= 1.0f + e ) ) continue;
		b1 = u;  b2 = v;
		return (unsigned)q;
	}
	return prim;
}
static __forceinline__ __device__ void tieFirst( Hit& h, float3 o, float3 d, float time ){
	if( !params.ties || h.kind != HIT_TRIANGLE ) return;
	const int at = params.triangles[h.prim].tie;
	if( at ) h.prim = tieFace( at, h.prim, o, d, h.t, time, h.b1, h.b2 );
}

// accel.h's closest(): the nearest hit, or an edge shell (mask 4) in front of it, as
//  PrimAccel::closest() reproduces the CPU's brute loop: the shells in front of the nearest
//  hit, nearest first, the nearest hit's own shell never counting; polygon A's shell
//  counts if A's own faces are not hit nearer than the nearest hit of the objects listed
//  before A (bA), and the shell is nearer than bA; else A is excluded and the next shell
//  is tried (at most 8 owners, as PrimFilter::MAX_EXCLUDE)
//  (traceClosestAs, below)

// mrt-193, the card kept full (OptiX's shader execution reordering). All the shading is in the
//  ray generation programs, so a card's threads that run together are each at another kind of
//  surface and most wait for the others' code. After finding a path's next surface the card
//  can put the threads in order (optixReorder: the RTX 40 cards and later; older ones do
//  nothing there), by this hint: what tracePath will do at the surface found. REORDER_BITS bits, the most significant first:
//    bit 6      a hit (0: a miss: the background, and the path ends)
//    bits 5-3   a hit: the branch its material takes there (WAY_...)
//    bit 2      a hit: the surface has a texture (surfaceAlbedo)
//    bits 1-0   the path's depth, 3 for all deeper (a lamp path: its vertex)
//  Read from what the ray returned: the primitive as primIndex() numbers it, its kind as
//  __closesthit__whitted tells it. Only on mask 1 (the scene); a strand is hair without a look.
//  A hint and no more: traceClosestSorted may still find a strand or an edge shell in front,
//  and nothing but the threads' order comes of it.
//  Not inlined: one copy a program, and none of it in tracePath
static __forceinline__ __device__ bool hasTexture( const GpuMaterial& m );		// (below)
enum { WAY_WHITTED, WAY_SHEET, WAY_GLASS, WAY_HAIR, WAY_METAL, WAY_LAYERED, WAY_WALK, WAY_MATT, REORDER_BITS = 7 };
static __device__ __noinline__ unsigned reorderHint( unsigned kind, unsigned prim, int depth ){
	const unsigned deep = depth < 3 ? (unsigned)depth : 3u;
	if( kind == HIT_MISS ) return deep;
	if( kind != HIT_TRIANGLE && kind != HIT_SPHERE ) return 1u << 6 | (unsigned)WAY_HAIR << 3 | deep;
	const GpuMaterial& m = params.materials[kind == HIT_TRIANGLE ? params.triangles[prim].surface : params.spheres[prim].surface];
	const unsigned way = m.w.pathWhitted ? WAY_WHITTED : m.kind == MAT_SHEET ? WAY_SHEET : m.glass.on ? WAY_GLASS
		: m.kind == MAT_METAL ? WAY_METAL : m.kind == MAT_LAYERED ? WAY_LAYERED
		: m.sss > 0.0f && m.sssWalk ? WAY_WALK : WAY_MATT;
	return 1u << 6 | way << 3 | ( hasTexture( m ) ? 4u : 0u ) | deep;
}

// traceMask on mask 1, for the ray to a path's next surface alone (tracePath's and
//  __raygen__lamps' loops): the same ray, the same payloads through any-hit and closest-hit or
//  miss, the same Hit bit for bit; after it the threads may be put in order.
//  params.lamp.reorder 0 (MRT_REORDER=0): they are not, all else the same, to time it.
//  optixReorder is for ray generation programs only (optix_device.h: "Available in RG"): never
//  from a callable's code (mesh_join.cuh, mnee.cuh, __continuation_callable__direct), and
//  not for shadow rays or one-off rays, which have no shading of their own to sort by.
//  Not in the motion programs (MRT_MESH_KEYS), which keep optixTrace and so do not reorder:
//  with traverse, reorder and invoke a scene with a motion transform stopped in its first
//  launch (illegal memory access or invalid program counter), MRT_REORDER=0 too; the same
//  program with optixTrace here renders (measured, OptiX 9.1, RTX 4070, driver 610.88)
//  The still programs: optixTrace finds the hit, then the threads are put in order by the hint alone. With
//  optixTraverse in its place OptiX's own check (validation mode) stops a scene of two quads in its first launch (stack
//  overflow), with optixInvoke after it or without, reordering or not (same card, driver and OptiX)
//  (In traceClosestAs, `sorted`.)

// All the rays of a search for the nearest hit through ONE optixTrace, step by step round a loop. OptiX inlines whatever traces, so four calls
//  in here were four beside every search of a program: they made most of the 83 in __raygen__lamps, and its compile passed 14 GB
//  NEAREST: the ray itself; INSIDE: is o inside a strand; SHELL: the next edge shell in front of the hit; BEFORE: accel.cc's beforeObject query for
//  that shell, the nearest hit in [tmin, lim] on an object listed before its owner A (walking the hits one by one); INF if none
template<bool sorted>
static __forceinline__ __device__ Hit traceClosestAs( float3 o, float3 d, float tmin, float tmax, int skip, float time, bool ties, bool apart, int depth ){
	enum { NEAREST, INSIDE, SHELL, BEFORE };
	int step = NEAREST;
	float from = tmin, to = tmax;		// (the ray asked now)
	int leaves = skip;
	unsigned mask = apart ? 1u : 16u | 32u, flags = OPTIX_RAY_FLAG_NONE, first = 0u;
	Hit h, s;		// (s: the shell looked at)
	h.kind = s.kind = HIT_MISS;
	h.t = s.t = 0.0f;
	int excl[8];
	int nEx = 0, shells = 0, before = 0, A = -1;
	float tm = 0.0f, at = 0.0f, lim = 0.0f;
	for( ;; ){
		unsigned p0, p1, p2, p3, p4;
		tracePayloads( o, d, from, to, leaves, mask, time, flags, first, p0, p1, p2, p3, p4 );
		if( step == NEAREST ){
#ifndef MRT_MESH_KEYS
			if( sorted && params.lamp.reorder ){
				optixMakeNopHitObject();		// (sorted by the hint alone)
				optixReorder( reorderHint( p2, p1, depth ), REORDER_BITS );
			}
#endif
			h = hitOf( p0, p1, p2, p3, p4, time );
			if( ties ) tieFirst( h, o, d, time );
			step = INSIDE;
			if( maybeInsideStrand( o ) ){
				from = 0.0f;  to = INSIDE_REACH;
				mask = 2u;  flags = OPTIX_RAY_FLAG_DISABLE_ANYHIT;  first = __float_as_uint( INF );
				continue;
			}
		} else if( step == INSIDE ){
			const float te = __uint_as_float( p0 );
			if( te > tmin && te < tmax && ( h.kind == HIT_MISS || te < h.t ) ){
				h.t = te;  h.prim = p3;  h.kind = HIT_CURVE;  h.b1 = __uint_as_float( p4 );  h.b2 = 0.0f;
			}
		}
		if( step == INSIDE ){		// (both answers are there: now the shells)
			if( !params.hasShells ) return h;
			tm = h.kind == HIT_MISS ? tmax : h.t;
			if( h.kind != HIT_MISS ) excl[nEx++] = hitObject( h );
			from = tmin;
		} else {
			float bA = INF;
			bool known = true, excluded = false;		// (known: bA is; excluded: this shell is out already)
			if( step == SHELL ){
				s = hitOf( p0, p1, p2, p3, p4, time );
				if( s.kind != HIT_TRIANGLE ) return h;
				A = params.materials[params.triangles[s.prim].surface].w.shellOwner;
				for( int i = 0; i < nEx; i++ ) excluded |= excl[i] == A;
				if( !excluded ){
					if( !ownFacesHit( A, o, d, tmin, tmax, time, at ) ) return s;
					lim = fmaxf( at, s.t ) * ( 1.0f + 1e-6f );
					from = tmin;  before = 0;
					known = !( from <= lim );
				}
			} else {
				const Hit e = hitOf( p0, p1, p2, p3, p4, time );
				if( e.kind != HIT_MISS ){
					if( hitObject( e ) < A ) bA = e.t;
					else {
						from = pastHit( e.t );
						known = !( ++before < 64 && from <= lim );
					}
				}
			}
			if( !excluded ){
				if( !known ){
					step = BEFORE;  to = lim;  leaves = -1;
					mask = 1u;  flags = OPTIX_RAY_FLAG_NONE;  first = 0u;
					continue;
				}
				if( !( at < bA ) && s.t < bA ) return s;
				excl[nEx++] = A;
			}
			from = pastHit( s.t );
			++shells;
		}
		if( !( shells < 64 && nEx < 8 ) ) return h;
		step = SHELL;  to = tm;  leaves = -1;
		mask = 4u;  flags = OPTIX_RAY_FLAG_NONE;  first = 0u;
	}
}
//  ties false: the hit as it comes, for a walk that looks for one surface's own faces (accel.h closestOn)
//  apart false: strands from far off by the whole ray too, as Whitted's own trace finds them (mask 16 | 32: the same scene as 1)
static __forceinline__ __device__ Hit traceClosest( float3 o, float3 d, float tmin, float tmax, int skip = -1, float time = 0.0f,
		bool ties = true, bool apart = true ){
	return traceClosestAs<false>( o, d, tmin, tmax, skip, time, ties, apart, 0 );
}
// the same for the ray to a path's next surface: after its first ray the threads may be put in order (above)
static __forceinline__ __device__ Hit traceClosestSorted( float3 o, float3 d, float tmin, float tmax, int skip, float time, int depth ){
	return traceClosestAs<true>( o, d, tmin, tmax, skip, time, true, true, depth );
}

// a traced light in the way of o + t d, t in (0, tmax) (Scene::lightBlocks): tmax is
//  shrunk, and the light whose surface holds the ray's end (its target) is skipped.
//  Not inlined: visible() is inlined everywhere, and growing it changed the megakernel's
//  code (and images by a level) for scenes without traced lights
static __device__ __noinline__ bool tracedLightBlocks( float3 o, float3 d, float tmax ){
	const bool finite = tmax < INF;
	const float tEnd = finite ? tmax * ( 1.0f - 1e-4f ) : INF;
	const float3 e = o + d * ( finite ? tmax : 0.0f );
	const float tol = 1e-3f * ( finite ? tmax : 0.0f ) + 1e-6f;
	float t;
	bool front;
	for( int i = 0; i < params.numLights; i++ ){
		const GpuLight& Lt = params.lights[i];
		if( !Lt.traced ) continue;
		if( finite && lightHolds( Lt, e, tol ) ) continue;	// the light this ray is aimed at
		if( lightIntersect( Lt, o, d, 0.0f, tEnd, t, front ) ) return true;
	}
	return false;
}

// true if nothing blocks o + t d for t in (0, tmax)
//  Thin-walled sheets (Scene::shadowThrough) let it through: __anyhit__triangle /
//  __anyhit__sphere multiply tr by 1 - R at each and go on (a product, so the
//  order any-hit sees them in doesn't matter; each is called once per primitive)
//  blocked: SHEETS_AT for a tr that is sheetsPack's: 1 - R at four wavelengths
constexpr unsigned SHEETS_AT = 3u;
static __forceinline__ __device__ bool visible( float3 o, float3 d, float tmax, int skip, float3& tr, float time = 0.0f, unsigned blocked = 1u ){
	StrandPieces f;
	const bool apart = fromFarToHair( f, o, d, 0.0f, tmax );
	enum { WHOLE, PIECE, INSIDE };		// (one optixTrace for all, as in traceClosestAs)
	int step = apart ? PIECE : WHOLE;
	unsigned occluded, sk, t0, t1, t2;		// (a piece's and INSIDE's: the nearest hit's payloads, as in tracePayloads)
	for( ;; ){
		const bool whole = step == WHOLE, piece = step == PIECE;
		occluded = whole ? blocked : piece ? 0u : __float_as_uint( INF );  sk = (unsigned)skip;
		t0 = whole ? __float_as_uint( tr.x ) : (unsigned)HIT_MISS;  t1 = whole ? __float_as_uint( tr.y ) : 0u;  t2 = whole ? __float_as_uint( tr.z ) : 0u;
		// mask 1 | 4: the scene and the edge shells (accel.h: occluded() sees shells)
		if( !piece || f.from < f.to )
			optixTrace( params.handle, piece ? f.at : o, d, piece ? f.from : 0.0f, whole ? tmax : piece ? f.to : INSIDE_REACH, time,
				OptixVisibilityMask( piece ? 32 : !whole ? 2 : apart ? 16 | 4 : 5 ),
				whole ? (unsigned)( OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT )
					: piece ? (unsigned)OPTIX_RAY_FLAG_NONE : (unsigned)OPTIX_RAY_FLAG_DISABLE_ANYHIT,
				0, 1, whole ? 1u : 0u, occluded, sk, t0, t1, t2 );
		if( piece ){
			if( t0 != HIT_MISS ) return false;		// (a strand)
			if( !strandNextPiece( f, o, d, 0.0f, tmax ) ) step = WHOLE;
			continue;
		}
		if( !whole ){
			occluded = __uint_as_float( occluded ) < tmax ? 1u : 0u;
			break;
		}
		tr = f3( __uint_as_float( t0 ), __uint_as_float( t1 ), __uint_as_float( t2 ) );
		if( occluded != 0 || !maybeInsideStrand( o ) ) break;
		step = INSIDE;
	}
	// traced lights cast shadows (Scene::lightBlocks)
	if( occluded == 0 && params.numTraced > 0 && tracedLightBlocks( o, d, tmax ) ) occluded = 1;
	return occluded == 0;
}

extern "C" __global__ void __closesthit__triangle(){
	const float2 b = optixGetTriangleBarycentrics();
	optixSetPayload_0( __float_as_uint( optixGetRayTmax() ) );
	// instance 4: the edge shells, stored after the scene's triangles
	optixSetPayload_1( primIndex() );
	optixSetPayload_2( HIT_TRIANGLE );
	optixSetPayload_3( __float_as_uint( b.x ) );
	optixSetPayload_4( __float_as_uint( b.y ) );
}

// spheres are custom primitives: OptiX's built-in sphere reports nothing to a ray that
//  starts inside it, and the CPU's sphere::intersect reports the far wall (glass refracted
//  into a sphere, Whitted and path SSS probes, a camera inside a sphere). The nearer root
//  in [tmin, tmax], else the farther; in object space, so motion transforms apply.
//  The discriminant as Ray Tracing Gems ch. 7 (Haines et al.), robust far from the sphere
extern "C" __global__ void __intersection__sphere(){
	const GpuSphere& S = params.spheres[primIndex()];
	const float3 o = optixGetObjectRayOrigin(), d = optixGetObjectRayDirection();
	const float3 oc = o - S.center;
	const float a = dot( d, d ), b = dot( oc, d ), r2 = S.radius * S.radius;
	if( !( a > 0.0f ) ) return;
	const float3 f = oc - d * ( b / a );
	const float disc = a * ( r2 - dot( f, f ) );
	if( disc < 0.0f ) return;
	const float c = dot( oc, oc ) - r2;
	const float q = -b - copysignf( sqrtf( disc ), b );
	float t0 = q != 0.0f ? c / q : 0.0f, t1 = q / a;
	if( t0 > t1 ){ const float tt = t0;  t0 = t1;  t1 = tt; }
	// sphere::intersect's rule: an origin outside (or on) the sphere sees only the near
	//  root, never the far wall (a ray leaving the surface does not shadow its own sphere);
	//  an origin inside sees the far root. A near root within 1e-5 r of the origin is the
	//  surface the ray starts on (c cancels there, about 1e-7 r of float error)
	//  An origin within del of the surface counts as on it (outside): offsetRay moves a
	//  ray leaving a sphere about 3e-5 |x| off it, often to the inside (a shadow ray from
	//  the inner wall toward a light inside), where the CPU's ray starts exactly on it
	const float tmin = optixGetRayTmin(), tmax = optixGetRayTmax();
	const float del = 1e-4f * ( S.radius + fmaxf_( fmaxf_( fabsf( o.x ), fabsf( o.y ) ), fabsf( o.z ) ) );
	//  An origin on the surface heading inward (b < 0) sees the far wall (as sphere::intersect
	//  since mrt-100): a refracted ray leaving the entry point, a reflection inside the ball
	if( c >= -2.0f * S.radius * del ){
		const float tn = fmaxf_( tmin, 2.0f * del / sqrtf( a ) );
		if( t0 > tn && t0 < tmax ) optixReportIntersection( t0, 0 );
		else if( b < 0.0f && t0 <= tn && t1 > tn && t1 < tmax ) optixReportIntersection( t1, 0 );
	}
	else if( t1 > tmin && t1 < tmax ) optixReportIntersection( t1, 0 );
}

extern "C" __global__ void __closesthit__sphere(){
	optixSetPayload_0( __float_as_uint( optixGetRayTmax() ) );
	optixSetPayload_1( primIndex() );
	optixSetPayload_2( HIT_SPHERE );
}

// a hair strand (begin_hair): t, the segment, and where along it
extern "C" __global__ void __closesthit__curve(){
	optixSetPayload_0( __float_as_uint( optixGetRayTmax() ) );
	optixSetPayload_1( optixGetPrimitiveIndex() );
	optixSetPayload_2( HIT_CURVE );
	optixSetPayload_3( __float_as_uint( optixGetCurveParameter() ) );
}

// the inside query (traceClosestAs, INSIDE): o + t d starts inside this segment's tube (and the
//  self-hit rule doesn't skip it): march out to its wall, keep the nearest in the payload.
//  Steps of the depth inside (the wall is at least that far), at least 2% of the
//  radius, then bisection; a ray along the strand's axis that's still inside after 64
//  steps is let go
//  mrt-206, params.hairTips: the strand is one body, with the flat discs of OPTIX_CURVE_ENDCAP_ON at its two ends, as the
//  strand's own hits and hair.cc have it: at a joint the walk goes on in the next segment (256 steps)
static __forceinline__ __device__ const float4* strandPoints( int prim, float time, float4* Q ){
#ifdef MRT_MESH_KEYS
	return curveAt( params.curveSegs[prim].first, time, Q );
#else
	return params.curvePoints + params.curveSegs[prim].first;
#endif
}
// how far x is outside the strand near its segment `at` (negative: inside); at, u: the nearest point of the centre line, u exactly 0 or
//  1 on a disc (strandTip)
static __device__ __noinline__ float strandDepth( int& at, float3 x, float& u, float time ){
	float4 Q[4];
	float g = hair::tubeDistance( strandPoints( at, time, Q ), x, u );
	for( int i = 0; i < 8 && ( u <= 0.0f || u >= 1.0f ); i++ ){
		const GpuCurveSeg& S = params.curveSegs[at];
		const int step = u <= 0.0f ? -1 : 1, to = at + step;
		const bool end = step < 0 ? to < 0 || params.curveSegs[to].strand != S.strand
			: (int)S.first + 4 >= params.curvePointCount || params.curveSegs[to].strand != S.strand;
		if( end ){
			const float4* P = strandPoints( at, time, Q );
			const float3 T = hair::bsplineTangent( P[0], P[1], P[2], P[3], u );
			const float l = length( T );
			if( l > 0.0f ) g = fmaxf_( g, dot( x - hair::bsplineCentre( P[0], P[1], P[2], P[3], u ), T ) * ( step / l ) );
			break;
		}
		float v;
		const float next = hair::tubeDistance( strandPoints( to, time, Q ), x, v );
		if( !( next < g ) ) break;
		g = next;  at = to;  u = v;
	}
	return g;
}
extern "C" __global__ void __intersection__curveInside(){
	const int prim = (int)optixGetPrimitiveIndex();
	const int skip = (int)optixGetPayload_1();
	if( !params.hairTips && skip >= 0 && abs( prim - skip ) <= 1 && params.curveSegs[prim].strand == params.curveSegs[skip].strand )
		return;
	const float3 o = optixGetWorldRayOrigin(), dRaw = optixGetWorldRayDirection();
	const float dl = length( dRaw );
	if( !( dl > 0.0f ) ) return;
	const float3 d = dRaw / dl;
	if( params.hairTips ){
		const float time = optixGetRayTime();
		int at = prim;
		float u;
		float g = strandDepth( at, o, u, time );
		if( !( g < 0.0f ) ) return;
		float4 Q[4];
		const float4* P = strandPoints( prim, time, Q );
		const float minStep = 0.02f * fmaxf_( 1e-7f, fmaxf_( fmaxf_( P[0].w, P[1].w ), fmaxf_( P[2].w, P[3].w ) ) );		// (the widest: a tip may have none)
		float tIn = 0.0f, t = 0.0f;
		for( int i = 0; i < 256 && g < 0.0f; i++ ){
			tIn = t;
			t += fmaxf_( -g, minStep );
			g = strandDepth( at, o + d * t, u, time );
		}
		if( g < 0.0f ) return;
		float tOut = t;
		for( int k = 0; k < 20; k++ ){
			const float tm = 0.5f * ( tIn + tOut );
			if( strandDepth( at, o + d * tm, u, time ) < 0.0f ) tIn = tm;
			else tOut = tm;
		}
		strandDepth( at, o + d * tOut, u, time );
		if( skip >= 0 && abs( at - skip ) <= 1 && params.curveSegs[at].strand == params.curveSegs[skip].strand ) return;
		const float tw = tOut / dl;
		if( tw < __uint_as_float( optixGetPayload_0() ) ){
			optixSetPayload_0( __float_as_uint( tw ) );
			optixSetPayload_3( (unsigned)at );
			optixSetPayload_4( __float_as_uint( u ) );
		}
		return;
	}
#ifdef MRT_MESH_KEYS
	float4 Qk[4];
	const float4* P = curveAt( params.curveSegs[prim].first, optixGetRayTime(), Qk );
#else
	const float4* P = params.curvePoints + params.curveSegs[prim].first;
#endif
	float u;
	float g = hair::tubeDistance( P, o, u );
	if( !( g < 0.0f ) ) return;
	const float minStep = 0.02f * fmaxf_( 1e-7f, fminf_( fminf_( P[0].w, P[1].w ), fminf_( P[2].w, P[3].w ) ) );
	float tIn = 0.0f, t = 0.0f;
	for( int i = 0; i < 64 && g < 0.0f; i++ ){
		tIn = t;
		t += fmaxf_( -g, minStep );
		g = hair::tubeDistance( P, o + d * t, u );
	}
	if( g < 0.0f ) return;
	float tOut = t;
	for( int k = 0; k < 20; k++ ){
		const float tm = 0.5f * ( tIn + tOut );
		if( hair::tubeDistance( P, o + d * tm, u ) < 0.0f ) tIn = tm;
		else tOut = tm;
	}
	hair::tubeDistance( P, o + d * tOut, u );
	const float tw = tOut / dl;		// in the ray's own units
	if( tw < __uint_as_float( optixGetPayload_0() ) ){
		optixSetPayload_0( __float_as_uint( tw ) );
		optixSetPayload_3( (unsigned)prim );
		optixSetPayload_4( __float_as_uint( u ) );
	}
}

// hair.cc's hairFilter: a ray leaving a strand ignores the segment it left and that
//  segment's two neighbours on the same strand (the BSDF already took the light
//  through the fibre; the tube's far wall would be hit again)
extern "C" __global__ void __anyhit__curve(){
	const int skip = (int)optixGetPayload_1();
	if( skip < 0 ) return;
	const int prim = (int)optixGetPrimitiveIndex();
	if( abs( prim - skip ) <= 1 && params.curveSegs[prim].strand == params.curveSegs[skip].strand )
		optixIgnoreIntersection();
}

extern "C" __global__ void __miss__radiance(){ optixSetPayload_2( HIT_MISS ); }

// hairSurface::colorAt (hair.cc): the absorption at this hit of a strand: its `curves`
//  file's colour there (the control points' colours by the B-spline's weights), else the
//  material's hair_color
static __forceinline__ __device__ float3 strandSigma( const GpuMaterial& m, const Hit& h ){
	if( !params.curveColors || h.kind != HIT_CURVE ) return m.hairSigmaA;
	const float3* C = params.curveColors + params.curveSegs[h.prim].first;
	if( C[0].x < 0.0f ) return m.hairSigmaA;
	const float u = h.b1, t = 1 - u;
	const float b0 = t * t * t / 6, b1 = ( 3 * u * u * u - 6 * u * u + 4 ) / 6,
	            b2 = ( -3 * u * u * u + 3 * u * u + 3 * u + 1 ) / 6, b3 = u * u * u / 6;
	const float3 c = C[0] * b0 + C[1] * b1 + C[2] * b2 + C[3] * b3;
	return hair::sigmaFromColor( f3( fmaxf_( c.x, 0.0f ), fmaxf_( c.y, 0.0f ), fmaxf_( c.z, 0.0f ) ), m.hairBetaN );
}
extern "C" __global__ void __miss__shadow(){ optixSetPayload_0( 0 ); }

// path.cc addRadiance: NaN dropped; past the first vertex, clamped to clampIndirect
static __forceinline__ __device__ void addRadiance( float3& L, float3 c, int depth ){
	if( !finite3( c ) ) return;
	if( depth > 0 && params.clampIndirect > 0.0f ){
		float m = max3( c );
		if( m > params.clampIndirect ) c = c * ( params.clampIndirect / m );
	}
	L += c;
}

static __forceinline__ __device__ float3 toLinear( float3 c ){ return params.linear ? srgbDecode( c ) : c; }

// Scene::backgroundToward (path): bottom colour at -y to top colour at +y
static __forceinline__ __device__ float3 background( float3 d ){
	float t = 0.5f * ( 1.0f + d.y );
	return params.bgBottom * ( 1.0f - t ) + params.bgTop * t;
}

// the start of a ray toward w from the point p on a surface, on the side of its true face gn that w is on: every ray that
//  starts on a surface starts here. off: how far p's face may be from where it should, along gn (OnFace, Shade::off).
//  0: no triangle (a sphere, a strand, a traced light's own shape): offsetRay's fixed step, as their own tests allow for
static __forceinline__ __device__ float3 leave( float3 p, float3 gn, float3 w, float off ){
	const float3 n = dot( gn, w ) >= 0.0f ? gn : -gn;
	return off > 0.0f ? faceStart( p, n, off ) : offsetRay( p, n );
}

// a shadow ray to the point y from the offset origin o (leave() or offsetRay()), aimed
//  at y itself: its direction ws and tmax |y - o| (1 - 1e-4); 0 if o is on y. Along wi
//  (measured from p) with tmax from p it ran past y by up to offsetRay's ~2.4e-4 (at
//  |x| = 8), so geometry just behind a light shadowed it falsely (mrt-94; t-ac18c7).
//  wi, dist, the BSDF and the pdfs stay measured from p, as on the CPU (its rays start at p)
static __forceinline__ __device__ float shadowToward( float3 o, float3 y, float3& ws ){
	ws = y - o;
	const float ds = length( ws );
	if( !( ds > 0.0f ) ) return 0.0f;
	ws = ws / ds;
	return ds * ( 1.0f - 1e-4f );
}

// a hit's true (geometric) normal gn, shading normal n (hair: the tube's; hairT its
//  tangent along the strand) and surface (the index of its material)
#ifdef MRT_MESH_KEYS
// a keyed mesh's triangle (GpuDeform; mesh.h motion_file) where it is at the hit's time:
//  its keys blended as polygon::faceAtTime, OptiX's motion GAS the same way. The face
//  normal from the moved corners (polygon::read's (v2 - v1) x (v0 - v1)), the corner normals
//  blended likewise, then at the barycentrics (plane::intersectAt)
//  (corners p[3], if asked: the tangent frame's, keyedFrame)
static __device__ void keyedNormals( const Hit& h, int dk, float3& gn, float3& n, float3* p = nullptr ){
	const GpuDeform& D = params.deforms[dk];
	const int seg = D.nKeys - 1;
	const float sT = h.time * seg;
	const int i = max( 0, min( (int)sT, seg - 1 ) );
	const float f = sT - i;
	const size_t a = (size_t)D.first + 3 * ( (size_t)i * D.triCount + ( (int)h.prim - D.triFirst ) ),
	             b = a + 3 * (size_t)D.triCount;
	const float3* V = params.deformVerts;
	const float3 p0 = V[b] * f + V[a] * ( 1.0f - f ), p1 = V[b + 1] * f + V[a + 1] * ( 1.0f - f ),
	             p2 = V[b + 2] * f + V[a + 2] * ( 1.0f - f );
	if( p ){ p[0] = p0;  p[1] = p1;  p[2] = p2; }
	gn = cross( p2 - p1, p0 - p1 );
	const float gl = length( gn );
	gn = gl > 0.0f ? gn / gl : params.triangles[h.prim].n;
	n = gn;
	if( D.smooth ){
		const float3* N = params.deformNormals;
		const float b0 = 1.0f - h.b1 - h.b2;
		float3 sn = ( N[b] * f + N[a] * ( 1.0f - f ) ) * b0 + ( N[b + 1] * f + N[a + 1] * ( 1.0f - f ) ) * h.b1
		          + ( N[b + 2] * f + N[a + 2] * ( 1.0f - f ) ) * h.b2;
		if( length( sn ) > 1e-12f ){
			sn = normalize( sn );
			n = dot( sn, gn ) < 0.0f ? -sn : sn;	// keep the face's side
		}
	}
}
// the keyed mesh a triangle hit is on (-1: not one)
static __forceinline__ __device__ int keyedOf( const Hit& h ){
	return params.surfDeform && h.kind == HIT_TRIANGLE ? params.surfDeform[params.triangles[h.prim].surface] : -1;	// null: no keyed mesh
}
#endif

#ifdef MRT_MESH_KEYS
static __forceinline__ __device__ float3 cofactorTimes( const float M[12], float3 n );
// mrt-206: what a hit on surface surf has at the ray's time, as decodeHit: a face's normal turned with it, a sphere's
//  centre moved. Only the motion programs have it: the others run the code they ran
static __device__ float3 turnedNormal( int surf, float time, float3 n ){
	const int mo = params.materials[surf].motion;
	if( mo < 0 || !( time > 0.0f ) || !params.motions[mo].turns ) return n;
	float M[12];
	motionAt( mo, time, M );
	const float3 c = cofactorTimes( M, n );
	const float l = length( c );
	return l > 0.0f ? c / l : n;
}
static __device__ float3 movedCentre( int surf, float time, float3 c ){
	const int mo = params.materials[surf].motion;
	if( mo < 0 || !( time > 0.0f ) ) return c;
	float M[12];
	motionAt( mo, time, M );
	return xformPoint( M, c );
}
#endif

#ifdef MRT_LAMP_ALL
// is the hit at u of a strand's segment on the flat disc that closes the strand there? -1: the root's, 1: the tip's (OptiX gives u 0 or 1 on them)
static __forceinline__ __device__ int strandTip( unsigned prim, float u ){
	const GpuCurveSeg& S = params.curveSegs[prim];
	if( u <= 0.0f ) return prim == 0 || params.curveSegs[prim-1].strand != S.strand ? -1 : 0;
	return u >= 1.0f && ( (int)S.first + 4 >= params.curvePointCount || params.curveSegs[prim+1].strand != S.strand ) ? 1 : 0;
}
#endif

static __forceinline__ __device__ int hitGeometry( const Hit& h, float3 p, float3 d, float3& gn, float3& n, float3& hairT ){
	hairT = f3( 0 );
#ifdef MRT_MESH_KEYS
	{
		const int dk = keyedOf( h );
		if( dk >= 0 ){
			keyedNormals( h, dk, gn, n );
			return params.triangles[h.prim].surface;
		}
	}
#endif
	if( h.kind == HIT_CURVE ){
		// the tube's normal from the centre line at u; x along the strand (hair.cc)
		const GpuCurveSeg& S = params.curveSegs[h.prim];
#ifdef MRT_MESH_KEYS
		float4 Qk[4];
		const float4* P = curveAt( S.first, h.time, Qk );
#else
		const float4* P = params.curvePoints + S.first;
#endif
		const float u = h.b1;
		hairT = hair::bsplineTangent( P[0], P[1], P[2], P[3], u );
		n = p - hair::bsplineCentre( P[0], P[1], P[2], P[3], u );
		n = length( n ) > 0.0f ? normalize( n ) : -d;
#ifdef MRT_LAMP_ALL
		// mrt-206: the strand's taper is in its normal, as Embree's: a lamp path's light there goes by the true one (strand.h)
		if( params.lamp.on && ( params.lamp.surf[S.surface].bits & LAMP_HAIR ) ){
			const float l2 = dot( hairT, hairT );
			if( const int tip = strandTip( h.prim, u ) ){		// (on an end's disc: its true face is along the strand; hair.cc)
				gn = normalize( hairT * (float)tip );
				return S.surface;
			}
			if( l2 > 0.0f ) n = normalize( n - hairT * ( hair::bsplineRadiusSlope( P[0], P[1], P[2], P[3], u ) / l2 ) );
		}
#endif
		gn = n;
		return S.surface;
	}
	if( h.kind == HIT_TRIANGLE ){
		const GpuTriangle& T = params.triangles[h.prim];
		gn = T.n;
		n = T.n;
		if( T.smooth ){
			const float b0 = 1.0f - h.b1 - h.b2;
			float3 sn = T.n0 * b0 + T.n1 * h.b1 + T.n2 * h.b2;
			if( length( sn ) > 1e-12f ){
				sn = normalize( sn );
				n = dot( sn, T.n ) < 0.0f ? -sn : sn;	// keep the face's side
			}
		}
#ifdef MRT_MESH_KEYS
		gn = turnedNormal( T.surface, h.time, gn );
		n = turnedNormal( T.surface, h.time, n );
#endif
		return T.surface;
	}
	const GpuSphere& S = params.spheres[h.prim];
#ifdef MRT_MESH_KEYS
	gn = n = normalize( p - movedCentre( S.surface, h.time, S.center ) );
#else
	gn = n = normalize( p - S.center );
#endif
	return S.surface;
}

// surface_t::objectPoint (at t = 0)
static __forceinline__ __device__ float3 objectPoint( const GpuMaterial& m, float3 p ){
	return m.objO + m.objX * p.x + m.objY * p.y + m.objZ * p.z;
}
// path.cc filmAt: the film at p at time, light arriving in index n1, over a base n3 + i k3
static __forceinline__ __device__ thinfilm::Film filmAt( const GpuMaterial& m, float3 p, float time, float n1, float3 n3, float3 k3 ){
	thinfilm::Film f;
	f.n1 = n1;  f.nf = m.filmIor;  f.n3 = n3;  f.k3 = k3;
	if( m.filmNoiseAmount > 0.0f && m.motion >= 0 && time > 0.0f ){		// the swirl moves with the surface
		float M[12];
		motionAt( params.motions[m.motion].look, time, M );
		p = unmovePoint( M, p );
	}
	f.d = m.filmNoiseAmount > 0.0f
		? thinfilm::thicknessAt( params.perm, objectPoint( m, p ), m.filmD, m.filmNoiseScale, m.filmNoiseAmount )
		: m.filmD;
	return f;
}
// mrt-203, a thin film on solid glass (path.cc `coloured`, `filmed`). Its reflectance where light comes to the glass at cosI, outside: from
//  its outside
static __device__ __noinline__ float3 coatR( const GpuMaterial& m, float3 p, float time, bool outside, float ior, float cosI ){
	return filmAt( m, p, time, outside ? 1.0f : ior, f3( outside ? ior : 1.0f ), f3( 0 ) ).R( cosI ); }
// `--blur-facets off`: one facet's light alone, as before mrt-209. Rough glass asks it everywhere; it goes with the switch
static __forceinline__ __device__ bool frostFacets( const GpuMaterial& m ){ return ( m.cures & CURE_BLUR ) != 0; }
// path.cc frostBands: a film on rough glass has its colour in the bands' shares
static __forceinline__ __device__ bool frostBands( const GpuMaterial& m ){ return m.film && params.spectral.on && frostFacets( m ); }
static __forceinline__ __device__ float coatChance( float3 R ){ return split::pickChance( mean3( R ) ); }
// ... for a ray along d: the chance of the reflection, in the place of Fresnel's; R: its colour. 1: total reflection. The scatter
//  functions (glass.h) are then told which way: c = -1 the reflection, 2 the refraction
static __device__ __noinline__ float coatedGlass( const GpuMaterial& m, float3 p, float time, float3 d, float3 n, float3 g, float ior, bool rough, float u, float v, float3& R ){
	float cosI, eta, sin2T;
	R = f3( 1 );
	if( !glassMeets( d, n, g, ior, rough, m.glass.blur, u, v, cosI, eta, sin2T ) ) return 1.0f;
	R = coatR( m, p, time, dot( d, g ) < 0.0f, ior, cosI );
	if( rough && frostBands( m ) ) R = specShares( params.spectral.Minv, R );
	return coatChance( R );
}
// ... what the reflection or the refraction carries of the light; l: the wavelength, in a spectral scene (path.cc byLane). bands: R in their shares
static __forceinline__ __device__ float3 coatPart( float3 R, bool reflected, float l, bool bands = false ){
	const GpuSpectral& S = params.spectral;
	if( S.on && l > 0.0f && !( R.x == R.y && R.y == R.z ) ) R = f3( bands ? specExtinction( S, R, l ) : specReflectance( S, R, l ) );
	return reflected ? R : f3( 1 ) - R;
}
// ... of rough glass: R is the way's own colour, all its facets in it; with `--blur-facets off` the reflection's, as above
static __forceinline__ __device__ float3 frostPart( const GpuMaterial& m, float3 R, bool reflected, float l ){
	return coatPart( R, reflected || frostFacets( m ), l, frostBands( m ) ); }
// surface_look.h surfaceFilm: the film on the bare metal or on the layers' top interface; false: none
//  LOOK_FILM: in a spectral scene a metal's index is that of its f0 at the wavelength (filmMetalAt), as path.cc filmK has it
static __forceinline__ __device__ bool filmByLane( const GpuMaterial& m ){ return m.metal && ( m.cures & LOOK_FILM ) && params.spectral.on; }
static __forceinline__ __device__ void filmMetalAt( const GpuMaterial& m, float f0, thinfilm::Film& f ){
	if( !( m.kind == MAT_LAYERED && m.coat > 0.0f ) ) thinfilm::metalIndex( f3( f0 ), f.n3, f.k3 ); }
static __device__ __noinline__ bool surfFilm( const GpuMaterial& m, float3 p, float time, thinfilm::Film& f ){
	if( !m.film || !( m.kind == MAT_METAL || m.kind == MAT_LAYERED ) ) return false;
	float3 n3 = f3( 1.5f ), k3 = f3( 0 );		// the clearcoat's index
	if( !( m.kind == MAT_LAYERED && m.coat > 0.0f ) ){
		if( m.metal ) thinfilm::metalIndex( toLinear( m.f0 ), n3, k3 );
		else n3 = f3( m.ior );					// the plastic
	}
	f = filmAt( m, p, time, 1.0f, n3, k3 );
	return true;
}
// Scene::shellReflectance: a thin-walled sheet's reflectance at cos theta (it lets 1 - R through)
static __forceinline__ __device__ float3 shellReflectance( const GpuMaterial& m, float3 p, float time, float cosI ){
	if( m.film )		// the sheet is the film: air | film | air
		return filmAt( m, p, time, 1.0f, f3( 1 ), f3( 0 ) ).R( cosI );
	// a pane of index n: its two faces, the reflections between them added incoherently
	const float n = m.refractIndex;
	const float sin2T = ( 1.0f - cosI * cosI ) / ( n * n );
	const float r = fresnelDielectric( cosI, sqrtf( fmaxf_( 0.0f, 1.0f - sin2T ) ), 1.0f / n );
	return f3( 2.0f * r / ( 1.0f + r ) );
}
// Scene::shadowThrough: true if light gets from o along d up to tmax; tr *= what the
//  thin-walled sheets on the way let through (visible()'s any-hit does it)
static __forceinline__ __device__ bool shadowThrough( float3 o, float3 d, float tmax, int skip, float3& tr, float time ){
	return visible( o, d, tmax, skip, tr, time );
}
// the same at four wavelengths l: t (the CPU's `at`, `trAt`)
static __noinline__ __device__ bool shadowSheets( float3 o, float3 d, float tmax, int skip, const float* l, float* t, float time ){
	unsigned w[3];
	sheetsPack( l, t, w );
	float3 tr = f3( __uint_as_float( w[0] ), __uint_as_float( w[1] ), __uint_as_float( w[2] ) );
	if( !visible( o, d, tmax, skip, tr, time, SHEETS_AT ) ) return false;
	w[0] = __float_as_uint( tr.x );  w[1] = __float_as_uint( tr.y );  w[2] = __float_as_uint( tr.z );
	float at[4];
	sheetsUnpack( w, at, t );
	return true;
}

// a shadow ray meets a triangle or sphere (scenes with thin-walled sheets only; the
//  geometry is built without any-hit otherwise): a sheet lets 1 - R through and the
//  ray goes on; anything else blocks it. Camera and bounce rays: accepted as ever
static __device__ __noinline__ float3 sheetNormal( const Hit& h, float3 o, float3 d );		// (below)
static __forceinline__ __device__ void shadowAnyHit( int surf, float3 n, unsigned kind ){
	if( !( optixGetRayFlags() & OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT ) ) return;
	const GpuMaterial& m = params.materials[surf];
	if( m.kind != MAT_SHEET ) return;		// blocks: the trace ends, occluded
	const float3 d = optixGetWorldRayDirection();
	const float3 p = optixGetWorldRayOrigin() + d * optixGetRayTmax();
	if( params.reliefPanes ){		// (the smooth normal and the relief, as the processor's shadow ray)
		Hit h;
		h.kind = kind;  h.prim = primIndex();  h.t = optixGetRayTmax();  h.time = optixGetRayTime();
		h.b1 = h.b2 = 0.0f;
		if( kind == HIT_TRIANGLE ){ const float2 bc = optixGetTriangleBarycentrics();  h.b1 = bc.x;  h.b2 = bc.y; }
		n = sheetNormal( h, optixGetWorldRayOrigin(), d );
	}
	const float3 R = shellReflectance( m, p, optixGetRayTime(), fabsf( dot( d, n ) ) );
	if( optixGetPayload_0() == SHEETS_AT ){
		unsigned w[3] = { optixGetPayload_2(), optixGetPayload_3(), optixGetPayload_4() };
		float l[4], t[4];
		sheetsUnpack( w, l, t );
		for( int k = 0; k < 4; k++ ) t[k] *= 1.0f - specReflectance( params.spectral, R, l[k] );
		if( !( t[0] + t[1] + t[2] + t[3] > 0.0f ) ) return;
		sheetsPack( l, t, w );
		optixSetPayload_2( w[0] );
		optixSetPayload_3( w[1] );
		optixSetPayload_4( w[2] );
		optixIgnoreIntersection();
		return;
	}
	const float3 tr = mul( f3( __uint_as_float( optixGetPayload_2() ), __uint_as_float( optixGetPayload_3() ),
		__uint_as_float( optixGetPayload_4() ) ), f3( 1 ) - R );
	if( max3( tr ) <= 0.0f ) return;		// nothing gets through: occluded
	optixSetPayload_2( __float_as_uint( tr.x ) );
	optixSetPayload_3( __float_as_uint( tr.y ) );
	optixSetPayload_4( __float_as_uint( tr.z ) );
	optixIgnoreIntersection();
}
extern "C" __global__ void __anyhit__triangle(){
	const GpuTriangle& T = params.triangles[primIndex()];
#ifdef MRT_MESH_KEYS
	const int dk = params.surfDeform ? params.surfDeform[T.surface] : -1;
	if( dk >= 0 ){		// a keyed sheet: its face normal at the ray's time, as the CPU's
		Hit h;
		h.kind = HIT_TRIANGLE;  h.prim = primIndex();  h.time = optixGetRayTime();
		const float2 bc = optixGetTriangleBarycentrics();
		h.b1 = bc.x;  h.b2 = bc.y;
		float3 gn, n;
		keyedNormals( h, dk, gn, n );
		shadowAnyHit( T.surface, gn, HIT_TRIANGLE );
		return;
	}
	if( params.materials[T.surface].kind == MAT_SHEET ){		// (nothing else reads the normal)
		shadowAnyHit( T.surface, turnedNormal( T.surface, optixGetRayTime(), T.n ), HIT_TRIANGLE );
		return;
	}
#endif
	shadowAnyHit( T.surface, T.n, HIT_TRIANGLE );
}
extern "C" __global__ void __anyhit__sphere(){
	const GpuSphere& S = params.spheres[primIndex()];
	const float3 d = optixGetWorldRayDirection();
	const float3 p = optixGetWorldRayOrigin() + d * optixGetRayTmax();
#ifdef MRT_MESH_KEYS
	shadowAnyHit( S.surface, normalize( p - movedCentre( S.surface, optixGetRayTime(), S.center ) ), HIT_SPHERE );
#else
	shadowAnyHit( S.surface, normalize( p - S.center ), HIT_SPHERE );
#endif
}

struct OnFace { float3 p;  float off; };		// a hit's point, and how far its face may be from it (below)
static __forceinline__ __device__ OnFace onFace( const Hit& h, float3 p, float3 gn );

////////// subsurface scattering (scene.cc: Scene::directIrradiance, calcSubsurface) //////////

// the direct light reaching p with normal n: each light's colour x n.l, one shadow
//  ray per light (an area light: a point in grid cell stratum % cells, or random).
//  As the CPU: no spot cone, no MIS, the plain light colour
//  (gn, off: the true face there, leave())
//  in, lc: the glass it stands in with its lamps (-1: none), and the wavelength (scene.h; beerOver: below)
static __device__ __noinline__ float3 beerOver( int g, float t, float lambda );
static __forceinline__ __device__ float3 directIrradiance( float3 p, float3 n, float3 gn, float off, int stratum, PixelSampler& ps, int in, float lc ){
	float3 E = f3( 0 );
	for( int li = 0; li < params.numLights; li++ ){
		const GpuLight& Lt = params.lights[li];
		float3 l;
		float tMax = INF, far = INF;
		float scale = 1.0f;
		float3 target = Lt.position;
		if( Lt.directional )
			l = Lt.direction;
		else{
			if( lightIsArea( Lt ) ){
				const int g = Lt.grid, cells = g * g;
				const int k = stratum >= 0 ? stratum % cells : min( (int)( ps.rng.uniform() * cells ), cells - 1 );
				const float u = ( k % g + ps.rng.uniform() ) / g, v = ( k / g + ps.rng.uniform() ) / g;
				target = lightPointAt( Lt, p, u, v );
			}
			l = target - p;
			const float dist = length( l );
			if( dist <= 1e-10f ) continue;
			l = l / dist;
			far = dist;
			if( lightIsArea( Lt ) || !params.whitted ) tMax = dist * ( 1.0f - 1e-4f );		// to the lamp (scene.cc)
			if( Lt.traced && !params.whitted ){		// path: falls off (scene.cc directIrradiance)
				if( !lightEmitsToward( Lt, p ) ) continue;
				scale = lightColorScale( Lt, p, l, dist );
			}
			else if( !lightIsArea( Lt ) && !params.whitted ) scale = lightFade( Lt, dist );
		}
		const float ndotl = dot( n, l );
		if( ndotl <= 0.0f ) continue;		// facing away: no shadow ray needed
		// tr starts at 0: shadowAnyHit then finds nothing gets through a thin-walled sheet,
		//  so sheets block here, as the CPU's occluded() (it has no shadowThrough)
		float3 tr = f3( 0 );
		// an area light: aimed at its point from the offset origin (shadowToward)
		const float3 o = leave( p, gn, l, off );
		float3 ws = l;
		if( tMax < INF && !( ( tMax = shadowToward( o, target, ws ) ) > 0.0f ) ) continue;
		if( !visible( o, ws, tMax, -1, tr, ps.time ) ) continue;
		const float3 e = Lt.color * ( ndotl * scale );		// scale 1: exact, the old sum's bits
		E += in >= 0 ? mul( e, beerOver( in, far, lc ) ) : e;		// mrt-203
	}
	return E;
}

// how far past a hit (or off the entry point) a probe or a walk restarts: the CPU's
//  1e-4 d, and at least the sphere test's on-the-surface band (__intersection__sphere:
//  1e-4 of the radius + |x|), so a restart inside a sphere sees its far wall. Entering a
//  sphere at a slant (cosI = -dir.n), that step goes only step x cos deep, still in the
//  band, so step until 3 bands deep, at most to the chord's middle (the deepest point)
static __forceinline__ __device__ float sssStep( const Hit& hh, float3 at, float3 dir, float3 n2, float dMin ){
	float step = fmaxf_( fmaxf_( 1e-6f, 1e-4f * dMin ),
		3e-4f * fmaxf_( fmaxf_( fabsf( at.x ), fabsf( at.y ) ), fabsf( at.z ) ) + 3e-4f * dMin );
	if( hh.kind == HIT_SPHERE ){
		const float cosI = -dot( dir, n2 );
		if( cosI > 0.0f ){
			const float rad = params.spheres[hh.prim].radius;
			const float del = 1e-4f * ( rad + fmaxf_( fmaxf_( fabsf( at.x ), fabsf( at.y ) ), fabsf( at.z ) ) );
			step = fmaxf_( step, fminf_( 3.0f * del / cosI, rad * cosI ) );
		}
	}
	return step;
}

// Scene::sssWalk: subsurface scattering as a random walk (`subsurface_method
//  random_walk`, the default; shared/sss_walk.h has the maths and its sources). The
//  light enters surface surf at po (entry: that hit; nOut: the outward normal there),
//  cosine-weighted into it, walks through the medium of colour albedo and profile width
//  m.sssRadius, and leaves at pi with throughput T (ni: the hit's normal there, gi the
//  true one, both facing out). Only surf bounds the medium: a still polygon (m.sssInst)
//  traces its own triangles alone (mask 8); a sphere is met by its own equation
//  (ownSphereOut); a moving polygon traces the scene,
//  stepping past other surfaces and finding its own faces behind coincident ones (a brute
//  loop over its triangles, slow on a big mesh). False: absorbed
//  or lost. The walk's randoms come from the pixel's stream (ps.rng), as the CPU's
//  from randDouble
#ifdef MRT_LAMP_WAX
// mrt-173: the lamp paths' walk through wax (MRT_LAMP_WAX, in the programs of `everywhere` and the lens's `_eye`,
//  Makefile): all other pictures run the code without it (gpu README).
//  sssWalk's ends, as the CPU's SssEnds: its first and last directions, and the face it came out by (HIT_MISS: a sphere, which has no maps)
struct SssEnds { float3 in, out;  Hit hit; };
#endif
static __device__ bool sssWalk( const GpuMaterial& m, int surf, const Hit& entry, float3 po, float3 nOut,
		float3 albedo, float3 start, PixelSampler& ps, float3& pi, float3& ni, float3& gi, float3& T, float& off		// off: Shade::off, at pi
#ifdef MRT_LAMP_WAX
		, SssEnds* ends = nullptr
#endif
		){
	const float3 d = m.sssRadius;
	float sigT[3], alpha[3], Tc[3];
	for( int c = 0; c < 3; c++ )
		sssw::coefficients( comp( albedo, c ), comp( d, c ), sigT[c], alpha[c], Tc[c], m.sssTurn );
	// start: sss_walk.h's v, the walks this path has made before, or a lamp path's light as it arrives (scene.h)
	const float from0[3] = { start.x, start.y, start.z };
	float v0[3];
	sssw::startWeights( from0, v0, Tc );
	const float dMin = fminf_( d.x, fminf_( d.y, d.z ) );

	// in: cosine-weighted about -nOut, from just below po, where the CPU starts. Not offsetRay: its 256 float steps
	//  are 0.06 mm deep at 2 m from the origin, a fifth of blue's mean free path in skin (mrt-194: 5 % of the blue
	//  lost there, 40 % at 20 m; ballwalk.cc). A start that float rounds to the outside is met below instead: on the
	//  first leg the flat face it went in by is no way out (goneIn)
	float x, y, z;
	float3 dir, pos;
	auto goIn = [&]( float3 at, float3 out ){
		const float3 in = -out;
		float3 a, b;
		frameAround( in, a, b );
		const float u = ps.rng.uniform(), v = ps.rng.uniform();
		sssw::cosineHemisphere( u, v, x, y, z );
		dir = normalize( a * x + b * y + in * z );
		pos = at + in * fmaxf_( 1e-6f, 1e-4f * dMin );
	};
	goIn( po, normalize( nOut ) );
	Hit wall = entry;		// the face it went in by last, at leg `since`: here, or where the surface sent it back
	int since = 0;
	// (mrt-209: about a smoothed normal it may start outward through the true face. That is out, as on the CPU, and no rounding)
	bool inward = true;
	if( m.sssTurn > 0.0f && entry.kind == HIT_TRIANGLE ){
		float3 gn1, n1, t1;
		hitGeometry( entry, po, -nOut, gn1, n1, t1 );
		inward = dot( dir, gn1 ) * dot( nOut, gn1 ) < 0.0f;
	}
	auto goneIn = [&]( int leg, const Hit& hh ){ return leg == since && inward && wall.kind == HIT_TRIANGLE && hh.kind == HIT_TRIANGLE && hh.prim == wall.prim; };
#ifdef MRT_LAMP_WAX
	if( ends ){ ends->in = dir;  ends->hit.kind = HIT_MISS; }
#endif

	const int most = m.sssTurn > 0.0f ? sssw::MAX_STEPS_TURNED : sssw::MAX_STEPS;
	for( int i = 0; i < most; i++ ){
		float w[3];
		const int ch = sssw::pickWeighted( Tc, v0, ps.rng.uniform(), w );
		if( ch < 0 ) return false;
		const float t = sssw::distance( sigT[ch], ps.rng.uniform() );
		// the nearest hit on this surface within t, as the CPU's checkIntersectionsOn:
		//  only this surface bounds the medium. OptiX has no per-surface query here (the
		//  triangles run no any-hit), so a hit on another surface (inside, or coincident
		//  with one of this surface's faces: a box standing on a floor) is followed by
		//  this polygon's own faces up to just past it (ownFaceNearest), then stepped past
		float3 from = pos;
		float travelled = 0.0f, left = t;
		bool out = false;
		Hit met = entry;		// where it is out (a sphere: itself)
		if( entry.kind == HIT_SPHERE ){		// a sphere: its own wall, nothing traced
			if( ownSphereOut( entry.prim, pos, dir, t, ps.time, travelled, gi ) ){
				pi = pos + dir * travelled;
				off = 0.0f;
				ni = gi;
				out = true;
			}
			left = 0.0f;
		}
		else if( m.sssInst ){
			// a still polygon: its triangles alone, under their mask-8 instance (gpu_host.cc),
			//  so other surfaces are never seen; another walk surface's faces (two SSS solids
			//  that overlap) are stepped past. Hit::prim is the scene's triangle index
			float tmin = 0.0f;
			for( int guard = 0; guard < 64 && tmin < t; guard++ ){
				const Hit hh = traceMask( pos, dir, tmin, t, -1, 8, ps.time );
				if( hh.kind == HIT_MISS ) break;
				if( hitSurface( hh ) != surf || goneIn( i, hh ) ){ tmin = pastHit( hh.t );  continue; }
				const float3 at = pos + dir * hh.t;
				float3 gn2, n2, t2;
				hitGeometry( hh, at, dir, gn2, n2, t2 );
				travelled = hh.t;
				ni = normalize( n2 );
				gi = normalize( gn2 );
				const OnFace f = onFace( hh, at, gi );
				pi = f.p;  off = f.off;
				out = true;
				met = hh;
#ifdef MRT_LAMP_WAX
				if( ends ) ends->hit = hh;
#endif
				break;
			}
			left = 0.0f;		// skips the scene-trace loop below
		}
		for( int guard = 0; guard < 32 && left > 0.0f; guard++ ){
			Hit hh = traceClosest( from, dir, 0.0f, left, -1, ps.time, false );
			if( hh.kind == HIT_MISS ) break;
			float3 at = from + dir * hh.t;
			float3 gn2, n2, t2;
			int hs = hitGeometry( hh, at, dir, gn2, n2, t2 );
			float step = 0.0f;
			if( hs != surf ){
				step = sssStep( hh, at, dir, n2, dMin );
				Hit own;
				if( m.w.triCount > 0
				 && ownFaceNearest( surf, from, dir, 0.0f, fminf_( left, hh.t + step ), ps.time, own ) ){
					hh = own;
					at = from + dir * hh.t;
					hs = hitGeometry( hh, at, dir, gn2, n2, t2 );
				}
			}
			if( hs == surf && goneIn( i, hh ) )
				step = fmaxf_( step, 1e-6f * ( 1.0f + fmaxf_( fmaxf_( fabsf( at.x ), fabsf( at.y ) ), fabsf( at.z ) ) ) );
			else if( hs == surf ){
				travelled += hh.t;
				ni = normalize( n2 );
				gi = normalize( gn2 );
				const OnFace f = onFace( hh, at, gi );
				pi = f.p;  off = f.off;
				out = true;
				met = hh;
#ifdef MRT_LAMP_WAX
				if( ends ) ends->hit = hh;
#endif
				break;
			}
			from = at + dir * step;
			travelled += hh.t + step;
			left -= hh.t + step;
		}
		if( out ){
			sssw::leave( Tc, w, sigT, travelled );
			if( dot( gi, dir ) < 0.0f ) gi = -gi;
			if( dot( ni, gi ) < 0.0f ) ni = -ni;
			if( m.sssTurn > 0.0f && ps.rng.uniform() < m.sssTurn ){		// mirrored back inside, about the true face (mrt-209)
				goIn( pi, gi );
				wall = met;
				since = i + 1;
				inward = true;
				continue;
			}
#ifdef MRT_LAMP_WAX
			if( ends ) ends->out = dir;
#endif
			T = f3( Tc[0], Tc[1], Tc[2] );
			return Tc[0] + Tc[1] + Tc[2] > 0.0f;
		}
		pos = pos + dir * t;
		sssw::scatter( Tc, w, sigT, alpha, t );
		if( fmaxf_( Tc[0], fmaxf_( Tc[1], Tc[2] ) ) < (float)sssw::MIN_T ) return false;
		const float u = ps.rng.uniform(), v = ps.rng.uniform();
		sssw::uniformSphere( u, v, x, y, z );
		dir = f3( x, y, z );
	}
	return false;
}

// the diffuse light that enters surface surf near po and leaves at po
//  (Christensen-Burley profile; probe rays as pbrt: an axis, a channel, a radius,
//  a segment through the disc point; any hit on the same surface is an entry point)
//  With `subsurface_method random_walk` (the default): N walks from po instead (entry:
//  the hit, dir: the ray's direction), each lit by the direct light where it leaves
static __device__ float3 calcSubsurface( const GpuMaterial& m, int surf, float3 po, float3 nIn, float3 albedo,
		PixelSampler& ps, bool strata, const Hit& entry, float3 dir, int in = -1, float lc = 0.0f ){
	const float3 ns = normalize( nIn );
	const float3 ref = fabsf( ns.x ) < 0.9f ? f3( 1, 0, 0 ) : f3( 0, 1, 0 );
	const float3 ss = normalize( cross( ref, ns ) );
	const float3 ts = cross( ns, ss );
	const float3 d = m.sssRadius;
	const int N = m.sssSamples;
	const float dMin = fminf_( d.x, fminf_( d.y, d.z ) );
	enum { MAX_HITS = 8 };

	sss::Strata st;
	if( strata ){
		const int S = (int)nextPow2( (uint32_t)ps.count );
		const uint64_t h = ps.hash( DIM_SSS );
		const int s = (int)ps.shuffledK( h );
		st.fromHash( h, s, S );
	}
	else if( m.sssWalk ){
		st.s = 0;  st.S = 1;  st.lightOff = -1;
		st.axisOff = st.chOff = 0;
		st.rOff = st.phiOff = 0.0f;
	}
	else{
		st.s = 0;  st.S = 1;  st.lightOff = -1;
		st.axisOff = min( (int)( ps.rng.uniform() * 4 ), 3 );
		st.chOff = min( (int)( ps.rng.uniform() * 3 ), 2 );
		st.rOff = ps.rng.uniform();  st.phiOff = ps.rng.uniform();
	}
	float3 sum = f3( 0 );

	// the random walk (scene.cc calcSubsurface): the same units as the profile's (both
	//  tend to A x E on a thick, flat, evenly lit part)
	if( m.sssWalk ){
		const float3 nOut = dot( ns, dir ) > 0.0f ? -ns : ns;		// the side the light comes in from
		for( int k = 0; k < N; k++ ){
			float3 pi, ni, gi, T;
			float offI;
			if( !sssWalk( m, surf, entry, po, nOut, albedo, f3( 1 ), ps, pi, ni, gi, T, offI ) ) continue;
			const float3 E = directIrradiance( pi, ni, gi, offI, st.lightOff >= 0 ? st.lightOff + st.s * N + k : -1, ps, in, lc );
			sum += mul( T, E );
		}
		return sum / (float)N;
	}
	for( int k = 0; k < N; k++ ){
		const int ax = ( k + st.axisOff ) % 4;
		float3 vx, vy, vz;
		if( ax == 0 || ax == 2 ){ vx = ss;  vy = ts;  vz = ns; }
		else if( ax == 1 ){ vx = ts;  vy = ns;  vz = ss; }
		else{ vx = ns;  vy = ss;  vz = ts; }

		const int ch = ( k + st.chOff ) % 3;
		const float dc = comp( d, ch );
		const float ur = fmodf( ( k + ( st.s + ps.rng.uniform() ) / st.S ) / N + st.rOff, 1.0f );
		const float r = sss::sampleR( dc, ur ), rMax = sss::rMax( dc );
		if( r >= rMax ) continue;
		const float phi = 2.0f * PI * fmodf( st.phiOff + k * 0.6180339887498949f
				+ ( st.s + ps.rng.uniform() ) / ( N * st.S ), 1.0f );
		const float l = 2.0f * sqrtf( rMax * rMax - r * r );
		const float3 base = po + ( vx * cosf( phi ) + vy * sinf( phi ) ) * r - vz * ( 0.5f * l );

		// every hit on this surface along the segment; each step restarts just past
		//  the last hit (the CPU's 1e-4 d, at least the sphere test's on-surface band)
		float3 hitP[MAX_HITS], hitN[MAX_HITS], hitG[MAX_HITS];
		float hitOff[MAX_HITS];
		int nFound = 0;
		float3 from = base;
		float left = l;
		for( int guard = 0; guard < 4 * MAX_HITS && nFound < MAX_HITS && left > 0.0f; guard++ ){
			const Hit hh = traceClosest( from, vz, 0.0f, left, -1, ps.time );
			if( hh.kind == HIT_MISS ) break;
			const float3 at = from + vz * hh.t;
			float3 gn2, n2, t2;
			if( hitGeometry( hh, at, vz, gn2, n2, t2 ) == surf ){
				const OnFace f = onFace( hh, at, gn2 );
				hitP[nFound] = f.p;  hitOff[nFound] = f.off;
				hitN[nFound] = n2;  hitG[nFound] = gn2;
				nFound++;
			}
			// past the sphere test's on-the-surface band (__intersection__sphere: 1e-4 of
			//  the radius + |x|), so a restart inside a sphere sees its far wall
			float step = fmaxf_( fmaxf_( 1e-6f, 1e-4f * dMin ),
				3e-4f * fmaxf_( fmaxf_( fabsf( at.x ), fabsf( at.y ) ), fabsf( at.z ) ) + 3e-4f * dMin );
			// entering a sphere at a slant, that step goes only step x cos deep, still in
			//  the band (counted as outside, so the far wall was missed and the probe lost
			//  its exit point: SSS on spheres ~2% darker). The CPU's band is 1e-10, so
			//  its 1e-4 d step is inside at any slant but the most grazing. Step until
			//  3 bands deep, at most to the chord's middle (deepest point)
			if( hh.kind == HIT_SPHERE ){
				const float cosI = -dot( vz, n2 );
				if( cosI > 0.0f ){
					const float rad = params.spheres[hh.prim].radius;
					const float del = 1e-4f * ( rad + fmaxf_( fmaxf_( fabsf( at.x ), fabsf( at.y ) ), fabsf( at.z ) ) );
					step = fmaxf_( step, fminf_( 3.0f * del / cosI, rad * cosI ) );
				}
			}
			const float3 next = at + vz * step;
			left -= hh.t + step;
			from = next;
		}
		if( nFound == 0 ) continue;
		const int pick = min( (int)( ps.rng.uniform() * nFound ), nFound - 1 );
		const float3 pi = hitP[pick], ni = normalize( hitN[pick] );

		// pdf of pi over all 3 axes x 3 channels (pbrt's Pdf_Sp)
		const float3 dv = po - pi;
		const float dl[3] = { dot( dv, ss ), dot( dv, ts ), dot( dv, ns ) };
		const float nl[3] = { dot( ni, ss ), dot( ni, ts ), dot( ni, ns ) };
		const float rProj[3] = { sqrtf( dl[1] * dl[1] + dl[2] * dl[2] ),
		                         sqrtf( dl[2] * dl[2] + dl[0] * dl[0] ),
		                         sqrtf( dl[0] * dl[0] + dl[1] * dl[1] ) };
		const float axisProb[3] = { 0.25f, 0.25f, 0.5f };
		float pdf = 0.0f;
		for( int a = 0; a < 3; a++ ){
			const float rp = fmaxf_( rProj[a], 1e-6f * dMin );
			for( int c = 0; c < 3; c++ )
				if( rp < sss::rMax( comp( d, c ) ) )
					pdf += sss::pdfArea( rp, comp( d, c ) ) * fabsf( nl[a] ) * axisProb[a] / 3.0f;
		}
		pdf /= nFound;
		if( pdf <= 0.0f ) continue;

		const float3 E = directIrradiance( pi, ni, hitG[pick], hitOff[pick], st.lightOff >= 0 ? st.lightOff + st.s * N + k : -1, ps, in, lc );
		if( sum3( E ) <= 0.0f ) continue;

		// the profile at the true 3D distance (pbrt's Sp)
		const float rr = fmaxf_( length( dv ), 1e-6f * dMin );
		sum += f3( albedo.x * sss::pdfArea( rr, d.x ) * E.x, albedo.y * sss::pdfArea( rr, d.y ) * E.y,
		           albedo.z * sss::pdfArea( rr, d.z ) * E.z ) / pdf;
	}
	return sum / (float)N;
}

struct Aov { float3 albedo, normal; float ink; double filmX, filmY; };	// film: where the sample hit, pixels (mrt-96)

// a hit, decoded: its point, the true (geometric) normal gn, the hit's normal n
//  (smooth on a smooth mesh, on the face's side) and its surface
struct Shade {
	float3 p, gn, n;
	float3 hairT;		// a hair: the strand's tangent (0 otherwise)
	int surf;
	float off;			// how far p's face may be from it, along gn (OnFace; leave())
	TexHit th;
};
// surface_t::matrixAtTime: motion mo's keys blended at time (3 rows of 4)
static __forceinline__ __device__ void motionAt( int mo, float time, float M[12] ){
	const GpuMotion& g = params.motions[mo];
	const int seg = g.nKeys - 1;
	const float s = time * seg;
	const int i = max( 0, min( (int)s, seg - 1 ) );
	const float f = s - i;
	const float* A = params.motionKeys + 12 * ( g.first + i );
	for( int k = 0; k < 12; k++ ) M[k] = f * A[12 + k] + ( 1.0f - f ) * A[k];
}
static __forceinline__ __device__ float3 xformPoint( const float M[12], float3 p ){
	return f3( M[0] * p.x + M[1] * p.y + M[2] * p.z + M[3],
	           M[4] * p.x + M[5] * p.y + M[6] * p.z + M[7],
	           M[8] * p.x + M[9] * p.y + M[10] * p.z + M[11] );
}
// With M's rows r0, r1, r2 and c0 = r1 x r2, c1 = r2 x r0, c2 = r0 x r1: the cofactor
//  matrix has ROWS c0, c1, c2, and the inverse has COLUMNS c0 / det, c1 / det, c2 / det
//  (M c0 = ( det, 0, 0 )). (Both were transposed before mrt-65: a turning face's normal
//  turned backwards, so a spinning propeller's blades were lit as if turned the other way.)
// the 3 x 3 part's cofactor matrix times n: cross( M a, M b ) = cof( M ) ( a x b ), so a
//  face normal turns as plane::normalAt's cross product of the moved vertices
static __forceinline__ __device__ float3 cofactorTimes( const float M[12], float3 n ){
	const float3 r0 = f3( M[0], M[1], M[2] ), r1 = f3( M[4], M[5], M[6] ), r2 = f3( M[8], M[9], M[10] );
	const float3 c0 = cross( r1, r2 ), c1 = cross( r2, r0 ), c2 = cross( r0, r1 );
	return f3( dot( c0, n ), dot( c1, n ), dot( c2, n ) );
}
// p moved back to where it was at t = 0 (surface_t::objectPoint's matrixAtTime inverse)
static __forceinline__ __device__ float3 unmovePoint( const float M[12], float3 p ){
	const float3 r0 = f3( M[0], M[1], M[2] ), r1 = f3( M[4], M[5], M[6] ), r2 = f3( M[8], M[9], M[10] );
	const float3 c0 = cross( r1, r2 ), c1 = cross( r2, r0 ), c2 = cross( r0, r1 );
	const float det = dot( r0, c0 );
	const float3 q = p - f3( M[3], M[7], M[11] );
	return ( c0 * q.x + c1 * q.y + c2 * q.z ) / det;
}

// mrt-207: where a hit lies and how sure that is (hd.h faceBound): a triangle's point from its corners, not along the
//  ray, whose t is off by the triangle's size; off along its true normal gn. p: the point along the ray, kept for what
//  is no triangle (off 0: see leave). struct OnFace is above, before the skin
static __forceinline__ __device__ OnFace onTriangle( const float3& v0, const float3& v1, const float3& v2, float b1, float b2,
		float3 gn, float ulps ){
	const float3 e1 = v1 - v0, e2 = v2 - v0;
	OnFace f;
	f.p = v0 + ( e1 * b1 + e2 * b2 );
	f.off = alongNormal( faceBound( v0, e1, e2, ulps ), gn );
	return f;
}
// a moving surface's triangle at the hit's time: the card takes the ray to the face as it stands at t = 0, and the point
//  goes back by the same matrix: both roundings on top (getWorldToObjectTransformedPositionError and
//  getObjectToWorldTransformedPositionAndError, there; the inverse is not exact: 3 of a float's half steps for 2)
static __device__ OnFace onMovedTriangle( const GpuTriangle& T, int mo, float time, float b1, float b2, float3 gn ){
	float M[12];
	motionAt( mo, time, M );
	const float3 e1 = T.v1 - T.v0, e2 = T.v2 - T.v0, q = T.v0 + ( e1 * b1 + e2 * b2 );
	OnFace f;
	f.p = xformPoint( M, q );
	const float3 r0 = f3( M[0], M[1], M[2] ), r1 = f3( M[4], M[5], M[6] ), r2 = f3( M[8], M[9], M[10] );
	const float3 c0 = cross( r1, r2 ), c1 = cross( r2, r0 ), c2 = cross( r0, r1 );
	const float3 t = abs3( f3( M[3], M[7], M[11] ) ), w = abs3( f.p ) + t;
	const float3 there = ( abs3( c0 ) * w.x + abs3( c1 ) * w.y + abs3( c2 ) * w.z ) / fmaxf_( fabsf( dot( r0, c0 ) ), 1e-30f );
	const float3 e = faceBound( T.v0, e1, e2 ) + there * 1.788139769587360206e-07f, back = abs3( q );
	const float c = 1.19209317972490680404e-07f;
	const float3 a0 = abs3( r0 ), a1 = abs3( r1 ), a2 = abs3( r2 );
	f.off = alongNormal( f3( dot( a0, e ) + c * ( dot( a0, back ) + t.x ), dot( a1, e ) + c * ( dot( a1, back ) + t.y ),
		dot( a2, e ) + c * ( dot( a2, back ) + t.z ) ), gn );
	f.off = fmaxf_( f.off, T.tieOff );
	return f;
}
static __forceinline__ __device__ OnFace onStillTriangle( const GpuTriangle& T, float b1, float b2, float3 gn ){
	OnFace f = onTriangle( T.v0, T.v1, T.v2, b1, b2, gn, 1.0f );
	f.off = fmaxf_( f.off, T.tieOff );		// (tie_faces.h)
	return f;
}
static __forceinline__ __device__ OnFace onFace( const Hit& h, float3 p, float3 gn ){
	OnFace f;
	f.p = p;  f.off = 0.0f;
	if( h.kind != HIT_TRIANGLE ) return f;
#ifdef MRT_MESH_KEYS
	const int dk = keyedOf( h );
	if( dk >= 0 ){		// (its corners are blended between two keys: 3 roundings more)
		float3 pk[3], g, n;
		keyedNormals( h, dk, g, n, pk );
		return onTriangle( pk[0], pk[1], pk[2], h.b1, h.b2, gn, 4.0f );
	}
#endif
	const GpuTriangle& T = params.triangles[h.prim];
	const int mo = h.time > 0.0f ? params.materials[T.surface].motion : -1;
	if( mo >= 0 ) return onMovedTriangle( T, mo, h.time, h.b1, h.b2, gn );
	return onStillTriangle( T, h.b1, h.b2, gn );
}
// the same at a point sampleEmitter took on emitter i (a mean of its three corners: 3 roundings more)
static __forceinline__ __device__ float emitterOff( int i, float3 n ){
	const GpuEmitter& e = params.emitters[i];
	return e.sphere ? 0.0f : alongNormal( faceBound( e.a, e.b - e.a, e.c - e.a, 4.0f ), n );
}

#ifdef MRT_MESH_KEYS
// a keyed face's tangent frame (texture.h movedTangent): u0..u2 the inverse of the map that
//  takes the face at rest (key 0: its edges and unit normal) to the face p[3] (surfaces.cc
//  faceMap, which applies the map itself)
static __device__ void keyedFrame( const Hit& h, int dk, const float3* p, TexHit& th ){
	const GpuDeform& D = params.deforms[dk];
	const size_t a = (size_t)D.first + 3 * (size_t)( (int)h.prim - D.triFirst );
	const float3* V = params.deformVerts;
	const float3 E1 = V[a + 1] - V[a], E2 = V[a + 2] - V[a], e1 = p[1] - p[0], e2 = p[2] - p[0];
	float3 N0 = cross( E1, E2 ), n = cross( e1, e2 );
	const float l0 = length( N0 ), l = length( n );
	th.u0 = f3( 1, 0, 0 );  th.u1 = f3( 0, 1, 0 );  th.u2 = f3( 0, 0, 1 );
	if( !( l0 > 0.0f && l > 0.0f ) ) return;
	N0 = N0 / l0;  n = n / l;
	// U = R W^-1, R = [E1 E2 N0], W = [e1 e2 n]: W^-1's rows are (e2 x n, n x e1, e1 x e2) / det
	const float det = dot( e1, cross( e2, n ) );
	if( !( fabsf( det ) > 0.0f ) ) return;
	const float3 r0 = cross( e2, n ) / det, r1 = cross( n, e1 ) / det, r2 = cross( e1, e2 ) / det;
	// column j of U = R (W^-1 e_j) = E1 r0_j + E2 r1_j + N0 r2_j
	th.u0 = E1 * r0.x + E2 * r1.x + N0 * r2.x;
	th.u1 = E1 * r0.y + E2 * r1.y + N0 * r2.y;
	th.u2 = E1 * r0.z + E2 * r1.z + N0 * r2.z;
}

// decodeHit on a keyed mesh (keyedNormals): no time matrix; textures read the hit as it
//  is (a deforming mesh's world point, as the CPU's objectPoint), with no UV derivatives
//  (moved, as a moving face's on the CPU); tangents moved by keyedFrame
static __device__ Shade decodeKeyedHit( const Hit& h, float3 o, float3 d, int dk ){
	Shade s;
	s.p = o + d * h.t;
	s.hairT = f3( 0 );
	float3 pk[3];
	keyedNormals( h, dk, s.gn, s.n, pk );
	{
		const OnFace at = onTriangle( pk[0], pk[1], pk[2], h.b1, h.b2, s.gn, 4.0f );		// (as onFace)
		s.p = at.p;  s.off = at.off;
	}
	s.surf = params.triangles[h.prim].surface;
	s.th.p = s.p;  s.th.n = s.n;
	s.th.sphere = false;  s.th.center = f3( 0 );  s.th.radius = 0.0f;
	s.th.tri = params.triTex ? &params.triTex[h.prim] : nullptr;
	s.th.b1 = h.b1;  s.th.b2 = h.b2;
	s.th.T = &params.triangles[h.prim];
	s.th.moved = true;  s.th.atRest = false;
	s.th.fc = f3( 0 );  s.th.fr = 0.0f;
	keyedFrame( h, dk, pk, s.th );
	s.th.fpValid = 0;
	return s;
}
#endif

// mrt-206 (hair_far.h): the point on a strand that a far ray's piece found (strandPieces). The whole ray's t is rounded to more than a strand's
//  width there, so it is worked out again from the edge that the ray was asked from: where the ray meets the ball of the
//  strand's width about its middle line at u, on which the hit lies
static __device__ __noinline__ float3 strandPoint( const Hit& h, float3 o, float3 d ){
	const GpuCurveSeg& S = params.curveSegs[h.prim];
#ifdef MRT_MESH_KEYS
	float4 Qk[4];
	const float4* P = curveAt( S.first, h.time, Qk );
#else
	const float4* P = params.curvePoints + S.first;
#endif
	float3 at = o;
	float gone = 0.0f;
	for( int k = 0; k < HAIR_BOXES; k++ ){		// (strandNextPiece's steps)
		const float next = farHair( params.hairBoxes, params.numHairBoxes, params.hairFar, at, d );
		if( !( gone + next <= h.t ) ) break;
		gone += next;
		at = o + d * gone;
	}
	const float3 c = hair::bsplineCentre( P[0], P[1], P[2], P[3], h.b1 );
	const float r = hair::bsplineRadius( P[0], P[1], P[2], P[3], h.b1 );
	const float3 w = at - c, side = w - d * dot( w, d );
	return c + side - d * sqrtf( fmaxf_( 0.0f, r * r - dot( side, side ) ) );
}

static __forceinline__ __device__ Shade decodeHit( const Hit& h, float3 o, float3 d ){
#ifdef MRT_MESH_KEYS
	{
		const int dk = keyedOf( h );
		if( dk >= 0 ) return decodeKeyedHit( h, o, d, dk );
	}
#endif
	Shade s;
	s.p = o + d * h.t;
	s.off = 0.0f;
	const bool moved = h.kind != HIT_CURVE && h.time > 0.0f
		&& params.materials[h.kind == HIT_SPHERE ? params.spheres[h.prim].surface : params.triangles[h.prim].surface].motion >= 0;
	s.th.sphere = false;  s.th.tri = nullptr;  s.th.b1 = h.b1;  s.th.b2 = h.b2;
	s.th.T = nullptr;  s.th.moved = s.th.atRest = false;  s.th.fpValid = 0;
	s.hairT = f3( 0 );
	if( h.kind == HIT_CURVE ){
		if( h.t > params.hairFar ) s.p = strandPoint( h, o, d );
		s.surf = hitGeometry( h, s.p, d, s.gn, s.n, s.hairT );
	}
	else if( h.kind == HIT_TRIANGLE ){
		const GpuTriangle& T = params.triangles[h.prim];
		s.gn = T.n;
		s.n = T.n;
		if( T.smooth ){
			const float b0 = 1.0f - h.b1 - h.b2;
			float3 sn = T.n0 * b0 + T.n1 * h.b1 + T.n2 * h.b2;
			if( length( sn ) > 1e-12f ){
				sn = normalize( sn );
				s.n = dot( sn, T.n ) < 0.0f ? -sn : sn;	// keep the face's side
			}
		}
		s.surf = T.surface;
		if( !moved ){
			const OnFace at = onStillTriangle( T, h.b1, h.b2, s.gn );
			s.p = at.p;  s.off = at.off;
		}
		s.th.T = &T;
		if( params.triTex ) s.th.tri = &params.triTex[h.prim];
	}
	else{
		const GpuSphere& S = params.spheres[h.prim];
		s.gn = s.n = normalize( s.p - S.center );
		s.surf = S.surface;
		s.th.sphere = true;  s.th.center = S.center;  s.th.radius = S.radius;
		s.th.fc = S.center;  s.th.fr = S.radius;
	}
	s.th.p = s.p;
	s.th.n = s.n;
	// motion blur: the CPU's intersectors move the surface by matrixAtTime( time ) when
	//  time > 0: a sphere's normal from its moved centre; a motion_* face's normal turns
	//  (and a time_xform's that turns or stretches: surface.h turnsNormals); textures and stipples read the point moved
	//  back to t = 0 (objectPoint)
	if( moved ){
		const int mo = params.materials[s.surf].motion;
		{
			float M[12];
			motionAt( mo, h.time, M );
			if( h.kind == HIT_SPHERE ){
				const float3 c = xformPoint( M, s.th.center );
				s.gn = s.n = normalize( s.p - c );
				s.th.fc = c;  s.th.fr = M[0] * s.th.radius;		// sphere::intersect's radiusAtT
			}
			else if( params.motions[mo].turns ){
				s.gn = normalize( cofactorTimes( M, s.gn ) );
				s.n = normalize( cofactorTimes( M, s.n ) );
			}
			if( h.kind == HIT_TRIANGLE ){
				const OnFace at = onMovedTriangle( params.triangles[h.prim], mo, h.time, h.b1, h.b2, s.gn );
				s.p = at.p;  s.off = at.off;
			}
			s.th.n = s.n;
			if( params.motions[mo].look != mo ) motionAt( params.motions[mo].look, h.time, M );
			s.th.p = unmovePoint( M, s.p );
			s.th.moved = s.th.atRest = true;
			const float3 z = unmovePoint( M, f3( 0 ) );
			s.th.u0 = unmovePoint( M, f3( 1, 0, 0 ) ) - z;
			s.th.u1 = unmovePoint( M, f3( 0, 1, 0 ) ) - z;
			s.th.u2 = unmovePoint( M, f3( 0, 0, 1 ) ) - z;
		}
	}
	return s;
}
static __forceinline__ __device__ bool hasTexture( const GpuMaterial& m ){
	return m.tex.legacy >= 0 || m.tex.colorMap >= 0 || m.tex.normalMap >= 0 || m.tex.proc >= 0
		|| m.tex.roughMap >= 0 || m.tex.specMap >= 0;
}
// Scene::sheetNormal: the unit normal that a thin-walled sheet's reflectance is read by at its hit h, there by d from o: with relief that one
static __device__ __noinline__ float3 sheetNormal( const Hit& h, float3 o, float3 d ){
	const Shade s = decodeHit( h, o, d );
	const GpuMaterial& m = params.materials[s.surf];
	float3 n = s.n;
	if( params.reliefPanes && hasTexture( m ) ) surfaceAlbedo( m, params.images, params.procTex, s.th, n );
	return normalize( n );
}

#define PI_D 3.14159265358979323846
#include "whitted.cuh"		// group D: the Whitted integrator and NPR (ray type 1)

//////////// group C: the fog and volumes (path.cc) ////////////

///////////// Beer's law in solid glass (mrt-203: scene.h GlassList, path.cc; shared/glass_in.h) /////////////

// glass with an inside (scene.h solidGlass)
static __forceinline__ __device__ bool solidGlass( const GpuMaterial& m ){ return m.glass.on && m.kind != MAT_HAIR && m.kind != MAT_SHEET; }
// what the glass g (a surface) takes per unit length: of the wavelength lambda in a spectral scene (`absorption` too), else RGB
static __device__ __noinline__ float3 beerExt( int g, float lambda ){
	const GpuSpectral& S = params.spectral;
	const float3 ext = params.materials[g].glass.ext;
	if( !( S.on && lambda > 0.0f ) ) return ext;
	return f3( specExtinction( S, ext, lambda ) + ( S.mat[g].absorb >= 0 ? curveAt( S.pool + S.mat[g].absorb, lambda ) : 0.0f ) );
}
// Scene::beer: over a stretch of length t in it (-1: in none). Out of an open one, to the sky: 1
static __device__ __noinline__ float3 beerOver( int g, float t, float lambda ){ return g >= 0 && t < INF ? beer( beerExt( g, lambda ), t ) : f3( 1 ); }
static __forceinline__ __device__ int beerTop( GlassIn in ){ return in ? glassTop( in, params.media.beerBits ) : -1; }
// the list after a refraction at the glass `surf`
static __forceinline__ __device__ GlassIn beerThrough( GlassIn in, int surf, bool entering ){
	if( !params.media.beerBits ) return 0;
	return entering ? glassEnter( in, surf, params.media.beerBits ) : glassLeave( in, surf, params.media.beerBits );
}
// Scene::glassAround: by a fixed line from p, every glass that it leaves without having gone into it, the first one innermost
static __device__ __noinline__ GlassIn glassesAt( float3 p, float time ){
	const GpuMedia& M = params.media;
	bool any = false;
	for( int i = 0; i < M.numBeerBox && !( i > 1 && any ); i++ ){		// (in the first, about them all, and in one more)
		const float3 lo = M.beerBox[2 * i], hi = M.beerBox[2 * i + 1];
		any = p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y && p.z >= lo.z && p.z <= hi.z;
		if( !i && !any ) return 0;
	}
	if( !any ) return 0;
	// FACES: path.cc's guard, with its reason. MET: the glasses the line has gone into and not left, at once: a word of each thread's stack
	//  for each, which path.cc need not save. Glass in glass in glass is 3; 16 is a choice, not measured. Either limit met is counted and said
	enum { FACES = 64, MET = 16 };
	int left[GLASS_IN_MOST], met[MET], numLeft = 0, numMet = 0;
	const float3 d = f3( 0.36f, 0.48f, 0.8f );
	for( int k = 0; ; k++ ){
		if( k == FACES ){ atomicAdd( M.beerCut, 1u );  break; }
		const Hit h = traceClosest( p, d, 0.0f, INF, -1, time );
		if( h.kind == HIT_MISS ) break;
		const Shade sh = decodeHit( h, p, d );
		if( solidGlass( params.materials[sh.surf] ) ){
			if( dot( d, sh.gn ) > 0.0f ){
				int j = numMet - 1;
				while( j >= 0 && met[j] != sh.surf ) j--;
				if( j >= 0 ) met[j] = met[--numMet];
				else if( numLeft < GLASS_IN_MOST ) left[numLeft++] = sh.surf;
			}
			else if( numMet < MET ) met[numMet++] = sh.surf;
			else{ atomicAdd( M.beerCut + 1, 1u );  break; }
		}
		p = leave( sh.p, sh.gn, d, sh.off );
	}
	GlassIn in = 0;
	while( numLeft ) in = glassEnter( in, left[--numLeft], M.beerBits );
	return in;
}
static __forceinline__ __device__ GlassIn glassAround( float3 p, float time ){ return params.media.beerBits ? glassesAt( p, time ) : 0; }
// Scene::beerFromEye: over the first t of a camera ray from o, where the eye may stand in glass
static __forceinline__ __device__ float3 beerFromEye( float3 o, float t, float lambda, float time ){
	return params.media.beerBits ? beerOver( beerTop( glassesAt( o, time ) ), t, lambda ) : f3( 1 );
}

// Scene::FogAt, fogLampPdf, fogLampSample, fogLamps (shared/fog_lamp.h): the lamps in the fog
//  (mrt-203, scene.h: and in the volumes that scatter. on: the lamps are looked for on [a, b]; f0 > f1: no fog there; med: what
//  scatters at t, -1 the fog, else that volume; pd: how likely that medium's own draw was to take t)
struct FogAt { int on;  float3 o, d;  float f0, f1, a, b, t, pd;  int med, in;		// in (mrt-203): the glass the ray lies in there (-1: none), and so the way on to a lamp
#ifdef MRT_LAMP_ALL
	float q;		// mrt-203 (scene.h): over 0 if a lamp path can bring the lamps' light to it too: tracePath's lampQ
	float3 from;  float before;  int room;		// mrt-211 (scene.h): the path's last vertex, how far o is from it, the sheets the light may pass
	float near;		// mrt-212 (scene.h): nearjoin::from() of that vertex x K, over 0 if it was joined to a lit place
#endif
};
// an argument that only the programs with lamp paths have (the others' functions stay as they were)
#ifdef MRT_LAMP_ALL
#define LAMP_ARG( ... ) , __VA_ARGS__
// Light::samplePdf (mrt-203)
static __forceinline__ __device__ float lampSamplePdf( const GpuLight& Lt, float3 p, float3 wi, float dist ){
	return lightIsArea( Lt ) ? lightPdfToward( Lt, p, wi, dist ) : Lt.directional ? 1.0f : dist * dist;
}
static __device__ __noinline__ float fogLampShare( const FogAt& at, float3 p, float3 wi, float dist, float3 y, float3 ny,
	float f, float pl, float pA, int li, float3 tr, float time, float& over );
#else
#define LAMP_ARG( ... )
#endif

static __forceinline__ __device__ bool fogLampOn( const GpuLight& Lt ){
	return lightIsArea( Lt ) && ( Lt.traced || Lt.falloffDist > 0.0f ) && !( Lt.traced && !params.lightSampling );
}
static __device__ foglamp::Range<float> fogLampRange( const GpuLight& Lt, const FogAt& at ){
	const float reach = Lt.shape == LIGHT_RECT ? 0.5f * sqrtf( Lt.width * Lt.width + Lt.height * Lt.height ) : Lt.radius;
	return foglamp::range<float, float3>( at.o, at.d, at.a, at.b, Lt.position, reach, Lt.spot != 0, Lt.spotDir, Lt.spotCosOuter );
}
// Scene::lampLine: the part of the ray, up to tMax, where the lamps are looked for: from the first to the last of the fog and
//  the volumes that scatter
static __device__ __noinline__ void lampLine( float3 o, float3 d, float tMax, FogAt& at ){
	const GpuMedia& M = params.media;
	at.o = o;  at.d = d;
	at.a = at.b = at.t = at.pd = 0.0f;  at.med = -1;
	at.on = M.fog && boxSpan( M.fogLo, M.fogHi, o, d, tMax, at.f0, at.f1 );
	if( at.on ){ at.a = at.f0;  at.b = at.f1; }
	else{ at.f0 = 1.0f;  at.f1 = 0.0f; }
	for( int vi = 0; vi < M.numVolumes; vi++ ){
		const GpuVolume& V = M.volumes[vi];
		float t0, t1;
		if( !( max3( V.albedo ) > 0.0f ) || !volSpan( V, o, d, tMax, t0, t1 ) ) continue;
		at.a = at.on ? fminf_( at.a, t0 ) : t0;
		at.b = at.on ? fmaxf_( at.b, t1 ) : t1;
		at.on = 1;
	}
	if( params.numLights == 0 ) at.on = 0;
}
static __device__ float fogLampPdf( const GpuLight& Lt, const FogAt& at, float& pd ){
	pd = 1.0f;
	if( !at.on || !fogLampOn( Lt ) ) return 0.0f;
	pd = at.pd;
	return foglamp::density( fogLampRange( Lt, at ), at.t );
}
// what a light sample found out on its way, for the next medium at the same point (Scene::LampSight)
struct LampSight { bool known, clear;  float3 tr;  float through; };
// the light sample's share, before the light's colour and Beer's law over dist, its way to the lamp; 0: nothing
static __device__ float3 fogLampSample( const GpuLight& Lt, float3 p, float3 d, float g, float u, float v, bool last,
		float pd, float pe, PixelSampler& ps, float& dist, LampSight& see LAMP_ARG( const FogAt& at, int li, bool drawn ) ){
	const float3 none = f3( 0 );
	if( !lightEmitsToward( Lt, p ) ) return none;
	if( Lt.traced && !params.lightSampling ) return none;	// brute force
	const float3 y = lightPointAt( Lt, p, u, v );
	float3 wi = y - p;
	dist = length( wi );
	if( dist <= 1e-10f ) return none;
	wi = wi / dist;
	const float sp = Lt.spot ? lightSpotToward( Lt, p - y ) : 1.0f;		// from the point it leaves (t-f04f26)
	if( sp <= 0.0f ) return none;
	const float pl = lightPdfToward( Lt, p, wi, dist );
	if( pl <= 0.0f ) return none;
	const float f = phaseHG( dot( d, wi ), g );
	const float all = pd * ( last ? pl : pl + f ) + pe * pl;
	if( !( pd > 0.0f && all > 0.0f ) ) return none;
	if( !see.known ){
		see.known = true;
		see.tr = f3( 1 );
		see.clear = visible( p, wi, dist * ( 1.0f - 1e-4f ), -1, see.tr, ps.time );
		see.through = -1.0f;
	}
	if( !see.clear ) return none;
	const float3 tr = see.tr;
#ifdef MRT_LAMP_ALL
	if( at.q > 0.0f ){		// mrt-203: all four weights are fogLampShare's (drawn: this is the equi-angular draw's point)
		float over;
		const float s = fogLampShare( at, p, wi, dist, y, Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position ),
			f, pl, params.lamp.lightPA[li], li, tr, ps.time, over );
		if( s >= 0.0f ){
			if( see.through < 0.0f ) see.through = mediaTr( params.media, p, wi, dist, ps.rng );
			return tr * ( sp * ( PI / lightSolidAngle( Lt, p ) ) * f * see.through
				* ( s / pl * ( drawn ? over * ( pd / pe ) : 1.0f ) ) );
		}
	}
#endif
	if( see.through < 0.0f ) see.through = mediaTr( params.media, p, wi, dist, ps.rng );
	return tr * ( sp * ( PI / lightSolidAngle( Lt, p ) ) * f * see.through * ( pd / all ) );
}
// one more point of the ray for each lamp; the light of lambda, and in outX that of the others (fogInScatter); in vol, volX what
//  the volumes scatter of it, times their albedo
static __noinline__ __device__ float3 fogLamps( FogAt at, float g, int depth, bool last, float lambda, PixelSampler& ps,
		int nS, const float* lamX, float3* outX, float3& vol, float3* volX ){
	const GpuMedia& M = params.media;
	float3 out = f3( 0 );
	vol = f3( 0 );
	for( int j = 0; j < nS; j++ ) outX[j] = volX[j] = f3( 0 );
	for( int li = 0; li < params.numLights; li++ ){
		const GpuLight& Lt = params.lights[li];
		if( !fogLampOn( Lt ) ) continue;
		const foglamp::Range<float> r = fogLampRange( Lt, at );
		if( !r.on ) continue;
		float ut, unused, u, v;
		ps.sample2D( depth + foglamp::DEPTH_T, PSLOT_LIGHT + li, ut, unused );
		ps.sample2D( depth + foglamp::DEPTH_Y, PSLOT_LIGHT + li, u, v );
		at.t = foglamp::draw( r, ut );
		const float pe = foglamp::density( r, at.t );
		if( !( pe > 0.0f ) ) continue;
		const float3 p = at.o + at.d * at.t;
		const float skipped = M.numVolumes > 0 ? volumesSkipped( M, at.o, at.d, at.t, ps.rng ) : 1.0f;
		LampSight see;
		see.known = false;
		float dist = 0.0f;
		// (mrt-203: the ray's way there and the light's on to the lamp, in one glass)
		auto dimmed = [&]( const float3& c, float l ) -> float3 { return at.in >= 0 ? mul( c, beerOver( at.in, at.t + dist, l ) ) : c; };
		if( at.t >= at.f0 && at.t <= at.f1 ){
			at.med = -1;
			at.pd = foglamp::fogDensity( M.fogDensity, at.f0, at.t );
			// (the volumes on the way; the fog's own is in pd)
			const float3 tr = fogLampSample( Lt, p, at.d, g, u, v, last, at.pd, pe, ps, dist, see LAMP_ARG( at, li, true ) ) * skipped;
			if( max3( tr ) > 0.0f ){
				out += dimmed( mul( lightAt( params.spectral, Lt, li, lambda, lambda ), tr ), lambda );
				for( int j = 0; j < nS; j++ ) outX[j] += dimmed( mul( lightAt( params.spectral, Lt, li, lamX[j], lamX[j] ), tr ), lamX[j] );
			}
		}
		// and what the volumes there scatter of the same light: the way to p, skipped points and all, is in their pd
		if( skipped > 0.0f ) for( int vi = 0; vi < M.numVolumes; vi++ ){
			const GpuVolume& V = M.volumes[vi];
			float t0, t1;
			if( !( max3( V.albedo ) > 0.0f ) || !volSpan( V, at.o, at.d, at.b, t0, t1 ) || at.t < t0 || at.t > t1 ) continue;
			const float sigma = volSigmaT( V, p );
			if( !( sigma > 0.0f ) ) continue;
			at.med = vi;
			at.pd = sigma * fogTr( M, at.o, at.d, at.t ) * skipped;		// (Scene::mediaPd)
			const float3 tr = fogLampSample( Lt, p, at.d, V.g, u, v, last, at.pd, pe, ps, dist, see LAMP_ARG( at, li, true ) );
			if( !( max3( tr ) > 0.0f ) ) continue;
			const float3 a = toLinear( V.albedo );
			auto by = [&]( float l ) -> float3 { return params.spectral.on && l > 0.0f ? f3( specReflectance( params.spectral, a, l ) ) : a; };
			vol += mul( dimmed( mul( lightAt( params.spectral, Lt, li, lambda, lambda ), tr ), lambda ), by( lambda ) );
			for( int j = 0; j < nS; j++ ) volX[j] += mul( dimmed( mul( lightAt( params.spectral, Lt, li, lamX[j], lamX[j] ), tr ), lamX[j] ), by( lamX[j] ) );
		}
	}
	return out;
}

// Scene::fogInScatter: at a point p in a medium, the ray having come along d, the
//  light of the lights, emitters and environment scattered toward -d (phase x Le x Tr),
//  before the albedo and the throughput. MIS with the phase-sampled bounce (last: none
//  follows, full weight).
//  mrt-102: nS secondary wavelengths lamX[j] too, outX[j] theirs (the lights' colours
//  differ by lane, all else is shared); the return is lambda's
static __device__ float3 fogInScatter( float3 p, float3 d, float g, int depth, bool last, float lambda, PixelSampler& ps,
		const FogAt& at, int nS = 0, const float* lamX = nullptr, float3* outX = nullptr ){
	float3 direct = f3( 0 );
	for( int j = 0; j < nS; j++ ) outX[j] = f3( 0 );
	// mrt-203, Beer: a lamp in the same glass (no solid glass's face is in the way)
	auto dimmed = [&]( const float3& c, float dist, float l ) -> float3 { return at.in >= 0 ? mul( c, beerOver( at.in, dist, l ) ) : c; };
	for( int li = 0; li < params.numLights; li++ ){
		const GpuLight& Lt = params.lights[li];
		float3 C = lightAt( params.spectral, Lt, li, lambda, lambda );
		float3 CX[3];
		for( int j = 0; j < nS; j++ ) CX[j] = lightAt( params.spectral, Lt, li, lamX[j], lamX[j] );
		// a spot: a point light's from its centre; an area light's per point (below)
		if( Lt.spot && !lightIsArea( Lt ) ){
			const float sp = lightSpot( Lt, p );
			if( sp <= 0.0f ) continue;
			C = C * sp;
			for( int j = 0; j < nS; j++ ) CX[j] = CX[j] * sp;
		}
		if( !lightIsArea( Lt ) ){
			// a directional light: irradiance pi C; a point light's fades, as on surfaces
			float3 wi = Lt.directional ? Lt.direction : Lt.position - p;
			float dist = length( wi );
			if( dist <= 1e-10f ) continue;
			wi = wi / dist;
			if( Lt.directional ) dist = INF;
			float3 tr = f3( 1 );
			if( !visible( p, wi, Lt.directional ? INF : dist * ( 1.0f - 1e-4f ), -1, tr, ps.time ) ) continue;
#ifdef MRT_LAMP_ALL
			float mt = mediaTr( params.media, p, wi, dist, ps.rng )		// once for all lanes
				* ( Lt.directional ? 1.0f : lightFade( Lt, dist ) );
			if( at.q > 0.0f ){		// mrt-203: lamp paths bring it too
				float unused;
				const float s = fogLampShare( at, p, wi, dist, Lt.directional ? p : Lt.position, -wi, phaseHG( dot( d, wi ), g ),
					lampSamplePdf( Lt, p, wi, dist ), params.lamp.lightPA[li], li, tr, ps.time, unused );
				if( s >= 0.0f ) mt *= s;
			}
#else
			const float mt = mediaTr( params.media, p, wi, dist, ps.rng )		// once for all lanes
				* ( Lt.directional ? 1.0f : lightFade( Lt, dist ) );
#endif
			direct += dimmed( mul( C, tr ), dist, lambda ) * ( PI * phaseHG( dot( d, wi ), g ) * mt );
			for( int j = 0; j < nS; j++ ) outX[j] += dimmed( mul( CX[j], tr ), dist, lamX[j] ) * ( PI * phaseHG( dot( d, wi ), g ) * mt );
			continue;
		}
		// area light: one point, MIS with the phase function and the equi-angular draw
		float u, v, pd;
		ps.sample2D( depth, PSLOT_LIGHT + li, u, v );
		const float pe = fogLampPdf( Lt, at, pd );
		float dist = 0.0f;
		LampSight see;
		see.known = false;
		const float3 tr = fogLampSample( Lt, p, d, g, u, v, last, pd, pe, ps, dist, see LAMP_ARG( at, li, false ) );
		direct += dimmed( mul( C, tr ), dist, lambda );
		for( int j = 0; j < nS; j++ ) outX[j] += dimmed( mul( CX[j], tr ), dist, lamX[j] );
	}
	// one point on the emissive surfaces
	if( params.numEmitters > 0 ){
		float u0, u1, u2, unused;
		ps.sample2D( depth, PSLOT_EMIT_A, u1, u2 );
		ps.sample2D( depth, PSLOT_EMIT_B, u0, unused );
		float3 y, ny;
		float pA;
#ifdef MRT_LAMP_ALL
		int which;
		const float3 E = sampleEmitter( params, u0, u1, u2, y, ny, pA, &which EMITTER_TIME );
#else
		const float3 E = sampleEmitter( params, u0, u1, u2, y, ny, pA EMITTER_ALONE );
#endif
		float3 wi = y - p;
		const float dist = length( wi );
		if( dist > 1e-10f ){
			wi = wi / dist;
			const float cosY = -dot( ny, wi );		// one-sided: p must be in front
			float3 tr = f3( 1 );
			if( cosY > 1e-6f && visible( p, wi, dist * ( 1.0f - 1e-4f ), -1, tr, ps.time ) ){
				const float pe = pA * dist * dist / cosY;
				const float f = phaseHG( dot( d, wi ), g );
#ifdef MRT_LAMP_ALL
				float w = last ? 1.0f : pe / ( pe + f ), unused2;
				if( at.q > 0.0f && params.emitters[which].lamps ){		// mrt-203
					const float s = fogLampShare( at, p, wi, dist, y, ny, f, pe, pA * params.lamp.emitShare, -1, tr, ps.time, unused2 );
					if( s >= 0.0f ) w = s;
				}
#else
				const float w = last ? 1.0f : pe / ( pe + f );
#endif
				const float mt = mediaTr( params.media, p, wi, dist, ps.rng );
				direct += dimmed( mul( E, tr ), dist, lambda ) * ( f * mt * w / pe );
				for( int j = 0; j < nS; j++ ) outX[j] += dimmed( mul( E, tr ), dist, lamX[j] ) * ( f * mt * w / pe );		// lambda-free, but for the glass
			}
		}
	}
	// one direction on the environment, MIS with the phase function
	if( params.env.w > 0 ){
		float u, v, pe;
		ps.sample2D( depth, PSLOT_ENV, u, v );
		float3 wi;
		const float3 Le = envSample( params.env, u, v, wi, pe );
		float3 tr = f3( 1 );
		if( pe > 0.0f && visible( p, wi, INF, -1, tr, ps.time ) ){
			const float f = phaseHG( dot( d, wi ), g );
#ifdef MRT_LAMP_ALL
			float w = last ? 1.0f : pe / ( pe + f ), unused2;
			if( at.q > 0.0f && params.lampAll.envShare > 0.0f ){		// mrt-203
				const float s = fogLampShare( at, p, wi, INF, p, wi, f, envPdf( params.env, wi ), -1.0f, -1, tr, ps.time, unused2 );
				if( s >= 0.0f ) w = s;
			}
#else
			const float w = last ? 1.0f : pe / ( pe + f );
#endif
			const float mt = mediaTr( params.media, p, wi, INF, ps.rng );
			direct += mul( Le, tr ) * ( f * mt * w / pe );
			for( int j = 0; j < nS; j++ ) outX[j] += mul( Le, tr ) * ( f * mt * w / pe );		// lambda-free
		}
	}
	return direct;
}

// mrt-207: both in a continuation callable (SBT callable 3), as a surface's direct light is (mrt-116): the shadow rays of
//  either, inlined into tracePath, made its compile long and big
// mrt-212 (path.cc fogRay, merge.h RayTree): the lamp paths' hits in the fog and the volumes within their radius of the whole ray. In the fog's
//  callable, for the ray that its lamps' own points are on: one trace, on the tree of those hits alone. The points come in any order: two
//  rounds, as mergeLook's
#ifdef MRT_LAMP_ALL
#define MRT_FOG_RAYS 1
struct FogRays {
	float before, tMax;			// the path's length up to the ray; what the ray meets
	int bounces, room;			// MergeAt's
	bool coloured;
#ifdef MRT_LAMP_SPECTRAL
	float3 T[4];				// mrt-202: the camera path's light in each of its lanes, n in all, at the wavelengths lam (mergeFogLook)
	float lam[4];
	int n, hero0;
#endif
};
struct FogLook {
	const FogRays* in;
	float3 o, d;
	int glass, round;			// glass: FogAt::in
	unsigned taken;
	unsigned long long draw;
	float3 sum;
	float top, steps;
	long long whole[3];
};
static __device__ __noinline__ float3 fogRayLook( const FogRays& in, const FogAt& at, PixelSampler& ps );
#endif
struct FogIn {
	FogAt at;
	bool scatter;		// fogInScatter at p; else fogLamps
	bool last;
	int depth, nS;
	float3 p;
	float g, lambda, lamX[3];
	PixelSampler* ps;	// tracePath's stream
#ifdef MRT_FOG_RAYS
	const FogRays* rays;	// (null: that is not asked)
#endif
};
struct FogOut { float3 c, cX[3], v, vX[3];		// v, vX: fogLamps' vol, volX
#ifdef MRT_FOG_RAYS
	float3 rays;
#endif
};
extern "C" __device__ void __continuation_callable__fog( const FogIn* in, FogOut* out ){
	float3 cX[3], vX[3];
	out->v = f3( 0 );
	for( int j = 0; j < 3; j++ ) vX[j] = f3( 0 );
#ifdef MRT_FOG_RAYS
	out->rays = in->rays ? fogRayLook( *in->rays, in->at, *in->ps ) : f3( 0 );
	if( !in->scatter && !( in->at.on && params.numLights > 0 ) ){		// (called for that alone)
		out->c = f3( 0 );
		for( int j = 0; j < in->nS; j++ ) out->cX[j] = out->vX[j] = f3( 0 );
		return;
	}
#endif
	out->c = in->scatter ? fogInScatter( in->p, in->at.d, in->g, in->depth, in->last, in->lambda, *in->ps, in->at, in->nS, in->lamX, cX )
		: fogLamps( in->at, in->g, in->depth, in->last, in->lambda, *in->ps, in->nS, in->lamX, cX, out->v, vX );
	for( int j = 0; j < in->nS; j++ ){ out->cX[j] = cX[j];  out->vX[j] = vX[j]; }
}
// p: where the light scatters, or null: the lamps' own points of the ray (vol, volX: the volumes' part of it)
static __forceinline__ __device__ float3 fogLight( const FogAt& at, const float3* p, float g, int depth, bool last, float lambda, PixelSampler& ps,
		int nS, const float* lamX, float3* outX, float3* vol = nullptr, float3* volX = nullptr
#ifdef MRT_FOG_RAYS
		, const FogRays* rays = nullptr, float3* raysOut = nullptr
#endif
		){
	for( int j = 0; j < nS; j++ ) outX[j] = f3( 0 );
	if( vol ){ *vol = f3( 0 );  for( int j = 0; j < nS; j++ ) volX[j] = f3( 0 ); }
#ifdef MRT_FOG_RAYS
	if( !p && params.numLights == 0 && !rays ) return f3( 0 );
#else
	if( !p && params.numLights == 0 ) return f3( 0 );
#endif
	FogIn in;
	in.at = at;  in.scatter = p != nullptr;  in.last = last;  in.depth = depth;  in.nS = nS;
	in.p = p ? *p : f3( 0 );  in.g = g;  in.lambda = lambda;  in.ps = &ps;
	for( int j = 0; j < 3; j++ ) in.lamX[j] = j < nS ? lamX[j] : 0.0f;
#ifdef MRT_FOG_RAYS
	in.rays = rays;
#endif
	FogOut out;
	optixContinuationCall<void, const FogIn*, FogOut*>( 3, &in, &out );
#ifdef MRT_FOG_RAYS
	if( raysOut ) *raysOut = out.rays;
#endif
	for( int j = 0; j < nS; j++ ) outX[j] = out.cX[j];
	if( vol ){ *vol = out.v;  for( int j = 0; j < nS; j++ ) volX[j] = out.vX[j]; }
	return out.c;
}

// the light a shadow ray from p toward wi keeps through the media (1 with none)
static __forceinline__ __device__ float shadowMedia( float3 p, float3 wi, float dist, PixelSampler& ps ){
	return params.media.on ? mediaTr( params.media, p, wi, dist, ps.rng ) : 1.0f;
}

// mrt-92 (path.cc camDirect, camDirectPdf): the glare raygens' camDirect. c: the lamp
//  the camera ray sees directly; pdf: the glare NEE's density for it, per steradian
//  from the ray's origin; pdfOn: camDirectPdf asked for (a traced light's c only then).
//  The stars' raygens have it too (mrt-206, path.cc camLamp): y, n, pA: c's point on the emitter,
//  its face's own normal and sampleEmitter's density for it per area (0: no emitter there, or its back)
struct GlareDirect { float3 c; float pdf; int pdfOn;
#ifdef OPT_STAR_SHARES
	float3 y, n;  float pA;
#endif
};
template<bool GLARE> struct DirectOf { typedef float3 T; };
template<> struct DirectOf<true> { typedef GlareDirect T; };
template<class D> struct IsGlareDirect { static constexpr bool v = false; };
template<> struct IsGlareDirect<GlareDirect> { static constexpr bool v = true; };
static __forceinline__ __device__ void setDirect( float3* p, float3 v ){ *p = v; }
static __forceinline__ __device__ void setDirect( GlareDirect* p, float3 v ){ p->c = v; }

#ifdef MRT_LAMP_LENS
// mrt-181 (Scene::lensLampShare): the camera ray's share of lamp i's light, met at y (unit normal ny) along w from o
static __device__ __noinline__ float lensLampShare( int i, float3 o, float3 w, float3 y, float3 ny TIME_PARAM ){
	const GpuLensLamps& T = params.lensLamps;
	LAMP_CAM_AT( C, time );
	float3 q;
	if( i < 0 || !lenslamps::lensPointOf( C, o, w, q ) ) return 1.0f;
	const GpuLensLamp& l = T.lamps[i];
	float pw;
	if( l.area > 0.0f ){
		const float3 e = y - q;
		const float cosY = fabsf( dot( ny, w ) );
		if( !( cosY > 0.0f ) ) return 1.0f;
		pw = dot( e, e ) / ( l.area * cosY );
	}
	else{
		const float m = lamp::coneSize( GpuLampTarget{ l.c, l.r }, q );
		if( !( m < 1.0f ) ) return 1.0f;		// q inside it
		pw = 1.0f / ( 2.0f * PI * m );
	}
	const float g = lenslamps::dirDensity( C, -dot( w, C.W ) ) * lamp::bentShare( C, q, w );
	return 1.0f / ( 1.0f + lenslamps::ratio( T.perPixel, (float)C.w * C.h, l.p, pw, g ) );
}
#endif

// mrt-92 (path.cc Scene::glareSelEmit): the glare NEE's share for the emitters, the
//  traced lights the rest (the host sends glareNee only without fog or volumes)
static __forceinline__ __device__ float glareSelEmit( void ){
#ifdef MRT_MESH_KEYS
	// (Scene::stillEmitters: those that move stand last, and are not for it)
	const bool e = params.numEmitters > 0 && !( params.emitters[0].sphere && params.emitters[0].b.y > 0.0f ), t = params.numTraced > 0 && params.lightSampling;
#else
	const bool e = params.numEmitters > 0, t = params.numTraced > 0 && params.lightSampling;
#endif
	return e && t ? 0.5f : e ? 1.0f : 0.0f;
}
// mrt-92 (path.cc Scene::glareLamp): a point y on the lamps the camera sees directly,
//  its radiance toward o, and pdfW its density per steradian from o
static __device__ bool glareLamp( float3 o, float lambda, float u0, float u1, float u2, float3& y, float& pdfW, float3& Le, float time ){
	const float pe = glareSelEmit();
	if( u0 < pe ){
		float3 ny;
		float pA;
		int picked;
		Le = sampleEmitter( params, u0 / pe, u1, u2, y, ny, pA, &picked );
		if( !params.emitters[picked].star || !( pA > 0.0f ) ) return false;	// Scene::starEmitter's
		const float3 wi = y - o;
		const float dist = length( wi );
		if( !( dist > 0.0f ) ) return false;
		const float cosY = -dot( ny, wi ) / dist;
		if( !( cosY > 0.0f ) ) return false;		// the emitter's front, as camDirect sees it
		pdfW = pe * pA * dist * dist / cosY;
		Le = mul( Le, beerFromEye( o, dist, lambda, time ) );		// mrt-203
		return true;
	}
	// the traced lights uniformly, in the scene's order (Scene::tracedLights)
	const int nT = params.lightSampling ? params.numTraced : 0;
	if( nT <= 0 ) return false;
	int k = (int)( ( u0 - pe ) / ( 1.0f - pe ) * nT );
	if( k > nT - 1 ) k = nT - 1;
	int li = -1;
	for( int i = 0; i < params.numLights; i++ )
		if( params.lights[i].traced && k-- == 0 ){ li = i;  break; }
	if( li < 0 ) return false;
	const GpuLight& Lt = params.lights[li];
	if( !lightEmitsToward( Lt, o ) ) return false;
	y = lightPointAt( Lt, o, u1, u2 );
	float3 wi = y - o;
	const float dist = length( wi );
	if( !( dist > 1e-10f ) ) return false;
	wi = wi / dist;
	const float pl = lightPdfToward( Lt, o, wi, dist );
	if( !( pl > 0.0f ) ) return false;
	Le = lightAt( params.spectral, Lt, li, lambda, lambda ) * ( PI / lightSolidAngle( Lt, o ) ) * lightSpotToward( Lt, o - y );
	pdfW = ( 1.0f - pe ) / nT * pl;
	Le = mul( Le, beerFromEye( o, dist, lambda, time ) );
	return true;
}
static __forceinline__ __device__ optics::GlareView glareView( void ){
	const GpuCamera& cam = params.cam;
	return { cam.glCdf, cam.glH, cam.glDens, cam.glN, cam.glA, cam.glDs };
}
// mrt-92 (path.cc Scene::glareLampSeen): the first thing a ray from o along the unit w
//  meets, if it is one of glareLamp's lamps seen from its front: its radiance toward o
//  and glareLamp's density for that point
static __device__ bool glareLampSeen( float3 o, float3 w, float lambda, float time, float3& Le, float& pdfW ){
	const Hit h = traceClosest( o, w, 0.0f, INF, -1, time );
	const float tHit = h.kind == HIT_MISS ? INF : h.t;
	// a traced light in front of the surface (tracePath's camDirect: only with light
	//  sampling; without it the light still stops the ray)
	if( params.numTraced > 0 ){
		float t;
		bool front;
		const int li = nearestTracedLight( params, o, w, 0.0f, tHit, t, front );
		if( li >= 0 ){
			if( !front || !params.lightSampling ) return false;
			const GpuLight& Lt = params.lights[li];
			Le = lightAt( params.spectral, Lt, li, lambda, lambda ) * ( PI / lightSolidAngle( Lt, o ) ) * lightSpotToward( Lt, -w );
			pdfW = ( 1.0f - glareSelEmit() ) / params.numTraced * lightPdfToward( Lt, o, w, t );
			Le = mul( Le, beerFromEye( o, t, lambda, time ) );
			return pdfW > 0.0f;
		}
	}
	if( h.kind == HIT_MISS && ( params.cam.glareNee & 2 ) ){		// the environment
		Le = envLe( params.env, w );
		pdfW = envPdf( params.env, w );
		return true;
	}
	if( h.kind == HIT_MISS || params.numEmitters <= 0 ) return false;
	const Shade sh = decodeHit( h, o, w );
	const GpuMaterial& m = params.materials[sh.surf];
	if( !m.emits || !m.starSampled ) return false;
	const float cosY = -dot( sh.n, w );		// the emitter's front, as glareLamp tests it
	if( !( cosY > 0.0f ) ) return false;
	Le = mul( m.emission, beerFromEye( o, tHit, lambda, time ) );
	pdfW = glareSelEmit() * m.emitPdfA * tHit * tHit / cosY;
	return pdfW > 0.0f;
}
// mrt-92 (mray.cc glareDirect): the veiling glare's direct light, on every sample. Two
//  techniques under the balance heuristic: GLARE_RAYS directions from the wings
//  (density g each) that find a lamp (glareLampSeen), and one point on the lamps
//  (glareLamp, pNee). Each lamp found adds F g Le / ( GLARE_RAYS g + pNee ). A scattered
//  camera ray leaves the lamps it hits directly to this
static __device__ float3 glareDirect( float3 o, float3 w0, float lambda, PixelSampler& ps ){
	const optics::GlareView G = glareView();
	auto V = []( float3 a ){ return optics::v3<float>( a.x, a.y, a.z ); };
	const optics::V3<float> w0v = V( w0 );
	const float F = params.cam.glareF, M = (float)optics::GLARE_RAYS;
	float3 sum = f3( 0 );
	// one point on the lamps
	float e0, e1, e2, unused;
	if( ps.stratify ){ ps.stratified2D( DIM_GLARE_A, 0, 1, e1, e2 );  ps.stratified2D( DIM_GLARE_B, 0, 1, e0, unused ); }
	else{ e0 = (float)ps.rng.uniformD();  e1 = (float)ps.rng.uniformD();  e2 = (float)ps.rng.uniformD(); }
	float3 y, Le;
	float pNee;
	if( glareLamp( o, lambda, e0, e1, e2, y, pNee, Le, ps.time ) && pNee > 0.0f ){
		float3 wi = y - o;
		const float dist = length( wi );
		wi = wi / dist;
		const float g = optics::glarePdf<float>( G, optics::glareHav<float>( w0v, V( wi ) ) );
		// nothing in between (Scene::occluded), as starNee tests it
		if( g > 0.0f && traceClosest( o, wi, 0.0f, dist * ( 1.0f - 1e-4f ), -1, ps.time ).kind == HIT_MISS
				&& !( params.numTraced > 0 && tracedLightBlocks( o, wi, dist * ( 1.0f - 1e-4f ) ) ) )
			sum = sum + Le * ( F * g / ( M * g + pNee ) );
	}
	// ... and one of the environment, a sun in it above all (as mray.cc)
	if( params.cam.glareNee & 2 ){
		float u, v;
		if( ps.stratify ) ps.stratified2D( DIM_GLARE_SKY, 0, 1, u, v );
		else{ u = (float)ps.rng.uniformD();  v = (float)ps.rng.uniformD(); }
		float3 wi;
		Le = envSample( params.env, u, v, wi, pNee );
		const float g = pNee > 0.0f ? optics::glarePdf<float>( G, optics::glareHav<float>( w0v, V( wi ) ) ) : 0.0f;
		if( g > 0.0f && traceClosest( o, wi, 0.0f, INF, -1, ps.time ).kind == HIT_MISS && !( params.numTraced > 0 && tracedLightBlocks( o, wi, INF ) ) )
			sum = sum + Le * ( F * g / ( M * g + pNee ) );
	}
	// the lamp rays
	for( int j = 0; j < optics::GLARE_RAYS; j++ ){
#ifdef MRT_CAMERA_AIM
		float u, v;
		if( ps.stratify && params.camAim.sum ) ps.stratified2D( DIM_GLARE_RAYS, j, optics::GLARE_RAYS, u, v );
		else{ u = (float)ps.rng.uniformD();  v = (float)ps.rng.uniformD(); }
#else
		const float u = (float)ps.rng.uniformD(), v = (float)ps.rng.uniformD();
#endif
		float g;
		const optics::V3<float> w = optics::glareScatter<float>( G, w0v, u, v, g );
		if( !( g > 0.0f ) ) continue;
		float pW;
		if( glareLampSeen( o, f3( w.x, w.y, w.z ), lambda, ps.time, Le, pW ) )
			sum = sum + Le * ( F * g / ( M * g + pW ) );
	}
	return sum;
}

#include "shared/mnee.h"
// mrt-209 (noise_samples.h): what one of the pixel's samples of this pass counts
static __forceinline__ __device__ float passShare( unsigned long long pixel ){
	return params.noise.count ? 1.0f / params.noise.count[pixel] : 1.0f;
}
// mrt-203 (Scene::disperse): the wavelength of an RGB path at its first dispersive glass: the pass's, else by its own draw u. colour: its
//  weight; wavelengthColour: the same again, from the wavelength
static __forceinline__ __device__ float disperse( float u, float3& colour ){
#ifdef MRT_PARAMS_ALL	// (LaunchParams::merge is there only with lamp paths)
	if( params.merge.passLambda > 0.0f ){ colour = params.merge.passColour;  return params.merge.passLambda; }
#endif
	return sampleWavelength( params.lambdaW, params.lambdaCdf, u, colour );
}
static __forceinline__ __device__ float3 wavelengthColour( float lambda ){
#ifdef MRT_PARAMS_ALL
	if( lambda == params.merge.passLambda ) return params.merge.passColour;
#endif
	const int i = min( max( (int)( lambda - LAMBDA_MIN_NM ), 0 ), LAMBDA_BINS - 1 );
	const float3 w = f3( params.lambdaW[3 * i], params.lambdaW[3 * i + 1], params.lambdaW[3 * i + 2] );
	const float s = w.x + w.y + w.z;
	return s > 0.0f ? w * ( 3.0f / s ) : f3( 1 );
}
#include "image_body.cuh"	// mrt-203: the lamp images' ways past a body
#include "mnee.cuh"		// mrt-100: traced caustics (__continuation_callable__mnee)
#ifdef MRT_MESH_JOIN
#include "mesh_join.cuh"	// mrt-182: lamps seen through glass alone (mrt-199: their own raygen, __raygen__images)
#ifdef MRT_LAMP_ALL
#define MRT_NEAR 1			// mrt-212: the camera's first point joined to places that lamp paths lit
#ifndef MRT_LAMP_SPECTRAL
#define MRT_SECOND 1			// the second look (merge.h); with GpuMerge::second
#endif
#include "shared/near_join.h"
#include "shared/eye_fog.h"
#ifdef MRT_LAMP_SPECTRAL
#define LAMP_NO_NEAR_DYE( fl ) ( !( fl ) )		// mrt-202: not at a dye: a place does not hold the light it takes in (path.cc)
#else
#define LAMP_NO_NEAR_DYE( fl ) true
#endif
#include "shared/merge_grid.h"	// mrt-193: lamp paths merged with the camera's (merge_here.cuh, mergeKeep)
#endif
#endif

// volumeGlow, with Beer's law where o stands in the glass `in` (Scene::volumeGlow), at the wavelength lc
//  by: volumeGlow's: each lane's own, with that law at each (GpuGlowLanes::ext)
static __device__ float3 glowSeen( float3 o, float3 d, float tMax, bool proxied, PixelSampler& ps, int in, float lc, const GpuGlowLanes* by = nullptr ){
	return volumeGlow( params.media, o, d, tMax, proxied, ps.rng, in >= 0 && !by ? beerExt( in, lc ) : f3( 0 ), by, &params.spectral );
}
// mrt-201 (Scene::glowHued): does gas here glow by a spectrum of its own? Never in a program of all the lamp paths but the spectral
//  one, which alone runs in a spectral scene (gpu_host.cc lampSpec): the others stay as small as they are
static __forceinline__ __device__ bool glowHued(){
#if !defined( MRT_LAMP_ALL ) || defined( MRT_LAMP_SPECTRAL )
	return params.media.hued;
#else
	return false;
#endif
}
static __forceinline__ __device__ float glowExt( int in, float lc ){ return in >= 0 ? beerExt( in, lc ).x : 0.0f; }		// (grey at one wavelength)

// path.cc nearTo: q with that join in it. k: from() over what the way between lets by (0: no such join), dens: Surface::dens toward the light
#ifdef MRT_NEAR
#define LAMP_NEAR_TO( q, k, dens ) ( ( k ) > 0.0f ? nearjoin::shared( ( q ), ( k ), ( dens ) ) : ( q ) )
#else
#define LAMP_NEAR_TO( q, k, dens ) ( q )
#endif
// mrt-167, `aim_at_glow` (path.cc; shared/glow_grid.h). Out of line and in a callable of its own
//  (SBT callable 2), so that tracePath stays small where nothing is aimed at.
// The density per solid angle of the direction d from x among the rays aimed at the gas
static __device__ __noinline__ float glowPdf( float3 x, float3 d ){
	const float a[3] = { x.x, x.y, x.z }, b[3] = { d.x, d.y, d.z };
	return glow::pdf( params.media.grids, params.media.numGrids, a, b );
}
// path.cc glowAim: a direction from x at it
static __device__ __noinline__ bool glowAim( float3 x, int depth, PixelSampler& ps, float3& wi ){
	float uy, uz, ux, pick, unused, y[3];
	ps.sample2D( depth, PSLOT_GLOW, uy, uz );
	ps.sample2D( depth, PSLOT_EMIT_B, unused, ux );
	ps.sample2D( depth, PSLOT_FOG, unused, pick );
	const float a[3] = { x.x, x.y, x.z };
	glow::draw( params.media.grids, params.media.numGrids, a, pick, uy, uz, ux, y );
	wi = f3( y[0], y[1], y[2] ) - x;
	const float dist = length( wi );
	if( !( dist > 0.0f ) ) return false;
	wi = wi / dist;
	return true;
}
// Scene::glowToward: all the glow from r.p along r.wi, to the first surface or lamp, and on
//  through thin-walled sheets
//  (first: times this, up to a sheet that lamp paths end at, or past r.room of the others: mrt-211)
//  by: mrt-201: r.f x the light, by wavelength (the lanes' w hold r.f's parts); else the light alone
static __device__ float3 glowToward( const GpuGlowRay& r, PixelSampler& ps LAMP_ARG( float first ), const GpuGlowLanes* by ){
	const GpuMedia& M = params.media;
	GpuGlowLanes left;		// (what is left of them past the sheets)
	left.n = 0;
	if( by ) left = *by;
	float3 G = f3( 0 ), tr = f3( 1 ), o = r.o;
	float gone = 0.0f;		// mrt-211 (path.cc): up to the last sheet, as tracePath's tShell
	int skip = r.skip;
	for( int k = 0; k < 32; k++ ){
		const Hit h = traceClosest( o, r.wi, 0.0f, INF, skip, ps.time );
		const float tHit = h.kind == HIT_MISS ? INF : h.t;
		float tl = tHit, t;
		for( int i = 0; i < params.numStops; i++ ){
			const GpuLight& Lt = params.lights[i];
			if( !Lt.traced && lightHitBy( Lt, r.p, r.wi, t ) && t > gone && t - gone < tl && lightEmitsToward( Lt, r.p ) ) tl = t - gone;
		}
		bool front;
		if( params.numTraced > 0 && nearestTracedLight( params, o, r.wi, 0.0f, tl, t, front ) >= 0 ) tl = t;
		const float3 g = glowSeen( o, r.wi, tl, false, ps, r.in, r.lc, by ? &left : nullptr );
#ifdef MRT_LAMP_ALL
		G += ( by ? g : mul( tr, g ) ) * first;
#else
		G += by ? g : mul( tr, g );
#endif
		if( h.kind == HIT_MISS || h.kind == HIT_CURVE || tl < tHit ) break;
		const Shade s = decodeHit( h, o, r.wi );
		const GpuMaterial& m = params.materials[s.surf];
		if( m.kind != MAT_SHEET ) break;
#ifdef MRT_LAMP_ALL
		if( k >= r.room || !( params.lamp.on && ( params.lamp.surf[s.surf].bits & LAMP_PANE ) ) ) first = 1.0f;		// (no lamp path from past it)
#endif
		const float3 Rs = shellReflectance( m, s.p, ps.time, fabsf( dot( r.wi, params.reliefPanes ? sheetNormal( h, o, r.wi ) : s.n ) ) );
		const float past = mediaTr( M, o, r.wi, tHit, ps.rng );
		tr = mul( tr, f3( 1 ) - Rs ) * past;
		if( r.in >= 0 ) tr = mul( tr, beerOver( r.in, tHit, r.lc ) );		// mrt-203
		for( int j = 0; j < left.n; j++ ) left.w[j] = left.w[j] * ( ( 1.0f - specReflectance( params.spectral, Rs, left.lam[j] ) ) * past * expf( -left.ext[j] * tHit ) );
		if( max3( tr ) <= 0.0f ) break;
		o = leave( s.p, s.gn, r.wi, s.off );
		gone += tHit;
		skip = -1;
	}
	return G;
}
// path.cc sendGlow: r's light added to L, or mostly nothing where it can bring next to nothing
//  beside L
//  by: a path's lanes, r.f's parts (GpuGlowLanes; null: RGB light, r.f)
static __device__ __noinline__ void sendGlow( const GpuGlowRay* r, PixelSampler* ps, float3* L, const GpuGlowLanes* by ){
	const float q = glow::keep( r->est, mean3( *L ) );
	if( q < 1.0f && ps->rng.uniform() >= q ) return;
	const float pA = glowPdf( r->p, r->wi );
#ifdef MRT_LAMP_ALL
	if( pA > 0.0f && r->s > 0.0f ){		// mrt-203: lamp paths bring it too, until a sheet they end at
		const float alone = pA + r->pdfB;
		const float3 G = glowToward( *r, *ps, fminf_( 1e18f, r->s ) / ( 1.0f + fminf_( 1e18f, r->s ) * pA + r->r ) * alone, by );
		addRadiance( *L, ( by ? G : mul( r->f, G ) ) / ( q * alone ), r->depth );
		return;
	}
#endif
	if( pA > 0.0f ){
		const float3 G = glowToward( *r, *ps LAMP_ARG( 1.0f ), by );
		addRadiance( *L, ( by ? G : mul( r->f, G ) ) / ( q * ( pA + r->pdfB ) ), r->depth );
	}
}
// r waits at `at`
static __forceinline__ __device__ void waitGlow( GpuGlowRay* at, const GpuGlowRay& r ){
	*at = r;
	const float x[3] = { r.p.x, r.p.y, r.p.z };
	at->est = mean3( r.f ) * glow::reach( params.media.grids, params.media.numGrids, x );
}
// the one that waited at `at` goes, if it is asked (old), then r in its place, if there is one and it is asked (now). Both in ONE call, and the rays
//  at one place in it: every call that tracePath makes, and every ray, costs OptiX the path's whole state (topics/verdigray-motion-program-size)
//  by: r's (sendGlow); where there are any, none waits
enum { GLOW_OLD = 1, GLOW_NOW = 2 };
extern "C" __device__ void __continuation_callable__glow( GpuGlowRay* at, const GpuGlowRay* r, int which, PixelSampler* ps, float3* L, const GpuGlowLanes* by ){
#pragma unroll 1
	for( int k = GLOW_OLD; k <= GLOW_NOW; k++ ){
		if( k == GLOW_NOW && r ) waitGlow( at, *r );
		if( which & k ) sendGlow( at, ps, L, glowHued() && k == GLOW_NOW ? by : nullptr );
	}
}
static __forceinline__ __device__ void glowCall( GpuGlowRay* at, const GpuGlowRay* r, int which, PixelSampler& ps, float3& L, const GpuGlowLanes* by = nullptr ){
	float3 c = L;		// (L itself stays in registers)
	optixContinuationCall<void, GpuGlowRay*, const GpuGlowRay*, int, PixelSampler*, float3*, const GpuGlowLanes*>( 2, at, r, which, &ps, &c, by );
	L = c;
}
static __forceinline__ __device__ GpuGlowRay* glowRays(){
	const uint3 at = optixGetLaunchIndex();
	return params.media.glowRays + (size_t)GLOW_WAIT * ( (size_t)at.y * params.cam.numX + at.x );
}
// path.cc aimGlow: r waits, the num-th of its path, and the oldest goes where too many do; now: r goes at once
static __device__ __noinline__ float3 aimGlow( const GpuGlowRay& r, bool now, int& num, PixelSampler& ps, float3 L, const GpuGlowLanes* by = nullptr ){
	GpuGlowRay* const at = glowRays() + num % GLOW_WAIT;
	const int which = ( num >= GLOW_WAIT ? GLOW_OLD : 0 ) | ( now ? GLOW_NOW : 0 );
	if( which ) glowCall( at, &r, which, ps, L, by );
	else waitGlow( at, r );
	if( !now ) num++;
	return L;
}
// the waiting ones, at the path's end
static __device__ __noinline__ float3 endGlow( int num, PixelSampler& ps, float3 L ){
	GpuGlowRay* const all = glowRays();
	for( int i = max( 0, num - (int)GLOW_WAIT ); i < num; i++ ) glowCall( all + i % GLOW_WAIT, nullptr, GLOW_OLD, ps, L );
	return L;
}

// has the last bounce a density to weigh a light it meets with? mrt-184: a rough mirror's too, where
//  it took light samples (MRT_GLOSS_LIGHTS, Bsdf::mirrorF); mrt-212: and rough glass's, which takes them in every program
//  (frostLights); every other specular bounce has pdfPrev 0
#define MRT_WEIGHED ( !specular || pdfPrev > 0.0f )
#ifdef MRT_GLOSS_LIGHTS
#ifdef MRT_RUN_SWITCHES
#define MRT_ROUGH_ON params.lampAll.rough
#else
#define MRT_ROUGH_ON true
#endif
// the light samples a vertex took of an area light (path.cc lampSamples)
enum { ROUGH_LIGHT_SAMPLES = 32 };		// path.cc's
static __forceinline__ __device__ int lampSamples( const GpuLight& Lt, bool first, bool rough ){
	const int n = first ? Lt.grid * Lt.grid : 1;
	return rough ? max( (int)nextPow2( (uint32_t)n ), (int)ROUGH_LIGHT_SAMPLES ) : n;
}
#endif
// the cosine that says whether a lamp path comes that way: a sheet is lit from both sides, there none refuses (path.cc cosTo)
//  (and at a hair: strand.h)
static __forceinline__ __device__ float cosTo( const Bsdf& bs, float3 wi, float3 n ){ const float c = dot( n, wi );  if( bs.kind == MAT_HAIR ) return 1.0f;  return bs.look.kind == surf::SHEET ? fabsf( c ) : c; }
struct DirectIn {
	bool last;		// a bounce limit ends the path here: the light samples take full weight
	const Bsdf* bs;		// tracePath's, built in place
	PixelSampler* ps;	// its stream: the light samples and the media's tracking draw from it
	const GpuFluor* fl;	// the dye, or null
	float3 p, gn, ns, kfl;
	float off;		// Shade::off
	float dShare, lambda, lamS, flRatio;
	float src, srcX[3];		// mrt-185: the weight of lamS's draw (path.cc srcK)
	int depth, rdepth, skip, nS;
	bool x1;		// mrt-193: the path's first surface that is no sharp glass or mirror share: the light's shadow_samples (path.cc prevX1)
	bool laneSurf;
	bool glowWhole;		// mrt-167 (path.cc): the bounce carries the whole albedo
	bool dyeWalks;		// mrt-202: a dye's light too has only what a walk leaves the surface, dShare, as path.cc evalFl has it (LOOK_WIDE: `--lamp-lanes`)
	float lamX[3], lamSX[3], flRatioX[3];		// the secondaries' (nS of them)
	float3 kflX[3];
	const SurfColours* colX;	// tracePath's
	int in;		// mrt-203, Beer: the glass p stands in (-1: none)
#ifdef MRT_LAMP_ALL
	float lampHere;		// mrt-180 (path.cc): the light samples share with lamp paths: lampQ here; 0: no
	float mirrorHere;	// mrt-207: ... and those of a rough mirror share: roughQ
	float3 lampG;
	int lampSurf;		// whose Surface::dens; -1: matt
	int lampBelow;		// mrt-212 (path.cc collects): over 0: the ways of a lower class are collected here, and the lamp straight onto here is no lamp path's
	float nearK;		// mrt-212 (path.cc nearTo): over 0: the path's first point was joined to places here, and this is not matt
	float nearRoughK;	// ... (nearRoughTo) to places of rough mirror shares here
#endif
#ifdef MRT_IMAGE_BODIES
	const PtsFrom* pts;	// the lamp images' points share what is met from here by a narrow lobe; null: they do not
#endif
};
// glow*: mrt-167, a direction at the glowing gas, each lane's f cos and the bounce's density there (only with
//  GpuMedia::numGrids; glowPdfB < 0: none)
//  glowDye, glowDyeX: of a dye inside glass (DirectIn::in) or lit by gas with a spectrum (glowHued), whose light is that at lamS: not in glowF then (mrt-203)
struct DirectOut { float3 direct, directX[3], glowWi, glowF, glowFX[3], glowDye, glowDyeX[3];  float glowPdfB;
#ifdef MRT_LAMP_ALL
	float glowS, glowR;		// mrt-203: GpuGlowRay::s, r
#endif
};
// rough glass (surface.h RoughGlass) of material m at `at`, about n, seen along `to`, outside: from its outside, with the film on it
struct FrostLook {
	SurfGlass x;
	thinfilm::Film film;
	LwFilm look;		// (points at film and Minv: no copies)
	float Minv[9];		// (the launch parameters' is in memory of its own kind)
	__device__ FrostLook( const GpuMaterial& m, float3 at, float time, float3 n, float3 to, float ior, bool outside, bool filmed = true ){
		filmed = filmed && m.film;
		if( filmed ) film = filmAt( m, at, time, outside ? 1.0f : ior, f3( outside ? ior : 1.0f ), f3( 0 ) );
		look.f = &film;
		if( filmed && frostBands( m ) ){
			for( int i = 0; i < 9; i++ ) Minv[i] = params.spectral.Minv[i];
			look.bands = Minv;
		}
		x.init( toLw( dot( to, n ) < 0.0f ? -n : n ), toLw( to ), ggx::blurAlpha( m.glass.blur, ior ), outside ? 1.0f / ior : ior, filmed ? &look : nullptr );
	}
	FrostLook( const FrostLook& ) = delete;
};
// ... (`--blur-facets off`) lit from wi, either side: f cos and p, the density of a way there, per steradian, both over the chance of the way,
//  Fresnel's or a film's. R: the reflectance
static __forceinline__ __device__ float frostOne( const FrostLook& k, const GpuMaterial& m, float3 at, float time, float3 wi, float ior, bool outside,
		float& p, float& chance, bool& mirrored, float3& R ){
	float cosM;
	const float f = k.x.one( toLw( wi ), p, mirrored, cosM );
	float F = k.x.fresnel( cosM );
	R = f3( F );
	if( m.film && F < 1.0f ){
		R = coatR( m, at, time, outside, ior, cosM );
		F = coatChance( R );
	}
	chance = mirrored ? F : 1.0f - F;
	return f;
}
// ... a ray along d meets it: u, v, c its first facet and the way from there (glass.h glassFirstFacet), then the others until it leaves. False: it is lost,
//  or on the wrong side of the true face g. took: what the later facets took of the light, a film's with a colour; facets: how many
static __device__ __noinline__ bool frostOn( const GpuMaterial& m, float3 at, float time, float3 d, float3 n, float3 g, float ior, float u, float v, float c, bool filmed,
		float3& wi, bool& reflected, float3& took, int& facets ){
	if( !glassFirstFacet( d, n, g, ior, m.glass.blur, u, v, c, wi, reflected ) ) return false;
	if( !frostFacets( m ) ){
		const float w = ggx::roughWeight( d, wi, dot( d, n ) < 0.0f ? n : -n, ggx::blurAlpha( m.glass.blur, ior ), !reflected );
		took = f3( w );
		facets = 1;
		return w > 0.0f && ( !blendedOver( n, g ) || lamp::glassWay( reflected, dot( d, g ), dot( wi, g ) ) );
	}
	const FrostLook k( m, at, time, n, -d, ior, dot( d, g ) < 0.0f, filmed );
	lw::V3<float> way = toLw( wi ), w;
	if( !k.x.onward( way, reflected, w, facets ) ) return false;
	wi = fromLw( way );
	took = fromLw( w );
	return !blendedOver( n, g ) || lamp::glassWay( reflected, dot( d, g ), dot( wi, g ) );
}
// ... where a path goes on from it toward wi (RoughGlass::way; off: without the index, ggx::roughWay), and the density of that way with Fresnel's
//  chance (off: 0 where the facet between them does not do what the path did, reflected or not)
static __device__ __noinline__ float frostWay( const GpuMaterial& m, float3 at, float time, float3 n, float3 to, float3 wi, float ior, bool outside ){
	if( !frostFacets( m ) )
		return ggx::roughWay( to, wi, dot( wi, n ) < 0.0f ? -n : n, ggx::blurAlpha( m.glass.blur, ior ) );
	return FrostLook( m, at, time, n, to, ior, outside ).x.way( toLw( wi ) ); }
static __device__ __noinline__ float frostPdf( const GpuMaterial& m, float3 at, float time, float3 n, float3 to, float3 wi, float ior, bool outside, bool reflected ){
	const FrostLook k( m, at, time, n, to, ior, outside );
	if( !frostFacets( m ) ){
		float p, chance;
		bool mirrored;
		float3 R;
		frostOne( k, m, at, time, wi, ior, outside, p, chance, mirrored, R );
		return mirrored == reflected ? p * chance : 0.0f;
	}
	return k.x.pdf( toLw( wi ) );
}
#ifdef MRT_LAMP_ALL
// mrt-203 (lamp_learn.h), LampAims::toward: by the learned places of what leaves from a point; a * b: its density without them. No ray, and
//  one copy a program. Two factors, multiplied in here: a product made before the caller asks aimsOn would round the lists' way anew (-use_fast_math)
static __device__ __noinline__ float lampTowardAims( float3 y, float3 w, float a, float b ){
	const int n = params.lampAll.numAims[2];
	const float g = params.lampAll.aimed[2];
	float in = 0.0f;
	const float f = n > 0 ? lamp::towardAims( params.lampAll.aims[2], n, y, w, in ) : 0.0f;
	return g * f * ( 0.5f * INV_PI ) + ( 1.0f - g * ( 1.0f - in ) ) * ( a * b );
}
// ... and of one from the point or spot li
static __device__ __noinline__ float lampTowardAimsSpot( float3 y, float3 w, int li ){
	return lampTowardAims( y, w, lamp::pointPdf( dot( w, params.lights[li].spotDir ), params.lights[li].spotCosOuter ), 1.0f );
}
// LampTracer::pdfW: a lamp path's density of the unit direction w from y (cosL: at the lamp)
static __forceinline__ __device__ float lampPdfW( float3 y, float3 w, float cosL ){
	if( params.lampAll.aimsOn[2] ) return lampTowardAims( y, w, cosL, INV_PI );
	const float g = params.lampAll.aimShare;
	return lamp::aimedPdf( params.lamp.targets, params.lamp.numTargets, params.lampAll.balls, g, y, w, cosL * INV_PI );
}
// mrt-203 (lamp_learn.h), LampAims::across: the sky's paths' learned places or (1) the suns'. No ray, and one copy a program
static __device__ __noinline__ float lampAcrossAims( float3 p, float3 w, int sun ){
	const int n = params.lampAll.numAims[sun];
	const float R = params.lampAll.envR, g = params.lampAll.aimed[sun], f = n > 0 ? lamp::acrossAims( params.lampAll.aims[sun], 0, n, p, w ) : 0.0f;
	return ( g * f + ( 1.0f - g ) / ( R * R ) ) * INV_PI;
}
// mrt-203 (lamp_learn.h): a learned place for a path that leaves from the point y: its ball c, r; false: none this time, or y is in it (LampTracer::start)
static __device__ __noinline__ bool lampNearPlace( float3 y, float u, float v, float3& c, float& r, float& p ){
	if( !( u < params.lampAll.aimed[2] ) || params.lampAll.numAims[2] < 1 ) return false;
	const GpuLampAim* at = params.lampAll.aims[2];
	const int k = lamp::pickAim( at, v );
	lamp::Target<float3, float> to = {};
	to.c = c = at[k].c;  to.r = r = at[k].r;  p = at[k].p;
	return !lamp::ballHolds( to, y );
}
// ... and the direction to it, evenly over the cone that holds it
static __device__ __noinline__ float3 lampNearToward( float3 y, float3 c, float r, float ua, float ph ){
	lamp::Target<float3, float> to = {};
	to.c = c;  to.r = r;
	return normalize( lamp::aim( to, y, ua, sinf( ph ), cosf( ph ) ) );
}
// ... and that ball's part of the density. A path drawn at a ball has at least this, also where rounding puts it a hair outside: past a small ball
//  the density falls to a millionth, and the path would bring a million times its light
static __device__ __noinline__ float lampNearLeast( float3 y, float3 c, float r, float p ){
	const float3 a = c - y;
	const float s2 = r * r / dot( a, a );
	return params.lampAll.aimed[2] * p * ( 1.0f + sqrtf( fmaxf( 0.0f, 1.0f - s2 ) ) ) / s2 * ( 0.5f * INV_PI );
}
static __forceinline__ __device__ float lampAcross( float3 p, float3 w ){
	if( params.lampAll.aimsOn[0] ) return lampAcrossAims( p, w, 0 );
	return lamp::acrossPdf( params.lamp.targets, params.lamp.numTargets, params.lampAll.aimShare, params.lampAll.envC, params.lampAll.envR, p, w );
}
// mrt-203: a sun's paths have targets of their own
static __forceinline__ __device__ float lampAcrossSun( float3 p, float3 w ){
	if( params.lampAll.aimsOn[1] ) return lampAcrossAims( p, w, 1 );
	return lamp::acrossPdf( params.lamp.targets + params.lamp.numTargets, params.lampAll.numSun, params.lampAll.sunAim, params.lampAll.envC, params.lampAll.envR, p, w );
}
// ... from light li (-1: a surface): a spot's paths leave over its cone (mrt-203), a point's without a size too; a sun's come
//  along lines (y: any point of the line)
static __device__ __noinline__ float lampPdfSpot( float3 y, float3 w, int li ){
	const float g = params.lampAll.aimShare;
	const GpuLight& Lt = params.lights[li];
	if( Lt.directional ) return lampAcrossSun( y, w );
	if( params.lampAll.aimsOn[2] ) return lampTowardAimsSpot( y, w, li );
	return lamp::aimedPdf( params.lamp.targets, params.lamp.numTargets, params.lampAll.balls, g, y, w, lamp::pointPdf( dot( w, Lt.spotDir ), Lt.spotCosOuter ) );
}
// mrt-203: is it a light without a size, a sun or a point, that no bounce meets (lamp.h pointPdf)?
static __forceinline__ __device__ bool lampBare( int li ){ return li >= 0 && !lightIsArea( params.lights[li] ); }
static __forceinline__ __device__ float lampPdfFrom( float3 y, float3 w, float cosL, int li ){
	return li >= 0 && ( params.lights[li].spot || lampBare( li ) ) ? lampPdfSpot( y, w, li ) : lampPdfW( y, w, cosL );
}
// Scene::lampTr (mrt-203): what the fog lets by, for the weights: never 0
static __device__ __noinline__ float lampFogTr( float3 o, float3 d, float t ){ return fmaxf_( 1e-30f, fogTr( params.media, o, d, t ) ); }
static __forceinline__ __device__ float lampTr( float3 o, float3 d, float t ){ return params.media.fog ? lampFogTr( o, d, t ) : 1.0f; }
#ifdef MRT_NEAR
// mrt-212 (path.cc, shared/near_join.h). Scene::nearAt; merge::Store::nearChance; and q with the join in it, at a point p of the fog of phase f
static __device__ __noinline__ float nearAt( float3 x1, float3 x2, float cosFace ){
	const float3 w = x2 - x1;
	const float d2 = dot( w, w ), dist = sqrtf( d2 );
	return d2 > 0.0f ? cosFace / d2 * lampTr( x1, w / dist, dist ) : 0.0f;
}
// (read one by one: the fog's is in the launch parameters, a volume's in the card's memory; as in lampMedium)
static __forceinline__ __device__ float mediumG( int med ){
	float g = params.media.fogG;
	if( med >= 0 ) g = params.media.volumes[med].g;
	return g;
}
// mrt-212 (Scene::eyeFogGain, shared/eye_fog.h). eye: the camera's at the path's time
static __device__ __noinline__ float eyeFogGain( float3 eye, float3 x, float3 d ){
	return params.lampAll.eyeFog > 0.0f ? eyefog::gain( x - eye, d, params.lampAll.eyeFog, params.media.fogDensity ) : 0.0f; }
static __forceinline__ __device__ float nearChance( float seen ){ return params.places.K[0] > 0.0f || params.places.K[1] > 0.0f ? nearjoin::chance( seen, params.places.ask ) : 0.0f; }
static __forceinline__ __device__ float nearFog( float q, float near, float3 x1, float3 p, float f ){
	return near > 0.0f ? nearjoin::shared( q, near, nearAt( x1, p, PI * f ) ) : q;
}
// (scene.h inTinted)
static __device__ __noinline__ bool inTinted( GlassIn in ){
	for( int k = 0; k < GLASS_IN_MOST && in; k++ ){
		const float3 e = beerExt( glassTop( in, params.media.beerBits ), 0.0f );
		if( e.x != 0.0f || e.y != 0.0f || e.z != 0.0f ) return true;
#ifdef MRT_LAMP_SPECTRAL
		if( params.spectral.on && params.spectral.mat[glassTop( in, params.media.beerBits )].absorb >= 0 ) return true;		// (`absorption`)
#endif
		in >>= params.media.beerBits;
	}
	return false;
}
#endif
// LampTracer::paths
static __forceinline__ __device__ float lampPaths(){ return (float)params.lamp.cam.w * params.lamp.cam.h * params.lampAll.each; }
// LampTracer::weightEnv (mrt-202): the ratio for a path from the environment map that comes to p from the
//  direction w, of density pe on the map
static __device__ __noinline__ float lampEnvRatio( float3 p, float3 w, float pe, float seen ){
	return lamp::ratio( lampPaths(), params.lampAll.envShare * pe, lampAcross( p, w ), 1.0f, seen );
}

// mrt-211 (Scene::shadowThrough's count): how many thin-walled sheets a shadow ray from o along d, up to tmax, has passed, which let
//  tr through; -1: lamp paths end at one of them (no LAMP_PANE), or it is a pile. (With none, tr is an exact 1: no ray)
enum { LAMP_PANES = lamp::PANES };
static __device__ __noinline__ int panesOn( float3 o, float3 d, float tmax, float time, float3 tr, int skip = -1 ){
	if( !params.thinShells || ( tr.x == 1.0f && tr.y == 1.0f && tr.z == 1.0f ) ) return 0;
	for( int n = 0; n <= LAMP_PANES; n++ ){
		const Hit h = traceClosest( o, d, 0.0f, tmax, skip, time );		// (skip: the hair segment o is on)
		if( h.kind == HIT_MISS ) return n;
		if( h.kind != HIT_TRIANGLE && h.kind != HIT_SPHERE ) return -1;
		const Shade s = decodeHit( h, o, d );
		if( !( params.lamp.surf[s.surf].bits & LAMP_PANE ) ) return -1;
		o = leave( s.p, s.gn, d, s.off );
		tmax -= h.t;
		if( !( tmax > 0.0f ) ) return n + 1;
	}
	return -1;
}

// mrt-203, lamp paths in fog and volumes (path.cc). Scene::fogLampOver: fog_lamp.h over for light li at o + t d, by the
//  ray's whole way through the fog and the volumes. med: the medium there (a volume's skipped points count as 1 in every
//  maker's weight, for a path from the lamp has others)
static __device__ __noinline__ float fogLampOver( int li, float3 o, float3 d, float t, int med ){
	const GpuMedia& M = params.media;
	if( li < 0 || !fogLampOn( params.lights[li] ) ) return 0.0f;
	FogAt at;
	lampLine( o, d, INF, at );
	if( !at.on || ( med < 0 && !( at.f0 <= at.f1 ) ) ) return 0.0f;
	const float pd = med >= 0 ? volSigmaT( M.volumes[med], o + d * t ) * fogTr( M, o, d, t ) : foglamp::fogDensity( M.fogDensity, at.f0, t );
	return foglamp::over( fogLampRange( params.lights[li], at ), pd, t );
}
// Scene::fogLampShare: a light sample's weight at the fog point p over its density's part, s / ( 1 + s + s over + r ); under 0:
//  no lamp path brings its light. li: the light y is on (-1: a surface; pA under 0: the environment)
static __device__ __noinline__ float fogLampShare( const FogAt& at, float3 p, float3 wi, float dist, float3 y, float3 ny,
		float f, float pl, float pA, int li, float3 tr, float time, float& over ){
	over = 0.0f;
	if( li >= 0 ) lightLeaves( params.lights[li], p, wi, y, ny );		// mrt-206
	const float cosL = pA < 0.0f ? 1.0f : -dot( ny, wi );
	if( !( at.q > 0.0f && pA != 0.0f && cosL > 0.0f ) ) return -1.0f;
	if( !lampBare( li ) ) for( int i = 0; i < params.numStops; i++ ){		// (lamp paths end at a `geometry off` light, as a bounce does; path.cc)
		float tl;
		const GpuLight& Lt = params.lights[i];
		if( i != li && !Lt.traced && lightHitBy( Lt, p, wi, tl ) && tl < dist && lightEmitsToward( Lt, p ) ) return -1.0f;
	}
	const int panes = panesOn( p, wi, dist * ( 1.0f - 1e-4f ), time, tr );
	if( panes < 0 || panes > at.room ) return -1.0f;		// (mrt-211)
	// (kept in a float's range: over is at most 1e15)
	const float s = fminf_( 1e18f, lamp::sampledRatio( pl, 1.0f, lamp::fogDens( f, lampTr( p, wi, dist ) ) ) );
	if( at.on ) over = fogLampOver( li, at.from, at.d, at.before + at.t, at.med );
#ifdef MRT_NEAR
	const float q = nearFog( at.q, at.near, at.from, p, f );		// mrt-212
#else
	const float q = at.q;
#endif
	const float r = pA < 0.0f ? lampEnvRatio( p, wi, pl, q ) : lamp::ratio( lampPaths(), pA, lampPdfFrom( y, -wi, cosL, li ), cosL, q );
	if( lampBare( li ) ) return lamp::sampleShare( s, r );		// (no bounce meets it, no equi-angular draw is made for it)
	return s / ( 1.0f + s * ( 1.0f + over ) + r );
}
// mrt-203, lamp paths from the glowing gas (LampTracer::gasPdf, gasLine; Scene::gasRatio)
static __device__ __noinline__ float lampGasPdf( float3 y, float3 w ){
	if( params.lampAll.aimsOn[2] ) return lampTowardAims( y, w, lamp::pointPdf( 0.0f, -1.0f ), 1.0f );
	const float g = params.lampAll.aimShare;
	return lamp::aimedPdf( params.lamp.targets, params.lamp.numTargets, params.lampAll.balls, g, y, w, lamp::pointPdf( 0.0f, -1.0f ) );
}
static __device__ __noinline__ float lampGasLine( float3 p, float3 w, float& pw ){
	const float a[3] = { p.x, p.y, p.z }, b[3] = { w.x, w.y, w.z };
	float mean;
	const float n = glow::lineDensity( params.lampAll.gas, params.lampAll.numGas, a, b, mean );
	pw = 0.0f;
	if( !( n > 0.0f ) ) return 0.0f;
	pw = lampGasPdf( p + w * mean, -w );
	// (added up along the ray, the glow needs no luck to come through the fog, as a lamp path does)
	return params.lampAll.gasShare * n * ( params.media.glowAlongRay ? lampTr( p, w, mean ) : 1.0f );
}
static __device__ __noinline__ float lampGasRatio( float3 p, float3 w, float seen ){
	if( !( params.lampAll.numGas > 0 && seen > 0.0f ) ) return 0.0f;
	float pw;
	const float pA = lampGasLine( p, w, pw );
	return lamp::ratio( lampPaths(), pA, pw, 1.0f, seen );
}
// ... tracePath's glowWeight: the weight of the glow met along d; from: tracePath's lampO. s: lamp::sampledRatio over the density of the
//  rays aimed at the gas (0: none); w: the weight without lamp paths
static __device__ __noinline__ float lampGlowWeight( float3 from, float3 d, float q, float s, float w ){
	const float r = lampGasRatio( from, d, q );
	if( !( r > 0.0f ) ) return w;
	return 1.0f / ( 1.0f + ( s > 0.0f ? s * glowPdf( from, d ) : 0.0f ) + r );
}
// lamp::tilt as __raygen__lamps cuts it
static __forceinline__ __device__ float lampTilt( float over, float under ){ return lamp::tilt( fabsf( over ), fabsf( under ), 1e-6f ); }
// seen or F times one more surface's tilts: 0 stays 0 (a lamp path stops there), but a product that only
//  leaves a float's range, through hundreds of surfaces, must not become it (mrt-179)
//  (nor may what is no number become one)
static __forceinline__ __device__ float lampTimes( float q, float t ){
	const float x = q * t;
	return q == 0.0f || t == 0.0f ? 0.0f : x < 1e-30f ? 1e-30f : x;
}
// mrt-207 (surface.h RoughGlass): that glass seen from outside (or from inside: outside) along c: the camera's density toward wi, either side, as the shared weights take it;
//  cls: the class of the way; fog: the fog along the camera's ray takes it (mrt-212)
static __device__ __noinline__ float frostedDens( const GpuMaterial& m, float3 at, float time, float3 n, float3 c, float3 wi, float ior, int& cls, bool* fog = nullptr, bool outside = true ){
	const FrostLook k( m, at, time, n, c, ior, outside );
	cls = params.merge.widest ? k.x.narrow( toLw( wi ) ) : 0;
	if( fog ) *fog = params.fogRays.on && k.x.fogTakes( toLw( wi ) );
	if( frostFacets( m ) ) return k.x.dens( toLw( wi ), k.x.pdf( toLw( wi ) ) );
	float p, chance;
	bool mirrored;
	float3 R;
	frostOne( k, m, at, time, wi, ior, outside, p, chance, mirrored, R );
	return k.x.dens( toLw( wi ), p, chance );
}
// mrt-207 (path.cc roughWay): where a path goes on from a rough mirror share toward wi, lamp::tilt and what its two densities differ by
//  (__raygen__lamps: F). G: the true face on the camera's side
static __device__ __noinline__ float roughWay( const Bsdf& bs, float3 G, float3 wi ){
	return lampTilt( dot( bs.ns, wi ), dot( wi, G ) ) * lampTilt( dot( bs.wo, G ), dot( bs.wo, bs.ns ) ) * glossWay( bs.glossy, wi ); }
// mrt-212 (path.cc nearRoughTo): q with the join of the path's first point to places of such shares in it. k: 0: none
static __device__ __noinline__ float nearRoughTo( const Bsdf& bs, float3 G, float3 wi, float q, float k ){
#ifdef MRT_NEAR
	if( k > 0.0f ) return nearjoin::shared( q, k, glossDens( bs.glossy, wi ) / ( lampTilt( dot( bs.wo, G ), dot( bs.wo, bs.ns ) ) * glossWay( bs.glossy, wi ) ) );
#endif
	return q;
}
// mrt-206 (hair_bsdf.h At): a point of a strand as seen along unit wo. sigma: the fibre's absorption there; T along it, n the tube's normal
struct StrandLook { hair::Bsdf b;  float3 X, Y, Z, nPerp, wo; };
static __device__ void strandTurn( StrandLook& k, float3 wo ){
	k.Z = wo - k.X * dot( wo, k.X );
	if( length( k.Z ) < 1e-6f ){ float3 a, b;  frameAround( k.X, a, b );  k.Z = a; }
	k.Z = normalize( k.Z );
	k.Y = cross( k.Z, k.X );
	const float l = length( k.nPerp );
	k.b.h = clampf( l > 0.0f ? dot( k.nPerp, k.Y ) / l : 0.0f, -1.0f, 1.0f );
	k.b.gammaO = hair::safeASin( k.b.h );
	k.wo = f3( dot( wo, k.X ), dot( wo, k.Y ), dot( wo, k.Z ) );
}
static __device__ __noinline__ void strandLook( StrandLook& k, const GpuMaterial& m, float3 sigma, float3 T, float3 n, float3 wo ){
	k.X = normalize( length( T ) > 0.0f ? T : cross( n, wo ) );
	k.nPerp = n - k.X * dot( n, k.X );
	k.b.init( 0.0f, sigma, m.hairEta, m.hairBetaM, m.hairBetaN, m.hairAlpha );
	strandTurn( k, wo );
}
static __device__ __noinline__ float strandPdf( const StrandLook& k, float3 wi ){
	return k.b.pdf( k.wo, f3( dot( wi, k.X ), dot( wi, k.Y ), dot( wi, k.Z ) ) ); }
// (path.cc hairWay): what lamp::tilt is at a surface where a path goes on from the strand bs toward wi; pdf: of the camera's bounce that way.
//  k: that strand seen from where the path goes; it is turned to be seen along wi
static __device__ float strandOnward( StrandLook& k, float3 n, float3 wo, float3 wi, float pdf ){
	const float3 X = k.X;
	strandTurn( k, wi );
	return strand::onFactor( pdf, dot( n, wo ), dot( n, wi ), strand::pick( toLw( X ), toLw( n ), toLw( wi ), toLw( wo ) ) * strandPdf( k, wo ) );
}
// dens: the camera's density there, for sampledRatio()
//  n: the true face there (on an end's disc not the tube's normal, which is bs.ns)
static __device__ __noinline__ float strandWay( const Bsdf& bs, float3 n, float3 wi, float& dens ){
	StrandLook k;
	k.b = bs.hb;  k.X = bs.hX;  k.Y = bs.hY;  k.Z = bs.hZ;  k.wo = bs.hwo;
	k.nPerp = bs.ns - k.X * dot( bs.ns, k.X );
	const float pdf = strandPdf( k, wi );
	dens = strand::dens( pdf );
	return strandOnward( k, n, bs.wo, wi, pdf );
}
// mrt-180 (path.cc lampSampled): the weight of a light sample toward y (normal ny, density pl, dist away along
//  wi) on a lamp of density pA, the shadow ray from o along ws, ts long; w: its weight where no lamp path brings it
//  li: the light y is on (-1: a surface or the map); tr: what the thin-walled sheets on the way let through
//  mirror (mrt-207): the rough mirror share's, not the body's; pl then times the samples taken for it
static __device__ __noinline__ float lampSampled( const DirectIn* in, float3 wi, float3 y, float3 ny, float dist, float pl, float pA, float w,
		float3 o, float3 ws, float ts, int li, float3 tr, bool mirror = false ){
	if( li >= 0 ) lightLeaves( params.lights[li], in->p, wi, y, ny );		// mrt-206
	const float ci = cosTo( *in->bs, wi, in->ns ), cosL = pA < 0.0f ? 1.0f : -dot( ny, wi );		// (pA under 0: the environment map, mrt-202)
	if( !( pA != 0.0f && ci > 0.0f && cosL > 0.0f && cosTo( *in->bs, wi, in->lampG ) > 0.0f ) ) return w;
	if( !mirror && in->lampBelow > 0 && surfNarrow( in->bs->sf, wi ) < in->lampBelow ) return w;		// mrt-212
	const int panes = panesOn( o, ws, ts, in->ps->time, tr, in->skip );
	// lamp paths end at a sheet with ink, or relief (not with `--relief-panes`), and past the vertex limit, as a bounce does (mrt-211: a plain one they pass)
	if( panes < 0 || ( panes && in->depth + 1 + panes >= params.maxVertices ) ) return w;
	if( !lampBare( li ) ) for( int i = 0; i < params.numStops; i++ ){		// and at a `geometry off` light, as a bounce does (path.cc)
		float tl;
		const GpuLight& Lt = params.lights[i];
		if( i != li && !Lt.traced && lightHitBy( Lt, in->p, wi, tl ) && tl < dist && lightEmitsToward( Lt, in->p ) ) return w;
	}
	const bool hair = in->bs->kind == MAT_HAIR;
	float dens = 1.0f, q;
	if( hair ) q = lampTimes( in->lampHere, strandWay( *in->bs, in->lampG, wi, dens ) );
	else{
		dens = mirror ? glossDens( in->bs->glossy, wi ) : in->lampSurf >= 0 ? surfDens( in->bs->sf, wi ) : 1.0f;
		q = mirror ? nearRoughTo( *in->bs, in->lampG, wi, in->mirrorHere, in->nearRoughK ) * roughWay( *in->bs, in->lampG, wi ) : LAMP_NEAR_TO( in->lampHere, in->nearK, dens ) * lampTilt( ci, dot( wi, in->lampG ) );
	}
	if( mirror && !( q > 0.0f ) ) return w;		// (no lamp path goes that way: the bounce says the same, lampQ)
	if( params.media.fog ) dens *= lampFogTr( in->p, wi, dist );		// mrt-203
	const float s = lamp::sampledRatio( pl, ci, dens );
	if( pA < 0.0f ) return lamp::share( s, 1.0f + lampEnvRatio( in->p, wi, pl, q ) );
	if( lampBare( li ) ) return lamp::sampleShare( s, lamp::ratio( lampPaths(), pA, lampPdfFrom( y, -wi, cosL, li ), cosL, q ) );		// (no bounce meets it)
	return lamp::share( s, 1.0f + lamp::ratio( lampPaths(), pA, lampPdfFrom( y, -wi, cosL, li ), cosL, q ) );
}
#endif
#ifdef MRT_IMAGE_BODIES
// path.cc ptsSample: the weight of a light sample toward wi, pl its density times the samples taken; or w: no way of the points
static __device__ __noinline__ float ptsSampled( const DirectIn* in, float3 wi, float dist, float pl, float w, float3 o, float3 ws, float ts, float3 tr ){
	PtsWay to;
	if( !ptsWay( in->bs->sf, *in->pts, wi, to ) || panesOn( o, ws, ts, in->ps->time, tr ) ) return w;
	for( int i = 0; i < params.numStops; i++ ){		// (the points and the bounce end at a `geometry off` light)
		float tl;
		const GpuLight& Lt = params.lights[i];
		if( !Lt.traced && lightHitBy( Lt, in->p, wi, tl ) && tl < dist && lightEmitsToward( Lt, in->p ) ) return w;
	}
	return ptsShare( to.k, to.e * pl, to.kept, in->pts->P, to.e * pl );
}
#endif
// mrt-212 (surface.h RoughGlass): rough glass about n seen along `to`, outside: from its outside; lit from wi, either side: f cos. pb: the
//  density of a path's way there, per steradian. R (for a film): f's colour, over its strongest part; with `--blur-facets off` the reflection's,
//  and f is without its share. frostPart is owed. later: only what met two facets and more
static __device__ __noinline__ float frostToward( const GpuMaterial& m, float3 at, float time, float3 n, float3 to, float3 wi, float ior, bool outside, float& pb, bool& mirrored,
		float3* R = nullptr, bool later = false ){
	const FrostLook k( m, at, time, n, to, ior, outside );
	if( frostFacets( m ) ){
		const float3 c = fromLw( k.x.f( toLw( wi ), pb, later ) );
		const float most = max3( c );
		mirrored = dot( wi, n ) * dot( to, n ) > 0.0f;
		if( R ) *R = most > 0.0f ? c / most : f3( 1 );
		return most;
	}
	float p, chance;
	float3 Rm;
	const float f = frostOne( k, m, at, time, wi, ior, outside, p, chance, mirrored, Rm );
	pb = p * chance;
	if( R ) *R = Rm;
	return later ? 0.0f : R ? f : f * chance;
}
#ifdef MRT_LAMP_ALL
// lampQ of a path that goes on from glass toward wi (path.cc qPast): lamp::tilt both ways, a lamp path enters where this one leaves
//  (1 / eta^2); a rough one's two densities differ by rough (mrt-207: frostWay; facets: the index is in it)
static __forceinline__ __device__ float lampPast( float q, float3 n, float3 gn, float3 d, float3 wi, bool reflected, bool entering, float ior, const float* rough, bool facets ){
	q = lampTimes( q, lampTilt( dot( wi, n ), dot( wi, gn ) ) * lampTilt( dot( d, gn ), dot( d, n ) ) );
	if( !reflected && !( rough && facets ) ) q *= entering ? ior * ior : 1.0f / ( ior * ior );
	return rough ? lampTimes( q, *rough ) : q;
}
#endif
// mrt-212 (path.cc frostLit): the light samples at rough glass, one on each lamp with a size, one on the glowing surfaces, one on the
//  environment, weighed with the bounce and the lamp paths by one density, frostToward's pb. All that tracePath knows there; copies, so
//  that its own state stays in registers
struct FrostAt {
	PixelSampler* ps;
	float3 p, gn, n, d, beta, betX[3];
	float lamX[3], cwX[3], cw0, off, ior, lambda;
	int depth, rdepth, surf, nS;
	bool entering;
	bool covered, fb, only;		// causticDrop's, as a bounce has them past this glass
	bool chain;					// a refraction here may be the end of the caustics solver's chain (mneeTrack), whose first glass is mneeSurf
	int mneeSurf;
	MneeFrom from;
	GlassIn inside;
#ifdef MRT_LAMP_ALL
	bool join;					// frostJoin
	float q;					// ... then frostQ; else lampQ, 0 where no lamp path comes this way
#endif
};
static __device__ __noinline__ float3 frostLights( const FrostAt& at, float3 L ){
	PixelSampler& ps = *at.ps;
	const GpuSpectral& S = params.spectral;
	const GpuMaterial& m = params.materials[at.surf];
	const float3 p = at.p;
	const int nS = at.nS;
	for( int k = 0; k < params.numLights + 2; k++ ){		// (the lamps, the glowing surfaces, the environment: one shadow ray's code for all)
		const int li = k < params.numLights ? k : -1;
		const bool sky = k == params.numLights + 1;
		float3 y = p, ny = f3( 0 ), wi, E, EX[3];
		float dist = INF, pl = 0.0f, pA = 0.0f;		// pA: Scene::lampDensity; under 0: the map's
		bool moves = false;		// a glowing sphere in motion: it is not in the caustic map, whose drop is not for it
		if( li >= 0 ){
			const GpuLight& Lt = params.lights[li];
			if( !lightIsArea( Lt ) || ( Lt.traced && !params.lightSampling ) || !lightEmitsToward( Lt, p ) ) continue;
			float u, v;
			ps.sample2D( at.depth, PSLOT_LIGHT + li, u, v );
			y = lightPointAt( Lt, p, u, v );
			wi = y - p;
			dist = length( wi );
			if( dist <= 1e-10f ) continue;
			wi = wi / dist;
			const float g = PI / lightSolidAngle( Lt, p ) * ( Lt.spot ? lightSpotToward( Lt, p - y ) : 1.0f );
			if( !( g > 0.0f ) ) continue;
			pl = lightPdfToward( Lt, p, wi, dist );
			ny = Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position );
			E = lightAt( S, Lt, li, at.lambda, at.lambda ) * g;
			for( int j = 0; j < nS; j++ ) EX[j] = lightAt( S, Lt, li, at.lamX[j], at.lamX[j] ) * g;
#ifdef MRT_LAMP_ALL
			if( params.lamp.on ) pA = params.lamp.lightPA[li];
#endif
		}
		else if( !sky ){
			if( params.numEmitters <= 0 ) continue;
			float u0, u1, u2, unused, pE;
			ps.sample2D( at.depth, PSLOT_EMIT_A, u1, u2 );
			ps.sample2D( at.depth, PSLOT_EMIT_B, u0, unused );
			int which;
			E = sampleEmitter( params, u0, u1, u2, y, ny, pE, &which EMITTER_TIME );
			moves = params.emitters[which].sphere && params.emitters[which].b.y > 0.0f;
#ifdef MRT_LAMP_ALL
			if( params.lamp.on && params.emitters[which].lamps ) pA = pE * params.lamp.emitShare;
#endif
			wi = y - p;
			dist = length( wi );
			if( dist <= 1e-10f ) continue;
			wi = wi / dist;
			const float cosY = -dot( ny, wi );		// (one-sided)
			if( !( cosY > 1e-6f ) ) continue;
			pl = pE * dist * dist / cosY;
			for( int j = 0; j < nS; j++ ) EX[j] = E;
		}
		else{
			if( params.env.w <= 0 ) continue;
			float u, v;
			ps.sample2D( at.depth, PSLOT_ENV, u, v );
			E = envSample( params.env, u, v, wi, pl );
			for( int j = 0; j < nS; j++ ) EX[j] = E;
#ifdef MRT_LAMP_ALL
			if( params.lamp.on && params.lampAll.envShare > 0.0f ) pA = -1.0f;
#endif
		}
		if( !( pl > 0.0f ) ) continue;
		float pb;
		bool mirrored;
		float3 coat;		// mrt-203: a film's colour, for frostPart
		float f = frostToward( m, p, ps.time, at.n, -at.d, wi, at.ior, at.entering, pb, mirrored, m.film ? &coat : nullptr );
		if( !( f > 0.0f && pb > 0.0f ) || ( blendedOver( at.n, at.gn ) && !lamp::glassWay( mirrored, dot( at.d, at.gn ), dot( wi, at.gn ) ) ) ) continue;
		// what a bounce that way would not count (tracePath causticDrop: the lamps' and the glowing surfaces')
		if( !sky && !moves && at.covered && ( !params.causticFallback || at.only || ( at.fb && !( pA > 0.0f ) ) ) ) continue;
		// aimed at y from the offset origin (shadowToward), through thin-walled sheets
		const float3 o = leave( p, at.gn, wi, at.off );
		float3 ws = wi, tr = f3( 1 ), trX[3];
		const float ts = sky ? INF : shadowToward( o, y, ws );
		if( !( ts > 0.0f ) ) continue;
		if( params.thinShells && S.on && at.lambda > 0.0f ){
			float l[4] = { at.lambda, 0.0f, 0.0f, 0.0f }, got[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
			for( int j = 0; j < nS; j++ ) l[j + 1] = at.lamX[j];
			if( !shadowSheets( o, ws, ts, -1, l, got, ps.time ) ) continue;
			tr = f3( got[0] );
			for( int j = 0; j < nS; j++ ) trX[j] = f3( got[j + 1] );
		}
		else{
			if( !shadowThrough( o, ws, ts, -1, tr, ps.time ) ) continue;
			for( int j = 0; j < nS; j++ ) trX[j] = tr;
		}
		float w = pl / ( pl + pb );
		// (a bounce that passes a sheet is no chain: with none, tr is an exact 1)
		const bool chain = at.chain && li >= 0 && !mirrored && tr.x == 1.0f && tr.y == 1.0f && tr.z == 1.0f;
		float q = 0.0f;
#ifdef MRT_LAMP_ALL
		// do lamp paths bring it too? (as lampSampled at a surface)
		if( pA != 0.0f && at.q > 0.0f ){
			if( at.join ){
				int cls;
				const float dens = frostedDens( m, p, ps.time, at.n, -at.d, wi, at.ior, cls );
				q = lampTimes( at.q, dens * lampTilt( dot( wi, at.n ), dot( wi, at.gn ) ) );
			}
			else{
				const float rough = frostWay( m, p, ps.time, at.n, -at.d, wi, at.ior, at.entering );
				q = lampPast( at.q, at.n, at.gn, at.d, wi, mirrored, at.entering, at.ior, &rough, frostFacets( m ) );
			}
		}
#endif
		if( chain && !( q > 0.0f ) ){
			bool taken = false;
			for( int j = 0; j < params.numMneeGlass; j++ )
				if( params.mneeGlass[j].surf == at.mneeSurf ) taken = mneeTakes( params.lights[li], at.from, y, j );
			if( taken ){		// the solver's already: the ways of one facet that it knows (path.cc)
				f = frostToward( m, p, ps.time, at.n, -at.d, wi, at.ior, at.entering, pb, mirrored, m.film ? &coat : nullptr, true );
				if( !( f > 0.0f ) ) continue;
			}
		}
#ifdef MRT_LAMP_ALL
		float3 yL = y, nL = ny;
		if( li >= 0 ) lightLeaves( params.lights[li], p, wi, yL, nL );		// mrt-206
		const float cosL = sky ? 1.0f : -dot( nL, wi );
		if( q > 0.0f && cosL > 0.0f ){
			const int panes = panesOn( o, ws, ts, ps.time, tr );
			bool ends = panes < 0 || ( panes && at.depth + 1 + panes >= params.maxVertices );
			for( int i = 0; i < params.numStops && !ends; i++ ){		// (at a `geometry off` light, as a bounce does)
				float tl;
				const GpuLight& Lt = params.lights[i];
				ends = i != li && !Lt.traced && lightHitBy( Lt, p, wi, tl ) && tl < dist && lightEmitsToward( Lt, p );
			}
			if( !ends ) w = lamp::share( lamp::sampledRatio( pl, 1.0f, PI * pb * lampTr( p, wi, dist ) ), 1.0f + ( sky ? lampEnvRatio( p, wi, pl, q )
				: lamp::ratio( lampPaths(), pA, lampPdfFrom( yL, -wi, cosL, li ), cosL, q ) ) );
		}
#endif
		// Beer's law on the side wi is on (to the sky: none)
		if( params.media.beerBits ){
			const int g = beerTop( mirrored ? at.inside : beerThrough( at.inside, at.surf, at.entering ) );
			tr = mul( tr, beerOver( g, dist, at.lambda ) );
			for( int j = 0; j < nS; j++ ) trX[j] = mul( trX[j], beerOver( g, dist, at.lamX[j] ) );
		}
		if( m.film ){
			E = mul( E, frostPart( m, coat, mirrored, at.lambda ) );
			for( int j = 0; j < nS; j++ ) EX[j] = mul( EX[j], frostPart( m, coat, mirrored, at.lamX[j] ) );
		}
		const float a = f / pl * w * shadowMedia( p, wi, dist, ps );
		float3 c = mul( mul( at.beta, E ), tr );
		if( nS > 0 ){
			c = c * at.cw0;
			for( int j = 0; j < nS; j++ ) c = c + mul( mul( at.betX[j], EX[j] ), trX[j] ) * at.cwX[j];
		}
		addRadiance( L, c * a, chain ? at.from.rdepth : at.rdepth );
	}
	return L;
}
// mrt-116 (t-1689ac): a surface vertex's direct light, every lane's: the lights, one point
//  on the emitters and one direction on the environment, MIS with the bounce. In a continuation
//  callable (SBT callable 1), as mnee: inlined in tracePath, this block with its (1 + nS) evalF
//  per light sample held the uncached OptiX JIT at ~1.75x the time (825-842 s vs 473 s). The lanes
//  share each sample with the hero, so the two cannot be split.
extern "C" __device__ void __continuation_callable__direct( const DirectIn* in, DirectOut* out ){
	const Bsdf& bs = *in->bs;
	PixelSampler& ps = *in->ps;
	const GpuSpectral& S = params.spectral;
	const GpuFluor* fl = in->fl;
	const float3 p = in->p, gn = in->gn, ns = in->ns;
	const float off = in->off;
	const float3 kfl = in->kfl;
	const float lambda = in->lambda, lamS = in->lamS, flRatio = in->flRatio;
	const int depth = in->depth, rdepth = in->rdepth, skip = in->skip, nS = in->nS;
	const bool laneSurf = in->laneSurf;
	float dShare = in->dShare;
	const float* lamX = in->lamX;
	const float* lamSX = in->lamSX;
	const float* flRatioX = in->flRatioX;
	const SurfColours* colX = in->colX;
	const float3* kflX = in->kflX;

	// (what the true face and relief leave of the light is in all of them: surface.h `through`)
	auto evalF = [&]( float3 wi ) -> float3 { return bs.evalF( wi, dShare, bs.col ); };
	auto dyeCos = [&]( float3 wi ) -> float { return in->dyeWalks ? bs.dyeCos( wi ) * dShare : bs.dyeCos( wi ); };
	auto evalFl = [&]( float3 wi ) -> float3 { return kfl * dyeCos( wi ); };
	auto highlight = [&]( float3 wi ) -> float { return bs.highlight( wi ); };
#ifdef MRT_GLOSS_LIGHTS
	auto mirrorF = [&]( float3 wi, float& pm ) -> float { return bs.mirrorF( wi, pm ); };
#endif
	// mrt-102: the secondaries' f and the dye's ffl toward wi (a lambda-free surface takes lane 0's f). True:
	//  none of them reflects anything (lane 0's skip test; h the highlight)
	auto lanesF = [&]( float3 wi, float3 fH, float h, float3* fX, float3* fflX ) -> bool {
		bool none = true;
		const float dye = nS > 0 && laneSurf && fl ? dyeCos( wi ) : 0.0f;
		for( int j = 0; j < nS; j++ ){
			fX[j] = laneSurf ? bs.evalF( wi, dShare, colX[j] ) : fH;
			fflX[j] = kflX[j] * dye;
			if( sum3( fX[j] ) + h > 0.0f || sum3( fflX[j] ) > 0.0f ) none = false;
		}
		return none;
	};

	// Scene::shadowThrough, and what the thin-walled sheets on the way let by at each lane's wavelength: tr, trX (path.cc
	//  sheets). A dye's light comes at another: a ray more, and ffl, fflX hold what its share is more or less than the lane's
	const bool sheetLanes = params.thinShells && S.on && lambda > 0.0f;
	// mrt-203, Beer: what the glass that p and a lamp `dist` away stand in takes of the dye's light at lS, over what it takes at l
	auto beerDye = [&]( float dist, float lS, float l ) -> float {
		if( in->in < 0 || !( lS > 0.0f ) ) return 1.0f;
		const float b = beerOver( in->in, dist, l ).x;
		return b > 0.0f ? beerOver( in->in, dist, lS ).x / b : 0.0f;
	};
	auto sheetsPassed = [&]( float3 o, float3 ws, float ts, float3& tr, float3* trX, float3* ffl, float3* fflX ) -> bool {
		if( !sheetLanes ){
			const bool lit = shadowThrough( o, ws, ts, skip, tr, ps.time );
			for( int j = 0; j < nS; j++ ) trX[j] = tr;
			return lit;
		}
		float got[2][4];
		bool dyed = lamS > 0.0f;		// (one lane's light may come at a wavelength where another's has none)
		for( int j = 0; j < nS; j++ ) dyed = dyed || lamSX[j] > 0.0f;
		const int rays = fl && ffl && dyed ? 2 : 1;
		for( int r = 0; r < rays; r++ ){
			float at[4] = { r ? lamS : lambda, 0.0f, 0.0f, 0.0f };
			for( int j = 0; j < nS; j++ ) at[j + 1] = r ? lamSX[j] : lamX[j];
			for( int k = 0; k < 4; k++ ) got[r][k] = 1.0f;
			if( !shadowSheets( o, ws, ts, skip, at, got[r], ps.time ) ){
				if( r == 0 ) return false;
				for( int k = 0; k < 4; k++ ) got[r][k] = 0.0f;
			}
		}
		tr = f3( got[0][0] );
		for( int j = 0; j < nS; j++ ) trX[j] = f3( got[0][j + 1] );
		if( rays == 2 ){
			*ffl = got[0][0] > 0.0f ? *ffl * ( got[1][0] / got[0][0] ) : f3( 0 );
			for( int j = 0; j < nS; j++ ) fflX[j] = got[0][j + 1] > 0.0f ? fflX[j] * ( got[1][j + 1] / got[0][j + 1] ) : f3( 0 );
		}
		return true;
	};
	// ... and Beer's law over the way to the lamp, `dist`, where it is in the same glass (no solid glass's face is between)
	auto sheetsThrough = [&]( float3 o, float3 ws, float ts, float3& tr, float3* trX, float3* ffl, float3* fflX, float dist ) -> bool {
		if( !sheetsPassed( o, ws, ts, tr, trX, ffl, fflX ) ) return false;
		if( in->in >= 0 ){
			tr = mul( tr, beerOver( in->in, dist, lambda ) );
			for( int j = 0; j < nS; j++ ) trX[j] = mul( trX[j], beerOver( in->in, dist, lamX[j] ) );
			if( fl && ffl ){
				*ffl = *ffl * beerDye( dist, lamS, lambda );
				for( int j = 0; j < nS; j++ ) fflX[j] = fflX[j] * beerDye( dist, lamSX[j], lamX[j] );
			}
		}
		return true;
	};

	float3 direct = f3( 0 );
	float3 directX[3] = { f3( 0 ), f3( 0 ), f3( 0 ) };		// the secondaries'
	for( int li = 0; li < params.numLights; li++ ){
		const GpuLight& Lt = params.lights[li];
		float3 C = lightAt( S, Lt, li, lambda, lambda );
		float3 CX[3], CsX[3];		// mrt-102: the secondaries' C and Cs
		for( int j = 0; j < nS; j++ ) CX[j] = lightAt( S, Lt, li, lamX[j], lamX[j] );
		float sp = 1.0f;
		// a spot: a point light's from its centre; an area light's from each point
		//  on it (lightSpotToward below), as its photons leave (t-f04f26)
		const bool areaSpot = Lt.spot && lightIsArea( Lt );
		if( Lt.spot && !areaSpot ){
			sp = lightSpot( Lt, p );
			if( sp <= 0.0f ) continue;
			C = C * sp;
			for( int j = 0; j < nS; j++ ) CX[j] = CX[j] * sp;
		}
		// the dye's share: this light at lamS
		const float3 Cs = fl ? lightAt( S, Lt, li, lamS, lambda ) * ( sp * in->src ) : f3( 0 );
		for( int j = 0; j < nS; j++ ) CsX[j] = fl ? lightAt( S, Lt, li, lamSX[j], lamX[j] ) * ( sp * in->srcX[j] ) : f3( 0 );
		if( Lt.traced && !params.lightSampling ) continue;	// brute force: bounces only
		if( !lightIsArea( Lt ) ){
			float3 wi = Lt.directional ? Lt.direction : Lt.position - p;
			const float len = length( wi );
			if( len <= 1e-10f ) continue;
			wi = wi / len;
			const float3 f = evalF( wi );
			const float hl = highlight( wi );
			float3 ffl = fl ? evalFl( wi ) : f3( 0 );
			float3 fX[3], fflX[3];
			const bool offX = lanesF( wi, f, hl, fX, fflX );
#ifdef MRT_GLOSS_LIGHTS
			float fm = bs.mirrorBare( wi );		// mrt-206: a rough mirror's share too, as a metal has it: no bounce meets this lamp
			if( sum3( f ) + hl <= 0.0f && sum3( ffl ) <= 0.0f && offX && !( fm > 0.0f ) ) continue;
#else
			if( sum3( f ) + hl <= 0.0f && sum3( ffl ) <= 0.0f && offX ) continue;
#endif
			// to the lamp, not past it
			const float3 o = leave( p, gn, wi, off );
			float3 ws = wi;
			const float ts = Lt.directional ? INF : shadowToward( o, Lt.position, ws );
			float3 tr = f3( 1 );		// through thin-walled sheets
			float3 trX[3];
			if( !( ts > 0.0f ) || !sheetsThrough( o, ws, ts, tr, trX, &ffl, fflX, Lt.directional ? INF : len ) ) continue;
			// through the fog and volumes to the light (or the fog's side)
			//  and, a point light's, fading with the square of the distance (scene.h)
			const float mt = shadowMedia( p, wi, Lt.directional ? INF : len, ps )
				* ( Lt.directional ? 1.0f : lightFade( Lt, len ) );
#ifdef MRT_LAMP_ALL
			// mrt-203: lamp paths bring its light too, but for the Phong highlight's, hl, which only a light sample has
			float bareW = 1.0f;
			if( in->lampHere > 0.0f && params.lamp.lightPA[li] > 0.0f )
				bareW = lampSampled( in, wi, Lt.directional ? p : Lt.position, -wi, Lt.directional ? INF : len,
					lampSamplePdf( Lt, p, wi, len ), params.lamp.lightPA[li], 1.0f, o, ws, ts, li, tr );
#define LAMP_BARE_W * bareW
#else
#define LAMP_BARE_W
#endif
			direct += mul( mul( f, C ) * PI LAMP_BARE_W + C * hl + mul( ffl, Cs ) * PI LAMP_BARE_W, tr )
				* mt;
			for( int j = 0; j < nS; j++ )
				directX[j] += mul( mul( fX[j], CX[j] ) * PI LAMP_BARE_W + CX[j] * hl + mul( fflX[j], CsX[j] ) * PI LAMP_BARE_W, trX[j] ) * mt;
#ifdef MRT_GLOSS_LIGHTS
			if( fm > 0.0f ){		// (weighed apart from the body's: all of it, but where lamp paths come from there too)
#ifdef MRT_LAMP_ALL
				if( in->mirrorHere > 0.0f && params.lamp.lightPA[li] > 0.0f )
					fm *= lampSampled( in, wi, Lt.directional ? p : Lt.position, -wi, Lt.directional ? INF : len,
						lampSamplePdf( Lt, p, wi, len ), params.lamp.lightPA[li], 1.0f, o, ws, ts, li, tr, true );
#endif
				const float g = PI * fm * mt;
				direct += mul( mul( fromCols( bs.col.mirror ), tr ) * g, C );
				for( int j = 0; j < nS; j++ ) directX[j] += mul( mul( fromCols( colX[j].mirror ), trX[j] ) * g, CX[j] );
			}
#endif
			continue;
		}
		// area light: nL points (its shadow_samples at x1, mrt-193: seen directly or not), MIS with the bounce
#ifdef MRT_GLOSS_LIGHTS
		const int nL = lampSamples( Lt, in->x1, bs.mirrorA > 0.0f );
#else
		const int nL = in->x1 ? Lt.grid * Lt.grid : 1;
#endif
		if( !lightEmitsToward( Lt, p ) ) continue;
		const float3 Le = C * ( PI / lightSolidAngle( Lt, p ) );
		const float3 LeS = Cs * ( PI / lightSolidAngle( Lt, p ) );
		float3 sum = f3( 0 );
		float3 LeX[3], LeSX[3], sumX[3];
		for( int j = 0; j < nS; j++ ){
			LeX[j] = CX[j] * ( PI / lightSolidAngle( Lt, p ) );
			LeSX[j] = CsX[j] * ( PI / lightSolidAngle( Lt, p ) );
			sumX[j] = f3( 0 );
		}
		for( int k = 0; k < nL; k++ ){
			float u, v;
			if( rdepth == 0 && ps.stratify ) ps.stratified2D( DIM_LIGHT + li, k, nL, u, v );
#ifdef MRT_GLOSS_LIGHTS
			else if( ps.stratify )           ps.stratified2D( PDIM_BASE + depth * PDIM_PER_DEPTH + PSLOT_LIGHT + li, k, nL, u, v );
#else
			else if( ps.stratify && nL > 1 ) ps.stratified2D( PDIM_BASE + depth * PDIM_PER_DEPTH + PSLOT_LIGHT + li, k, nL, u, v );		// (x1 behind glass: not nL times one point)
#endif
			else                            ps.sample2D( depth, PSLOT_LIGHT + li, u, v );
			const float3 y = lightPointAt( Lt, p, u, v );
			float3 wi = y - p;
			const float dist = length( wi );
			if( dist <= 1e-10f ) continue;
			wi = wi / dist;
			const float spk = areaSpot ? lightSpotToward( Lt, p - y ) : 1.0f;
			if( spk <= 0.0f ) continue;
			const float3 f = evalF( wi );
			const float hl = highlight( wi );
			float3 ffl = fl ? evalFl( wi ) : f3( 0 );
			float3 fX[3], fflX[3];
			const bool offX = lanesF( wi, f, hl, fX, fflX );
#ifdef MRT_GLOSS_LIGHTS
			float pm;
			const float fm = mirrorF( wi, pm );
			if( sum3( f ) + hl <= 0.0f && sum3( ffl ) <= 0.0f && offX && !( fm > 0.0f ) ) continue;
#else
			if( sum3( f ) + hl <= 0.0f && sum3( ffl ) <= 0.0f && offX ) continue;
#endif
			const float pl = lightPdfToward( Lt, p, wi, dist );
			if( pl <= 0.0f ) continue;
			float3 tr = f3( 1 );
			// aimed at y from the offset origin (shadowToward)
			const float3 o = leave( p, gn, wi, off );
			float3 ws;
			const float ts = shadowToward( o, y, ws );
			float3 trX[3];
			if( !( ts > 0.0f ) || !sheetsThrough( o, ws, ts, tr, trX, &ffl, fflX, dist ) ) continue;
#ifdef MRT_LAMP_ALL
			float w = nL * pl / ( nL * pl + ( in->last ? 0.0f : bs.pdf( wi ) ) );
			if( in->lampHere > 0.0f )		// (nL is 1 past x1)
				w = lampSampled( in, wi, y, Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position ), dist, pl, params.lamp.lightPA[li], w, o, ws, ts, li, tr );
#ifdef MRT_IMAGE_BODIES
			if( in->pts && Lt.traced ) w = ptsSampled( in, wi, dist, ( in->x1 ? Lt.grid * Lt.grid : 1 ) * pl, w, o, ws, ts, tr );
#endif
#else
			const float w = nL * pl / ( nL * pl + ( in->last ? 0.0f : bs.pdf( wi ) ) );
#endif
			// the Phong highlight falls off with a traced light (Light::colorScale)
			const float hs = hl * ( Lt.traced && hl > 0.0f ? lightColorScale( Lt, p, wi, dist ) : 1.0f );
			const float3 cl = mul( f, Le ) * ( w / pl ) + C * hs + mul( ffl, LeS ) * ( w / pl );
			// spk: an exact 1 unless an area spot (a select between two products would
			//  change nvcc's fused multiply-adds, and the bits)
			const float mt = shadowMedia( p, wi, dist, ps );
			sum += mul( cl * spk, tr ) * mt;
			for( int j = 0; j < nS; j++ ){
				const float3 clj = mul( fX[j], LeX[j] ) * ( w / pl ) + CX[j] * hs + mul( fflX[j], LeSX[j] ) * ( w / pl );
				sumX[j] += mul( clj * spk, trX[j] ) * mt;
			}
#ifdef MRT_GLOSS_LIGHTS
			if( fm > 0.0f ){
				float fw = fm * nL / ( nL * pl + pm );		// the mirror share's sample, weighed, over its density
#ifdef MRT_LAMP_ALL
				if( in->mirrorHere > 0.0f ){		// (under 0: no lamp path brings it)
					const float wm = lampSampled( in, wi, y, Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position ), dist, pl * nL, params.lamp.lightPA[li], -1.0f, o, ws, ts, li, tr, true );
					if( wm >= 0.0f ) fw = fm * wm / pl;
				}
#endif
				const float g = fw * spk * mt;
				sum += mul( mul( fromCols( bs.col.mirror ), tr ) * g, Le );
				for( int j = 0; j < nS; j++ ) sumX[j] += mul( mul( fromCols( colX[j].mirror ), trX[j] ) * g, LeX[j] );
			}
#endif
		}
		direct += sum / (float)nL;
		for( int j = 0; j < nS; j++ ) directX[j] += sumX[j] / (float)nL;
	}
	// one point on the emissive surfaces
	if( params.numEmitters > 0 ){
		float u0, u1, u2, unused;
		ps.sample2D( depth, PSLOT_EMIT_A, u1, u2 );
		ps.sample2D( depth, PSLOT_EMIT_B, u0, unused );
		float3 y, ny;
		float pA;
#ifdef MRT_LAMP_ALL
		int which;
		const float3 E = sampleEmitter( params, u0, u1, u2, y, ny, pA, &which EMITTER_TIME );
#else
		const float3 E = sampleEmitter( params, u0, u1, u2, y, ny, pA EMITTER_ALONE );
#endif
		float3 wi = y - p;
		const float dist = length( wi );
		if( dist > 1e-10f ){
			wi = wi / dist;
			const float cosY = -dot( ny, wi );		// one-sided: p must be in front
			float3 f = evalF( wi );
			if( fl ) f += evalFl( wi ) * ( flRatio * beerDye( dist, lamS, lambda ) );		// RGB emission at lamS
			float3 fX[3], fflX[3];
			lanesF( wi, f, 0.0f, fX, fflX );
			bool someX = false;
			for( int j = 0; j < nS; j++ ){
				if( fl ) fX[j] += fflX[j] * ( flRatioX[j] * beerDye( dist, lamSX[j], lamX[j] ) );
				if( sum3( fX[j] ) > 0.0f ) someX = true;
			}
			float3 tr = f3( 1 );
			// the shadow ray runs from the offset origin to y itself (mrt-94). Along wi
			//  from leave()'s point (offsetRay moves it ~2.4e-4 at |x| = 8) with tmax from
			//  p, it ended past y whenever the offset toward the emitter exceeded the 1e-4
			//  margin, and hit the emitter's own surface: a lamp within a few units of a
			//  wall lit it up to a third too dark (the CPU's shadow ray starts at p)
			float3 o, ws;
			float ds = 0.0f;
#ifdef MRT_GLOSS_LIGHTS
			float pm;
			const float fm = mirrorF( wi, pm );
			if( fm > 0.0f ) someX = true;
#endif
			if( cosY > 1e-6f && ( sum3( f ) > 0.0f || someX ) ){
				o = leave( p, gn, wi, off );
				ws = y - o;
				ds = length( ws );
				ws = ws / ds;
			}
			float3 trX[3];
			if( ds > 0.0f && sheetsThrough( o, ws, ds * ( 1.0f - 1e-4f ), tr, trX, nullptr, nullptr, dist ) ){
				const float pe = pA * dist * dist / cosY;
#ifdef MRT_LAMP_ALL
				float w = pe / ( pe + ( in->last ? 0.0f : bs.pdf( wi ) ) );
				if( in->lampHere > 0.0f && params.emitters[which].lamps )
					w = lampSampled( in, wi, y, ny, dist, pe, pA * params.lamp.emitShare, w, o, ws, ds * ( 1.0f - 1e-4f ), -1, tr );
#ifdef MRT_IMAGE_BODIES
				if( in->pts && params.emitters[which].glows ) w = ptsSampled( in, wi, dist, pe, w, o, ws, ds * ( 1.0f - 1e-4f ), tr );
#endif
#else
				const float w = pe / ( pe + ( in->last ? 0.0f : bs.pdf( wi ) ) );
#endif
				const float mt = shadowMedia( p, wi, dist, ps );
				direct += mul( mul( f, E ) * ( w / pe * mt ), tr );
				for( int j = 0; j < nS; j++ ) directX[j] += mul( mul( fX[j], E ) * ( w / pe * mt ), trX[j] );
#ifdef MRT_GLOSS_LIGHTS
				if( fm > 0.0f ){
					float fw = fm / ( pe + pm );
#ifdef MRT_LAMP_ALL
					if( in->mirrorHere > 0.0f && params.emitters[which].lamps ){
						const float wm = lampSampled( in, wi, y, ny, dist, pe, pA * params.lamp.emitShare, -1.0f, o, ws, ds * ( 1.0f - 1e-4f ), -1, tr, true );
						if( wm >= 0.0f ) fw = fm * wm / pe;
					}
#endif
					const float g = fw * mt;
					direct += mul( mul( fromCols( bs.col.mirror ), E ) * g, tr );
					for( int j = 0; j < nS; j++ ) directX[j] += mul( mul( fromCols( colX[j].mirror ), E ) * g, trX[j] );
				}
#endif
			}
		}
	}
	// one direction on the environment, MIS with the bounce
	if( params.env.w > 0 ){
		float u, v, pe;
		ps.sample2D( depth, PSLOT_ENV, u, v );
		float3 wi;
		const float3 Le = envSample( params.env, u, v, wi, pe );
		if( pe > 0.0f ){
			float3 f = evalF( wi );
			if( fl ) f += evalFl( wi ) * flRatio;		// the sky at lamS
			const float hl = highlight( wi );
			float3 fX[3], fflX[3];
			lanesF( wi, f, hl, fX, fflX );
			bool someX = false;
			for( int j = 0; j < nS; j++ ){
				if( fl ) fX[j] += fflX[j] * flRatioX[j];
				if( sum3( fX[j] ) + hl > 0.0f ) someX = true;
			}
#ifdef MRT_GLOSS_LIGHTS
			float pm;
			const float fm = mirrorF( wi, pm );
			if( fm > 0.0f ) someX = true;
#endif
			float3 tr = f3( 1 );
			float3 trX[3];
			if( ( sum3( f ) + hl > 0.0f || someX ) && sheetsThrough( leave( p, gn, wi, off ), wi, INF, tr, trX, nullptr, nullptr, INF ) ){
#ifdef MRT_LAMP_ALL
				float w = pe / ( pe + ( in->last ? 0.0f : bs.pdf( wi ) ) );
				if( in->lampHere > 0.0f && params.lampAll.envShare > 0.0f )		// mrt-202 (path.cc)
					w = lampSampled( in, wi, p, wi, INF, envPdf( params.env, wi ), -1.0f, w, leave( p, gn, wi, off ), wi, INF, -1, tr );
#ifdef MRT_IMAGE_BODIES
				if( in->pts && params.lampSeen.skyLeast > 0.0f ) w = ptsSampled( in, wi, INF, envPdf( params.env, wi ), w, leave( p, gn, wi, off ), wi, INF, tr );
#endif
#else
				const float w = pe / ( pe + ( in->last ? 0.0f : bs.pdf( wi ) ) );
#endif
				const float mt = shadowMedia( p, wi, INF, ps );
				direct += mul( mul( f, Le ) * ( w / pe ) + Le * ( hl / ( PI * pe ) ), tr ) * mt;
				for( int j = 0; j < nS; j++ )
					directX[j] += mul( mul( fX[j], Le ) * ( w / pe ) + Le * ( hl / ( PI * pe ) ), trX[j] ) * mt;
#ifdef MRT_GLOSS_LIGHTS
				if( fm > 0.0f ){
					float fw = fm / ( pe + pm );
#ifdef MRT_LAMP_ALL
					if( in->mirrorHere > 0.0f && params.lampAll.envShare > 0.0f ){
						const float wm = lampSampled( in, wi, p, wi, INF, envPdf( params.env, wi ), -1.0f, -1.0f, leave( p, gn, wi, off ), wi, INF, -1, tr, true );
						if( wm >= 0.0f ) fw = fm * wm / pe;
					}
#endif
					const float g = fw * mt;
					direct += mul( mul( fromCols( bs.col.mirror ), Le ) * g, tr );
					for( int j = 0; j < nS; j++ ) directX[j] += mul( mul( fromCols( colX[j].mirror ), Le ) * g, trX[j] );
				}
#endif
			}
		}
	}
	out->direct = direct;
	for( int j = 0; j < 3; j++ ) out->directX[j] = directX[j];
	// mrt-167, `aim_at_glow`: one direction at the glowing gas (path.cc); tracePath sends the ray
	if( params.media.numGrids > 0 ){
		out->glowPdfB = -1.0f;
		float3 wi;
		if( !glowAim( p, depth, ps, wi ) ) return;
		if( in->glowWhole ) dShare = 1.0f;
		const float left = in->dyeWalks ? 1.0f : dShare;		// (what evalFl leaves out)
		float3 f = evalF( wi );
		const bool apart = fl && ( in->in >= 0 || glowHued() );
		if( fl ) out->glowDye = evalFl( wi ) * ( flRatio * left );		// the glow at lamS
		if( fl && !apart ) f += out->glowDye;
		float3 fflX[3];
		lanesF( wi, f, 0.0f, out->glowFX, fflX );
		bool some = sum3( f ) > 0.0f || ( apart && sum3( out->glowDye ) > 0.0f );
		for( int j = 0; j < nS; j++ ){
			if( fl ) out->glowDyeX[j] = fflX[j] * ( flRatioX[j] * left );
			if( fl && !apart ) out->glowFX[j] += out->glowDyeX[j];
			if( sum3( out->glowFX[j] ) > 0.0f || ( apart && sum3( out->glowDyeX[j] ) > 0.0f ) ) some = true;
		}
		if( !some ) return;
		out->glowWi = wi;
		out->glowF = f;
		out->glowPdfB = in->last ? 0.0f : bs.pdf( wi );
#ifdef MRT_LAMP_ALL
		out->glowS = out->glowR = 0.0f;		// mrt-203: as lampSampled
		const float ci = cosTo( bs, wi, ns );
		if( params.lampAll.numGas > 0 && in->lampHere > 0.0f && ci > 0.0f && cosTo( bs, wi, in->lampG ) > 0.0f
				&& !( in->lampBelow > 0 && surfNarrow( bs.sf, wi ) < in->lampBelow ) ){
			float dens = 1.0f, way;
			if( bs.kind == MAT_HAIR ) way = strandWay( bs, in->lampG, wi, dens );
			else{
				dens = in->lampSurf >= 0 ? surfDens( bs.sf, wi ) : 1.0f;
				way = lampTilt( ci, dot( wi, in->lampG ) );
			}
			out->glowR = lampGasRatio( p, wi, ( bs.kind == MAT_HAIR ? in->lampHere : LAMP_NEAR_TO( in->lampHere, in->nearK, dens ) ) * way );
			if( out->glowR > 0.0f ) out->glowS = lamp::sampledRatio( 1.0f, ci, dens );
		}
#endif
	}
}

#ifdef MRT_LAMP_ALL
// The normals that a path has at a lamp path's vertex which it leaves along c (Scene::lampPath, Normals): with the relief and without
struct LampNormals { float3 n, bare;  bool relief; };
MRT_HD LampNormals lampNormals( float3 n ){ LampNormals a;  a.n = a.bare = n;  a.relief = false;  return a; }
// A lamp path at a surface, where it came along d (Scene::lampPath, the same names). N, B, G: the smooth normal, the relief's and the
//  true face's, on the side it is seen from; even: no relief here
struct LampAt {
	const GpuMaterial* m;
	float3 p, d, N, B, G;
	bool even;
	float gi, si;
	float3 left, f0;		// what the mirror share leaves (RGB); the metal's
	float dShare;			// what a walk leaves the body
	SurfLook about;			// what the maps say there
	thinfilm::Film fl;
	LwFilm lw;
	const LwFilm* film;		// or null
#ifdef MRT_LAMP_SPECTRAL
	float top;				// mrt-202: how much the fuzz takes: its RGB's largest, one number for all lanes, as in tracePath
	float3 fuzz;			// its colour as the camera sees the light in the lanes (laneSeen), of a join
	float3 dye;				// ... and what a dye gives out there, x the body without a colour
	float glows;			// what it gives out at the camera's lanes, over the light that came: a part of the body in all picks
#endif
	__device__ bool sheet( void ) const { return about.kind == surf::SHEET; }
	__device__ bool layer( void ) const { return about.kind == surf::METAL || about.kind == surf::LAYERS; }
};
// (Scene::lampPath normalFrom) the normals from along c, b with the relief as it is seen from there. False: it sees no light of this path
static __device__ __noinline__ bool lampNormalFrom( const LampAt& a, float3 c, float3 b, LampNormals& Nc ){
	Nc.n = b;
	Nc.bare = a.N;
	Nc.relief = blendedOver( b, a.N );
	if( a.sheet() ){ Nc.bare = b;  Nc.relief = false;  return true; }		// (no terminator)
	return dot( c, a.G ) > 0.0f && dot( c, a.N ) > 0.0f && ( !Nc.relief || dot( Nc.n, a.d ) < -1e-6f );
}
// what the terminator leaves there of this path's light: a factor of what it carries, never of a chance or a density
static __forceinline__ __device__ float lampSoftened( const LampAt& a, const LampNormals& Nc ){
	return Nc.relief ? surf::terminator( toLw( Nc.bare ), toLw( Nc.n ), surf::cosBend( toLw( Nc.bare ), toLw( Nc.n ) ), toLw( -a.d ) ) : 1.0f; }
static __forceinline__ __device__ void lampColours( SurfColours& c, const LampAt& a, const SurfLook& k, float3 kd ){
	surfColours( c, k, kd, a.left, a.f0, surfFuzz( *a.m, k, kd ), a.film ); }
// seenFrom: the surface as a camera path along c sees it at a point, for the colours col
static __device__ __noinline__ void lampSeenFrom( Surf& x, const LampAt& a, const SurfLook& k, float3 at, float3 c, const LampNormals& Nc, float3 Gc, const SurfColours& col ){
	surfInit( x, k, surfSide( at, c, Nc.n, Nc.bare, Gc, Nc.relief, false, false ), 0.0f,
#ifdef MRT_LAMP_SPECTRAL
		surfMeans( mean3( fromCols( col.kd ) ), mean3( fromCols( col.ks ) ), a.top ), col );
#else
		surfMeans( mean3( fromCols( col.kd ) ), mean3( fromCols( col.ks ) ), max3( fromCols( col.fuzz ) ) ), col );
#endif
	x.weighIn( surfPlain( *a.m, k, a.left, toLinear( a.m->color ) ), surfTextured( *a.m ) );
}
#ifdef MRT_IMAGE_BODIES
static __device__ __noinline__ bool lampPtsBy( const LampAt& a, const Surf& x, float3 c ){
	Surf::Pass to;
	return dot( c, a.G ) > 0.0f && surfPasses( x, -a.d, to );
}
#endif
// toLight: ... as the path itself draws by it
static __device__ __noinline__ void lampToLight( Surf& x, const LampAt& a, const SurfMeans& means, const SurfColours& col ){
	surfInit( x, a.about, surfSide( a.p, -a.d, a.B, a.N, a.G, !a.even, false, true ), 0.0f, means, col ); }
// f cos toward the camera along c, lit by this path: kd, ks: the body's and the highlight's colours as the camera sees them; dens: Surface::dens
//  theirs (if asked): is the way on toward the light a lamp image point's, by a narrow lobe (Scene::lampPathAs ptsBy)?
static __device__ __noinline__ float3 lampSeenF( const LampAt& a, const SurfLook& k, float3 c, const LampNormals& Nc, float3 kd, float3 ks, float& dens, bool* theirs = nullptr ){
	SurfColours col;
	lampColours( col, a, k, kd );
	col.ks = toCols( ks );
#ifdef MRT_LAMP_SPECTRAL
	col.fuzz = toCols( a.fuzz );
#endif
	Surf x;
	lampSeenFrom( x, a, k, a.p, c, Nc, a.G, col );
	dens = surfDens( x, -a.d );
#ifdef MRT_IMAGE_BODIES
	if( theirs ) *theirs = lampPtsBy( a, x, c );
#endif
#ifdef MRT_LAMP_SPECTRAL
	if( a.dye.x != 0.0f || a.dye.y != 0.0f || a.dye.z != 0.0f )		// (Bsdf::dyeCos)
		return surfF( x, -a.d, col, a.dShare ) + a.dye * ( x.dyed( toLw( -a.d ), a.dShare ) * x.through( toLw( -a.d ) ) );
#endif
	return surfF( x, -a.d, col, a.dShare );
}
// mrt-212: the class of its way toward the camera, along c
static __device__ __noinline__ int lampNarrow( const LampAt& a, const SurfLook& k, float3 c, const LampNormals& Nc, bool* fog = nullptr ){
	SurfColours col;
	lampColours( col, a, k, f3( 1 ) );		// (no colour is in a class)
	Surf x;
	surfInit( x, k, surfSide( a.p, c, Nc.n, Nc.bare, a.G, Nc.relief, false, false ), 0.0f, surfMeans( 1.0f, 0.0f, 0.0f ), col );
	if( fog ) *fog = surfFog( x, -a.d );		// (surface.h FOGGY)
	return surfNarrow( x, -a.d );
}
struct LampDraw { Rng* r;  __device__ float operator()( void ){ return r->uniform(); } };
static __device__ __noinline__ bool lampOnward( const Surf& from, const SurfColours& col, Rng& rng, Surf::Onward& on ){
	LampDraw draw;
	draw.r = &rng;
	return from.onward( draw, col, on );
}
// A lamp path goes on from a surface (Scene::lampPath): out along `out`, its light times w. sN, dens: the cosine and
//  the density of the camera's bounce there toward the lamp; soft: the terminator's, after the roulette
//  cls: the class of the way (surface.h narrowness, mrt-212)
//  pts: asked for by the caller; the lamp images' points go this way too (ptsBy)
//  chained: the caller asks for the class though no join does
//  fog: asked for by the caller; it lets the fog behind it collect (fogTakes)
//  (a spectral scene's w: lampGlossOn)
struct LampStep { float3 out, w;  float sN, dens, soft;  int cls;  bool pts, chained, fog;
#ifdef MRT_LAMP_SPECTRAL
	float top = 1.0f;		// (laneTop)
#endif
};
#ifdef MRT_LAMP_SPECTRAL
enum { LANES_MOST = 8 };		// (lampPathAs MOST) the camera's 4 and as many for the dyes
// mrt-202 (Scene::lampPathAs atLanes, atLane, layerSeen): a metal or layers at the path's wavelengths. body: the reflectance at each; fuzz: the
//  fuzz's colour, RGB; eye: the camera's throughput there; seen: what the way to the camera lets through
struct LampLanes { const float* lam;  float* lane;  const float* body;  const float3* eye;  const float* seen;  float3 fuzz;  int n;  const float* lens = nullptr; };		// (lens: LensJoin::eye, in `seen` too)
// ... the colours at the lanes i, j, k as the three channels, which are apart in all that has no film
//  own: room for the film over a metal of that lane's index (filmByLane); a film asks for one lane alone
struct LaneFilm { thinfilm::Film f;  LwFilm lw; };
static __device__ __noinline__ void lampAtLanes( SurfColours& c, const LampAt& a, const SurfLook& look, const LampLanes& L, int i, int j, int k, LaneFilm& own ){
	const GpuSpectral& S = params.spectral;
	const float3 f0 = f3( specReflectance( S, a.f0, L.lam[i] ), specReflectance( S, a.f0, L.lam[j] ), specReflectance( S, a.f0, L.lam[k] ) );
	const float3 fuzz = look.sheen > 0.0f ? f3( specFuzz( S, L.fuzz, L.lam[i] ), specFuzz( S, L.fuzz, L.lam[j] ), specFuzz( S, L.fuzz, L.lam[k] ) ) : f3( 0 );
	const LwFilm* film = a.film;
	if( film && filmByLane( *a.m ) ){
		own.f = a.fl;
		filmMetalAt( *a.m, f0.x, own.f );
		own.lw.f = &own.f;
		film = &own.lw;
	}
	surfColours( c, look, f3( L.body[i], L.body[j], L.body[k] ), a.left, f0, fuzz, film );
}
// ... f cos toward the camera along c, of the light in the lanes as it sees it; under a film, whose colour is RGB, by one lane
static __device__ __noinline__ float3 lampLayerSeenF( const LampAt& a, const SurfLook& k, float3 c, const LampNormals& Nc, const LampLanes& L, Rng& rng, float& dens ){
	SurfColours col;
	LaneFilm own;
	Surf x;
	float3 sum = f3( 0 );
	if( a.film ){
		float all, here[LANES_MOST];
		for( int k = 0; k < L.n; k++ ) here[k] = L.lane[k] * L.lens[k];		// (of those that this join has)
		const int j = lamp::laneDrawn( here, L.n, rng.uniform(), all );
		dens = 0.0f;
		if( j < 0 ) return sum;
		lampAtLanes( col, a, k, L, j, j, j, own );
		lampSeenFrom( x, a, k, a.p, c, Nc, a.G, col );
		dens = surfDens( x, -a.d );
		return mul( L.eye[j], surfF( x, -a.d, col, a.dShare ) ) * ( all / L.lens[j] * L.seen[j] );
	}
	for( int i = 0; i < L.n; i += 3 ){
		lampAtLanes( col, a, k, L, i, min( i + 1, L.n - 1 ), min( i + 2, L.n - 1 ), own );
		lampSeenFrom( x, a, k, a.p, c, Nc, a.G, col );
		if( i == 0 ) dens = surfDens( x, -a.d );
		const float3 f = surfF( x, -a.d, col, a.dShare );
		for( int j = i; j < L.n && j < i + 3; j++ ) sum = sum + L.eye[j] * ( L.lane[j] * L.seen[j] * comp( f, j - i ) );
	}
	return sum;
}
#endif
// ... from a metal or layers, by their own lobes; kd: the colour there
static __device__ __noinline__ bool lampLayerOn( const LampAt& a, float3 kd, Rng& rng, LampStep& s
#ifdef MRT_LAMP_SPECTRAL
		, const LampLanes& L		// (they take what each is left with, but for s.w)
#endif
		){
	SurfColours col;
	Surf from;
	Surf::Onward on;
#ifdef MRT_LAMP_SPECTRAL
	// (a metal's way has no colour in it, so all lanes go by it; through layers and from a film one goes on, as the camera's)
	LaneFilm own;
	const bool alone = a.film || a.about.kind == surf::LAYERS;
	const int j = alone ? lamp::laneAlone( L.lane, L.n, rng.uniform() ) : 0;
	if( j < 0 ) return false;
	lampAtLanes( col, a, a.about, L, j, alone ? j : min( 1, L.n - 1 ), alone ? j : min( 2, L.n - 1 ), own );
	lampToLight( from, a, surfMeans( mean3( kd ), 0.0f, a.top ), col );
	const Rng same = rng;
	if( !lampOnward( from, col, rng, on ) ) return false;
	float3 w = fromCols( on.w );
	if( !alone ){
		float wk[LANES_MOST + 2] = { w.x, w.y, w.z, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
		for( int i = 3; i < L.n && i < LANES_MOST; i += 3 ){		// (the lanes after the third by the same way: the same random numbers)
			Rng again = same;
			SurfColours more;
			Surf::Onward too;
			lampAtLanes( more, a, a.about, L, i, min( i + 1, L.n - 1 ), min( i + 2, L.n - 1 ), own );
			if( !lampOnward( from, more, again, too ) ) return false;
			for( int k = 0; k < 3; k++ ) wk[i + k] = too.w.c[k];
		}
		w = f3( lamp::lanesTake( L.lane, wk, L.n ) );
		s.top = params.lampSpec.byTop ? lamp::lanesTop( L.lane, wk, L.n, w.x ) : 1.0f;
		if( !( w.x > 0.0f ) ) return false;
	}
#else
	lampColours( col, a, a.about, kd );
	lampToLight( from, a, surfMeans( mean3( kd ), 0.0f, max3( fromCols( col.fuzz ) ) ), col );
	if( !lampOnward( from, col, rng, on ) ) return false;
#endif
	s.out = fromLw( on.o );
	s.cls = params.merge.widest ? surfNarrow( from, s.out ) : 0;
	if( s.fog ) s.fog = surfFog( from, s.out );
	LampNormals No;
	if( !lampNormalFrom( a, s.out, a.B, No ) ) return false;
#ifdef MRT_LAMP_SPECTRAL
	s.w = w;
#else
	s.w = fromCols( on.w );
#endif
	Surf x;
	lampSeenFrom( x, a, a.about, a.p, s.out, No, a.G, col );
	s.sN = a.even ? a.si : -dot( No.n, a.d );
	s.dens = surfDens( x, -a.d );
#ifdef MRT_IMAGE_BODIES
	s.pts = s.pts && lampPtsBy( a, x, s.out );
#endif
	s.soft = a.even ? 1.0f : lampSoftened( a, No );
	return true;
}
// ... from a glossy or waxy surface (mrt-176): through the wax (walk) with chance pWalk, or by the highlight's lobe or the body. wax: the walk's
//  share of the body. In a spectral scene the body's and the highlight's parts of w come apart: w = parts.x x the body's colour + parts.y x
//  what the mirror share leaves + step.w.x x the fuzz's + step.w.y x what a dye gives out (else step.w: with the colours given)
static __device__ __noinline__ bool lampGlossOn( const LampAt& a, float3 kd, float wax, float pMirror, Rng& rng,
		bool& walk, float& pWalk, LampStep& s, float2& parts ){
#ifdef MRT_LAMP_SPECTRAL
	const float aD = mean3( kd ) + a.glows;
#else
	const float aD = mean3( kd );
#endif
	SurfColours col;
	lampColours( col, a, a.about, kd );
	Surf from;
	lampToLight( from, a, surfMeans( aD, mean3( fromCols( col.ks ) ), 0.0f ), col );		// (by the texture's colour, not the material's)
	pWalk = wax > 0.0f ? fminf_( 0.85f, wax * from.wD / ( from.wS + from.wD ) ) : 0.0f;
	walk = pWalk > 0.0f && rng.uniform() < pWalk;
	if( walk ) return true;
	Surf::Onward on;
	if( !lampOnward( from, col, rng, on ) ) return false;
	s.out = fromLw( on.o );
	s.cls = params.merge.widest || s.chained ? surfNarrow( from, s.out ) : 0;
	if( s.fog ) s.fog = surfFog( from, s.out );
	LampNormals No;
	if( !lampNormalFrom( a, s.out, a.B, No ) ) return false;
	// (seen from behind the relief's normal: the highlight's lobe is there, but never drawn from this side. tracePath: the same)
	if( No.relief && dot( No.n, s.out ) <= 0.0f ) return false;
	const float pdf = ( 1.0f - pMirror ) * ( 1.0f - pWalk ) * on.q;
	if( !( pdf > 0.0f ) ) return false;
	Surf x;
	lampSeenFrom( x, a, a.about, a.p, s.out, No, a.G, col );
	s.dens = surfDens( x, -a.d );
#ifdef MRT_IMAGE_BODIES
	s.pts = s.pts && lampPtsBy( a, x, s.out );
#endif
	s.sN = a.even ? a.si : -dot( No.n, a.d );
	const float over = dot( s.out, a.G ) / ( a.gi * pdf );
#ifdef MRT_LAMP_SPECTRAL
	{
		SurfColours one = col;
		one.kd = toCols( f3( 1, 0, 0 ) );
		one.ks = toCols( f3( 0, a.about.ks, 0 ) );
		one.fuzz = toCols( f3( 0, 0, 1 ) );
		const Surf::C part = x.plainF( toLw( -a.d ), one, a.dShare );
		parts = make_float2( part.c[0] * over, part.c[1] * over );
		s.w = f3( part.c[2] * over, x.dyed( toLw( -a.d ), a.dShare ) * over, 0 );		// (the caller makes w, of the lanes)
	}
#else
	s.w = fromCols( x.plainF( toLw( -a.d ), col, a.dShare ) ) * over;
#endif
	s.soft = a.even ? 1.0f : lampSoftened( a, No );
	return true;
}
// where the camera's walk goes in, at a point of normals n and g seen from along c: what gets under the highlight there (Surface::under),
//  and the pick of all that is not the body (pS: Surface::pOwnAll)
static __device__ __noinline__ float lampUnder( const LampAt& a, const SurfLook& k, float3 kd, float3 at, float3 n, float3 g, float3 c, float& pS ){
	SurfColours col;
	lampColours( col, a, k, kd );
	Surf in;
	lampSeenFrom( in, a, k, at, c, lampNormals( n ), g, col );
	pS = in.pOwnAll;
	return in.under();
}
#endif

#ifdef MRT_NEAR
// ---- mrt-212 (path.cc, near_join.h): the camera's first point x1, of a surface or the fog, joined to a lit place of this pass by one shadow
//  ray. All of it in a continuation callable (SBT callable 4), as a surface's direct light is: its rays are not tracePath's ----
// Scene::placeSeen: the place's surface as x1 has it, seen along c from there
struct PlaceSeen { float3 f;  float dens;  int cls;  bool passes, foggy;
#ifdef MRT_LAMP_SPECTRAL
	float lane[4];		// (spectra) the place's light at the camera's lanes, x its f there over `f`
#endif
};
#ifdef MRT_LAMP_SPECTRAL
//  (as Scene::placeSeen with lam) light: the place's at the camera's n lanes, whose wavelengths are lam
static __device__ __noinline__ void placeLanesF( const GpuPlace& h, LampAt& A, float3 c, const LampNormals& Nc, const float* lam, const float* light, int n, Rng& rng, PlaceSeen& o ){
	const GpuSpectral& S = params.spectral;
	const GpuMaterial& m = *A.m;
	const int refl = S.mat[h.surf].refl;
	const GpuFluor* fl = params.lampSpec.dyes >= 0 && ( m.kind == MAT_PHONG || m.kind == MAT_CLOTH ) && S.mat[h.surf].fluor >= 0 ? &S.fluors[S.mat[h.surf].fluor] : nullptr;
	const float3 fuzz = surfFuzz( m, A.about, h.kd );
	float body[4], left[4];
	for( int k = 0; k < n; k++ ){
		left[k] = 1.0f - specReflectance( S, f3( 1 ) - A.left, lam[k] );
		body[k] = ( refl >= 0 ? curveAt( S.pool + refl, lam[k] ) : specReflectance( S, h.kd, lam[k] ) ) * left[k];
		if( fl ) body[k] *= 1.0f - fluorAbsorb( S, *fl, lam[k] );
		o.lane[k] = 0.0f;
	}
	A.top = max3( fuzz );
	A.fuzz = A.dye = f3( 0 );
	o.f = f3( 1 );
	if( h.owed == PLACE_DYE ){		// (what a dye gives out goes by the body alone, whatever colour that has)
		A.dye = f3( 1 );
		const float by = lampSeenF( A, A.about, c, Nc, f3( 0 ), f3( 0 ), o.dens ).x;
		for( int k = 0; k < n; k++ ) o.lane[k] = light[k] * by;
		return;
	}
	const LampLanes L = { lam, nullptr, body, nullptr, nullptr, fuzz, n };
	SurfColours col;
	LaneFilm own;
	Surf x;
	if( A.film ){		// (its colour is RGB: one lane, lampLayerSeenF)
		float all;
		const int j = lamp::laneDrawn( light, n, rng.uniform(), all );
		o.dens = 0.0f;
		if( j < 0 ) return;
		lampAtLanes( col, A, A.about, L, j, j, j, own );
		lampSeenFrom( x, A, A.about, A.p, c, Nc, A.G, col );
		o.dens = surfDens( x, -A.d );
		o.f = surfF( x, -A.d, col, A.dShare );
		o.lane[j] = all;
		return;
	}
	for( int i = 0; i < n; i += 3 ){		// (three lanes as the three channels)
		const int j = min( i + 1, n - 1 ), k = min( i + 2, n - 1 );
		float3 f;
		if( A.layer() ){
			lampAtLanes( col, A, A.about, L, i, j, k, own );
			lampSeenFrom( x, A, A.about, A.p, c, Nc, A.G, col );
			if( i == 0 ) o.dens = surfDens( x, -A.d );
			f = surfF( x, -A.d, col, A.dShare );
		}
		else{
			if( A.about.sheen > 0.0f ) A.fuzz = f3( specFuzz( S, fuzz, lam[i] ), specFuzz( S, fuzz, lam[j] ), specFuzz( S, fuzz, lam[k] ) );
			f = lampSeenF( A, A.about, c, Nc, f3( body[i], body[j], body[k] ), f3( left[i], left[j], left[k] ) * A.about.ks, o.dens );
		}
		for( int l = i; l < n && l < i + 3; l++ ) o.lane[l] = light[l] * comp( f, l - i );
	}
}
#endif
static __device__ __noinline__ bool placeSeen( const GpuPlace& h, float3 c, float time, PlaceSeen& o
#ifdef MRT_LAMP_SPECTRAL
		, const float* lam, const float* light, int n, Rng& rng
#endif
		){
	const GpuMaterial& m = params.materials[h.surf];
	LampAt A;
	A.m = &m;  A.p = h.p;  A.d = h.d;  A.N = h.n;  A.B = h.b;  A.G = h.face;
	A.even = !blendedOver( h.b, h.n );
	A.gi = A.si = 1.0f;		// (not asked here)
	A.left = f3( 1 ) - ( m.kind == MAT_PHONG ? clamp01( m.reflect ) : f3( 0 ) );
	A.f0 = toLinear( m.f0 );
	A.dShare = m.kind == MAT_PHONG && m.sss > 0.0f ? 1.0f - m.sss : 1.0f;
	surfLook( A.about, m, params.shadingPhong != 0, params.lobeTables, h.rough, h.spec, h.bump );
	A.film = A.layer() && surfFilm( m, h.p, time, A.fl ) ? &A.lw : nullptr;
	A.lw.f = &A.fl;
	LampNormals Nc;
	if( !lampNormalFrom( A, c, A.B, Nc ) ) return false;
	if( Nc.relief && !( dot( Nc.n, c ) > 0.0f ) ) return false;		// (from behind the relief's normal no path came from here by a lobe)
	o.passes = false;
	if( h.owed == PLACE_MIRROR ){		// (as the lamp path's own join by it, lampRoughF; it is no surface that collects, so it has no class and stops no fog)
		SurfMirror x;
		glossInit( x, m, Nc.n, c, ggx::glossAlpha( m.gloss ) );
		float p;
		const float f = glossF( x, -h.d, p ) * lampSoftened( A, Nc );
		o.dens = glossDens( x, -h.d );
#ifdef MRT_LAMP_SPECTRAL
		for( int k = 0; k < n; k++ ) o.lane[k] = light[k] * f;
		o.f = f3( 1 );
#else
		o.f = f3( f );
#endif
#ifdef MRT_IMAGE_BODIES
		o.passes = ( h.bits >> PLACE_PTS_AT & PLACE_PTS ) > 0u && ( params.lamp.surf[h.surf].bits & LAMP_IMAGE_MIRROR );
#endif
		o.cls = surf::NOWHERE;  o.foggy = true;
		return f > 0.0f && o.dens > 0.0f;
	}
#ifdef MRT_LAMP_SPECTRAL
	placeLanesF( h, A, c, Nc, lam, light, n, rng, o );
#elif defined( MRT_IMAGE_BODIES )
	const bool pts = ( h.bits >> PLACE_PTS_AT & PLACE_PTS ) > 0u && ( params.lamp.surf[h.surf].bits & LAMP_IMAGE_BODY );
	o.f = lampSeenF( A, A.about, c, Nc, h.kd, A.left * A.about.ks, o.dens, pts ? &o.passes : nullptr );
#else
	o.f = lampSeenF( A, A.about, c, Nc, h.kd, A.left * A.about.ks, o.dens );
#endif
	if( !( o.dens > 0.0f && max3( o.f ) > 0.0f ) ) return false;
	o.cls = lampNarrow( A, A.about, c, Nc, &o.foggy );
	return true;
}
#ifdef MRT_LAMP_SPECTRAL
#define NEAR_BETA beta		// (nearSpec: the lanes)
#define NEAR_LANES , in.lam, light, in.nS + 1, ps.rng
#else
#define NEAR_BETA betaSum()
#define NEAR_LANES
#endif
struct NearIn {
	const Bsdf* bs;			// x1's surface; null: x1 is a point of the fog, of phase g
	PixelSampler* ps;
	float3 p, d, beta;		// d: the camera's ray
	float3 gn, ns, lampG;	// a surface's: its true normal (leave), the shading one and the true one on the camera's side
	float off, g, dShare;
	int med;				// (the fog: what scatters at x1)
	float a, q, roughQ;		// nearChance; the lamp paths' density at x1 (fog: over the phase; matt: lampOn, else lampPc), and for its rough mirror share (0: none)
	int bounces, v, list;	// (list: near_join.h)
#ifdef MRT_IMAGE_BODIES
	const PtsFrom* pts;		// (null: the lamp images' points share nothing here)
#endif
#ifdef MRT_LAMP_SPECTRAL		// mrt-202: the camera's lanes: beta is the first one's, of weight cw0, and nS more follow
	float lam[4], cw0;
	int nS, hero0;
	const float3* betX;
	const float* cwX;
	const SurfColours* colX;	// (null: each has the first one's colours)
#endif
};
struct NearLight { float3 wi, L;  float kF, at, rest;  bool body, rough;		// body, rough: by which of x1's shares
#ifdef MRT_LAMP_SPECTRAL
	float lane[4];			// L at each of the camera's lanes, over L
#endif
};
#ifdef MRT_LAMP_SPECTRAL
static __forceinline__ __device__ void nearSpec( NearIn& in, float lambda, const float* lamX, int nS, int hero0, const float3* betX, const float* cwX, float cw0, const SurfColours* colX ){
	for( int j = 0; j < 4; j++ ) in.lam[j] = j == 0 || j > nS ? lambda : lamX[j - 1];		// (those it has not: as its first, so that no film is asked at 0 nm)
	in.nS = nS;  in.hero0 = hero0;  in.betX = betX;  in.cwX = cwX;  in.cw0 = cw0;  in.colX = colX;
}
static __forceinline__ __device__ bool lampReachesAt( float3 o, float3 d, float dist, int v, float time, const float* lam, float* t, int skip = -1 );
#endif
// Scene::nearJoin, with path.cc's `wants`
static __device__ __noinline__ bool nearJoin( const NearIn& in, NearLight& to ){
	const GpuPlaces& N = params.places;
	const unsigned num = N.num[in.list], from = in.list ? N.num[0] : 0u;
	PixelSampler& ps = *in.ps;
	const float3 x1 = in.p;
	atomicAdd( params.merge.counts + MERGE_NEAR_ASKED, 1ull );
	const unsigned which = N.order[from + (unsigned)( ( ps.rng.next() >> 32 ) * num >> 32 )];
	const GpuPlace& h = N.at[which];
	const int vh = (int)( h.bits & MERGE_V );
	if( (int)( h.bits >> MERGE_MORE_AT ) <= in.bounces + 1 || vh + in.v >= params.maxVertices ) return false;		// (x1's bounce comes before x2's)
	float3 wi = h.p - x1;
	const float d2 = dot( wi, wi ), dist = sqrtf( d2 );
	if( !( dist > 1e-6f ) ) return false;
	wi = wi / dist;
	float cosFace, f2 = 0.0f;
	PlaceSeen seen;
	seen.dens = 1.0f;  seen.cls = 0;  seen.passes = seen.foggy = false;
#ifdef MRT_LAMP_SPECTRAL
	float light[4] = { 0, 0, 0, 0 };		// the place's at the camera's lanes
	{
		const float4 L4 = params.lampSpec.placeLanes[which];
		const float hl[4] = { L4.x, L4.y, L4.z, L4.w };
		const int n = min( params.spectralLanes, 4 );
		for( int j = 0; j <= in.nS; j++ ) light[j] = hl[( in.hero0 + j ) % n];
	}
#endif
	if( h.med == PLACE_SURFACE ){
		cosFace = -dot( wi, h.face );
		if( h.surf >= 0 ){
			if( !placeSeen( h, -wi, ps.time, seen NEAR_LANES ) || ( ( h.bits & PLACE_CHAINED ) && seen.cls == 0 ) ) return false;		// (chained: the chain's)
			cosFace = fabsf( cosFace );		// (a sheet is seen from both sides)
		}
		else if( !( cosFace > 0.0f && dot( wi, h.n ) < 0.0f ) ) return false;
	}
	else{
		f2 = phaseHG( -dot( wi, h.n ), mediumG( h.med ) );		// (the light goes along n, then along -wi)
		cosFace = PI * f2;
	}
	// may x1 be joined that way: is it the first surface of the lowest class (surface.h narrowness)? point: in a marked cell the lamp images' find
	bool point = false;
	to.body = true;  to.rough = false;
	if( in.bs ){
		const int past = (int)( h.bits >> PLACE_PAST_AT & 31u );
		const int cls = h.med != PLACE_SURFACE ? past : h.surf < 0 ? 0 : min( seen.cls, past );		// (the fog has no class of its own; matt: 0)
		const bool foggy = ( h.bits & PLACE_FOGGED ) && ( h.med != PLACE_SURFACE || seen.foggy );		// (do all behind x1 let the fog there collect it? If x1 does too, it is the fog's)
		to.body = in.q > 0.0f && !( params.merge.widest && surfNarrow( in.bs->sf, wi ) > cls ) && !( foggy && surfFog( in.bs->sf, wi ) );
		to.rough = in.roughQ > 0.0f && !( params.merge.widest && glossNarrow( in.bs->glossy, wi ) > cls ) && !( foggy && glossFog( in.bs->glossy, wi ) );
#ifdef MRT_IMAGE_BODIES
		if( in.pts && seen.passes ) point = ptsOwn( in.bs->sf, *in.pts, wi, vh, (int)( h.bits >> PLACE_PTS_AT & PLACE_PTS ) );		// (its pts + 1)
#endif
		if( !( to.body || to.rough ) ) return false;
	}
	to.at = nearAt( x1, h.p, cosFace * seen.dens );
	if( !( to.at > 0.0f ) ) return false;
	// what stops the camera's bounce on that way: any lamp (a traced one: below)
	for( int i = 0; i < params.numStops; i++ ){
		const GpuLight& Lt = params.lights[i];
		float tl;
		if( !Lt.traced && lightHitBy( Lt, x1, wi, tl ) && tl < dist && lightEmitsToward( Lt, x1 ) ) return false;
	}
	const float3 o = in.bs ? leave( x1, in.gn, wi, in.off ) : x1;
	float3 ws, tr = f3( 1 );
	const float ts = shadowToward( o, h.p, ws );
	if( !( ts > 0.0f ) ) return false;
	float tl;
	bool front;
	// (the shadow ray goes through one that it ends at, or close by: it is made for rays aimed at a lamp)
	if( params.numTraced > 0 && nearestTracedLight( params, o, ws, 0.0f, ts, tl, front ) >= 0 ) return false;
#ifdef MRT_LAMP_SPECTRAL
	if( !lampReachesAt( o, ws, ts, vh + in.v, ps.time, in.lam, to.lane ) ) return false;		// (point: never, no lamp image goes by a highlight there)
	for( int j = 0; j <= in.nS; j++ ) to.lane[j] *= h.med == PLACE_SURFACE && h.surf >= 0 ? seen.lane[j] : light[j];		// (not matt: its f is in it)
#else
	if( !visible( o, ws, ts, -1, tr, ps.time ) ) return false;
	const int panes = panesOn( o, ws, ts, ps.time, tr );		// (lampReaches)
	if( panes < 0 || ( panes && vh + in.v + panes >= params.maxVertices ) ) return false;
	if( point && !panes ){
		to.body = false;
		if( !to.rough ) return false;
	}
#endif
	to.wi = wi;
	to.kF = fabsf( h.kF );
	to.rest = h.kF < 0.0f ? 0.0f : 1.0f;
	float sX = h.sX;
	if( h.bits & PLACE_LIT ){
		if( h.med == PLACE_SURFACE ) sX = sX / seen.dens;
		else{
			sX = f2 > 0.0f ? sX / f2 : 0.0f;
			if( h.owed >= 0 ) sX *= 1.0f + fogLampOver( h.owed, x1, wi, dist, h.med );
		}
	}
	to.rest += fminf_( 1e18f, sX );
	to.L = mul( h.out, tr ) * ( ( h.med == PLACE_SURFACE ? cosFace : f2 ) / d2 * mediaTr( params.media, x1, wi, dist, ps.rng ) * ( (float)num / N.paths ) );
	if( h.med == PLACE_SURFACE && h.surf >= 0 ) to.L = mul( to.L, seen.f );
	return max3( to.L ) > 0.0f && finite3( to.L );
}
// ... its light at x1 over the chance a: f: x1's own part, f cos; p1: its bounce's density toward there; q: the density of the camera's paths
//  there, for the lamp path joined to the eye at x1
static __device__ __noinline__ float nearWeight( const NearLight& to, float a, float p1, float q, int list ){
	const float rc = nearjoin::ratio( a, params.places.K[list], to.kF, p1, to.at );
	return rc > 0.0f ? lamp::share( rc, to.rest + lamp::ratio( lampPaths(), to.kF / PI, 1.0f, 1.0f, q ) ) / a : 0.0f;
}
// the camera's throughput times f( its colours ), summed over the lanes
template<class F> static __forceinline__ __device__ float3 nearSum( const NearIn& in, const NearLight& to, F&& f ){
	const SurfColours* own = in.bs ? &in.bs->col : nullptr;
	float3 c = mul( in.beta, f( own ) );
#ifdef MRT_LAMP_SPECTRAL
	c = c * to.lane[0];
	if( in.nS > 0 ){
		c = c * in.cw0;
		for( int j = 0; j < in.nS; j++ ) c = c + mul( in.betX[j], f( in.colX ? in.colX + j : own ) ) * ( in.cwX[j] * to.lane[j + 1] );
	}
#endif
	return c;
}
extern "C" __device__ void __continuation_callable__near( const NearIn* in, float3* out ){
	NearLight to;
	*out = f3( 0 );
	if( !nearJoin( *in, to ) ) return;
	atomicAdd( params.merge.counts + MERGE_NEAR_LIT, 1ull );
	if( !in->bs ){
		const float f = phaseHG( dot( in->d, to.wi ), in->g );
		const float made = in->med < 0 ? 1.0f + eyeFogGain( LAMP_CAM( in->ps->time ).eye, in->p, to.wi ) : 1.0f;		// (eye_fog.h)
		*out = mul( nearSum( *in, to, []( const SurfColours* ){ return f3( 1 ); } ), to.L ) * ( f * nearWeight( to, in->a, f, in->q * PI * f / made, in->list ) );
		return;
	}
	const Bsdf& bs = *in->bs;
	const float ci = cosTo( bs, to.wi, in->ns ), cg = cosTo( bs, to.wi, in->lampG );
	if( !( ci > 0.0f && cg > 0.0f ) ) return;
	if( to.body ){
		const float dens = surfDens( bs.sf, to.wi );
		*out = mul( nearSum( *in, to, [&]( const SurfColours* c ){ return bs.evalF( to.wi, in->dShare, *c ); } ), to.L ) * nearWeight( to, in->a, dens * ci * INV_PI, in->q * dens * lampTilt( ci, cg ), in->list );
	}
	if( to.rough ){
		const float dens = glossDens( bs.glossy, to.wi );
		float p1;
		const float f1 = glossF( bs.glossy, to.wi, p1 ) * bs.sf.through( toLw( to.wi ) );
		*out = *out + mul( nearSum( *in, to, [&]( const SurfColours* c ){ return fromCols( c->mirror ) * f1; } ), to.L ) * nearWeight( to, in->a, dens * ci * INV_PI, in->roughQ * dens * lampTilt( ci, cg ), in->list );
	}
}
// (Store::nearList; else no draw from it, and no shadow ray)
static __forceinline__ __device__ bool nearList( int l ){ return params.places.K[l] > 0.0f && params.places.num[l] > 0u; }
static __forceinline__ __device__ float3 nearCall( const NearIn& in ){
	float3 c = f3( 0 );
	optixContinuationCall<void, const NearIn*, float3*>( 4, &in, &c );
	return c;
}
#else
extern "C" __device__ void __continuation_callable__near( const void*, float3* ){}		// (gpu_host.cc links one in every program)
#endif

#ifdef MRT_LAMP_ALL
// mrt-193 (path.cc lampMerged, merge.h): the look of a camera path at a surface it sees through glass: the
//  light of every kept hit of the lamp paths within a.rad of a.p, toward the camera, lane by lane (sum[0]: lane 0,
//  then the a.nS secondaries), before 1 / (pi rad^2 x the lamp paths) and the camera's throughput. Each hit weighed
//  as a joined lamp path with a.seen = 1 / (pi rad^2) in the place of the pixel's density. The hit must lie on
//  this surface, lit from the side seen, and the whole path be one the camera's bounces could make (a.room).
//  Returns the hits taken. Its own function, not a piece of tracePath: there it made the first compile much longer.
//
//  The hits of a bucket stand in the order the lamp paths' threads kept them in, which no two runs share. One or
//  two are added as they come (a + b is b + a); three or more are gone through a second time and added in whole
//  steps of their largest term x 2^-40, so the order changes nothing
// a merged hit's light, with the pass's colour weight where neither half has counted it yet (path.cc lightOf). coloured: the camera's has
static __forceinline__ __device__ float3 hitLight( const GpuMergeHit& h, bool coloured ){
	return merge::owesColour( ( h.bits & MERGE_COLOURED ) != 0, coloured ) ? mul( h.power, params.merge.passColour ) : h.power;
}
struct MergeAt {
	float3 p, ns, lampG;		// the point, its shading normal, the true normal on the camera's side
	float rad, seen, eyeD;		// eyeD: p's straight distance from the eye
	float dShare;				// evalF's
	int surf, room, nS;			// room: maxVertices - depth, more than a hit's number on its lamp path
	bool matt, laneSurf;		// matt: lampOn > 0 (else the bounce's density, Surface::dens)
	bool walked;				// where a walk through wax came out (path.cc walkLook): for the counts
	int bounces;				// the camera's path has made so many: only the hits that leave it one more (merge::Hit::more)
	bool rough;					// mrt-207: not of the body but of the rough mirror share (Bsdf::glossy)
	bool own;					// mrt-207, relief: the hits' F is without this surface's tilt (merge.h)
	int below;					// mrt-212 (path.cc): only hits of a way of a lower class than this, and none that a surface behind the hit collects; 0: not asked
	bool later;					// ... at a later surface than x1
	bool foggy;					// ... and all before it, if any, let the fog and the volumes behind collect: so may this one (merge::Hit::fogged)
	bool coloured;				// mrt-203: the camera's path has met dispersive glass (merge_grid.h owesColour)
#ifdef MRT_SECOND
	float leastX2;				// (merge.h, the second look) at x1: how far behind it an x2 lies at least (INF: this is no x1)
	bool x2;					// ... at x2: only the hits that are its own (merge::Hit::deep)
#define MERGE_AT_X1( is ) a.leastX2 = ( is ) && params.merge.second > 0.0f ? params.merge.second * a.eyeD : INF;  a.x2 = false;
#else
#define MERGE_AT_X1( is )
#endif
#ifdef MRT_IMAGE_BODIES
	const PtsFrom* pts;			// the points' ways from here are none of the look's; null: there are none
#endif
#ifdef MRT_LAMP_SPECTRAL
	int hero0;					// mrt-201 (path.cc): the camera's lane j is the pass's wavelength number hero0 + j
#endif
};
static __device__ __noinline__ unsigned mergeLook( const Bsdf& bs, const MergeAt& a, const SurfColours* colX, float3* sum ){
	const GpuMerge& MG = params.merge;
	int lo, hi;
	merge::levelsNear( a.eyeD, a.rad, MG.ref, lo, hi );
	long long whole[4][3] = { { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 } };
	float top = 0.0f, steps = 0.0f;
	unsigned taken = 0, cells = 0, tried = 0;
	for( int j = 0; j < 4; j++ ) sum[j] = f3( 0 );
	for( int round = 0; round < 2; round++ ){
		for( int l = lo; l <= hi; l++ ){
			const float inv = merge::levelInv( MG.inv0, l );
			const long long ax = merge::cellAt( a.p.x - a.rad, inv ), bx = merge::cellAt( a.p.x + a.rad, inv ),
				ay = merge::cellAt( a.p.y - a.rad, inv ), by = merge::cellAt( a.p.y + a.rad, inv ),
				az = merge::cellAt( a.p.z - a.rad, inv ), bz = merge::cellAt( a.p.z + a.rad, inv );
			for( long long z = az; z <= bz; z++ ) for( long long y = ay; y <= by; y++ ) for( long long x = ax; x <= bx; x++ ){
				if( round == 0 ) cells++;
				for( int i = MG.head[merge::bucketOf( x, y, z, l, MG.mask )]; i >= 0; ){
					const GpuMergeHit& h = MG.hits[i];
#ifdef MRT_LAMP_SPECTRAL
					const int at = i;
#endif
					i = h.next;
					if( round == 0 ) tried++;
					// (another cell may share the bucket: a hit is taken in its own cell only)
					if( (int)( h.bits >> MERGE_LEVEL_AT & MERGE_LEVEL ) != l || merge::cellAt( h.p.x, inv ) != x || merge::cellAt( h.p.y, inv ) != y || merge::cellAt( h.p.z, inv ) != z ) continue;
					const float3 to = h.p - a.p;
					if( dot( to, to ) > a.rad * a.rad ) continue;
					if( h.surf != a.surf || (int)( h.bits & MERGE_V ) >= a.room ) continue;
					if( (int)( h.bits >> MERGE_MORE_AT ) <= a.bounces ) continue;
					const float ci = cosTo( bs, h.wi, a.ns );
					if( !( ci > 0.0f && cosTo( bs, h.wi, a.lampG ) > 0.0f ) ) continue;
					if( a.below > 0 && ( a.rough || !a.matt ) ){		// (a rough mirror share: seen first alone, below: over every class)
						const int cls = a.rough ? glossNarrow( bs.glossy, h.wi ) : surfNarrow( bs.sf, h.wi );
						if( cls >= a.below || cls > (int)( h.bits >> MERGE_PAST_AT & 31u ) ) continue;
					}
#ifdef MRT_IMAGE_BODIES
					if( a.pts && !a.rough && h.pts >= 0 && ptsOwn( bs.sf, *a.pts, h.wi, (int)( h.bits & MERGE_V ) - 1, h.pts >> 2 ) ) continue;
#endif
					if( ( h.pts & 2 ) && ( a.rough ? glossFog( bs.glossy, h.wi ) : a.foggy && surfFog( bs.sf, h.wi ) ) ) continue;		// (the fog's)
					if( ( h.pts & 1 ) && !a.rough && surfNarrow( bs.sf, h.wi ) == 0 ) continue;		// (the chain's)
#ifdef MRT_SECOND
					if( a.x2 ? !( h.sX < 0.0f ) : -h.sX >= a.leastX2 && !a.rough && surfNarrow( bs.sf, h.wi ) == 0 ) continue;		// (the second look's, not x1's)
					const float hsX = fmaxf_( h.sX, 0.0f );
#else
					const float hsX = h.sX;
#endif
					const float dens = a.rough ? glossDens( bs.glossy, h.wi ) : a.matt ? 1.0f : surfDens( bs.sf, h.wi );
					if( !( dens > 0.0f ) ) continue;
#ifdef MRT_LAMP_SPECTRAL
					const bool dye = h.pts >> 2 == MERGE_DYE;		// mrt-202: a dye's light goes by the body alone, whose colour is in it
					if( dye && ( a.rough || a.walked ) ) continue;
#endif
					float r = merge::ratio( lampPaths(), fabsf( h.kF ), a.seen, dens );
					if( a.own ){
						const float t = lampTilt( ci, dot( h.wi, a.lampG ) );
						r = t > 0.0f ? r / t : 0.0f;
					}
					if( !( r > 0.0f ) ) continue;
					const float w = lamp::share( r, h.kF < 0.0f ? hsX : 1.0f + hsX );
					// (mrt-102: a lambda-free surface takes lane 0's f)
					float3 e[4];
					bool whole3 = true;
					float f1 = 0.0f;		// the rough mirror share's f cos over R
					if( a.rough ) f1 = glossF( bs.glossy, h.wi, f1 ) * bs.sf.through( toLw( h.wi ) );
					for( int j = 0; j <= a.nS; j++ ){
						if( j > 0 && !a.laneSurf ){ e[j] = e[0];  continue; }
						const SurfColours& col = j ? colX[j - 1] : bs.col;
#ifdef MRT_LAMP_SPECTRAL
						if( dye ) e[j] = hitLight( h, a.coloured ) * ( bs.dyeCos( h.wi ) * a.dShare * w );
						else
#endif
						e[j] = mul( a.rough ? fromCols( col.mirror ) * f1 : bs.evalF( h.wi, a.dShare, col ), hitLight( h, a.coloured ) ) * w;
						// (a term that is no number is left out, as addRadiance leaves it: here it would also make the
						//  largest term, and with it the sum, depend on the order)
						if( !finite3( e[j] ) ) whole3 = false;
					}
#ifdef MRT_LAMP_SPECTRAL
					{		// mrt-201: the hit's light at each lane
						const float4 L4 = params.lampSpec.hitLanes[at];
						const float hl[4] = { L4.x, L4.y, L4.z, L4.w };
						const int n = min( params.spectralLanes, 4 );
						for( int j = 0; j <= a.nS; j++ ){
							e[j] = e[j] * hl[( a.hero0 + j ) % n];
							if( !finite3( e[j] ) ) whole3 = false;
						}
					}
#endif
					if( !whole3 ) continue;
					if( round == 0 ){
						taken++;
						for( int j = 0; j <= a.nS; j++ ){ sum[j] += e[j];  top = fmaxf_( top, max3( e[j] ) ); }
					}
					else
						for( int j = 0; j <= a.nS; j++ ) for( int k = 0; k < 3; k++ )
							whole[j][k] += (long long)( comp( e[j], k ) * steps + 0.5f );
				}
			}
		}
		if( round == 1 || taken < 3 || !( top > 0.0f && top < 1e30f ) ) break;
		steps = 1099511627776.0f / top;		// 2^40 steps to the largest term
		if( steps > 1e30f ) steps = 1e30f;	// (light of no account: coarser steps, still whole)
	}
	if( steps > 0.0f )
		for( int j = 0; j <= a.nS; j++ ) sum[j] = f3( (float)whole[j][0], (float)whole[j][1], (float)whole[j][2] ) / steps;
	if( MG.counts ){
		atomicAdd( MG.counts + MERGE_ASKED, 1ull );
		atomicAdd( MG.counts + MERGE_TAKEN, (unsigned long long)taken );
		atomicAdd( MG.counts + MERGE_CELLS, (unsigned long long)cells );
		atomicAdd( MG.counts + MERGE_TRIED, (unsigned long long)tried );
		if( a.walked ){
			atomicAdd( MG.counts + MERGE_WAX_ASKED, 1ull );
			atomicAdd( MG.counts + MERGE_WAX_TAKEN, (unsigned long long)taken );
		}
		if( a.later ){
			atomicAdd( MG.counts + MERGE_LATER_ASKED, 1ull );
			atomicAdd( MG.counts + MERGE_LATER_TAKEN, (unsigned long long)taken );
		}
#ifdef MRT_SECOND
		if( a.x2 ){
			atomicAdd( MG.counts + MERGE_SECOND_ASKED, 1ull );
			atomicAdd( MG.counts + MERGE_SECOND_TAKEN, (unsigned long long)taken );
		}
#endif
	}
	return taken;
}
// (path.cc frostSeen) the same look at wide rough glass that the camera sees through clear glass: every hit within `rad` on the side of the
//  face that its light came to, with the glass's f and the one density of the bounce and the light samples (frostToward, frostedDens). sum and the
//  two rounds: as mergeLook's
struct FrostSeen {
	float3 p, n, gn, d;			// gn: the true face, outward; d: the camera's ray
	float rad, seen, ior, time, lambda, lamX[3];
	int surf, room, nS, bounces, hero0;
	bool entering, coloured;
};
static __device__ __noinline__ unsigned frostLook( const FrostSeen& a, float3* sum ){
	const GpuMerge& MG = params.merge;
	const GpuMaterial& m = params.materials[a.surf];
	const bool blends = blendedOver( a.n, a.gn ), carved = !( params.lamp.surf[a.surf].bits & LAMP_EVEN );
	int lo, hi;
	merge::levelsNear( length( a.p - MG.eye ), a.rad, MG.ref, lo, hi );
	long long whole[4][3] = { { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 } };
	float top = 0.0f, steps = 0.0f;
	unsigned taken = 0, cells = 0, tried = 0;
	for( int j = 0; j < 4; j++ ) sum[j] = f3( 0 );
	for( int round = 0; round < 2; round++ ){
		for( int l = lo; l <= hi; l++ ){
			const float inv = merge::levelInv( MG.inv0, l );
			const long long ax = merge::cellAt( a.p.x - a.rad, inv ), bx = merge::cellAt( a.p.x + a.rad, inv ),
				ay = merge::cellAt( a.p.y - a.rad, inv ), by = merge::cellAt( a.p.y + a.rad, inv ),
				az = merge::cellAt( a.p.z - a.rad, inv ), bz = merge::cellAt( a.p.z + a.rad, inv );
			for( long long z = az; z <= bz; z++ ) for( long long y = ay; y <= by; y++ ) for( long long x = ax; x <= bx; x++ ){
				if( round == 0 ) cells++;
				for( int i = MG.head[merge::bucketOf( x, y, z, l, MG.mask )]; i >= 0; ){
					const GpuMergeHit& h = MG.hits[i];
#ifdef MRT_LAMP_SPECTRAL
					const int at = i;
#endif
					i = h.next;
					if( round == 0 ) tried++;
					if( (int)( h.bits >> MERGE_LEVEL_AT & MERGE_LEVEL ) != l || merge::cellAt( h.p.x, inv ) != x || merge::cellAt( h.p.y, inv ) != y || merge::cellAt( h.p.z, inv ) != z ) continue;
					const float3 to = h.p - a.p;
					if( dot( to, to ) > a.rad * a.rad ) continue;
					if( h.surf != a.surf || (int)( h.bits & MERGE_V ) >= a.room || (int)( h.bits >> MERGE_MORE_AT ) <= a.bounces ) continue;
					const float cg = dot( h.wi, a.gn );
					if( ( cg > 0.0f ) != ( ( h.pts & 1 ) != 0 ) ) continue;
					int cls;
					bool fog, mirrored;
					const float dens = frostedDens( m, a.p, a.time, a.n, -a.d, h.wi, a.ior, cls, &fog, a.entering );
					if( cls > (int)( h.bits >> MERGE_PAST_AT & 31u ) || ( ( h.pts & 2 ) && fog ) || !( dens > 0.0f ) ) continue;		// (a wider surface behind it collects it, or the fog)
					float pb;
					float3 coat;
					const float f = frostToward( m, a.p, a.time, a.n, -a.d, h.wi, a.ior, a.entering, pb, mirrored, m.film ? &coat : nullptr );
					if( !( f > 0.0f ) || ( blends && !lamp::glassWay( mirrored, dot( a.d, a.gn ), cg ) ) ) continue;
					const float r = merge::ratio( lampPaths(), fabsf( h.kF ), a.seen, dens * ( carved ? lampTilt( dot( h.wi, a.n ), cg ) : 1.0f ) );
					if( !( r > 0.0f ) ) continue;
					const float w = lamp::share( r, h.kF < 0.0f ? h.sX : 1.0f + h.sX );
					float3 e[4];
					bool whole3 = true;
					for( int j = 0; j <= a.nS; j++ ){
						e[j] = hitLight( h, a.coloured ) * ( f * w );
						if( m.film ) e[j] = mul( e[j], frostPart( m, coat, mirrored, j ? a.lamX[j - 1] : a.lambda ) );
#ifdef MRT_LAMP_SPECTRAL
						const float4 L4 = params.lampSpec.hitLanes[at];
						const float hl[4] = { L4.x, L4.y, L4.z, L4.w };
						e[j] = e[j] * hl[( a.hero0 + j ) % min( params.spectralLanes, 4 )];
#endif
						if( !finite3( e[j] ) ) whole3 = false;
					}
					if( !whole3 ) continue;
					if( round == 0 ){
						taken++;
						for( int j = 0; j <= a.nS; j++ ){ sum[j] += e[j];  top = fmaxf_( top, max3( e[j] ) ); }
					}
					else
						for( int j = 0; j <= a.nS; j++ ) for( int k = 0; k < 3; k++ )
							whole[j][k] += (long long)( comp( e[j], k ) * steps + 0.5f );
				}
			}
		}
		if( round == 1 || taken < 3 || !( top > 0.0f && top < 1e30f ) ) break;
		steps = 1099511627776.0f / top;		// 2^40 steps to the largest term
		if( steps > 1e30f ) steps = 1e30f;
	}
	if( steps > 0.0f )
		for( int j = 0; j <= a.nS; j++ ) sum[j] = f3( (float)whole[j][0], (float)whole[j][1], (float)whole[j][2] ) / steps;
	if( MG.counts ){
		atomicAdd( MG.counts + MERGE_ASKED, 1ull );
		atomicAdd( MG.counts + MERGE_TAKEN, (unsigned long long)taken );
		atomicAdd( MG.counts + MERGE_CELLS, (unsigned long long)cells );
		atomicAdd( MG.counts + MERGE_TRIED, (unsigned long long)tried );
	}
	return taken;
}
#ifdef MRT_FOG_RAYS
// mrt-212 (fogRayLook, above; merge_grid.h raySeen). The box is as wide as any ray's radius there: is this hit within that of this ray?
//  Payload 0, 1: the FogLook's address, 2: FogRays::before
extern "C" __global__ void __intersection__fogRay(){
	const GpuMergeHit& h = params.merge.hits[params.fogRays.hit[optixGetPrimitiveIndex()]];
	const float3 o = optixGetObjectRayOrigin(), d = optixGetObjectRayDirection(), v = h.p - o;
	const float t = dot( v, d );
	if( !( t > 0.0f && t < optixGetRayTmax() ) ) return;
	const float3 off = v - d * t;		// (not |v|^2 - t^2: a far point's rounding)
	const float rad = merge::radius( params.merge.coef, __uint_as_float( optixGetPayload_2() ) + t, length( o + d * t - params.merge.eye ) );
	if( dot( off, off ) <= rad * rad ) optixReportIntersection( t, 0, __float_as_uint( rad ) );
}
extern "C" __global__ void __anyhit__fogRay(){
	FogLook& k = *(FogLook*)( (unsigned long long)optixGetPayload_0() << 32 | optixGetPayload_1() );
	const unsigned i = params.fogRays.hit[optixGetPrimitiveIndex()];
	const GpuMergeHit& h = params.merge.hits[i];
	const float t = optixGetRayTmax(), rad = __uint_as_float( optixGetAttribute_0() );
	if( (int)( h.bits >> MERGE_MORE_AT ) > k.in->bounces && (int)( h.bits & MERGE_V ) < k.in->room ){
		const GpuMedia& M = params.media;
		const int med = -2 - h.surf;
		const float f = phaseHG( dot( k.d, h.wi ), mediumG( med ) );
		const float r = merge::ratio( lampPaths(), fabsf( h.kF ), merge::raySeen( rad, lampTr( k.o, k.d, t ) ), lamp::fogDens( f, 1.0f ) );
		if( r > 0.0f ){
			float3 albedo = M.fogColor;
			if( med >= 0 ) albedo = M.volumes[med].albedo;
			Rng draws;		// (what the volumes let by is random: from the hit's own place, not from its turn)
			draws.seed( k.draw, (unsigned long long)__float_as_uint( h.p.x ) << 32 | __float_as_uint( h.p.y ), __float_as_uint( h.p.z ) );
#ifdef MRT_LAMP_SPECTRAL
			const float4 L4 = params.lampSpec.hitLanes[i];
			const float hl[4] = { L4.x, L4.y, L4.z, L4.w };
			const float3 whole = toLinear( albedo );
			float3 seen = f3( 0 );
			for( int j = 0; j < k.in->n; j++ ) seen += mul( k.in->T[j], beerOver( k.glass, t, k.in->lam[j] ) )
				* ( specReflectance( params.spectral, whole, k.in->lam[j] ) * hl[( k.in->hero0 + j ) % min( params.spectralLanes, 4 )] );
#else
			const float3 seen = mul( toLinear( albedo ), beerOver( k.glass, t, 0.0f ) );
#endif
			const float3 e = mul( seen, hitLight( h, k.in->coloured ) )
				* ( f * lamp::share( r, h.kF < 0.0f ? h.sX : 1.0f + h.sX ) * merge::seen( rad ) * mediaTr( M, k.o, k.d, t, draws ) );
			if( finite3( e ) ){
				if( k.round == 0 ){ k.taken++;  k.sum += e;  k.top = fmaxf_( k.top, max3( e ) ); }
				else for( int j = 0; j < 3; j++ ) k.whole[j] += (long long)( comp( e, j ) * k.steps + 0.5f );
			}
		}
	}
	optixIgnoreIntersection();
}
static __device__ __noinline__ float3 fogRayLook( const FogRays& in, const FogAt& at, PixelSampler& ps ){
	FogLook k;
	k.in = &in;  k.o = at.o;  k.d = at.d;  k.glass = at.in;  k.taken = 0;  k.draw = ps.rng.next();
	k.sum = f3( 0 );  k.top = k.steps = 0.0f;
	k.whole[0] = k.whole[1] = k.whole[2] = 0;
	const unsigned long long to = (unsigned long long)&k;
	for( k.round = 0; k.round < 2; k.round++ ){
		unsigned p0 = (unsigned)( to >> 32 ), p1 = (unsigned)to, p2 = __float_as_uint( in.before ), p3 = 0, p4 = 0;
		optixTrace( params.fogRays.tree, at.o, at.d, 0.0f, in.tMax, 0.0f, OptixVisibilityMask( 1 ),
			OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, p0, p1, p2, p3, p4 );
		if( k.round == 1 || k.taken < 3 || !( k.top > 0.0f && k.top < 1e30f ) ) break;
		k.steps = fminf_( 1e30f, 1099511627776.0f / k.top );		// (as in mergeLook)
	}
	if( k.steps > 0.0f ) k.sum = f3( (float)k.whole[0], (float)k.whole[1], (float)k.whole[2] ) / k.steps;
	if( params.merge.counts ){
		atomicAdd( params.merge.counts + MERGE_RAYS_ASKED, 1ull );
		atomicAdd( params.merge.counts + MERGE_RAYS_TAKEN, (unsigned long long)k.taken );
		atomicAdd( params.merge.counts + MERGE_LATER_ASKED, 1ull );
		atomicAdd( params.merge.counts + MERGE_LATER_TAKEN, (unsigned long long)k.taken );
	}
	return k.sum * ( 1.0f / params.merge.paths );
}
#endif
// mrt-203: the same at a point p of the fog (med -1) or volume med seen through glass, the camera's ray having come along d;
//  g: its phase function's, a.seen: merge::fogSeen. The sum: f x power x weight, the same for every lane; in a spectral scene each hit's
//  as the lanes T (a.nS + 1 of them: the camera path's light in each) see it
static __device__ __noinline__ float3 mergeFogLook( const MergeAt& a, float3 d, float g
#ifdef MRT_LAMP_SPECTRAL
		, const float3* T
#endif
		){
	const GpuMerge& MG = params.merge;
	int lo, hi;
	merge::levelsNear( a.eyeD, a.rad, MG.ref, lo, hi );
	long long whole[3] = { 0, 0, 0 };
	float top = 0.0f, steps = 0.0f;
	unsigned taken = 0, cells = 0, tried = 0;
	float3 sum = f3( 0 );
	for( int round = 0; round < 2; round++ ){
		for( int l = lo; l <= hi; l++ ){
			const float inv = merge::levelInv( MG.inv0, l );
			const long long ax = merge::cellAt( a.p.x - a.rad, inv ), bx = merge::cellAt( a.p.x + a.rad, inv ),
				ay = merge::cellAt( a.p.y - a.rad, inv ), by = merge::cellAt( a.p.y + a.rad, inv ),
				az = merge::cellAt( a.p.z - a.rad, inv ), bz = merge::cellAt( a.p.z + a.rad, inv );
			for( long long z = az; z <= bz; z++ ) for( long long y = ay; y <= by; y++ ) for( long long x = ax; x <= bx; x++ ){
				if( round == 0 ) cells++;
				for( int i = MG.head[merge::bucketOf( x, y, z, l, MG.mask )]; i >= 0; ){
					const GpuMergeHit& h = MG.hits[i];
#ifdef MRT_LAMP_SPECTRAL
					const int at = i;
#endif
					i = h.next;
					if( round == 0 ) tried++;
					if( (int)( h.bits >> MERGE_LEVEL_AT & MERGE_LEVEL ) != l || merge::cellAt( h.p.x, inv ) != x || merge::cellAt( h.p.y, inv ) != y || merge::cellAt( h.p.z, inv ) != z ) continue;
					const float3 to = h.p - a.p;
					if( dot( to, to ) > a.rad * a.rad || h.surf != a.surf || (int)( h.bits & MERGE_V ) >= a.room || (int)( h.bits >> MERGE_MORE_AT ) <= a.bounces ) continue;
					const float f = phaseHG( dot( d, h.wi ), g ), r = merge::ratio( lampPaths(), fabsf( h.kF ), a.seen, lamp::fogDens( f, 1.0f ) );
					if( !( r > 0.0f ) ) continue;
					float3 e = hitLight( h, a.coloured ) * ( f * lamp::share( r, h.kF < 0.0f ? h.sX : 1.0f + h.sX ) );
#ifdef MRT_LAMP_SPECTRAL
					{
						const float4 L4 = params.lampSpec.hitLanes[at];
						const float hl[4] = { L4.x, L4.y, L4.z, L4.w };
						const int n = min( params.spectralLanes, 4 );
						float3 seen = f3( 0 );
						for( int j = 0; j <= a.nS; j++ ) seen += T[j] * hl[( a.hero0 + j ) % n];
						e = mul( e, seen );
					}
#endif
					if( !finite3( e ) ) continue;
					if( round == 0 ){ taken++;  sum += e;  top = fmaxf_( top, max3( e ) ); }
					else for( int k = 0; k < 3; k++ ) whole[k] += (long long)( comp( e, k ) * steps + 0.5f );
				}
			}
		}
		if( round == 1 || taken < 3 || !( top > 0.0f && top < 1e30f ) ) break;
		steps = fminf_( 1e30f, 1099511627776.0f / top );		// (as above)
	}
	if( steps > 0.0f ) sum = f3( (float)whole[0], (float)whole[1], (float)whole[2] ) / steps;
	if( MG.counts ){
		atomicAdd( MG.counts + MERGE_ASKED, 1ull );
		atomicAdd( MG.counts + MERGE_TAKEN, (unsigned long long)taken );
		atomicAdd( MG.counts + MERGE_CELLS, (unsigned long long)cells );
		atomicAdd( MG.counts + MERGE_TRIED, (unsigned long long)tried );
	}
	return sum;
}
#endif

// mrt-160 (path.cc lampWeight): the path tracer's share of lamp light that the lamp paths
//  bring too, met along d at y (normal ny, lampDensity pA); q: tracePath's lampQ
static __device__ __noinline__ float lampWeight( float3 y, float3 ny, float3 d, float pA, float q LAMP_ARG( int li ) ){
	const float cosL = -dot( ny, d );
	if( !( pA > 0.0f && cosL > 0.0f ) ) return 1.0f;
	const GpuLamps& P = params.lamp;
#ifdef MRT_LAMP_ALL
	return 1.0f / ( 1.0f + lamp::ratio( lampPaths(), pA, lampPdfFrom( y, -d, cosL, li ), cosL, q ) );
#else
	return 1.0f / ( 1.0f + lamp::ratio( (float)P.cam.w * P.cam.h, pA, lamp::aimPdf( P.targets, P.numTargets, y, -d ), cosL, q ) );
#endif
}
#ifdef MRT_LAMP_ALL
// mrt-180 (path.cc lampWeight3): the same after a bounce that is not a mirror's: the light samples share it
//  too, s times as many (lamp::sampledRatio); w: its weight where no lamp path brings it
static __device__ __noinline__ float lampWeight3( float3 y, float3 ny, float3 d, float pA, float q, float s, float w, int li ){
	const float cosL = -dot( ny, d );
	if( !( pA > 0.0f && cosL > 0.0f ) ) return w;
	return 1.0f / ( 1.0f + s + lamp::ratio( lampPaths(), pA, lampPdfFrom( y, -d, cosL, li ), cosL, q ) );
}
// mrt-203 (path.cc lampSampledAt): lamp::sampledRatio with what the fog lets by from o along d to the lamp, dist away, and
//  after a scattering in the fog (at; null: none) the equi-angular draw's samples about light li
static __device__ __noinline__ float lampSampledAt( float pl, float cosI, float dens, float3 o, float3 d, float dist, int li, const FogAt* at ){
	if( params.media.fog ) dens *= lampFogTr( o, d, dist );
	const float s = lamp::sampledRatio( pl, cosI, dens );
	return at && at->on ? s * ( 1.0f + fogLampOver( li, at->from, at->d, at->before + at->t, at->med ) ) : s;
}
#endif

// Scene::tracePath, the GPU's part of it (see the top)
//  mrt-85 (path.cc): camSplit gets the radiance gathered before the path's first
//  dispersive refraction, camDirect an emitter's the camera ray sees directly.
//  mrt-92: D = GlareDirect in the glare raygens only (camDirectPdf); the others keep
//  float3, and the code they had (a new parameter moved old scenes' images before)
// mrt-102 (scene.h PathLanes): the traced camera's wavelengths as path lanes, lane k's
//  wavelength, throughput and contribution weight (wLane[k] / the camera's weight)
#ifdef MRT_LAMP_SPECTRAL
// mrt-202 (merge.h): one of the pass's wavelengths, x in 0..1 picking which; hero0: its number
static __forceinline__ __device__ float passHero( float x, int& hero0 ){
	const int n = max( 1, min( params.spectralLanes, 4 ) );
	hero0 = min( n - 1, (int)( x * n ) );
	return optics::heroU( params.lampSpec.passU, hero0 * optics::HERO_N / n );
}
#endif
struct CamLanes { int n; float lam[4]; float3 beta[4]; float cw[4]; float lone;		// lone (mrt-202): what the hero alone counts instead of 1
#ifdef MRT_LAMP_SPECTRAL
	int hero0;		// (scene.h PathLanes)
#endif
};
template<class D = float3>
static __device__ float3 tracePath( float3 o, float3 d, float camDirLen, float time, PixelSampler& ps, Aov& aov,
		RayDiffG rd, float camLambda, float3 camBeta, float3* camSplit = nullptr, D* camDirect = nullptr,
		const CamLanes* camLanes = nullptr ){
	constexpr bool GLARE = IsGlareDirect<D>::v;
	ps.time = time;
	const int maxBounces = params.maxBounces, maxVertices = params.maxVertices;
	float3 L = f3( 0 ), beta = f3( 1 );
	// mrt-102, hero-wavelength sampling (path.cc, scene.h PathLanes): lane 0 (the hero) is
	//  lambda and beta, and every expression on them is as it was, so with one lane this
	//  is the single-wavelength tracer. nS secondary lanes j (wavelength lamX[j] =
	//  lane j + 1) with throughputs betX and contribution weights cwX, the hero's cw0.
	//  Every sampling decision is shared and no pdf depends on the wavelength, so each
	//  lane's weight is its own f / pdf; where a pdf would (dispersion, the subsurface walk,
	//  layered materials) the others end (nS = 0) and the hero goes on alone, x 1. Past a dye's
	//  re-emission each goes on at a source wavelength of its own (mrt-202). Code for the secondaries runs only when nS > 0
	int nS = 0;
	float lamX[3] = { 0.0f, 0.0f, 0.0f }, cwX[3] = { 0.0f, 0.0f, 0.0f }, cw0 = 1.0f;
	float3 betX[3] = { f3( 0 ), f3( 0 ), f3( 0 ) };
	float lone = 1.0f;		// mrt-202: what the hero counts once it is alone (lamp_draw.h loneLane)
	// the throughput a lambda-free radiance X reaches the camera with: sum_k cw_k beta_k
	auto betaSum = [&]() -> float3 {
		if( nS == 0 ) return beta;
		float3 b = beta * cw0;
		for( int j = 0; j < nS; j++ ) b = b + betX[j] * cwX[j];
		return b;
	};
	// mrt-185 (path.cc plainSum): that throughput as the surfaces left it, for the roulette: the
	//  wavelength's own factor out of it. plain0: the hero's (a dye changes it); 1: off
	const bool lampDrawn = params.spectral.draw >= 0, dyeDrawn = lampDrawn && !params.spectral.eye;		// dyeDrawn: a dye's wavelengths too
	float plain0 = 1.0f, plainX[3] = { 1.0f, 1.0f, 1.0f };
	auto terminateSecondary = [&](){
		if( nS > 0 && lone != 1.0f ){ beta = beta * lone;  plain0 = plain0 / lone; }
		nS = 0;
	};
	// the hero for what counts it alone, whatever the others do after (path.cc)
	auto heroBeta = [&]() -> float3 { return nS > 0 && lone != 1.0f ? beta * lone : beta; };
	auto plainSum = [&]() -> float3 {
		if( !lampDrawn ) return betaSum();
		if( nS == 0 ) return beta * plain0;
		float3 b = beta * ( cw0 * plain0 );
		for( int j = 0; j < nS; j++ ) b = b + betX[j] * ( cwX[j] * plainX[j] );
		return b;
	};
	auto plainBeta = [&]() -> float3 { return lampDrawn ? beta * plain0 : beta; };
	// path.cc lastVertex: no vertex left after this one; the safety limit's are counted
	auto lastVertex = [&]( int depth ) -> bool {
		if( depth + 1 < maxVertices ) return false;
		if( params.cutPaths ){
			atomicAdd( params.cutPaths, 1u );
			atomicAdd( params.cutLeft, max3( plainSum() ) );
		}
		return true;
	};
	// the secondaries' throughput x= f (lambda-free) or x= s (lane 0 keeps its own line)
	auto mulX = [&]( float3 f ){ for( int j = 0; j < nS; j++ ) betX[j] = mul( betX[j], f ); };
	auto scaleX = [&]( float s ){ for( int j = 0; j < nS; j++ ) betX[j] = betX[j] * s; };
	int bounces = 0;
	bool specular = true;		// the last bounce was a mirror (the camera counts)
	bool eyeClear = true;		// mrt-206 (path.cc): from the eye to this ray sharp mirrors and glass alone
	float pdfPrev = 0.0f;
	float3 pPrev = o;
	int skip = -1;				// hair: the segment the path scatters from (hairSkip)
	// thin-walled sheets (thin_film.h): the distance crossed since pPrev through
	//  them, and how many the path has crossed (each took a `depth`)
	float tShell = 0.0f;
	//  (mrt-211: shellRun: how many since pPrev)
	int shellHops = 0, shellRun = 0;
	// dispersion: the path's wavelength (nm), picked at its first dispersive glass; 0 = RGB.
	//  A spectral scene (spectral.h) picks it at the camera, and the throughput starts
	//  as w(lambda) / pdf x k x W(lambda)
	float lambda = 0.0f;
	// mrt-203, Beer's law (glass_in.h, path.cc GlassList): the glasses the path is in; beerIn: over a stretch of length t in g (-1: none)
	GlassIn inside = glassAround( o, ps.time );
#ifdef MRT_IMAGE_PLAIN
	// path.cc's eyeT and eyeKept, which are asked only where the points go by bodies, or by a mirror under relief, whose terminator is in the
	//  throughput and in no weight, or with spectra (else the throughput says them: eyeLit). ptsLam: imageTopP's wavelength
#ifdef MRT_LAMP_SPECTRAL
	const bool ptsOn = params.lampSeen.on;
	auto ptsLam = [&]() -> float { return 0.0f; };
#else
	const bool ptsOn = params.lampSeen.on && params.lampSeen.mirror && ( params.lampSeen.bodies || params.lampSeen.maps );
	auto ptsLam = [&]() -> float { return params.lampSeen.disperses ? lambda : 0.0f; };
#endif
	float eyeKept = 1.0f;
	float3 eyeT = f3( 1 );
#endif
#ifdef MRT_IMAGE_BODIES
	// path.cc's ptsLen (-1: no way of the points past a body), ptsE, ptsP, eyeLobe there
	int ptsLen = -1;
	bool ptsLobe = false;
	float ptsE = 0.0f, ptsP = -1.0f;
#endif
	auto beerIn = [&]( int g, float t ){
		if( g < 0 ) return;
#ifdef MRT_IMAGE_PLAIN
		if( ptsOn ) eyeT = mul( eyeT, beerOver( g, t, 0.0f ) );
#endif
		beta = mul( beta, beerOver( g, t, lambda ) );
		for( int j = 0; j < nS; j++ ) betX[j] = mul( betX[j], beerOver( g, t, lamX[j] ) );
	};
	// caustic photon map: looked up at the first diffuse vertex; from a diffuse
	//  bounce there, light reached through glass or a mirror is the map's
	bool causticLooked = false, causticCovered = false;
	// mrt-108 (path.cc causticDrop): with LaunchParams::causticFallback the map holds
	//  only light whose chain met a photonFallback caster (causticFb). mrt-207: causticOnly: one that lamp paths refuse too.
	//  Else the light is theirs and the bounce's, but from a lamp that they do not start from (pA 0, Scene::lampDensity)
	bool causticFb = false, causticOnly = false;
	auto causticDrop = [&]( float pA ) -> bool { return causticCovered && specular && ( !params.causticFallback || causticOnly || ( causticFb && !( pA > 0.0f ) ) ); };
	// traced caustics (path.cc): from a vertex where mneeDirect ran (mneeHere), the light
	//  reached through exactly such a chain is its: tracked while the path follows one
	//  (mneeLen vertices so far, mneeR a mirror); mrt-156: if the solver took it
	//  (mneeTakes), from where it began (mneeFrom) through the glass it met first
	bool mneeTrack = false, mneeR = false;
	bool mneeWide = false, mneeFlat = false, mneeFaint = false;		// (path.cc) it began at a surface wide for it; its mirror is CHAIN_FLAT, and CHAIN_FAINT
	int mneeLen = 0, mneeSurf = -1;
	MneeFrom mneeFrom = { f3( 0 ), f3( 0 ), true, 0 };
	// mrt-160, paths from the lamps (path.cc LampTrack): q > 0: one may make this path too so
	//  far; first: no vertex yet; glass: the last vertex is glass they aim at
	bool lampFirst = params.lamp.on != 0, lampGl = false;
	float lampQ = 0.0f;
#ifdef MRT_LAMP_ALL
	// mrt-180 (LampTrack::deep, cosI, dens): the last vertex is matt, glossy or wax and not the first;
	//  there, the bounce's cosine and density. lampGl: or it is a sharp mirror
	bool lampDeep = false;
	float lampCos = 0.0f, lampDens = 1.0f;
	// mrt-212 (LampTrack::cls): the class of the surface that collects this path's lamp paths so far; 0: it is wide, or there is none
	int lampCls = 0;
	bool lampFoggy = false;		// mrt-212 (path.cc lt.foggy): the fog and the volumes behind collect the lamp paths where this path scatters next
#ifdef MRT_SECOND
	// (path.cc Second) the second look (merge.h). x2On: the path left x1 wide, x2Len ago, and looks at a matt x2 at least x2Least
	//  away; x2Done: it has, and what no light sample can bring has its weight from there: times x2Ratio, the density at x2 over the one at x1
	bool x2On = false, x2Done = false;
	float x2Len = 0.0f, x2Least = 0.0f, x2Ratio = 1.0f;
#define LAMP_Q_X2 ( x2Done ? lampQ * x2Ratio : lampQ )
#else
#define LAMP_Q_X2 lampQ
#endif
#ifdef MRT_NEAR
	// mrt-212 (path.cc NearFrom): x1, the path's first point, was joined to a lit place; nearK: nearjoin::from()
	float nearK = 0.0f;
	float3 nearX1 = f3( 0 );
#define NEAR_HERE ( nearK > 0.0f && pPrev.x == nearX1.x && pPrev.y == nearX1.y && pPrev.z == nearX1.z )		// (the last vertex is x1)
#endif
#define LAMP_MET ( ( specular ? lampGl : lampDeep ) && lampQ > 0.0f )
// a lamp path's share (Scene::lampPath: part). one: 0 from a light without a size (mrt-203): with r 0 it would be 0 / 0
#define LAMP_PART( r ) ( r > 0.0f ? lamp::share( r, one + sX ) : 0.0f )
#else
#define LAMP_MET ( lampGl && lampQ > 0.0f )
#define LAMP_Q_X2 lampQ
#endif
#ifdef MRT_RUN_SWITCHES
#define LAMP_ALL_GLOSS && params.lampAll.gloss
#ifdef MRT_LAMP_SPECTRAL
#define LAMP_NO_DYE( fl ) true		// mrt-202: at a dye too (with `--lamp-lanes off` its LAMP_ bits are 0)
#define LAMP_HAS_BODY( aD ) ( ( aD ) > 0.0f || ( bits & LAMP_BODY ) )		// mrt-202 (lamp_paths.cc lampAnyBody)
#else
#define LAMP_NO_DYE( fl ) ( !( fl ) )
#define LAMP_HAS_BODY( aD ) ( ( aD ) > 0.0f )
#endif
#else
#define LAMP_ALL_GLOSS
#define LAMP_NO_DYE( fl ) ( !( fl ) )
#define LAMP_HAS_BODY( aD ) ( ( aD ) > 0.0f )
#endif
#ifdef MRT_MESH_JOIN
	// (path.cc): eyeLen: glass surfaces from the camera on, nothing else yet (-1: something
	//  else). eyeFar: the path's first matt vertex was seen by way of them, and merged at (merge_here.cuh);
	//  farAsk: not merged yet, and lampQ, lampOn and lampPc are still without the merge's density
	const float3 camD = d;		// (mrt-182 imageWeight)
	int eyeLen = 0;
	float eyeDist = 0.0f;		// mrt-193 (path.cc): the path's length through that glass, up to its last surface
	// mrt-193 (path.cc eyeMirror): this bit in eyeLen: one of them was no glass but a sharp mirror share, which is
	//  glass to the look (merge_here.cuh) and to nothing else: no points (mrt-182) go that way
	//  EYE_LOBE: the last of them was a narrow rough mirror share: what is met straight from there is no point's find (path.cc eyeLobe)
	enum { EYE_MIRROR = 1 << 16, EYE_LOBE = 1 << 17 };
	float eyeK = 1.0f, eyeW = 1.0f;		// mrt-182 (path.cc): camera paths that keep to it, expected; the throughput it comes to a glass with
	bool eyeFar = false, farAsk = false;
	// mrt-202 (path.cc eyeCode): the name of the way so far, through sheets and clear glass alone (lamp_thin.h); 0: by something else, or no marks
	thin::Code eyeCode = params.lampSeen.thinLeaves || params.lampSeen.thinFinds ? thin::START : 0;
#endif
#ifdef MRT_IMAGE_BODIES
	auto ptsMarked = [&]() -> float {
		if( ptsP < 0.0f ) ptsP = imageMarked( camD, ps.camCell TIME_ARG( ps.time ) );
		return ptsP;
	};
	// the weight of the bounce that finds a light by such a way (pl: the light samples' density there); under 0: it is no such way
	auto ptsFind = [&]( float pl ) -> float {
		return ptsLen > 0 && eyeK > 0.0f && !ptsLobe && ptsMarked() > 0.0f ? ptsShare( eyeK, ptsE * pl, eyeKept, ptsP, eyeK ) : -1.0f; };
#endif
#ifdef MRT_IMAGE_PLAIN
#define PTS_KEPT( x ) ( ptsOn ? eyeKept : ( x ) )
#elif defined( MRT_MESH_JOIN )
#define PTS_KEPT( x ) ( x )
#endif
#ifdef MRT_LAMP_SPECTRAL
	int hero0 = 0;		// mrt-201 (path.cc)
#endif
	const GpuSpectral& S = params.spectral;
	bool splitDone = false;
	if( camDirect ) setDirect( camDirect, f3( 0 ) );
	if constexpr( GLARE ) if( camDirect ) camDirect->pdf = 0.0f;
#ifdef OPT_STAR_SHARES
	if constexpr( GLARE ) if( camDirect ) camDirect->pA = 0.0f;
#endif
	if( camLanes && camLanes->n > 1 ){		// the traced camera's, several (mrt-102)
		lambda = camLanes->lam[0];  beta = camLanes->beta[0];  cw0 = camLanes->cw[0];
		nS = min( camLanes->n, 4 ) - 1;
		for( int j = 0; j < nS; j++ ){
			lamX[j] = camLanes->lam[j + 1];  betX[j] = camLanes->beta[j + 1];  cwX[j] = camLanes->cw[j + 1]; }
		lone = camLanes->lone;
#ifdef MRT_LAMP_SPECTRAL
		hero0 = camLanes->hero0;
#endif
	}
	else if( camLambda > 0.0f ){		// the traced camera's (mrt-76)
		lambda = camLambda;
		beta = camBeta;
#ifdef MRT_LAMP_SPECTRAL
		if( camLanes ) hero0 = camLanes->hero0;
#endif
	}
	else if( S.on ){
		float ul, vl;
		ps.sample2D( 0, PSLOT_LAMBDA, ul, vl );
		const int nA = min( params.spectralLanes, 4 );
		const bool shaped = S.shape >= 0 && nA == 4;
		if( shaped ){		// mrt-202 (path.cc): the hero picked as if its wavelength were drawn without the shape
			float often[4], u0 = ps.stratify ? ul * 0.25f : fmodf( ul, 0.25f );
#ifdef MRT_LAMP_SPECTRAL
			if( params.lampSpec.passU >= 0.0f ) u0 = params.lampSpec.passU;
#endif
			ul = loneU( S, u0, vl, often );
#ifdef MRT_LAMP_SPECTRAL
			hero0 = min( 3, (int)( ( ul - u0 ) * 4.0f + 0.5f ) );
#endif
			lone = 1.0f / often[0];
		}
		// mrt-106: with lanes, stratify the lanes' offset, not the hero's quarter (path.cc)
		else if( nA > 1 && ps.stratify ) ul = optics::heroStratU( ul, vl );
#ifdef MRT_LAMP_SPECTRAL
		// mrt-201 (path.cc): merging: the pass's set, and which of it is the hero this sample's own pick
		const bool passSet = params.lampSpec.passU >= 0.0f;
		if( passSet && !shaped ){
			hero0 = min( nA - 1, (int)( vl * nA ) );
			ul = optics::heroU( params.lampSpec.passU, hero0 );
		}
#endif
		lambda = cameraWavelength( S, params.lambdaW, params.lambdaCdf, ul, beta );
		// mrt-102: the others at u + k / n (camera_optics.h heroU), each an equal share
		if( nA > 1 ){
			nS = nA - 1;
			cw0 = 1.0f / nA;
			for( int j = 0; j < nS; j++ ){
				betX[j] = f3( 1 );
#ifdef MRT_LAMP_SPECTRAL
				if( passSet ) lamX[j] = cameraWavelength( S, params.lambdaW, params.lambdaCdf, optics::heroU( params.lampSpec.passU, ( hero0 + j + 1 ) % nA ), betX[j] );
				else
#endif
				lamX[j] = cameraWavelength( S, params.lambdaW, params.lambdaCdf, optics::heroU( ul, j + 1 ), betX[j] );
				cwX[j] = 1.0f / nA;
			}
		}
	}
	auto plainNow = [&](){		// the camera's (a dye changes them)
		if( !lampDrawn ) return;
		plain0 = specPlain( S, lambda );
		for( int j = 0; j < nS; j++ ) plainX[j] = specPlain( S, lamX[j] );
	};
	plainNow();
	// mrt-202 (path.cc): (the traced camera's, one from the start: its weight is in its throughput)
	if( camLanes && nS == 0 ){ lone = camLanes->lone;  plain0 = plain0 / lone; }
#ifdef MRT_GLASS_SPLIT
	const float lamCam[3] = { lamX[0], lamX[1], lamX[2] };		// mrt-202: a branch left before a dye has these
#endif
	const GpuMedia& M = params.media;
	bool prevFog = false;		// the last vertex was a scattering in a medium
	FogAt prevAt;				// ... and where on its ray
	prevAt.on = 0;
	// mrt-167: the rays aimed at the glowing gas so far; glowNow (path.cc): they do not wait
	int numGlow = 0;
	const bool glowNow = S.on || camSplit;
	// mrt-201: this path's lanes for the glow of gas with a spectrum, each one's throughput times f; in: the glass that it comes through
	auto glowLanes = [&]( GpuGlowLanes& by, float f, int in ){
		by.n = 0;
		for( int k = 0; k <= nS; k++ ){
			const float l = k ? lamX[k - 1] : lambda;
			by.add( l, k ? betX[k - 1] * ( cwX[k - 1] * f ) : beta * ( nS ? cw0 * f : f ), glowExt( in, l ) );
		}
	};
#ifdef MRT_GLOSS_LIGHTS
	bool prevRough = false;		// ... a rough mirror that took light samples (Bsdf::mirrorA)
#endif
	bool prevX1 = false;		// mrt-193: ... the path's x1 (path.cc)
	// mrt-212 (path.cc): the path left glass, rough (its light samples have a part in what it finds next) with density pb, or smooth: 0
	auto frostLeft = [&]( float pb ){
		pdfPrev = pb;  prevX1 = false;
#ifdef MRT_GLOSS_LIGHTS
		prevRough = false;
#endif
#ifdef MRT_LAMP_ALL
		lampCos = 1.0f;  lampDens = PI * pb;
#endif
	};
	float3 walked = f3( 1 );	// the T of the walks under wax and skin this path has made, multiplied (sss_walk.h's v)

#ifdef MRT_GLASS_SPLIT
	// mrt-168, both ways at glass (glass_split.h, path.cc): the branches left to follow, each
	//  from before any matt or glossy bounce
	struct Branch {
		float3 o, d, pPrev, beta, betX[3];
		RayDiffG rd;
		float lambda, tShell, pdfPrev;		// (pdfPrev: mrt-212, rough glass's: a pane is no vertex)
		int nS, depth, shellHops, splitDone, causticLooked, eyeClear;
#ifdef MRT_LAMP_ALL
		int shellRun;
#endif
		unsigned long long name;
		GlassIn inside;		// mrt-203
#ifdef MRT_MESH_JOIN
		int eyeLen;
		float eyeK, eyeDist;
		thin::Code eyeCode;
		float3 eyeT;		// (used with MRT_IMAGE_PLAIN)
		float eyeKept;
#endif
#ifdef MRT_LAMP_ALL
		int first;		// mrt-211: lampFirst: nothing but panes so far, passed; and 2: lampGl; and 4: lampFoggy; and 8 times lampCls (mrt-212: past wide rough glass)
		float q;		// mrt-207: lampQ: past wide rough glass that the camera sees first
#endif
	};
	// in a buffer, one list per pixel of the launch (a thread takes its samples one by one). On
	//  the stack the list's 1.4 KB made every scene 2 to 3 times slower, branches or not
#ifdef MRT_MESH_JOIN
	static_assert( sizeof( Branch ) == JOIN_BRANCH_BYTES, "gpu_host.cc sizes splitPool by it" );
#else
	static_assert( sizeof( Branch ) == split::BRANCH_BYTES, "gpu_host.cc sizes splitPool by it" );
#endif
	const uint3 at = optixGetLaunchIndex();
	Branch* const waiting = (Branch*)params.splitPool + (size_t)split::MAX_WAITING * ( (size_t)at.y * params.cam.numX + at.x );
	int numWaiting = 0;
	bool splitting = false;		// this path has come to glass that way
	// camSplit sums, over the branches, the radiance gathered before each one's first dispersive
	//  refraction: L there, less L when that branch began (in memory, not in registers)
	if( camSplit ) *camSplit = f3( 0 );
	ps.branch = 0;
	auto branchNow = [&]( Branch& b, int depth ){
		b.o = o;  b.d = d;  b.pPrev = pPrev;  b.beta = beta;  b.rd = rd;
		for( int j = 0; j < 3; j++ ) b.betX[j] = betX[j];
		b.lambda = lambda;  b.tShell = tShell;  b.nS = nS;  b.depth = depth;  b.pdfPrev = pdfPrev;
		b.shellHops = shellHops;  b.splitDone = splitDone;  b.name = ps.branch;
		b.inside = inside;
		b.causticLooked = causticLooked;  b.eyeClear = eyeClear;
#ifdef MRT_LAMP_ALL
		b.shellRun = shellRun;  b.first = ( lampFirst ? 1 : 0 ) | ( lampGl ? 2 : 0 ) | ( lampFoggy ? 4 : 0 ) | lampCls << 3;  b.q = lampQ;
#endif
#ifdef MRT_MESH_JOIN
		b.eyeLen = eyeLen;  b.eyeK = eyeK;  b.eyeDist = eyeDist;  b.eyeCode = eyeCode;
#ifdef MRT_IMAGE_PLAIN
		b.eyeT = eyeT;  b.eyeKept = eyeKept;
#endif
#endif
	};
	auto take = [&]( const Branch& b ){
		o = b.o;  d = b.d;  pPrev = b.pPrev;  beta = b.beta;  rd = b.rd;
		for( int j = 0; j < 3; j++ ) betX[j] = b.betX[j];
		lambda = b.lambda;  tShell = b.tShell;  nS = b.nS;  frostLeft( b.pdfPrev );
		shellHops = b.shellHops;  splitDone = b.splitDone != 0;  ps.branch = b.name;
		inside = b.inside;
		causticLooked = b.causticLooked != 0;  eyeClear = b.eyeClear != 0;
#ifdef MRT_LAMP_ALL
		shellRun = b.shellRun;  lampFirst = ( b.first & 1 ) != 0;  lampGl = ( b.first & 2 ) != 0;  lampFoggy = ( b.first & 4 ) != 0;  lampCls = b.first >> 3;  lampQ = b.q;
#endif
#ifdef MRT_MESH_JOIN
		eyeLen = b.eyeLen;  eyeK = b.eyeK;  eyeDist = b.eyeDist;  eyeCode = b.eyeCode;
#ifdef MRT_IMAGE_PLAIN
		eyeT = b.eyeT;  eyeKept = b.eyeKept;
#endif
#ifdef MRT_IMAGE_BODIES
		ptsLen = -1;  ptsLobe = false;		// (left before any bounce)
#endif
#endif
	};
	// (mrt-185: plain0, plainX and lamX after both: branches are left before any dye, so they are the camera's)
	// swaps the path's state with b's
	auto trade = [&]( Branch& b ){
		auto sw = []( auto& x, auto& y ){ const auto t = x;  x = y;  y = t; };
		sw( o, b.o );  sw( d, b.d );  sw( pPrev, b.pPrev );  sw( beta, b.beta );  sw( rd, b.rd );
		for( int j = 0; j < 3; j++ ) sw( betX[j], b.betX[j] );
		sw( lambda, b.lambda );  sw( tShell, b.tShell );  sw( nS, b.nS );  sw( shellHops, b.shellHops );
		const float was = pdfPrev;  frostLeft( b.pdfPrev );  b.pdfPrev = was;
		sw( ps.branch, b.name );
		sw( inside, b.inside );
		int t = splitDone;  splitDone = b.splitDone != 0;  b.splitDone = t;
		t = causticLooked;  causticLooked = b.causticLooked != 0;  b.causticLooked = t;
		t = eyeClear;  eyeClear = b.eyeClear != 0;  b.eyeClear = t;
#ifdef MRT_LAMP_ALL
		sw( shellRun, b.shellRun );
		t = ( lampFirst ? 1 : 0 ) | ( lampGl ? 2 : 0 ) | ( lampFoggy ? 4 : 0 ) | lampCls << 3;
		lampFirst = ( b.first & 1 ) != 0;  lampGl = ( b.first & 2 ) != 0;  lampFoggy = ( b.first & 4 ) != 0;  lampCls = b.first >> 3;  b.first = t;
		sw( lampQ, b.q );
#endif
#ifdef MRT_MESH_JOIN
		sw( eyeLen, b.eyeLen );  sw( eyeK, b.eyeK );  sw( eyeDist, b.eyeDist );  sw( eyeCode, b.eyeCode );
#ifdef MRT_IMAGE_PLAIN
		sw( eyeT, b.eyeT );  sw( eyeKept, b.eyeKept );
#endif
#endif
	};
	// the lanes' mean throughput
	auto meanBeta = [&]() -> float3 {
		if( nS == 0 ) return plainBeta();
		float cs = cw0;
		for( int j = 0; j < nS; j++ ) cs += cwX[j];
		return plainSum() / cs;
	};
#ifdef MRT_MESH_JOIN
	// mrt-203: the light by which the lamp images' points were kept (glass_split.h strongest; path.cc eyeLit), over eyeK
	auto eyeLit = [&]() -> float {
		const float3 b = meanBeta();
		if( !( params.lampSeen.disperses && lambda > 0.0f ) || params.spectral.on ) return max3( b );
		const float3 c = wavelengthColour( lambda );
		const int k = split::strongest( c.x, c.y, c.z );
		return comp( b, k ) / comp( c, k );
	};
#endif
	// both ways at a reflectance R: each one's part of the throughput (0: it ends here), both:
	//  both go on, and reflectLast: the reflection is the weaker, followed now (or the only one)
	struct Both { float3 r, t;  float kR = 0.0f, kT = 0.0f;  bool both = false, reflectLast = false; };
	auto bothWays = [&]( float3 R, float c, float c2, int depth, Both& w ) -> bool {
		const float3 T = f3( 1 ) - R, b = meanBeta();
		const float wR = max3( mul( b, R ) ), wT = max3( mul( b, T ) );
		const float kR = split::keep( wR, c, depth ), kT = split::keep( wT, c2, depth );
		w.r = R * kR;  w.t = T * kT;  w.kR = kR;  w.kT = kT;
		w.both = kR > 0.0f && kT > 0.0f;
		w.reflectLast = w.both ? wR <= wT : kR > 0.0f;
		return kR > 0.0f || kT > 0.0f;
	};
	auto takeShare = [&]( bool reflected, const Both& w, int depth ){
		const float3 f = reflected ? w.r : w.t;
		beta = mul( beta, f );
		mulX( f );
		if( reflected ) ps.branch = split::name( ps.branch, depth );
	};
	// a branch that has made no matt bounce ends by the floor, not by roulette (path.cc ends)
	auto floorEnds = [&]( float c2, int depth ) -> bool {
		const float k = split::keep( max3( meanBeta() ), c2, depth );
		if( k != 1.0f ){ beta = beta * k;  scaleX( k ); }
		return k <= 0.0f;
	};

	// one loop for every branch: when one ends, the next goes on in the same loop, so a GPU
	//  thread with a branch left traces along with the others. A `break` ends the branch, and a
	//  `continue` (after over = false) goes on with it
	for( int depth = 0; ; depth++ ){
		bool over = true;
		do{
#else
	for( int depth = 0; ; depth++ ){
#endif
		// the depth without the sheets crossed: what the camera sees through a bubble
		//  is still seen directly
		int rdepth = depth - shellHops;
		bool walkExit = false;		// shading where a subsurface walk left (see the bounce)
#ifdef MRT_LAMP_WAX
		float walkQ = 0.0f;			// mrt-173 (path.cc): there, lampQ past its matt bounce, and the true face
		float3 walkG = f3( 0 );
#endif
#ifdef MRT_LAMP_ALL
		// mrt-193 (path.cc lookRad, walkLook): the look made at this surface through glass or by mirror shares alone: its radius and
		//  1 / (pi rad^2) (0: none); walkLook: a walk went in there, and where it comes out is looked at too
		float lookRad = 0.0f, lookSeen = 0.0f;
		bool walkLook = false;
#endif
#ifdef MRT_LAMP_ALL
		// mrt-211: where the lamp paths' weights take this ray to come from: the last vertex, if it has passed thin-walled sheets since
		//  (they are no vertices), tShell before o
		const float3 lampO = tShell > 0.0f ? pPrev : o;
#endif
		const Hit h = traceClosestSorted( o, d, 0.0f, INF, skip, ps.time, depth );		// mrt-193: the threads in order here
		skip = h.kind == HIT_CURVE ? (int)h.prim : -1;
		const bool miss = h.kind == HIT_MISS;
		const float tHit = miss ? INF : h.t;
#ifdef MRT_SECOND
		if( x2On && !miss ) x2Len += tHit;
#endif

		// a light on the way (path.cc): an untraced one is invisible to the camera ray
		//  itself and its back lets the ray past; a traced one (mrt-86) is seen by
		//  every ray and its back (or inside) is black
		//  (mrt-206, params.fireOnce: nor does the eye's way of mirrors and glass meet one that stands for a fire seen there)
		if( !specular || pdfPrev > 0.0f || bounces > 0 ) eyeClear = false;
		const bool firesHere = specular && ( !params.fireOnce || eyeClear ), noStandIn = params.fireOnce && eyeClear;
		int hl = -1;
		float tl = tHit;
		bool hlFront = true;
		if( rdepth > 0 ){
			for( int i = 0; i < params.numStops; i++ ){
				float t;
				const GpuLight& Lt = params.lights[i];
				if( Lt.traced || ( noStandIn && Lt.forFire ) ) continue;
				//  (mrt-211: t is from pPrev, tl from the ray's origin, past any thin-walled sheets)
				if( lightHitBy( Lt, pPrev, d, t ) && t > tShell && t - tShell < tl && lightEmitsToward( Lt, pPrev ) ){ tl = t - tShell;  hl = i; }
			}
		}
		if( params.numTraced > 0 ){
			float t;
			bool front;
			const int i = nearestTracedLight( params, o, d, 0.0f, tl, t, front );
			if( i >= 0 ){ tl = t;  hl = i;  hlFront = front; }
		}

		////////// the fog and volumes: does the ray scatter before what it reaches? //////////
		float tc = INF;
		int med = -2;		// -1: the fog; 0..: that volume
		FogAt at;
#ifdef MRT_LAMP_ALL
		bool fogRay = false;
#endif
		if( M.on ){
			if( M.glowAlongRay ){		// mrt-187: the glow of all the gas on the way; collisions add none
				// mrt-203 (path.cc glowByLane): inside glass each lane's own, elsewhere one RGB sum for all
				const int in = beerTop( inside );
				const bool hued = glowHued() && lambda > 0.0f, each = !hued && in >= 0 && S.on && lambda > 0.0f;
				GpuGlowLanes by;		// (hued: all of them in one walk, and G is then as the camera gets it)
				if( hued ) glowLanes( by, 1.0f, in );
				float3 c = f3( 0 );
				for( int k = 0; k <= ( each ? nS : 0 ); k++ ){
				const float lc = !each ? 0.0f : k ? lamX[k - 1] : lambda;
				float3 G = glowSeen( o, d, tl, firesHere, ps, in, lc, hued ? &by : nullptr );
				// mrt-167: after a bounce the last vertex has aimed at the gas too
#ifdef MRT_LAMP_ALL
				if( params.lampAll.numGas > 0 && LAMP_MET && sum3( G ) != 0.0f ){		// mrt-203 (path.cc glowWeight): lamp paths start in the gas
					const float none = M.numGrids > 0 && !specular ? pdfPrev / ( pdfPrev + glowPdf( pPrev, d ) ) : 1.0f;
					const float w = lampGlowWeight( lampO, d, lampQ, specular || M.numGrids == 0 ? 0.0f : lamp::sampledRatio( 1.0f, lampCos, lampDens ), none );
					// (what a mirror shows of a fire with a light_proxy: no path starts there)
					if( firesHere && params.lampAll.gasProxied ){ if( w < 1.0f ) G = G - glowSeen( o, d, tl, false, ps, in, lc, hued ? &by : nullptr ) * ( 1.0f - w ); }
					else G = G * w;
				}
				else
#endif
				if( M.numGrids > 0 && !specular && sum3( G ) != 0.0f ) G = G * ( pdfPrev / ( pdfPrev + glowPdf( pPrev, d ) ) );
				c += hued ? G : mul( nS == 0 ? beta : !each ? betaSum() : k ? betX[k - 1] * cwX[k - 1] : beta * cw0, G );
				}
				addRadiance( L, c, depth );
			}
			lampLine( o, d, tl, at );
			at.in = beerTop( inside );
#ifdef MRT_LAMP_ALL
			// mrt-203: lamp paths share the lamps' light to a scattering on this ray, if it is not the path's first vertex
			// mrt-212 (path.cc fogRay): or those are all collected where this path scatters next, and its light samples there share with none
			fogRay = params.fogRays.on && lampQ > 0.0f && lampFoggy;
			at.q = lampQ > 0.0f && !fogRay && !( bounces >= maxBounces || depth + 1 >= maxVertices ) ? lampQ : 0.0f;
			at.from = lampO;  at.before = tShell;  at.room = maxVertices - depth - 2;		// mrt-211
			at.near = 0.0f;
#ifdef MRT_NEAR
			if( NEAR_HERE && !fogRay ) at.near = nearK * params.places.K[nearjoin::EVEN];		// (fogRay: nor is x1 joined to a place there, nearJoin)
#endif
#endif
			if( M.fog ){
				float f0, f1, uf, unused;
				ps.sample2D( depth, PSLOT_FOG, uf, unused );
				const float tf = -logf( 1.0f - fminf_( uf, 0.99999994f ) ) / M.fogDensity;
				if( boxSpan( M.fogLo, M.fogHi, o, d, tl, f0, f1 ) && f0 + tf < f1 ){ tc = f0 + tf;  med = -1; }
			}
#ifdef MRT_FOG_RAYS
			const bool rayLook = fogRay && bounces < maxBounces && params.fogRays.tree != 0;
#define FOG_RAY_LOOK rayLook
#else
#define FOG_RAY_LOOK false
#endif
			if( at.on || FOG_RAY_LOOK ){		// each lamp's light from one more point of the ray, drawn about the lamp (fog_lamp.h)
				float3 fsX[3], vs, vsX[3];
#ifdef MRT_FOG_RAYS
				// mrt-212: and what the lamp paths' hits near the whole ray bring: for all that it meets on the way what is let by to there is a
				//  factor, where this path scatters it is a chance
				FogRays along;
				along.before = eyeDist;  along.tMax = tl;  along.bounces = bounces;  along.room = maxVertices - depth;  along.coloured = lambda > 0.0f;
#ifdef MRT_LAMP_SPECTRAL
				along.n = nS + 1;  along.hero0 = hero0;
				for( int j = 0; j < 4; j++ ){
					along.T[j] = j > nS ? f3( 0 ) : j ? betX[j - 1] * cwX[j - 1] : nS ? beta * cw0 : beta;
					along.lam[j] = j == 0 || j > nS ? lambda : lamX[j - 1];
				}
#endif
				float3 raysL = f3( 0 );
				const float3 fs = fogLight( at, nullptr, M.fogG, depth, bounces >= maxBounces || depth + 1 >= maxVertices, lambda, ps, nS, lamX, fsX, &vs, vsX, rayLook ? &along : nullptr, &raysL );
#ifdef MRT_LAMP_SPECTRAL
				if( rayLook ) addRadiance( L, raysL, depth );		// (each hit as the lanes see it)
#else
				if( rayLook ) addRadiance( L, mul( betaSum(), raysL ), depth );
#endif
#else
				const float3 fs = fogLight( at, nullptr, M.fogG, depth, bounces >= maxBounces || depth + 1 >= maxVertices, lambda, ps, nS, lamX, fsX, &vs, vsX );
#endif
				if( at.on && at.f0 <= at.f1 ){
					const float3 aRGB = toLinear( M.fogColor );
					float3 c = mul( mul( beta, ( S.on && lambda > 0.0f ) ? f3( specReflectance( S, aRGB, lambda ) ) : aRGB ), fs );
					if( nS > 0 ){
						c = c * cw0;
						for( int j = 0; j < nS; j++ )
							c = c + mul( mul( betX[j], ( S.on && lamX[j] > 0.0f ) ? f3( specReflectance( S, aRGB, lamX[j] ) ) : aRGB ), fsX[j] ) * cwX[j];
					}
					addRadiance( L, c, depth );
				}
				if( at.on && M.numVolumes > 0 ){		// mrt-203
					float3 c = mul( beta, vs );
					if( nS > 0 ){
						c = c * cw0;
						for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], vsX[j] ) * cwX[j];
					}
					addRadiance( L, c, depth );
				}
			}
			// each volume: delta tracking for its first real collision; the nearest of
			//  them is the first collision in their sum
			if( at.on && M.numVolumes > 0 ) volumesCollide( M, o, d, tl, ps.rng, tc, med, at.pd );		// (mrt-203: and at.pd)
			else for( int vi = 0; vi < M.numVolumes; vi++ ){
				float t;
				if( volCollide( M.volumes[vi], o, d, fminf_( tl, tc ), ps.rng, t ) ){ tc = t;  med = vi; }
			}
		}

		////////// the lamps on the way //////////
		// mrt-206, `--lamps-pass` (path.cc): first those that stop nothing (`geometry off`), as far as the path goes: it takes the light of each
		//  and goes on, as its shadow rays go past them all. Then the lamp that ends it
		const bool passes = params.numStops < params.numLights && rdepth > 0;
		const float3 betaWas = beta;
		float3 betXWas[3];
		for( int j = 0; passes && j < nS; j++ ) betXWas[j] = betX[j];
#ifdef MRT_IMAGE_BODIES
		const float3 eyeTWas = eyeT;
#endif
		bool ended = false;
		for( int next = passes ? 0 : params.numLights; !ended; ){
			int met = -1;
			float tMet = 0.0f;
			for( ; next < params.numLights && met < 0; next++ ){
				float t;
				const GpuLight& Lt = params.lights[next];
				if( !Lt.traced && !( noStandIn && Lt.forFire ) && lightHitBy( Lt, pPrev, d, t ) && t > tShell && t - tShell < fminf_( tl, tc ) && lightEmitsToward( Lt, pPrev ) ){ met = next;  tMet = t - tShell; }
			}
			const bool passed = met >= 0;
			if( passes ){		// (without what the glass took on the way to the lamp before this one)
				beta = betaWas;
				for( int j = 0; j < nS; j++ ) betX[j] = betXWas[j];
#ifdef MRT_IMAGE_BODIES
				eyeT = eyeTWas;
#endif
			}
			if( !passed ){
				if( hl < 0 || med > -2 ) break;
				met = hl;  tMet = tl;  ended = true;
			}
			const GpuLight& Lt = params.lights[met];
			if( rdepth == 0 )		// the camera sees the lamp: the denoiser's albedo is its colour
				aov.albedo = hlFront ? clamp01( Lt.color ) : f3( 0 );
			if( !passed && !hlFront )
				continue;		// a traced light's back: opaque and black
			if( causticDrop( params.lamp.on ? params.lamp.lightPA[met] : 0.0f ) )
				continue;		// in the caustic map already
			// by one flat mirror onto a wide surface: the chain's alone; by a faint one onto a narrow surface: none
			const bool kept = mneeTrack && mneeR && mneeFlat && mneeWide;
			const bool chain = mneeTrack && specular && mneeLen > 0 && !( Lt.traced && !params.lightSampling ) && ( kept || !mneeR || !mneeFlat || !mneeFaint );
			const float lampPA = !kept && LAMP_MET ? params.lamp.lightPA[met] : 0.0f;
#ifdef MRT_IMAGE_BODIES
			// by a way of the points past a narrow lobe, in a marked cell: no chain's (out.own, below)
			const bool ptsAt = ptsLen > 0 && eyeK > 0.0f && !ptsLobe && Lt.traced && ptsMarked() > 0.0f;
#else
			const bool ptsAt = false;
#endif
			if( chain && !ptsAt && !( lampPA > 0.0f ) ){
				bool taken = mneeR;
				for( int j = 0; !mneeR && j < params.numMneeGlass; j++ )
					if( params.mneeGlass[j].surf == mneeSurf ) taken = mneeTakes( Lt, mneeFrom, pPrev + d * ( tShell + tMet ), j );
				if( taken ) continue;		// the solver's already
			}
#ifdef MRT_MESH_JOIN
			// mrt-203, Beer. wayT: before it, what the points of the lamp images were kept by (mesh_join.cuh ImageAt::p)
			const float wayT = params.lampSeen.on && eyeLen > 0 ? eyeLit() : 0.0f;
#endif
			beerIn( beerTop( inside ), tMet );
			// a spot: from where the ray hits it (t-f04f26)
			float3 Le = lightAt( S, Lt, met, lambda, lambda ) * ( PI / lightSolidAngle( Lt, pPrev ) ) * lightSpotToward( Lt, -d );
			// mrt-102: each lane's colour, and what the lanes see together (path.cc seen)
			float3 LeX[3];
			for( int j = 0; j < nS; j++ )
				LeX[j] = lightAt( S, Lt, met, lamX[j], lamX[j] ) * ( PI / lightSolidAngle( Lt, pPrev ) ) * lightSpotToward( Lt, -d );
			auto seenX = [&]() -> float3 {
				float3 c = mul( beta, Le ) * cw0;
				for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], LeX[j] ) * cwX[j];
				return c;
			};
			// mrt-92, the glare's MIS: a traced light the camera ray sees directly
			if constexpr( GLARE ){
				if( camDirect && camDirect->pdfOn && depth == 0 && Lt.traced && params.lightSampling && params.numTraced > 0 ){
					if( nS == 0 ) camDirect->c = mul( beta, Le );
					else camDirect->c = seenX();
					camDirect->pdf = ( 1.0f - glareSelEmit() ) / params.numTraced * lightPdfToward( Lt, pPrev, d, tShell + tMet );
				}
			}
			float w = 1.0f;
			if( MRT_WEIGHED && !( Lt.traced && !params.lightSampling ) ){
				// the previous vertex took nL samples of this light (a medium vertex: 1)
#ifdef MRT_GLOSS_LIGHTS
				const int nL = lampSamples( Lt, prevX1 && !prevFog, prevRough && !prevFog );
#else
				const int nL = ( prevX1 && !prevFog ) ? Lt.grid * Lt.grid : 1;
#endif
				const float pl = lightPdfToward( Lt, pPrev, d, tShell + tMet );
				w = pdfPrev / ( nL * pl + pdfPrev );
				if( prevFog && prevAt.on ){		// and by the equi-angular draw (fog_lamp.h)
					float pd;
					const float pe = fogLampPdf( Lt, prevAt, pd );
					if( pe > 0.0f ) w = pd > 0.0f ? pd * pdfPrev / ( pd * ( pl + pdfPrev ) + pe * pl ) : 0.0f;		// (pd: a volume's may fall under a float's range)
				}
			}
#ifdef MRT_LAMP_LENS
			if( depth == 0 && params.lensLamps.on ){		// mrt-181: the joins through the lens bring the rest
				const float3 y = o + d * tMet;
				w = lensLampShare( params.lensLamps.ofLight[met], o, d, y, Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position ) TIME_ARG( ps.time ) );
			}
#endif
			if( lampPA > 0.0f ){		// (its front, so a rectangle's normal is against d)
				float3 y = o + d * tMet, ny = Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position );
				lightLeaves( Lt, pPrev, d, y, ny );		// mrt-206
#ifdef MRT_LAMP_ALL
				if( MRT_WEIGHED ){		// (mrt-207: after a rough mirror share too, which took samples of its own number)
					const float pl = lightPdfToward( Lt, pPrev, d, tShell + tMet ) * ( specular ? lampSamples( Lt, prevX1, prevRough ) : 1 );
					w = lampWeight3( y, ny, d, lampPA, lampQ,
						params.media.on ? lampSampledAt( pl, lampCos, lampDens, lampO, d, tShell + tMet, met, prevFog ? &prevAt : nullptr )
							: lamp::sampledRatio( pl, lampCos, lampDens ), w, met );
				}
				else
#endif
				w = lampWeight( y, ny, d, lampPA, LAMP_Q_X2 LAMP_ARG( met ) );
			}
#ifdef MRT_MESH_JOIN
			// mrt-182 (path.cc): seen by glass alone; mrt-193: or by sharp mirror shares that the points go by too (eyeK, below).
			//  0, by glass too: the points do not go that way (mesh_join.cuh), it is the camera's alone; its weight would be 0 / 0 (mrt-202)
			//  (mrt-211: nor by a pane, passed or mirroring, where no point goes: eyeK is 0)
			if( params.lampSeen.on && eyeLen > 0 && !( eyeLen & EYE_LOBE ) && eyeK > 0.0f && Lt.traced && ( !Lt.spot || lightSpotToward( Lt, -d ) > 0.0f ) )		// (mrt-211: a spot where it sends light this way)
				w = imageWeight( camD, eyeK, PTS_KEPT( wayT * eyeK ), mean3( mul( betaSum(), Le ) ), eyeLen >= EYE_MIRROR, IMAGE_OF_LAMP IMAGE_CAM_ARG( ps ) TIME_ARG( ps.time ) );
			else if( thin::sought( eyeCode ) && Lt.traced && ( !Lt.spot || lightSpotToward( Lt, -d ) > 0.0f ) ) w = thinWeight( camD, aov.filmX, aov.filmY, eyeCode, met, d, nS == 0 ? mul( beta, Le ) : seenX(), splitDone, ( chain ? mneeFrom.rdepth : rdepth ) > 0, ps.time );		// mrt-202: by sheets and films
#endif
#ifdef MRT_IMAGE_BODIES
			if( ptsLen > 0 && Lt.traced && ( !Lt.spot || lightSpotToward( Lt, -d ) > 0.0f ) ){
				const float wp = ptsFind( ptsE > 0.0f && params.lightSampling ? ( bounces == 1 ? Lt.grid * Lt.grid : 1 ) * lightPdfToward( Lt, pPrev, d, tShell + tMet ) : 0.0f );
				if( wp >= 0.0f ) w = wp;
			}
#endif
			const int cdepth = chain ? mneeFrom.rdepth : rdepth;		// clamped as the solver's would be
			if( nS == 0 ) addRadiance( L, mul( beta, Le ) * w, cdepth );
			else addRadiance( L, seenX() * w, cdepth );
		}
		if( ended ) break;

		if( M.on ){
			if( med > -2 ){
				const float3 pm = o + d * tc;
				skip = -1;		// scattering in the medium, not on the strand
				at.t = tc;
				at.med = med;
				if( med < 0 ) at.pd = foglamp::fogDensity( M.fogDensity, at.f0, tc );
				const float g = med < 0 ? M.fogG : M.volumes[med].g;
				const float3 albRGB = toLinear( med < 0 ? M.fogColor : M.volumes[med].albedo );
				const float3 alb = ( S.on && lambda > 0.0f ) ? f3( specReflectance( S, albRGB, lambda ) ) : albRGB;
				beerIn( at.in, tc );		// mrt-203, Beer (at a face, or whatever the ray meets next, only the rest is)
				// a glowing volume: the collision estimator of its emission (per unit sigma_t);
				//  with a light_proxy only where its light cannot stand in (volume.h)
				if( !M.glowAlongRay && med >= 0 && M.volumes[med].emits && ( firesHere || !M.volumes[med].lightProxy ) ){
					if( glowHued() && lambda > 0.0f ){		// mrt-201: each lane's own
						const GpuVolume& V = M.volumes[med];
						GpuGlowLanes by;
						glowLanes( by, 1.0f, -1 );
						float3 Le = f3( 0 );
						float T, w = 1.0f;
						if( volSigmaGlowT( V, M.blackbody, pm, Le, T ) > 0.0f ){
#ifdef MRT_LAMP_ALL
							if( params.lampAll.numGas > 0 && LAMP_MET && !V.lightProxy ) w = lampGlowWeight( lampO, d, lampQ, 0.0f, 1.0f );
#endif
							addRadiance( L, volGlowSeen( V, S, by, Le, T, 0.0f ) * w, depth );
						}
					}
					else
#ifdef MRT_LAMP_ALL
					if( params.lampAll.numGas > 0 && LAMP_MET && !M.volumes[med].lightProxy )		// mrt-203, as above
						addRadiance( L, mul( nS == 0 ? beta : betaSum(), volEmissionAt( M.volumes[med], M.blackbody, pm ) ) * lampGlowWeight( lampO, d, lampQ, 0.0f, 1.0f ), depth );
					else
#endif
					if( nS == 0 ) addRadiance( L, mul( beta, volEmissionAt( M.volumes[med], M.blackbody, pm ) ), depth );
					else addRadiance( L, mul( betaSum(), volEmissionAt( M.volumes[med], M.blackbody, pm ) ), depth );
				}
				beta = mul( beta, alb );		// sigma_s / sigma_t; Tr / pdf = 1
				// mrt-102: each lane's albedo at its own wavelength
				for( int j = 0; j < nS; j++ )
					betX[j] = mul( betX[j], ( S.on && lamX[j] > 0.0f ) ? f3( specReflectance( S, albRGB, lamX[j] ) ) : albRGB );
				if( depth == 0 ){				// the medium is what the denoiser sees here
					aov.albedo = albRGB;
					aov.normal = f3( 0 );
				}
				float3 fsX[3];
				const float3 fs = fogLight( at, &pm, g, depth, bounces >= maxBounces || depth + 1 >= maxVertices, lambda, ps, nS, lamX, fsX );		// (at.d is d)
				if( nS == 0 ) addRadiance( L, mul( beta, fs ), depth );
				else{
					float3 c = mul( beta, fs ) * cw0;
					for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], fsX[j] ) * cwX[j];
					addRadiance( L, c, depth );
				}
				if( M.numGrids > 0 ){		// mrt-167: and one direction at the glowing gas
					GpuGlowRay r;
					if( glowAim( pm, depth, ps, r.wi ) ){
						const float f = phaseHG( dot( d, r.wi ), g );
						r.p = r.o = pm;  r.f = betaSum() * f;  r.depth = depth;  r.skip = -1;  r.in = at.in;  r.lc = 0.0f;
						r.pdfB = bounces >= maxBounces || depth + 1 >= maxVertices ? 0.0f : f;
#ifdef MRT_LAMP_ALL
#ifdef MRT_NEAR
						r.r = f > 0.0f ? lampGasRatio( pm, r.wi, nearFog( at.q, at.near, at.from, pm, f ) ) : 0.0f;		// mrt-203
#else
						r.r = f > 0.0f ? lampGasRatio( pm, r.wi, at.q ) : 0.0f;		// mrt-203
#endif
						r.s = r.r > 0.0f ? 1.0f / f : 0.0f;
						r.room = at.room;
#endif
						if( glowHued() && lambda > 0.0f ){		// mrt-201
							GpuGlowLanes by;
							glowLanes( by, f, at.in );
							L = aimGlow( r, true, numGlow, ps, L, &by );
						}
						else if( at.in >= 0 && S.on && lambda > 0.0f )		// mrt-203 (path.cc glowByLane)
							for( int k = 0; k <= nS; k++ ){
								r.f = ( k ? betX[k - 1] * cwX[k - 1] : nS ? beta * cw0 : beta ) * f;  r.lc = k ? lamX[k - 1] : lambda;
								L = aimGlow( r, glowNow, numGlow, ps, L );
							}
						else
						L = aimGlow( r, glowNow, numGlow, ps, L );
					}
				}
#ifdef MRT_LAMP_ALL
				// mrt-203 (path.cc): seen through glass (or by a mirror share): the lamp paths' hits near here, as at a surface (merge_here.cuh)
				const bool fogFar = !fogRay && params.merge.hits && params.lampAll.behind && eyeLen > 0;
				float fogFarSeen = 0.0f;
				if( fogRay ) fogFarSeen = merge::raySeen( merge::radius( params.merge.coef, eyeDist + tc, length( pm - params.merge.eye ) ), lampTr( o, d, tc ) );		// (looked for along the ray, above)
				if( fogFar ){
					MergeAt a;
					a.p = pm;  a.eyeD = length( pm - params.merge.eye );
					a.rad = merge::radius( params.merge.coef, eyeDist + tc, a.eyeD );
					a.seen = fogFarSeen = merge::fogSeen( a.rad, med < 0 ? M.fogDensity : volSigmaT( M.volumes[med], pm ) );
					a.surf = -2 - med;  a.room = maxVertices - depth;  a.bounces = bounces;  a.coloured = lambda > 0.0f;
#ifdef MRT_LAMP_SPECTRAL
					a.nS = nS;  a.hero0 = hero0;
					const float3 each[4] = { nS ? beta * cw0 : beta, nS > 0 ? betX[0] * cwX[0] : f3( 0 ), nS > 1 ? betX[1] * cwX[1] : f3( 0 ), nS > 2 ? betX[2] * cwX[2] : f3( 0 ) };
					if( a.seen > 0.0f ) addRadiance( L, mergeFogLook( a, d, g, each ) * ( a.seen / params.merge.paths ), depth );
#else
					if( a.seen > 0.0f ) addRadiance( L, mul( betaSum(), mergeFogLook( a, d, g ) ) * ( a.seen / params.merge.paths ), depth );
#endif
				}
#endif
#ifdef MRT_NEAR
				// mrt-212 (path.cc): seen first, and close: joined to a place that a lamp path lit (near_join.h)
				float nearA = 0.0f;
				if( params.places.ask > 0.0f && lampFirst && !fogFar && bounces == 0 && !( bounces >= maxBounces || depth + 1 >= maxVertices ) && !inTinted( inside ) ){
					const float seen = lamp::seenFrom( LAMP_CAM( ps.time ), lampO, pm, d ) * lampTr( lampO, d, tShell + tc );
					nearA = nearChance( seen );
					if( nearA > 0.0f ){
						NearIn in;
						in.bs = nullptr;  in.ps = &ps;  in.p = pm;  in.d = d;  in.beta = NEAR_BETA;
						in.gn = in.ns = in.lampG = d;  in.off = in.dShare = in.roughQ = 0.0f;
						in.g = g;  in.med = med;  in.a = nearA;  in.q = seen;  in.bounces = bounces;  in.v = depth + 1;
#ifdef MRT_IMAGE_BODIES
						in.pts = nullptr;
#endif
#ifdef MRT_LAMP_SPECTRAL
						nearSpec( in, lambda, lamX, nS, hero0, betX, cwX, cw0, nullptr );
#endif
						for( in.list = 0; in.list < nearjoin::LISTS; in.list++ )
							if( nearList( in.list ) && ( nearA >= 1.0f || ps.rng.uniform() < nearA ) ) addRadiance( L, nearCall( in ), depth );
					}
				}
#endif
				bool deadX = true;		// mrt-102: a dead hero does not end live secondaries
				for( int j = 0; j < nS; j++ ) if( max3( betX[j] ) > 0.0f ) deadX = false;
				if( bounces >= maxBounces || ( max3( beta ) <= 0.0f && deadX ) || lastVertex( depth ) )
					break;
				float u, v, c, c2;
				ps.sample2D( depth, PSLOT_BSDF, u, v );
				ps.sample2D( depth, PSLOT_CHOICE, c, c2 );
				const float3 wi = sampleHG( d, g, u, v );		// f / pdf = 1
				pdfPrev = phaseHG( dot( d, wi ), g );
#ifdef MRT_LAMP_ALL
				if( params.lamp.on ){		// mrt-203 (path.cc): a lamp path can come this way too (lampMedium)
					const bool first = lampFirst;
					if( first ) lampQ = lamp::fogSeen( lamp::seenFrom( LAMP_CAM( ps.time ), lampO, pm, d ), pdfPrev, lampTr( lampO, d, tShell + tc ) );
#ifdef MRT_NEAR
					if( first && med < 0 ) lampQ /= 1.0f + eyeFogGain( LAMP_CAM( ps.time ).eye, pm, wi );		// mrt-212 (eye_fog.h): lamp paths make the point more often
#endif
					if( fogFar || fogRay ) lampQ = lamp::fogDens( pdfPrev, 1.0f ) * fogFarSeen;
#ifdef MRT_NEAR
					lampQ = nearFog( lampQ, at.near, at.from, pm, pdfPrev );
					nearK = 0.0f;
					if( nearA > 0.0f && lampQ > 0.0f ){ nearK = nearjoin::from( nearA, lampPaths(), pdfPrev );  nearX1 = pm; }
#endif
					if( first || fogFar || fogRay ) lampCls = 0;
					lampFoggy = false;
					if( lampCls > 0 ) eyeDist += tc;
					lampFirst = lampGl = false;
					lampDeep = !first && !fogFar && !fogRay;
					lampCos = 1.0f;  lampDens = lamp::fogDens( pdfPrev, 1.0f );
					eyeLen = -1;
					eyeCode = 0;
				}
#endif
#ifdef MRT_IMAGE_BODIES
				ptsLen = -1;
#endif
				specular = false;
				prevFog = true;
				prevAt = at;
				causticCovered = false;
				mneeTrack = false;
				bounces++;
				pPrev = pm;
				tShell = 0.0f;
				shellRun = 0;
				o = pm;
				d = normalize( wi );
				rd = noDiff();
				if( depth >= 3 ){
					float q = fmaxf_( split::ends<float>( depth, false, params.longLives != 0 ), 1.0f - max3( plainBeta() ) );
					if( nS > 0 ){		// mrt-102 (path.cc roulette): on the lanes' mean throughput
						float cs = cw0;
						for( int j = 0; j < nS; j++ ) cs += cwX[j];
						q = fmaxf_( split::ends<float>( depth, false, params.longLives != 0 ), 1.0f - max3( plainSum() / cs ) );
					}
					if( c2 < q ) break;
					beta = beta / ( 1.0f - q );
					for( int j = 0; j < nS; j++ ) betX[j] = betX[j] / ( 1.0f - q );
				}
#ifdef MRT_GLASS_SPLIT
				over = false;
#endif
				continue;
			}
		}

		if( miss ){
			if( params.env.w > 0 && ( rdepth > 0 || params.envVisible ) ){
				const float3 Le = envLe( params.env, d );
				float w = 1.0f;
				if( MRT_WEIGHED ){
					const float pe = envPdf( params.env, d );
					w = pdfPrev / ( pdfPrev + pe );
				}
#ifdef MRT_LAMP_ALL
				if( params.lampAll.envShare > 0.0f && LAMP_MET ){		// mrt-202 (path.cc): lamp paths start from the map too
					const float pe = envPdf( params.env, d );
					w = 1.0f / ( 1.0f + ( !( MRT_WEIGHED ) ? 0.0f : params.media.on ? lampSampledAt( pe, lampCos, lampDens, lampO, d, INF, -1, nullptr ) : lamp::sampledRatio( pe, lampCos, lampDens ) ) + lampEnvRatio( lampO, d, pe, lampQ ) );
				}
#endif
#ifdef MRT_MESH_JOIN
				// mrt-202 (path.cc): seen by the ways the lamp images' points go (eyeK over 0, as above): they collect the map too
				if( params.lampSeen.on && params.lampSeen.skyLeast > 0.0f && eyeLen > 0 && !( eyeLen & EYE_LOBE ) && eyeK > 0.0f )
					w = imageWeight( camD, eyeK, PTS_KEPT( eyeLit() * eyeK ), mean3( mul( betaSum(), Le ) ), eyeLen >= EYE_MIRROR, IMAGE_OF_SKY IMAGE_CAM_ARG( ps ) TIME_ARG( ps.time ) );
				else if( thin::sought( eyeCode ) ) w = thinWeight( camD, aov.filmX, aov.filmY, eyeCode, -1, d, mul( betaSum(), Le ), splitDone, rdepth > 0, ps.time );
#endif
#ifdef MRT_IMAGE_BODIES
				if( ptsLen > 0 && params.lampSeen.skyLeast > 0.0f ){
					const float wp = ptsFind( envPdf( params.env, d ) );
					if( wp >= 0.0f ) w = wp;
				}
#endif
				if( rdepth == 0 ) aov.albedo = clamp01( Le );
				if( nS == 0 ) addRadiance( L, mul( beta, Le ) * w, rdepth );
				else addRadiance( L, mul( betaSum(), Le ) * w, rdepth );		// lambda-free
				if constexpr( GLARE ) if( camDirect && camDirect->pdfOn && depth == 0 && !( tShell > 0.0f ) && ( params.cam.glareNee & 2 ) ){		// (path.cc)
					camDirect->c = mul( nS == 0 ? beta : betaSum(), Le ) * w;
					camDirect->pdf = envPdf( params.env, d );
				}
				break;
			}
			const float3 bg = toLinear( background( d ) );
			if( rdepth == 0 ) aov.albedo = bg;
			if( nS == 0 ) addRadiance( L, mul( beta, bg ), rdepth );
			else addRadiance( L, mul( betaSum(), bg ), rdepth );
			break;
		}

		// the hit: its point, the true (geometric) normal and the shading normal
		const Shade sh = decodeHit( h, o, d );
		float3 p = sh.p, gn = sh.gn;
		float off = sh.off;		// (leave)
		const float3 hairT = sh.hairT;
		const int surf = sh.surf;
		const GpuMaterial& m = params.materials[surf];
		float3 wo = -d;
		// mrt-203, Beer: the glass the ray came through; at a glass's face from inside that glass. (Not where Whitted shades that
		//  face: refractW has it, as path.cc's calcRefractColor)
#ifdef MRT_MESH_JOIN
		// mrt-211: seen by the ways the lamp images' points go, a glowing surface that they find: the throughput before Beer (wayT at a lamp, above)
		const bool glowSought = params.lampSeen.on && eyeLen > 0 && !( eyeLen & EYE_LOBE ) && eyeK > 0.0f && ( params.lamp.surf[surf].bits & LAMP_IMAGE_GLOW );
		const float glowT = glowSought ? eyeLit() : 0.0f;
#endif
		const bool fromIn = params.media.beerBits && solidGlass( m ) && dot( d, gn ) >= 0.0f;
		if( !( fromIn && m.w.pathWhitted ) ) beerIn( fromIn ? surf : beerTop( inside ), tHit );
		// the colour and the normal, with textures and relief (Scene::surfaceAlbedo);
		//  ng: path.cc's normal before any bump or normal map
		float3 ng = sh.n;
		float3 n = sh.n;
		// texture filtering (texfilter.h): this ray's footprint here
		TexHit th = sh.th;
		if( params.texFilter ) tfFootprint( th, rd, p );
		MapOut maps = { -1.0f, 1.0f, 0.0f };		// mrt-194: the highlight's maps here
		const float3 color = hasTexture( m ) ? surfaceAlbedo( m, params.images, params.procTex, th, n, &maps ) : m.color;

		// the camera ray's first hit: the denoiser's guides
		if( depth == 0 ){
			aov.normal = n;
			// path.cc: the metal's F0 (also under a layered coat); glass and sheets 1; the
			//  hair's own albedo; calcPointColor: the flat colour as is
			aov.albedo = m.kind == MAT_HAIR ? m.hairAlbedo : m.kind == MAT_SHEET ? f3( 1 )
				: m.metal ? toLinear( m.f0 ) : m.kind == MAT_FLAT ? color
				: m.glass.on ? f3( 1 ) : toLinear( color );
		}

		// path.cc's Whitted branch (NPR, unshaded): calcPointColor shades it and the path
		//  ends. The same ray again as ray type 1, so the Whitted code lives in one program
		if( m.w.pathWhitted ){
			WState st;
			st.ps = &ps;  st.time = time;
			st.primary = depth == 0;  st.hit = 0;  st.ink = 0;
			st.albedo = aov.albedo;  st.normal = aov.normal;
			const float3 c = castRayW( o, d * ( depth == 0 ? camDirLen : 1.0f ), rdepth, st, rd, params.whittedAt ? &h : nullptr );
			if( depth == 0 && st.hit ){
				aov.albedo = st.albedo;  aov.normal = st.normal;  aov.ink = (float)st.ink;
			}
			if( nS == 0 ) addRadiance( L, mul( beta, toLinear( c ) ), rdepth );
			else addRadiance( L, mul( betaSum(), toLinear( c ) ), rdepth );		// RGB, as path.cc
			break;
		}

		// a glowing surface (its front only)
		if( m.emits && dot( n, wo ) > 0.0f && !( m.emitPdfA > 0.0f && causticDrop( params.lamp.on ? params.lamp.surf[surf].pA : 0.0f ) ) ){
			float w = 1.0f;
#ifdef MRT_MESH_KEYS
			// path.cc emitterPdfArea( s, time ): a sphere that moves has light samples too
			const float emitPA = m.motion >= 0 && h.kind == HIT_SPHERE ? movedPdfA( params, m.motion, m.emitPdfA0, params.spheres[h.prim].radius, h.time ) : m.emitPdfA;
#define EMIT_PDF_A emitPA
			const float surfPA = params.lamp.on && ( params.lamp.surf[surf].bits & LAMP_MOVES ) ? emitPA * params.lamp.emitShare : params.lamp.on ? params.lamp.surf[surf].pA : 0.0f;		// (Scene::lampDensity at that time)
#define SURF_PA surfPA
#else
#define EMIT_PDF_A m.emitPdfA
#define SURF_PA params.lamp.surf[surf].pA
#endif
			if( MRT_WEIGHED && rdepth > 0 && EMIT_PDF_A > 0.0f ){
				const float cosY = fmaxf_( fabsf( dot( n, d ) ), 1e-9f );
				const float pe = EMIT_PDF_A * ( tShell + tHit ) * ( tShell + tHit ) / cosY;
				w = pdfPrev / ( pdfPrev + pe );
			}
#ifdef MRT_LAMP_ALL
			if( MRT_WEIGHED && LAMP_MET )
				w = lampWeight3( p, gn, d, SURF_PA, lampQ, lamp::sampledRatio( EMIT_PDF_A * ( tShell + tHit ) * ( tShell + tHit )
					/ fmaxf_( fabsf( dot( gn, d ) ), 1e-9f ), lampCos, params.media.fog ? lampDens * lampFogTr( lampO, d, tShell + tHit ) : lampDens ), w, -1 );
			else
#endif
			if( LAMP_MET ) w = lampWeight( p, gn, d, SURF_PA, LAMP_Q_X2 LAMP_ARG( -1 ) );
#ifdef MRT_LAMP_LENS
			if( depth == 0 && params.lensLamps.on && dot( ng, wo ) > 0.0f && dot( gn, wo ) * dot( gn, ng ) > 0.0f )		// mrt-181, as above
				w = lensLampShare( params.lensLamps.ofSurf[surf], o, d, p, gn TIME_ARG( ps.time ) );
#endif
#ifdef MRT_MESH_JOIN
			if( glowSought )		// mrt-211 (path.cc): the points find it too
				w = imageWeight( camD, eyeK, PTS_KEPT( glowT * eyeK ), mean3( mul( betaSum(), m.emission ) ), eyeLen >= EYE_MIRROR, IMAGE_OF_GLOW IMAGE_CAM_ARG( ps ) TIME_ARG( ps.time ) );
			else if( thin::sought( eyeCode ) && ( params.lamp.surf[surf].bits & LAMP_IMAGE_GLOW ) ) w = thinWeight( camD, aov.filmX, aov.filmY, eyeCode, -2, d, f3( 0 ), false, false, ps.time );
#endif
#ifdef MRT_IMAGE_BODIES
			if( ptsLen > 0 && ( params.lamp.surf[surf].bits & LAMP_IMAGE_GLOW ) ){		// (the true face, as the light samples have it)
				const float wp = ptsFind( ptsE > 0.0f ? EMIT_PDF_A * tHit * tHit / fmaxf_( 1e-9f, fabsf( dot( gn, d ) ) ) : 0.0f );
				if( wp >= 0.0f ) w = wp;
			}
#endif
			if( nS == 0 ) addRadiance( L, mul( beta, m.emission ) * w, rdepth );
			else addRadiance( L, mul( betaSum(), m.emission ) * w, rdepth );		// lambda-free
			// the stars' share (starNee tests the emitter's front by its geometric normal)
			if constexpr( !GLARE ){
				if( camDirect && depth == 0 && dot( ng, wo ) > 0.0f && m.starSampled ){
					if( nS == 0 ) *camDirect = mul( beta, m.emission ) * w;
					else *camDirect = mul( betaSum(), m.emission ) * w;
				}
			}
			else if( camDirect && depth == 0 && dot( ng, wo ) > 0.0f && m.starSampled ){
				if( nS == 0 ) camDirect->c = mul( beta, m.emission ) * w;
				else camDirect->c = mul( betaSum(), m.emission ) * w;
#ifdef OPT_STAR_SHARES
				// the stars' MIS (camera_optics.h starSkip), by the face's own normal (path.cc)
				camDirect->y = p;  camDirect->n = gn;  camDirect->pA = dot( gn, wo ) > 0.0f ? m.emitPdfA : 0.0f;
#endif
				// mrt-92, the glare's MIS: the emitter sampling's density for this point, per
				//  steradian from the ray's origin (geometric normal, as the NEE uses)
				if( camDirect->pdfOn ){
					const float3 e = p - o;
					const float cosY = fabsf( dot( ng, d ) );
					camDirect->pdf = cosY > 0.0f ? glareSelEmit() * m.emitPdfA * dot( e, e ) / cosY : 0.0f;
				}
			}
		}

		////////// a thin-walled sheet (path.cc's glass branch, `sheet`): its RGB
		//  reflectance picks reflection (by its mean) or straight through //////////
		if( m.kind == MAT_SHEET ){
			if( lastVertex( depth ) ) break;
			const bool entering = dot( d, n ) < 0.0f;
			const float3 nn = entering ? n : -n;		// faces the incoming ray
			const float cosI = fminf_( 1.0f, -dot( d, nn ) );
			const float3 Fc = shellReflectance( m, p, ps.time, cosI );
			const float F = split::pickChance( mean3( Fc ) );
			// (a coloured film's share at each lane's wavelength; the pick and the floor on its RGB: path.cc byLane)
			const bool byLane = S.on && lambda > 0.0f && !( Fc.x == Fc.y && Fc.y == Fc.z );
			const float3 Fh = byLane ? f3( specReflectance( S, Fc, lambda ) ) : Fc;
			float3 FX[3];
			for( int j = 0; j < nS; j++ ) FX[j] = byLane ? f3( specReflectance( S, Fc, lamX[j] ) ) : Fc;
#ifdef MRT_LAMP_ALL
			// mrt-211 (path.cc): one that lamp paths pass too; straight on it is no vertex, and nothing changes
			const bool pane = params.lamp.on && ( params.lamp.surf[surf].bits & LAMP_PANE );
			if( !pane ){ lampFirst = false;  lampQ = 0.0f; }
			if( !pane || ( eyeLen & ( EYE_MIRROR - 1 ) ) >= IMAGE_FAR ) eyeLen = -1;		// (-1: stays)
#ifdef MRT_IMAGE_BODIES
			ptsLen = -1;
#endif
			// a pane that mirrors is glass to the look; one passed only makes the way longer. The lamp images' points end at both
			auto paneSeen = [&]( bool reflected ){
				if( eyeLen >= 0 ){ eyeK = 0.0f;  eyeLen += reflected;  eyeDist += tHit; }
				else if( lampCls > 0 || lampFoggy ) eyeDist += tHit;		// (mrt-212)
				if( reflected ) lampFirst = false;
				if( eyeCode ) eyeCode = params.lamp.surf[surf].bits & LAMP_THIN ? thin::step( eyeCode, reflected, true, m.film != 0 ) : 0;		// mrt-202
			};
#else
			lampFirst = false;  lampQ = 0.0f;		// mrt-160: lamp paths end at a sheet
#endif
			float u, v, c, c2;
			ps.sample2D( depth, PSLOT_BSDF, u, v );
			ps.sample2D( depth, PSLOT_CHOICE, c, c2 );
#ifdef MRT_GLASS_SPLIT
#ifdef MRT_RUN_SWITCHES
			if( bounces == 0 && params.lampAll.split ) splitting = true;
#else
			if( bounces == 0 ) splitting = true;
#endif
			const bool two = splitting && bounces == 0 && numWaiting < split::MAX_WAITING && depth < split::LONG;
			Both w;
			if( two && !bothWays( Fc, c, c2, depth, w ) ) break;
			if( two && w.both ) branchNow( waiting[numWaiting], depth );		// as it is now: the way followed now starts here
			bool lost = false;
			for( int way = two && w.both ? 0 : 1; way < 2; way++ ){		// 0: the one that waits
				const bool reflected = two ? ( way == 0 ) != w.reflectLast : c < F;
				if( mneeTrack ){		// mrt-108: a sheet's reflection is a mirror chain's (path.cc)
					if( reflected && mneeLen == 0 && m.mneeMirror ){ mneeLen = 1;  mneeR = true;  mneeFlat = mneeFaint = false; }
					else mneeTrack = false;
				}
#ifdef MRT_LAMP_ALL
				paneSeen( reflected );
#endif
				if( two && !byLane ) takeShare( reflected, w, depth );
				else if( two ){
					const float k = reflected ? w.kR : w.kT;
					beta = mul( beta, reflected ? Fh : f3( 1 ) - Fh ) * k;
					for( int j = 0; j < nS; j++ ) betX[j] = mul( betX[j], reflected ? FX[j] : f3( 1 ) - FX[j] ) * k;
					if( reflected ) ps.branch = split::name( ps.branch, depth );
				}
				else{
					beta = reflected ? mul( beta, Fh ) / F : mul( beta, f3( 1 ) - Fh ) / ( 1.0f - F );
					for( int j = 0; j < nS; j++ )
						betX[j] = reflected ? mul( betX[j], FX[j] ) / F : mul( betX[j], f3( 1 ) - FX[j] ) / ( 1.0f - F );
				}
				if( reflected ){
					const float3 wi = d + nn * ( 2.0f * cosI );
					lost = length( wi ) <= 1e-10f || ( blendedOver( n, gn ) && !lamp::glassWay( true, dot( d, gn ), dot( wi, gn ) ) );		// mrt-193 (path.cc)
					if( !lost ){
						rd = tfTransfer( rd, th, p, nn, entering ? 1.0f : -1.0f,
							[]( float3 dd, float3 nv, float3& out ){
								out = dd + nv * ( 2.0f * fminf_( 1.0f, -dot( dd, nv ) ) );
								return true;
							} );
#ifdef MRT_LAMP_ALL
						// mrt-211: a vertex now, as glass that mirrors (path.cc)
						lampGl = lampQ > 0.0f;
						if( lampQ > 0.0f ) lampQ = lampTimes( lampQ, lampTilt( dot( wi, n ), dot( wi, gn ) ) * lampTilt( dot( d, gn ), dot( d, n ) ) );
#endif
						specular = true;
						pdfPrev = 0.0f;
						pPrev = p;
						tShell = 0.0f;
						shellRun = 0;
						o = leave( p, gn, wi, off );
						d = wi;
					}
				}
				else{
					// straight through: not a vertex for MIS; only the distance and the
					//  vertex count are noted
					lost = false;
					tShell += tHit;
					shellHops++;
#ifdef MRT_LAMP_ALL
					if( ++shellRun > LAMP_PANES ){ lampQ = 0.0f;  lampFirst = false; }		// mrt-211: no lamp path passes more
#endif
					o = leave( p, gn, d, off );
				}
				if( way == 0 ){		// it waits, and the path goes back to how it was (from memory: no
					if( lost ) take( waiting[numWaiting] );		//  second copy in registers)
					else trade( waiting[numWaiting++] );
				}
			}
			if( lost ) break;
			// Russian roulette after bounce 3
			if( splitting && bounces == 0 ){
				if( !two && floorEnds( c2, depth ) ) break;
			}
			else if( depth >= 3 ){
#else
			const bool reflected = c < F;
			if( mneeTrack ){		// mrt-108: a sheet's reflection is a mirror chain's (path.cc)
				if( reflected && mneeLen == 0 && m.mneeMirror ){ mneeLen = 1;  mneeR = true;  mneeFlat = mneeFaint = false; }
				else mneeTrack = false;
			}
			beta = reflected ? mul( beta, Fh ) / F : mul( beta, f3( 1 ) - Fh ) / ( 1.0f - F );
			for( int j = 0; j < nS; j++ )
				betX[j] = reflected ? mul( betX[j], FX[j] ) / F : mul( betX[j], f3( 1 ) - FX[j] ) / ( 1.0f - F );
			if( reflected ){
				const float3 wi = d + nn * ( 2.0f * cosI );
				if( length( wi ) <= 1e-10f || ( blendedOver( n, gn ) && !lamp::glassWay( true, dot( d, gn ), dot( wi, gn ) ) ) ) break;		// mrt-193 (path.cc)
				rd = tfTransfer( rd, th, p, nn, entering ? 1.0f : -1.0f,
					[]( float3 dd, float3 nv, float3& out ){
						out = dd + nv * ( 2.0f * fminf_( 1.0f, -dot( dd, nv ) ) );
						return true;
					} );
				specular = true;
				pdfPrev = 0.0f;
				pPrev = p;
				tShell = 0.0f;
				shellRun = 0;
				o = leave( p, gn, wi, off );
				d = wi;
			}
			else{
				// straight through: not a vertex for MIS; only the distance and the
				//  vertex count are noted
				tShell += tHit;
				shellHops++;
				o = leave( p, gn, d, off );
			}
			// Russian roulette after bounce 3
			if( depth >= 3 ){
#endif
				float q = ( fmaxf_( split::least<float>( depth ), 1.0f - max3( plainBeta() ) ) );
				if( nS > 0 ){		// mrt-102 (path.cc roulette): on the lanes' mean throughput
					float cs = cw0;
					for( int j = 0; j < nS; j++ ) cs += cwX[j];
					q = ( fmaxf_( split::least<float>( depth ), 1.0f - max3( plainSum() / cs ) ) );
				}
				if( c2 < q ) break;
				beta = beta / ( 1.0f - q );
				for( int j = 0; j < nS; j++ ) betX[j] = betX[j] / ( 1.0f - q );
			}
			bool deadX = true;		// mrt-102: a dead hero does not end live secondaries
			for( int j = 0; j < nS; j++ ) if( max3( betX[j] ) > 0.0f ) deadX = false;
			if( max3( beta ) <= 0.0f && deadX ) break;
#ifdef MRT_GLASS_SPLIT
			over = false;
#endif
			continue;
		}

		////////// glass: Fresnel picks reflection or refraction (path.cc) //////////
		if( m.glass.on && m.kind != MAT_HAIR ){		// path.cc: !onHair (photon.cc refracts at hair too: tracePhoton keeps glass.on)
			const bool entering = dot( d, gn ) < 0.0f;		// mrt-193: by the true face (glassScatter)
#ifdef MRT_LAMP_ALL
			// mrt-207 (path.cc): rough glass that the camera sees first, from outside, and wide: lamp paths are joined to the camera here, and
			//  it is no glass to the look then. frostQ: the density of the camera's paths here
			const bool frostJoin = lampFirst && entering && ( params.lamp.surf[surf].bits & LAMP_FROST );
			float frostQ = 0.0f;
			if( frostJoin ){
				frostQ = lamp::seenFrom( LAMP_CAM( ps.time ), lampO, p, gn );
				if( params.media.fog ) frostQ *= lampFogTr( lampO, d, tShell + tHit );
			}
#ifdef MRT_MESH_JOIN
			// or wide and seen through clear glass, from either side: the lamp paths' hits near here are merged (frostLook). frostQ: 1 / ( pi rad^2 ) then
			const bool frostSeen = !frostJoin && params.merge.hits && eyeLen > 0 && ( eyeLen & ( EYE_MIRROR - 1 ) ) < IMAGE_FAR && ( params.lamp.surf[surf].bits & LAMP_FROST_KEPT );
			const float frostRad = frostSeen ? merge::radius( params.merge.coef, eyeDist + tHit, length( p - params.merge.eye ) ) : 0.0f;
			if( frostSeen ) frostQ = merge::seen( frostRad );
#else
			const bool frostSeen = false;
#endif
#endif
			lampFirst = false;
#ifdef MRT_MESH_JOIN
			if( ( eyeLen & ( EYE_MIRROR - 1 ) ) >= IMAGE_FAR || !( params.lamp.surf[surf].bits & LAMP_GLASS ) ) eyeLen = -1;		// (-1: stays)
#ifdef MRT_LAMP_ALL
			if( frostJoin || frostSeen ) eyeLen = -1;
#endif
#endif
#ifdef MRT_IMAGE_BODIES
			if( ptsLen >= IMAGE_FAR || !( params.lamp.surf[surf].bits & LAMP_CLEAR ) ) ptsLen = -1;
#endif
			if( lampQ > 0.0f ){		// mrt-160
				const int bits = params.lamp.surf[surf].bits;
				lampGl = ( bits & LAMP_AIMED ) != 0;
				if( !( bits & LAMP_GLASS ) ) lampQ = 0.0f;
			}
			if( lastVertex( depth ) )
				break;
			float ior = m.glass.ior;
			if( m.glass.abbe > 0.0f ){
#ifdef MRT_GLASS_SPLIT
				if( camSplit && !splitDone ){ *camSplit += L;  splitDone = true; }
#else
				if( camSplit && !splitDone ){ *camSplit = L;  splitDone = true; }
#endif
				terminateSecondary();		// mrt-102: the refraction depends on the wavelength
				// the first dispersive surface picks the path's wavelength (stratified over
				//  the pixel's samples); its RGB weight / pdf goes into the throughput
				if( lambda <= 0.0f ){
					float ul, unused;
					ps.sample2D( depth, PSLOT_LAMBDA, ul, unused );
					float3 fac;
					lambda = disperse( ul, fac );		// (mrt-203: or the pass's, as its lamp paths')
					beta = mul( beta, fac );
				}
				ior = cauchyIOR( m.glass.ior, m.glass.abbe, lambda );
			}
			// blur: a rough GGX dielectric (mrt-95), unless `gloss_cone on`
			const bool roughGlass = m.glass.blur > 0.0f && !params.glossCone;
#ifdef MRT_SECOND
			if( m.glass.blur > 0.0f ) x2On = false;
#endif
			if( roughGlass ){		// mrt-212
				FrostAt at;
				at.ps = &ps;
				at.p = p;  at.gn = gn;  at.n = n;  at.d = d;  at.beta = beta;  at.cw0 = cw0;
				for( int j = 0; j < 3; j++ ){ at.betX[j] = betX[j];  at.lamX[j] = lamX[j];  at.cwX[j] = cwX[j]; }
				at.off = off;  at.ior = ior;  at.lambda = lambda;
				at.depth = depth;  at.rdepth = rdepth;  at.surf = surf;  at.nS = nS;  at.entering = entering;
				at.covered = causticCovered && m.causticCaster;
				at.fb = causticFb || m.photonFallback;  at.only = causticOnly || ( m.photonFallback & PHOTON_ONLY );
				at.chain = mneeTrack && m.mneeGlass && mneeLen < mn::MAXV && !mneeR;
				at.mneeSurf = mneeLen ? mneeSurf : surf;  at.from = mneeFrom;
				at.inside = inside;
#ifdef MRT_LAMP_ALL
				at.join = frostJoin;  at.q = frostJoin ? frostQ : lampGl && !frostSeen ? lampQ : 0.0f;		// (seen so, the lamp straight onto here is no hit)
#endif
				L = frostLights( at, L );
			}
#if defined( MRT_LAMP_ALL ) && defined( MRT_MESH_JOIN )
			if( frostSeen && frostQ > 0.0f ){
				FrostSeen a;
				a.p = p;  a.n = n;  a.gn = gn;  a.d = d;
				a.rad = frostRad;  a.seen = frostQ;  a.ior = ior;  a.time = ps.time;  a.lambda = lambda;
				for( int j = 0; j < 3; j++ ) a.lamX[j] = lamX[j];
				a.surf = surf;  a.room = maxVertices - depth;  a.nS = nS;  a.bounces = bounces;
				a.entering = entering;  a.coloured = lambda > 0.0f;
#ifdef MRT_LAMP_SPECTRAL
				a.hero0 = hero0;
#else
				a.hero0 = 0;
#endif
				float3 sum[4];
				if( frostLook( a, sum ) ){
					float3 c = nS == 0 ? mul( beta, sum[0] ) : mul( beta, sum[0] ) * cw0;
					for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], sum[j + 1] ) * cwX[j];
					addRadiance( L, c * ( frostQ / params.merge.paths ), rdepth );
				}
			}
#endif
			// ... the density that the bounce along wi and those samples are weighed by, with Fresnel's chance (not what glass_split kept)
			auto frostDens = [&]( float3 wi, bool reflected ) -> float { return roughGlass ? frostPdf( m, p, ps.time, n, -d, normalize( wi ), ior, entering, reflected ) : 0.0f; };
			float u, v, c, c2;
			ps.sample2D( depth, PSLOT_BSDF, u, v );
			ps.sample2D( depth, PSLOT_CHOICE, c, c2 );
			// rough glass: the bounce by pick, all its facets (frostOn). False: lost
			auto frostGoes = [&]( float pick, float3& wi, bool& reflected, int& facets ) -> bool {
				float3 took;
				if( !frostOn( m, p, ps.time, d, n, gn, ior, u, v, pick, true, wi, reflected, took, facets ) ) return false;
				beta = mul( beta, frostPart( m, took, true, lambda ) );
				for( int j = 0; j < nS; j++ ) betX[j] = mul( betX[j], frostPart( m, took, true, lamX[j] ) );
				return true;
			};
			// mrt-203, a thin film on it: the way is picked by the mean of its reflectance, coatF, and carries its colour, coat, over what it
			//  was kept with (path.cc goOn)
			float3 coat = f3( 1 );
			float coatF = 1.0f;
			if( m.film ) coatF = coatedGlass( m, p, ps.time, d, n, gn, ior, roughGlass, u, v, coat );
			auto coatTakes = [&]( bool reflected, float k ){
				const bool bands = roughGlass && frostBands( m );
				beta = mul( beta, coatPart( coat, reflected, lambda, bands ) ) * k;
				for( int j = 0; j < nS; j++ ) betX[j] = mul( betX[j], coatPart( coat, reflected, lamX[j], bands ) ) * k;
			};
			// (one way alone) returns the pick for the scatter functions
			auto coatPicks = [&]( float at ) -> float {
				const bool reflected = at < coatF;
				coatTakes( reflected, 1.0f / ( reflected ? coatF : 1.0f - coatF ) );
				return reflected ? -1.0f : 2.0f;
			};
#ifdef MRT_GLASS_SPLIT
			// the ray goes on as the reflection or the refraction, by pick; false: it is lost
			//  Fpick: the reflectance that way was chosen by (the split's, where both are followed; else glassScatter's): eyeK takes
			//  its share from it. mrt-202: not worked out again: at the edge of total reflection the last bit differed, and a
			//  way that was taken had the share 0
			float Fpick = 0.0f;
			bool two = false;			// follow both ways (path.cc)
			auto goOn = [&]( float pick ) -> bool {
				float3 wi;
				bool reflected;
				int facets = 1;
				if( roughGlass ){
					if( !frostGoes( pick, wi, reflected, facets ) ) return false;
				}
				else if( !glassScatter( d, n, gn, ior, m.glass.blur, u, v, pick, wi, reflected, two ? nullptr : &Fpick ) )
					return false;
				{
					// texture filtering: a clear bounce carries the differentials (path.cc)
					const bool facing = dot( d, n ) < 0.0f;		// (the side: entering, by the true face)
					const float3 nn = facing ? n : -n;
					const float sg = facing ? 1.0f : -1.0f;
					if( roughGlass )
						rd = noDiff();		// none through a rough surface (path.cc)
					else if( reflected )
						rd = tfTransfer( rd, th, p, nn, sg, []( float3 dd, float3 nv, float3& out ){
							out = dd + nv * ( 2.0f * fminf_( 1.0f, -dot( dd, nv ) ) );
							return true;
						} );
					else if( m.glass.blur <= 0.0f ){
						const float eta = entering ? 1.0f / ior : ior;
						rd = tfTransfer( rd, th, p, nn, sg, [eta]( float3 dd, float3 nv, float3& out ){
							const float ci = fminf_( 1.0f, -dot( dd, nv ) );
							const float s2 = eta * eta * fmaxf_( 0.0f, 1.0f - ci * ci );
							if( s2 >= 1.0f ) return false;
							out = dd * eta + nv * ( eta * ci - sqrtf( 1.0f - s2 ) );
							return true;
						} );
					}
					else
						rd = noDiff();
				}
#ifdef MRT_MESH_JOIN
				if( eyeCode ) eyeCode = params.lamp.surf[surf].bits & LAMP_THIN ? thin::step( eyeCode, reflected, false, m.film != 0 ) : 0;		// mrt-202
#ifdef MRT_IMAGE_BODIES
				if( eyeLen >= 0 || ptsLen >= 0 ){
					const int len = ptsLen >= 0 ? ptsLen : eyeLen & ( EYE_MIRROR - 1 );
#else
				if( eyeLen >= 0 ){
					const int len = eyeLen & ( EYE_MIRROR - 1 );
#endif
					// (mrt-207: the lamp images' points end at a film, relief, rough glass)
					const float part = reflected ? Fpick : 1.0f - Fpick;		// (after a bounce one way is taken)
					eyeK = !( params.lamp.surf[surf].bits & LAMP_CLEAR ) ? 0.0f : bounces == 0 ? split::along( eyeK, part, eyeW, len ) : split::alongOne( eyeK, part, eyeW, len );
#ifdef MRT_IMAGE_PLAIN
					if( ptsOn ){ eyeT = eyeT * part;  eyeKept = imageTopP( ptsLam(), eyeT ); }
#endif
#ifdef MRT_IMAGE_BODIES
					if( ptsLen >= 0 ) ptsLen++;
					ptsE = 0.0f;  ptsLobe = false;
#endif
				}
				if( eyeLen >= 0 ){ eyeLen = ( eyeLen & ~EYE_LOBE ) + 1;  eyeDist += tHit; }
#endif
#ifdef MRT_LAMP_ALL
				else if( lampCls > 0 || lampFoggy ) eyeDist += tHit;		// (mrt-212)
				if( frostJoin || frostSeen ){		// (path.cc: with Fresnel's chance, not what glass_split kept)
					const float3 to = normalize( wi );
					int cls;
					bool fog;
					const float dens = frostedDens( m, p, ps.time, n, -d, to, ior, cls, &fog, entering );
					lampQ = lampTimes( frostQ, dens * lampTilt( dot( to, n ), dot( to, gn ) ) );
					lampGl = frostJoin && lampQ > 0.0f;
					lampCls = lampQ > 0.0f ? cls : 0;		// (mrt-212: a wider surface behind it collects)
					lampFoggy = params.fogRays.on && lampQ > 0.0f && fog;
					if( lampCls > 0 || lampFoggy ) eyeDist += tHit;
				}
				else if( lampQ > 0.0f ){
					const float rough = roughGlass ? frostWay( m, p, ps.time, n, -d, wi, ior, entering ) : 1.0f;
					lampQ = lampPast( lampQ, n, gn, d, wi, reflected, entering, ior, roughGlass ? &rough : nullptr, frostFacets( m ) );
				}
#endif
				if( causticCovered && !m.causticCaster )
					causticCovered = false;		// photons don't come this way
				if( m.photonFallback ) causticFb = true;
				if( m.photonFallback & PHOTON_ONLY ) causticOnly = true;
				if( mneeTrack ){
					if( !reflected && facets == 1 && m.mneeGlass && mneeLen < mn::MAXV && !mneeR ){
						if( mneeLen++ == 0 ) mneeSurf = surf;
					}
					else mneeTrack = false;
				}
				specular = true;
				frostLeft( frostDens( wi, reflected ) );
				pPrev = p;
				tShell = 0.0f;
				shellRun = 0;
				prevFog = false;
				if( !reflected ) inside = beerThrough( inside, surf, entering );		// mrt-203
				d = normalize( wi );
				o = leave( p, gn, d, off );
				return true;
			};
#ifdef MRT_RUN_SWITCHES
			if( bounces == 0 && params.lampAll.split ) splitting = true;
#else
			if( bounces == 0 ) splitting = true;
#endif
#ifdef MRT_MESH_JOIN
#ifdef MRT_IMAGE_PLAIN
			if( ptsOn ) eyeW = eyeK > 0.0f ? imageTopK( ptsLam(), eyeT ) / eyeK : 0.0f;
			else
#endif
			eyeW = max3( meanBeta() );
#endif
			Both w;
			if( splitting && bounces == 0 && numWaiting < split::MAX_WAITING && depth < split::LONG ){
				const float F = m.film ? coatF : glassReflectance( d, n, gn, ior, roughGlass, m.glass.blur, u, v );
				two = F < 1.0f;
				Fpick = F;
				if( two && !bothWays( m.film ? coat : f3( F ), c, c2, depth, w ) ) break;
			}
			const float pick = m.film && !two ? coatPicks( c ) : c;
			if( two && w.both ) branchNow( waiting[numWaiting], depth );		// as it is now: the way followed now starts here
			bool lost = false;
			for( int way = two && w.both ? 0 : 1; way < 2; way++ ){		// 0: the one that waits
				const bool r = ( way == 0 ) != w.reflectLast;
				if( two && m.film ){
					coatTakes( r, r ? w.kR : w.kT );
					if( r ) ps.branch = split::name( ps.branch, depth );
				}
				else if( two ) takeShare( r, w, depth );
				lost = !goOn( !two ? pick : r ? -1.0f : 2.0f );
				if( way == 0 ){		// it waits, and the path goes back to how it was (from memory: no
					if( lost ) take( waiting[numWaiting] );		//  second copy in registers)
					else trade( waiting[numWaiting++] );
				}
			}
			if( lost ) break;
			// Russian roulette after bounce 3
			if( splitting && bounces == 0 ){
				if( !two && floorEnds( c2, depth ) ) break;
			}
			else if( depth >= 3 ){
#else
			float3 wi;
			bool reflected;
			const float pick = m.film ? coatPicks( c ) : c;
			int facets = 1;
			if( roughGlass ){
				if( !frostGoes( pick, wi, reflected, facets ) ) break;
			}
			else if( !glassScatter( d, n, gn, ior, m.glass.blur, u, v, pick, wi, reflected ) )
				break;
			{
				// texture filtering: a clear bounce carries the differentials (path.cc)
				const bool facing = dot( d, n ) < 0.0f;		// (the side: entering, by the true face)
				const float3 nn = facing ? n : -n;
				const float sg = facing ? 1.0f : -1.0f;
				if( roughGlass )
					rd = noDiff();		// none through a rough surface (path.cc)
				else if( reflected )
					rd = tfTransfer( rd, th, p, nn, sg, []( float3 dd, float3 nv, float3& out ){
						out = dd + nv * ( 2.0f * fminf_( 1.0f, -dot( dd, nv ) ) );
						return true;
					} );
				else if( m.glass.blur <= 0.0f ){
					const float eta = entering ? 1.0f / ior : ior;
					rd = tfTransfer( rd, th, p, nn, sg, [eta]( float3 dd, float3 nv, float3& out ){
						const float ci = fminf_( 1.0f, -dot( dd, nv ) );
						const float s2 = eta * eta * fmaxf_( 0.0f, 1.0f - ci * ci );
						if( s2 >= 1.0f ) return false;
						out = dd * eta + nv * ( eta * ci - sqrtf( 1.0f - s2 ) );
						return true;
					} );
				}
				else
					rd = noDiff();
			}
			if( causticCovered && !m.causticCaster )
				causticCovered = false;		// photons don't come this way
			if( m.photonFallback ) causticFb = true;
			if( m.photonFallback & PHOTON_ONLY ) causticOnly = true;
			if( mneeTrack ){
				if( !reflected && facets == 1 && m.mneeGlass && mneeLen < mn::MAXV && !mneeR ){
					if( mneeLen++ == 0 ) mneeSurf = surf;
				}
				else mneeTrack = false;
			}
			specular = true;
			frostLeft( frostDens( wi, reflected ) );
			pPrev = p;
			tShell = 0.0f;
			shellRun = 0;
			prevFog = false;
			if( !reflected ) inside = beerThrough( inside, surf, entering );		// mrt-203
			d = normalize( wi );
			o = leave( p, gn, d, off );
			// Russian roulette after bounce 3
			if( depth >= 3 ){
#endif
				float q = ( fmaxf_( split::least<float>( depth ), 1.0f - max3( plainBeta() ) ) );
				if( nS > 0 ){		// mrt-102 (path.cc roulette): on the lanes' mean throughput
					float cs = cw0;
					for( int j = 0; j < nS; j++ ) cs += cwX[j];
					q = ( fmaxf_( split::least<float>( depth ), 1.0f - max3( plainSum() / cs ) ) );
				}
				if( c2 < q ) break;
				beta = beta / ( 1.0f - q );
				for( int j = 0; j < nS; j++ ) betX[j] = betX[j] / ( 1.0f - q );
			}
#ifdef MRT_GLASS_SPLIT
			over = false;
#endif
			continue;
		}

		// (a subsurface walk's exit comes back here, walkExit: there the surface is a white
		//  Lambertian boundary, the walk's throughput already holds the colour)
	shadeVertex:
		// mrt-102: a layered material's pdf depends on the wavelength (its albedo and f0; the
		//  traced walk's is stochastic): the hero alone from here, before its light samples
		if( !walkExit && m.kind == MAT_LAYERED ) terminateSecondary();
		// the side the ray arrived on, read from the surface, not the relief's normal. A smooth normal that looks away
		//  from the eye is turned round, and no lamp path comes to the eye there (lampG below)
		// mrt-202 (path.cc): what is opaque reflects to the side of its true face the light came from, and to no
		//  other: a smooth normal is blended over flat faces, and light went through solid things by it
		const bool solid = !walkExit && m.kind != MAT_HAIR && m.kind != MAT_CLOTH && !m.glass.on && blendedOver( ng, gn );
		const float3 faceS = dot( gn, wo ) < 0.0f ? -gn : gn;
		const bool sheet = !walkExit && m.kind == MAT_CLOTH;		// (surface.h SHEET: its sides are the face's too)
		const bool ngFront = dot( m.kind == MAT_HAIR ? gn : ng, sheet ? faceS : wo ) >= 0.0f;		// (a hair's: gn is ng but on an end's disc)
		const float3 ns = ngFront ? n : -n;
		const float3 ngs = ngFront ? ng : -ng;
		const bool relief = ( n.x != ng.x || n.y != ng.y || n.z != ng.z ) && ( walkExit || m.kind != MAT_CLOTH );		// (bump, normal map)
		// a spectral scene: the colour's and F0's reflectance at the path's wavelength (spectral.h)
		const bool spec = S.on && lambda > 0.0f;
		const float3 albedoRGB = toLinear( color );
		float3 albedo = albedoRGB, f0Lin = toLinear( m.f0 );
		if( spec ){
			const int refl = S.mat[surf].refl;		// `reflectance` / `pigment`
			albedo = f3( refl >= 0 ? curveAt( S.pool + refl, lambda ) : specReflectance( S, albedo, lambda ) );
			f0Lin = f3( specReflectance( S, f0Lin, lambda ) );
		}
		// thin film (thin_film.h): over the bare metal, or the layers' top interface
		thinfilm::Film film;
		const bool hasFilm = !walkExit && surfFilm( m, p, ps.time, film ), filmLanes = hasFilm && spec && filmByLane( m );
		if( filmLanes ) filmMetalAt( m, f0Lin.x, film );
		LwFilm lwFilm;
		lwFilm.f = &film;
		const LwFilm* const filmHere = hasFilm ? &lwFilm : nullptr;
		// the surface (gpu/shared/surface.h, bsdf.h), as the lamp paths have it: what the material and the maps say here, each lane's
		//  colours, the side it is seen from
		Bsdf bs;
		bs.begin( m, walkExit, params.glossCone != 0, params.layersWeighted != 0, params.shadingPhong != 0, params.lobeTables, maps.rough, maps.spec, maps.bumpVar );
		// mrt-102: each lane's own kd, F0, mirror share and fuzz, at its wavelength (bs.Rp stays for the picks, and the fuzz's
		//  albedo is its RGB's). The rest (hair, the walk's exit, the film, built from the RGB f0: not with LOOK_FILM) is lambda-free: all lanes have lane 0's
		const float3 fuzz = surfFuzz( m, bs.look, albedoRGB );
		{
			const float3 left = f3( 1 ) - ( spec && m.kind == MAT_PHONG ? f3( specReflectance( S, bs.Rp, lambda ) ) : bs.Rp );		// (a walk's exit: Rp 0)
			surfColours( bs.col, bs.look, walkExit ? f3( 1 ) : mul( albedo, left ), left, f0Lin, spec && bs.look.sheen > 0.0f ? f3( specFuzz( S, fuzz, lambda ) ) : fuzz, filmHere );
		}
		const bool laneSurf = spec && !walkExit && ( m.kind == MAT_PHONG || m.kind == MAT_CLOTH || ( m.kind == MAT_METAL && ( !hasFilm || filmLanes ) ) );
		SurfColours colX[3];
		thinfilm::Film filmX[3];		// (filmLanes: the others', colX's)
		LwFilm lwFilmX[3];
		float3 kflX[3];
		float lamSX[3], flRatioX[3];
		for( int j = 0; j < nS; j++ ){
			colX[j] = bs.col;  kflX[j] = f3( 0 );
			lamSX[j] = 0.0f;  flRatioX[j] = 0.0f;
			if( !laneSurf ) continue;
			if( m.kind == MAT_METAL ){
				colX[j].f0 = toCols( f3( specReflectance( S, toLinear( m.f0 ), lamX[j] ) ) );
				if( filmLanes ){
					filmX[j] = film;
					filmMetalAt( m, colX[j].f0.c[0], filmX[j] );
					lwFilmX[j].f = &filmX[j];
					colX[j].film = &lwFilmX[j];
				}
				continue;
			}
			const int refl = S.mat[surf].refl;
			const float a = refl >= 0 ? curveAt( S.pool + refl, lamX[j] ) : specReflectance( S, albedoRGB, lamX[j] );
			const float left = 1.0f - ( m.kind == MAT_PHONG ? specReflectance( S, bs.Rp, lamX[j] ) : 0.0f );
			surfColours( colX[j], bs.look, f3( a * left ), f3( left ), f0Lin, bs.look.sheen > 0.0f ? f3( specFuzz( S, fuzz, lamX[j] ) ) : fuzz, filmHere );
		}

		// subsurface: its share of the diffuse. The random walk (default) takes it at every
		//  vertex, as a lobe of the bounce; the profile its share of the first hit's direct light
		const float sssShare = ( !walkExit && m.sss > 0.0f && m.kind != MAT_LAYERED && m.kind != MAT_HAIR && m.kind != MAT_CLOTH
				&& ( m.sssWalk || rdepth == 0 ) ) ? m.sss : 0.0f;
		const float dShare = 1.0f - sssShare;
		// a fluorescent dye on a diffuse surface (spectral.h): the base reflects 1 - a(lambda)
		//  of the light (kd), and the dye gives out F(lambda) (kfl) of the light at shorter
		//  wavelengths, read at lamS (one wavelength drawn for the light samples here)
		const GpuFluor* fl = ( !walkExit && spec && ( m.kind == MAT_PHONG || m.kind == MAT_CLOTH ) && S.mat[surf].fluor >= 0 ) ? &S.fluors[S.mat[surf].fluor] : nullptr;
		float3 kfl = f3( 0 );
		float src = 1.0f, srcX[3] = { 1.0f, 1.0f, 1.0f };		// mrt-185: the draw's weight
		float lamS = 0.0f, flRatio = 0.0f;		// flRatio: an RGB source at lamS, W(lamS) / W(lambda)
		if( fl ){
			bs.col.kd = toCols( fromCols( bs.col.kd ) * ( 1.0f - fluorAbsorb( S, *fl, lambda ) ) );
			float u1, u2;
			ps.sample2D( depth, PSLOT_FLUOR, u1, u2 );
			lamS = fluorSource( S, *fl, u1, lambda, src );
			if( lamS > 0.0f ){
				kfl = ( f3( 1 ) - fromCols( bs.col.mirror ) ) * fluorReemission( S, *fl, lambda );
				flRatio = specWhite( S, lamS ) / specWhite( S, lambda ) * src;
			}
			// mrt-102: the secondaries' dye, from the same draw u1
			for( int j = 0; j < nS; j++ ){
				colX[j].kd = toCols( fromCols( colX[j].kd ) * ( 1.0f - fluorAbsorb( S, *fl, lamX[j] ) ) );
				lamSX[j] = fluorSource( S, *fl, fl->draw >= 0 ? optics::heroU( u1, j + 1 ) : u1, lamX[j], srcX[j] );
				if( lamSX[j] > 0.0f ){
					kflX[j] = f3( ( 1.0f - colX[j].mirror.c[0] ) * fluorReemission( S, *fl, lamX[j] ) );
					flRatioX[j] = specWhite( S, lamSX[j] ) / specWhite( S, lamX[j] ) * srcX[j];
				}
			}
		}
#ifdef MRT_IMAGE_BODIES
		// path.cc ptsBody: does a point that came here as this path did go on by a narrow lobe of the body, and share it (a marked cell)?
		const bool ptsBody = ptsOn && !walkExit && ( ptsLen >= 0 || eyeLen >= 0 ) && ( params.lamp.surf[surf].bits & LAMP_IMAGE_BODY ) && ptsMarked() > 0.0f;
#endif
		// mrt-102: the diffuse's pick by the lanes' mean albedo, a dye's light in it, one pdf for all of them (path.cc)
		{
			float aD = mean3( fromCols( bs.col.kd ) + kfl );
			for( int j = 0; j < nS; j++ ) aD += mean3( fromCols( colX[j].kd ) + kflX[j] );
#ifdef MRT_IMAGE_BODIES
			bs.init( m, surfSide( p, wo, ns, ngs, faceS, relief, solid, false ), aD / ( nS + 1 ), max3( fuzz ), ptsBody || ( fl && ( m.cures & LOOK_WIDE ) ) ? 0.95f : 1.0f );		// (LOOK_WIDE: path.cc pMirror)
#else
			bs.init( m, surfSide( p, wo, ns, ngs, faceS, relief, solid, false ), aD / ( nS + 1 ), max3( fuzz ), fl && ( m.cures & LOOK_WIDE ) ? 0.95f : 1.0f );
#endif
		}
		if( bs.kind == MAT_HAIR ) bs.initHair( m, hairT, n, strandSigma( m, h ) );
#ifdef MRT_GLOSS_LIGHTS
		// not where no bounce follows: the samples would bring light that the bounces never do
		//  (but of a lamp without a size, which no bounce brings anywhere)
		bs.setMirrorLights( MRT_ROUGH_ON, bounces >= maxBounces || depth + 1 >= maxVertices );
#endif

#ifdef MRT_LAMP_ALL
#include "lamp_here.cuh"
#ifdef MRT_IMAGE_BODIES
		// path.cc ptsGo: the points' way goes on from here by a narrow lobe of the body, and it is shared
		PtsFrom pts;
		pts.go = ptsBody && ptsWas >= 0 && ptsWas < IMAGE_FAR && eyeK > 0.0f && !( bounces >= maxBounces || depth + 1 >= maxVertices ) && bounces < IMAGE_LOBES;
		if( pts.go ){
			bs.weighIn( m, toLinear( m.color ) );
			pts.d = d;  pts.g = gn;  pts.pick = params.lamp.surf[surf].pick;  pts.pm = params.lamp.surf[surf].pm;
			pts.T = eyeT;  pts.k = eyeK;  pts.kept = eyeKept;  pts.P = ptsP;  pts.lam = ptsLam();
			pts.depth = depth;  pts.len = ptsWas;  pts.bounces = bounces;
		}
#endif
#include "merge_here.cuh"
#ifdef MRT_NEAR
		// mrt-212 (path.cc): seen first, and close: joined to a place that a lamp path lit (near_join.h), by the body and by a wide rough
		//  mirror share
		float nearA = 0.0f;
		const bool nearBody = lampOn > 0.0f || ( params.places.all && lampPc > 0.0f ), nearRough = params.places.all && roughJoin && roughQ > 0.0f;
		if( params.places.ask > 0.0f && lampSeenHere && !farHere && ( nearBody || nearRough ) && bounces == 0 && !( bounces >= maxBounces || depth + 1 >= maxVertices )
				&& !inTinted( inside ) && LAMP_NO_NEAR_DYE( fl ) ){
			nearA = nearChance( lamp::seenFrom( LAMP_CAM( ps.time ), lampO, p, d ) * lampTr( lampO, d, tShell + tHit ) );
			if( nearA > 0.0f ){
				NearIn in;
				in.bs = &bs;  in.ps = &ps;  in.p = p;  in.d = d;  in.beta = beta;
				in.gn = gn;  in.ns = ns;  in.lampG = lampG;  in.off = off;  in.g = 0.0f;  in.dShare = dShare;
				in.a = nearA;  in.q = !nearBody ? 0.0f : lampOn > 0.0f ? lampOn : lampPc;  in.roughQ = nearRough ? roughQ : 0.0f;
				in.bounces = bounces;  in.v = depth + 1;
#ifdef MRT_IMAGE_BODIES
				in.pts = pts.go ? &pts : nullptr;
#endif
#ifdef MRT_LAMP_SPECTRAL
				nearSpec( in, lambda, lamX, nS, hero0, betX, cwX, cw0, laneSurf ? colX : nullptr );
#endif
				for( in.list = 0; in.list < nearjoin::LISTS; in.list++ )
					if( nearList( in.list ) && ( nearA >= 1.0f || ps.rng.uniform() < nearA ) ) addRadiance( L, nearCall( in ), rdepth );
			}
		}
#endif
		// mrt-180 (path.cc): and is this the last surface before a lamp for one, so that the light samples
		//  share with it? Not where the camera sees it first (lamp_paths.h)
		float lampHere = 0.0f;
		if( walkExit ) lampHere = walkLook ? 0.0f : walkQ;		// (walkLook: as where the camera sees it first)
		else if( !lampSeenHere ) lampHere = hairQ > 0.0f ? hairQ : lampOn;
		const float mirrorHere = bs.mirrorA > 0.0f && !lampSeenHere ? roughQ : 0.0f;		// mrt-207: and those of its rough mirror share
#endif

		////////// direct light //////////
		// mrt-116: in a continuation callable (__continuation_callable__direct above, SBT callable 1)
		DirectIn din;
		din.bs = &bs;  din.ps = &ps;  din.fl = fl;
		din.p = p;  din.off = off;  din.gn = solid ? faceS : gn;  din.ns = ns;  din.kfl = kfl;
		din.dShare = dShare;  din.lambda = lambda;  din.lamS = lamS;  din.flRatio = flRatio;  din.src = src;
		din.depth = depth;  din.rdepth = rdepth;  din.skip = skip;  din.nS = nS;
		din.x1 = bounces == 0;
		din.last = bounces >= maxBounces || depth + 1 >= maxVertices;
		din.laneSurf = laneSurf;  din.colX = colX;
		din.glowWhole = sssShare > 0.0f && !m.sssWalk;
		din.dyeWalks = ( m.cures & LOOK_WIDE ) != 0;
		din.in = beerTop( inside );		// mrt-203
#ifdef MRT_LAMP_ALL
		din.lampHere = din.last ? 0.0f : lampHere;		// (the last vertex: no bounce, no lamp path)
		din.mirrorHere = din.last ? 0.0f : mirrorHere;
		din.lampG = walkExit ? walkG : lampG;
		din.lampSurf = walkExit ? -1 : surf;
		din.lampBelow = later ? lampCls : 0;
#ifdef MRT_NEAR
		din.nearK = nearHereK;  din.nearRoughK = nearRoughK;
#else
		din.nearK = din.nearRoughK = 0.0f;
#endif
#endif
#ifdef MRT_IMAGE_BODIES
		din.pts = pts.go ? &pts : nullptr;
#endif
		for( int j = 0; j < 3; j++ ){
			din.lamX[j] = lamX[j];
			if( j >= nS ) continue;
			din.lamSX[j] = lamSX[j];  din.flRatioX[j] = flRatioX[j];  din.srcX[j] = srcX[j];
			din.kflX[j] = kflX[j];
		}
		DirectOut dout;
		optixContinuationCall<void, const DirectIn*, DirectOut*>( 1, &din, &dout );
		float3 direct = dout.direct;
		float3 directX[3] = { dout.directX[0], dout.directX[1], dout.directX[2] };		// the secondaries'
		if( sssShare > 0.0f && !m.sssWalk ){
			// mrt-102: lambda-free here (the RGB albedo), every lane's
			// (mrt-203: but for the glass it stands in, which dims each lane's)
			const bool each = din.in >= 0 && S.on && lambda > 0.0f;
			const float3 Ess = calcSubsurface( m, surf, p, n, toLinear( color ), ps, ps.stratify && depth == 0, h, d, din.in, lambda );
			direct += Ess * sssShare;
			for( int j = 0; j < nS; j++ )
				directX[j] += ( each ? calcSubsurface( m, surf, p, n, toLinear( color ), ps, ps.stratify && depth == 0, h, d, din.in, lamX[j] ) : Ess ) * sssShare;
		}
		if( nS == 0 ) addRadiance( L, mul( beta, direct ), rdepth );
		else{
			float3 c = mul( beta, direct ) * cw0;
			for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], directX[j] ) * cwX[j];
			addRadiance( L, c, rdepth );
		}
		if( M.numGrids > 0 && dout.glowPdfB >= 0.0f ){		// mrt-167, `aim_at_glow`
			GpuGlowRay r;
			r.p = p;  r.o = leave( p, gn, dout.glowWi, off );  r.wi = dout.glowWi;
			r.f = mul( beta, dout.glowF );
			if( nS > 0 ){
				r.f = r.f * cw0;
				for( int j = 0; j < nS; j++ ) r.f += mul( betX[j], dout.glowFX[j] ) * cwX[j];
			}
			r.pdfB = dout.glowPdfB;  r.depth = rdepth;  r.skip = skip;  r.in = din.in;  r.lc = 0.0f;
#ifdef MRT_LAMP_ALL
			r.s = dout.glowS;  r.r = dout.glowR;  r.room = maxVertices - depth - 2;
#endif
			if( glowHued() && lambda > 0.0f ){		// mrt-201: each lane's own light, and its dye's at lamS
				GpuGlowLanes at, by;
				glowLanes( at, 1.0f, din.in );
				by.n = 0;
				for( int k = 0; k <= nS; k++ ){
					by.add( at.lam[k], mul( at.w[k], k ? dout.glowFX[k - 1] : dout.glowF ), at.ext[k] );
					const float lS = k ? lamSX[k - 1] : lamS;
					if( !fl || !( lS > 0.0f ) ) continue;
					const float3 w = mul( at.w[k], k ? dout.glowDyeX[k - 1] : dout.glowDye );
					by.add( lS, w, glowExt( din.in, lS ) );
					r.f += w;
				}
				L = aimGlow( r, true, numGlow, ps, L, &by );
			}
			else if( din.in >= 0 && S.on && lambda > 0.0f )		// mrt-203 (path.cc glowByLane)
				for( int k = 0; k <= nS; k++ ){
					r.f = k ? mul( betX[k - 1], dout.glowFX[k - 1] ) * cwX[k - 1] : mul( beta, dout.glowF ) * ( nS ? cw0 : 1.0f );
					r.lc = k ? lamX[k - 1] : lambda;
					L = aimGlow( r, glowNow, numGlow, ps, L );
					const float lS = k ? lamSX[k - 1] : lamS;
					if( !fl || !( lS > 0.0f ) ) continue;
					r.f = k ? mul( betX[k - 1], dout.glowDyeX[k - 1] ) * cwX[k - 1] : mul( beta, dout.glowDye ) * ( nS ? cw0 : 1.0f );
					r.lc = lS;
					L = aimGlow( r, glowNow, numGlow, ps, L );
				}
			else
			L = aimGlow( r, glowNow, numGlow, ps, L );
		}

		// the caustic map, at the path's first diffuse vertex (not clamped: it is smooth)
		bool causticHere = false;
		if( params.caustics.n > 0 && !causticLooked && !walkExit && m.kind == MAT_PHONG && bs.aD > 0.0f ){
			causticLooked = causticHere = true;
			const float3 E = causticIrradiance( params.caustics, p, ns, solid ? faceS : ns );
			if( sum3( E ) > 0.0f && nS == 0 )
				addRadiance( L, mul( beta, mul( fromCols( bs.col.kd ), E ) ) * ( dShare * INV_PI * bs.sf.under() ), 0 );		// path.cc: ( 1 - sss ) / pi
			else if( sum3( E ) > 0.0f ){		// mrt-102: each lane's kd (path.cc kdK)
				float3 c = mul( beta, mul( fromCols( bs.col.kd ), E ) ) * cw0;
				for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], mul( fromCols( colX[j].kd ), E ) ) * cwX[j];
				addRadiance( L, c * ( dShare * INV_PI * bs.sf.under() ), 0 );
			}
		}

#ifndef MRT_LAMP_ALL
#include "lamp_here.cuh"		// mrt-160: can a lamp path come here?
#endif

		// traced caustics: the chains through glass or a mirror to the lights
		//  (what the chain keeps, by a highlight's wide directions too where the body is black: lamp paths do not know the texture there)
		const bool chainAt = ( m.mneeChain & CHAIN_AT ) != 0;
		const bool mneeHere = params.mneeOn && !walkExit && m.kind == MAT_PHONG && !fl && ( bs.aD > 0.0f || chainAt );
		if( mneeHere ){
			// per light, the callable (mnee.cuh) finds the chains; the BSDF is ours
			MneeIn in;
			in.p = p;  in.gn = gn;  in.off = off;  in.lambda = lambda;  in.time = ps.time;
			in.wide = chainAt && bounces + 1 < maxBounces;		// (a bounce ends at the mirror once they are used up, a lamp path too)
			ps.sample2D( depth, PSLOT_MNEE, in.u, in.v );		// the light point
			ps.sample2D( depth, PSLOT_MNEE_B, in.um, in.ug );	// mirror pick, glass-object pick
			ps.sample2D( depth, PSLOT_MNEE_C, in.ua, in.ub );	// the glass seed's direction
			in.lamS = lambda;  in.lamFac = f3( 1 );  in.inside = inside;
			if( params.mneeDisp && lambda <= 0.0f ){		// mrt-108: dispersive glass, an RGB path
				float ul, unused;
				ps.sample2D( depth, PSLOT_MNEE_D, ul, unused );
				in.lamS = disperse( ul, in.lamFac );
			}
			// mrt-108, rough glass: chain vertex i's microfacet normal from ur[i] (path.cc)
			in.ur[0][0] = in.ur[0][1] = in.ur[1][0] = in.ur[1][1] = 0.0f;
			if( params.mneeRough ){
				ps.sample2D( depth, PSLOT_MNEE_E, in.ur[0][0], in.ur[0][1] );
				ps.sample2D( depth, PSLOT_MNEE_F, in.ur[1][0], in.ur[1][1] );
			}
			// path.cc: where the bounce cannot bring the same light, the solver takes all
			mneeFrom.p = p;  mneeFrom.ns = bs.ns;  mneeFrom.rdepth = rdepth;
			mneeFrom.all = bounces >= maxBounces || depth + 3 >= maxVertices || ( sssShare > 0.0f && !m.sssWalk );
			float3 E = f3( 0 );
			for( int li = 0; li < params.numLights; li++ ){
				const GpuLight& Lt = params.lights[li];
				if( Lt.directional || ( Lt.traced && !params.lightSampling ) ) continue;
				in.li = li;
				in.glass = 0;
				// mrt-160: what the lamp paths share is not the solver's: on a flat surface, all of it
				const bool lampShares = ( lampOn > 0.0f || lampPc > 0.0f ) && bounces < maxBounces && params.lamp.lightPA[li] > 0.0f;
				in.lampG = lampShares ? lampG : f3( 0 );
				in.lampK = maxVertices - depth - 2;		// glass vertices both still have room for
#ifdef MRT_LAMP_ALL
				in.lampMirror = bounces + 1 < maxBounces;		// (a bounce ends at a mirror once they are used up)
#endif
				if( params.numMneeGlass > 0 && !( lampShares && in.lampK >= 2 && params.lamp.allGlass && dot( lampG, bs.ns ) > 0.999999f ) ){		// mrt-156: the callable's light point and glass pick
					float3 y = Lt.position, ny;
					float area;
					if( lightIsArea( Lt ) ) y = lightSurfacePoint( Lt, in.u, in.v, ny, area );
					in.glass = mneeTakes( Lt, mneeFrom, y, min( params.numMneeGlass - 1, (int)( in.ug * params.numMneeGlass ) ) );
				}
				if( !in.glass && params.numMneeMirrors <= 0 ) continue;
				MneeOut out;
				optixContinuationCall<void, const MneeIn*, Rng*, MneeOut*>( 0, &in, &ps.rng, &out );
				for( int i = 0; i < out.n; i++ ){
					if( out.flat[i] ){
						const bool mine = surfNarrow( bs.sf, out.wi[i] ) == 0;
						if( out.flat[i] & ( mine ? MNEE_BLOCKED : MNEE_LEFT ) ) continue;
					}
#ifdef MRT_IMAGE_BODIES
					if( pts.go && out.own[i] && ptsOwn( bs.sf, pts, out.wi[i], out.own[i] >> 1, out.own[i] & 1 ) ) continue;
#endif
					const float3 f = bs.evalF( out.wi[i], dShare, bs.col );
					if( !( sum3( f ) > 0.0f ) ) continue;
					const float3 c = mul( f, out.w[i] );
					if( isfinite( c.x + c.y + c.z ) ) E += c;
				}
			}
			if( sum3( E ) > 0.0f )
				addRadiance( L, mul( heroBeta(), E ), rdepth );
		}

		////////// the bounce //////////
		if( bounces >= maxBounces || lastVertex( depth ) )
			break;
		float u, v, c, c2;
		ps.sample2D( depth, PSLOT_BSDF, u, v );
		ps.sample2D( depth, PSLOT_CHOICE, c, c2 );
		// the subsurface random walk (sssWalk), picked with probability sss among the
		//  diffuse lobes (path.cc): the light goes in here and the path goes on from where
		//  it comes out, a new vertex shaded as a white Lambertian boundary (full light
		//  sampling and a cosine bounce, as Cycles does). The reflected share keeps
		//  bs.pdf's (1 - pMirror) cos / pi: its pdf and its f both carry (1 - sss), so
		//  the MIS weights still sum to one
		if( sssShare > 0.0f && m.sssWalk && c >= bs.pMirror && !bs.sf.picksLobe( bs.unmirrored( c ) )
				&& ps.rng.uniform() < sssShare ){
			terminateSecondary();		// mrt-102: the walk depends on the albedo
			float3 pi, ni, gi, T;
			float offI;
#ifdef MRT_LAMP_WAX
			SssEnds e;
			if( !sssWalk( m, surf, h, p, ngs, albedo, walked, ps, pi, ni, gi, T, offI, &e ) )
				break;		// absorbed inside
#ifdef MRT_MESH_JOIN
			if( eyeFar ) lampPc = 0.0f;		// (not through the glass)
#endif
			if( lampFirst && lampPc > 0.0f && ( params.lamp.surf[surf].bits & LAMP_WAX ) ){		// mrt-173: seen directly (not in a ball), a lamp path may bring this light too
				walkQ = lamp::walkSeen( lampPc, sssShare * ( 1.0f - bs.sf.pOwnAll ), -dot( e.in, ngs ), -dot( e.in, lampG ) );
				walkG = gi;
			}
#ifdef MRT_LAMP_GLOSS
			else if( lampOn > 0.0f && ( params.lamp.surf[surf].bits & LAMP_WAX )
					&& dot( e.in, ngs ) < 0.0f && dot( e.in, lampG ) < 0.0f ){		// mrt-176
#ifdef MRT_LAMP_ALL
				walkQ = lampOn * lampTilt( dot( e.in, ngs ), dot( e.in, lampG ) );
#else
				walkQ = lampOn;
#endif
				walkG = gi;
			}
#endif
#ifdef MRT_LAMP_ALL
			// mrt-193 (path.cc waxLook): seen through glass or by mirror shares alone, where the look was made (lookRad: there both
			//  branches above did nothing, lampPc is 0 and lampOn was never set). The lamp paths' hits near where the
			//  walk comes out are merged there (merge_here.cuh). walkQ: a matt surface's lampOn after its look, 1 x
			//  1 / (pi rad^2); the walk itself is in the camera's path up to there, which the look and the bounce share
			// mrt-206 (path.cc waxOwn): or seen directly, where a texture bars the lamp paths' own walk (no LAMP_WAX): this walk
			//  has its own point's colour, so the hits are merged at its exit too, with a radius taken for that alone
			if( lampFirst && lampPc > 0.0f && params.merge.hits
					&& ( params.lamp.surf[surf].bits & ( LAMP_WAX | LAMP_WALK_LOOK ) ) == LAMP_WALK_LOOK ){
				const float eyeD = length( p - params.merge.eye );
				lookRad = merge::radius( params.merge.coef, eyeD, eyeD );
				lookSeen = merge::seen( lookRad );
			}
			if( lookRad > 0.0f && ( params.lamp.surf[surf].bits & LAMP_WALK_LOOK ) ){
				walkLook = true;
				walkQ = lookSeen;
				walkG = gi;
			}
#endif
#else
			if( !sssWalk( m, surf, h, p, ngs, albedo, walked, ps, pi, ni, gi, T, offI ) )
				break;		// absorbed inside
#endif
			// T stands in for albedo in the body's colour: the walk gets the (1 - R) the mirror
			//  leaves, and a fluorescent dye's 1 - a(lambda), as kd (path.cc)
			walked = mul( walked, T );
			float3 kR = f3( 1 ) - fromCols( bs.col.mirror );
			if( fl ) kR = kR * ( 1.0f - fluorAbsorb( S, *fl, lambda ) );
			beta = mul( mul( beta, T ), kR ) / ( 1.0f - bs.pMirror );
			beta = beta * ( bs.sf.under() / ( 1.0f - bs.sf.pS ) );		// the diffuse's albedo under the lobe, over its pick
			if( max3( beta ) <= 0.0f ) break;
			p = pi;
			gn = gi;
			off = offI;
			inside = glassAround( p, ps.time );		// mrt-203: (it may stand half in a glass)
			n = ng = wo = ni;
			rd = noDiff();
			prevFog = false;
			causticCovered = false;
			mneeTrack = false;
			specular = false;
			bounces++;
			depth++;
			rdepth = depth - shellHops;
			walkExit = true;
			goto shadeVertex;
		}
		const BounceSample b = bs.sample( d, u, v, c );
		if( !b.ok ) break;
		if( fl && b.diffuse && nS > 0 ){
			// mrt-102: picked by the lanes' summed albedos (path.cc)
			float ul, uw;
			ps.sample2D( depth, PSLOT_FLUOR_B, ul, uw );
			float sKd = mean3( fromCols( bs.col.kd ) ), sKfl = mean3( kfl );
			for( int j = 0; j < nS; j++ ){ sKd += mean3( fromCols( colX[j].kd ) );  sKfl += mean3( kflX[j] ); }
			const float pE = sKd / ( sKd + sKfl );
			if( ul < pE ){
				beta = mul( beta, fromCols( bs.col.kd ) ) * ( b.scale / pE );
				for( int j = 0; j < nS; j++ ) betX[j] = mul( betX[j], fromCols( colX[j].kd ) ) * ( b.scale / pE );
			}
			else if( S.dyeLanes ){
				// mrt-202 (path.cc): every lane goes on, to a source wavelength of its own; one with none to go to ends
				auto goOn = [&]( float& l, float3& be, float& pl, const float3& k, float u ){
					float moved;
					const float ls = fluorSource( S, *fl, u, l, moved );
					if( !( ls > 0.0f ) ){ be = f3( 0 );  return; }
					moved = specWhite( S, ls ) / specWhite( S, l ) * moved;
					be = mul( be, k ) * ( moved * b.scale / ( 1.0f - pE ) );
					// (held in a float: two dyes in a row far off their bands pass its range, and 0 x infinity would end the other lanes. It moves the roulette's choice alone)
					if( dyeDrawn ) pl = max3( be ) > 0.0f ? fminf_( pl / moved, 1e30f ) : 0.0f;
					l = ls;
				};
				goOn( lambda, beta, plain0, kfl, uw );
				for( int j = 0; j < nS; j++ ) goOn( lamX[j], betX[j], plainX[j], kflX[j], optics::heroU( uw, j + 1 ) );
			}
			else{
				terminateSecondary();
				float moved;
				const float ls = fluorSource( S, *fl, uw, lambda, moved );
				if( ls <= 0.0f ) break;
				moved = specWhite( S, ls ) / specWhite( S, lambda ) * moved;
				beta = mul( beta, kfl ) * ( moved * b.scale / ( 1.0f - pE ) );
				if( dyeDrawn ) plain0 = plain0 / moved;
				lambda = ls;
			}
		}
		else if( fl && b.diffuse ){
			// the diffuse bounce: the base's reflection or the dye's light, picked by their
			//  albedos; the dye's comes from a shorter wavelength, where the path goes on
			float ul, uw;
			ps.sample2D( depth, PSLOT_FLUOR_B, ul, uw );
			const float sKd = mean3( fromCols( bs.col.kd ) ), pE = sKd / ( sKd + mean3( kfl ) );
			if( ul < pE )
				beta = mul( beta, fromCols( bs.col.kd ) ) * ( b.scale / pE );
			else{
				float moved;
				const float ls = fluorSource( S, *fl, uw, lambda, moved );
				if( ls <= 0.0f ) break;
				moved = specWhite( S, ls ) / specWhite( S, lambda ) * moved;
				beta = mul( beta, kfl ) * ( moved * b.scale / ( 1.0f - pE ) );
				if( dyeDrawn ) plain0 = plain0 / moved;
				lambda = ls;
			}
		}
		else{
			beta = mul( beta, bs.weight( b, bs.col ) );
			for( int j = 0; j < nS; j++ ) betX[j] = mul( betX[j], bs.weight( b, colX[j] ) );
		}
		prevFog = false;
#ifdef MRT_GLOSS_LIGHTS
		prevRough = bs.mirrorA > 0.0f;
#endif
		prevX1 = bounces == 0;		// (before its own bounce is counted, below)
		pdfPrev = b.pdf;
		specular = b.specular;
		if( b.countsBounce ) bounces++;
#ifdef MRT_LAMP_ALL
		const bool takes = later && !b.specular && surfNarrow( bs.sf, b.wi ) < lampCls;		// mrt-212 (path.cc): from here on this surface collects the lamp paths
#endif
#ifdef MRT_NEAR
		nearK = 0.0f;		// mrt-212
#define LAMP_NEAR_K nearHereK
#define LAMP_NEAR_ROUGH_K nearRoughK
#else
#define LAMP_NEAR_K 0.0f
#define LAMP_NEAR_ROUGH_K 0.0f
#endif
#ifdef MRT_LAMP_WAX
		if( walkQ > 0.0f ){		// mrt-173: the matt bounce where a walk came out
#ifdef MRT_LAMP_ALL
			if( lampFirst || walkLook ) lampCls = 0;		// (its walk was x1's)
#endif
			lampQ = dot( b.wi, walkG ) > 0.0f ? walkQ : 0.0f;
			lampFirst = lampGl = false;
#ifdef MRT_LAMP_ALL
			lampDeep = !walkLook;  lampCos = dot( ns, b.wi );  lampDens = 1.0f;		// (walkLook: as where the camera sees it first)
			lampQ *= lampTilt( lampCos, dot( b.wi, walkG ) );
#endif
		}
		else
#endif
#ifdef MRT_LAMP_ALL
		if( hairQ > 0.0f ){		// mrt-206: a hair (path.cc)
			float dens;
			const float way = strandWay( bs, lampG, b.wi, dens );
			lampQ = lampSeenHere ? strand::seen( hairQ, dot( lampG, b.wi ), dens * INV_PI ) : lampTimes( hairQ, way );
			lampFirst = lampGl = false;
			lampDeep = !lampSeenHere;  lampCos = 1.0f;  lampDens = lampDeep && lampQ > 0.0f ? dens : 1.0f;
#ifdef MRT_NEAR
			nearK = 0.0f;
#endif
		}
		else
		if( b.specular && bs.glossA > 0.0f ){		// mrt-207: a rough mirror share, weighed apart: as roughQ says
			lampQ = !( roughQ > 0.0f ) || dot( b.wi, lampG ) <= 0.0f ? 0.0f
				: lampSeenHere ? roughQ * glossDens( bs.glossy, b.wi ) * lampTilt( dot( ns, b.wi ), dot( b.wi, lampG ) ) : nearRoughTo( bs, lampG, b.wi, roughQ, LAMP_NEAR_ROUGH_K ) * roughWay( bs, lampG, b.wi );
			lampCos = dot( ns, b.wi );
			lampDens = lampQ > 0.0f ? glossDens( bs.glossy, b.wi ) : 1.0f;
			lampGl = lampQ > 0.0f && !lampSeenHere;		// (seen first: the lamp straight onto it is no lamp path's)
			lampFirst = lampDeep = false;
#ifdef MRT_NEAR
			if( nearA > 0.0f && nearRough && lampQ > 0.0f ){ nearK = nearjoin::from( nearA, lampPaths(), lampDens * lampCos * INV_PI );  nearX1 = p; }		// mrt-212
#endif
		}
		else
#endif
		if( lampSeenHere || lampQ > 0.0f ){		// mrt-160: after a sharp mirror (not the first vertex), or as matt
#ifdef MRT_LAMP_ALL
			if( takes ) lampQ = surfDens( bs.sf, b.wi ) * laterSeen;
			else
#endif
			if( !b.specular ) lampQ = lampPc > 0.0f ? lampPc * surfDens( bs.sf, b.wi ) : LAMP_NEAR_TO( lampOn, LAMP_NEAR_K, surfDens( bs.sf, b.wi ) );
			else if( lampSeenHere || !lampOk || m.gloss > 0.0f || ( !( params.lamp.surf[surf].bits & LAMP_RELIEF ) && ( !( params.lamp.surf[surf].bits & LAMP_EVEN ) || m.photonFallback ) ) ) lampQ = 0.0f;
			if( ( sheet ? fabsf( dot( b.wi, lampG ) ) : dot( b.wi, lampG ) ) <= 0.0f ) lampQ = 0.0f;
#ifdef MRT_NEAR
			if( nearA > 0.0f && !b.specular && nearBody && lampQ > 0.0f ){		// mrt-212
				nearK = nearjoin::from( nearA, lampPaths(), surfDens( bs.sf, b.wi ) * ( sheet ? fabsf( dot( b.wi, ns ) ) : dot( b.wi, ns ) ) * INV_PI );
				nearX1 = p;
			}
#endif
			lampFirst = lampGl = false;
#ifdef MRT_LAMP_ALL
			lampQ *= lampTilt( dot( ns, b.wi ), dot( b.wi, lampG ) );
			if( b.specular ){
				if( m.kind != MAT_PHONG ) lampQ = 0.0f;
				lampQ *= lampTilt( dot( wo, lampG ), dot( wo, ns ) );
				lampGl = lampQ > 0.0f;
			}
			else{
				lampDeep = !lampSeenHere && !takes;  lampCos = sheet ? fabsf( dot( ns, b.wi ) ) : dot( ns, b.wi );
				lampDens = lampDeep && lampQ > 0.0f ? surfDens( bs.sf, b.wi ) : 1.0f;
			}
#endif
		}
#ifdef MRT_SECOND
		// (path.cc) the second look: from an x1 on, or this was its x2 (a sharp mirror passes the path on)
		if( params.merge.second > 0.0f && !x2Done && ( !b.specular || bs.glossA > 0.0f ) ){
			const bool wasOn = x2On;
			x2On = false;
			if( b.specular || walkExit || walkQ > 0.0f || hairQ > 0.0f || !( lampQ > 0.0f ) );
			else if( lampSeenHere ){ x2On = farHere && surfNarrow( bs.sf, b.wi ) == 0;  x2Len = 0.0f;  x2Least = params.merge.second * length( p - params.merge.eye ); }
			else if( wasOn && seenX2 > 0.0f ){ x2Done = true;  x2Ratio = seenX2 / lampOn; }		// (lampOn has x1's density in it)
		}
#endif
#ifdef MRT_LAMP_ALL
		// mrt-212 (path.cc lt.cls): a surface that only passes the lamp paths on leaves it as it is
		if( walkExit ? !( walkQ > 0.0f ) : lampSeenHere || takes || !( lampQ > 0.0f ) )
			lampCls = !( params.merge.widest && lampQ > 0.0f ) || hairQ > 0.0f ? 0 : b.specular ? glossNarrow( bs.glossy, b.wi ) : surfNarrow( bs.sf, b.wi );		// (specular with a q: seen first, a wide rough mirror share)
		if( params.fogRays.on ) lampFoggy = lampQ > 0.0f && !walkExit && !( hairQ > 0.0f ) && ( b.specular ? lampSeenHere ? glossFog( bs.glossy, b.wi ) : lampFoggy
			: ( lampSeenHere || lampFoggy ) && surfFog( bs.sf, b.wi ) );		// (nor behind a hair)
		if( lampCls > 0 || lampFoggy ) eyeDist += tHit;		// (eyeLen is under 0: a mirror share that the look goes past leaves no class)
#endif
#ifdef MRT_IMAGE_PLAIN
		const float eyeKWas = eyeK;
#endif
#if defined( MRT_MESH_JOIN ) && defined( MRT_LAMP_ALL )
		// mrt-193 (path.cc eyeMirror): a sharp mirror share is glass to the look: the next surface that is neither
		//  merges the lamp paths' hits. The path's length goes on through it
		//  The lamp images' points go by it as well (lamp_image.h), where its chance is the material's own: pointsGo, and k as theirs
		//  (mesh_join.cuh imageRay): the chance of this share and that of going on with this throughput. 0: no point goes this way
		if( b.specular && !b.countsBounce && m.kind == MAT_PHONG && eyeWas >= 0 && ( eyeWas & ( EYE_MIRROR - 1 ) ) < IMAGE_FAR ){
			const bool pointsGo = params.lampSeen.on && params.lampSeen.mirror && ( params.lamp.surf[surf].bits & LAMP_IMAGE_MIRROR ) && bounces < IMAGE_LOBES;
			if( params.merge.hits || pointsGo ){
				eyeLen = ( ( eyeWas & ~EYE_LOBE ) + 1 ) | EYE_MIRROR;  eyeDist += tHit;
				eyeK = pointsGo ? split::alongMirror( eyeK, bs.pMirror, max3( meanBeta() ), depth, splitting && bounces == 0 ) : 0.0f;
			}
		}
		// mrt-207: so is a narrow rough one (surface.h looksPast; a wide one was joined and looked at above). It costs a bounce, which the look
		//  leaves out of what a hit may have had (MergeAt::bounces). The points go by it too, unless there were more than a point counts (bounces: this one is in it), and k is as at any share after a bounce
		if( b.specular && bs.glossA > 0.0f && surf::looksPast( bs.glossA ) && eyeWas >= 0 && ( eyeWas & ( EYE_MIRROR - 1 ) ) < IMAGE_FAR ){
			const bool pointsGo = params.lampSeen.on && ( params.lamp.surf[surf].bits & LAMP_IMAGE_MIRROR ) && bounces <= IMAGE_LOBES;
			if( params.merge.hits || pointsGo ){
				eyeLen = ( ( eyeWas & ~EYE_LOBE ) + 1 ) | EYE_MIRROR | EYE_LOBE;  eyeDist += tHit;
				eyeK = pointsGo ? split::alongMirror( eyeK, bs.pMirror, max3( meanBeta() ), depth, false ) : 0.0f;
			}
		}
#endif
#if defined( MRT_IMAGE_PLAIN ) && defined( MRT_LAMP_SPECTRAL )
		// path.cc: k and the light by the points' own numbers: the chance bs.pMirror reads the lanes, theirs (GpuLampSurf::pick) the plain colour
		if( ptsOn && b.specular && eyeLen >= 0 ){
			const float pick = params.lamp.surf[surf].pick;
			const bool pointsGo = ( params.lamp.surf[surf].bits & LAMP_IMAGE_MIRROR ) && bounces - ( b.countsBounce ? 1 : 0 ) < IMAGE_LOBES;
			eyeT = mul( eyeT, bs.Rp ) * ( b.scale * bs.pMirror );
			eyeKept = imageTopP( ptsLam(), eyeT );
			eyeK = pointsGo && eyeKWas > 0.0f ? split::alongMirror( eyeKWas, pick, imageTopK( ptsLam(), eyeT ) / ( eyeKWas * pick ), depth, splitting && bounces == 0 ) : 0.0f;
		}
#endif
#ifdef MRT_IMAGE_BODIES
		// path.cc: the points' way goes on by the mirror share, or by a narrow lobe of the body: k and the light by their own numbers
		if( ptsOn && b.specular ){
			const bool pointsGo = ptsWas >= 0 && ( params.lamp.surf[surf].bits & LAMP_IMAGE_MIRROR ) && bounces - ( b.countsBounce ? 1 : 0 ) < IMAGE_LOBES;
			if( eyeWas < 0 && pointsGo && ptsWas < IMAGE_FAR ){ ptsLen = ptsWas + 1;  ptsLobe = m.gloss > 0.0f; }
			ptsE = 0.0f;
			if( eyeLen >= 0 || ptsLen >= 0 ){
				const float pickPm = ptsBody ? params.lamp.surf[surf].pick / params.lamp.surf[surf].pm : bs.pMirror;
				eyeT = mul( eyeT, bs.Rp ) * ( b.scale * bs.pMirror );
				eyeKept = imageTopP( ptsLam(), eyeT );
				eyeK = pointsGo && eyeKWas > 0.0f ? split::alongMirror( eyeKWas, pickPm, imageTopK( ptsLam(), eyeT ) / ( eyeKWas * pickPm ), depth, splitting && bounces == 0 ) : 0.0f;
			}
		}
		if( pts.go && !b.specular ){
			PtsWay on;
			if( ptsWay( bs.sf, pts, b.wi, on ) ){
				ptsLen = ptsWas + 1;
				eyeT = on.T;  eyeK = on.k;  eyeKept = on.kept;  ptsE = on.e;
				ptsLobe = false;
			}
		}
#endif
		if( b.specular ){		// the mirror lobe: a chain's R vertex, or not a chain
			if( mneeTrack ){
				if( mneeLen == 0 && !b.countsBounce && m.kind == MAT_PHONG && ( m.mneeMirror || ( m.mneeChain & CHAIN_FLAT ) ) && !relief && !walkExit ){
					mneeLen = 1;  mneeR = true;
					mneeFlat = ( m.mneeChain & CHAIN_FLAT ) != 0;  mneeFaint = ( m.mneeChain & CHAIN_FAINT ) != 0;
				}
				else mneeTrack = false;
			}
		}
		else{		// a new start for a manifold chain (or none)
			mneeTrack = mneeHere;
			mneeWide = mneeHere && chainAt && surfNarrow( bs.sf, b.wi ) == 0;
			mneeLen = 0;
			mneeR = false;
		}
		if( m.kind != MAT_PHONG )
			causticCovered = false;
		else if( b.specular ){
			if( causticCovered && !m.causticCaster ) causticCovered = false;	// photons don't come this way
			if( m.photonFallback ) causticFb = true;
			if( m.photonFallback & PHOTON_ONLY ) causticOnly = true;
		}
		else if( !b.diffuse )
			causticCovered = false;		// the GGX lobe: photons don't come this way
		else{
			causticCovered = causticHere;
			causticFb = causticOnly = false;
		}
		if( solid || relief ){
			const float g = bs.sf.through( toLw( b.wi ) );
			if( g <= 0.0f ) break;		// into the solid or the surface: lost
			beta = beta * g;
			scaleX( g );
		}
		// mrt-102: a dead hero goes on while a secondary lives (path.cc deadAll)
		bool deadX = true;
		for( int j = 0; j < nS; j++ ) if( max3( betX[j] ) > 0.0f ) deadX = false;
		if( max3( beta ) <= 0.0f && deadX ) break;
		pPrev = p;
		tShell = 0.0f;
		shellRun = 0;
		// texture filtering: a perfect mirror carries the differentials; any other bounce drops them
		if( b.specular && !b.countsBounce )
			rd = tfTransfer( rd, th, p, ns, ngFront ? 1.0f : -1.0f, []( float3 dd, float3 nv, float3& out ){
				out = dd - nv * ( 2.0f * dot( dd, nv ) );
				return true;
			} );
		else
			rd = noDiff();
		o = leave( p, gn, b.wi, off );
		d = b.wi;
		// Russian roulette after bounce 3
#ifdef MRT_GLASS_SPLIT
		if( splitting && bounces == 0 ){		// mirrors and glass only so far
			if( floorEnds( c2, depth ) ) break;
		}
		else if( depth >= 3 && nS > 0 ){
#else
		if( depth >= 3 && nS > 0 ){
#endif
			// mrt-102: on the lanes' mean throughput (path.cc roulette)
			float w = cw0;
			for( int j = 0; j < nS; j++ ) w += cwX[j];
			const float q = ( fmaxf_( split::ends<float>( depth, b.specular, params.longLives != 0 ), 1.0f - max3( plainSum() / w ) ) );
			if( c2 < q ) break;
			beta = beta / ( 1.0f - q );
			for( int j = 0; j < nS; j++ ) betX[j] = betX[j] / ( 1.0f - q );
		}
		else if( depth >= 3 ){
			const float q = ( fmaxf_( split::ends<float>( depth, b.specular, params.longLives != 0 ), 1.0f - max3( plainBeta() ) ) );
			if( c2 < q ) break;
			beta = beta / ( 1.0f - q );
		}
#ifdef MRT_GLASS_SPLIT
		over = false;
		} while( false );
		if( !over ) continue;
		if( camSplit && !splitDone ) *camSplit += L;
		if( numWaiting == 0 ) break;
		// the next branch, from the glass where it was left (path.cc)
		const Branch& next = waiting[--numWaiting];
		take( next );
#ifdef MRT_SECOND
		x2On = x2Done = false;		// (branches are left before any bounce)
#endif
		for( int j = 0; j < 3; j++ ) lamX[j] = lamCam[j];
		plainNow();
		if( nS == 0 && lone != 1.0f ) plain0 = plain0 / lone;		// (left when alone: its beta has it)
		depth = next.depth;
		if( camSplit && !splitDone ) *camSplit = *camSplit - L;
		bounces = 0;
		walked = f3( 1 );
		specular = true;		// (pdfPrev: take)
		prevFog = false;
		skip = -1;
		causticCovered = causticFb = causticOnly = false;
		mneeTrack = mneeR = false;
		mneeLen = 0;
#ifndef MRT_LAMP_ALL		// (else the branch's own: take)
		lampFirst = lampGl = false;
		lampQ = 0.0f;
#endif
#ifdef MRT_MESH_JOIN
		eyeFar = farAsk = false;
#endif
	}
	ps.branch = 0;
#else
	}
	if( camSplit && !splitDone ) *camSplit = L;
#endif
	if( numGlow > 0 ) L = endGlow( numGlow, ps, L );
	return L;
}

// mray.cc samplePlan: sample k's cell of the n x n grid and its shutter slice, from the
//  pixel's stream 0 (the CPU's generator: the same cells and slices as the CPU)
static __device__ void samplePlan( unsigned long long pixel, int k, int& cell, int& slice ){
	Rng r;
	r.seed( params.noise.list ? params.noise.seed : params.seed, pixel, 0 );		// (mrt-209: one plan for all of a pass's samples)
	pixelPlan( params.nGrid, k, params.adaptive != 0, [&r]{ return r.next(); }, cell, slice );
}

// mray.cc lensPoint: a random point of the aperture (unit disc, or a polygon's fan).
//  In float (double sin/cos here crashed OptiX 9.1's compiler); the same draws as the CPU
static __device__ void lensPoint( Rng& rng, float& lx, float& ly ){
	const GpuCamera& cam = params.cam;
	if( cam.blades >= 3 ){
		const float a = 2.0f * PI / cam.blades;
		const int k = min( (int)( rng.uniformD() * cam.blades ), cam.blades - 1 );
		const float a0 = cam.bladeRot + k * a, a1 = a0 + a;
		const float r1 = sqrtf( (float)rng.uniformD() ), r2 = (float)rng.uniformD();
		const float w0 = r1 * ( 1.0f - r2 ), w1 = r1 * r2;
		lx = w0 * cosf( a0 ) + w1 * cosf( a1 );
		ly = w0 * sinf( a0 ) + w1 * sinf( a1 );
	}
	else{
		const float r = sqrtf( (float)rng.uniformD() ), th = 2.0f * PI * (float)rng.uniformD();
		lx = r * cosf( th );  ly = r * sinf( th );
	}
}
// mray.cc lensPointStratified: from this sample's stratified point (DIM_LENS)
static __device__ void lensPointStratified( const PixelSampler& ps, float& lx, float& ly ){
	const GpuCamera& cam = params.cam;
	float u, v;
	ps.stratified2D( DIM_LENS, 0, 1, u, v );
	if( cam.blades >= 3 ){
		const float a = 2.0f * PI / cam.blades;
		const float fu = u * cam.blades;
		const int k = min( (int)fu, cam.blades - 1 );
		u = fu - k;
		const float a0 = cam.bladeRot + k * a, a1 = a0 + a;
		const float r1 = sqrtf( u ), r2 = v;
		const float w0 = r1 * ( 1.0f - r2 ), w1 = r1 * r2;
		lx = w0 * cosf( a0 ) + w1 * cosf( a1 );
		ly = w0 * sinf( a0 ) + w1 * sinf( a1 );
	}
	else
		concentricDisc( u, v, lx, ly );
}

// mray.cc samplePixel, both integrators: the cell's jittered point (pixel_plan.h), the
//  shutter time, the thin lens and cat's eye; the same draws from the sample's stream in
//  the same order as the CPU. dRaw keeps the CPU's length (the edge test reads it)
struct CamRay {
	float3 o, dRaw; RayDiffG diff; double x, y;
	// mrt-76: the camera's wavelength (0: none) and its throughput, the lens's weight
	//  (0: the lens blocked the ray)
	float lambda; float3 lbeta; float weight;
	// mrt-85 (mray.cc samplePixel): the four wavelengths' weights for radiance they
	//  share (wMis), the hero's alone (wHero), and the stars themselves
#ifdef OPT_STAR_SHARES
	float3 wHero, wMis, stars;
#else
	float3 wHero, wMis, wSkip, stars;
#endif
	// mrt-102 (mray.cc samplePixel): a spectral scene's four wavelengths as path lanes
	//  (n = 1: the hero alone, as before)
	CamLanes lanes;
#ifdef MRT_LAMP_LENS
	// mrt-202 (LaunchParams::lensWide): each wavelength's share of wMis, its colour, and its film point (mm)
	float wLane[optics::HERO_N], lbs[3 * optics::HERO_N], land[2 * optics::HERO_N];
#endif
};
// mrt-92: the glare raygens' camera sample: is it scattered by the optics (glScat), and
//  the wings' draw (glU: the angle, glV: the azimuth); the others keep CamRay as it was
struct CamRayG : CamRay {
	int glScat;
	float glU, glV;
#ifdef MRT_CAMERA_AIM
	int glFar;			// mrt-186: scattered far, by the map (glare_aim.h)
	float glW;			//  this sample's weight
#endif
};
template<bool GLARE> struct CamOf { typedef CamRay T; };
template<> struct CamOf<true> { typedef CamRayG T; };

// mrt-85 (mray.cc starNee, camera_optics.h): the stars. One point on the emitters, the
//  rear-plane point uniform in the pixel point's exit pupil bounds, and for each
//  wavelength the film point whose ray reaches it; its light in the PSF's tail, shared with
//  the camera's own rays by the balance heuristic (starWeight; theirs is starSkip)
//  (a template on the raygen's GLARE only so that each raygen has its own copy: a
//  second call site could change how it is inlined into the stars' raygen, mrt-92)
#ifdef OPT_STAR_SHARES
// the lens in the scene, relative to the eye: float keeps its precision far from the origin
template<class C> static __forceinline__ __device__ optics::LensFrame<float> lensFrame( const C& cam ){		// (C: GpuCamera, or the one of cam_now.cuh)
	auto V = []( float3 a ){ return optics::v3<float>( a.x, a.y, a.z ); };
	optics::LensFrame<float> F;
	F.eye = optics::v3<float>( 0, 0, 0 );  F.U = V( cam.U );  F.V = V( cam.V );  F.W = V( cam.W );
	F.unitsPerMm = 1.0f / cam.lens.mmPerUnit;  F.pupilZ = cam.lens.pupilZ;
	return F;
}
template<bool GLARE>
#ifdef MRT_CAMERA_AIM
static __device__ float3 starNee( const float* rect, float fx0, float fy0, const float* lams, const float* lbs, float u, float v, PixelSampler& ps ){
#else
static __device__ float3 starNee( float fx0, float fy0, const float* lams, const float* lbs, float u, float v, PixelSampler& ps ){
#endif
	CAM_AT( cam, ps.time );
	float e0, e1, e2, unused;
	if( ps.stratify ){ ps.stratified2D( DIM_STAR_A, 0, 1, e1, e2 );  ps.stratified2D( DIM_STAR_B, 0, 1, e0, unused ); }
	else{ e0 = (float)ps.rng.uniformD();  e1 = (float)ps.rng.uniformD();  e2 = (float)ps.rng.uniformD(); }
	if( params.numEmitters <= 0 ) return f3( 0 );
	float3 y, ny;
	float pA;
	int picked;
	const float3 E = sampleEmitter( params, e0, e1, e2, y, ny, pA, &picked );
	if( !params.emitters[picked].star || !( pA > 0.0f ) ) return f3( 0 );	// the camera rays' (Scene::starEmitter)
	const optics::LensSystem& L = cam.lens;
	float area0;
#ifdef MRT_CAMERA_AIM
	if( params.camAim.psfSums ){ fx0 = 0.5f * ( rect[0] + rect[2] );  fy0 = 0.5f * ( rect[1] + rect[3] ); }		// mrt-186 (mray.cc starNee)
#endif
	const optics::V3<float> pr = optics::sampleExitPupil<float>( L, fx0, fy0, u, v, area0 );
	auto V = []( float3 a ){ return optics::v3<float>( a.x, a.y, a.z ); };
	const optics::LensFrame<float> F = lensFrame( cam );
	const optics::PsfView P = { cam.psfRow, cam.psfCol, cam.psfN, cam.psfPerUnit };
	float3 out = f3( 0 );
	for( int k = 0; k < optics::HERO_N; k++ ){
		float fx, fy, jac;
		optics::V3<float> ow, dw, o2, d2;
		if( !optics::solveFilmFor<float>( L, F, V( y - cam.eye ), V( ny ), pr.x, pr.y, lams[k], fx0, fy0, fx, fy, ow, dw, jac ) )
			continue;
		const float w = optics::starWeight<float>( L, P, cam.kPsf, lams[k], (float)optics::STAR_CORE, fx0, fy0, fx, fy, pr.x, pr.y, pA, jac, area0
#ifdef MRT_CAMERA_AIM
			, params.camAim.psfSums, rect
#endif
			);
		if( !( w > 0.0f ) ) continue;
		const optics::V3<float> pf = optics::v3<float>( fx, fy, 0.0f );
		if( !optics::traceFromFilm<float>( L, pf, optics::normalized( pr - pf ), lams[k], o2, d2 ) ) continue;
		const float3 o = cam.eye + f3( ow.x, ow.y, ow.z );
		float3 wi = y - o;
		const float dist = length( wi );
		wi = wi / dist;
		if( !( -dot( ny, wi ) > 0.0f ) ) continue;		// the emitter's front only, as the camera ray sees it
		// nothing at all in between (Scene::occluded: a thin sheet blocks it too, as it
		//  would keep the camera ray from seeing the emitter at depth 0)
		if( traceClosest( o, wi, 0.0f, dist * ( 1.0f - 1e-4f ), -1, ps.time ).kind != HIT_MISS ) continue;
		// traced lights are not in the acceleration structure (Scene::lightBlocks)
		if( params.numTraced > 0 && tracedLightBlocks( o, wi, dist * ( 1.0f - 1e-4f ) ) ) continue;
		const float3 B = beerFromEye( o, dist, lams[k], ps.time );		// mrt-203
		out = out + f3( E.x * B.x * lbs[3 * k] * w, E.y * B.y * lbs[3 * k + 1] * w, E.z * B.z * lbs[3 * k + 2] * w );
	}
	return out;
}
// (mray.cc samplePixel): starNee's share of a lamp that the camera ray sees directly
static __device__ float3 starShare( const optics::StarTail<float>& tail, const GlareDirect& lamp, float time ){
	CAM_AT( cam, time );
	const float3 y = lamp.y - cam.eye;
	float w[3];
	optics::starSkip<float>( cam.lens, lensFrame( cam ), tail, optics::v3<float>( y.x, y.y, y.z ), optics::v3<float>( lamp.n.x, lamp.n.y, lamp.n.z ), lamp.pA, w );
	return f3( w[0], w[1], w[2] );
}
#endif
//  STARS: the stars' next-event estimation (starNee) is compiled in. Only the stars'
//  raygen (__raygen__renderStars) has it: inlined into the plain one it changed the
//  compiler's choices elsewhere, and old scenes moved by a level (mrt-85)
//  GLARE (mrt-92): the veiling glare's draw is compiled in, for the same reason (the
//  glare raygens); its scatter is the caller's, after the ink lines (glareCamera)
template<bool STARS, bool GLARE>
#ifdef OPT_STAR_SHARES
//  tail: with STARS, what the camera ray leaves to starShare
static __device__ typename CamOf<GLARE>::T cameraSample( unsigned px, unsigned py, PixelSampler& ps, optics::StarTail<float>* tail = nullptr ){
#else
static __device__ typename CamOf<GLARE>::T cameraSample( unsigned px, unsigned py, PixelSampler& ps ){
#endif
#ifndef MRT_MESH_KEYS
	const GpuCamera& cam = params.cam;
#endif
	int cell = 0, slice = 0;
#ifdef MRT_CAMERA_AIM
	// (the first pass may take more samples than the grid has cells)
	if( !params.noiseMode ) samplePlan( ps.pixel, params.camAim.hits ? params.sampleIndex % ( params.nGrid * params.nGrid ) : params.sampleIndex, cell, slice );
#else
	if( !params.noiseMode ) samplePlan( ps.pixel, params.sampleIndex, cell, slice );
#endif
	const int n = params.nGrid, nSqrd = n * n;
	const double ss = 1.0 / n;
	double x, y;
	if( params.noiseMode ){		// mray.cc samplePixel: the sub-pixel point from DIM_PIXEL
		float u, v;
		if( ps.stratify ) ps.stratified2D( DIM_PIXEL, 0, 1, u, v );
		else{ u = (float)ps.rng.uniformD();  v = (float)ps.rng.uniformD(); }
		x = px + (double)u;  y = py + (double)v;
	}
	else{
		const int ui = cell / n, vi = cell % n;
		x = (double)px + ui * ss + ps.rng.uniformD() * ss;
		y = (double)py + vi * ss + ps.rng.uniformD() * ss;
	}
#ifdef MRT_MESH_KEYS		// mrt-209: the time first, for `cam` is the camera as it is then (the same draws in the same order)
	const double jitter = ps.rng.uniformD();
	double time = ( jitter + slice ) / nSqrd;
	if( ps.stratify && !params.whitted && nSqrd > 1 ) time = ps.shutterTimeStratified( jitter );
	if( params.noiseMode ) time = ps.stratify ? ps.shutterTimeStratified( jitter ) : jitter;
#ifdef MRT_LAMP_ALL
	if( params.merge.hits && params.merge.passTime >= 0.0f ) time = params.merge.passTime;		// mrt-206 (mray.cc samplePixel): merging: the pass's
#endif
	ps.time = (float)time;
	CAM_AT( cam, ps.time );
#endif
	double ur = cam.llu + x * cam.ru, vr = cam.llv + y * cam.rv;
	const double fx = ur / cam.halfDiag, fy = vr / cam.halfDiag;
	if( cam.distortion != 0.0f ){
		const double s = 1.0 + cam.distortion * ( fx * fx + fy * fy );
		ur *= s;  vr *= s;
	}
	typename CamOf<GLARE>::T r;
	r.x = x;  r.y = y;
	r.o = cam.eye;
	r.dRaw = cam.U * (float)ur + cam.V * (float)vr + cam.W * cam.wr;
#ifndef MRT_MESH_KEYS
	const double jitter = ps.rng.uniformD();
	double time = ( jitter + slice ) / nSqrd;
	if( ps.stratify && !params.whitted && nSqrd > 1 ) time = ps.shutterTimeStratified( jitter );
	if( params.noiseMode ) time = ps.stratify ? ps.shutterTimeStratified( jitter ) : jitter;
#ifdef MRT_LAMP_ALL
	if( params.merge.hits && params.merge.passTime >= 0.0f ) time = params.merge.passTime;		// mrt-206 (mray.cc samplePixel): merging: the pass's
#endif
	ps.time = (float)time;
#endif
	// mrt-76: the camera's wavelength (traced lens, diffraction), then the traced lens.
	//  mrt-85: four of them, the hero's u rotated by quarters (camera_optics.h)
	r.lambda = 0.0f;  r.lbeta = f3( 1 );  r.weight = 1.0f;
#ifdef OPT_STAR_SHARES
	r.wHero = r.wMis = f3( 1 );  r.stars = f3( 0 );
#else
	r.wHero = r.wMis = f3( 1 );  r.wSkip = r.stars = f3( 0 );
#endif
	r.lanes.n = 1;  r.lanes.lone = 1.0f;
#ifdef MRT_LAMP_SPECTRAL
	r.lanes.hero0 = 0;
	const bool passSet = cam.pickLambda && !cam.hero && params.lampSpec.passU >= 0.0f;		// mrt-202 (mray.cc): of the pass's wavelengths, which its lamp paths have
#endif
	float lams[optics::HERO_N], lbs[3 * optics::HERO_N];
	// mrt-102 (mray.cc camLanes): a spectral scene's path lanes, each wavelength's share
	//  of wMis (heroLens's wLane); lane k's contribution weight wLane[k] / the lens's
	//  weight (which stays outside), so the lanes' sum is wMis's estimator
	const bool camLanes = cam.pickLambda && !cam.hero && params.spectralLanes > 1;
	float wLane[optics::HERO_N] = { 0.0f, 0.0f, 0.0f, 0.0f };
	const bool lone = camLanes && params.spectral.shape >= 0;		// mrt-202 (mray.cc): the hero picked by lamp_draw.h loneLane
	float often[optics::HERO_N] = { 1.0f, 1.0f, 1.0f, 1.0f };
	auto setLanes = [&](){
		if( !camLanes || r.weight <= 0.0f || !( wLane[1] > 0.0f || wLane[2] > 0.0f || wLane[3] > 0.0f ) ){
			if( lone ){ r.lbeta = r.lbeta / often[0];  r.lanes.lone = 1.0f / often[0]; }		// (the others land outside the pixel: alone from the start)
			return;
		}
		r.lanes.n = optics::HERO_N;
		r.lanes.lone = 1.0f / often[0];
		for( int k = 0; k < optics::HERO_N; k++ ){
			r.lanes.lam[k] = lams[k];
			r.lanes.beta[k] = f3( lbs[3 * k], lbs[3 * k + 1], lbs[3 * k + 2] );
			r.lanes.cw[k] = wLane[k] / r.weight;
		}
	};
	if( cam.pickLambda ){
		float u, v;
		if( ps.stratify ){
			ps.stratified2D( DIM_CAMLAMBDA, 0, 1, u, v );
			// mrt-106: the path lanes' offset stratified (camera_optics.h heroStratU)
#ifdef MRT_LAMP_SPECTRAL
			if( passSet && lone ) u = loneU( params.spectral, params.lampSpec.passU, v, often );
			else if( passSet ) u = passHero( v, r.lanes.hero0 );
			else
#endif
			if( lone ) u = loneU( params.spectral, u * 0.25f, v, often );
			else if( camLanes ) u = optics::heroStratU( u, v );
		}
		else{
			u = (float)ps.rng.uniformD();
#ifdef MRT_LAMP_SPECTRAL
			if( passSet && !lone ) u = passHero( u, r.lanes.hero0 );
			else
#endif
			if( lone ) u = loneU( params.spectral,
#ifdef MRT_LAMP_SPECTRAL
				passSet ? params.lampSpec.passU :
#endif
				fmodf( u, 0.25f ), (float)ps.rng.uniformD(), often );
		}
#ifdef MRT_LAMP_SPECTRAL
		if( lone && passSet ) r.lanes.hero0 = min( 3, (int)( ( u - params.lampSpec.passU ) * 4.0f + 0.5f ) );
#endif
		// Scene::cameraWavelength
		auto wavelength = [&]( float uu, float3& b ){
			return params.spectral.on && !params.whitted
				? cameraWavelength( params.spectral, params.lambdaW, params.lambdaCdf, uu, b )
				: sampleWavelength( params.lambdaW, params.lambdaCdf, uu, b );
		};
		r.lambda = wavelength( u, r.lbeta );
		for( int k = 0; k < optics::HERO_N; k++ ){
			float3 f = r.lbeta;
			lams[k] = k == 0 ? r.lambda : wavelength( optics::heroU( u, k ), f );
			lbs[3 * k] = f.x;  lbs[3 * k + 1] = f.y;  lbs[3 * k + 2] = f.z;
		}
	}
	// mrt-92 (mray.cc samplePixel): veiling glare, is this sample scattered by the optics
	//  (with probability glareF), and if so the wings' angle and azimuth
	//  The stars' camera-side sampling is for unscattered samples only (cam.stars &&
	//  !glScat below; without GLARE that is cam.stars, read where it always was)
	bool glScat = false;
	if constexpr( GLARE ){
		r.glU = r.glV = 0.0f;
#ifdef MRT_CAMERA_AIM
		// mrt-186 (mray.cc samplePixel; glare_aim.h): far with chance Pf, else near or not at all
		r.glFar = 0;  r.glW = 1.0f;
		if( params.camAim.hits ) glScat = true;		// the first pass: as a scattered ray (glareCamera)
		else if( params.camAim.sum ){
			float uSel;
			if( ps.stratify ) ps.stratified2D( DIM_GLARE, 0, 1, uSel, r.glV );
			else{ uSel = (float)ps.rng.uniformD();  r.glV = (float)ps.rng.uniformD(); }
			const float m = cam.glCdf[optics::aimNearBin( glareView() )], Ff = cam.glareF * ( 1.0f - m );
			float& Pf = params.camAim.share[ps.pixel];
			if( Pf == 0.0f ){
#ifdef MRT_MESH_KEYS
				CAM_AT( cam, 0.5f );		// mrt-209 (mray.cc aimShareOf): one chance for all of a pixel's samples
#endif
				const float3 mid = normalize( cam.U * (float)( cam.llu + ( px + 0.5 ) * cam.ru ) + cam.V * (float)( cam.llv + ( py + 0.5 ) * cam.rv ) + cam.W * cam.wr );
				Pf = optics::aimFarShare<float>( { params.camAim.sum, params.camAim.own }, glareView(), optics::v3<float>( mid.x, mid.y, mid.z ), Ff );
			}
			r.glFar = uSel < Pf;
			r.glW = r.glFar ? Ff / Pf : ( 1.0f - Ff ) / ( 1.0f - Pf );
			r.glU = r.glFar ? uSel / Pf : ( uSel - Pf ) / ( 1.0f - Pf ) * ( 1.0f - Ff ) / cam.glareF;
			glScat = r.glFar || r.glU < m;
		}
		else
#endif
		if( cam.glareF > 0.0f ){
			float uSel;
			if( ps.stratify ) ps.stratified2D( DIM_GLARE, 0, 1, uSel, r.glV );
			else{ uSel = (float)ps.rng.uniformD();  r.glV = (float)ps.rng.uniformD(); }
			glScat = uSel < cam.glareF;
			if( glScat ) r.glU = uSel / cam.glareF;
		}
		r.glScat = glScat;
	}
	float su = 0.0f, sv = 0.0f;		// the diffraction draw
	if( cam.diffract ){
		if( ps.stratify ) ps.stratified2D( DIM_DIFFRACT, 0, 1, su, sv );
		else{ su = (float)ps.rng.uniformD();  sv = (float)ps.rng.uniformD(); }
	}
	const optics::PsfView psfView = { cam.psfRow, cam.psfCol, cam.psfN, cam.psfPerUnit };
	if( cam.traced ){
		float u, v;
		if( ps.stratify ) ps.pupilStratified( u, v );
		else{ u = (float)ps.rng.uniformD();  v = (float)ps.rng.uniformD(); }
		// the pixel on the film (mm; the film is the image turned over)
		const double ur0 = cam.llu + (double)px * cam.ru, vr0 = cam.llv + (double)py * cam.rv;
		const float rect[4] = { (float)( -( ur0 + cam.ru ) * cam.filmScale ), (float)( -( vr0 + cam.rv ) * cam.filmScale ),
			(float)( -ur0 * cam.filmScale ), (float)( -vr0 * cam.filmScale ) };
		const float fx0 = (float)( -ur * cam.filmScale ), fy0 = (float)( -vr * cam.filmScale );
		// the stars first: they don't depend on the camera ray getting through
#ifdef MRT_CAMERA_AIM
		if( STARS && cam.stars && !glScat ) r.stars = starNee<GLARE>( rect, fx0, fy0, lams, lbs, u, v, ps );
#elif defined( OPT_STAR_SHARES )
		if( STARS && cam.stars && !glScat ) r.stars = starNee<GLARE>( fx0, fy0, lams, lbs, u, v, ps );
#endif
		optics::V3<float> lo, ld;
#ifdef OPT_STAR_SHARES
		float w, wh[3], wm[3];
#else
		float w, wh[3], wm[3], ws[3];
#endif
#ifdef MRT_LAMP_LENS
		// mrt-202 (mray.cc samplePixel): by the density of the whole film
		const bool wide = params.lensWide.out != nullptr;
		const float film[4] = { (float)( -( cam.llu + (double)cam.numX * cam.ru ) * cam.filmScale ), (float)( -( cam.llv + (double)cam.numY * cam.rv ) * cam.filmScale ),
			(float)( -(double)cam.llu * cam.filmScale ), (float)( -(double)cam.llv * cam.filmScale ) };
		for( float& l : r.land ) l = 0.0f;
#endif
		if( !optics::heroLens<float>( cam.lens, cam.diffract ? &psfView : nullptr, cam.kPsf, fx0, fy0,
#ifdef MRT_LAMP_LENS
				wide ? film :
#endif
				rect, lams, lbs,
#ifdef OPT_STAR_SHARES
				u, v, su, sv, lo, ld, w, wh, wm, STARS && cam.stars && !glScat ? (float)optics::STAR_CORE : 0.0f, STARS ? tail : nullptr,
#else
				u, v, su, sv, lo, ld, w, wh, wm, cam.stars && !glScat ? (float)optics::STAR_CORE : 0.0f, ws,
#endif
#ifdef MRT_LAMP_LENS
				wide ? r.wLane :
#endif
				camLanes ? wLane : nullptr
#ifdef MRT_CAMERA_AIM
				, params.camAim.psfSums
#endif
#ifdef MRT_LAMP_LENS
				, wide ? r.land : nullptr
#endif
				, lone ? often : nullptr ) ){
			r.weight = 0.0f;		// the lens blocks it: vignetting (the stars stay)
#ifdef MRT_CAMERA_AIM
			if constexpr( GLARE ) r.stars = r.stars * r.glW;
#endif
			r.diff = noDiff();
			return r;
		}
		r.weight = w;
		setLanes();
#ifdef MRT_LAMP_LENS
		for( int k = 0; k < 3 * optics::HERO_N; k++ ) r.lbs[k] = lbs[k];
#endif
		r.wHero = f3( wh[0], wh[1], wh[2] );  r.wMis = f3( wm[0], wm[1], wm[2] );
#ifndef OPT_STAR_SHARES
		if( cam.stars && !glScat ) r.wSkip = f3( ws[0], ws[1], ws[2] );
#endif
		const float s = 1.0f / cam.lens.mmPerUnit, zp = cam.lens.pupilZ;
		r.o = cam.eye + ( cam.U * lo.x + cam.V * lo.y + cam.W * ( lo.z - zp ) ) * s;
		r.dRaw = cam.U * ld.x + cam.V * ld.y + cam.W * ld.z;
	}
	// diffraction with the thin lens (mrt-85): the image point moves by a draw from the
	//  aperture's pattern on the film, before the lens
	else if( cam.diffract ){
		float dx, dy, wh[3], wm[3];
#ifdef MRT_CAMERA_AIM
		const double ur0 = cam.llu + (double)px * cam.ru, vr0 = cam.llv + (double)py * cam.rv;
		const float rect[4] = { (float)ur0, (float)vr0, (float)( ur0 + cam.ru ), (float)( vr0 + cam.rv ) };
		optics::heroPsf<float>( psfView, cam.kPsf, lams, lbs, su, sv, dx, dy, wh, wm, camLanes ? wLane : nullptr,
			params.camAim.psfSums, rect, (float)ur, (float)vr, lone ? often : nullptr );
#else
		optics::heroPsf<float>( psfView, cam.kPsf, lams, lbs, su, sv, dx, dy, wh, wm, camLanes ? wLane : nullptr, lone ? often : nullptr );
#endif
		setLanes();		// (r.weight is 1 here, as mray.cc's camWeight)
		r.wHero = f3( wh[0], wh[1], wh[2] );  r.wMis = f3( wm[0], wm[1], wm[2] );
		r.dRaw = cam.U * (float)( ur + dx ) + cam.V * (float)( vr + dy ) + cam.W * cam.wr;
	}
	else if( cam.pickLambda ) r.wHero = r.wMis = r.lbeta;
	if( !cam.traced && cam.aperture > 0.0f ){
		float lx, ly;
		if( ps.stratify ) lensPointStratified( ps, lx, ly );
		else              lensPoint( ps.rng, lx, ly );
		if( cam.catEye > 0.0f ){
			const float ox = cam.catEye * (float)fx, oy = cam.catEye * (float)fy;
			int tries = 0;
			while( ( lx - ox ) * ( lx - ox ) + ( ly - oy ) * ( ly - oy ) > 1.0 ){
				if( ++tries > 32 ){ lx = 0.5f * ox;  ly = 0.5f * oy;  break; }
				lensPoint( ps.rng, lx, ly );
			}
		}
		const float3 focusPt = cam.eye + r.dRaw * ( cam.focusDist / cam.wr * -1.0f );
		r.o = cam.eye + cam.U * (float)( lx * cam.aperture ) + cam.V * (float)( ly * cam.aperture );
		r.dRaw = focusPt - r.o;
	}
	// texture filtering: mray.cc's camera ray differentials, max(1/8, 1/n) pixel over
	r.diff = noDiff();
	if( params.texFilter ){
		const double ds = ss > 0.125 ? ss : 0.125;
		auto pinholeDir = [&]( double xx, double yy ){
			double u2 = cam.llu + xx * cam.ru, v2 = cam.llv + yy * cam.rv;
			if( cam.distortion != 0.0f ){
				const double gx = u2 / cam.halfDiag, gy = v2 / cam.halfDiag;
				const double s = 1.0 + cam.distortion * ( gx * gx + gy * gy );
				u2 *= s;  v2 *= s;
			}
			return cam.U * (float)u2 + cam.V * (float)v2 + cam.W * cam.wr;
		};
		const float3 dUnit = normalize( r.dRaw ), p0 = normalize( pinholeDir( x, y ) );
		auto aimed = [&]( float3 pd ){
			if( cam.traced ) return dUnit + normalize( pd ) - p0;
			if( cam.aperture <= 0.0f ) return pd;
			return ( cam.eye + pd * ( cam.focusDist / cam.wr * -1.0f ) ) - r.o;
		};
		r.diff.ox = r.diff.oy = r.o;
		r.diff.dx = aimed( pinholeDir( x + ds, y ) );
		r.diff.dy = aimed( pinholeDir( x, y + ds ) );
		r.diff.valid = 1;
	}
	return r;
}

// mrt-72 ink lines: mray.cc inkSample (Choudhury & Parker 2009's stencil of rays W
//  pixels around the sample), the same rules in the same order. The pinhole direction
//  through image point (xx, yy), as cameraSample aims its ray
static __device__ float3 pinholeDirAt( double xx, double yy TIME_PARAM ){
	CAM_AT( cam, time );
	double u2 = cam.llu + xx * cam.ru, v2 = cam.llv + yy * cam.rv;
	if( cam.distortion != 0.0f ){
		const double gx = u2 / cam.halfDiag, gy = v2 / cam.halfDiag;
		const double s = 1.0 + cam.distortion * ( gx * gx + gy * gy );
		u2 *= s;  v2 *= s;
	}
	return cam.U * (float)u2 + cam.V * (float)v2 + cam.W * cam.wr;
}
// true if the camera sample r is ink: c its colour (as path mode or Whitted returns it)
static __device__ bool inkSample( const CamRay& r, float time, float3& c, Aov& aov ){
	CAM_AT( cam, time );
	const float3 o = r.o, d = normalize( r.dRaw );
	const Hit h = traceClosest( o, d, 0.0f, INF, -1, time );
	if( h.kind == HIT_MISS ) return false;
	const Shade sh = decodeHit( h, o, d );
	const int sc = hitObject( h );
	if( sc < 0 ) return false;
	const GpuWhitted& w = params.materials[sc].w;
	if( !w.ink ) return false;
	const float tc = h.t;
	const float3 pc = o + d * tc;
	float3 nc = sh.n;
	if( length( nc ) > 0.0f ) nc = normalize( nc );
	if( dot( nc, d ) > 0.0f ) nc = -nc;
	const float gap = w.inkDepth * tc;
	bool edge = false;
	for( int i = 0; i < 8 && !edge; i++ ){
		// the ring's offsets in float: double sin/cos crash OptiX 9.1's compiler (see README)
		const float a = i * ( PI / 4.0f );
		float3 di = pinholeDirAt( r.x + w.inkPixels * cosf( a ), r.y + w.inkPixels * sinf( a ) TIME_ARG( time ) );
		if( cam.traced )
			di = d + normalize( di ) - normalize( pinholeDirAt( r.x, r.y TIME_ARG( time ) ) );
		else if( cam.aperture > 0.0f )
			di = ( cam.eye + di * ( cam.focusDist / cam.wr * -1.0f ) ) - o;
		di = normalize( di );
		const Hit hi = traceClosest( o, di, 0.0f, INF, -1, time );
		if( hi.kind == HIT_MISS ){ edge = true;  break; }
		const int si = hitObject( hi );
		const float3 pi = o + di * hi.t;
		const float above = dot( nc, pi - pc );
		if( above < -gap ){ edge = true;  break; }
		if( si != sc ){
			const bool inkI = si >= 0 && params.materials[si].w.ink;
			if( !inkI ? above > gap : above <= gap && sc < si ) edge = true;
			continue;
		}
		if( w.inkCreaseCos >= -1.0f ){
			float3 ni = decodeHit( hi, o, di ).n;
			if( length( ni ) > 0.0f ) ni = normalize( ni );
			if( dot( ni, di ) > 0.0f ) ni = -ni;
			if( dot( nc, ni ) < w.inkCreaseCos && fabsf( dot( nc, d ) ) < fabsf( dot( ni, di ) ) ) edge = true;
		}
	}
	if( !edge ) return false;
	c = clamp01( w.edgeColor );
	aov.albedo = c;  aov.normal = nc;  aov.ink = 1.0f;
	if( !params.whitted ) c = toLinear( c );
	return true;
}

// mrt-92 (mray.cc samplePixel): veiling glare on the camera ray, after the ink lines.
//  The ray leaving the optics into the scene turns by a draw from the wings
//  (camera_optics.h glareScatter), its differentials with it; nee: the lamps seen
//  through the wings are taken from w0 (glareDirect)
static __device__ void glareCamera( CamRayG& r, PixelSampler& ps, bool nee, float lambda, float3& glNee ){
	auto V = []( float3 a ){ return optics::v3<float>( a.x, a.y, a.z ); };
	const float3 w0 = normalize( r.dRaw );
#ifdef MRT_CAMERA_AIM
	if( params.camAim.hits ){		// mrt-186, the first pass (mray.cc aimSample); glW 0: a ray not to trace
		if( !optics::aimOutside( params.sampleIndex ) ) return;
		CAM_AT( cam, ps.time );
		float pg;
		const float u = (float)ps.rng.uniformD(), v = (float)ps.rng.uniformD();
		const optics::V3<float> t = optics::glareScatter<float>( glareView(), V( w0 ), u, v, pg );
		r.dRaw = f3( t.x, t.y, t.z );
		r.diff = noDiff();
		const float z = dot( r.dRaw, cam.W ) / cam.wr;
		if( z > 0.0f ){
			const float x = ( dot( r.dRaw, cam.U ) / z - cam.llu ) / cam.ru, y = ( dot( r.dRaw, cam.V ) / z - cam.llv ) / cam.rv;
			if( x >= 0.0f && x < (float)cam.numX && y >= 0.0f && y < (float)cam.numY ) r.glW = 0.0f;
		}
		return;
	}
#endif
	if( nee ) glNee = glareDirect( r.o, w0, lambda, ps );
	if( r.glScat ){
#ifdef MRT_CAMERA_AIM
		float pg;
		optics::V3<float> w;
		if( r.glFar ){
			const int bin = optics::aimNearBin( glareView() );
			w = optics::aimScatter<float>( { params.camAim.sum, params.camAim.own }, glareView(), V( w0 ), r.glU, r.glV, bin, params.cam.glCdf[bin], pg );
			r.glW *= pg;
		}
		else w = optics::glareScatter<float>( glareView(), V( w0 ), r.glU, r.glV, pg );
#else
		float pg;
		const optics::V3<float> w = optics::glareScatter<float>( glareView(), V( w0 ), r.glU, r.glV, pg );
#endif
		r.dRaw = f3( w.x, w.y, w.z );
		if( r.diff.valid ){
			auto turn = [&]( float3 a ){
				const optics::V3<float> t = optics::glareTurn<float>( V( w0 ), w, V( a ) );
				return f3( t.x, t.y, t.z );
			};
			r.diff.dx = turn( r.diff.dx );
			r.diff.dy = turn( r.diff.dy );
#ifdef MRT_MESH_JOIN
			double x, y;		// (Scene::lampTurnedDiff: it shares its light with the points of the film point it goes on as)
			if( params.lampSeen.on && params.lampSeen.maps && params.lampSeen.glare && imageFilmOf( r.o, mnD( normalize( r.dRaw ) ), ps.time, x, y ) )
				imageFilmDiff( r.o, normalize( r.dRaw ), x, y, ps.time, r.diff );
#endif
		}
	}
}

// a Whitted camera sample: castRay from the camera (GLARE: the glare's scatter, camera
//  rays only, as mray.cc's Whitted)
template<bool GLARE>
static __device__ float3 whittedSample( unsigned px, unsigned py, PixelSampler& ps, Aov& aov ){
	typename CamOf<GLARE>::T r = cameraSample<false, GLARE>( px, py, ps );
	aov.filmX = r.x;  aov.filmY = r.y;
	if( r.weight <= 0.0f ){ aov.albedo = params.bgW;  aov.normal = f3( 0 );  aov.ink = 0.0f;  return f3( 0 ); }
	if( params.inkOn ){
		float3 c;
		if( inkSample( r, ps.time, c, aov ) ) return c;
	}
	if constexpr( GLARE ){
		if( params.cam.glareF > 0.0f ){
			float3 glNee = f3( 0 );
			glareCamera( r, ps, false, 0.0f, glNee );
		}
	}
	WState st;
	st.ps = &ps;  st.time = ps.time;
	st.primary = 1;  st.hit = 0;  st.ink = 0;
	st.albedo = params.bgW;  st.normal = f3( 0 );
	const float3 c = castRayW( r.o, r.dRaw, 0, st, r.diff );
	aov.albedo = st.albedo;  aov.normal = st.normal;  aov.ink = (float)st.ink;
	return params.cam.pickLambda ? mul( c, r.wMis ) : c;
}

#ifdef MRT_LAMP_ALL
// light that is no finite number, for the report; by the bits: fast maths may take a comparison for granted
static __forceinline__ __device__ void countBad( float3 c, int what, float limit = INF ){
	const float x = fabsf( c.x ) + fabsf( c.y ) + fabsf( c.z );
	if( params.join.counts && ( ( __float_as_uint( x ) & 0x7f800000u ) == 0x7f800000u || x > limit ) ) atomicAdd( params.join.counts + what, 1ull );
}
#endif
static __forceinline__ __device__ void accumulate( unsigned long long pixel, float3 c, Aov aov ){
#ifdef MRT_LAMP_ALL
	countBad( c, JOIN_BAD_CAMERA );
#endif
	// adaptive pass 1 (mray.cc renderTile): the spread of the pixel's pilot samples, and the sum of their squares
	if( params.pilot ){
		float4& lo = params.sampleLo[pixel];
		float4& hi = params.sampleHi[pixel];
		if( params.sampleIndex == 0 ){ lo = hi = make_float4( c.x, c.y, c.z, 0.0f ); }
		else{
			lo = make_float4( fminf( lo.x, c.x ), fminf( lo.y, c.y ), fminf( lo.z, c.z ), 0.0f );
			hi = make_float4( fmaxf( hi.x, c.x ), fmaxf( hi.y, c.y ), fmaxf( hi.z, c.z ), 0.0f );
		}
		// mrt-106: the sum of the pilot samples' squares, for the host's pilotNoise (gpu_host.cc refineFlags)
		float4& sq = params.sampleSq[pixel];
		const float4 c2 = make_float4( c.x * c.x, c.y * c.y, c.z * c.z, 0.0f );
		if( params.sampleIndex == 0 ) sq = c2;
		else sq = make_float4( sq.x + c2.x, sq.y + c2.y, sq.z + c2.z, 0.0f );
	}
	// adaptive, an unrefined pixel's 4 samples (one per quadrant of the cell grid) weighted
	//  by the quadrant's share of the pixel (mray.cc quadrantWeight; 1 for an even n)
	else if( params.adaptive && ( params.nGrid & 1 ) && params.sampleIndex < ADAPT_BASE && !params.refine[pixel] ){
		const int n = params.nGrid, qx = params.sampleIndex & 1, qy = params.sampleIndex >> 1;
		const float w = 4.0f * ( ( qx + 1 ) * n / 2 - qx * n / 2 ) * ( ( qy + 1 ) * n / 2 - qy * n / 2 ) / (float)( n * n );
		c = c * w;  aov.albedo = aov.albedo * w;  aov.normal = aov.normal * w;  aov.ink *= w;
	}
	float one = 1.0f;
	if( params.noise.count ){
		if( !params.noise.list ){
			float4& f = params.noise.first[pixel];		// (and lensSpread's part)
			f = make_float4( f.x + c.x, f.y + c.y, f.z + c.z, 0.0f );
		}
		one = passShare( pixel );
		c = c * one;  aov.albedo = aov.albedo * one;  aov.normal = aov.normal * one;  aov.ink *= one;
	}
	float4& a = params.accum[pixel];
	a = make_float4( a.x + c.x, a.y + c.y, a.z + c.z, a.w + one );
	if( params.filmCells ){		// film_grains (mrt-96): film_grains.h FilmSamples::add
		const int K = params.filmK;
		const unsigned long long w = params.cam.numX;
		const int px = (int)( pixel % w ), py = (int)( pixel / w );
		const int cx = min( K - 1, max( 0, (int)( ( aov.filmX - px ) * K ) ) );
		const int cy = min( K - 1, max( 0, (int)( ( aov.filmY - py ) * K ) ) );
		float4& f = params.filmCells[pixel * K * K + cy * K + cx];
		f = make_float4( f.x + c.x, f.y + c.y, f.z + c.z, f.w + one );
	}
	if( params.noiseMode && !( params.sampleIndex & 1 ) ){		// the even half (mray.cc noiseTile)
		float4& h = params.accumA[pixel];
		h = make_float4( h.x + c.x, h.y + c.y, h.z + c.z, h.w + 1.0f );
	}
	if( params.wantAov ){
		float4& al = params.aovAlbedo[pixel];
		al = make_float4( al.x + aov.albedo.x, al.y + aov.albedo.y, al.z + aov.albedo.z, 0.0f );
		float4& nn = params.aovNormal[pixel];
		nn = make_float4( nn.x + aov.normal.x, nn.y + aov.normal.y, nn.z + aov.normal.z, 0.0f );
		params.aovInk[pixel] += aov.ink;
	}
}

#ifdef MRT_LAMP_LENS
// the pixel that a ray's wavelength k lands in
static __forceinline__ __device__ unsigned long long lensLands( const CamRay& r, int k, float time ){
	CAM_AT( cam, time );
	const float X = ( -r.land[2 * k] / cam.filmScale - cam.llu ) / cam.ru, Y = ( -r.land[2 * k + 1] / cam.filmScale - cam.llv ) / cam.rv;
	return (unsigned long long)min( (unsigned)fmaxf( Y, 0.0f ), cam.numY - 1 ) * cam.numX + min( (unsigned)fmaxf( X, 0.0f ), cam.numX - 1 );
}
// mrt-202 (mray.cc samplePixel, `wide`): light `pre` that the ray's wavelengths share, each added to the pixel its film point
//  falls in; what stays at the ray's own pixel is returned. Rounded up or down by chance, right on average: the unit follows
//  the brightest light, and beside a sun in the sky a dim surface's light can be less than one
static __forceinline__ __device__ float3 lensSpread( const CamRay& r, float3 pre, unsigned px, unsigned py, Rng& rng, float time ){
	CAM_AT( cam, time );		// (the camera the ray was made with, mrt-209)
	const unsigned long long pixel = (unsigned long long)py * cam.numX + px;
	const float one = passShare( pixel );		// (the share of the ray's own pixel)
	float3 own = f3( 0 ), away = f3( 0 );
	for( int k = 0; k < optics::HERO_N; k++ ){
		if( !( r.wLane[k] > 0.0f ) ) continue;
		const float3 e = mul( f3( r.lbs[3 * k], r.lbs[3 * k + 1], r.lbs[3 * k + 2] ) * r.wLane[k], pre );
		unsigned lx = px, ly = py;
		if( k > 0 ){		// (the hero's is this pixel)
			const unsigned long long to = lensLands( r, k, time );
			lx = (unsigned)( to % cam.numX );  ly = (unsigned)( to / cam.numX );
		}
		if( lx == px && ly == py ){ own = own + e;  continue; }
#ifdef MRT_LAMP_ALL
		countBad( e, JOIN_BAD_CAMERA, 4.6e18f * params.lensWide.unit );
#endif
		away = away + e;
		long long* at = params.lensWide.out + 3 * ( (unsigned long long)ly * cam.numX + lx );
		for( int c = 0; c < 3; c++ ){
			const float v = comp( e, c ) * one / params.lensWide.unit;
			if( v > 0.0f ) atomicAdd( (unsigned long long*)at + c, (unsigned long long)( v < 4.6e18f ? v + (float)rng.uniformD() : 4.6e18f ) );
		}
	}
	if( params.noise.count && !params.noise.list ){		// mrt-209 (accumulate() adds what stays)
		float4& f = params.noise.first[pixel];
		f = make_float4( f.x + away.x, f.y + away.y, f.z + away.z, 0.0f );
	}
	return own;
}
#endif

// the camera's samples (mray.cc samplePixel); STARS: with the stars (cameraSample);
//  GLARE (mrt-92): with the veiling glare
template<bool STARS, bool GLARE>
static __device__ __forceinline__ void renderSample(){
	const uint3 idx = optixGetLaunchIndex();
	const GpuCamera& cam = params.cam;
	unsigned px = idx.x, py = params.rowStart + idx.y;
	if( params.noise.list ){		// mrt-209: the launch goes over the list, cam.numX places a row
		const unsigned long long place = (unsigned long long)py * cam.numX + px;
		if( place >= params.noise.listed ) return;
		const unsigned to = params.noise.list[place];
		px = to % cam.numX;  py = to / cam.numX;
	}
	if( px >= cam.numX || py >= cam.numY ) return;
	const unsigned long long pixel = (unsigned long long)py * cam.numX + px;
	// adaptive pass 2: only the pixels pass 1 flagged
	if( params.adaptive && params.sampleIndex >= ADAPT_BASE && !params.refine[pixel] ) return;
	// noise-target sampling: only the pixels still sampling
	if( params.noiseMode && !params.refine[pixel] ) return;

	// mray.cc samplePixel: this sample's own stream and Sobol points
	PixelSampler ps;
	ps.stratify = params.stratify != 0;
	ps.even = params.stratify == 2;
	ps.seed = params.seed;  ps.pixel = pixel;
	ps.k = params.sampleIndex;  ps.count = params.sampleCount;
	if( params.noise.list ){ ps.k = (int)params.noise.had[pixel]++;  ps.count = params.noise.extras; }		// mrt-202 (a pixel is in a launch once)
	ps.rng.seed( params.seed, pixel, (uint64_t)ps.k + 1 );

#ifndef MRT_LAMP_ALL
	// (not in the programs with the lamp paths, nor the ink lines below: Scene::buildLampPaths refuses both, and gpu_host.cc sees to
	//  it. 35 of the raygen's ray calls, compiled with all that is alive around them)
	if( params.whitted ){
		Aov aov;
		const float3 c = whittedSample<GLARE>( px, py, ps, aov );
		accumulate( pixel, c, aov );
		return;
	}
#endif

#ifdef OPT_STAR_SHARES
	optics::StarTail<float> tail;
	typename CamOf<GLARE>::T r = cameraSample<STARS, GLARE>( px, py, ps, STARS ? &tail : nullptr );
#else
	typename CamOf<GLARE>::T r = cameraSample<STARS, GLARE>( px, py, ps );
#endif
	Aov aov;
	aov.albedo = params.bgBottom;  aov.normal = f3( 0 );  aov.ink = 0.0f;
	aov.filmX = r.x;  aov.filmY = r.y;
#ifdef MRT_CAMERA_AIM
	const bool looking = params.camAim.hits != nullptr;		// mrt-186: the first pass
	if( looking ){
		params.camAim.hits[(unsigned long long)idx.y * cam.numX + px] = { -1, 0.0f, 0.0f };
		if( r.weight <= 0.0f ) return;
	}
#endif
	if( r.weight <= 0.0f ){ accumulate( pixel, r.stars, aov );  return; }	// the lens blocked it
#ifndef MRT_LAMP_ALL
#ifdef MRT_CAMERA_AIM
	if( params.inkOn && !looking ){
#else
	if( params.inkOn ){
#endif
		float3 c;
		if( inkSample( r, ps.time, c, aov ) ){ accumulate( pixel, c, aov );  return; }
	}
#endif
	// mrt-92: veiling glare (mray.cc samplePixel): the scatter and the glare's direct
	//  light; glMis: a scattered camera ray leaves the lamps it hits directly to it
	float3 glNee = f3( 0 );
	bool glScat = false, glMis = false;
	if constexpr( GLARE ){
#if defined( MRT_CAMERA_LENS ) && defined( MRT_MESH_JOIN )
		const float3 w0 = normalize( r.dRaw );
#endif
		if( cam.glareF > 0.0f ) glareCamera( r, ps, cam.glareNee != 0, cam.hero ? r.lambda : 0.0f, glNee );
#if defined( MRT_CAMERA_LENS ) && defined( MRT_MESH_JOIN )
		ps.camShare = r.glW * passShare( pixel );		// mrt-211 (mray.cc samplePixel): for the lamp images' report
		ps.camFar = dot( w0, normalize( r.dRaw ) ) < IMAGE_TURN_FAR;
#endif
		glScat = r.glScat != 0;
		glMis = glScat && cam.glareNee;
#ifdef MRT_CAMERA_AIM
		if( !( r.glW > 0.0f ) ){		// mrt-186: this ray brings nothing
			if( !looking ) accumulate( pixel, cam.pickLambda && cam.hero ? mul( r.wMis, glNee ) : glNee * r.weight, aov );
			return;
		}
#endif
	}
#ifdef MRT_MESH_JOIN
	if( params.lampSeen.on && params.lampSeen.lens ) ps.camCell = imageCellOf( r.x, r.y, r.o, r.dRaw, ps.time );
#endif
	const float dl = length( r.dRaw );
	// mrt-85 (mray.cc samplePixel): radiance the four wavelengths share takes wMis, what
	//  only the hero's path could carry (after a dispersive glass) wHero. One call site:
	//  a second one changed the compiler's inlining, and old scenes moved by a level
	const bool hero = cam.pickLambda && cam.hero;
	float3 pre = f3( 0 );
#ifdef MRT_MESH_JOIN
	if( params.lampSeen.thinFinds ){		// mrt-202 (thinWeight): what this sample's light is multiplied by below, and in accumulate
		float k = passShare( pixel );
		if( params.adaptive && ( params.nGrid & 1 ) && params.sampleIndex < ADAPT_BASE && !params.refine[pixel] ){
			const int n = params.nGrid, qx = params.sampleIndex & 1, qy = params.sampleIndex >> 1;
			k *= 4.0f * ( ( qx + 1 ) * n / 2 - qx * n / 2 ) * ( ( qy + 1 ) * n / 2 - qy * n / 2 ) / (float)( n * n );
		}
#ifdef MRT_CAMERA_AIM
		if constexpr( GLARE ) k *= r.glW;
#endif
		const uint3 li = optixGetLaunchIndex();
		GpuThinRay& to = params.lampSeen.thinRays[(unsigned long long)li.y * cam.numX + li.x];
		to.from = r.o;  to.after = hero ? r.wHero * k : f3( r.weight * k );
		to.before[0] = hero ? r.wMis * k : to.after;
		to.pixel[0] = (unsigned)pixel;  to.n = 1;
#ifdef MRT_LAMP_LENS
		if( hero && params.lensWide.out ){		// (lensSpread, below: each wavelength's share in the pixel that it lands in)
			to.before[0] = f3( 0 );
			for( int j = 0; j < optics::HERO_N; j++ ){
				if( !( r.wLane[j] > 0.0f ) ) continue;
				const float3 w = f3( r.lbs[3 * j], r.lbs[3 * j + 1], r.lbs[3 * j + 2] ) * ( r.wLane[j] * k );
				const unsigned at = (unsigned)( j ? lensLands( r, j, ps.time ) : pixel );
				if( at == (unsigned)pixel ) to.before[0] = to.before[0] + w;
				else{ to.before[to.n] = w;  to.pixel[to.n++] = at; }
			}
		}
#endif
	}
#endif
	typename DirectOf<STARS || GLARE>::T direct;
	if constexpr( STARS || GLARE ){ direct.c = f3( 0 );  direct.pdf = 0.0f;  direct.pdfOn = glMis; }
	else direct = f3( 0 );
#ifdef MRT_CAMERA_AIM
	float3 c =
#else
	const float3 c =
#endif
		tracePath( r.o, r.dRaw / dl, dl, ps.time, ps, aov, r.diff, r.lambda, hero ? f3( 1 ) : r.lbeta,
		hero ? &pre : nullptr, ( hero && cam.stars && !glScat ) || glMis ? &direct : nullptr,
		r.lanes.n > 1 || r.lanes.lone != 1.0f
#ifdef MRT_LAMP_SPECTRAL
			|| r.lanes.hero0
#endif
			? &r.lanes : nullptr );
#ifdef MRT_CAMERA_AIM
	if constexpr( GLARE ){
		if( looking ){
			const float3 l = c - direct.c, w = r.dRaw / dl;
			params.camAim.hits[(unsigned long long)idx.y * cam.numX + px] = { optics::aimCell<float>( optics::v3<float>( w.x, w.y, w.z ) ),
				fmaxf( l.x, fmaxf( l.y, l.z ) ), fmaxf( c.x, fmaxf( c.y, c.z ) ) };
			return;
		}
		c = c * r.glW;  pre = pre * r.glW;  direct.c = direct.c * r.glW;  r.stars = r.stars * r.glW;
	}
#endif
#ifdef OPT_STAR_SHARES
	float3 wSkip = f3( 0 );		// a lamp seen directly: starNee's share of it
	if constexpr( STARS ) if( hero && cam.stars && !glScat && direct.pA > 0.0f ) wSkip = starShare( tail, direct, ps.time );
#endif
	if constexpr( GLARE ){
		// (pdfOn has tracePath report the traced lights too; direct.pdf is unused now)
		if( hero ){
			if( glMis )
				accumulate( pixel, mul( r.wMis, pre - direct.c + glNee ) + mul( r.wHero, c - pre ), aov );
			else
#ifdef OPT_STAR_SHARES
				accumulate( pixel, mul( r.wMis, pre + glNee ) - mul( wSkip, direct.c ) + mul( r.wHero, c - pre ) + r.stars, aov );
#else
				accumulate( pixel, mul( r.wMis, pre + glNee ) - mul( r.wSkip, direct.c ) + mul( r.wHero, c - pre ) + r.stars, aov );
#endif
		}
		else
			accumulate( pixel, ( glMis ? c - direct.c + glNee : c + glNee ) * r.weight, aov );
	}
#ifdef MRT_LAMP_LENS
	else if( hero && params.lensWide.out )		// (never with stars, diffraction or glare)
		accumulate( pixel, lensSpread( r, pre, px, py, ps.rng, ps.time ) + mul( r.wHero, c - pre ), aov );
#endif
#ifdef OPT_STAR_SHARES
	else if( hero ){
		if constexpr( STARS ) accumulate( pixel, mul( r.wMis, pre ) - mul( wSkip, direct.c ) + mul( r.wHero, c - pre ) + r.stars, aov );
		else accumulate( pixel, mul( r.wMis, pre ) + mul( r.wHero, c - pre ), aov );
	}
#else
	else if( hero )
		accumulate( pixel, mul( r.wMis, pre ) - mul( r.wSkip, direct ) + mul( r.wHero, c - pre ) + r.stars, aov );
#endif
	else
		accumulate( pixel, c * r.weight, aov );
}
// each of these four is the whole path tracer, and OptiX compiles every one that is in the IR, used or not. The biggest
//  IRs (MRT_LAMP_ALL, MRT_LAMP_LENS) have the plain one alone, and others (MRT_CAMERA_LENS, mrt-179) the last alone, for every
//  camera with stars or glare: what a camera has is asked at run time, and where it has no glare that adds nothing
#ifndef MRT_CAMERA_LENS
extern "C" __global__ void __raygen__render(){ renderSample<false, false>(); }
#endif
#ifndef MRT_RUN_SWITCHES
// mrt-85: the traced camera with diffraction sampling the lamps (GpuCamera::stars)
extern "C" __global__ void __raygen__renderStars(){ renderSample<true, false>(); }
// mrt-92: the veiling glare (GpuCamera::glareF > 0), without and with the stars
extern "C" __global__ void __raygen__renderGlare(){ renderSample<false, true>(); }
#endif
#if !defined( MRT_RUN_SWITCHES ) || defined( MRT_CAMERA_LENS )
extern "C" __global__ void __raygen__renderStarsGlare(){ renderSample<true, true>(); }
#endif

//////////// caustic photons (photon.cc, on the GPU) ////////////

// a direction uniform in the cone of half-angle acos(cosMax) around axis
static __forceinline__ __device__ float3 sampleCone( float3 axis, float cosMax, float u, float v ){
	const float c = 1.0f - u * ( 1.0f - cosMax ), s = sqrtf( fmaxf_( 0.0f, 1.0f - c * c ) ), phi = 2.0f * PI * v;
	float3 a, b;
	frameAround( axis, a, b );
	return a * ( s * cosf( phi ) ) + b * ( s * sinf( phi ) ) + axis * c;
}

// Scene::tracePhoton: one photon from o along d with flux phi; unfold: times the squared
//  path length when stored (an untraced area light). Stored at the first diffuse surface
//  after a specular one; on along that surface's mirror lobe if it is a caustic mirror
//  lampsHave: lamp paths start from this lamp (lamp_paths.h mapsOnly)
static __device__ void tracePhoton( float3 o, float3 d, float3 phi, bool unfold, bool lampsHave, Rng& rng ){
	int specularCount = 0;
	int met = 0;		// the photonFallback casters it met (LaunchParams::causticFallback): PHOTON_*
	float pathLen = 0.0f, lambda = 0.0f;
	GlassIn inside = 0;			// mrt-203: Beer's law as in tracePath (no map in a spectral scene)
	d = normalize( d );
	for( int depth = 0; depth < 24; depth++ ){
		const Hit h = traceClosest( o, d, 0.0f, INF );
		if( h.kind == HIT_MISS ) return;
		if( depth == 0 ) inside = glassAround( o + d * fminf_( 1.0f, 0.5f * h.t ), 0.0f );		// (as __raygen__lamps)
		// a traced light before the surface: opaque, reflects nothing, so the photon ends
		//  (photon.cc; t-caf9ed: it went through)
		if( params.numTraced > 0 ){
			float tl;
			bool front;
			if( nearestTracedLight( params, o, d, 0.0f, h.t, tl, front ) >= 0 ) return;
		}
		pathLen += h.t;
		const Shade sh = decodeHit( h, o, d );
		const float3 p = sh.p, n = sh.n;
		const GpuMaterial& m = params.materials[sh.surf];
		// as tracePath: Whitted-shaded (NPR, unshaded) surfaces end the path
		if( m.photonStops ) return;
		// photon.cc has no thin-walled case: a photon refracts through a sheet as through
		//  solid glass (the sheet's glass parameters are exported, `on` is off for tracePath)
		if( m.glass.on || m.kind == MAT_SHEET ){
			const bool entering = dot( d, sh.gn ) < 0.0f;		// mrt-193: by the true face (glassScatter)
			if( !entering ) phi = mul( phi, beer( m.glass.ext, h.t ) );
			if( inside && ( entering || m.kind == MAT_SHEET ) ) phi = mul( phi, beerOver( beerTop( inside ), h.t, 0.0f ) );		// (a glass or a sheet in another)
			float ior = m.glass.ior;
			if( m.glass.abbe > 0.0f ){		// one wavelength from here on
				if( lambda <= 0.0f ){
					float3 fac;
					lambda = sampleWavelength( params.lambdaW, params.lambdaCdf, rng.uniform(), fac );
					phi = mul( phi, fac );
				}
				ior = cauchyIOR( m.glass.ior, m.glass.abbe, lambda );
			}
			const float c = rng.uniform(), u = rng.uniform(), v = rng.uniform();
			float3 wi;
			bool reflected;
			if( m.glass.blur > 0.0f && !params.glossCone ){		// rough GGX dielectric (mrt-95)
				float3 took;
				int facets;
				if( !frostOn( m, p, 0.0f, d, n, sh.gn, ior, u, v, c, false, wi, reflected, took, facets ) ) return;		// (without a film: photon.cc)
				phi = mul( phi, took );
			}
			else if( !glassScatter( d, n, sh.gn, ior, m.glass.blur, u, v, c, wi, reflected ) ) return;
			if( !reflected && m.kind != MAT_SHEET ) inside = beerThrough( inside, sh.surf, entering );
			specularCount++;
			met |= m.photonFallback;
			d = normalize( wi );
			o = leave( p, sh.gn, d, sh.off );
			continue;
		}
		if( m.metal ) return;		// not a Lambertian surface: ends unstored
		if( inside ) phi = mul( phi, beerOver( beerTop( inside ), h.t, 0.0f ) );		// mrt-203: a thing inside glass
		// a diffuse surface: store, if light got here through glass or a mirror
		if( specularCount > 0 && ( !params.causticFallback || ( met & PHOTON_ONLY ) || ( met && !lampsHave ) ) ){
			const unsigned slot = atomicAdd( params.emit.count, 1u );
			if( slot < params.emit.capacity ){
				const float3 P = unfold ? phi * ( pathLen * pathLen ) : phi;
				GpuPhoton& ph = params.emit.out[slot];
				ph.pos[0] = p.x;  ph.pos[1] = p.y;  ph.pos[2] = p.z;
				ph.power[0] = P.x;  ph.power[1] = P.y;  ph.power[2] = P.z;
				ph.dir[0] = d.x;  ph.dir[1] = d.y;  ph.dir[2] = d.z;
				ph.axis = 0;
			}
		}
		if( !m.causticCaster ) return;
		// on along the mirror lobe, as path.cc picks it
		const float3 R = clamp01( m.reflect );
		float3 nUnused = n;
		const float3 color = hasTexture( m ) ? surfaceAlbedo( m, params.images, params.procTex, sh.th, nUnused ) : m.color;
		const float3 kd = mul( toLinear( color ), f3( 1.0f - R.x, 1.0f - R.y, 1.0f - R.z ) );
		const float aR = mean3( R ), aD = mean3( kd );
		const float pMirror = aR <= 0.0f ? 0.0f : aD <= 0.0f ? 1.0f : clampf( aR / ( aR + aD ), 0.05f, 0.95f );
		if( rng.uniform() >= pMirror ) return;
		const float3 ns = dot( n, d ) < 0.0f ? n : -n;
		float3 wi = d - ns * ( 2.0f * dot( d, ns ) );
		if( m.gloss > 0.0f ){
			float3 a, b;
			frameAround( wi, a, b );
			const float u = rng.uniform(), v = rng.uniform();
			wi = normalize( wi + a * ( m.gloss * ( u - 0.5f ) ) + b * ( m.gloss * ( v - 0.5f ) ) );
		}
		if( dot( wi, ns ) <= 0.0f ) return;
		if( dot( d, sh.gn ) * dot( wi, sh.gn ) >= 0.0f ) return;		// mrt-202: to the side of the true face it came from
		phi = mul( phi, R ) / pMirror;
		if( max3( phi ) <= 0.0f ) return;
		specularCount++;
		met |= m.photonFallback;
		d = wi;
		o = leave( p, sh.gn, d, sh.off );
	}
}

// photon.cc sampleLightCone (mrt-96): a spot's photons only inside its cone, the
//  narrower of the target's cone and the spot's sampled; the flux takes the falloff
static __forceinline__ __device__ float3 sampleLightCone( const GpuLight& Lt, float3 axis, float cosMax, float u, float v, float& pdf ){
	if( Lt.spot && Lt.spotCosOuter > cosMax ){
		axis = Lt.spotDir;
		cosMax = Lt.spotCosOuter;
	}
	pdf = 1.0f / ( 2.0f * PI * ( 1.0f - cosMax ) );
	return sampleCone( axis, cosMax, u, v );
}

// Scene::buildCausticMap's emit: photon first + x of source params.emit.source, its own
//  random stream; photons aimed at the casters' bounding sphere (a cone per light)
extern "C" __global__ void __raygen__photons(){
	const GpuPhotonEmit& E = params.emit;
	const unsigned long long i = E.first + optixGetLaunchIndex().x;
	if( i >= E.perSource ) return;
	const int src = E.source;
	Rng rng;
	rng.seed( params.seed ^ 0xC0571C5ULL, (uint64_t)src + 1, i + 1 );
	const float u = rng.uniform(), v = rng.uniform();
	const float perSource = (float)E.perSource;
	if( src < params.numLights ){
		const GpuLight& Lt = params.lights[src];
		const float3 C = Lt.color;
		const bool has = params.lamp.on && params.lamp.lightPA[src] > 0.0f;
		if( Lt.directional ){
			// parallel photons over a disc covering the target, from outside the scene
			const float3 w = normalize( Lt.direction );
			float3 a, b;
			frameAround( w, a, b );
			const float r = E.tr * sqrtf( u ), ph = 2.0f * PI * v;
			const float3 o = E.tc + w * ( 2.0f * E.sceneR + E.tr ) + a * ( r * cosf( ph ) ) + b * ( r * sinf( ph ) );
			tracePhoton( o, -w, C * ( PI * PI * E.tr * E.tr / perSource ), false, has, rng );
			return;
		}
		// a traced light (photon.cc): a uniform point on it, a direction in the cone,
		//  flux Le cos / (pdfA pdfW N), physical (unfold off)
		if( Lt.traced ){
			float3 nl;
			float area;
			const float a = rng.uniform(), b = rng.uniform();
			const float3 o = lightSurfacePoint( Lt, a, b, nl, area );
			float3 axis = E.tc - o;
			const float dist = length( axis );
			float cosMax = -1.0f;
			if( dist > E.tr ){
				axis = axis / dist;
				cosMax = sqrtf( fmaxf_( 0.0f, 1.0f - ( E.tr / dist ) * ( E.tr / dist ) ) );
			}
			else
				axis = nl;
			float pdf;
			const float3 d = sampleLightCone( Lt, axis, cosMax, u, v, pdf );
			const float c = dot( nl, d );
			if( c <= 0.0f ) return;		// leaves through the back (or into the sphere)
			float3 Le = C * ( PI / lightSolidAngle( Lt, o ) );
			if( Lt.spot ){
				const float sp = lightSpot( Lt, Lt.position + d );
				if( sp <= 0.0f ) return;
				Le = Le * sp;
			}
			tracePhoton( leave( o, nl, d, 0.0f ), d, Le * ( c * area / ( pdf * perSource ) ), false, has, rng );
			return;
		}
		// point or area light: a point on it, then a direction in the cone to the target
		float3 o = Lt.position;
		if( lightIsArea( Lt ) ){
			const float a = rng.uniform(), b = rng.uniform();
			o = lightPointAt( Lt, E.tc, a, b );
		}
		float3 axis = E.tc - o;
		const float dist = length( axis );
		float cosMax = -1.0f;
		if( dist > E.tr ){
			axis = axis / dist;
			cosMax = sqrtf( fmaxf_( 0.0f, 1.0f - ( E.tr / dist ) * ( E.tr / dist ) ) );
		}
		else
			axis = f3( 0, 1, 0 );
		float pdf;
		const float3 d = sampleLightCone( Lt, axis, cosMax, u, v, pdf );
		if( !lightEmitsToward( Lt, o + d ) ) return;		// a rectangle light's back
		// a point light: its intensity pi C refD2 (photon.cc)
		const bool unfold = lightIsArea( Lt );
		const float strength = unfold ? 1.0f : lightStrength( Lt );
		if( Lt.spot ){
			const float sp = lightSpot( Lt, Lt.position + d );
			if( sp <= 0.0f ) return;
			tracePhoton( o, d, C * ( PI * strength * sp / ( pdf * perSource ) ), unfold, has, rng );
			return;
		}
		tracePhoton( o, d, C * ( PI * strength / ( pdf * perSource ) ), unfold, has, rng );
		return;
	}
	// the emissive surfaces: a point by power, then a direction in the cone
	const float u0 = rng.uniform(), u1 = rng.uniform(), u2 = rng.uniform();
	float3 y, ny;
	float pA;
	int from;
	const float3 Le = sampleEmitter( params, u0, u1, u2, y, ny, pA, &from );
	float3 axis = E.tc - y;
	const float dist = length( axis );
	float cosMax = -1.0f;
	if( dist > E.tr ){
		axis = axis / dist;
		cosMax = sqrtf( fmaxf_( 0.0f, 1.0f - ( E.tr / dist ) * ( E.tr / dist ) ) );
	}
	else
		axis = ny;
	const float3 d = sampleCone( axis, cosMax, u, v );
	const float c = dot( ny, d );
	if( c <= 0.0f || pA <= 0.0f ) return;		// emitted on the back
	const float pdf = 1.0f / ( 2.0f * PI * ( 1.0f - cosMax ) );
	tracePhoton( leave( y, ny, d, emitterOff( from, ny ) ), d, Le * ( c / ( pA * pdf * perSource ) ), false, params.lamp.on && params.emitters[from].lampPA > 0.0f, rng );
}

//////////// paths from the lamps (lamp_paths.cc, on the GPU; mrt-160) ////////////

// the lamp paths' picture, x 1 / unit: integers, so the threads' order does not change it
static __forceinline__ __device__ void lampAdd( unsigned long long pixel, float3 c ){
	long long* at = params.lamp.out + 3 * pixel;
#ifdef MRT_LAMP_ALL
	if( params.merge.again ) return;		// mrt-193: these paths have added theirs; they are traced again for the store only
	countBad( c, JOIN_BAD_LAMP, 4.6e18f * params.lamp.unit );
#endif
	for( int k = 0; k < 3; k++ ){
		const float v = comp( c, k ) / params.lamp.unit;
		if( v > 0.0f ) atomicAdd( (unsigned long long*)at + k, (unsigned long long)( v < 4.6e18f ? v + 0.5f : 4.6e18f ) );
	}
}


#ifdef MRT_LAMP_LENS
// a lit point joined to a camera with a lens, through a point of the lens picked evenly
struct LensJoin {
	float3 q, c;		// where the camera's rays start (the lens point, or a traced lens's front glass), and the unit direction to it
	float Pc, gain;		// the camera's density, for the weight; a pixel's light over it
	int n;				// the film points that see it, and their colours (thin: one, white)
	float fx[optics::HERO_N], fy[optics::HERO_N];
	float ux, uy;		// LampSeen's, and own
	bool own;
	float3 col[optics::HERO_N];
#ifdef MRT_LAMP_SPECTRAL
	float eye[4];		// mrt-202 (LampSeen::eye): what each lane of the path counts here (LAMP_JOIN_LANES)
#endif
};
// mrt-211 (as lampSees): does the film point without glare see the join? Else (x, y), the first that does, stands for it
template<class CAM> static __device__ void ownSeen( const CAM& C, LensJoin& J, float x, float y ){
	J.own = lamp::filmSeen( C, J.q, J.ux, J.uy ) > 0.0f;
	if( !J.own ){ J.ux = x;  J.uy = y; }
}
// mrt-211 (lamp.h filmSeen): the film points of J, in the frame or not, by the view's lens words: those that see it, and
//  their light. A call of its own, only for a view with such a word
#define LENS_WORDS( t )	( C.halfDiag > 0.0f ? lensWords( J TIME_ARG( t ) ) : J.n > 0 )
static __device__ __noinline__ bool lensWords( LensJoin& J TIME_PARAM ){
	LAMP_CAM_AT( C, time );
	const int n = J.n;
	J.n = 0;
	for( int k = 0; k < n; k++ ){
		float x = J.fx[k], y = J.fy[k];
		const float seen = lamp::filmSeen( C, J.q, x, y );
		if( !( seen > 0.0f && x >= 0.0f && y >= 0.0f && x < (float)C.w && y < (float)C.h ) ) continue;
		if( !J.n ) ownSeen( C, J, x, y );
		J.fx[J.n] = x;  J.fy[J.n] = y;  J.col[J.n++] = J.col[k] * seen;
	}
	return J.n > 0;
}
#ifdef MRT_LAMP_SPECTRAL
#define LAMP_OWN( lam, light, n ) , lam, light, n
#define LAMP_JOIN_LANES( J ) for( int k = 0; k < lanes; k++ ) seenPane[k] *= ( J ).eye[k];
#else
#define LAMP_OWN( lam, light, n )
#define LAMP_JOIN_LANES( J )
#endif
// Scene::lampSees, with the pick of q. G, N: the face and the smooth normal; false: not seen
static __device__ __noinline__ bool lensJoin( float3 p, float3 G, float3 N, Rng& rng, LensJoin& J TIME_PARAM
#ifdef MRT_LAMP_SPECTRAL
		, const float* own, const float* light, int ownN		// mrt-202: the path's wavelengths and the light in each
#endif
		){
#ifdef MRT_LAMP_SPECTRAL
	for( float& e : J.eye ) e = 1.0f;
#endif
	LAMP_CAM_AT( C, time );
	J.q = C.eye;		// (a pinhole: a program of lamp_paths_everywhere has both)
	if( C.lens ){
		const float u1 = rng.uniform(), u2 = rng.uniform();
		J.q = lamp::lensPoint( C, u1, u2 );
	}
	J.c = normalize( J.q - p );
	J.n = 0;
#ifdef MRT_LAMP_ALL
	if( dot( G, G ) == 0.0f ) G = N = J.c;		// mrt-203: a point of the fog or a volume, which faces every way
	else if( dot( N, N ) == 0.0f ) N = G = dot( J.c, G ) < 0.0f ? -G : G;		// thin cloth: from either side
#endif
	if( !( dot( J.c, G ) > 0.0f && dot( J.c, N ) > 0.0f ) ) return false;
	float x, y;
	J.own = true;
	J.Pc = C.lens ? lamp::lensDensity( C, J.q, p, G ) : lamp::pixelDensity( C, p, G, x, y );
	J.gain = 1.0f;
	if( C.lens ) lamp::joinGain( C, J.q, p - J.q, J.Pc, J.gain );
	if( !( J.Pc > 0.0f ) ) return false;
	auto put = [&]( float x, float y, float3 col ){
		if( !( x >= 0.0f && y >= 0.0f && x < (float)C.w && y < (float)C.h ) && !( C.halfDiag > 0.0f ) ) return;		// (lensWords asks)
		J.fx[J.n] = x;  J.fy[J.n] = y;  J.col[J.n++] = col;
	};
#ifdef MRT_LAMP_SPECTRAL
	auto lanesAt = [&]( auto film, float f ) -> bool {		// Scene::lampSees
		float X[4], Y[4];
		float seen[4];
		bool in[4];
		float all, with = 0.0f;
		const int j = lamp::laneDrawn( light, ownN, rng.uniform(), all );
		if( j < 0 ) return false;
		for( int k = 0; k < ownN; k++ ) in[k] = ( seen[k] = film( own[k], X[k], Y[k] ) ) > 0.0f && X[k] >= 0.0f && Y[k] >= 0.0f && X[k] < (float)C.w && Y[k] < (float)C.h;
		if( !in[j] ) return false;
		for( int k = 0; k < ownN; k++ ){
			in[k] = in[k] && (int)X[k] == (int)X[j] && (int)Y[k] == (int)Y[j];
			if( in[k] ) with += light[k];
		}
		for( int k = 0; k < ownN; k++ ) J.eye[k] = in[k] ? all / with * seen[k] : 0.0f;
		put( X[j], Y[j], f3( f ) );
		return true;
	};
#endif
	// mrt-189, as Scene::lampSees: the glare's turn, and the diffraction's shift of the film point at one nm
	float g[optics::LAMP_TURN_DIMS] = { 1.0f, 0.0f, 0.0f, 0.0f }, sx = 0.0f, sy = 0.0f;
	if( C.turn ) for( int k = 0; k < optics::LAMP_TURN_DIMS; k++ ) g[k] = rng.uniform();
	const float F = C.turn & lamp::TURN_GLARE ? params.cam.glareF : 0.0f;
	if( C.turn & lamp::TURN_DIFFRACT ){
		optics::samplePsf<float>( params.cam.psfRow, params.cam.psfCol, params.cam.psfN, params.cam.psfPerUnit, g[2], g[3], sx, sy );
		sx *= CAM_KPSF( time );  sy *= CAM_KPSF( time );
	}
	if( C.lens != lamp::LENS_TRACED ){
		if( C.lens == lamp::LENS_THIN ) lamp::thinFilm( C, J.q, p, x, y );
		J.ux = x;  J.uy = y;
		if( !C.turn ){
			put( x, y, f3( 1 ) );
			return LENS_WORDS( time );
		}
		const optics::V3<float> d = optics::v3<float>( dot( J.c, C.U ), dot( J.c, C.Vv ), dot( J.c, C.W ) ), t = optics::lampTurn<float>( glareView(), F, d, g );
		if( !( t.z > 0.0f ) ) return false;
		if( t.x != d.x || t.y != d.y ) lamp::thinFilm( C, J.q, J.q - ( C.U * t.x + C.Vv * t.y + C.W * t.z ), x, y );
		const float f = d.z / t.z, f3x = f * f * f;
		if( !( C.turn & lamp::TURN_DIFFRACT ) ){
			put( x, y, f3( f3x ) );
			return LENS_WORDS( time );
		}
#ifdef MRT_LAMP_SPECTRAL
		if( !lanesAt( [&]( float lam, float& X, float& Y ) -> float {
				X = x - sx * lam / C.ru;  Y = y - sy * lam / C.rv;
				return C.halfDiag > 0.0f ? lamp::filmSeen( C, J.q, X, Y ) : 1.0f; }, f3x ) ) return false;
		if( C.halfDiag > 0.0f ) ownSeen( C, J, J.fx[0], J.fy[0] );
		return true;
#else
		const float u = rng.uniform();
		for( int k = 0; k < optics::HERO_N; k++ ){
			float3 col;
			const float lam = sampleWavelength( params.lambdaW, params.lambdaCdf, optics::heroU( u, k ), col );
			put( x - sx * lam / C.ru, y - sy * lam / C.rv, col * ( f3x / optics::HERO_N ) );
		}
		return LENS_WORDS( time );
#endif
	}
	const optics::LensSystem& L = CAM_LENS( time );
	const float3 e = J.q - C.eye;
	optics::V3<float> ql = optics::v3<float>( dot( e, C.U ) * L.mmPerUnit, dot( e, C.Vv ) * L.mmPerUnit, L.pupilZ );
	optics::V3<float> d = optics::v3<float>( dot( J.c, C.U ), dot( J.c, C.Vv ), dot( J.c, C.W ) );
	float back, f = 1.0f;
	if( !( d.z > 0.0f ) || !optics::lampFront<float>( L, ql, d, back ) ) return false;
	const float dist = length( J.q - p ) - back / L.mmPerUnit;
	if( !( dist > 0.0f ) ) return false;		// inside the lens
	J.q = p + J.c * dist;
	if( C.turn && !optics::lampTurnFront<float>( L, glareView(), F, ql, d, g, f ) ) return false;
#ifdef MRT_LAMP_SPECTRAL
	if( !lanesAt( [&]( float lam, float& X, float& Y ) -> float {
			if( !optics::lampFilm<float>( L, ql, d, lam, x, y ) ) return 0.0f;
			X = ( -( x - sx * lam ) / C.filmScale - C.llu ) / C.ru;  Y = ( -( y - sy * lam ) / C.filmScale - C.llv ) / C.rv;
			return 1.0f; }, f ) ) return false;
	J.ux = J.fx[0];  J.uy = J.fy[0];
	return true;
#else
	const float u = rng.uniform();
	for( int k = 0; k < optics::HERO_N; k++ ){
		float3 col;
		const float lam = sampleWavelength( params.lambdaW, params.lambdaCdf, optics::heroU( u, k ), col );
		if( !optics::lampFilm<float>( L, ql, d, lam, x, y ) ) continue;
		put( ( -( x - sx * lam ) / C.filmScale - C.llu ) / C.ru, ( -( y - sy * lam ) / C.filmScale - C.llv ) / C.rv, col * ( f / optics::HERO_N ) );
	}
	J.ux = J.fx[0];  J.uy = J.fy[0];
	return J.n > 0;
#endif
}
static __device__ void lampAdd( const LensJoin& J, float3 e ){
	for( int k = 0; k < J.n; k++ )
		lampAdd( (unsigned long long)(unsigned)J.fy[k] * params.lampCam.w + (unsigned)J.fx[k], mul( e, J.col[k] ) * J.gain );
}
#ifdef MRT_IMAGE_BODIES
// ... but where the picture's cell is marked, whose points bring it. (The cell of a camera path that finds it: where it lands, but for the glare)
static __device__ __noinline__ void lampAddUnmarked( const LensJoin& J, float3 e ){
	const bool turned = ( params.lampCam.turn & lamp::TURN_GLARE ) != 0;
	for( int k = 0; k < J.n; k++ ){
		if( ( turned ? J.own ? imageCellPoints( J.ux, J.uy ) : 0.0f : imageCellPoints( J.fx[k], J.fy[k] ) ) > 0.0f ) continue;
		lampAdd( (unsigned long long)(unsigned)J.fy[k] * params.lampCam.w + (unsigned)J.fx[k], mul( e, J.col[k] ) * J.gain );
	}
}
#endif
#endif
#ifdef MRT_LAMP_ALL
// mrt-193 (merge.h): a lamp path's hit, kept for this pass's camera paths: the next free place of the store, and
//  first in the list of its grid cell's bucket (merge_grid.h). Any thread; the camera reads after all have written
static __device__ void mergeKeep( float3 p, float3 wi, float3 power, float kF, float sX, int surf, int v, int more, int past, bool coloured, int pts, bool chained, bool fogged
#ifdef MRT_LAMP_SPECTRAL
		, const float* lane
#endif
		){
	const GpuMerge& M = params.merge;
	const unsigned i = atomicAdd( M.count, 1u );
#ifdef MRT_FOG_RAYS
	const bool fogBox = surf < 0 && params.fogRays.on;		// (counted here, lost or not: the host makes room for both by the counts)
	const unsigned fogAt = fogBox ? atomicAdd( params.fogRays.count, 1u ) : 0u;
#endif
	if( i >= M.cap ) return;		// lost: the host sees the count, and traces these paths again into a larger store
	const int level = merge::levelOf( length( p - M.eye ), M.ref );
	const float inv = merge::levelInv( M.inv0, level );
	GpuMergeHit& h = M.hits[i];
	h.p = p;  h.wi = wi;  h.power = power;  h.kF = kF;  h.sX = sX;  h.surf = surf;  h.pts = 4 * pts + ( fogged ? 2 : 0 ) + ( chained ? 1 : 0 );
#ifdef MRT_LAMP_SPECTRAL
	params.lampSpec.hitLanes[i] = make_float4( lane[0], lane[1], lane[2], lane[3] );
#endif
	h.bits = (unsigned)( v < MERGE_V ? v : MERGE_V ) | (unsigned)past << MERGE_PAST_AT | (unsigned)level << MERGE_LEVEL_AT | ( coloured ? (unsigned)MERGE_COLOURED : 0u ) | (unsigned)( more < 255 ? more : 255 ) << MERGE_MORE_AT;
#ifdef MRT_FOG_RAYS
	if( fogBox ){		// a box for the looks along the camera's rays (gpu_host.cc builds the tree)
		const GpuFogRays& R = params.fogRays;
		if( fogAt < R.cap ){		// (else as above)
			// a ray's point t is at most the radius from here, and that is at most coef x LONGEST x its own distance from the eye
			const float c = (float)merge::LONGEST * M.coef, r = 1.001f * c / fmaxf_( 0.1f, 1.0f - c ) * length( p - M.eye ) + 1e-6f * ( fabsf( p.x ) + fabsf( p.y ) + fabsf( p.z ) );
			float* b = R.box + 6 * (size_t)fogAt;
			b[0] = p.x - r;  b[1] = p.y - r;  b[2] = p.z - r;  b[3] = p.x + r;  b[4] = p.y + r;  b[5] = p.z + r;
			R.hit[fogAt] = i;
		}
	}
#endif
	h.next = atomicExch( M.head + merge::bucketOf( merge::cellAt( p.x, inv ), merge::cellAt( p.y, inv ), merge::cellAt( p.z, inv ), level, M.mask ), (int)i );
}
#endif

#ifdef MRT_LAMP_LENS
// Scene::lensLampJoin (mrt-181): join number `index`
static __device__ __noinline__ void lensLampJoin( unsigned long long index ){
	const GpuLensLamps& T = params.lensLamps;
#ifndef MRT_MESH_KEYS
	const lamp::LensCam<float3, float>& C = params.lampCam;
#endif
	float u[lenslamps::DIMS];
	for( int k = 0; k < lenslamps::DIMS; k++ )
		u[k] = (float)( ( T.shift[k] + index * lenslamps::evenStep( k ) ) >> 40 ) * ( 1.0f / 16777216.0f );
#ifdef MRT_MESH_KEYS
	LAMP_CAM_AT( C, u[6] );		// mrt-209: at this join's time
#endif
	const lenslamps::Pick pick = lenslamps::pickOf( T.picks, T.numPicks, T.shift[0] + index * lenslamps::evenStep( 0 ) );
	const GpuLensLamp& l = T.lamps[pick.lamp];
	const float3 q = lamp::lensPoint( C, u[1], u[2] );
	float3 w;
	float far, pw;
	if( l.area > 0.0f ){
		float3 y, ny;
		float unused;
		if( l.light >= 0 ) y = lightSurfacePoint( params.lights[l.light], u[3], u[4], ny, unused );
		else{
			const GpuEmitter& e = params.emitters[pick.emitter];
			const float su = sqrtf( u[3] );
			y = e.a * ( 1.0f - su ) + e.b * ( su * ( 1.0f - u[4] ) ) + e.c * ( su * u[4] );
			ny = normalize( cross( e.b - e.a, e.c - e.a ) );
		}
		w = y - q;
		far = length( w );
		w = w / far;
		const float cosY = -dot( ny, w );
		if( !( cosY > 0.0f ) ) return;
		pw = far * far / ( l.area * cosY );
	}
	else{
		const GpuLampTarget t = { l.c, l.r };
		const float m = lamp::coneSize( t, q ), ph = 2.0f * PI * u[4];
		if( !( m < 1.0f ) ) return;
		w = normalize( lamp::aim( t, q, u[3], sinf( ph ), cosf( ph ) ) );
		far = length( l.c - q ) + l.r;
		pw = 1.0f / ( 2.0f * PI * m );
	}
	const float bent = lamp::bentShare( C, q, w ), g = lenslamps::dirDensity( C, -dot( w, C.W ) ) * bent;
	if( !( g > 0.0f ) ) return;
	// where it lands on the film, and where the camera's ray starts
	LensJoin J;
	J.n = 0;
	J.gain = 1.0f / bent;		// (lamp.h joinGain)
	J.q = q;
	float back = 0.0f;
	auto put = [&]( float x, float y, float3 col ){
		if( !( x >= 0.0f && y >= 0.0f && x < (float)C.w && y < (float)C.h ) && !( C.halfDiag > 0.0f ) ) return;		// (lensWords asks)
		J.fx[J.n] = x;  J.fy[J.n] = y;  J.col[J.n++] = col;
	};
	float x, y;
	if( C.lens == lamp::LENS_THIN ){
		lamp::thinFilm( C, q, q + w * far, x, y );
		J.ux = x;  J.uy = y;
		put( x, y, f3( 1 ) );
		if( !LENS_WORDS( u[6] ) ) return;
	}
	else{
		J.gain = C.gain / C.dens;
		const optics::LensSystem& L = CAM_LENS( u[6] );
		const float3 e = q - C.eye;
		const optics::V3<float> ql = optics::v3<float>( dot( e, C.U ) * L.mmPerUnit, dot( e, C.Vv ) * L.mmPerUnit, L.pupilZ );
		const optics::V3<float> d = optics::v3<float>( -dot( w, C.U ), -dot( w, C.Vv ), -dot( w, C.W ) );
		if( !( d.z > 0.0f ) || !optics::lampFront<float>( L, ql, d, back ) ) return;
		back = back / L.mmPerUnit;
		if( !( far > back ) ) return;		// inside the lens
		J.q = q + w * back;
		for( int k = 0; k < optics::HERO_N; k++ ){
			float3 col;
			const float lam = sampleWavelength( params.lambdaW, params.lambdaCdf, optics::heroU( u[5], k ), col );
			if( !optics::lampFilm<float>( L, ql, d, lam, x, y ) ) continue;
			put( ( -x / C.filmScale - C.llu ) / C.ru, ( -y / C.filmScale - C.llv ) / C.rv, col * ( 1.0f / optics::HERO_N ) );
		}
	}
	if( !J.n ) return;
	// what the camera's ray along w meets must be this lamp, at this point, by its front
	const Hit h = traceClosest( J.q, w, 0.0f, INF, -1, u[6] );
	float t = h.kind == HIT_MISS ? INF : h.t, tl;
	bool front;
	const int met = params.numTraced > 0 ? nearestTracedLight( params, J.q, w, 0.0f, t, tl, front ) : -1;
	if( met != l.light ) return;
	if( met >= 0 ){
		if( !front ) return;
		t = tl;
	}
	else{
		if( h.kind == HIT_MISS ) return;
		const Shade sh = decodeHit( h, J.q, w );
		if( sh.surf != l.surf || !( dot( sh.n, w ) < 0.0f ) || !( dot( sh.gn, w ) * dot( sh.gn, sh.n ) < 0.0f ) ) return;
	}
	if( l.area > 0.0f && fabsf( t - ( far - back ) ) > 1e-4f * far ) return;		// another of its faces
	const float r = lenslamps::ratio( T.perPixel, (float)C.w * C.h, l.p, pw, g );
	const float3 e = mul( l.Le * ( g * J.gain / ( l.p * pw ) * r / ( 1.0f + r ) ), beerFromEye( J.q, t, 0.0f, u[6] ) );		// (mrt-203: as the camera's path; no spectral scene has these joins)
	for( int k = 0; k < J.n; k++ ){
		long long* at = T.out + 3 * ( (unsigned long long)(unsigned)J.fy[k] * C.w + (unsigned)J.fx[k] );
		for( int c = 0; c < 3; c++ ){
			const float v = comp( e, c ) * comp( J.col[k], c ) / T.unit;
			if( v > 0.0f ) atomicAdd( (unsigned long long*)at + c, (unsigned long long)( v < 4.6e18f ? v + 0.5f : 4.6e18f ) );
		}
	}
}
#endif

#ifdef MRT_LAMP_SPECTRAL
// mrt-201 (lamp_paths.cc laneMean): the mean of a number for each lane over the light they carry
static __device__ float laneMean( const float* lane, const float* x, int lanes ){
	float a = 0.0f, b = 0.0f;
	for( int k = 0; k < lanes; k++ ){ a += lane[k] * x[k];  b += lane[k]; }
	return b > 0.0f ? a / b : 0.0f;
}
// (laneTop) how much more than their mean the strongest lane takes: by it the path goes on
static __forceinline__ __device__ float laneTop( const float* lane, const float* x, int lanes, float mean ){
	return params.lampSpec.byTop ? lamp::lanesTop( lane, x, lanes, mean ) : 1.0f; }
// (greys) a surface's body at the lanes, its reflectance for the linear colour c: rho[k], and rhoL[k], x left[k],
//  what a mirror share leaves it; returned, the mean of rho, as a grey
static __device__ float3 laneGrey( int surf, float3 c, const float* lam, const float* lane, int lanes, const float* left, float* rho, float* rhoL ){
	const GpuSpectral& S = params.spectral;
	const int refl = S.mat[surf].refl;
	for( int k = 0; k < lanes; k++ ){
		rho[k] = refl >= 0 ? curveAt( S.pool + refl, lam[k] ) : specReflectance( S, c, lam[k] );
		rhoL[k] = rho[k] * left[k];
	}
	return f3( laneMean( lane, rho, lanes ) );
}
// mrt-202, dyes (Scene::lampPathAs): the lanes from `lanes` to `every` carry light at wavelengths that a dye may take in.
constexpr float DYE_NM = 40.0f;		// (lamp_paths.cc)
// (srcDraw) one of them, l, from u, and 1 over its density, their number and DYE_NM
static __device__ __noinline__ float laneSource( float u, int srcs, float& l ){
	const float* t = params.spectral.pool + params.lampSpec.dyes;
	float f;
	l = lampdraw::draw( t, clampf( u, 0.0f, 0.99999994f ), SPEC_LMIN + ( SPEC_N - 1 ) );
	const float q = l > 0.0f ? t[lampdraw::stepOf( l, f )] * lampdraw::lineAt( t, l ) / t[3 * SPEC_N] : 0.0f;
	return q > 0.0f ? 1.0f / ( q * (float)srcs * DYE_NM ) : 0.0f;
}
// (dyeAt) what the dye gives out at the wavelength lo for the light they bring at shorter ones
static __device__ __noinline__ float laneDye( const GpuFluor& F, const float* lam, const float* lane, int lanes, int every, float lo ){
	const GpuSpectral& S = params.spectral;
	float in = 0.0f;
	for( int k = lanes; k < every; k++ ) if( lam[k] > 0.0f && lam[k] < lo ) in += lane[k] * fluorAbsorb( S, F, lam[k] ) * lam[k] * specWhite( S, lam[k] );
	return in > 0.0f ? in * F.yield * curveAt( S.pool + F.e, lo ) / ( lo * specWhite( S, lo ) ) * DYE_NM : 0.0f;
}
// (dyeOn) what goes on from a dye: each lane's light by the body x by[0] of rho, the highlight x by[1] of left, the fuzz x by[2], and what the
//  dye gives out, glow at the camera's lanes, x by[3]. A source lane either stays at its wavelength, or is drawn anew with the light given out
//  there: picked by how much they bring. Returned: their mean, for beta; 0: none is left. R: the mirror share
static __device__ __noinline__ float laneDyeOn( const GpuFluor& F, float* lam, float* lane, int lanes, int every, const float* rho, const float* left,
		float3 fuzz, float3 R, const float* glow, const float* by, Rng& rng ){
	const GpuSpectral& S = params.spectral;
	float out[LANES_MOST], fresh[LANES_MOST], to[LANES_MOST], was = 0.0f, all = 0.0f, stays = 0.0f, turns = 0.0f;
	const float u = rng.uniform(), pick = rng.uniform();
	for( int k = 0; k < every; k++ ){
		was += lane[k];
		out[k] = lane[k] * ( rho[k] * by[0] + left[k] * by[1] + ( by[2] > 0.0f ? specFuzz( S, fuzz, lam[k] ) * by[2] : 0.0f ) );
		fresh[k] = to[k] = 0.0f;
		if( k < lanes ){ out[k] += glow[k] * by[3];  continue; }
		stays += out[k];
		fresh[k] = laneSource( optics::heroU( u, k - lanes ), every - lanes, to[k] );
		if( fresh[k] > 0.0f ) fresh[k] *= laneDye( F, lam, lane, lanes, every, to[k] ) * ( 1.0f - specReflectance( S, R, to[k] ) ) * by[3];
		turns += fresh[k];
	}
	if( turns > 0.0f ){
		const bool stay = pick * ( stays + turns ) < stays;
		for( int k = lanes; k < every; k++ ){
			if( stay ) out[k] *= ( stays + turns ) / stays;
			else{ out[k] = fresh[k] * ( ( stays + turns ) / turns );  lam[k] = to[k]; }
		}
	}
	for( int k = 0; k < every; k++ ) all += out[k];
	if( !( was > 0.0f && all > 0.0f ) ) return 0.0f;
	const float g = all / was;
	for( int k = 0; k < every; k++ ) lane[k] = out[k] / g;
	return g;
}
// (seenAs) the lanes' light as the camera sees it, each times rho[k] (null: 1)
static __device__ float3 laneSeen( const float3* eye, const float* lane, const float* rho, int lanes ){
	float3 c = f3( 0 );
	for( int k = 0; k < lanes; k++ ) c = c + eye[k] * ( rho ? lane[k] * rho[k] : lane[k] );
	return c;
}
#endif

#ifdef MRT_LAMP_ALL
// mrt-203, lamp paths in fog and volumes (lamp_paths.cc, Scene::LampWalk): the path as lampMedium takes it on. owed: the light
//  whose equi-angular draw's part sX still lacks (-1: none): the path's first vertex, `lit`, lies in the fog, and the camera's
//  ray through it comes from the next vertex
#ifdef MRT_NEAR
// mrt-212 (lamp_paths.cc NearPlace, near_join.h)
struct NearPlace { bool on;  float3 p, n;  float kF;  int med, list; };
// (Scene::lampPath nearOn) ... left along o, dens: the density of the camera's bounce there toward the light
static __forceinline__ __device__ void nearOn( NearPlace& w, float3 o, float dens ){
	if( !( dens > 0.0f ) ){ w.on = false;  return; }
	w.kF /= dens;
	if( dot( o, w.n ) < 0.0f ) w.n = -w.n;
}
// a place left for this pass's camera samples
static __device__ __noinline__ void placeKeep( const NearPlace& w, float3 face, float3 out, float sX, float one, int owed, bool lit, int v, int more, unsigned path,
		int past, bool fogged,
#ifdef MRT_LAMP_SPECTRAL
		const float* lane,
#endif
		const LampAt* at = nullptr, int surf = -1, float3 kd = f3( 0 ), const MapOut* maps = nullptr, int pts = -1, bool chained = false ){
	const GpuPlaces& N = params.places;
	const unsigned i = atomicAdd( N.count, 1u );
	if( i >= N.cap ) return;		// lost: as mergeKeep
	GpuPlace& h = N.at[i];
	h.p = w.p;  h.n = w.n;  h.face = face;  h.out = out;
#ifdef MRT_LAMP_SPECTRAL
	params.lampSpec.placeLanes[i] = make_float4( lane[0], lane[1], lane[2], lane[3] );
#endif
	h.kF = one > 0.0f ? w.kF : -w.kF;  h.sX = sX;
	h.owed = owed;  h.med = w.med;
	h.surf = surf;
	if( surf >= 0 ){ h.d = at->d;  h.b = at->B;  h.kd = kd;  h.rough = maps->rough;  h.spec = maps->spec;  h.bump = maps->bumpVar; }
	h.bits = (unsigned)( v < MERGE_V ? v : MERGE_V ) | ( lit ? (unsigned)PLACE_LIT : 0u ) | (unsigned)past << PLACE_PAST_AT | ( chained ? (unsigned)PLACE_CHAINED : 0u ) | ( fogged ? (unsigned)PLACE_FOGGED : 0u )
		| (unsigned)( pts < 0 ? 0 : pts < PLACE_PTS ? pts + 1 : PLACE_PTS ) << PLACE_PTS_AT | (unsigned)( more < 255 ? more : 255 ) << MERGE_MORE_AT;
	N.path[i] = path | ( w.list ? (unsigned)PLACE_OTHER : 0u );
}
#define LAMP_NEAR_ON( o, dens ) if( nearNow.on ) nearOn( nearNow, o, dens );
#define LAMP_NEAR_OFF nearNow.on = false;
// Scene::nearLeaves: what a lamp path joined to the eye at x1 keeps beside the join to its last vertex
static __device__ __noinline__ float nearLeaves( const NearPlace& w, float3 x1, float seen, float p1, float rest ){
	const float a = w.on ? nearChance( seen ) : 0.0f;
	if( !( a > 0.0f ) ) return 1.0f;
	const float3 c = normalize( w.p - x1 );
	const float at = nearAt( x1, w.p, w.med == PLACE_SURFACE ? -dot( c, w.n ) : PI * phaseHG( -dot( c, w.n ), mediumG( w.med ) ) );
	return nearjoin::leaves( rest, nearjoin::ratio( a, params.places.K[w.list], w.kF, p1, at ) );
}
#else
#define LAMP_NEAR_ON( o, dens )
#define LAMP_NEAR_OFF
#endif
struct LampWalk {
	enum { GOES_ON, SCATTERS, ENDS };		// (to the surface; at a point of the medium, and there is a new ray)
	int from;  bool fromEnv, fromFar;		// (fromFar: the environment or a sun: from beyond everything)
	float pA, pw, cosL, pe, pE, time;
	bool fromGas;				// a glowing volume
	float one;					// 1; 0: a light without a size, that no bounce meets
	bool free;					// from such a light, and not scattered yet: a `geometry off` light does not stop it (Scene::lampPathAs)
	float3 o, d, beta;
	float F, sX;
	int matt, most, v, owed;	// (v: every surface, passed panes too)
	bool first;  float since;	// mrt-211 (Scene::LampWalk): nothing yet but panes it passed; how far through them since the last vertex
	int in;						// mrt-203: the glass the path is in (-1: none)
	bool coloured;				// ... and has it met dispersive glass; colour: its wavelength's weight, which beta is without
	float3 colour;
	GlassIn inside;				// ... and all of them
	float3 lit;
	int med;					// ... and what scatters there (FogAt::med)
#ifdef MRT_NEAR
	NearPlace near;				// mrt-212: the place it was at last, if the camera's first point may be joined to one like it
	bool leaves;  unsigned path;	// ... and it leaves its places: path number `path` of those that do
	int past;					// (merge::Hit::past)
#endif
};
static __device__ __noinline__ float lampArrive( LampWalk& w, float sX, float3 p ){
	const float3 e = w.lit - p;
	const float t = length( e );
	if( t > 0.0f ) sX *= 1.0f + fogLampOver( w.owed, p, e / t, t, w.med );
	w.owed = -1;
	return sX;
}
// mrt-211 (Scene::lampReaches): does the light of a lamp path's v-th surface get from o along d, dist far, to the camera? tr: times
//  what the panes on the way let through; not past more surfaces than a camera path may have, nor a sheet that is no LAMP_PANE
static __forceinline__ __device__ bool lampReaches( float3 o, float3 d, float dist, int v, float time, float3& tr, int skip = -1 ){
	if( !visible( o, d, dist, skip, tr, time ) ) return false;
	const int panes = panesOn( o, d, dist, time, tr, skip );
	return !panes || ( panes > 0 && v + panes < params.maxVertices );
}
#ifdef MRT_LAMP_SPECTRAL
// ... at the lanes' wavelengths lam: t (a coloured film lets another part of each through; Scene::shadowThrough's trAt)
static __forceinline__ __device__ bool lampReachesAt( float3 o, float3 d, float dist, int v, float time, const float* lam, float* t, int skip ){
	for( int k = 0; k < 4; k++ ) t[k] = 1.0f;
	if( !params.thinShells && skip < 0 ) return mneeVisible( o, d, dist, time );
	if( !shadowSheets( o, d, dist, skip, lam, t, time ) ) return false;
	const int panes = panesOn( o, d, dist, time, f3( fminf_( fminf_( t[0], t[1] ), fminf_( t[2], t[3] ) ) ), skip );
	return !panes || ( panes > 0 && v + panes < params.maxVertices );
}
// Scene::lampPathAs byPane: a pane's share of the light, R its reflectance (bands: in their shares), chance: of this way, mirrored or not
static __device__ bool laneByPane( const GpuSpectral& S, float3 R, bool mirrored, float chance, const float* lam, float* lane, int lanes, float3& beta, bool bands = false ){
	float t[LANES_MOST];
	for( int k = 0; k < lanes; k++ ){ t[k] = bands ? specExtinction( S, R, lam[k] ) : specReflectance( S, R, lam[k] );  if( !mirrored ) t[k] = 1.0f - t[k]; }
	const float g = laneMean( lane, t, lanes );
	if( !( g > 0.0f ) ) return false;
	for( int k = 0; k < lanes; k++ ) lane[k] *= t[k] / g;
	beta = beta * ( g / chance );
	return max3( beta ) > 0.0f;
}
#endif
// mrt-206 (Scene::standInLit): a path from the `geometry off` lamp li is at its first vertex, p, `way` along d from where it left the lamp: does p see
//  the lamp on that line, and how far off (`way`); scale: what puts its light right to what comes to p (seenFrom and the media); tr, t: the panes'
static __device__ __noinline__ bool standInLit( int li, float3 p, float3 d, float& way, int v, Rng& rng, float time, float3& scale, float& more, const float* lam, float* t, int n = 0 ){
	const GpuLight& Lt = params.lights[li];
	const float3 wi = -d;
	float to = way;
	scale = f3( 1 );
	more = 0.0f;
	if( Lt.shape != LIGHT_RECT ){		// the disc about its centre that faces p, somewhat behind where the path left its ball
		if( !lightHitBy( Lt, p, wi, to ) ) return false;
		if( to - way > 1e-5f * to ){
			more = to - way;
			const float3 y = p - d * way;
			for( int i = 0; i < params.numStops; i++ ){
				float tl;
				const GpuLight& Lk = params.lights[i];
				if( i != li && !Lk.traced && lightHitBy( Lk, p, wi, tl ) && tl < to && lightEmitsToward( Lk, p ) ) return false;
			}
#ifdef MRT_LAMP_SPECTRAL
			if( !lampReachesAt( y, wi, more, v, time, lam, t ) ) return false;
			if( n > 4 && !lampReachesAt( y, wi, more, v, time, lam + 4, t + 4 ) ) return false;		// (a dye's own wavelengths)
#else
			if( !lampReaches( y, wi, more, v, time, scale ) ) return false;
#endif
			if( params.media.on ) scale = scale * mediaTr( params.media, y, wi, more, rng );
			way = to;
		}
	}
	scale = scale * lightSeenFrom( Lt, p );
	return max3( scale ) > 0.0f;
}
#ifdef MRT_LAMP_SPECTRAL
// mrt-202 (lamp_paths.cc LampLight): the path's lanes in the medium, n in all, the camera sees the first `seen`; own: the albedo at each
struct LampLight { int n, seen;  const float* lam;  float* lane;  const float3* eye;  float own[LANES_MOST]; };
#define LANES_ARG , LampLight& lit
#define LANES_ON , lit
#else
#define LANES_ARG
#define LANES_ON
#endif
// Scene::lampFogJoin: the light scattered at p toward the camera, as at a surface (below). med: what scatters there; by: 1, or for lampEyePoint's
//  what the stretch lets by up to p
static __device__ __noinline__ void lampFogJoin( const LampWalk& w, float3 p, int med, float g, float3 albedo, float by, Rng& rng LANES_ARG ){
#ifdef MRT_NEAR
	const NearPlace& nearWas = w.near;
#endif
	LensJoin J;
	if( !lensJoin( p, f3( 0 ), f3( 0 ), rng, J TIME_ARG( w.time ) LAMP_OWN( lit.lam, lit.lane, lit.seen ) ) ) return;
	const float dist = length( J.q - p );
#ifdef MRT_LAMP_SPECTRAL
	float seenPane[4];
	if( !( dist > 1e-10f ) || !lampReachesAt( p, J.c, dist * ( 1.0f - 1e-4f ), w.v, w.time, lit.lam, seenPane ) ) return;
	for( int k = 0; k < lit.seen; k++ ) seenPane[k] *= J.eye[k] * lit.own[k] * ( w.in >= 0 ? beerOver( w.in, dist, lit.lam[k] ).x : 1.0f );
	albedo = laneSeen( lit.eye, lit.lane, seenPane, lit.seen );		// the lanes' light as the camera sees it, each times the albedo there
#else
	float3 tr = f3( 1 );
	if( !( dist > 1e-10f ) || !lampReaches( p, J.c, dist * ( 1.0f - 1e-4f ), w.v, w.time, tr ) ) return;
#endif
	const float f = phaseHG( dot( J.c, w.d ), g ), through = mediaTr( params.media, p, J.c, dist, rng );
	if( !( through > 0.0f ) ) return;
	const float r = lamp::ratio( lampPaths(), w.pA, w.pw, w.cosL, lamp::fogSeen( J.Pc, f, lampTr( p, J.c, dist ) ) * w.F );
	if( !( r > 0.0f ) ) return;		// (with `one` 0 the share would be 0 / 0)
#ifdef MRT_NEAR
	const float made = med < 0 ? 1.0f + eyeFogGain( LAMP_CAM( w.time ).eye, p, w.d ) : 1.0f, rAll = r * made;		// mrt-212 (eye_fog.h)
#else
	const float made = 1.0f, rAll = r;
#endif
	float3 e = mul( w.beta, albedo ) * ( f * J.Pc * through * by * lamp::share( rAll, w.one + w.sX ) / made );
	if( w.coloured ) e = mul( e, w.colour );
#ifdef MRT_NEAR
	if( nearWas.on && !inTinted( w.inside ) ) e = e * nearLeaves( nearWas, p, J.Pc * lampTr( p, J.c, dist ), f, w.one + w.sX + rAll );		// mrt-212
#endif
#ifdef MRT_LAMP_SPECTRAL
	lampAdd( J, e );
#else
	if( w.in >= 0 ) e = mul( e, beerOver( w.in, dist, 0.0f ) );		// mrt-203: an eye in the same glass (no solid glass is between)
	lampAdd( J, params.thinShells ? mul( e, tr ) : e );
#endif
}
#ifdef MRT_NEAR
// Scene::lampEyePoint (mrt-212, shared/eye_fog.h)
static __device__ __noinline__ void lampEyePoint( LampWalk& w, float tEnd, Rng& rng LANES_ARG ){
	const GpuMedia& M = params.media;
	const float3 o = w.o, d = w.d;
	float t, t0, t1, tl;
	if( !eyefog::draw( o, d, LAMP_CAM( w.time ).eye, params.lampAll.eyeFog, rng.uniform(), t ) ) return;
	if( !( t > 0.0f ) || !boxSpan( M.fogLo, M.fogHi, o, d, tEnd, t0, t1 ) || !( t > t0 && t < t1 ) ) return;
	const float3 p = o + d * t;
	if( !w.free ) for( int i = 0; i < params.numStops; i++ ){
		const GpuLight& Lt = params.lights[i];
		if( !Lt.traced && lightHitBy( Lt, p, -d, tl ) && tl < t && lightEmitsToward( Lt, p ) ) return;
	}
	const float3 beta = w.beta;
	const float sX = w.sX;
	const int owed = w.owed;
	const float3 albedo = toLinear( M.fogColor );
#ifdef MRT_LAMP_SPECTRAL
	float was[LANES_MOST];		// (each lane its own, as in lampMedium)
	for( int k = 0; k < lit.n; k++ ){
		was[k] = lit.lane[k];
		if( w.in >= 0 ) lit.lane[k] *= beerOver( w.in, t, lit.lam[k] ).x;
		lit.own[k] = specReflectance( params.spectral, albedo, lit.lam[k] );
	}
#else
	if( w.in >= 0 ) w.beta = mul( w.beta, beerOver( w.in, t, 0.0f ) );
#endif
	if( w.owed >= 0 ) w.sX = lampArrive( w, w.sX, p );
	const float by = mediaTr( M, o, d, t, rng );
	if( by > 0.0f ) lampFogJoin( w, p, -1, M.fogG, albedo, by, rng LANES_ON );
#ifdef MRT_LAMP_SPECTRAL
	for( int k = 0; k < lit.n; k++ ) lit.lane[k] = was[k];
#endif
	w.beta = beta;
	w.sX = sX;
	w.owed = owed;
}
#endif
// Scene::lampMedium: does the path scatter before tEnd, where its ray meets a surface?
static __device__ __noinline__ int lampMedium( LampWalk& w, float tEnd, Rng& rng LANES_ARG ){
	const GpuMedia& M = params.media;
	const float3 o = w.o, d = w.d;
	float tl;
	bool front;
	if( params.numTraced > 0 && nearestTracedLight( params, o, d, 0.0f, tEnd, tl, front ) >= 0 ) tEnd = tl;
#ifdef MRT_NEAR
	if( params.lampAll.eyeFog > 0.0f && M.fog && !w.first && w.matt < w.most ) lampEyePoint( w, tEnd, rng LANES_ON );		// mrt-212
#endif
	// the first scattering before that, as tracePath finds it
	float tc = INF, t0, t1;
	int med = -2;		// -1: the fog; 0..: that volume
	if( M.fog && boxSpan( M.fogLo, M.fogHi, o, d, tEnd, t0, t1 ) ){
		const float t = t0 - logf( 1.0f - fminf_( rng.uniform(), 0.99999994f ) ) / M.fogDensity;
		if( t < t1 ){ tc = t;  med = -1; }
	}
	for( int vi = 0; vi < M.numVolumes; vi++ ){
		float t;
		if( volCollide( M.volumes[vi], o, d, fminf_( tEnd, tc ), rng, t ) ){ tc = t;  med = vi; }
	}
	if( med == -2 ) return LampWalk::GOES_ON;
	const float3 p = o + d * tc;
	// what stops the camera's path on its way from here
	const bool first = w.first;
	const float back = w.fromFar && w.v == 1 ? INF : tc;
	float way = w.since + tc;
	const int own = first && w.from >= 0 && params.lights[w.from].stands ? w.from : -1;		// mrt-206
	if( back > tc && params.numTraced > 0 && nearestTracedLight( params, p, -d, 0.0f, INF, tl, front ) >= 0 ) return LampWalk::ENDS;
	if( !w.free ) for( int i = 0; i < params.numStops; i++ ){
		const GpuLight& Lt = params.lights[i];
		if( i != own && !Lt.traced && lightHitBy( Lt, p, -d, tl ) && tl < back && lightEmitsToward( Lt, p ) ) return LampWalk::ENDS;
	}
	if( own >= 0 ){
		float3 scale;
		float more;
#ifdef MRT_LAMP_SPECTRAL
		float t[LANES_MOST] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };		// (as at a surface, __raygen__lamps)
		if( !standInLit( own, p, d, way, w.v, rng, w.time, scale, more, lit.lam, t, lit.n ) ) return LampWalk::ENDS;
		for( int k = 0; k < lit.n; k++ ) lit.lane[k] *= t[k] * ( w.in >= 0 && more > 0.0f ? beerOver( w.in, more, lit.lam[k] ).x : 1.0f );
		w.beta = mul( w.beta, scale );
#else
		if( !standInLit( own, p, d, way, w.v, rng, w.time, scale, more, nullptr, nullptr ) ) return LampWalk::ENDS;
		w.beta = mul( w.beta, scale );
		if( w.in >= 0 && more > 0.0f ) w.beta = mul( w.beta, beerOver( w.in, more, 0.0f ) );
#endif
	}
	if( w.in >= 0 )		// mrt-203 (as tracePath)
#ifdef MRT_LAMP_SPECTRAL
		for( int k = 0; k < lit.n; k++ ) lit.lane[k] *= beerOver( w.in, tc, lit.lam[k] ).x;
#else
		w.beta = mul( w.beta, beerOver( w.in, tc, 0.0f ) );
#endif
	if( w.owed >= 0 ) w.sX = lampArrive( w, w.sX, p );
	if( w.fromGas && first ) w.pA = lampGasLine( p, -d, w.pw );		// (Scene::gasLeft)
	// (read one by one: the fog's are in the launch parameters, a volume's in the card's memory; as at acrossFrom below)
	float g = M.fogG;
	float3 albedo = M.fogColor;
	if( med >= 0 ){ const GpuVolume& V = M.volumes[med];  g = V.g;  albedo = V.albedo; }
	albedo = toLinear( albedo );
#ifdef MRT_LAMP_SPECTRAL
	if( params.merge.counts ) atomicAdd( params.merge.counts + MERGE_LANES_FOG, 1ull );
	// mrt-202: at each lane; albedo: their mean over the light they carry, a grey
	for( int k = 0; k < lit.n; k++ ) lit.own[k] = specReflectance( params.spectral, albedo, lit.lam[k] );
	albedo = f3( laneMean( lit.lane, lit.own, lit.n ) );
#endif
	// (the lamp straight onto the first point that the camera sees: its light samples and the equi-angular draw are good at that)
	if( !first && w.matt < w.most ) lampFogJoin( w, p, med, g, albedo, 1.0f, rng LANES_ON );
	const float straight = !first ? 0.0f : w.fromGas ? M.numGrids > 0 ? glowPdf( p, -d ) : 0.0f : w.fromEnv ? w.pe : w.from >= 0 ? lampSamplePdf( params.lights[w.from], p, -d, way ) : w.pE * way * way / w.cosL;
	const float toLamp = !first || w.fromGas ? 1.0f : lampTr( p, -d, w.fromFar ? INF : way );
#ifdef MRT_NEAR
	w.near.on = false;
	if( params.places.ask > 0.0f && w.F > 0.0f && w.most - w.matt > 1 && !inTinted( w.inside ) ){		// mrt-212: a place for the camera's first point
		w.near.on = true;  w.near.p = p;  w.near.n = d;  w.near.kF = w.pA * w.pw * PI / ( w.cosL * w.F );  w.near.med = med;  w.near.list = nearjoin::EVEN;
#ifdef MRT_LAMP_SPECTRAL
		float each[4] = { 0, 0, 0, 0 };
		for( int k = 0; k < lit.seen; k++ ) each[k] = lit.lane[k] * lit.own[k];
		if( w.leaves ) placeKeep( w.near, f3( 0 ), w.beta, first ? toLamp > 0.0f ? straight / toLamp : 0.0f : w.sX, w.one, first ? w.from : -1, first, w.v, w.most - w.matt, w.path, w.past, params.fogRays.on != 0, each );
#else
		if( w.leaves ) placeKeep( w.near, f3( 0 ), mul( w.coloured ? mul( w.beta, w.colour ) : w.beta, albedo ), first ? toLamp > 0.0f ? straight / toLamp : 0.0f : w.sX, w.one, first ? w.from : -1, first,
			w.v, w.most - w.matt, w.path, w.past, params.fogRays.on != 0 );
#endif
	}
#endif
	if( !first && w.matt < w.most && params.merge.hits && ( params.lampAll.behind || params.fogRays.on ) && w.F > 0.0f )		// kept for the camera's paths that see it through glass, or look along a ray
		mergeKeep( p, -d, w.beta, ( w.one > 0.0f ? w.pA : -w.pA ) * w.pw * PI / ( w.cosL * w.F ), w.sX, -2 - med, w.v, w.most - w.matt, 0, w.coloured, -1, false, false
#ifdef MRT_LAMP_SPECTRAL
			, lit.lane
#endif
			);
	if( ++w.matt >= w.most + params.lampAll.spare ) return LampWalk::ENDS;
	const float live = fminf_( 1.0f, max3( albedo ) );
	if( !( live > 0.0f ) || rng.uniform() >= live ) return LampWalk::ENDS;
	w.beta = mul( w.beta, albedo ) / live;
#ifdef MRT_LAMP_SPECTRAL
	for( int k = 0; k < lit.n; k++ ) lit.lane[k] *= lit.own[k] / albedo.x;		// (their mean is in beta)
#endif
	const float u = rng.uniform(), v = rng.uniform();
	const float3 on = normalize( sampleHG( d, g, u, v ) );
	if( first ){
		w.sX = lamp::sampledRatio( straight, 1.0f, lamp::fogDens( phaseHG( dot( d, on ), g ), toLamp ) );
		if( w.from >= 0 ){ w.owed = w.from;  w.lit = p;  w.med = med; }
	}
	w.o = p;
	w.d = on;
	return LampWalk::SCATTERS;
}
#endif

// does the join from `from` along ws, `far` away, get to the camera (n: the surfaces up to there)? And the light through the panes on its way
#ifdef MRT_LAMP_SPECTRAL
#define LAMP_REACHES( n ) lampReachesAt( from, ws, far, n, time, lam, seenPane )		// (at each lane: laneSeen, below)
#define LAMP_THROUGH_PANES( e ) ( e )
// mrt-203, Beer (Scene::lampPathAs beerJoin): and the glass g that the eye, `dist` away, stands in with the point; after LAMP_REACHES
#define LAMP_JOIN_BEER( g, dist ) if( const int in = ( g ); in >= 0 ) for( int k = 0; k < lanes; k++ ) seenPane[k] *= beerOver( in, dist, lam[k] ).x;
#define LAMP_JOIN_COLOUR
#else
#define LAMP_REACHES( n ) lampReaches( from, ws, far, n, time, tr )
#define LAMP_THROUGH_PANES( e ) ( params.thinShells || params.media.beerBits || lambda > 0.0f ? mul( e, tr ) : ( e ) )
#define LAMP_JOIN_BEER( g, dist ) if( const int in = ( g ); in >= 0 ) tr = mul( tr, beerOver( in, dist, 0.0f ) );
// mrt-203: ... and the colour of the path's wavelength (Scene::lampPathAs beerJoin); after LAMP_REACHES
#define LAMP_JOIN_COLOUR if( lambda > 0.0f ) tr = mul( tr, colour );
#endif
#ifdef MRT_LAMP_ALL
// mrt-207 (Scene::lampPath): on from rough glass (`blur`) about n: a visible microfacet normal seen from where the light comes, as tracePath draws its
//  own, and all that follow; turns: frostWay's (the index in it), seen from where it goes. False: lost. coat, coatF: a film's on it (coatedGlass), mirrored: which
//  way of it the first facet took, took: what the later ones left
static __device__ __noinline__ bool lampFrostedOn( const GpuMaterial& m, float ior, float3 p, float time, float3 d, float3 n, float3 face, Rng& rng, float3& wi, bool& reflected, float& turns,
		float3& coat, float& coatF, bool& mirrored, float3& took ){
	const float u = rng.uniform(), v = rng.uniform();
	float c = rng.uniform();
	if( m.film ){
		coatF = coatedGlass( m, p, time, d, n, face, ior, true, u, v, coat );
		mirrored = c < coatF;
		c = mirrored ? -1.0f : 2.0f;
	}
	int facets;
	if( !frostOn( m, p, time, d, n, face, ior, u, v, c, true, wi, reflected, took, facets ) ) return false;
	turns = frostWay( m, p, time, n, wi, -d, ior, reflected == ( dot( d, face ) < 0.0f ) );
	return true;
}
// mrt-207 (Scene::lampPath): a rough mirror share about N, of alpha a, lit along d. Joined toward the camera, c: f cos over R, and the camera's
//  density (glossDens). 0 where the way is of a higher class than past: a wider surface behind this one collects it (mrt-212)
static __device__ __noinline__ float lampRoughF( const GpuMaterial& m, float3 N, float3 c, float3 d, float a, int past, bool fogged, float& dens ){
	SurfMirror x;
	glossInit( x, m, N, c, a );
	dens = glossDens( x, -d );
	if( params.merge.widest && glossNarrow( x, -d ) > past ) return 0.0f;
	if( fogged && glossFog( x, -d ) ) return 0.0f;		// (or the fog)
	float p;
	return glossF( x, -d, p );
}
// ... and going on from it: the direction out, what F takes of it (RoughMirror::way) and the camera's density back toward the lamp; returns
//  f cos / ( R x density ), 0: lost
static __device__ __noinline__ float lampRoughOn( const GpuMaterial& m, float3 N, float3 d, float a, Rng& rng, float3& out, float& turns, float& dens ){
	SurfMirror x;
	glossInit( x, m, N, -d, a );
	const float u = rng.uniform(), v = rng.uniform();
	const float carries = glossSample( x, u, v, out );
	if( !( carries > 0.0f ) ) return 0.0f;
	out = normalize( out );
	glossInit( x, m, N, out, a );
	turns = glossWay( x, -d );
	dens = glossDens( x, -d );
	return carries;
}
// The relief's normal at p as the camera sees it that a lamp path is joined to (J): filtered over its pixel. n: the one without it.
//  Inlined on purpose: as a function of its own OptiX's compiler dies of it (internal compiler error, driver of Dec 2026; every kind with lamp paths)
static __device__ __forceinline__ float3 lampReliefSeen( const GpuMaterial& m, const Shade& sh, float3 p, float3 n, const LensJoin& J, float time ){
	TexHit th = sh.th;
	if( params.texFilter ){		// (else at the point itself, as the camera has it then)
		RayDiffG rd;
		rd.valid = 1;
		rd.ox = rd.oy = J.q;
		lamp::lensRays( LAMP_CAM( time ), J.ux, J.uy, J.q, -J.c, rd.dx, rd.dy );
		tfFootprint( th, rd, p );
	}
	surfaceAlbedo( m, params.images, params.procTex, th, n );
	return n;
}
// What the highlight's maps say where a camera's walk through wax goes in (mrt-207), for lampUnder: e: the walk that came out at x. J: joined to the camera, filtered over its pixel; null: the
//  path goes on, and they are read at the point itself. False: the material has no such maps, A.about says it
static __device__ __noinline__ bool lampLookIn( const GpuMaterial& m, const SssEnds& e, float3 x, const LensJoin* J, float time, SurfLook& k ){
	if( ( m.tex.roughMap < 0 && m.tex.specMap < 0 && m.tex.slopeMap < 0 ) || e.hit.kind == HIT_MISS ) return false;
	Shade sh = decodeHit( e.hit, x - e.out * e.hit.t, e.out );
	if( J && params.texFilter ){
		RayDiffG rd;
		rd.valid = 1;
		rd.ox = rd.oy = J->q;
		lamp::lensRays( LAMP_CAM( time ), J->ux, J->uy, J->q, -J->c, rd.dx, rd.dy );
		tfFootprint( sh.th, rd, x );
	}
	MapOut at = { -1.0f, 1.0f, 0.0f };
	float3 n = sh.n;
	surfaceAlbedo( m, params.images, params.procTex, sh.th, n, &at );
	surfLook( k, m, params.shadingPhong != 0, params.lobeTables, at.rough, at.spec, at.bumpVar );
	return true;
}
#endif
#ifdef MRT_LAMP_ALL
// mrt-206 (Scene::lampPath, strand.h): a lamp path at a hair. In: h and p, where it struck along d; T, n: along the strand, and its tube's
//  normal; inG: the glass it is in (-1: none); joins: it may be joined to the camera; one, sX, F, pA, pw, cosL, colour: the path's
struct LampStrand {
	Hit h;
	float3 p, d, T, n, ns, beta;		// (n: the true face, ns: the tube's normal)
	const GpuMaterial* m;
	float time, pA, pw, cosL, F, one, sX;
	int v, inG;
	bool joins;
#ifdef MRT_LAMP_SPECTRAL
	const float* lam;  const float* lane;  const float3* eye;
	int lanes;
#else
	float lambda;  float3 colour;
#endif
	// out: the segment it leaves, the way out, how far past p it leaves, the camera's density toward the lamp (strand::dens), and what beta takes
	int skip;
	float3 out, w;
	float on, dens, live;		// (live: strand::lives)
};
// ... where its line leaves the strand again: q, that hit, as h; its normal n and tangent T; on: how far past p
//  (ns: the tube's normal there, n but on an end's disc)
static __device__ __noinline__ bool lampStrandOut( const LampStrand& S, Hit& q, float3& n, float3& ns, float3& T, float& on ){
	const GpuCurveSeg& at = params.curveSegs[S.h.prim];
	const int first = (int)at.first;
#ifdef MRT_MESH_KEYS
	float4 Q[4];
#endif
	auto points = [&]( int step ) -> const float4* {
#ifdef MRT_MESH_KEYS
		return curveAt( (unsigned)( first + step ), S.time, Q );
#else
		return params.curvePoints + first + step;
#endif
	};
	// (about the crossing, worked out from the strand's points: p has a float's steps at its place in the scene)
	const float4* P = points( 0 );
	const float3 o = f3( P[1].x, P[1].y, P[1].z );
	auto about = [&]( const float4& c ){ return f3( c.x - o.x, c.y - o.y, c.z - o.z ); };
	const float r = hair::bsplineRadius( P[0], P[1], P[2], P[3], S.h.b1 );
	float4 R[4];
	for( int i = 0; i < 4; i++ ){ const float3 c = about( P[i] );  R[i] = make_float4( c.x, c.y, c.z, P[i].w ); }
	const float l2 = dot( S.T, S.T );
	int tip = strandTip( S.h.prim, S.h.b1 );
	const float3 x = tip ? S.p - o : hair::bsplineCentre( R[0], R[1], R[2], R[3], S.h.b1 ) + normalize( S.n - S.T * ( l2 > 0.0f ? dot( S.n, S.T ) / l2 : 0.0f ) ) * r;		// (straight out: without the taper's part)
	auto piece = [&]( int step, strand::Piece<float>& to ) -> bool {
		if( step ){
			const int prim = (int)S.h.prim + step;		// (the strand's next segment starts at its next point)
			if( prim < 0 || first + step + 3 >= params.curvePointCount || params.curveSegs[prim].strand != at.strand ) return false;
		}
		const float4* A = points( step );
		for( int i = 0; i < 4; i++ ){ to.c[i] = toLw( about( A[i] ) - x );  to.r[i] = A[i].w; }
		return true;
	};
	lw::V3<float> N = toLw( S.n );
	float u = S.h.b1;
	int k;
	if( !strand::leaves( piece, toLw( S.d ), N, u, on, k, tip, true ) ) return false;
	q = S.h;
	q.prim = (unsigned)( (int)S.h.prim + k );  q.b1 = u;  q.t = on;
	n = fromLw( N );
	const float4* A = points( k );
	T = hair::bsplineTangent( A[0], A[1], A[2], A[3], u );
	ns = n;
	if( tip ){
		for( int i = 0; i < 4; i++ ){ const float3 c = about( A[i] );  R[i] = make_float4( c.x, c.y, c.z, A[i].w ); }
		const float3 e = x + S.d * on - hair::bsplineCentre( R[0], R[1], R[2], R[3], u ), a = e - T * ( dot( e, T ) / fmaxf_( dot( T, T ), 1e-30f ) );
		ns = length( a ) > 0.0f ? normalize( a ) : -S.d;
	}
	return true;
}
// false: it ends here
static __device__ __noinline__ bool lampStrand( LampStrand& S, int& matt, int most, Rng& rng ){
	struct { Hit h;  float3 p, n, ns, T;  float cosIn, on; } x[2];		// (n: the true face, ns: the tube's normal)
	const float3 d = S.d, wi = -d;
	const float time = S.time, one = S.one, sX = S.sX, least = strand::least<float>();
	x[0].h = S.h;  x[0].p = S.p;  x[0].n = S.n;  x[0].ns = S.ns;  x[0].T = S.T;  x[0].cosIn = -dot( d, S.n );  x[0].on = 0.0f;
	int count = 1;
	if( lampStrandOut( S, x[1].h, x[1].n, x[1].ns, x[1].T, x[1].on ) ){
		x[1].p = S.p + d * x[1].on;  x[1].cosIn = -dot( d, x[1].n );
		const float3 from = leave( x[1].p, x[1].n, wi, 0.0f );
		float3 ws, tr = f3( 1 );
		const float far = shadowToward( from, S.p, ws );
		if( !( far > 0.0f ) || lampReaches( from, ws, far, S.v, time, tr, (int)x[1].h.prim ) ) count = 2;
	}
	StrandLook k;
	if( S.joins && matt < most ) for( int i = 0; i < count; i++ ){
		LensJoin J;
		const float in = fabsf( x[i].cosIn );
		if( !( in > least ) || !lensJoin( x[i].p, x[i].n, x[i].n, rng, J TIME_ARG( time ) LAMP_OWN( S.lam, S.lane, S.lanes ) ) ) continue;
		const float3 p = x[i].p, c = J.c, from = leave( p, x[i].n, c, 0.0f );
		float3 ws, tr = f3( 1 );
		const float far = shadowToward( from, J.q, ws );
		if( !( far > 0.0f ) || !( dot( c, x[i].n ) > least ) ) continue;
		const float dist = length( J.q - p );
#ifdef MRT_LAMP_SPECTRAL
		const float* lam = S.lam;
		const int lanes = S.lanes;
		float seenPane[4];
		if( !lampReachesAt( from, ws, far, S.v, time, lam, seenPane, (int)x[i].h.prim ) ) continue;
#else
		const float lambda = S.lambda;
		const float3 colour = S.colour;
		if( !lampReaches( from, ws, far, S.v, time, tr, (int)x[i].h.prim ) ) continue;
#endif
		LAMP_JOIN_LANES( J )
		LAMP_JOIN_BEER( S.inG, dist )
		LAMP_JOIN_COLOUR
		float through = 1.0f;
		if( params.media.on ){
			J.gain *= mediaTr( params.media, p, c, dist, rng );
			through = lampTr( p, c, dist );
		}
		strandLook( k, *S.m, strandSigma( *S.m, x[i].h ), x[i].T, x[i].ns, c );
		const float r = lamp::ratio( lampPaths(), S.pA, S.pw, S.cosL, strand::seen( J.Pc, in, strandPdf( k, wi ) ) * S.F * through );
		float3 e = mul( S.beta, k.b.evalCos( k.wo, f3( dot( wi, k.X ), dot( wi, k.Y ), dot( wi, k.Z ) ) ) );
#ifdef MRT_LAMP_SPECTRAL
		e = mul( e, laneSeen( S.eye, S.lane, seenPane, lanes ) );
#endif
		lampAdd( J, LAMP_THROUGH_PANES( e * ( J.Pc / in * LAMP_PART( r ) ) ) );
	}
	if( ++matt >= most + params.lampAll.spare ) return false;
	strandLook( k, *S.m, strandSigma( *S.m, S.h ), S.T, S.ns, wi );
	const float c1 = rng.uniform(), u1 = rng.uniform(), v1 = rng.uniform(), side = rng.uniform();
	float3 o;
	if( !k.b.sample( k.wo, c1, u1, v1, o ) ) return false;
	const float q = k.b.pdf( k.wo, o );
	if( !( q > 0.0f ) ) return false;
	o = normalize( k.X * o.x + k.Y * o.y + k.Z * o.z );
	int at = -1, faces = 0;
	for( int i = 0; i < count; i++ ) if( dot( x[i].n, o ) > least && fabsf( x[i].cosIn ) > least ){ at = i;  faces++; }
	if( !faces ) return false;
	if( faces == 2 ) at = side < 0.5f ? 0 : 1;
	const float3 n = x[at].n;
	strandLook( k, *S.m, strandSigma( *S.m, x[at].h ), x[at].T, x[at].ns, o );		// (as the camera's path comes to it)
	const float pdf = strandPdf( k, wi ), cosOut = dot( n, o );
	const float3 kept = k.b.evalCos( k.wo, f3( dot( wi, k.X ), dot( wi, k.Y ), dot( wi, k.Z ) ) );
	S.live = strand::lives( max3( kept ), pdf );
	S.w = kept * ( cosOut * faces / ( fabsf( x[at].cosIn ) * q ) );
	S.dens = strand::dens( pdf );
	S.F = lampTimes( S.F, strandOnward( k, n, o, wi, pdf ) );
	S.skip = (int)x[at].h.prim;
	S.on = x[at].on;
	S.out = o;
	S.p = leave( x[at].p, n, o, 0.0f );
	return true;
}
#endif
// Scene::lampPath: path number params.lamp.first + x, its light added to the pixels that
//  see the surfaces it lands on
extern "C" __global__ void __raygen__lamps(){
	// (mrt-199: the film points no longer run here, as a callable, but in mesh_join.cuh __raygen__images)
#ifdef MRT_LAMP_LENS
	if( params.lensLamps.joining ){
		lensLampJoin( params.lensLamps.first + optixGetLaunchIndex().x );
		return;
	}
#endif
#ifdef MRT_LAMP_ALL		// (mrt-207: no other program has lamp paths, mrt-193)
	const GpuLamps& P = params.lamp;
	Rng rng;
	rng.seed( params.seed ^ 0x1A3B5C7D9E0F2143ULL, P.first + optixGetLaunchIndex().x, 1 );
	const int maxBounces = params.maxBounces, maxVertices = params.maxVertices;		// tracePath's
	const float pixels = lampPaths();
	// a point on a lamp, by power; its radiance; the direction into a glass object's sphere
	const float pick = rng.uniform(), a = rng.uniform(), b = rng.uniform();
	float3 y, ny, Le;
	float pA, when = -1.0f;		// (when: its time in the shutter, where the start needs it)
	float offY = 0.0f;		// Shade::off, at y (0: a light's own shape, or no surface)
	// mrt-180: lamp::sampledRatio at the path's first surface x, 0 where that is glass or a mirror; the
	//  light it left (-1: an emitter, of density pE)
	float sX = 0.0f, pE = 0.0f;
	int from = -1;
	bool glows = false;		// (its surface: one the lamp images' points find)
#ifdef MRT_LAMP_SPECTRAL
	int gasVol = -1;		// the volume it starts in, and the fire's temperature there
	float gasT = 0.0f;
#endif
	// mrt-202 (Scene::lampPath): from the environment map: pe its density of the direction, d (the light's way)
	const bool fromBare = params.lampAll.numBare > 0 && pick >= params.lampAll.bareFrom;		// mrt-203: a sun or a point
	const bool fromGas = params.lampAll.numGas > 0 && !fromBare && pick >= params.lampAll.gasFrom;		// a glowing volume
	const bool fromEnv = params.lampAll.envShare > 0.0f && !fromBare && !fromGas && !( pick < ( P.numLights > 0 ? P.lights[P.numLights - 1].upTo : P.emitShare ) );
	float3 d;
	float pe = 0.0f;
	if( fromEnv ){
		Le = envSample( params.env, a, b, d, pe );
		if( !( pe > 0.0f ) ) return;
		d = normalize( d );
		pe = envPdf( params.env, d );		// (as the camera's paths read it)
		d = -d;
		pA = params.lampAll.envShare * pe;
		y = ny = d;
	}
	else if( fromBare ){
		int i = P.numLights;
		while( i < P.numLights + params.lampAll.numBare - 1 && pick >= P.lights[i].upTo ) i++;
		from = P.lights[i].light;
		const GpuLight& Lt = params.lights[from];
		pA = P.lights[i].pA;
		Le = Lt.color * ( PI * lightStrength( Lt ) );		// (lampRadiance)
		if( Lt.directional ) d = normalize( -Lt.direction );
		else d = f3( 0, 1, 0 );
		y = Lt.position;
		ny = d;
	}
	else if( fromGas ){		// (glow_grid.h start; Le: its light per unit volume)
		const GpuLampAll& A = params.lampAll;
		float at[3];
		glow::start( A.gas, A.numGas, fminf_( 1.0f, ( pick - A.gasFrom ) / A.gasShare ), a, b, rng.uniform(), at );
		y = f3( at[0], at[1], at[2] );
		Le = f3( 0 );
#ifdef MRT_LAMP_SPECTRAL
		float all = 0.0f;		// mrt-201 (Scene::lampPathAs): one of the volumes that glow at y, by its density there: each has its own spectrum
		for( int vi = 0; vi < params.media.numVolumes; vi++ ){
			const GpuVolume& V = params.media.volumes[vi];
			if( !V.emits || V.lightProxy ) continue;
			float3 e = f3( 0 );
			float T;
			const float sigma = volSigmaGlowT( V, params.media.blackbody, y, e, T );
			if( !( sigma > 0.0f ) ) continue;
			all += sigma;
			if( gasVol >= 0 && rng.uniform() * all >= sigma ) continue;
			gasVol = vi;  gasT = T;  Le = e;
		}
		Le = Le * all;		// (its density over the chance it was taken by, its share of all)
#else
		for( int vi = 0; vi < params.media.numVolumes; vi++ ){
			const GpuVolume& V = params.media.volumes[vi];
			if( !V.emits || V.lightProxy ) continue;
			float3 e = f3( 0 );
			const float sigma = volSigmaGlow( V, params.media.blackbody, y, e );
			if( sigma > 0.0f ) Le += e * sigma;
		}
#endif
		if( !( max3( Le ) > 0.0f ) ) return;
		pA = A.gasShare * glow::startPdf( A.gas, A.numGas, at );
		d = ny = f3( 0, 1, 0 );
	}
	else
	if( pick < P.emitShare ){
		int e;
#ifdef MRT_MESH_KEYS		// mrt-206: where one that moves is hangs on its time (it stands after all that do not)
		//  (one that moves may start none itself; the last that does tells it)
		bool moves = false;
		for( int k = params.numEmitters - 1; k >= 0 && params.emitters[k].sphere && params.emitters[k].b.y > 0.0f && !moves; k-- ) moves = params.emitters[k].lamps;
		if( moves ) when = params.merge.hits && params.merge.passTime >= 0.0f ? params.merge.passTime : rng.uniform();
		Le = sampleEmitter( params, pick / P.emitShare, a, b, y, ny, pA, &e, when );
#else
		Le = sampleEmitter( params, pick / P.emitShare, a, b, y, ny, pA, &e );
#endif
		if( !params.emitters[e].lamps || !( pA > 0.0f && max3( Le ) > 0.0f ) ) return;
		offY = emitterOff( e, ny );
		glows = params.emitters[e].glows != 0;
		pE = pA;
		pA *= P.emitShare;
	}
	else{
		int i = 0;
		while( i < P.numLights - 1 && pick >= P.lights[i].upTo ) i++;
		const GpuLight& Lt = params.lights[P.lights[i].light];
		float area;
		y = lightSurfacePoint( Lt, a, b, ny, area );
		Le = Lt.color * ( PI / ( Lt.stands ? lightNominalAngle( Lt ) : lightSolidAngle( Lt, y ) ) );
		pA = P.lights[i].pA;
		from = P.lights[i].light;
	}
	const bool spot = from >= 0 && params.lights[from].spot;		// mrt-203
	const bool fromFar = fromEnv || ( fromBare && params.lights[from].directional );
	const float one = fromBare ? 0.0f : 1.0f;		// (Scene::lampPath: one)
	const bool fromSun = fromBare && params.lights[from].directional;
	const int aims = fromFar && params.lampAll.aimsOn[fromSun] ? (int)fromSun : -1;		// mrt-203: by the learned places (lamp_learn.h), not by the lists
	const float aimShare = aims >= 0 ? params.lampAll.aimed[aims] : fromSun ? params.lampAll.sunAim : params.lampAll.aimShare;
	const int firstAim = fromSun ? P.numTargets : 0;		// (a sun's targets are after the others')
	const bool byNear = !fromFar && params.lampAll.aimsOn[2];		// (beside the lists' way, not mixed into it: lampTowardAims)
	float3 nearC = y;
	float nearR = 0.0f, nearU = 0.0f, nearV = 0.0f, nearP = 0.0f, least = 0.0f;		// least: the drawn learned ball's part of the density (lampNearLeast)
	if( byNear ){ nearU = rng.uniform();  nearV = rng.uniform(); }
	const bool toNear = byNear && lampNearPlace( y, nearU, nearV, nearC, nearR, nearP );
	bool aimed = !byNear && aimShare > 0.0f && rng.uniform() < aimShare;
	const int j = aimed && aims < 0 ? firstAim + lamp::pickTarget( P.targets + firstAim, fromSun ? params.lampAll.numSun : P.numTargets, rng.uniform() ) : 0;
	if( aimed && !fromFar && j >= P.numTargets - params.lampAll.balls && lamp::ballHolds( P.targets[j], y ) ) aimed = false;		// mrt-206 (lamp.h aimPdf)
	const float ua = rng.uniform(), ph = 2.0f * PI * rng.uniform();
	const float drawn = rng.uniform();		// its time in the shutter; mrt-206: or the pass's (Scene::lampPath)
	const float time = params.merge.hits && params.merge.passTime >= 0.0f ? params.merge.passTime : when >= 0.0f ? when : drawn;
	if( fromFar ){
		// (read one by one: `aimed ? a target's : params'` handed on by reference is one address for two kinds of
		//  memory, the card's and the launch parameters')
		const float3 sceneC = params.lampAll.envC;
		const float sceneR = params.lampAll.envR;
		float3 c = sceneC;
		float r = sceneR;
		if( aimed && aims >= 0 ){
			const GpuLampAim* at = params.lampAll.aims[aims];
			const int k = lamp::pickAim( at, rng.uniform() );
			c = at[k].c;  r = at[k].r;
			least = params.lampAll.aimed[aims] * at[k].p / ( r * r ) * INV_PI;
		}
		else if( aimed ){ const lamp::Target<float3, float> t = P.targets[j];  c = t.c;  r = t.r; }
		y = lamp::acrossFrom( c, r, sceneC, sceneR, d, ua, sinf( ph ), cosf( ph ) );
	}
	else if( toNear ){ d = lampNearToward( y, nearC, nearR, ua, ph );  least = lampNearLeast( y, nearC, nearR, nearP ); }
	else if( aimed ) d = normalize( lamp::aim( P.targets[j], y, ua, sinf( ph ), cosf( ph ) ) );
	else if( fromGas ) d = normalize( lamp::beamDir( f3( 0, 0, 1 ), -1.0f, ua, sinf( ph ), cosf( ph ) ) );		// evenly all round
	else if( spot || fromBare ) d = normalize( lamp::beamDir( params.lights[from].spotDir, params.lights[from].spotCosOuter, ua, sinf( ph ), cosf( ph ) ) );
	else{		// by the cosine about ny
		float3 e1, e2;
		frameAround( ny, e1, e2 );
		const float st = sqrtf( ua );
		d = normalize( e1 * ( st * cosf( ph ) ) + e2 * ( st * sinf( ph ) ) + ny * sqrtf( 1.0f - ua ) );
	}
	const float cosL = fromEnv || fromBare || fromGas ? 1.0f : dot( ny, d );
	if( !( cosL > 0.0f && pA > 0.0f ) ) return;
	float pw = fromGas ? lampGasPdf( y, d ) : fromEnv ? lampAcross( y, d ) : lampPdfFrom( y, d, cosL, from );
	if( pw < least ) pw = least;
	if( !( pw > 0.0f ) ) return;
	float3 beta = Le * ( cosL / ( pA * pw ) );
#ifdef MRT_LAMP_SPECTRAL
	// mrt-201 (Scene::lampPathAs<true>): `beta` is what the lanes share, RGB; lane[k] a number for each: the lamp's spectrum
	//  over the reference white, `absorption` and reflectances; eye[k]: the camera's throughput at lam[k], over their number
	const GpuSpectral& S = params.spectral;
	const int lanes = min( params.spectralLanes, 4 );
	// mrt-202 (srcs): and as many more where there are dyes, light that a dye may take in; the camera sees the first ones alone
	const int srcs = params.lampSpec.dyes >= 0 ? lanes : 0, every = lanes + srcs;
	float lam[LANES_MOST] = { 0, 0, 0, 0, 0, 0, 0, 0 }, lane[LANES_MOST] = { 1, 1, 1, 1, 1, 1, 1, 1 };
	auto eyeLit = [&]() -> bool { for( int k = 0; k < lanes; k++ ) if( lane[k] > 0.0f ) return true;  return false; };		// (past layers the one lane left may be a dye's)
	float seenPane[4] = { 1, 1, 1, 1 };		// what the panes before the camera let through of each
	float3 eye[4];
	{
		const float u = params.lampSpec.passU >= 0.0f ? params.lampSpec.passU : rng.uniform();
		const int spd = from >= 0 ? S.lightSpd[from] : -1;
		const bool hued = gasVol >= 0 && params.media.volumes[gasVol].spd >= 0;
		for( int k = 0; k < lanes; k++ ){
			lam[k] = cameraWavelength( S, params.lambdaW, params.lambdaCdf, optics::heroU( u, k ), eye[k] );
			eye[k] = eye[k] / (float)lanes;
			if( spd >= 0 ) lane[k] = curveAt( S.pool + spd, lam[k] ) / specWhite( S, lam[k] );		// (lightAt)
			if( hued ) lane[k] = volOverWhite( params.media.volumes[gasVol], S, lam[k], gasT );
		}
		if( srcs ){
			const float us = rng.uniform();
			for( int k = lanes; k < every; k++ ){
				lane[k] = laneSource( optics::heroU( us, k - lanes ), srcs, lam[k] );
				if( spd >= 0 && lane[k] > 0.0f ) lane[k] *= curveAt( S.pool + spd, lam[k] ) / specWhite( S, lam[k] );
				if( hued && lane[k] > 0.0f ) lane[k] *= volOverWhite( params.media.volumes[gasVol], S, lam[k], gasT );
			}
		}
		if( spd >= 0 ) beta = S.lightBase[from] * ( PI * ( fromBare ? lightStrength( params.lights[from] ) : 1.0f / ( params.lights[from].stands ? lightNominalAngle( params.lights[from] ) : lightSolidAngle( params.lights[from], y ) ) ) * cosL / ( pA * pw ) );		// (lampRadiance)
		if( gasVol >= 0 ){		// (cool gas is dim at every lane: that belongs to what they share)
			float m = 0.0f;
			for( int k = 0; k < every; k++ ) m += lane[k] / (float)every;
			if( !( m > 0.0f ) ) return;
			for( int k = 0; k < every; k++ ) lane[k] = lane[k] / m;
			beta = beta * m;
		}
	}
#endif
	float3 o = leave( y, ny, d, offY );
	if( ( fromBare && !fromFar ) || fromGas ) o = y;		// (no surface there)
	GlassIn inside = 0;		// mrt-203, Beer's law (glass_in.h): the glasses the path is in, as tracePath's
#ifndef MRT_LAMP_SPECTRAL
	// mrt-203 (Scene::lampPathAs): its wavelength from its first dispersive glass on (nm; 0: none yet), and that one's colour weight,
	//  which beta is without: a join gives it (LAMP_JOIN_COLOUR), and a merge (hitLight)
	float lambda = 0.0f;
	float3 colour = f3( 1 );
#endif
	if( spot ){
		const float sp = lightSpotToward( params.lights[from], d );
		if( !( sp > 0.0f ) ) return;
		beta = beta * sp;
	}
	LampWalk walk;			// mrt-203: read and set only where there is fog or a volume
	walk.owed = walk.med = -1;
#ifdef MRT_NEAR
	const unsigned long long number = P.first + optixGetLaunchIndex().x - params.places.first;
	walk.near.on = false;
	walk.leaves = params.places.ask > 0.0f && number % params.places.every == 0;
	walk.path = walk.leaves ? (unsigned)( number / params.places.every ) : 0u;
#endif
	float F = 1.0f;			// mrt-180: the product of lamp::tilt so far; Fx: with this surface's own
	// mrt-211 (Scene::lampPath): thin-walled sheets passed straight on (tracePath's tShell, shellRun, the other way)
	bool first = true;		// nothing but such between the lamp and here
	float since = 0.0f;		// through them since the last vertex; panes: how many
	int panes = 0;
	int past = surf::NOWHERE;	// mrt-212 (Scene::lampPath): the lowest class of the surfaces it has left (read only with GpuMerge::widest)
	bool fogged = false;	// ... and it scattered in the fog or a volume, and every surface since lets that collect it (surface.h fogTakes)
	int matt = 0;			// matt vertices the path has bounced off
	int most = maxBounces;	// and may have: tracePath stops at a mirror once they are used up
	bool free = fromBare;	// LampWalk::free
	bool flat = false;		// from a lamp by one flat mirror to here (lampChainAt)
#ifdef MRT_SECOND
	// (Scene::lampPathAs) the second look (merge.h). bare: the lamp shone straight onto its first surface, and that was no glass or
	//  sharp mirror; onX2: its last matt surface may be an x2, and that is `behind` back
	bool bare = fromBare || fromFar || fromGas, onX2 = false;
	float behind = 0.0f;
#endif
	// (Scene::lampPathAs) all from the lamp to here are surfaces that the lamp images' points go on by: so many bounces of theirs; under 0: not so
	int pts = -1;
#ifdef MRT_IMAGE_BODIES
	const bool ptsOn = params.lampSeen.on && params.lampSeen.bodies;
	if( ptsOn && !fromGas ) pts = fromEnv ? ( params.lampSeen.skyLeast > 0.0f ? 0 : -1 ) : from >= 0 ? ( params.lights[from].traced ? 0 : -1 ) : glows ? 0 : -1;
#endif
	// the density of the camera's light sample at p of the lamp this path has come from straight along d, way back
	auto straightPl = [&]( float3 p, float3 d, float way ) -> float {
		const float pl = fromGas ? params.media.numGrids > 0 ? glowPdf( p, -d ) : 0.0f : fromEnv ? pe : from >= 0 ? lampSamplePdf( params.lights[from], p, -d, way ) : pE * way * way / cosL;
		return params.media.fog && !fromGas ? pl / lampFogTr( p, -d, fromFar ? INF : way ) : pl;		// mrt-203 (lampSampledAt)
	};
	int skip = -1;		// mrt-206: the hair segment it leaves
	// vertex v: the camera's path to it and on to the lamp has v + 1, tracePath's limit maxVertices
	for( int v = 1; v < maxVertices; v++ ){
		const bool was = free, wasFlat = flat;
		free = flat = false;
		Hit h = traceClosestSorted( o, d, 0.0f, INF, skip, time, v );		// mrt-193: the threads in order here
		skip = -1;
		// mrt-203: those that a lamp or the gas is in, asked a little way on, for y may lie on a glass's face: at most halfway to the first
		//  face of anything this ray meets, so in the same glasses, however thin they are (1: any length does where it meets nothing)
		if( v == 1 && !fromFar ) inside = glassAround( y + d * fminf_( 1.0f, 0.5f * ( h.kind == HIT_MISS ? INF : h.t ) ), time );
		if( params.media.on ){		// mrt-203
			walk.in = beerTop( inside );  walk.inside = inside;
			walk.fromGas = fromGas;  walk.from = from;  walk.fromEnv = fromEnv;  walk.fromFar = fromFar;  walk.one = one;
			walk.pA = pA;  walk.pw = pw;  walk.cosL = cosL;  walk.pe = pe;  walk.pE = pE;  walk.time = time;
#ifndef MRT_LAMP_SPECTRAL
			walk.coloured = lambda > 0.0f;  walk.colour = colour;
#else
			walk.coloured = false;  walk.colour = f3( 1 );		// (each lane has its own)
#endif
			walk.o = o;  walk.d = d;  walk.beta = beta;  walk.F = F;  walk.sX = sX;
			walk.matt = matt;  walk.most = most;  walk.v = v;  walk.first = first;  walk.since = since;  walk.free = was;
#ifdef MRT_NEAR
			walk.past = past;
#endif
#ifdef MRT_LAMP_SPECTRAL
			LampLight lit;
			lit.n = every;  lit.seen = lanes;  lit.lam = lam;  lit.lane = lane;  lit.eye = eye;
#endif
			const int went = lampMedium( walk, h.kind == HIT_MISS ? INF : h.t, rng LANES_ON );
			if( went == LampWalk::ENDS ) return;
			if( went == LampWalk::SCATTERS ){
				o = walk.o;  d = walk.d;  beta = walk.beta;  sX = walk.sX;  pA = walk.pA;  pw = walk.pw;  matt = walk.matt;
				pts = -1;
				first = false;  since = 0.0f;  panes = 0;
				fogged = params.fogRays.on != 0;
				continue;
			}
		}
		// mrt-202: a path from the map starts a scene's width away, and a point that far along a ray is off by more
		//  than leave() steps clear of the surface (2^-16 near an axis, about 100 of a float's steps at 1): found
		//  again from close by. Nothing is nearer than the first hit, so the way there is free
		if( fromFar && v == 1 && h.t > 16.0f && h.kind != HIT_MISS ){
			o = o + d * ( h.t * ( 1.0f - 1.0f / 1024.0f ) );
			h = traceClosest( o, d, 0.0f, INF, -1, time );
		}
		if( h.kind == HIT_MISS ) return;
		float tl;
		bool front;
		// mrt-202: from the map: what stands in the way may be farther out than the path's start
		const float back = fromFar && v == 1 ? INF : h.t;
		if( params.numTraced > 0 && ( back > h.t ? nearestTracedLight( params, o + d * h.t, -d, 1e-6f * h.t, INF, tl, front )
				: nearestTracedLight( params, o, d, 0.0f, h.t, tl, front ) ) >= 0 ) return;
		const int surf = hitObject( h ), bits = P.surf[surf].bits;
		if( !( bits & ( LAMP_GLASS | LAMP_BASE | LAMP_GLOSSY | LAMP_PANE | LAMP_HAIR ) ) ) return;
		const Shade sh = decodeHit( h, o, d );
		const float3 p = sh.p, n = sh.n, face = sh.gn;
		const GpuMaterial& m = params.materials[surf];
		const bool chained = wasFlat && ( m.mneeChain & CHAIN_AT );
		// a `geometry off` light stops a bounce (not a shadow ray): tracePath, going the other way
		if( !was ) for( int i = 0; i < params.numStops; i++ ){
			const GpuLight& Lt = params.lights[i];
			if( !( first && i == from ) && !Lt.traced && lightHitBy( Lt, p, -d, tl ) && tl < back && lightEmitsToward( Lt, p ) ) return;
		}
		// mrt-203, Beer: the glass the path came through; at a glass's face from inside that glass
		if( params.media.beerBits )
			if( const int in = ( bits & LAMP_GLASS ) && dot( d, face ) >= 0.0f ? surf : beerTop( inside ); in >= 0 ){
#ifdef MRT_LAMP_SPECTRAL
				for( int k = 0; k < every; k++ ) lane[k] *= beerOver( in, h.t, lam[k] ).x;
#else
				beta = mul( beta, beerOver( in, h.t, 0.0f ) );
#endif
			}
		// mrt-211 (Scene::lampPath): a pane: straight on or mirrored, picked as tracePath picks, by the mean of its reflectance. Neither
		//  chance is in a weight: each maker of a path has its own, over which its light is
		float3 mirrors = f3( 0 ), np = n;		// (its reflectance over that chance; its normal, with relief)
		if( bits & LAMP_PANE ){
			pts = -1;		// (no point goes by a pane)
			if( params.reliefPanes ) np = sheetNormal( h, o, d );
			const float3 Rp = shellReflectance( m, p, time, fminf_( 1.0f, fabsf( dot( d, np ) ) ) );
			const float mirrored = split::pickChance( mean3( Rp ) );
			const bool back = rng.uniform() < mirrored;
#ifdef MRT_LAMP_SPECTRAL
			if( !laneByPane( S, Rp, back, back ? mirrored : 1.0f - mirrored, lam, lane, every, beta ) ) return;
			mirrors = f3( 1 );
#else
			mirrors = Rp / mirrored;
#endif
			if( !back ){
				if( ++panes > LAMP_PANES ) return;
#ifndef MRT_LAMP_SPECTRAL
				beta = mul( beta, f3( 1 ) - Rp ) / ( 1.0f - mirrored );
				if( !( max3( beta ) > 0.0f ) ) return;
#endif
				since += h.t;
				free = was;
				o = leave( p, face, d, sh.off );
				continue;
			}
		}
		// a vertex: how far from the last one, and is it the first?
		float way = since + h.t;
		const bool firstHere = first;
		if( first && from >= 0 && params.lights[from].stands ){		// mrt-206: it is a `geometry off` lamp's light
			float3 scale;
			float more;
#ifdef MRT_LAMP_SPECTRAL
			float t[LANES_MOST] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
			if( !standInLit( from, p, d, way, v, rng, time, scale, more, lam, t, every ) ) return;
			for( int k = 0; k < every; k++ ) lane[k] *= t[k] * ( beerTop( inside ) >= 0 && more > 0.0f ? beerOver( beerTop( inside ), more, lam[k] ).x : 1.0f );
#else
			if( !standInLit( from, p, d, way, v, rng, time, scale, more, nullptr, nullptr ) ) return;
			if( beerTop( inside ) >= 0 && more > 0.0f ) scale = mul( scale, beerOver( beerTop( inside ), more, 0.0f ) );
#endif
			beta = mul( beta, scale );
		}
#ifdef MRT_NEAR
		const NearPlace nearWas = walk.near;		// mrt-212 (Scene::lampPathAs)
		NearPlace& nearNow = walk.near;
		walk.near.on = false;
#endif
		first = false;  since = 0.0f;  panes = 0;
#ifdef MRT_SECOND
		if( onX2 ) behind += way;
		if( ( bits & LAMP_HAIR ) || ( ( bits & LAMP_GLASS ) && m.glass.blur > 0.0f ) ){ onX2 = false;  bare = bare || firstHere; }
#endif
		const float gi = fabsf( dot( d, face ) ), si = fabsf( dot( d, n ) );
		if( !( gi > 1e-6f && si > 1e-6f ) && !( bits & LAMP_HAIR ) ) return;
		const float Fs = F * lampTilt( si, gi );		// (by the smooth normal)
		if( params.media.on && walk.owed >= 0 ) sX = lampArrive( walk, sX, p );		// mrt-203
		if( fromGas && firstHere ) pA = lampGasLine( p, -d, pw );		// (Scene::gasLeft)
		if( bits & LAMP_HAIR ){		// mrt-206 (strand.h): it stands at both crossings of its line with the strand
			pts = -1;
			LampStrand S;
			S.h = h;  S.p = p;  S.d = d;  S.T = sh.hairT;  S.n = face;  S.ns = n;  S.beta = beta;  S.m = &m;
			S.time = time;  S.pA = pA;  S.pw = pw;  S.cosL = cosL;  S.F = F;  S.one = one;  S.sX = sX;
			S.v = v;  S.inG = beerTop( inside );  S.joins = !firstHere;
#ifdef MRT_LAMP_SPECTRAL
			S.lam = lam;  S.lane = lane;  S.eye = eye;  S.lanes = lanes;
#else
			S.lambda = lambda;  S.colour = colour;
#endif
			if( !lampStrand( S, matt, most, rng ) ) return;
			if( firstHere ) sX = lamp::sampledRatio( straightPl( p + d * S.on, d, way + S.on ), 1.0f, S.dens );		// (`past` stays: path.cc lt.cls)
			const float live = S.live;
			if( !( live > 0.0f ) || rng.uniform() >= live ) return;
			beta = mul( beta, S.w ) / live;
			F = S.F;
			o = S.p;  d = S.out;  skip = S.skip;
			fogged = false;		// (as Scene::lampPath)
			continue;
		}
		if( bits & LAMP_PANE ){		// mrt-211: a pane's mirrored light: a vertex, as the reflection off glass below
			const float inG = dot( d, face ), sp = fabsf( dot( d, np ) );
			d = normalize( d + ( dot( d, np ) < 0.0f ? np : -np ) * ( 2.0f * fminf_( 1.0f, sp ) ) );
			if( blendedOver( np, face ) && !lamp::glassWay( true, inG, dot( d, face ) ) ) return;
			const float so = fabsf( dot( d, np ) );
			if( !( so > 1e-6f && sp > 1e-6f ) ) return;
			beta = mul( beta, mirrors ) * ( fabsf( dot( d, face ) ) * sp / ( so * gi ) );
			if( !( max3( beta ) > 0.0f ) ) return;
			F = lampTimes( F, lampTilt( sp, gi ) * lampTilt( dot( d, face ), so ) );
			free = was;
			o = leave( p, face, d, sh.off );
			continue;
		}

		if( bits & LAMP_GLASS ){
			if( !( bits & LAMP_CLEAR ) ) pts = -1;
			// mrt-193: the side by the true face (glassScatter, lamp::glassWay)
			// mrt-207 (Scene::lampPath): joined to the camera, where that sees it first and from outside (tracePath's frostJoin): a path straight
			//  from the lamp too: mrt-212: the camera's light samples there (frostLights) have their part, sX, by the one density of all
			//  three. It costs no bounce, so none need be left (lampAll.spare)
			const bool sampled = firstHere && !fromBare && !fromGas && m.glass.blur > 0.0f;
			const float xPl = sampled ? straightPl( p, d, way ) : 0.0f;
			// (Scene::lampPath) kept for the camera's paths that see this rough glass through clear glass (tracePath's frostSeen)
			if( ( bits & LAMP_FROST_KEPT ) && params.merge.hits && ( !firstHere || fromBare ) && matt <= most ){
				const float keptF = bits & LAMP_EVEN ? Fs : F;		// (relief: without this surface's own lamp::tilt)
#ifdef MRT_LAMP_SPECTRAL
				if( keptF > 0.0f && ( !srcs || eyeLit() ) )
#else
				if( keptF > 0.0f )
#endif
				mergeKeep( p, -d, beta / gi, ( fromBare ? -pA : pA ) * pw * PI / ( cosL * keptF ), sX, surf, v, most - matt + 1, past		// (glass costs no bounce)
#ifdef MRT_LAMP_SPECTRAL
					, false, -1, dot( d, face ) < 0.0f, fogged, lane
#else
					, lambda > 0.0f, -1, dot( d, face ) < 0.0f, fogged
#endif
					);
			}
#ifdef MRT_LAMP_SPECTRAL
			float ior = m.glass.ior;
			if( m.glass.abbe > 0.0f ){		// mrt-202: at one of its wavelengths from here on (behind a dye it has more again)
				const int one = lamp::laneEven( lane, every, rng.uniform() );
				if( one < 0 ) return;
				ior = cauchyIOR( m.glass.ior, m.glass.abbe, lam[one] );
				if( params.merge.counts ) atomicAdd( params.merge.counts + MERGE_LANES_RAINBOW, 1ull );
			}
#else
			if( m.glass.abbe > 0.0f && !( lambda > 0.0f ) ) lambda = disperse( params.merge.passLambda > 0.0f ? 0.0f : rng.uniform(), colour );
			const float ior = m.glass.abbe > 0.0f ? cauchyIOR( m.glass.ior, m.glass.abbe, lambda ) : m.glass.ior;
#endif
			if( bits & LAMP_FROST ){
				LensJoin J;
				float dens = 0.0f, fc = 0.0f;
				int cls = 0;
				bool fog = false, back = false;		// (mirrored)
				float3 coat;		// mrt-203: a film's colour there, for frostPart
				const bool met = lensJoin( p, face, face, rng, J TIME_ARG( time ) LAMP_OWN( lam, lane, lanes ) );
				// (relief as the camera sees it, filtered over its pixel: Scene::lampPath)
				const bool carved = !( bits & LAMP_EVEN );
				const float3 ns = met && carved ? lampReliefSeen( m, sh, p, n, J, time ) : n;
				const float sS = carved ? fabsf( dot( d, ns ) ) : si, Fc = carved ? F * lampTilt( sS, gi ) : Fs;
				if( met && ( !blendedOver( ns, face )
						|| lamp::glassWay( dot( d, ns ) * dot( J.c, ns ) < 0.0f, -dot( J.c, face ), -dot( d, face ) ) ) ){
					float pb;
					fc = frostToward( m, p, time, ns, J.c, -d, ior, true, pb, back, m.film ? &coat : nullptr );
					dens = frostedDens( m, p, time, ns, J.c, -d, ior, cls, &fog );
				}
				if( fc > 0.0f && cls <= past && !( fogged && fog ) ){		// (mrt-212: a wider surface behind this one collects it, or the fog)
					const float3 c = J.c, from = leave( p, face, c, sh.off );
					float3 ws, tr = f3( 1 );
					const float far = shadowToward( from, J.q, ws );
					if( far > 0.0f && LAMP_REACHES( v ) ){
						float through = 1.0f;
						const float dist = length( J.q - p );
						LAMP_JOIN_LANES( J )
						if( params.media.beerBits ){ LAMP_JOIN_BEER( beerTop( glassLeave( inside, surf, params.media.beerBits ) ), dist ) }		// mrt-203: (this glass may stand in another, with the eye)
						LAMP_JOIN_COLOUR
						if( params.media.on ){
							J.gain *= mediaTr( params.media, p, c, dist, rng );
							through = lampTr( p, c, dist );
						}
						const float r = lamp::ratio( pixels, pA, pw, cosL, J.Pc * dens * Fc * through );
						if( sampled ) sX = lamp::sampledRatio( xPl, sS, dens );
#ifdef MRT_LAMP_SPECTRAL
						if( m.film ) for( int k = 0; k < lanes; k++ ) seenPane[k] *= frostPart( m, coat, back, lam[k] ).x;		// (LAMP_REACHES sets it anew)
						const float3 e = mul( beta, laneSeen( eye, lane, seenPane, lanes ) );
#else
						const float3 e = m.film ? mul( beta, frostPart( m, coat, back, 0.0f ) ) : beta;
#endif
						lampAdd( J, LAMP_THROUGH_PANES( e * ( fc * J.Pc / gi * LAMP_PART( r ) ) ) );
					}
				}
			}
			// mrt-207 (Scene::lampPath): the way goes by the relief's normal, read at the point itself, as a camera path reads it after a matt
			//  bounce (it has no footprint then)
			float3 ng = n;
			float sg = si, turns = 1.0f;		// (turns: what a rough one's two densities differ by, the index in it)
			if( !( bits & LAMP_EVEN ) ){
				surfaceAlbedo( m, params.images, params.procTex, sh.th, ng );
				sg = fabsf( dot( d, ng ) );
				if( !( sg > 1e-6f ) ) return;
			}
			float3 wi, coat = f3( 1 );
			float coatF = 1.0f;		// mrt-203: a film's chance of the reflection, and coat its colour; 1: none, or total reflection
			bool reflected, mirrored = false;		// (mirrored: at the first facet)
			float3 took = f3( 1 );
			const bool frosted = m.glass.blur > 0.0f, facetsOn = frosted && frostFacets( m );		// (off: the masking first, as before; it goes with the switch)
			if( frosted ){
				if( !lampFrostedOn( m, ior, p, time, d, ng, face, rng, wi, reflected, turns, coat, coatF, mirrored, took ) ) return;
				if( !facetsOn ) beta = beta * took.x;
				if( sampled )		// the camera comes from where the path goes now, and samples the lamp the path came from
					sX = lamp::sampledRatio( xPl, 1.0f, PI * frostPdf( m, p, time, ng, normalize( wi ), -d, ior, reflected == ( dot( d, face ) < 0.0f ), reflected ) );
			}
			else{
				float c = rng.uniform();
				if( m.film ){
					coatF = coatedGlass( m, p, time, d, ng, face, ior, false, 0.0f, 0.0f, coat );
					c = c < coatF ? -1.0f : 2.0f;
				}
				if( !glassScatter( d, ng, face, ior, 0.0f, 0.0f, 0.0f, c, wi, reflected ) ) return;
				mirrored = reflected;
			}
			if( coatF < 1.0f ){		// (Scene::lampPath byPane)
				const float chance = mirrored ? coatF : 1.0f - coatF;
#ifdef MRT_LAMP_SPECTRAL
				if( !laneByPane( S, coat, mirrored, chance, lam, lane, every, beta, facetsOn ) ) return;
#else
				beta = mul( beta, coatPart( coat, mirrored, 0.0f ) ) / chance;
				if( !( max3( beta ) > 0.0f ) ) return;
#endif
			}
			if( facetsOn && m.film ){		// ... and its later facets' (a colour that may pass 1: over its strongest part)
				const float most = max3( took );
				if( !( most > 0.0f ) ) return;
#ifdef MRT_LAMP_SPECTRAL
				if( !laneByPane( S, took / most, true, 1.0f / most, lam, lane, every, beta, true ) ) return;
#else
				beta = mul( beta, took );
#endif
			}
			if( !reflected ){		// no eta^2, as the path tracer (Scene::lampPath)
				const float eta = dot( d, face ) < 0.0f ? 1.0f / ior : ior;
				beta = beta * ( eta * eta );
				if( !facetsOn ) F *= eta * eta;		// (else it is in turns)
			}
			const float inG = dot( d, face );
			d = normalize( wi );
			// light's own direction of travel at an interpolated normal (Veach 1997, 5.3.2)
			const float so = fabsf( dot( d, ng ) );
			if( !( so > 1e-6f ) ) return;
			beta = beta * ( fabsf( dot( d, face ) ) * sg / ( so * gi ) );
			F = lampTimes( F, lampTilt( sg, gi ) * lampTilt( dot( d, face ), so ) * turns );
			free = was && !( m.glass.blur > 0.0f );		// (frosted glass scatters)
			if( !reflected ) inside = beerThrough( inside, surf, inG < 0.0f );		// mrt-203
			o = leave( p, face, d, sh.off );
			continue;
		}

		// matt and mirror, as tracePath picks between them
		LampAt A;
		A.m = &m;
		A.p = p;  A.d = d;  A.gi = gi;  A.si = si;
		float3 nb = n;
		MapOut maps = { -1.0f, 1.0f, 0.0f };
		const bool textured = hasTexture( m );
		const float3 color = textured ? surfaceAlbedo( m, params.images, params.procTex, sh.th, nb, &maps ) : m.color;
		A.even = !blendedOver( nb, n );		// no relief here
		const bool carved = !( bits & LAMP_EVEN );		// (the material has it)
		const float3 R = m.kind == MAT_PHONG ? clamp01( m.reflect ) : f3( 0 );
#ifdef MRT_LAMP_SPECTRAL
		// mrt-201: at the lanes: a mirror's share rhoR and what it leaves; the body's reflectance rho, and x that, rhoL;
		//  body: rho's mean over the light they carry
		float rhoR[LANES_MOST], left[LANES_MOST], rho[LANES_MOST], rhoL[LANES_MOST];
		for( int k = 0; k < every; k++ ){ rhoR[k] = specReflectance( S, R, lam[k] );  left[k] = 1.0f - rhoR[k]; }
		const float3 body = laneGrey( surf, toLinear( color ), lam, lane, every, left, rho, rhoL );
		// mrt-202, a dye (as tracePath's fl): the body gives back 1 - a( l ); glow: what the dye gives out at the camera's lanes
		const GpuFluor* fl = srcs && ( m.kind == MAT_PHONG || m.kind == MAT_CLOTH ) && S.mat[surf].fluor >= 0 ? &S.fluors[S.mat[surf].fluor] : nullptr;
		float glow[4] = { 0, 0, 0, 0 };
		A.glows = 0.0f;
		if( fl ){
			float sum = 0.0f;
			for( int k = 0; k < every; k++ ){ rhoL[k] *= 1.0f - fluorAbsorb( S, *fl, lam[k] );  sum += lane[k]; }
			for( int k = 0; k < lanes; k++ ){ glow[k] = left[k] * laneDye( *fl, lam, lane, lanes, every, lam[k] );  A.glows += glow[k]; }
			A.glows = sum > 0.0f ? A.glows / sum : 0.0f;		// (over the light that came, as aD is)
		}
		const float3 kd = f3( laneMean( lane, rhoL, every ) );
		const bool seenLit = !srcs || eyeLit() || A.glows > 0.0f;
#else
		const bool seenLit = true;
		const float3 body = toLinear( color ), kd = mul( body, f3( 1 ) - R );
#endif
#ifdef MRT_LAMP_SPECTRAL
		const float aD = mean3( kd ) + A.glows, aR = mean3( R );
		const bool dyed = fl;
#else
		const float aD = mean3( kd ), aR = mean3( R );
		const bool dyed = false;
#endif
		const float pMirror = aR <= 0.0f ? 0.0f : aD <= 0.0f && !dyed ? 1.0f : clampf( aR / ( aR + aD ), 0.05f, 0.95f );
		surfLook( A.about, m, params.shadingPhong != 0, params.lobeTables, maps.rough, maps.spec, maps.bumpVar );
		const bool sheet = A.sheet(), layer = A.layer();
		const float3 G = dot( d, face ) < 0.0f ? face : -face, N = ( sheet ? dot( n, G ) > 0.0f : dot( d, n ) < 0.0f ) ? n : -n;
		if( dot( N, G ) <= 0.0f ) return;		// lit on one side by the face, on the other by its smooth normal
		const float3 B = dot( N, n ) > 0.0f ? nb : -nb;
		const float Fx = A.even ? Fs : F * lampTilt( sheet ? dot( B, d ) : fmaxf_( 0.0f, -dot( B, d ) ), gi );
		A.N = N;  A.B = B;  A.G = G;
		A.left = f3( 1 ) - R;
		A.f0 = toLinear( m.f0 );
		A.film = layer && surfFilm( m, p, time, A.fl ) ? &A.lw : nullptr;
		A.lw.f = &A.fl;
		A.dShare = m.kind == MAT_PHONG && m.sss > 0.0f ? 1.0f - m.sss : 1.0f;
#ifdef MRT_LAMP_SPECTRAL
		const float3 fuzzRGB = surfFuzz( m, A.about, toLinear( color ) );
		A.top = max3( fuzzRGB );
		A.fuzz = A.dye = f3( 0 );
#endif
#ifdef MRT_LAMP_SPECTRAL
		if( params.merge.counts ){		// mrt-202 (LampLaneCounts)
			if( layer || A.about.kind == surf::LOBES || ( bits & LAMP_WAX ) ) atomicAdd( params.merge.counts + ( layer ? MERGE_LANES_LAYER : MERGE_LANES_BODY ), 1ull );
			if( A.glows > 0.0f ) atomicAdd( params.merge.counts + MERGE_LANES_DYE, 1ull );
		}
#endif
		LampNormals Nc;			// the normals as the camera's side sees them

		// mrt-180 (Scene::lampPath): lit by the lamp itself: not joined, that path is the light samples'
		const bool straight = firstHere;
		const float xPl = straight ? straightPl( p, d, way ) : 0.0f;
		// mrt-207 (Scene::lampPath): a rough mirror share (surface.h RoughMirror), weighed apart from the body; roughJoins: a wide one, joined
		//  to the camera as the body is (a narrow one the camera passes)
		const float roughA = pMirror > 0.0f && ( bits & LAMP_ROUGH ) ? ggx::glossAlpha( m.gloss ) : 0.0f;
		const bool roughJoins = roughA > 0.0f && !surf::looksPast( roughA ), bodyJoins = ( bits & ( LAMP_MATT | LAMP_GLOSSY ) ) != 0;
		// joined to the camera
		if( !straight && seenLit && ( bodyJoins || roughJoins ) && matt < most ){
			LensJoin J;
#ifdef MRT_LAMP_SPECTRAL
			float lit[4] = { 0, 0, 0, 0 };		// (the dye's too)
			for( int k = 0; k < lanes; k++ ) lit[k] = lane[k] + glow[k];
#endif
			if( lensJoin( p, G, sheet ? f3( 0 ) : carved ? G : N, rng, J TIME_ARG( time ) LAMP_OWN( lam, lit, lanes ) ) && ( sheet || dot( J.c, G ) > 0.0f ) && ( carved || lampNormalFrom( A, J.c, B, Nc ) ) ){
				const float3 c = J.c, from = leave( p, face, c, sh.off );
				float3 ws;
				const float far = shadowToward( from, J.q, ws );
				// the colour as the camera's path sees it: filtered over its pixel, and so the relief and the maps
				float3 kdSeen = kd, nbSeen = nb;
#ifdef MRT_LAMP_SPECTRAL
				float rhoSeen[LANES_MOST];		// (x left)
				for( int k = 0; k < every; k++ ) rhoSeen[k] = rhoL[k];
				float3 fuzzSeen = fuzzRGB;
#endif
				const SurfLook* seen = &A.about;
				SurfLook filtered;
				if( params.texFilter && textured ){
					RayDiffG rd;
					rd.valid = 1;
					rd.ox = rd.oy = J.q;
					lamp::lensRays( LAMP_CAM( time ), J.ux, J.uy, J.q, -c, rd.dx, rd.dy );
					TexHit th = sh.th;
					tfFootprint( th, rd, p );
					nbSeen = n;
					MapOut at = { -1.0f, 1.0f, 0.0f };
					const float3 there = toLinear( surfaceAlbedo( m, params.images, params.procTex, th, nbSeen, &at ) );
					if( at.rough != maps.rough || at.spec != maps.spec || at.bumpVar != maps.bumpVar ){
						surfLook( filtered, m, params.shadingPhong != 0, params.lobeTables, at.rough, at.spec, at.bumpVar );
						seen = &filtered;
					}
#ifdef MRT_LAMP_SPECTRAL
					float plain[LANES_MOST];
					laneGrey( surf, there, lam, lane, every, left, plain, rhoSeen );
					if( fl ) for( int k = 0; k < every; k++ ) rhoSeen[k] *= 1.0f - fluorAbsorb( S, *fl, lam[k] );
					kdSeen = f3( laneMean( lane, rhoSeen, every ) );
					fuzzSeen = surfFuzz( m, A.about, there );
#else
					kdSeen = mul( there, f3( 1 ) - R );
#endif
				}
				// (a glossy Phong surface with no diffuse: the path tracer keeps all its light)
				bool joins = bodyJoins && ( ( bits & LAMP_MATT ) || layer || LAMP_HAS_BODY( mean3( kdSeen ) ) );
				float3 tr = f3( 1 );		// mrt-211
				bool met = ( joins || roughJoins ) && far > 0.0f && ( !carved || lampNormalFrom( A, c, dot( N, n ) > 0.0f ? nbSeen : -nbSeen, Nc ) );
				// mrt-212: not here where a surface behind this one is wider for the path: that one collects it
				bool fog = false;
				if( met && joins && params.merge.widest && ( past < surf::NOWHERE || fogged ) && seen->kind != surf::MATT && !sheet
						&& ( lampNarrow( A, *seen, c, Nc, &fog ) > past || ( fogged && fog ) ) ){		// (or the fog)
					joins = false;
					met = roughJoins;
				}
				if( met && joins && chained && ( seen->kind == surf::MATT || lampNarrow( A, *seen, c, Nc ) == 0 ) ){		// (the chain's)
					joins = false;
					met = roughJoins;
				}
				if( met && LAMP_REACHES( v ) ){
#ifdef MRT_IMAGE_BODIES
					// (seen through a pane it is no point's way)
					const bool ptsSeen = pts >= 0 && pts < IMAGE_LOBES && v <= IMAGE_FAR && !( tr.x != 1.0f || tr.y != 1.0f || tr.z != 1.0f ) && ( bits & LAMP_IMAGE_BODY );
					bool ptsTheirs = false;
#endif
					// mrt-203: what the media let by to the camera; through: the fog's, for the weight
					float through = 1.0f;
					const float dist = length( J.q - p );
					LAMP_JOIN_LANES( J )
					LAMP_JOIN_BEER( beerTop( inside ), dist )		// mrt-203
					LAMP_JOIN_COLOUR
					if( params.media.on ){
						J.gain *= mediaTr( params.media, p, c, dist, rng );
						through = lampTr( p, c, dist );
					}
#ifdef MRT_LAMP_SPECTRAL
					float leftSeen[4];
					const LampLanes L = { lam, lane, rhoSeen, eye, seenPane, fuzzSeen, lanes, J.eye };		// (of a metal or layers)
					if( !layer ) for( int k = 0; k < lanes; k++ ){ rhoSeen[k] *= seenPane[k];  leftSeen[k] = left[k] * seenPane[k]; }
					else for( int k = 0; k < lanes; k++ ) leftSeen[k] = seenPane[k];
					A.top = max3( fuzzSeen );
					if( seen->sheen > 0.0f && !layer ){		// mrt-202: skin's
						float z[4];
						for( int k = 0; k < lanes; k++ ) z[k] = specFuzz( S, fuzzSeen, lam[k] ) * seenPane[k];
						A.fuzz = laneSeen( eye, lane, z, lanes );
					}
					kdSeen = laneSeen( eye, lane, rhoSeen, lanes );
					if( fl ) A.dye = laneSeen( eye, glow, seenPane, lanes );
					const float3 ks = laneSeen( eye, lane, leftSeen, lanes ) * seen->ks;		// (the highlight is grey: the lanes, and what the mirror leaves of each)
#else
					const float3 ks = A.left * seen->ks;
#endif
					float dens;
					if( joins ){
#ifdef MRT_IMAGE_BODIES
						const float3 fc = lampSeenF( A, *seen, c, Nc, kdSeen, ks, dens, ptsSeen ? &ptsTheirs : nullptr );
#elif defined( MRT_LAMP_SPECTRAL )
						const float3 fc = layer ? lampLayerSeenF( A, *seen, c, Nc, L, rng, dens ) : lampSeenF( A, *seen, c, Nc, kdSeen, ks, dens );
#else
						const float3 fc = lampSeenF( A, *seen, c, Nc, kdSeen, ks, dens );
#endif
						const float r = lamp::ratio( pixels, pA, pw, cosL, J.Pc * dens * ( carved ? F * lampTilt( dot( Nc.n, d ), gi ) : Fx ) * through );
						float part = LAMP_PART( r );
#ifdef MRT_NEAR
						if( nearWas.on && ( ( bits & LAMP_MATT ) || params.places.all ) && r > 0.0f && !inTinted( inside ) && LAMP_NO_NEAR_DYE( fl ) )		// mrt-212
							part *= nearLeaves( nearWas, p, J.Pc / fabsf( dot( c, face ) ) * through, dens * ( sheet ? fabsf( dot( Nc.n, d ) ) : fmaxf_( 0.0f, -dot( Nc.n, d ) ) ) * INV_PI, one + sX + r );
#endif
#ifdef MRT_IMAGE_BODIES
						if( ptsTheirs ) lampAddUnmarked( J, LAMP_THROUGH_PANES( mul( beta, fc ) * ( J.Pc / gi * part ) ) );
						else
#endif
						lampAdd( J, LAMP_THROUGH_PANES( mul( beta, fc ) * ( J.Pc / gi * part ) ) );
					}
					if( roughJoins ){
#ifdef MRT_LAMP_SPECTRAL
						float mirrored[4];
						for( int k = 0; k < lanes; k++ ) mirrored[k] = rhoR[k] * seenPane[k];
						const float3 Rs = laneSeen( eye, lane, mirrored, lanes );
#else
						const float3 Rs = R;
#endif
						// (under relief: about the normal seen from there, with what its terminator leaves)
						const float3 Nr = carved ? Nc.n : N;
						const float fc = lampRoughF( m, Nr, c, d, roughA, past, fogged, dens ) * lampSoftened( A, Nc );
						const float r = lamp::ratio( pixels, pA, pw, cosL, J.Pc * dens * ( carved ? F * lampTilt( dot( Nc.n, d ), gi ) : Fx ) * through );
						float part = LAMP_PART( r );
#ifdef MRT_NEAR
						if( nearWas.on && params.places.all && r > 0.0f && !inTinted( inside ) && LAMP_NO_NEAR_DYE( fl ) )		// (as the body)
							part *= nearLeaves( nearWas, p, J.Pc / fabsf( dot( c, face ) ) * through, dens * fmaxf_( 0.0f, -dot( Nr, d ) ) * INV_PI, one + sX + r );
#endif
						lampAdd( J, LAMP_THROUGH_PANES( mul( beta, Rs ) * ( fc * J.Pc / gi * part ) ) );
					}
				}
			}
		}

		// mrt-193 (Scene::lampPath): kept for the camera's paths that see this point through glass (merge.h): what
		//  the joins to the camera above cannot reach. The same hits the camera is joined to, with what their weight needs
#ifdef MRT_LAMP_SPECTRAL
		// mrt-202: what a dye gives out is a hit of its own (merge::Hit::dye)
		for( int own = 0; own < ( A.glows > 0.0f ? 2 : 1 ); own++ ) if( own || !srcs || eyeLit() )
#endif
		if( params.merge.hits && !straight && ( bodyJoins || roughJoins ) && matt < most && ( carved ? F : Fx ) > 0.0f )
			mergeKeep( p, -d, beta / gi, ( fromBare ? -pA : pA ) * pw * PI / ( cosL * ( carved ? F : Fx ) ),
#ifdef MRT_SECOND
				params.merge.second > 0.0f && !bare && !( sX > 0.0f ) ? -fmaxf_( onX2 ? behind : 0.0f, MERGE_NO_X2 ) :		// (GpuMergeHit::sX)
#endif
				sX, surf, v, most - matt, past
#ifdef MRT_LAMP_SPECTRAL
					, false
#else
					, lambda > 0.0f
#endif
#ifdef MRT_LAMP_SPECTRAL
				, own ? (int)MERGE_DYE : pts, chained, fogged, own ? glow : lane
#else
				, pts, chained, fogged
#endif
				);		// (carved: MergeAt::own)

#ifdef MRT_NEAR
		// mrt-212: a place for the camera's first point (near_join.h), one that the lamp itself lights too: any surface from whose body the
		//  path may go on (Scene::lampPath). What a matt one sends is the same every way, and known here; placeSeen() works out the others'
		const bool mattHere = ( bits & LAMP_MATT ) != 0;
		if( params.places.ask > 0.0f && Fx > 0.0f && most - matt > 1 && !inTinted( inside )
				&& ( mattHere ? !chained && aD > 0.0f : params.places.all && ( layer || ( aD > 0.0f && ( sheet || ( ( bits & LAMP_BASE ) && ( bits & LAMP_GLOSSY ) && params.lampAll.gloss ) ) ) ) ) ){
			NearPlace& w = walk.near;
			w.on = true;  w.p = p;  w.n = G;  w.kF = pA * pw * PI / ( cosL * Fx );  w.med = PLACE_SURFACE;  w.list = mattHere ? nearjoin::EVEN : nearjoin::OTHER;
			LampNormals No;
			if( walk.leaves && ( !mattHere || lampNormalFrom( A, G, B, No ) ) ){
#ifdef MRT_LAMP_SPECTRAL
				float3 lit = beta;
#else
				float3 lit = lambda > 0.0f ? mul( beta, colour ) : beta;
#endif
				if( mattHere ){
					float dens;
#ifdef MRT_LAMP_SPECTRAL
					A.dye = f3( 0 );		// (the join's to the camera, above)
					lit = mul( lit, lampSeenF( A, A.about, G, No, f3( 1 ), A.left * A.about.ks, dens ) );		// (its colour is in Place::lane, and what a dye gives out)
#else
					lit = mul( lit, lampSeenF( A, A.about, G, No, kd, A.left * A.about.ks, dens ) );
#endif
				}
#ifdef MRT_LAMP_SPECTRAL
				float each[4] = { 0, 0, 0, 0 };
				for( int k = 0; k < lanes; k++ ) each[k] = mattHere ? lane[k] * rhoL[k] + ( fl ? glow[k] : 0.0f ) : lane[k];
#endif
				w.n = N;
#ifdef MRT_LAMP_SPECTRAL
				for( int own = 0; own < ( !mattHere && A.glows > 0.0f ? 2 : 1 ); own++ )		// (what a dye gives out: a place of its own, as its hits)
#endif
				placeKeep( w, G, lit / gi, straight ? lamp::sampledRatio( xPl, A.even ? si : sheet ? fabsf( dot( B, d ) ) : -dot( B, d ), 1.0f ) : sX, one,
#ifdef MRT_LAMP_SPECTRAL
					own ? (int)PLACE_DYE : -1, straight, v, most - matt, walk.path, past, fogged, own ? glow : each, &A, mattHere ? -1 : surf, toLinear( color ), &maps, pts, chained );
#else
					-1, straight, v, most - matt, walk.path, past, fogged, &A, mattHere ? -1 : surf, kd, &maps, pts, chained );
#endif
				w.n = G;
			}
		}
		// ... and one of a rough mirror share here, whose light goes apart from the body's: mirrorKF is near.kF for the way on by it
		float mirrorKF = 0.0f;
		if( params.places.mirror && roughA > 0.0f && params.places.ask > 0.0f && Fx > 0.0f && most - matt > 1 && !inTinted( inside ) ){
			mirrorKF = pA * pw * PI / ( cosL * Fx );
			if( walk.leaves ){
				NearPlace w;
				w.on = true;  w.p = p;  w.n = N;  w.kF = mirrorKF;  w.med = PLACE_SURFACE;  w.list = nearjoin::OTHER;
				// (straight: the samples that the camera's bounce takes for this share, as where the path goes on by it)
				const float sM = !straight ? sX : MRT_ROUGH_ON && !fromGas
					? lamp::sampledRatio( xPl * ( from >= 0 && lightIsArea( params.lights[from] ) ? (int)ROUGH_LIGHT_SAMPLES : 1 ), carved ? -dot( d, B ) : si, 1.0f ) : 0.0f;
#ifdef MRT_LAMP_SPECTRAL
				float each[4] = { 0, 0, 0, 0 };
				for( int k = 0; k < lanes; k++ ) each[k] = lane[k] * rhoR[k];
				placeKeep( w, G, beta / gi, sM, one, PLACE_MIRROR, straight, v, most - matt, walk.path, past, fogged, each, &A, surf, f3( 0 ), &maps, straight ? -1 : pts, false );
#else
				placeKeep( w, G, mul( lambda > 0.0f ? mul( beta, colour ) : beta, R ) / gi, sM, one, PLACE_MIRROR, straight, v, most - matt, walk.path, past, fogged, &A, surf, f3( 0 ), &maps,
					straight ? -1 : pts, false );
#endif
			}
		}
#endif

		// on
		const int ptsWas = pts;
		pts = -1;
#ifdef MRT_SECOND
		const bool x2Was = onX2, bareWas = bare;		// (a sharp mirror leaves both as they were)
		onX2 = false;  bare = bare || straight;
#endif
		LampStep on;
		on.pts = ptsWas >= 0 && ( bits & LAMP_IMAGE_BODY );
		on.chained = chained;
		on.fog = fogged;
#ifdef MRT_LAMP_SPECTRAL
		A.top = max3( fuzzRGB );
#endif
		if( layer ){		// mrt-202 (Scene::lampPath): from a metal or layers, by its own lobes
			if( ++matt >= most + params.lampAll.spare ) return;
#ifdef MRT_LAMP_SPECTRAL
			const LampLanes L = { lam, lane, rhoL, eye, seenPane, fuzzRGB, every };
			if( !lampLayerOn( A, body, rng, on, L ) ) return;
#else
			if( !lampLayerOn( A, body, rng, on ) ) return;
#endif
			if( on.pts ) pts = ptsWas + 1;
			if( straight ) sX = lamp::sampledRatio( xPl, on.sN, on.dens );
			LAMP_NEAR_ON( on.out, on.dens )
#ifdef MRT_LAMP_SPECTRAL
			const float live = fminf_( 1.0f, max3( on.w ) * on.top );
#else
			const float live = fminf_( 1.0f, max3( on.w ) );
#endif
			if( !( live > 0.0f ) || rng.uniform() >= live ) return;
			beta = mul( beta, on.w ) * ( on.soft / live );
			F = Fx;
			past = min( past, on.cls );
			fogged = on.fog;
			d = on.out;
			o = leave( p, face, d, sh.off );
			continue;
		}
		if( sheet ){		// mrt-207 (Scene::lampPath): through thin cloth or back from it
			if( !( aD > 0.0f || dyed ) || ++matt >= most + params.lampAll.spare ) return;
			SurfColours col;
			lampColours( col, A, A.about, kd );
			Surf from;
			lampToLight( from, A, surfMeans( aD, 0.0f, 0.0f ), col );
			Surf::Onward to;
#ifdef MRT_LAMP_SPECTRAL
			if( fl ){		// mrt-202: with what its dye gives out
				const float by[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
				const float g = laneDyeOn( *fl, lam, lane, lanes, every, rhoL, left, fuzzRGB, R, glow, by, rng );
				if( !( g > 0.0f ) ) return;
				col.kd = toCols( f3( g ) );
			}
#endif
			if( !lampOnward( from, col, rng, to ) ) return;
			d = fromLw( to.o );
			if( straight ) sX = lamp::sampledRatio( xPl, fabsf( dot( B, A.d ) ), surfDens( from, d ) );		// (known only now: the side it leaves by)
			LAMP_NEAR_ON( d, surfDens( from, d ) )
			const float3 w = fromCols( to.w );
#ifdef MRT_LAMP_SPECTRAL
			const float live = fminf_( 1.0f, max3( w ) * ( fl ? 1.0f : laneTop( lane, rhoL, every, kd.x ) ) );
#else
			const float live = fminf_( 1.0f, max3( w ) );
#endif
			if( !( live > 0.0f ) || rng.uniform() >= live ) return;
#ifdef MRT_LAMP_SPECTRAL
			if( !fl ) for( int k = 0; k < every; k++ ) lane[k] *= rhoL[k] / kd.x;		// (as below)
#endif
			beta = mul( beta, w ) / live;
			F = Fx;
			past = 0;
			fogged = false;
			o = leave( p, face, d, sh.off );
			continue;
		}
		if( !( bits & LAMP_BASE ) ) return;
		if( rng.uniform() < pMirror ){
			// (under relief it mirrors about B, read at the point itself: Scene::lampPath)
			if( m.gloss > 0.0f ? !( roughA > 0.0f ) : !( bits & LAMP_RELIEF ) && ( carved || m.photonFallback ) ) return;
			const float3 M = carved ? B : N, wi = -d;
			const float sM = carved ? -dot( d, B ) : si;
			if( !( sM > 1e-6f ) ) return;		// (from behind the relief's normal: no camera path goes there)
			// (straight from a rough one a lamp is no point's find. A sharp one costs no bounce, but a point must have one left)
			if( ptsWas >= 0 && ( bits & LAMP_IMAGE_MIRROR ) ) pts = !( roughA > 0.0f ) ? max( 1, ptsWas ) : straight ? -1 : ptsWas + 1;
			float so = sM, turns = 1.0f, carries = 1.0f, back = 0.0f;		// (|d.n| is the same after a sharp one; a rough one's: of F, and of the light; the camera's density back)
			if( roughA > 0.0f ){
				if( ++matt >= most + params.lampAll.spare ) return;		// (a counted bounce, as tracePath's)
				float dens;
				float3 out;
				carries = lampRoughOn( m, M, d, roughA, rng, out, turns, dens );
				if( !( carries > 0.0f ) ) return;
				// the lamp straight onto it: the camera's light samples there count too, if it takes any for this share (tracePath: none of the gas)
				if( straight && MRT_ROUGH_ON && !fromGas )
					sX = lamp::sampledRatio( xPl * ( from >= 0 && lightIsArea( params.lights[from] ) ? (int)ROUGH_LIGHT_SAMPLES : 1 ), sM, dens );
				d = out;
				back = dens;
				so = dot( d, M );
			}
			else{
				if( matt == 0 ) most = maxBounces - 1;
				d = normalize( d - M * ( 2.0f * dot( d, M ) ) );
				flat = firstHere && from >= 0 && !params.lights[from].directional && ( m.mneeChain & CHAIN_FLAT );		// (the chains take no sun)
#ifdef MRT_SECOND
				onX2 = x2Was;  bare = bareWas;
#endif
			}
			if( !( so > 1e-6f ) || dot( d, G ) <= 0.0f ) return;
			if( !A.even ){
				if( dot( d, N ) <= 0.0f ) return;
				carries *= surf::terminator( toLw( N ), toLw( B ), surf::cosBend( toLw( N ), toLw( B ) ), toLw( wi ) );
			}
			const float cut = fabsf( dot( d, face ) ) * sM / ( gi * so * pMirror ) * carries;
#ifdef MRT_LAMP_SPECTRAL
			const float g = laneMean( lane, rhoR, every );		// (their mean goes to beta, as below)
			if( !( g > 0.0f ) ) return;
			for( int k = 0; k < every; k++ ) lane[k] *= rhoR[k] / g;
			beta = beta * ( g * cut );
#else
			beta = mul( beta, R ) * cut;
#endif
			F = Fx * lampTilt( dot( d, face ), so ) * turns;
#ifdef MRT_NEAR
			walk.near.on = false;		// mrt-212: a join to the body's place brings no light of its mirror's
			if( mirrorKF > 0.0f && back > 0.0f ){
				NearPlace& w = walk.near;
				w.on = true;  w.p = p;  w.n = G;  w.kF = mirrorKF / back;  w.med = PLACE_SURFACE;  w.list = nearjoin::OTHER;
			}
#endif
			free = was && !( roughA > 0.0f );		// (a rough one scatters)
			o = leave( p, face, d, sh.off );
			continue;
		}
		if( !LAMP_HAS_BODY( aD ) && !dyed ) return;		// (tracePath: shared only with a diffuse)
		if( chained && ( bits & LAMP_MATT ) ) return;		// (all that goes on from here is the chain's, by the camera's paths)
		if( bits & LAMP_GLOSSY ){		// mrt-176
			if( !params.lampAll.gloss && !( bits & LAMP_WAX ) ) return;
			bool walk;
			float pWalk;
			float2 parts;
			if( !lampGlossOn( A, kd, bits & LAMP_WAX ? m.sss : 0.0f, pMirror, rng, walk, pWalk, on, parts ) ) return;
			if( !walk ){
				if( chained && on.cls == 0 ) return;
				if( !params.lampAll.gloss || ++matt >= most + params.lampAll.spare ) return;
				if( on.pts ) pts = ptsWas + 1;
				if( straight ) sX = lamp::sampledRatio( xPl, on.sN, on.dens );		// the camera's bounce at x toward the lamp
				LAMP_NEAR_ON( on.out, on.dens )
#ifdef MRT_LAMP_SPECTRAL
				{		// w for each lane: rhoL[k] x the body's part + left[k] x the highlight's
					float wk[LANES_MOST];
					for( int k = 0; k < every; k++ ) wk[k] = rhoL[k] * parts.x + left[k] * parts.y;
					if( A.about.sheen > 0.0f ) for( int k = 0; k < every; k++ ) wk[k] += specFuzz( S, fuzzRGB, lam[k] ) * on.w.x;		// mrt-202: + the fuzz's
					const float by[4] = { parts.x, parts.y, A.about.sheen > 0.0f ? on.w.x : 0.0f, on.w.y };
					const float g = fl ? laneDyeOn( *fl, lam, lane, lanes, every, rhoL, left, fuzzRGB, R, glow, by, rng ) : laneMean( lane, wk, every );
					if( !( g > 0.0f ) ) return;
					// (the lanes only by how they differ from their mean, which stays in beta: their sum never changes. The
					//  mean left in the lanes and divided out of beta ran both out of a float's range after 45 bounces)
					if( !fl ){ on.top = laneTop( lane, wk, every, g );  for( int k = 0; k < every; k++ ) lane[k] *= wk[k] / g; }
					on.w = f3( g );
				}
#endif
				F = Fx;
				past = min( past, on.cls );
				fogged = on.fog;
				o = leave( p, face, on.out, sh.off );
			}
			else{
				if( matt + 1 >= most || v + 1 >= maxVertices ) return;
				if( straight ) sX = lamp::sampledRatio( xPl, si, 1.0f );		// (the camera's walk comes out here: matt)
				LAMP_NEAR_OFF		// (it comes out elsewhere)
				float3 x, nx, gx, T;
				float offX;
				SssEnds e;
				PixelSampler ps;		// (the walk reads only these two)
				ps.rng = rng;  ps.time = time;
#ifdef MRT_LAMP_SPECTRAL
				// mrt-202: at one lane, as the camera's walk; its reflectance, and what the mirror leaves there
				const int alone = lamp::laneAlone( lane, every, ps.rng.uniform() );
				if( alone < 0 ) return;
				const float3 inner = f3( rho[alone] ), over = f3( fl ? left[alone] * ( 1.0f - fluorAbsorb( S, *fl, lam[alone] ) ) : left[alone] );
				const bool seenOut = !srcs || eyeLit();
#else
				const float3 inner = body, over = f3( 1 ) - R;
				const bool seenOut = true;
#endif
				if( !sssWalk( m, surf, h, p, G, inner, beta, ps, x, nx, gx, T, offX, &e ) ) return;
				rng = ps.rng;
				const float cosS = dot( e.out, nx ), cosG = dot( e.out, gx );
				if( !( cosS > 0.0f && cosG > 0.0f && dot( e.in, N ) < 0.0f ) ) return;		// (N: the camera's walk would leave at p with its normal turned inward)
				const float3 out0 = mul( T, over ) * ( si / ( gi * ( 1.0f - pMirror ) * pWalk ) * m.sss * ( cosS / cosG ) );
				// joined to the camera where it comes out, as below
				LensJoin at;
				float pS;
				inside = glassAround( x, time );		// mrt-203: (the wax may stand half in a glass)
				if( seenOut && lensJoin( x, gx, nx, rng, at TIME_ARG( time ) LAMP_OWN( lam, lane, lanes ) ) ){
					const float3 c = at.c;
					SurfLook lookIn;		// (the highlight that dims the walk, by the maps where the camera sees it go in)
					const float in = lampUnder( A, lampLookIn( m, e, x, &at, time, lookIn ) ? lookIn : A.about, kd, x, nx, gx, c, pS );
					const float seen = lamp::walkSeen( at.Pc, m.sss * ( 1.0f - pS ), cosS, cosG );
					const float3 from = leave( x, gx, c, offX );
					float3 ws;
					const float far = shadowToward( from, at.q, ws );
					float3 tr = f3( 1 );		// mrt-211 (v + 1: the camera's walk has a vertex more)
					if( seen > 0.0f && far > 0.0f && LAMP_REACHES( v + 1 ) ){
						float through = 1.0f;		// mrt-203, as above
						const float dist = length( at.q - x );
						LAMP_JOIN_LANES( at )
						LAMP_JOIN_BEER( beerTop( inside ), dist )
						LAMP_JOIN_COLOUR
						if( params.media.on ){
							at.gain *= mediaTr( params.media, x, c, dist, rng );
							through = lampTr( x, c, dist );
						}
						const float r = lamp::ratio( pixels, pA, pw, cosL, seen * Fx * through );
#ifdef MRT_LAMP_SPECTRAL
						lampAdd( at, mul( mul( beta, out0 ), laneSeen( eye, lane, seenPane, lanes ) ) * ( in * INV_PI * at.Pc * LAMP_PART( r ) ) );
#else
						lampAdd( at, LAMP_THROUGH_PANES( mul( beta, out0 ) * ( in * INV_PI * at.Pc * LAMP_PART( r ) ) ) );
#endif
					}
				}
				if( !params.lampAll.gloss ) return;
				// and on from there, evenly about the true face as from a matt surface
				matt += 2;
				v++;
				if( matt >= most + params.lampAll.spare ) return;
				const float u1 = rng.uniform(), u2 = rng.uniform();
				float lx, ly, lz;
				sssw::cosineHemisphere( u1, u2, lx, ly, lz );
				float3 e1, e2;
				frameAround( gx, e1, e2 );
				on.out = normalize( e1 * lx + e2 * ly + gx * lz );
				if( dot( on.out, nx ) <= 0.0f ) return;
				SurfLook lookIn;
				on.w = out0 * lampUnder( A, lampLookIn( m, e, x, nullptr, time, lookIn ) ? lookIn : A.about, kd, x, nx, gx, on.out, pS );
				on.soft = 1.0f;
				F = Fx * lampTilt( cosS, cosG );
				fogged = false;
				o = leave( x, gx, on.out, offX );
			}
#ifdef MRT_LAMP_SPECTRAL
			const float live = fminf_( 1.0f, max3( on.w ) * on.top );
#else
			const float live = fminf_( 1.0f, max3( on.w ) );
#endif
			if( !( live > 0.0f ) || rng.uniform() >= live ) return;
			beta = mul( beta, on.w ) * ( on.soft / live );
			d = on.out;
			continue;
		}
		if( !( bits & LAMP_MATT ) || ++matt >= most + params.lampAll.spare ) return;
		if( straight ) sX = lamp::sampledRatio( xPl, A.even ? si : -dot( B, d ), 1.0f );
#ifdef MRT_LAMP_SPECTRAL
		const float by[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
		const float3 kdOn = fl ? f3( laneDyeOn( *fl, lam, lane, lanes, every, rhoL, left, fuzzRGB, R, glow, by, rng ) ) : kd;
		const float brings = max3( kdOn ) * ( fl ? 1.0f : laneTop( lane, rhoL, every, kd.x ) );
#else
		const float3 kdOn = kd;
		const float brings = max3( kdOn );
#endif
		const float live = fminf_( 1.0f, params.mattLives ? brings / ( 1.0f - pMirror ) : brings );		// mrt-206 (lamp_paths.cc)
		if( rng.uniform() >= live ) return;
		const float u = rng.uniform(), q = 2.0f * PI * rng.uniform(), s = sqrtf( u );
		float3 e1, e2;
		frameAround( G, e1, e2 );
		d = normalize( e1 * ( s * cosf( q ) ) + e2 * ( s * sinf( q ) ) + G * sqrtf( 1.0f - u ) );
		if( !lampNormalFrom( A, d, B, Nc ) ) return;
#ifdef MRT_LAMP_SPECTRAL
		if( !fl ) for( int k = 0; k < every; k++ ) lane[k] *= rhoL[k] / kd.x;		// (kd.x > 0: aD is; their mean stays in beta)
#endif
		beta = mul( beta, kdOn ) * ( ( A.even ? si : -dot( B, A.d ) ) / ( gi * live * ( 1.0f - pMirror ) ) );
		if( !A.even ) beta = beta * lampSoftened( A, Nc );
#ifdef MRT_SECOND
		onX2 = params.merge.second > 0.0f && !bare && !( sX > 0.0f );  behind = 0.0f;
#endif
		F = Fx;
		past = 0;
		fogged = false;
		o = leave( p, face, d, sh.off );
	}
#endif
}
