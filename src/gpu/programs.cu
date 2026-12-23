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
#include "shared/sampling.h"
#include "shared/pixel_plan.h"
#include "shared/types.h"
#include "shared/bsdf.h"
#include "shared/lights.h"
#include "shared/hair.h"
#include "shared/sss.h"
#include "shared/sss_walk.h"
#include "shared/glass.h"
#include "shared/glass_split.h"
#include "shared/texture.h"
#include "shared/photon.h"
#include "shared/spectral_gpu.h"
#include "shared/volume_gpu.h"

using namespace mrt;

extern "C" { __constant__ LaunchParams params; }

// mrt-197 (src/blocks.h): the camera's samples of a pixel where they differ by block. blockShare: over the picture's
//  passes, the factor on the pixel's density in every weight against lamp paths (blocks::Table::share), on both sides.
//  imageN: n in the density of a lamp seen through glass alone (blocks::Table::count; mesh_join.cuh)
#ifdef MRT_LAMP_ALL
#define BLOCKS_ON ( params.blocks.n != nullptr )
static __forceinline__ __device__ int blockCount( unsigned long long pixel ){
	return params.blocks.n[mrt::blocks::blockOf( (int)( pixel % params.cam.numX ), (int)( pixel / params.cam.numX ), params.blocks.cols )];
}
static __forceinline__ __device__ float blockShare( unsigned long long pixel ){
	return BLOCKS_ON ? (float)blockCount( pixel ) / (float)params.blocks.passes : 1.0f;
}
static __forceinline__ __device__ float imageN( int pixel ){
	return !BLOCKS_ON ? params.lampSeen.n : params.blocks.weighAs > 0.0f ? params.blocks.weighAs : (float)blockCount( (unsigned long long)pixel );
}
#else
#define BLOCKS_ON false
#define imageN( pixel ) params.lampSeen.n
#endif
// the lamp path's side, joined at film point (fx, fy). Every MRT_LAMP_ALL program has MRT_LAMP_LENS too (Makefile), so
//  there the joins land through a LensJoin `at`: with blocks on the host has no lens and no turn (gpu_host.cc), so
//  `at` holds one film point, its fx[0], fy[0]. LAMP_BLOCK_XY: joinBall's own fx, fy
#ifdef MRT_LAMP_ALL
#define LAMP_BLOCK_XY * blockShare( (unsigned long long)(unsigned)fy * params.cam.numX + (unsigned)fx )
#ifdef MRT_LAMP_LENS
#define LAMP_BLOCK * blockShare( (unsigned long long)(unsigned)at.fy[0] * params.cam.numX + (unsigned)at.fx[0] )
#else
#define LAMP_BLOCK LAMP_BLOCK_XY
#endif
#else
#define LAMP_BLOCK_XY
#define LAMP_BLOCK
#endif
// the programs that hold the code of several switches: LaunchParams::lampAll says which are on
#if defined( MRT_LAMP_ALL ) || defined( MRT_LAMP_LENS )
#define MRT_RUN_SWITCHES 1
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
//  (t, prim, u). INF: o is in no strand (or only in the one it leaves)
static __forceinline__ __device__ float insideStrand( float3 o, float3 d, int skip, unsigned& prim, float& u, float time ){
	unsigned q0 = __float_as_uint( INF ), q1 = (unsigned)skip, q2 = 0, q3 = 0, q4 = 0;
	optixTrace( params.handle, o, d, 0.0f, 1e-20f, time, OptixVisibilityMask( 2 ),
		OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, q0, q1, q2, q3, q4 );
	prim = q3;  u = __uint_as_float( q4 );
	return __uint_as_float( q0 );
}

static __forceinline__ __device__ Hit traceMask( float3 o, float3 d, float tmin, float tmax, int skip, unsigned mask, float time ){
	unsigned p0 = 0, p1 = (unsigned)skip, p2 = HIT_MISS, p3 = 0, p4 = 0;
	optixTrace( params.handle, o, d, tmin, tmax, time, OptixVisibilityMask( mask ),
		OPTIX_RAY_FLAG_NONE, 0, 1, 0, p0, p1, p2, p3, p4 );
	Hit h;
	h.time = time;
	h.t = __uint_as_float( p0 );  h.prim = p1;  h.kind = p2;
	h.b1 = __uint_as_float( p3 );  h.b2 = __uint_as_float( p4 );
	return h;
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

static __device__ bool ownFacesHit( int A, float3 o, float3 d, float tmin, float tmax, float time, float& tHit ){
	Hit h;
	const bool any = ownFaceNearest( A, o, d, tmin, tmax, time, h );
	tHit = any ? h.t : INF;
	return any;
}

// accel.cc's beforeObject query, as far as traceClosest needs it: the nearest hit in
//  [tmin, tlim] on an object listed before A (walking the hits one by one); INF if none
static __device__ float hitBefore( int A, float3 o, float3 d, float tmin, float tlim, float time ){
	float from = tmin;
	for( int k = 0; k < 64 && from <= tlim; k++ ){
		const Hit e = traceMask( o, d, from, tlim, -1, 1, time );
		if( e.kind == HIT_MISS ) return INF;
		if( hitObject( e ) < A ) return e.t;
		from = pastHit( e.t );
	}
	return INF;
}

// accel.h's closest(): the nearest hit, or an edge shell (mask 4) in front of it, as
//  PrimAccel::closest() reproduces the CPU's brute loop: the shells in front of the nearest
//  hit, nearest first, the nearest hit's own shell never counting; polygon A's shell
//  counts if A's own faces are not hit nearer than the nearest hit of the objects listed
//  before A (bA), and the shell is nearer than bA; else A is excluded and the next shell
//  is tried (at most 8 owners, as PrimFilter::MAX_EXCLUDE)
static __forceinline__ __device__ Hit traceClosest( float3 o, float3 d, float tmin, float tmax, int skip = -1, float time = 0.0f ){
	Hit h = traceMask( o, d, tmin, tmax, skip, 1, time );
	if( params.curveInside ){
		unsigned prim;
		float u;
		const float te = insideStrand( o, d, skip, prim, u, time );
		if( te > tmin && te < tmax && ( h.kind == HIT_MISS || te < h.t ) ){
			h.t = te;  h.prim = prim;  h.kind = HIT_CURVE;  h.b1 = u;  h.b2 = 0.0f;
		}
	}
	if( params.hasShells ){
		const float tm = h.kind == HIT_MISS ? tmax : h.t;
		int excl[8];
		int nEx = 0;
		if( h.kind != HIT_MISS ) excl[nEx++] = hitObject( h );
		float from = tmin;
		for( int it = 0; it < 64 && nEx < 8; it++ ){
			const Hit s = traceMask( o, d, from, tm, -1, 4, time );
			if( s.kind != HIT_TRIANGLE ) break;
			const int A = params.materials[params.triangles[s.prim].surface].w.shellOwner;
			bool excluded = false;
			for( int i = 0; i < nEx; i++ ) excluded |= excl[i] == A;
			if( !excluded ){
				bool counts = true;
				float at;
				if( ownFacesHit( A, o, d, tmin, tmax, time, at ) ){
					const float bA = hitBefore( A, o, d, tmin, fmaxf( at, s.t ) * ( 1.0f + 1e-6f ), time );
					counts = !( at < bA ) && s.t < bA;
				}
				if( counts ){ h = s;  break; }
				excl[nEx++] = A;
			}
			from = pastHit( s.t );
		}
	}
	return h;
}

// mrt-193, the card kept full (OptiX's shader execution reordering). All the shading is in the
//  ray generation programs, so a card's threads that run together are each at another kind of
//  surface and most wait for the others' code. Between finding a path's next surface and
//  running its closest-hit program the card can put the threads in order (optixReorder: the
//  RTX 40 cards and later; older ones do nothing there), by the hit and by this hint: what
//  tracePath will do at the surface found. REORDER_BITS bits, the most significant first:
//    bit 6      a hit (0: a miss: the background, and the path ends)
//    bits 5-3   a hit: the branch its material takes there (WAY_...)
//    bit 2      a hit: the surface has a texture (surfaceAlbedo)
//    bits 1-0   the path's depth, 3 for all deeper (a lamp path: its vertex)
//  Read from the outgoing hit object, after optixTraverse and before optixInvoke: the
//  primitive as primIndex() numbers it, its kind as __closesthit__whitted tells it. Only on
//  mask 1 (the scene), where a custom primitive is a sphere; a strand is hair without a look.
//  A hint and no more: traceClosestSorted may still find a strand or an edge shell in front,
//  and nothing but the threads' order comes of it. Few bits: they are taken from those the
//  hit itself is sorted by (optix_device.h, optixReorder).
//  Not inlined: one copy a program, and none of it in tracePath
static __forceinline__ __device__ bool hasTexture( const GpuMaterial& m );		// (below)
enum { WAY_WHITTED, WAY_SHEET, WAY_GLASS, WAY_HAIR, WAY_METAL, WAY_LAYERED, WAY_WALK, WAY_MATT, REORDER_BITS = 7 };
static __device__ __noinline__ unsigned reorderHint( int depth ){
	const unsigned deep = depth < 3 ? (unsigned)depth : 3u;
	if( !optixHitObjectIsHit() ) return deep;
	const OptixPrimitiveType pt = optixGetPrimitiveType( optixHitObjectGetHitKind() );
	if( pt != OPTIX_PRIMITIVE_TYPE_TRIANGLE && pt != OPTIX_PRIMITIVE_TYPE_CUSTOM )
		return 1u << 6 | (unsigned)WAY_HAIR << 3 | deep;
	const unsigned prim = optixHitObjectGetPrimitiveIndex() + (unsigned)params.instBase[optixHitObjectGetInstanceId()];
	const GpuMaterial& m = params.materials[pt == OPTIX_PRIMITIVE_TYPE_TRIANGLE ? params.triangles[prim].surface : params.spheres[prim].surface];
	const unsigned way = m.w.pathWhitted ? WAY_WHITTED : m.kind == MAT_SHEET ? WAY_SHEET : m.glass.on ? WAY_GLASS
		: m.kind == MAT_METAL ? WAY_METAL : m.kind == MAT_LAYERED ? WAY_LAYERED
		: m.sss > 0.0f && m.sssWalk ? WAY_WALK : WAY_MATT;
	return 1u << 6 | way << 3 | ( hasTexture( m ) ? 4u : 0u ) | deep;
}

// traceMask on mask 1, for the ray to a path's next surface alone (tracePath's and
//  __raygen__lamps' loops): the same ray, the same payloads through any-hit and closest-hit or
//  miss, the same Hit bit for bit; between the two the threads may be put in order.
//  params.lamp.reorder 0 (MRT_REORDER=0): they are not, all else the same, to time it.
//  optixReorder is for ray generation programs only (optix_device.h: "Available in RG"): never
//  from a callable's code (mesh_join.cuh, mnee.cuh, __continuation_callable__direct), and
//  not for shadow rays or one-off rays, which have no shading of their own to sort by
static __forceinline__ __device__ Hit traceSorted( float3 o, float3 d, float tmin, float tmax, int skip, float time, int depth ){
	unsigned p0 = 0, p1 = (unsigned)skip, p2 = HIT_MISS, p3 = 0, p4 = 0;
	optixTraverse( params.handle, o, d, tmin, tmax, time, OptixVisibilityMask( 1 ),
		OPTIX_RAY_FLAG_NONE, 0, 1, 0, p0, p1, p2, p3, p4 );
	if( params.lamp.reorder ) optixReorder( reorderHint( depth ), REORDER_BITS );
	optixInvoke( p0, p1, p2, p3, p4 );
	Hit h;
	h.time = time;
	h.t = __uint_as_float( p0 );  h.prim = p1;  h.kind = p2;
	h.b1 = __uint_as_float( p3 );  h.b2 = __uint_as_float( p4 );
	return h;
}

// traceClosest with its first ray by traceSorted, and the rest as it is there, line for line
//  (what is changed there is to be changed here)
static __forceinline__ __device__ Hit traceClosestSorted( float3 o, float3 d, float tmin, float tmax, int skip, float time, int depth ){
	Hit h = traceSorted( o, d, tmin, tmax, skip, time, depth );
	if( params.curveInside ){
		unsigned prim;
		float u;
		const float te = insideStrand( o, d, skip, prim, u, time );
		if( te > tmin && te < tmax && ( h.kind == HIT_MISS || te < h.t ) ){
			h.t = te;  h.prim = prim;  h.kind = HIT_CURVE;  h.b1 = u;  h.b2 = 0.0f;
		}
	}
	if( params.hasShells ){
		const float tm = h.kind == HIT_MISS ? tmax : h.t;
		int excl[8];
		int nEx = 0;
		if( h.kind != HIT_MISS ) excl[nEx++] = hitObject( h );
		float from = tmin;
		for( int it = 0; it < 64 && nEx < 8; it++ ){
			const Hit s = traceMask( o, d, from, tm, -1, 4, time );
			if( s.kind != HIT_TRIANGLE ) break;
			const int A = params.materials[params.triangles[s.prim].surface].w.shellOwner;
			bool excluded = false;
			for( int i = 0; i < nEx; i++ ) excluded |= excl[i] == A;
			if( !excluded ){
				bool counts = true;
				float at;
				if( ownFacesHit( A, o, d, tmin, tmax, time, at ) ){
					const float bA = hitBefore( A, o, d, tmin, fmaxf( at, s.t ) * ( 1.0f + 1e-6f ), time );
					counts = !( at < bA ) && s.t < bA;
				}
				if( counts ){ h = s;  break; }
				excl[nEx++] = A;
			}
			from = pastHit( s.t );
		}
	}
	return h;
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
static __forceinline__ __device__ bool visible( float3 o, float3 d, float tmax, int skip, float3& tr, float time = 0.0f ){
	unsigned occluded = 1, sk = (unsigned)skip;
	unsigned t0 = __float_as_uint( tr.x ), t1 = __float_as_uint( tr.y ), t2 = __float_as_uint( tr.z );
	// mask 1 | 4: the scene and the edge shells (accel.h: occluded() sees shells)
	optixTrace( params.handle, o, d, 0.0f, tmax, time, OptixVisibilityMask( 5 ),
		OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
		0, 1, 1, occluded, sk, t0, t1, t2 );
	tr = f3( __uint_as_float( t0 ), __uint_as_float( t1 ), __uint_as_float( t2 ) );
	if( occluded == 0 && params.curveInside ){
		unsigned prim;
		float u;
		if( insideStrand( o, d, skip, prim, u, time ) < tmax ) occluded = 1;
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

// the inside query (insideStrand): o + t d starts inside this segment's tube (and the
//  self-hit rule doesn't skip it): march out to its wall, keep the nearest in the payload.
//  Steps of the depth inside (the wall is at least that far), at least 2% of the
//  radius, then bisection; a ray along the strand's axis that's still inside after 64
//  steps is let go
extern "C" __global__ void __intersection__curveInside(){
	const int prim = (int)optixGetPrimitiveIndex();
	const int skip = (int)optixGetPayload_1();
	if( skip >= 0 && abs( prim - skip ) <= 1 && params.curveSegs[prim].strand == params.curveSegs[skip].strand )
		return;
	const float3 o = optixGetWorldRayOrigin(), dRaw = optixGetWorldRayDirection();
	const float dl = length( dRaw );
	if( !( dl > 0.0f ) ) return;
	const float3 d = dRaw / dl;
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

// the side of the true surface a ray toward w leaves from
static __forceinline__ __device__ float3 leave( float3 p, float3 gn, float3 w ){
	return offsetRay( p, dot( gn, w ) >= 0.0f ? gn : -gn );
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
		return T.surface;
	}
	const GpuSphere& S = params.spheres[h.prim];
	gn = n = normalize( p - S.center );
	return S.surface;
}

// surface_t::objectPoint (at t = 0)
static __forceinline__ __device__ float3 objectPoint( const GpuMaterial& m, float3 p ){
	return m.objO + m.objX * p.x + m.objY * p.y + m.objZ * p.z;
}
// path.cc filmAt: the film at p, light arriving in index n1, over a base n3 + i k3
static __forceinline__ __device__ thinfilm::Film filmAt( const GpuMaterial& m, float3 p, float n1, float3 n3, float3 k3 ){
	thinfilm::Film f;
	f.n1 = n1;  f.nf = m.filmIor;  f.n3 = n3;  f.k3 = k3;
	f.d = m.filmNoiseAmount > 0.0f
		? thinfilm::thicknessAt( params.perm, objectPoint( m, p ), m.filmD, m.filmNoiseScale, m.filmNoiseAmount )
		: m.filmD;
	return f;
}
// Scene::shellReflectance: a thin-walled sheet's reflectance at cos theta (it lets 1 - R through)
static __forceinline__ __device__ float3 shellReflectance( const GpuMaterial& m, float3 p, float cosI ){
	if( m.film )		// the sheet is the film: air | film | air
		return filmAt( m, p, 1.0f, f3( 1 ), f3( 0 ) ).R( cosI );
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

// a shadow ray meets a triangle or sphere (scenes with thin-walled sheets only; the
//  geometry is built without any-hit otherwise): a sheet lets 1 - R through and the
//  ray goes on; anything else blocks it. Camera and bounce rays: accepted as ever
static __forceinline__ __device__ void shadowAnyHit( int surf, float3 n ){
	if( !( optixGetRayFlags() & OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT ) ) return;
	const GpuMaterial& m = params.materials[surf];
	if( m.kind != MAT_SHEET ) return;		// blocks: the trace ends, occluded
	const float3 d = optixGetWorldRayDirection();
	const float3 p = optixGetWorldRayOrigin() + d * optixGetRayTmax();
	const float3 R = shellReflectance( m, p, fabsf( dot( d, n ) ) );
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
		shadowAnyHit( T.surface, gn );
		return;
	}
#endif
	shadowAnyHit( T.surface, T.n );
}
extern "C" __global__ void __anyhit__sphere(){
	const GpuSphere& S = params.spheres[primIndex()];
	const float3 d = optixGetWorldRayDirection();
	const float3 p = optixGetWorldRayOrigin() + d * optixGetRayTmax();
	shadowAnyHit( S.surface, normalize( p - S.center ) );
}

////////// subsurface scattering (scene.cc: Scene::directIrradiance, calcSubsurface) //////////

// the direct light reaching p with normal n: each light's colour x n.l, one shadow
//  ray per light (an area light: a point in grid cell stratum % cells, or random).
//  As the CPU: no spot cone, no MIS, the plain light colour
static __forceinline__ __device__ float3 directIrradiance( float3 p, float3 n, int stratum, PixelSampler& ps ){
	float3 E = f3( 0 );
	for( int li = 0; li < params.numLights; li++ ){
		const GpuLight& Lt = params.lights[li];
		float3 l;
		float tMax = INF;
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
			if( lightIsArea( Lt ) || !params.whitted ) tMax = dist * ( 1.0f - 1e-4f );		// to the lamp (scene.cc)
			if( Lt.traced && !params.whitted ){		// path: falls off (scene.cc directIrradiance)
				if( !lightEmitsToward( Lt, p ) ) continue;
				scale = lightColorScale( Lt, p, l, dist );
			}
		}
		const float ndotl = dot( n, l );
		if( ndotl <= 0.0f ) continue;		// facing away: no shadow ray needed
		// tr starts at 0: shadowAnyHit then finds nothing gets through a thin-walled sheet,
		//  so sheets block here, as the CPU's occluded() (it has no shadowThrough)
		float3 tr = f3( 0 );
		// an area light: aimed at its point from the offset origin (shadowToward)
		const float3 o = offsetRay( p, n );
		float3 ws = l;
		if( tMax < INF && !( ( tMax = shadowToward( o, target, ws ) ) > 0.0f ) ) continue;
		if( !visible( o, ws, tMax, -1, tr, ps.time ) ) continue;
		E += Lt.color * ( ndotl * scale );		// scale 1: exact, the old sum's bits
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
//  traces its own triangles alone (mask 8); a moving polygon or a sphere traces the scene,
//  stepping past other surfaces and finding its own faces behind coincident ones (a brute
//  loop over its triangles, slow on a big mesh). False: absorbed
//  or lost. The walk's randoms come from the pixel's stream (ps.rng), as the CPU's
//  from randDouble
#ifdef MRT_LAMP_WAX
// mrt-173: programs.cu is compiled twice more with MRT_LAMP_WAX (Makefile), for a picture whose
//  lamp paths walk through wax: all other pictures run the code without it (gpu README).
//  sssWalk's ends, as the CPU's SssEnds: its first and last directions
struct SssEnds { float3 in, out; };
#endif
static __device__ bool sssWalk( const GpuMaterial& m, int surf, const Hit& entry, float3 po, float3 nOut,
		float3 albedo, PixelSampler& ps, float3& pi, float3& ni, float3& gi, float3& T
#ifdef MRT_LAMP_WAX
		, SssEnds* ends = nullptr
#endif
		){
	const float3 d = m.sssRadius;
	float sigT[3], alpha[3], Tc[3];
	for( int c = 0; c < 3; c++ )
		sssw::coefficients( comp( albedo, c ), comp( d, c ), sigT[c], alpha[c], Tc[c] );
	const float dMin = fminf_( d.x, fminf_( d.y, d.z ) );

	// in: cosine-weighted about -nOut, from just below po: the CPU's 1e-4 d past
	//  offsetRay's few ULPs on a triangle; on a sphere deep enough to be inside its
	//  band, as a probe's restart (sssStep's |x| term on a triangle would start the walk
	//  up to 3e-4 |x| deep: half a profile width far from the origin)
	const float3 in = -normalize( nOut );
	float3 a, b;
	frameAround( in, a, b );
	float x, y, z;
	{
		const float u = ps.rng.uniform(), v = ps.rng.uniform();
		sssw::cosineHemisphere( u, v, x, y, z );
	}
	float3 dir = normalize( a * x + b * y + in * z );
	float3 pos = entry.kind == HIT_SPHERE ? po + in * sssStep( entry, po, in, -in, dMin )
		: offsetRay( po + in * fmaxf_( 1e-6f, 1e-4f * dMin ), in );
#ifdef MRT_LAMP_WAX
	if( ends ) ends->in = dir;
#endif

	for( int i = 0; i < sssw::MAX_STEPS; i++ ){
		float w[3];
		const int ch = sssw::pickChannel( Tc, ps.rng.uniform(), w );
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
		if( m.sssInst ){
			// a still polygon: its triangles alone, under their mask-8 instance (gpu_host.cc),
			//  so other surfaces are never seen; another walk surface's faces (two SSS solids
			//  that overlap) are stepped past. Hit::prim is the scene's triangle index
			float tmin = 0.0f;
			for( int guard = 0; guard < 64 && tmin < t; guard++ ){
				const Hit hh = traceMask( pos, dir, tmin, t, -1, 8, ps.time );
				if( hh.kind == HIT_MISS ) break;
				if( hitSurface( hh ) != surf ){ tmin = pastHit( hh.t );  continue; }
				const float3 at = pos + dir * hh.t;
				float3 gn2, n2, t2;
				hitGeometry( hh, at, dir, gn2, n2, t2 );
				travelled = hh.t;
				pi = at;
				ni = normalize( n2 );
				gi = normalize( gn2 );
				out = true;
				break;
			}
			left = 0.0f;		// skips the scene-trace loop below
		}
		for( int guard = 0; guard < 32 && left > 0.0f; guard++ ){
			Hit hh = traceClosest( from, dir, 0.0f, left, -1, ps.time );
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
			if( hs == surf ){
				travelled += hh.t;
				pi = at;
				ni = normalize( n2 );
				gi = normalize( gn2 );
				out = true;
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
		PixelSampler& ps, bool strata, const Hit& entry, float3 dir ){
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
			if( !sssWalk( m, surf, entry, po, nOut, albedo, ps, pi, ni, gi, T ) ) continue;
			const float3 E = directIrradiance( pi, ni, st.lightOff >= 0 ? st.lightOff + st.s * N + k : -1, ps );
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
		float3 hitP[MAX_HITS], hitN[MAX_HITS];
		int nFound = 0;
		float3 from = base;
		float left = l;
		for( int guard = 0; guard < 4 * MAX_HITS && nFound < MAX_HITS && left > 0.0f; guard++ ){
			const Hit hh = traceClosest( from, vz, 0.0f, left, -1, ps.time );
			if( hh.kind == HIT_MISS ) break;
			const float3 at = from + vz * hh.t;
			float3 gn2, n2, t2;
			if( hitGeometry( hh, at, vz, gn2, n2, t2 ) == surf ){
				hitP[nFound] = at;
				hitN[nFound] = n2;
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

		const float3 E = directIrradiance( pi, ni, st.lightOff >= 0 ? st.lightOff + st.s * N + k : -1, ps );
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
	s.surf = params.triangles[h.prim].surface;
	s.th.p = s.p;  s.th.n = s.n;
	s.th.sphere = false;  s.th.center = f3( 0 );  s.th.radius = 0.0f;
	s.th.tri = params.triTex ? &params.triTex[h.prim] : nullptr;
	s.th.b1 = h.b1;  s.th.b2 = h.b2;
	s.th.T = &params.triangles[h.prim];
	s.th.moved = true;
	s.th.fc = f3( 0 );  s.th.fr = 0.0f;
	keyedFrame( h, dk, pk, s.th );
	s.th.fpValid = 0;
	return s;
}
#endif

static __forceinline__ __device__ Shade decodeHit( const Hit& h, float3 o, float3 d ){
#ifdef MRT_MESH_KEYS
	{
		const int dk = keyedOf( h );
		if( dk >= 0 ) return decodeKeyedHit( h, o, d, dk );
	}
#endif
	Shade s;
	s.p = o + d * h.t;
	s.th.sphere = false;  s.th.tri = nullptr;  s.th.b1 = h.b1;  s.th.b2 = h.b2;
	s.th.T = nullptr;  s.th.moved = false;  s.th.fpValid = 0;
	s.hairT = f3( 0 );
	if( h.kind == HIT_CURVE ){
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
	//  (time_xform keeps the t = 0 normal); textures and stipples read the point moved
	//  back to t = 0 (objectPoint)
	if( h.kind != HIT_CURVE && h.time > 0.0f ){
		const int mo = params.materials[s.surf].motion;
		if( mo >= 0 ){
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
			s.th.n = s.n;
			s.th.p = unmovePoint( M, s.p );
			s.th.moved = true;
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

#define PI_D 3.14159265358979323846
#include "whitted.cuh"		// group D: the Whitted integrator and NPR (ray type 1)

//////////// group C: the fog and volumes (path.cc) ////////////

// Scene::fogInScatter: at a point p in a medium, the ray having come along d, the
//  light of the lights, emitters and environment scattered toward -d (phase x Le x Tr),
//  before the albedo and the throughput. MIS with the phase-sampled bounce (last: none
//  follows, full weight).
//  mrt-102: nS secondary wavelengths lamX[j] too, outX[j] theirs (the lights' colours
//  differ by lane, all else is shared); the return is lambda's
static __device__ float3 fogInScatter( float3 p, float3 d, float g, int depth, bool last, float lambda, PixelSampler& ps,
		int nS = 0, const float* lamX = nullptr, float3* outX = nullptr ){
	float3 direct = f3( 0 );
	for( int j = 0; j < nS; j++ ) outX[j] = f3( 0 );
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
			// point and directional lights: no falloff (irradiance pi C), as on surfaces
			float3 wi = Lt.directional ? Lt.direction : Lt.position - p;
			float dist = length( wi );
			if( dist <= 1e-10f ) continue;
			wi = wi / dist;
			if( Lt.directional ) dist = INF;
			float3 tr = f3( 1 );
			if( !visible( p, wi, Lt.directional ? INF : dist * ( 1.0f - 1e-4f ), -1, tr, ps.time ) ) continue;
			const float mt = mediaTr( params.media, p, wi, dist, ps.rng );		// once for all lanes
			direct += mul( C, tr ) * ( PI * phaseHG( dot( d, wi ), g ) * mt );
			for( int j = 0; j < nS; j++ ) outX[j] += mul( CX[j], tr ) * ( PI * phaseHG( dot( d, wi ), g ) * mt );
			continue;
		}
		// area light: one point, MIS with the phase function
		if( !lightEmitsToward( Lt, p ) ) continue;
		if( Lt.traced && !params.lightSampling ) continue;	// brute force
		float u, v;
		ps.sample2D( depth, PSLOT_LIGHT + li, u, v );
		const float3 y = lightPointAt( Lt, p, u, v );
		float3 wi = y - p;
		const float dist = length( wi );
		if( dist <= 1e-10f ) continue;
		wi = wi / dist;
		if( Lt.spot ){		// from the point it leaves (t-f04f26)
			const float sp = lightSpotToward( Lt, p - y );
			if( sp <= 0.0f ) continue;
			C = C * sp;
			for( int j = 0; j < nS; j++ ) CX[j] = CX[j] * sp;
		}
		const float pl = lightPdfToward( Lt, p, wi, dist );
		if( pl <= 0.0f ) continue;
		float3 tr = f3( 1 );
		if( !visible( p, wi, dist * ( 1.0f - 1e-4f ), -1, tr, ps.time ) ) continue;
		const float3 Le = mul( C, tr ) * ( PI / lightSolidAngle( Lt, p ) );
		const float f = phaseHG( dot( d, wi ), g );
		const float w = last ? 1.0f : pl / ( pl + f );
		const float mt = mediaTr( params.media, p, wi, dist, ps.rng );
		direct += Le * ( f * mt * w / pl );
		for( int j = 0; j < nS; j++ ) outX[j] += mul( CX[j], tr ) * ( PI / lightSolidAngle( Lt, p ) ) * ( f * mt * w / pl );
	}
	// one point on the emissive surfaces
	if( params.numEmitters > 0 ){
		float u0, u1, u2, unused;
		ps.sample2D( depth, PSLOT_EMIT_A, u1, u2 );
		ps.sample2D( depth, PSLOT_EMIT_B, u0, unused );
		float3 y, ny;
		float pA;
		const float3 E = sampleEmitter( params, u0, u1, u2, y, ny, pA );
		float3 wi = y - p;
		const float dist = length( wi );
		if( dist > 1e-10f ){
			wi = wi / dist;
			const float cosY = -dot( ny, wi );		// one-sided: p must be in front
			float3 tr = f3( 1 );
			if( cosY > 1e-6f && visible( p, wi, dist * ( 1.0f - 1e-4f ), -1, tr, ps.time ) ){
				const float pe = pA * dist * dist / cosY;
				const float f = phaseHG( dot( d, wi ), g );
				const float w = last ? 1.0f : pe / ( pe + f );
				const float mt = mediaTr( params.media, p, wi, dist, ps.rng );
				direct += mul( E, tr ) * ( f * mt * w / pe );
				for( int j = 0; j < nS; j++ ) outX[j] += mul( E, tr ) * ( f * mt * w / pe );		// lambda-free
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
			const float w = last ? 1.0f : pe / ( pe + f );
			const float mt = mediaTr( params.media, p, wi, INF, ps.rng );
			direct += mul( Le, tr ) * ( f * mt * w / pe );
			for( int j = 0; j < nS; j++ ) outX[j] += mul( Le, tr ) * ( f * mt * w / pe );		// lambda-free
		}
	}
	return direct;
}

// the light a shadow ray from p toward wi keeps through the media (1 with none)
static __forceinline__ __device__ float shadowMedia( float3 p, float3 wi, float dist, PixelSampler& ps ){
	return params.media.on ? mediaTr( params.media, p, wi, dist, ps.rng ) : 1.0f;
}

// mrt-92 (path.cc camDirect, camDirectPdf): the glare raygens' camDirect. c: the lamp
//  the camera ray sees directly; pdf: the glare NEE's density for it, per steradian
//  from the ray's origin; pdfOn: camDirectPdf asked for (a traced light's c only then)
struct GlareDirect { float3 c; float pdf; int pdfOn; };
template<bool GLARE> struct DirectOf { typedef float3 T; };
template<> struct DirectOf<true> { typedef GlareDirect T; };
template<class D> struct IsGlareDirect { static constexpr bool v = false; };
template<> struct IsGlareDirect<GlareDirect> { static constexpr bool v = true; };
static __forceinline__ __device__ void setDirect( float3* p, float3 v ){ *p = v; }
static __forceinline__ __device__ void setDirect( GlareDirect* p, float3 v ){ p->c = v; }

#ifdef MRT_LAMP_LENS
// mrt-181 (Scene::lensLampShare): the camera ray's share of lamp i's light, met at y (unit normal ny) along w from o
static __device__ __noinline__ float lensLampShare( int i, float3 o, float3 w, float3 y, float3 ny ){
	const GpuLensLamps& T = params.lensLamps;
	const lamp::LensCam<float3, float>& C = params.lampCam;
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
	const float g = lenslamps::dirDensity( C, -dot( w, C.W ) );
	return 1.0f / ( 1.0f + lenslamps::ratio( T.perPixel, (float)C.w * C.h, l.p, pw, g ) );
}
#endif

// mrt-92 (path.cc Scene::glareSelEmit): the glare NEE's share for the emitters, the
//  traced lights the rest (the host sends glareNee only without fog or volumes)
static __forceinline__ __device__ float glareSelEmit( void ){
	const bool e = params.numEmitters > 0, t = params.numTraced > 0 && params.lightSampling;
	return e && t ? 0.5f : e ? 1.0f : 0.0f;
}
// mrt-92 (path.cc Scene::glareLamp): a point y on the lamps the camera sees directly,
//  its radiance toward o, and pdfW its density per steradian from o
static __device__ bool glareLamp( float3 o, float lambda, float u0, float u1, float u2, float3& y, float& pdfW, float3& Le ){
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
		return true;
	}
	// the traced lights uniformly, in the scene's order (Scene::tracedLights)
	const int nT = params.numTraced;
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
			return pdfW > 0.0f;
		}
	}
	if( h.kind == HIT_MISS || params.numEmitters <= 0 ) return false;
	const Shade sh = decodeHit( h, o, w );
	const GpuMaterial& m = params.materials[sh.surf];
	if( !m.emits || !m.starSampled ) return false;
	const float cosY = -dot( sh.n, w );		// the emitter's front, as glareLamp tests it
	if( !( cosY > 0.0f ) ) return false;
	Le = m.emission;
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
	if( glareLamp( o, lambda, e0, e1, e2, y, pNee, Le ) && pNee > 0.0f ){
		float3 wi = y - o;
		const float dist = length( wi );
		wi = wi / dist;
		const float g = optics::glarePdf<float>( G, optics::glareHav<float>( w0v, V( wi ) ) );
		// nothing in between (Scene::occluded), as starNee tests it
		if( g > 0.0f && traceClosest( o, wi, 0.0f, dist * ( 1.0f - 1e-4f ), -1, ps.time ).kind == HIT_MISS
				&& !( params.numTraced > 0 && tracedLightBlocks( o, wi, dist * ( 1.0f - 1e-4f ) ) ) )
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
#include "mnee.cuh"		// mrt-100: traced caustics (__continuation_callable__mnee)
#ifdef MRT_MESH_JOIN
#include "mesh_join.cuh"	// mrt-174: lamp paths joined through glass (__continuation_callable__join)
#ifdef MRT_LAMP_ALL
#include "aim.cuh"		// mrt-179
#include "shared/merge_grid.h"	// mrt-193: lamp paths merged with the camera's (merge_here.cuh, mergeKeep)
#endif
#endif
#ifdef MRT_LAMP_ALL		// (tracePath's roulette)
// (path.cc ends: a path aimed goes on)
#define AIM_ENDS( q ) ( aimed ? split::least<float>( depth ) : ( q ) )
#define AIM_SHARE * ( fanned ? (float)AIM_RAYS : 1.0f )
#else
#define AIM_ENDS( q ) ( q )
#define AIM_SHARE
#endif

// mrt-116 (t-1689ac): a surface vertex's direct light, every lane's: the lights, one point
//  on the emitters and one direction on the environment, MIS with the bounce. Moved out of
//  tracePath into a continuation callable (SBT callable 1), as mnee was (mrt-100): inlined,
//  this block with its (1 + nS) evalF per light sample held the uncached OptiX JIT at ~1.75x
//  the pre-lanes one (825-842 s vs 473 s). The code is tracePath's as it was, the same
//  arithmetic in the same order (the same bits); the lanes share each sample with the hero,
//  so the two cannot be split.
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
static __device__ float3 glowToward( const GpuGlowRay& r, PixelSampler& ps ){
	const GpuMedia& M = params.media;
	float3 G = f3( 0 ), tr = f3( 1 ), o = r.o;
	int skip = r.skip;
	for( int k = 0; k < 32; k++ ){
		const Hit h = traceClosest( o, r.wi, 0.0f, INF, skip, ps.time );
		const float tHit = h.kind == HIT_MISS ? INF : h.t;
		float tl = tHit, t;
		for( int i = 0; i < params.numLights; i++ ){
			const GpuLight& Lt = params.lights[i];
			if( !Lt.traced && lightHitBy( Lt, r.p, r.wi, t ) && t < tl && lightEmitsToward( Lt, r.p ) ) tl = t;
		}
		bool front;
		if( params.numTraced > 0 && nearestTracedLight( params, o, r.wi, 0.0f, tl, t, front ) >= 0 ) tl = t;
		G += mul( tr, volumeGlow( M, o, r.wi, tl, false, ps.rng ) );
		if( h.kind == HIT_MISS || h.kind == HIT_CURVE || tl < tHit ) break;
		const Shade s = decodeHit( h, o, r.wi );
		const GpuMaterial& m = params.materials[s.surf];
		if( m.kind != MAT_SHEET ) break;
		tr = mul( tr, f3( 1 ) - shellReflectance( m, s.p, fabsf( dot( r.wi, s.n ) ) ) ) * mediaTr( M, o, r.wi, tHit, ps.rng );
		if( max3( tr ) <= 0.0f ) break;
		o = leave( s.p, s.gn, r.wi );
		skip = -1;
	}
	return G;
}
// path.cc sendGlow: r's light added to L, or mostly nothing where it can bring next to nothing
//  beside L
extern "C" __device__ void __continuation_callable__glow( const GpuGlowRay* r, PixelSampler* ps, float3* L ){
	const float q = glow::keep( r->est, mean3( *L ) );
	if( q < 1.0f && ps->rng.uniform() >= q ) return;
	const float pA = glowPdf( r->p, r->wi );
	if( pA > 0.0f ) addRadiance( *L, mul( r->f, glowToward( *r, *ps ) ) / ( q * ( pA + r->pdfB ) ), r->depth );
}
static __forceinline__ __device__ void sendGlow( const GpuGlowRay* r, PixelSampler& ps, float3& L ){
	float3 c = L;		// (L itself stays in registers)
	optixContinuationCall<void, const GpuGlowRay*, PixelSampler*, float3*>( 2, r, &ps, &c );
	L = c;
}
static __forceinline__ __device__ GpuGlowRay* glowRays(){
	const uint3 at = optixGetLaunchIndex();
	return params.media.glowRays + (size_t)GLOW_WAIT * ( (size_t)at.y * params.cam.numX + at.x );
}
// path.cc aimGlow: r waits, the num-th of its path, and the oldest goes where too many do; now: r goes at once
static __device__ __noinline__ float3 aimGlow( const GpuGlowRay& r, bool now, int& num, PixelSampler& ps, float3 L ){
	GpuGlowRay* const at = glowRays() + num % GLOW_WAIT;
	if( num >= GLOW_WAIT ) sendGlow( at, ps, L );
	*at = r;
	const float x[3] = { r.p.x, r.p.y, r.p.z };
	at->est = mean3( r.f ) * glow::reach( params.media.grids, params.media.numGrids, x );
	if( now ) sendGlow( at, ps, L );
	else num++;
	return L;
}
// the waiting ones, at the path's end
static __device__ __noinline__ float3 endGlow( int num, PixelSampler& ps, float3 L ){
	const GpuGlowRay* const all = glowRays();
	for( int i = max( 0, num - (int)GLOW_WAIT ); i < num; i++ ) sendGlow( all + i % GLOW_WAIT, ps, L );
	return L;
}

// has the last bounce a density to weigh a light it meets with? mrt-184: a rough mirror's too, where
//  it took light samples (MRT_GLOSS_LIGHTS, Bsdf::mirrorF); every other specular bounce has pdfPrev 0
#ifdef MRT_GLOSS_LIGHTS
#define MRT_WEIGHED ( !specular || pdfPrev > 0.0f )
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
#else
#define MRT_WEIGHED !specular
#endif
struct DirectIn {
	bool last;		// a bounce limit ends the path here: the light samples take full weight
	Bsdf* bs;			// tracePath's, built in place (lanesF swaps a lane's kd, f0 in and back)
	PixelSampler* ps;	// its stream: the light samples and the media's tracking draw from it
	const GpuFluor* fl;	// the dye, or null
	float3 p, gn, ns, ngs, kfl;
	float cosNgNs, dShare, lambda, lamS, flRatio;
	float src, srcX[3];		// mrt-185: the weight of lamS's draw (path.cc srcK)
	int depth, rdepth, skip, nS;
	bool x1;		// mrt-193: the path's first surface that is no sharp glass or mirror share: the light's shadow_samples (path.cc prevX1)
	bool relief, laneSurf;
	bool glowWhole;		// mrt-167 (path.cc): the bounce carries the whole albedo
	float lamX[3], lamSX[3], flRatioX[3];		// the secondaries' (nS of them)
	float3 kdX[3], f0X[3], kflX[3];
#ifdef MRT_LAMP_ALL
	float lampHere;		// mrt-180 (path.cc): the light samples share with lamp paths: lampQ here; 0: no
	float3 lampG;
	int lampSurf;		// whose lampSeen; -1: matt
	int aim;			// mrt-179: the bounce is aimed by this tree; -1: no
#endif
};
// glow*: mrt-167, a direction at the glowing gas, each lane's f cos and the bounce's density there (only with
//  GpuMedia::numGrids; glowPdfB < 0: none)
struct DirectOut { float3 direct, directX[3], glowWi, glowF, glowFX[3];  float glowPdfB; };
#ifdef MRT_LAMP_ALL
static __device__ __noinline__ float lampSeen( const GpuMaterial& m, const Bsdf& bs, float3 wi );
// LampTracer::pdfW: a lamp path's density of the unit direction w from y (cosL: at the lamp)
static __forceinline__ __device__ float lampPdfW( float3 y, float3 w, float cosL ){
	const float g = params.lampAll.aimShare;
	return lamp::startPdf( g, g > 0.0f ? lamp::aimPdf( params.lamp.targets, params.lamp.numTargets, y, w ) : 0.0f, cosL );
}
// LampTracer::paths
static __forceinline__ __device__ float lampPaths(){ return (float)params.lamp.cam.w * params.lamp.cam.h * params.lampAll.each; }
// lamp::tilt as __raygen__lamps cuts it
static __forceinline__ __device__ float lampTilt( float over, float under ){ return lamp::tilt( fabsf( over ), fabsf( under ), 1e-6f ); }
// seen or F times one more surface's tilts: 0 stays 0 (a lamp path stops there), but a product that only
//  leaves a float's range, through hundreds of surfaces, must not become it (mrt-179)
//  (nor may what is no number become one)
static __forceinline__ __device__ float lampTimes( float q, float t ){
	const float x = q * t;
	return q == 0.0f || t == 0.0f ? 0.0f : x < 1e-30f ? 1e-30f : x;
}
// mrt-180 (path.cc lampSampled): the weight of a light sample toward y (normal ny, density pl, dist away along
//  wi) on a lamp of density pA, the shadow ray from o along ws, ts long; w: its weight where no lamp path brings it
static __device__ __noinline__ float lampSampled( const DirectIn* in, float3 wi, float3 y, float3 ny, float dist, float pl, float pA, float w,
		float3 o, float3 ws, float ts ){
	const float ci = dot( in->ns, wi ), cosL = -dot( ny, wi );
	if( !( pA > 0.0f && ci > 0.0f && cosL > 0.0f && dot( wi, in->lampG ) > 0.0f ) ) return w;
	if( params.hasShells && !mneeVisible( o, ws, ts, in->ps->time ) ) return w;		// lamp paths end at a sheet
	for( int i = 0; i < params.numLights; i++ ){		// and at a `geometry off` light, as a bounce does
		float tl;
		const GpuLight& Lt = params.lights[i];
		if( !Lt.traced && lightHitBy( Lt, in->p, wi, tl ) && tl < dist && lightEmitsToward( Lt, in->p ) ) return w;
	}
	const float s = lamp::sampledRatio( pl, ci, in->lampSurf >= 0 ? lampSeen( params.materials[in->lampSurf], *in->bs, wi ) : 1.0f );
	return lamp::share( s, 1.0f + lamp::ratio( lampPaths(), pA, lampPdfW( y, -wi, cosL ), cosL, in->lampHere * lampTilt( ci, dot( wi, in->lampG ) ) ) );
}
#endif
extern "C" __device__ void __continuation_callable__direct( const DirectIn* in, DirectOut* out ){
	Bsdf& bs = *in->bs;
	PixelSampler& ps = *in->ps;
	const GpuSpectral& S = params.spectral;
	const GpuFluor* fl = in->fl;
	const float3 p = in->p, gn = in->gn, ns = in->ns, ngs = in->ngs;
	float3 kfl = in->kfl;
	const float cosNgNs = in->cosNgNs, lambda = in->lambda, lamS = in->lamS, flRatio = in->flRatio;
	const int depth = in->depth, rdepth = in->rdepth, skip = in->skip, nS = in->nS;
	const bool relief = in->relief, laneSurf = in->laneSurf;
	float dShare = in->dShare;
	const float* lamX = in->lamX;
	const float* lamSX = in->lamSX;
	const float* flRatioX = in->flRatioX;
	const float3* kdX = in->kdX;
	const float3* f0X = in->f0X;
	const float3* kflX = in->kflX;

	auto evalFl = [&]( float3 wi ) -> float3 {
		const float c = dot( ns, wi );
		if( c <= 0.0f ) return f3( 0 );
		float3 f = kfl * ( c * INV_PI );
		if( bs.ggxSpec ) f = f * bs.coupling( wi );
		return relief ? f * reliefTerminator( ngs, ns, cosNgNs, wi ) : f;
	};
	auto evalF = [&]( float3 wi ) -> float3 {
		const float3 f = bs.evalF( wi, dShare );
		return relief ? f * reliefTerminator( ngs, ns, cosNgNs, wi ) : f;
	};
	auto highlight = [&]( float3 wi ) -> float {
		if( relief && reliefTerminator( ngs, ns, cosNgNs, wi ) <= 0.0f ) return 0.0f;
		return bs.highlight( wi );
	};
#ifdef MRT_GLOSS_LIGHTS
	auto mirrorF = [&]( float3 wi, float& pm ) -> float {
		const float f = bs.mirrorF( wi, pm );
		return relief && f > 0.0f ? f * reliefTerminator( ngs, ns, cosNgNs, wi ) : f;
	};
#endif
	// mrt-102: the secondaries' f and the dye's ffl toward wi (lane j's kd, f0 and kfl in
	//  bs for the call, lane 0's put back; a lambda-free surface takes lane 0's f). True:
	//  none of them reflects anything (lane 0's skip test; h the highlight)
	auto lanesF = [&]( float3 wi, float3 fH, float h, float3* fX, float3* fflX ) -> bool {
		bool none = true;
		for( int j = 0; j < nS; j++ ){
			if( laneSurf ){
				const float3 kd0 = bs.kd, f00 = bs.f0, kfl0 = kfl;
				bs.kd = kdX[j];  bs.f0 = f0X[j];  kfl = kflX[j];
				fX[j] = evalF( wi );
				fflX[j] = fl ? evalFl( wi ) : f3( 0 );
				bs.kd = kd0;  bs.f0 = f00;  kfl = kfl0;
			}
			else{ fX[j] = fH;  fflX[j] = f3( 0 ); }
			if( sum3( fX[j] ) + h > 0.0f || sum3( fflX[j] ) > 0.0f ) none = false;
		}
		return none;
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
			const float3 ffl = fl ? evalFl( wi ) : f3( 0 );
			float3 fX[3], fflX[3];
			const bool offX = lanesF( wi, f, hl, fX, fflX );
			if( sum3( f ) + hl <= 0.0f && sum3( ffl ) <= 0.0f && offX ) continue;
			// to the lamp, not past it
			const float3 o = leave( p, gn, wi );
			float3 ws = wi;
			const float ts = Lt.directional ? INF : shadowToward( o, Lt.position, ws );
			float3 tr = f3( 1 );		// through thin-walled sheets
			if( !( ts > 0.0f ) || !shadowThrough( o, ws, ts, skip, tr, ps.time ) ) continue;
			// through the fog and volumes to the light (or the fog's side)
			const float mt = shadowMedia( p, wi, Lt.directional ? INF : len, ps );
			direct += mul( mul( f, C ) * PI + C * hl + mul( ffl, Cs ) * PI, tr )
				* mt;
			for( int j = 0; j < nS; j++ )
				directX[j] += mul( mul( fX[j], CX[j] ) * PI + CX[j] * hl + mul( fflX[j], CsX[j] ) * PI, tr ) * mt;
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
			const float3 ffl = fl ? evalFl( wi ) : f3( 0 );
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
			const float3 o = leave( p, gn, wi );
			float3 ws;
			const float ts = shadowToward( o, y, ws );
			if( !( ts > 0.0f ) || !shadowThrough( o, ws, ts, skip, tr, ps.time ) ) continue;
#ifdef MRT_LAMP_ALL
			float w = nL * pl / ( nL * pl + ( in->last ? 0.0f : aimMix( bs, in->aim, wi ) ) );
			if( in->lampHere > 0.0f )		// (nL is 1 past x1)
				w = lampSampled( in, wi, y, Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position ), dist, pl, params.lamp.lightPA[li], w, o, ws, ts );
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
				sumX[j] += mul( clj * spk, tr ) * mt;
			}
#ifdef MRT_GLOSS_LIGHTS
			if( fm > 0.0f ){
				const float3 k = mul( bs.R, tr ) * ( fm * nL / ( nL * pl + pm ) * spk * mt );
				sum += mul( k, Le );
				for( int j = 0; j < nS; j++ ) sumX[j] += mul( k, LeX[j] );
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
		const float3 E = sampleEmitter( params, u0, u1, u2, y, ny, pA, &which );
#else
		const float3 E = sampleEmitter( params, u0, u1, u2, y, ny, pA );
#endif
		float3 wi = y - p;
		const float dist = length( wi );
		if( dist > 1e-10f ){
			wi = wi / dist;
			const float cosY = -dot( ny, wi );		// one-sided: p must be in front
			float3 f = evalF( wi );
			if( fl ) f += evalFl( wi ) * flRatio;		// RGB emission at lamS
			float3 fX[3], fflX[3];
			lanesF( wi, f, 0.0f, fX, fflX );
			bool someX = false;
			for( int j = 0; j < nS; j++ ){
				if( fl ) fX[j] += fflX[j] * flRatioX[j];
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
				o = leave( p, gn, wi );
				ws = y - o;
				ds = length( ws );
				ws = ws / ds;
			}
			if( ds > 0.0f && shadowThrough( o, ws, ds * ( 1.0f - 1e-4f ), skip, tr, ps.time ) ){
				const float pe = pA * dist * dist / cosY;
#ifdef MRT_LAMP_ALL
				float w = pe / ( pe + ( in->last ? 0.0f : aimMix( bs, in->aim, wi ) ) );
				if( in->lampHere > 0.0f && params.emitters[which].star )
					w = lampSampled( in, wi, y, ny, dist, pe, pA * params.lamp.emitShare, w, o, ws, ds * ( 1.0f - 1e-4f ) );
#else
				const float w = pe / ( pe + ( in->last ? 0.0f : bs.pdf( wi ) ) );
#endif
				const float mt = shadowMedia( p, wi, dist, ps );
				direct += mul( mul( f, E ) * ( w / pe * mt ), tr );
				for( int j = 0; j < nS; j++ ) directX[j] += mul( mul( fX[j], E ) * ( w / pe * mt ), tr );
#ifdef MRT_GLOSS_LIGHTS
				if( fm > 0.0f ){
					const float3 c = mul( mul( bs.R, E ) * ( fm / ( pe + pm ) * mt ), tr );
					direct += c;
					for( int j = 0; j < nS; j++ ) directX[j] += c;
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
			if( ( sum3( f ) + hl > 0.0f || someX ) && shadowThrough( leave( p, gn, wi ), wi, INF, skip, tr, ps.time ) ){
#ifdef MRT_LAMP_ALL
				const float w = pe / ( pe + ( in->last ? 0.0f : aimMix( bs, in->aim, wi ) ) );
#else
				const float w = pe / ( pe + ( in->last ? 0.0f : bs.pdf( wi ) ) );
#endif
				const float mt = shadowMedia( p, wi, INF, ps );
				direct += mul( mul( f, Le ) * ( w / pe ) + Le * ( hl / ( PI * pe ) ), tr ) * mt;
				for( int j = 0; j < nS; j++ )
					directX[j] += mul( mul( fX[j], Le ) * ( w / pe ) + Le * ( hl / ( PI * pe ) ), tr ) * mt;
#ifdef MRT_GLOSS_LIGHTS
				if( fm > 0.0f ){
					const float3 c = mul( mul( bs.R, Le ) * ( fm / ( pe + pm ) * mt ), tr );
					direct += c;
					for( int j = 0; j < nS; j++ ) directX[j] += c;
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
		float3 f = evalF( wi );
		if( fl ) f += evalFl( wi ) * ( flRatio * dShare );		// the glow at lamS (evalFl leaves the share out)
		float3 fflX[3];
		lanesF( wi, f, 0.0f, out->glowFX, fflX );
		bool some = sum3( f ) > 0.0f;
		for( int j = 0; j < nS; j++ ){
			if( fl ) out->glowFX[j] += fflX[j] * ( flRatioX[j] * dShare );
			if( sum3( out->glowFX[j] ) > 0.0f ) some = true;
		}
		if( !some ) return;
		out->glowWi = wi;
		out->glowF = f;
#ifdef MRT_LAMP_ALL
		out->glowPdfB = in->last ? 0.0f : aimMix( bs, in->aim, wi );
#else
		out->glowPdfB = in->last ? 0.0f : bs.pdf( wi );
#endif
	}
}

// mrt-169: the density of a glossy vertex's bounce toward wi, over a matt one's cos / pi
//  (lamp::glossySeen): bs seen from the camera. A Phong surface's lobe pick is its own colour's,
//  not its texture's (path.cc lampPS), so tracePath and __raygen__lamps get the same weight
// mrt-194 (skin_lamp.h skin::lampPicks; part 6): skin's two picks as every weight takes them, from the
//  material's OWN colour: all: of the lobes and the fuzz against the diffuse or the walk; lobe: of a
//  lobe's own direction, all x ( 1 - the fuzz's pick ). bs: a `gen` one (init with params.lobeTables)
static __device__ __noinline__ void lampSkinPicks( const GpuMaterial& m, const Bsdf& bs, float& all, float& lobe ){
	const float3 base = toLinear( m.color );
	const float E = bs.specAlbedo( bs.woL.z );
	float shEs = 0.0f;
	if( m.skin && m.sheen > 0.0f ){		// the fuzz over the own colour (Bsdf::init has it over the albedo)
		const float lum = 0.3f * base.x + 0.6f * base.y + 0.1f * base.z;
		const float3 hue = lum > 0.0f ? base / lum : f3( 1 );
		float3 cs = f3( 1.0f - m.sheenTint ) + hue * m.sheenTint;
		cs = f3( fmaxf_( 0.0f, cs.x ), fmaxf_( 0.0f, cs.y ), fmaxf_( 0.0f, cs.z ) );
		shEs = m.sheen * fminf_( 1.0f, max3( cs ) ) * principled::sheenAlbedo( m, bs.woL.z );
	}
	const float shK = 1.0f - shEs, wF = shEs, wS = shK * mean3( bs.kS ) * E,
		wD = shK * mean3( mul( base, f3( 1 ) - bs.R ) ) * ( 1.0f - bs.ksG * E );
	all = wD <= 0.0f ? 1.0f : clampf( ( wS + wF ) / ( wS + wF + wD ), 0.15f, 0.85f );
	const float pSh = wF > 0.0f ? clampf( wF / ( wF + wS ), 0.1f, 0.9f ) : 0.0f;
	lobe = all * ( 1.0f - pSh );
}

static __device__ __noinline__ float lampSeen( const GpuMaterial& m, const Bsdf& bs, float3 wi ){
	const float c = dot( bs.ns, wi );
	if( bs.kind != MAT_PHONG ) return lamp::glossySeen( 1.0f, 1.0f, c, bs.pdf( wi ) );
	if( !bs.ggxSpec ) return lamp::glossySeen( 1.0f, 0.0f, c, 0.0f );
	if( bs.gen ){		// mrt-194: skin's two lobes and its fuzz (path.cc lampLobe, lampPick)
		float all, lobe;
		lampSkinPicks( m, bs, all, lobe );
		return lamp::glossySeen( 1.0f, lobe, c, bs.lobePdf( bs.toLocal( wi ) ) );
	}
	const float pS = lamp::specPick( mean3( bs.kS ) * bs.specAlbedo( bs.woL.z ),
		mean3( mul( toLinear( m.color ), f3( 1 ) - bs.R ) ) * ( 1.0f - bs.Eo ) );
	return lamp::glossySeen( 1.0f, pS, c, ggx::pdfVNDF( bs.woL, bs.toLocal( wi ), bs.sA, bs.sA ) );
}

// Scene::lampPath's glossyF and Scene::lampLayered: f cos of a surface the camera sees along c,
//  lit from wi, as tracePath's evalF (a random walk's share left out: that light is the path
//  tracer's); dens: lampSeen. albedo: decoded, as the camera sees it
static __device__ __noinline__ float3 lampGlossyF( const GpuMaterial& m, float3 albedo, float3 p, float3 ns,
		float3 c, float3 wi, float& dens ){
	Bsdf bs;
	bs.init( m, albedo, toLinear( m.f0 ), p, ns, c, nullptr, params.glossCone != 0, false, params.shadingPhong != 0, params.lobeTables );		// (the tables: skin's lobes, mrt-194)
#ifdef MRT_GLOSS_LIGHTS
	bs.setMirrorLights( false );
#endif
	dens = lampSeen( m, bs, wi );
	return bs.evalF( wi, m.kind == MAT_PHONG && m.sss > 0.0f ? 1.0f - m.sss : 1.0f );
}

#ifdef MRT_LAMP_WAX
// lampSeen's pS (written twice: sharing it would change the code of pictures without wax)
static __forceinline__ __device__ float lampPick( const GpuMaterial& m, const Bsdf& bs ){
	if( !bs.ggxSpec ) return 0.0f;
	if( bs.gen ){		// mrt-194: of all that is not the diffuse or the walk (path.cc lampPW)
		float all, lobe;
		lampSkinPicks( m, bs, all, lobe );
		return all;
	}
	return lamp::specPick( mean3( bs.kS ) * bs.specAlbedo( bs.woL.z ),
		mean3( mul( toLinear( m.color ), f3( 1 ) - bs.R ) ) * ( 1.0f - bs.Eo ) );
}
// lamp_paths.cc lampCoat: the highlight's albedo toward the camera along c, and its pick there
static __device__ __noinline__ float lampCoat( const GpuMaterial& m, float3 albedo, float3 p, float3 ns, float3 c, float& pS ){
	Bsdf bs;
	bs.init( m, albedo, toLinear( m.f0 ), p, ns, c, nullptr, params.glossCone != 0, false, params.shadingPhong != 0, params.lobeTables );
#ifdef MRT_GLOSS_LIGHTS
	bs.setMirrorLights( false );
#endif
	pS = lampPick( m, bs );
	// mrt-194 (skin_lamp.h lampOver): under skin the walk loses the fuzz's share too, tracePath's ( 1 - Eo ) shK
	return !bs.ggxSpec ? 0.0f : bs.gen ? 1.0f - ( 1.0f - bs.Eo ) * bs.shK : bs.Eo;
}
#endif
// mrt-170 (path.cc lampSeenAt): the density at p of the camera's paths that left the eye along w
//  and went `in` segments through glass ball b (glass_join.h)
static __device__ __noinline__ float lampBallDensity( int b, float3 p, float3 w, int in, float cosD ){
	return glassjoin::density( params.lamp.cam, params.lamp.balls[b].q, params.lamp.balls[b].oneIn, p, w, in, cosD );
}
#ifdef MRT_LAMP_GLOSS
// mrt-176 (Scene::lampPath): a lamp path at a glossy or waxy surface, where it came along d (N, G: the
//  shading and the true normal on its side): through the wax (walk) with chance pWalk, or on along
//  `out`, by the highlight's lobe or the diffuse, its light times w. The surface seen from the light:
//  f is the same both ways. false: it ends
static __device__ __noinline__ bool lampGlossOn( const GpuMaterial& m, float3 albedo, float3 p, float3 N, float3 G, float3 d,
		bool wax, float pMirror, Rng& rng, bool& walk, float& pWalk, float3& out, float3& w ){
	Bsdf bs;
	bs.init( m, albedo, toLinear( m.f0 ), p, N, -d, nullptr, params.glossCone != 0, false, params.shadingPhong != 0, params.lobeTables );
#ifdef MRT_GLOSS_LIGHTS
	bs.setMirrorLights( false );
#endif
	// (skin, mrt-194: Eo is the lobes' alone here, the fuzz's share is the camera's side's: skin_lamp.h lampOver)
	const float pS = bs.ggxSpec ? bs.pS : 0.0f, Eo = bs.ggxSpec ? bs.Eo : 0.0f;
	const float wS = mean3( f3( 1 ) - bs.R ) * Eo, wD = bs.aD * ( 1.0f - Eo );
	pWalk = wax ? fminf_( 0.85f, m.sss * wD / ( wS + wD ) ) : 0.0f;
	walk = pWalk > 0.0f && rng.uniform() < pWalk;
	if( walk ) return true;
	const bool lobe = pS > 0.0f && rng.uniform() < pS;
	const float u = rng.uniform(), v = rng.uniform();
	if( lobe && bs.gen ){		// mrt-194: one of skin's two lobes, by its share
		const float3 o = lobesSample( bs.woL, bs.la1, bs.la2, bs.lw1, u, v );
		out = normalize( bs.tX * o.x + bs.tY * o.y + N * o.z );
	}
	else if( lobe ){
		const float3 wm = ggx::sampleVNDF( bs.woL, bs.sA, bs.sA, u, v ), o = wm * ( 2.0f * dot( bs.woL, wm ) ) - bs.woL;
		out = normalize( bs.tX * o.x + bs.tY * o.y + N * o.z );
	}
	else{
		float x, y, z;
		sssw::cosineHemisphere( u, v, x, y, z );
		float3 a, b;
		frameAround( G, a, b );
		out = normalize( a * x + b * y + G * z );
	}
	const float oN = dot( out, N ), oG = dot( out, G );
	if( !( oN > 1e-6f && oG > 1e-6f ) ) return false;
	const float pdf = ( 1.0f - pMirror ) * ( 1.0f - pWalk )
		* ( ( 1.0f - pS ) * oG * INV_PI + ( pS > 0.0f ? pS * ( bs.gen ? bs.lobePdf( bs.toLocal( out ) ) : ggx::pdfVNDF( bs.woL, bs.toLocal( out ), bs.sA, bs.sA ) ) : 0.0f ) );
	if( !( pdf > 0.0f ) ) return false;
	if( bs.gen ){
		// mrt-194: skin's f is NOT the same both ways (its fuzz takes ( 1 - Es ) at the camera's side alone,
		//  skin.h), so here it is taken as the camera sees it: from `out`, lit along -d (lamp_paths.cc glossyF)
		float dens;
		w = lampGlossyF( m, albedo, p, N, out, -d, dens ) * ( oG / ( fabsf( dot( d, G ) ) * pdf ) );
		return true;
	}
	w = bs.evalF( out, m.sss > 0.0f ? 1.0f - m.sss : 1.0f )
		* ( fabsf( dot( d, N ) ) * oG / ( oN * fabsf( dot( d, G ) ) * pdf ) );
	return true;
}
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
struct MergeAt {
	float3 p, ns, lampG;		// the point, its shading normal, the true normal on the camera's side
	float rad, seen, eyeD;		// eyeD: p's straight distance from the eye
	float dShare;				// evalF's
	int surf, room, nS;			// room: maxVertices - depth, more than a hit's number on its lamp path
	bool matt, laneSurf;		// matt: lampOn > 0 (else the bounce's density, lampSeen)
	bool walked;				// where a walk through wax came out (path.cc walkLook): only the hits with MERGE_MORE
};
static __device__ __noinline__ unsigned mergeLook( const GpuMaterial& m, Bsdf& bs, const MergeAt& a, const float3* kdX, const float3* f0X, float3* sum ){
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
					i = h.next;
					if( round == 0 ) tried++;
					// (another cell may share the bucket: a hit is taken in its own cell only)
					if( (int)( h.bits >> 16 & 32767u ) != l || merge::cellAt( h.p.x, inv ) != x || merge::cellAt( h.p.y, inv ) != y || merge::cellAt( h.p.z, inv ) != z ) continue;
					const float3 to = h.p - a.p;
					if( dot( to, to ) > a.rad * a.rad ) continue;
					if( h.surf != a.surf || (int)( h.bits & 65535u ) >= a.room ) continue;
					if( a.walked && !( h.bits & MERGE_MORE ) ) continue;
					const float ci = dot( a.ns, h.wi );
					if( !( ci > 0.0f && dot( h.wi, a.lampG ) > 0.0f ) ) continue;
					const float dens = a.matt ? 1.0f : lampSeen( m, bs, h.wi );
					if( !( dens > 0.0f ) ) continue;
					const float r = merge::ratio( lampPaths(), h.kF, a.seen, dens );
					if( !( r > 0.0f ) ) continue;
					const float w = lamp::share( r, 1.0f + h.sX );
					// (mrt-102: a secondary's kd and f0 in bs for the call, lane 0's put back; a lambda-free surface takes lane 0's f)
					float3 e[4];
					bool whole3 = true;
					const float3 kd0 = bs.kd, f00 = bs.f0;
					for( int j = 0; j <= a.nS; j++ ){
						if( j > 0 && !a.laneSurf ){ e[j] = e[0];  continue; }
						if( j > 0 ){ bs.kd = kdX[j - 1];  bs.f0 = f0X[j - 1]; }
						e[j] = mul( bs.evalF( h.wi, a.dShare ), h.power ) * w;
						// (a term that is no number is left out, as addRadiance leaves it: here it would also make the
						//  largest term, and with it the sum, depend on the order)
						if( !finite3( e[j] ) ) whole3 = false;
					}
					bs.kd = kd0;  bs.f0 = f00;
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
	}
	return taken;
}
#endif

// mrt-160 (path.cc lampWeight): the path tracer's share of lamp light that the lamp paths
//  bring too, met along d at y (normal ny, lampDensity pA); q: tracePath's lampQ
static __device__ __noinline__ float lampWeight( float3 y, float3 ny, float3 d, float pA, float q ){
	const float cosL = -dot( ny, d );
	if( !( pA > 0.0f && cosL > 0.0f ) ) return 1.0f;
	const GpuLamps& P = params.lamp;
#ifdef MRT_LAMP_ALL
	return 1.0f / ( 1.0f + lamp::ratio( lampPaths(), pA, lampPdfW( y, -d, cosL ), cosL, q ) );
#else
	return 1.0f / ( 1.0f + lamp::ratio( (float)P.cam.w * P.cam.h, pA, lamp::aimPdf( P.targets, P.numTargets, y, -d ), cosL, q ) );
#endif
}
#ifdef MRT_LAMP_ALL
// mrt-180 (path.cc lampWeight3): the same after a bounce that is not a mirror's: the light samples share it
//  too, s times as many (lamp::sampledRatio); w: its weight where no lamp path brings it
static __device__ __noinline__ float lampWeight3( float3 y, float3 ny, float3 d, float pA, float q, float s, float w ){
	const float cosL = -dot( ny, d );
	if( !( pA > 0.0f && cosL > 0.0f ) ) return w;
	return 1.0f / ( 1.0f + s + lamp::ratio( lampPaths(), pA, lampPdfW( y, -d, cosL ), cosL, q ) );
}
#endif

// Scene::tracePath, the GPU's part of it (see the top)
//  mrt-85 (path.cc): camSplit gets the radiance gathered before the path's first
//  dispersive refraction, camDirect an emitter's the camera ray sees directly.
//  mrt-92: D = GlareDirect in the glare raygens only (camDirectPdf); the others keep
//  float3, and the code they had (a new parameter moved old scenes' images before)
// mrt-102 (scene.h PathLanes): the traced camera's wavelengths as path lanes, lane k's
//  wavelength, throughput and contribution weight (wLane[k] / the camera's weight)
struct CamLanes { int n; float lam[4]; float3 beta[4]; float cw[4]; };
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
	//  layered materials, the dye's re-emission) the others end (nS = 0) and the hero goes
	//  on alone, x 1. Code for the secondaries runs only when nS > 0
	int nS = 0;
	float lamX[3] = { 0.0f, 0.0f, 0.0f }, cwX[3] = { 0.0f, 0.0f, 0.0f }, cw0 = 1.0f;
	float3 betX[3] = { f3( 0 ), f3( 0 ), f3( 0 ) };
	auto terminateSecondary = [&](){ nS = 0; };
	// the throughput a lambda-free radiance X reaches the camera with: sum_k cw_k beta_k
	auto betaSum = [&]() -> float3 {
		if( nS == 0 ) return beta;
		float3 b = beta * cw0;
		for( int j = 0; j < nS; j++ ) b = b + betX[j] * cwX[j];
		return b;
	};
	// mrt-185 (path.cc plainSum): that throughput as the surfaces left it, for the roulette: the
	//  wavelength's own factor out of it. plain0: the hero's (a dye changes it); 1: off
	const bool lampDrawn = params.spectral.draw >= 0;
	float plain0 = 1.0f;
	auto plainSum = [&]() -> float3 {
		if( !lampDrawn ) return betaSum();
		if( nS == 0 ) return beta * plain0;
		float3 b = beta * ( cw0 * plain0 );
		for( int j = 0; j < nS; j++ ) b = b + betX[j] * ( cwX[j] * specPlain( params.spectral, lamX[j] ) );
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
	float pdfPrev = 0.0f;
	float3 pPrev = o;
	int skip = -1;				// hair: the segment the path scatters from (hairSkip)
	// thin-walled sheets (thin_film.h): the distance crossed since pPrev through
	//  them, and how many the path has crossed (each took a `depth`)
	float tShell = 0.0f;
	int shellHops = 0;
	// caustic photon map: looked up at the first diffuse vertex; from a diffuse
	//  bounce there, light reached through glass or a mirror is the map's
	bool causticLooked = false, causticCovered = false;
	// mrt-108 (path.cc causticDrop): with LaunchParams::causticFallback the map holds
	//  only light whose chain met a photonFallback caster (causticFb)
	bool causticFb = false;
	// traced caustics (path.cc): from a vertex where mneeDirect ran (mneeHere), the light
	//  reached through exactly such a chain is its: tracked while the path follows one
	//  (mneeLen vertices so far, mneeR a mirror); mrt-156: if the solver took it
	//  (mneeTakes), from where it began (mneeFrom) through the glass it met first
	bool mneeTrack = false, mneeR = false;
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
#define LAMP_MET ( ( specular ? lampGl : lampDeep ) && lampQ > 0.0f )
#define LAMP_ONE ( 1.0f + sX )
#else
#define LAMP_MET ( lampGl && lampQ > 0.0f )
#define LAMP_ONE 1.0f
#endif
#ifdef MRT_RUN_SWITCHES
#define LAMP_ALL_GLOSS && params.lampAll.gloss
#else
#define LAMP_ALL_GLOSS
#endif
	// mrt-170 (LampTrack): or seen in a glass ball: which, segments inside it, still inside, the camera ray
	int lampBall = -1, lampIn = 0;
	bool lampOpen = false;
	float3 lampD0 = f3( 0 );
#ifdef MRT_MESH_JOIN
	// mrt-174 (path.cc): eyeLen: glass surfaces from the camera on, nothing else yet (-1: something
	//  else); eyeKey: which. eyeFar: the path's first matt vertex (farD) was seen by way of them;
	//  farAsk: whether a lamp path finds it there is not asked yet, and lampQ, lampOn and lampPc
	//  are still without that density (farSeen)
	const float3 camD = d;
	int eyeLen = 0;
	float eyeDist = 0.0f;		// mrt-193 (path.cc): the path's length through that glass, up to its last surface
	// mrt-193 (path.cc eyeMirror): this bit in eyeLen: one of them was no glass but a sharp mirror share, which is
	//  glass to the look (merge_here.cuh) and to nothing else: no points (mrt-182) and no table's join go that way
	enum { EYE_MIRROR = 1 << 16 };
	unsigned long long eyeKey = 0;
	float eyeK = 1.0f, eyeW = 1.0f;		// mrt-182 (path.cc): camera paths that keep to it, expected; the throughput it comes to a glass with
	bool eyeFar = false, farAsk = false;
	float3 farD = f3( 0 );
	int farSurf = -1, farLen = 0;
	auto farSeen = [&]() -> float { farAsk = false;  return joinSeen( farD, farSurf, camD, eyeKey, farLen, ps.time ); };
#endif
	// dispersion: the path's wavelength (nm), picked at its first dispersive glass; 0 = RGB.
	//  A spectral scene (spectral.h) picks it at the camera, and the throughput starts
	//  as w(lambda) / pdf x k x W(lambda)
	float lambda = 0.0f;
	const GpuSpectral& S = params.spectral;
	bool splitDone = false;
	if( camDirect ) setDirect( camDirect, f3( 0 ) );
	if constexpr( GLARE ) if( camDirect ) camDirect->pdf = 0.0f;
	if( camLanes && camLanes->n > 1 ){		// the traced camera's, several (mrt-102)
		lambda = camLanes->lam[0];  beta = camLanes->beta[0];  cw0 = camLanes->cw[0];
		nS = min( camLanes->n, 4 ) - 1;
		for( int j = 0; j < nS; j++ ){
			lamX[j] = camLanes->lam[j + 1];  betX[j] = camLanes->beta[j + 1];  cwX[j] = camLanes->cw[j + 1]; }
	}
	else if( camLambda > 0.0f ){		// the traced camera's (mrt-76)
		lambda = camLambda;
		beta = camBeta;
	}
	else if( S.on ){
		float ul, vl;
		ps.sample2D( 0, PSLOT_LAMBDA, ul, vl );
		const int nA = min( params.spectralLanes, 4 );
		// mrt-106: with lanes, stratify the lanes' offset, not the hero's quarter (path.cc)
		if( nA > 1 && ps.stratify ) ul = optics::heroStratU( ul, vl );
		lambda = cameraWavelength( S, params.lambdaW, params.lambdaCdf, ul, beta );
		// mrt-102: the others at u + k / n (camera_optics.h heroU), each an equal share
		if( nA > 1 ){
			nS = nA - 1;
			cw0 = 1.0f / nA;
			for( int j = 0; j < nS; j++ ){
				betX[j] = f3( 1 );
				lamX[j] = cameraWavelength( S, params.lambdaW, params.lambdaCdf, optics::heroU( ul, j + 1 ), betX[j] );
				cwX[j] = 1.0f / nA;
			}
		}
	}
	if( lampDrawn ) plain0 = specPlain( S, lambda );
	const GpuMedia& M = params.media;
	bool prevFog = false;		// the last vertex was a scattering in a medium
	// mrt-167: the rays aimed at the glowing gas so far; glowNow (path.cc): they do not wait
	int numGlow = 0;
	const bool glowNow = S.on || camSplit;
#ifdef MRT_GLOSS_LIGHTS
	bool prevRough = false;		// ... a rough mirror that took light samples (Bsdf::mirrorA)
#endif
	bool prevX1 = false;		// mrt-193: ... the path's x1 (path.cc)

#ifdef MRT_GLASS_SPLIT
	// mrt-168, both ways at glass (glass_split.h, path.cc): the branches left to follow, each
	//  from before any matt or glossy bounce
	struct Branch {
		float3 o, d, pPrev, beta, betX[3];
		RayDiffG rd;
		float lambda, tShell;
		int nS, depth, shellHops, splitDone, causticLooked, ball;		// ball: lampBall, lampIn and lampOpen (ballNow)
		unsigned long long name;
#ifdef MRT_MESH_JOIN
		unsigned long long eyeKey;
		int eyeLen;
		float eyeK, eyeDist;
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
#ifdef MRT_LAMP_ALL
	// mrt-179 (path.cc): the rays an aimed bounce goes on as; aimed: since such a bounce only glass and
	//  mirrors, no roulette; fanned: this path is one of those rays (the roulette knows its share)
	struct Fan {
		Branch at;
		float3 gn;
		int left, bounces, mnee;
		struct Ray { float3 wi;  float pdf;  float3 beta, betX[3];  int name; } ray[AIM_RAYS - 1];
	};
	static_assert( sizeof( Fan ) == AIM_FAN_BYTES, "gpu_host.cc sizes the pool by it" );
	Fan* const fan = (Fan*)params.aim.fans + ( (size_t)at.y * params.cam.numX + at.x );
	int fanLeft = 0;
	bool aimed = false, fanned = false;
#endif
	// camSplit sums, over the branches, the radiance gathered before each one's first dispersive
	//  refraction: L there, less L when that branch began (in memory, not in registers)
	if( camSplit ) *camSplit = f3( 0 );
	ps.branch = 0;
	// lampBall + 1, lampIn (at most MAX_IN), lampOpen in one int; lampD0 is every branch's
	auto ballNow = [&]() -> int { return ( lampBall + 1 ) << 8 | lampIn << 1 | ( lampOpen ? 1 : 0 ); };
	auto ballTake = [&]( int k ){ lampBall = ( k >> 8 ) - 1;  lampIn = k >> 1 & 127;  lampOpen = ( k & 1 ) != 0; };
	auto branchNow = [&]( Branch& b, int depth ){
		b.o = o;  b.d = d;  b.pPrev = pPrev;  b.beta = beta;  b.rd = rd;
		for( int j = 0; j < 3; j++ ) b.betX[j] = betX[j];
		b.lambda = lambda;  b.tShell = tShell;  b.nS = nS;  b.depth = depth;
		b.shellHops = shellHops;  b.splitDone = splitDone;  b.name = ps.branch;
		b.causticLooked = causticLooked;  b.ball = ballNow();
#ifdef MRT_MESH_JOIN
		b.eyeKey = eyeKey;  b.eyeLen = eyeLen;  b.eyeK = eyeK;  b.eyeDist = eyeDist;
#endif
	};
	auto take = [&]( const Branch& b ){
		o = b.o;  d = b.d;  pPrev = b.pPrev;  beta = b.beta;  rd = b.rd;
		for( int j = 0; j < 3; j++ ) betX[j] = b.betX[j];
		lambda = b.lambda;  tShell = b.tShell;  nS = b.nS;
		shellHops = b.shellHops;  splitDone = b.splitDone != 0;  ps.branch = b.name;
		causticLooked = b.causticLooked != 0;
		ballTake( b.ball );
#ifdef MRT_MESH_JOIN
		eyeKey = b.eyeKey;  eyeLen = b.eyeLen;  eyeK = b.eyeK;  eyeDist = b.eyeDist;
#endif
	};
	// (mrt-185: plain0 after both: branches are left before any dye, so it is the camera's)
	// swaps the path's state with b's
	auto trade = [&]( Branch& b ){
		auto sw = []( auto& x, auto& y ){ const auto t = x;  x = y;  y = t; };
		sw( o, b.o );  sw( d, b.d );  sw( pPrev, b.pPrev );  sw( beta, b.beta );  sw( rd, b.rd );
		for( int j = 0; j < 3; j++ ) sw( betX[j], b.betX[j] );
		sw( lambda, b.lambda );  sw( tShell, b.tShell );  sw( nS, b.nS );  sw( shellHops, b.shellHops );
		sw( ps.branch, b.name );
		int t = splitDone;  splitDone = b.splitDone != 0;  b.splitDone = t;
		t = causticLooked;  causticLooked = b.causticLooked != 0;  b.causticLooked = t;
		t = ballNow();  ballTake( b.ball );  b.ball = t;
#ifdef MRT_MESH_JOIN
		sw( eyeKey, b.eyeKey );  sw( eyeLen, b.eyeLen );  sw( eyeK, b.eyeK );  sw( eyeDist, b.eyeDist );
#endif
	};
	// the lanes' mean throughput
	auto meanBeta = [&]() -> float3 {
		if( nS == 0 ) return plainBeta();
		float cs = cw0;
		for( int j = 0; j < nS; j++ ) cs += cwX[j];
		return plainSum() / cs;
	};
	// both ways at a reflectance R: each one's part of the throughput (0: it ends here), both:
	//  both go on, and reflectLast: the reflection is the weaker, followed now (or the only one)
	struct Both { float3 r, t;  bool both = false, reflectLast = false; };
	auto bothWays = [&]( float3 R, float c, float c2, int depth, Both& w ) -> bool {
		const float3 T = f3( 1 ) - R, b = meanBeta();
		const float wR = max3( mul( b, R ) ), wT = max3( mul( b, T ) );
		const float kR = split::keep( wR, c, depth ), kT = split::keep( wT, c2, depth );
		w.r = R * kR;  w.t = T * kT;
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
		// mrt-193 (path.cc lookRad, walkLook): the look made at this surface through glass alone: its radius and
		//  1 / (pi rad^2) (0: none); walkLook: a walk went in there, and where it comes out is looked at too
		float lookRad = 0.0f, lookSeen = 0.0f;
		bool walkLook = false;
#endif
		const Hit h = traceClosestSorted( o, d, 0.0f, INF, skip, ps.time, depth );		// mrt-193: the threads in order here
		skip = h.kind == HIT_CURVE ? (int)h.prim : -1;
		const bool miss = h.kind == HIT_MISS;
		const float tHit = miss ? INF : h.t;

		// a light on the way (path.cc): an untraced one is invisible to the camera ray
		//  itself and its back lets the ray past; a traced one (mrt-86) is seen by
		//  every ray and its back (or inside) is black
		int hl = -1;
		float tl = tHit;
		bool hlFront = true;
		if( rdepth > 0 ){
			for( int i = 0; i < params.numLights; i++ ){
				float t;
				const GpuLight& Lt = params.lights[i];
				if( Lt.traced ) continue;
				if( lightHitBy( Lt, pPrev, d, t ) && t < tl && lightEmitsToward( Lt, pPrev ) ){ tl = t;  hl = i; }
			}
		}
		if( params.numTraced > 0 ){
			float t;
			bool front;
			const int i = nearestTracedLight( params, o, d, 0.0f, tl, t, front );
			if( i >= 0 ){ tl = t;  hl = i;  hlFront = front; }
		}

		////////// the fog and volumes: does the ray scatter before what it reaches? //////////
		if( M.on ){
			if( M.glowAlongRay ){		// mrt-187: the glow of all the gas on the way; collisions add none
				float3 G = volumeGlow( M, o, d, tl, specular, ps.rng );
				// mrt-167: after a bounce the last vertex has aimed at the gas too
				if( M.numGrids > 0 && !specular && sum3( G ) != 0.0f ) G = G * ( pdfPrev / ( pdfPrev + glowPdf( pPrev, d ) ) );
				addRadiance( L, mul( nS == 0 ? beta : betaSum(), G ), depth );
			}
			float tc = INF;
			int med = -2;		// -1: the fog; 0..: that volume
			if( M.fog ){
				float f0, f1, uf, unused;
				ps.sample2D( depth, PSLOT_FOG, uf, unused );
				const float tf = -logf( 1.0f - fminf_( uf, 0.99999994f ) ) / M.fogDensity;
				if( boxSpan( M.fogLo, M.fogHi, o, d, tl, f0, f1 ) && f0 + tf < f1 ){ tc = f0 + tf;  med = -1; }
			}
			// each volume: delta tracking for its first real collision; the nearest of
			//  them is the first collision in their sum
			for( int vi = 0; vi < M.numVolumes; vi++ ){
				float t;
				if( volCollide( M.volumes[vi], o, d, fminf_( tl, tc ), ps.rng, t ) ){ tc = t;  med = vi; }
			}
			if( med > -2 ){
				const float3 pm = o + d * tc;
				skip = -1;		// scattering in the medium, not on the strand
				const float g = med < 0 ? M.fogG : M.volumes[med].g;
				const float3 albRGB = toLinear( med < 0 ? M.fogColor : M.volumes[med].albedo );
				const float3 alb = ( S.on && lambda > 0.0f ) ? f3( specReflectance( S, albRGB, lambda ) ) : albRGB;
				// a glowing volume: the collision estimator of its emission (per unit sigma_t);
				//  with a light_proxy only where its light cannot stand in (volume.h)
				if( !M.glowAlongRay && med >= 0 && M.volumes[med].emits && ( specular || !M.volumes[med].lightProxy ) ){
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
				const float3 fs = fogInScatter( pm, d, g, depth, bounces >= maxBounces || depth + 1 >= maxVertices, lambda, ps, nS, lamX, fsX );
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
						r.p = r.o = pm;  r.f = betaSum() * f;  r.depth = depth;  r.skip = -1;
						r.pdfB = bounces >= maxBounces || depth + 1 >= maxVertices ? 0.0f : f;
						L = aimGlow( r, glowNow, numGlow, ps, L );
					}
				}
				bool deadX = true;		// mrt-102: a dead hero does not end live secondaries
				for( int j = 0; j < nS; j++ ) if( max3( betX[j] ) > 0.0f ) deadX = false;
				if( bounces >= maxBounces || ( max3( beta ) <= 0.0f && deadX ) || lastVertex( depth ) )
					break;
				float u, v, c, c2;
				ps.sample2D( depth, PSLOT_BSDF, u, v );
				ps.sample2D( depth, PSLOT_CHOICE, c, c2 );
				const float3 wi = sampleHG( d, g, u, v );		// f / pdf = 1
				pdfPrev = phaseHG( dot( d, wi ), g );
				specular = false;
				prevFog = true;
				causticCovered = false;
				mneeTrack = false;
				bounces++;
				pPrev = pm;
				tShell = 0.0f;
				o = pm;
				d = normalize( wi );
				rd = noDiff();
				if( depth >= 3 ){
					float q = fmaxf_( 0.05f, 1.0f - max3( plainBeta() ) );
					if( nS > 0 ){		// mrt-102 (path.cc roulette): on the lanes' mean throughput
						float cs = cw0;
						for( int j = 0; j < nS; j++ ) cs += cwX[j];
						q = fmaxf_( 0.05f, 1.0f - max3( plainSum() / cs ) );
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

		if( hl >= 0 ){
			const GpuLight& Lt = params.lights[hl];
			if( rdepth == 0 )		// the camera sees the lamp: the denoiser's albedo is its colour
				aov.albedo = hlFront ? clamp01( Lt.color ) : f3( 0 );
			if( !hlFront )
				break;		// a traced light's back: opaque and black
			if( causticCovered && specular && ( !params.causticFallback || causticFb ) )
				break;		// in the caustic map already
			const bool chain = mneeTrack && specular && mneeLen > 0 && !( Lt.traced && !params.lightSampling );
#ifdef MRT_MESH_JOIN
			if( farAsk && LAMP_MET && params.lamp.lightPA[hl] > 0.0f ) lampQ *= farSeen();
#endif
			const float lampPA = LAMP_MET ? params.lamp.lightPA[hl] : 0.0f;
			if( chain && !( lampPA > 0.0f ) ){
				bool taken = mneeR;
				for( int j = 0; !mneeR && j < params.numMneeGlass; j++ )
					if( params.mneeGlass[j].surf == mneeSurf ) taken = mneeTakes( Lt, mneeFrom, pPrev + d * ( tShell + tl ), j );
				if( taken ) break;		// the solver's already
			}
			// a spot: from where the ray hits it (t-f04f26)
			float3 Le = lightAt( S, Lt, hl, lambda, lambda ) * ( PI / lightSolidAngle( Lt, pPrev ) ) * lightSpotToward( Lt, -d );
			// mrt-102: each lane's colour, and what the lanes see together (path.cc seen)
			float3 LeX[3];
			for( int j = 0; j < nS; j++ )
				LeX[j] = lightAt( S, Lt, hl, lamX[j], lamX[j] ) * ( PI / lightSolidAngle( Lt, pPrev ) ) * lightSpotToward( Lt, -d );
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
					camDirect->pdf = ( 1.0f - glareSelEmit() ) / params.numTraced * lightPdfToward( Lt, pPrev, d, tShell + tl );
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
				const float pl = lightPdfToward( Lt, pPrev, d, tShell + tl );
				w = pdfPrev / ( nL * pl + pdfPrev );
			}
#ifdef MRT_LAMP_LENS
			if( depth == 0 && params.lensLamps.on ){		// mrt-181: the joins through the lens bring the rest
				const float3 y = o + d * tl;
				w = lensLampShare( params.lensLamps.ofLight[hl], o, d, y, Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position ) );
			}
#endif
			if( lampPA > 0.0f ){		// (its front, so a rectangle's normal is against d)
				const float3 y = o + d * tl;
#ifdef MRT_LAMP_ALL
				if( !specular )
					w = lampWeight3( y, Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position ), d, lampPA, lampQ,
						lamp::sampledRatio( lightPdfToward( Lt, pPrev, d, tShell + tl ), lampCos, lampDens ), w );
				else
#endif
				w = lampWeight( y, Lt.shape == LIGHT_RECT ? Lt.normal : normalize( y - Lt.position ), d, lampPA, lampQ );
#ifdef MRT_MESH_JOIN
				if( eyeFar ) joinCount( JOIN_BY_CAMERA, mean3( mul( betaSum(), Le ) ) );
#endif
			}
#ifdef MRT_MESH_JOIN
			// mrt-182 (path.cc): seen by glass alone; mrt-193: or by sharp mirror shares that the points go by too (eyeK, below; 0: the camera's alone)
			if( params.lampSeen.on && eyeLen > 0 && ( eyeLen < EYE_MIRROR || eyeK > 0.0f ) && Lt.traced )
				w = imageWeight( camD, eyeK, max3( meanBeta() ) * eyeK, mean3( mul( betaSum(), Le ) ), eyeLen >= EYE_MIRROR );
#endif
			const int cdepth = chain ? mneeFrom.rdepth : rdepth;		// clamped as the solver's would be
			if( nS == 0 ) addRadiance( L, mul( beta, Le ) * w, cdepth );
			else addRadiance( L, seenX() * w, cdepth );
			break;
		}

		if( miss ){
			if( params.env.w > 0 && ( rdepth > 0 || params.envVisible ) ){
				const float3 Le = envLe( params.env, d );
				float w = 1.0f;
				if( MRT_WEIGHED ){
					const float pe = envPdf( params.env, d );
					w = pdfPrev / ( pdfPrev + pe );
				}
				if( rdepth == 0 ) aov.albedo = clamp01( Le );
				if( nS == 0 ) addRadiance( L, mul( beta, Le ) * w, rdepth );
				else addRadiance( L, mul( betaSum(), Le ) * w, rdepth );		// lambda-free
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
		const float3 hairT = sh.hairT;
		const int surf = sh.surf;
		const GpuMaterial& m = params.materials[surf];
		float3 wo = -d;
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
			const float3 c = castRayW( o, d * ( depth == 0 ? camDirLen : 1.0f ), rdepth, st, rd );
			if( depth == 0 && st.hit ){
				aov.albedo = st.albedo;  aov.normal = st.normal;  aov.ink = (float)st.ink;
			}
			if( nS == 0 ) addRadiance( L, mul( beta, toLinear( c ) ), rdepth );
			else addRadiance( L, mul( betaSum(), toLinear( c ) ), rdepth );		// RGB, as path.cc
			break;
		}

		// a glowing surface (its front only)
		if( m.emits && dot( n, wo ) > 0.0f && !( causticCovered && specular && ( !params.causticFallback || causticFb ) && m.emitPdfA > 0.0f ) ){
			float w = 1.0f;
			if( MRT_WEIGHED && rdepth > 0 && m.emitPdfA > 0.0f ){
				const float cosY = fmaxf_( fabsf( dot( n, d ) ), 1e-9f );
				const float pe = m.emitPdfA * ( tShell + tHit ) * ( tShell + tHit ) / cosY;
				w = pdfPrev / ( pdfPrev + pe );
			}
#ifdef MRT_MESH_JOIN
			if( farAsk && LAMP_MET && params.lamp.surf[surf].pA > 0.0f ) lampQ *= farSeen();
#endif
#ifdef MRT_LAMP_ALL
			if( !specular && LAMP_MET )
				w = lampWeight3( p, gn, d, params.lamp.surf[surf].pA, lampQ, lamp::sampledRatio( m.emitPdfA * ( tShell + tHit ) * ( tShell + tHit )
					/ fmaxf_( fabsf( dot( gn, d ) ), 1e-9f ), lampCos, lampDens ), w );
			else
#endif
			if( LAMP_MET ) w = lampWeight( p, gn, d, params.lamp.surf[surf].pA, lampQ );
#ifdef MRT_MESH_JOIN
			if( eyeFar && !farAsk && LAMP_MET ) joinCount( JOIN_BY_CAMERA, mean3( mul( betaSum(), m.emission ) ) );
#endif
#ifdef MRT_LAMP_LENS
			if( depth == 0 && params.lensLamps.on && dot( ng, wo ) > 0.0f && dot( gn, wo ) * dot( gn, ng ) > 0.0f )		// mrt-181, as above
				w = lensLampShare( params.lensLamps.ofSurf[surf], o, d, p, gn );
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
			const float3 Fc = shellReflectance( m, p, cosI );
			const float F = clampf( mean3( Fc ), 0.001f, 0.999f );
			lampFirst = false;  lampQ = 0.0f;  lampBall = -1;		// mrt-160: lamp paths end at a sheet
#ifdef MRT_MESH_JOIN
			eyeLen = -1;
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
					if( reflected && mneeLen == 0 && m.mneeMirror ){ mneeLen = 1;  mneeR = true; }
					else mneeTrack = false;
				}
				if( two ) takeShare( reflected, w, depth );
				else{
					beta = reflected ? mul( beta, Fc ) / F : mul( beta, f3( 1 ) - Fc ) / ( 1.0f - F );
					for( int j = 0; j < nS; j++ )		// mrt-102: Fc is lambda-free
						betX[j] = reflected ? mul( betX[j], Fc ) / F : mul( betX[j], f3( 1 ) - Fc ) / ( 1.0f - F );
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
						specular = true;
						pdfPrev = 0.0f;
						pPrev = p;
						tShell = 0.0f;
						o = leave( p, gn, wi );
						d = wi;
					}
				}
				else{
					// straight through: not a vertex for MIS; only the distance and the
					//  vertex count are noted
					lost = false;
					tShell += tHit;
					shellHops++;
					o = leave( p, gn, d );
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
				if( reflected && mneeLen == 0 && m.mneeMirror ){ mneeLen = 1;  mneeR = true; }
				else mneeTrack = false;
			}
			beta = reflected ? mul( beta, Fc ) / F : mul( beta, f3( 1 ) - Fc ) / ( 1.0f - F );
			for( int j = 0; j < nS; j++ )		// mrt-102: Fc is lambda-free
				betX[j] = reflected ? mul( betX[j], Fc ) / F : mul( betX[j], f3( 1 ) - Fc ) / ( 1.0f - F );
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
				o = leave( p, gn, wi );
				d = wi;
			}
			else{
				// straight through: not a vertex for MIS; only the distance and the
				//  vertex count are noted
				tShell += tHit;
				shellHops++;
				o = leave( p, gn, d );
			}
			// Russian roulette after bounce 3
			if( depth >= 3 ){
#endif
				float q = AIM_ENDS( fmaxf_( split::least<float>( depth ), 1.0f - max3( plainBeta() ) AIM_SHARE ) );
				if( nS > 0 ){		// mrt-102 (path.cc roulette): on the lanes' mean throughput
					float cs = cw0;
					for( int j = 0; j < nS; j++ ) cs += cwX[j];
					q = AIM_ENDS( fmaxf_( split::least<float>( depth ), 1.0f - max3( plainSum() / cs ) AIM_SHARE ) );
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
			const int ballHere = lampFirst && entering ? params.lamp.surf[surf].ball : -1;
			lampFirst = false;
#ifdef MRT_MESH_JOIN
			if( ( eyeLen & ( EYE_MIRROR - 1 ) ) >= IMAGE_FAR || !( params.lamp.surf[surf].bits & LAMP_GLASS ) ) eyeLen = -1;		// (-1: stays)
#endif
			if( lampQ > 0.0f ){		// mrt-160
				const int bits = params.lamp.surf[surf].bits;
				lampGl = ( bits & LAMP_AIMED ) != 0;
				if( !( bits & LAMP_GLASS ) ) lampQ = 0.0f;
			}
			if( !entering ){	// Beer: the ray crossed the inside
				beta = mul( beta, beer( m.glass.ext, tHit ) );
				mulX( beer( m.glass.ext, tHit ) );
				// `absorption` (spectral.h): Beer at the path's wavelength (each lane's own)
				if( S.on && lambda > 0.0f && S.mat[surf].absorb >= 0 ){
					beta = beta * expf( -curveAt( S.pool + S.mat[surf].absorb, lambda ) * tHit );
					for( int j = 0; j < nS; j++ )
						betX[j] = betX[j] * expf( -curveAt( S.pool + S.mat[surf].absorb, lamX[j] ) * tHit );
				}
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
					lambda = sampleWavelength( params.lambdaW, params.lambdaCdf, ul, fac );
					beta = mul( beta, fac );
				}
				ior = cauchyIOR( m.glass.ior, m.glass.abbe, lambda );
			}
			float u, v, c, c2;
			ps.sample2D( depth, PSLOT_BSDF, u, v );
			ps.sample2D( depth, PSLOT_CHOICE, c, c2 );
#ifdef MRT_GLASS_SPLIT
			// blur: a rough GGX dielectric (mrt-95), unless `gloss_cone on`
			const bool roughGlass = m.glass.blur > 0.0f && !params.glossCone;
			// the ray goes on as the reflection or the refraction, by pick; false: it is lost
			auto goOn = [&]( float pick ) -> bool {
				float3 wi;
				bool reflected;
				if( roughGlass ){
					float gw;
					if( !glassScatterRough( d, n, gn, ior, m.glass.blur, u, v, pick, wi, reflected, gw ) )
						return false;
					beta = beta * gw;
					scaleX( gw );
				}
				else if( !glassScatter( d, n, gn, ior, m.glass.blur, u, v, pick, wi, reflected ) )
					return false;
				// mrt-170 (path.cc): by way of one glass ball, off it or through it
				if( ballHere >= 0 ){ lampBall = ballHere;  lampIn = reflected ? 0 : 1;  lampOpen = !reflected;  lampD0 = d; }
				else if( lampBall >= 0 ){
					if( !lampOpen || entering || params.lamp.balls[lampBall].surf != surf || ( reflected && ++lampIn > glassjoin::MAX_IN ) ) lampBall = -1;
					else lampOpen = reflected;
				}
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
				if( eyeLen >= 0 ){
					const float F = glassReflectance( d, n, gn, ior, false, 0.0f, 0.0f, 0.0f );
					eyeK = split::along( eyeK, reflected ? F : 1.0f - F, eyeW, eyeLen & ( EYE_MIRROR - 1 ) );
					eyeLen++;  eyeDist += tHit;  eyeKey = joinKey( eyeKey, surf, reflected );
				}
#endif
#ifdef MRT_LAMP_ALL
				// (mrt-193: glassScatter's lamp::glassWay in mrt-180's lamp::faceAllows' place)
				if( lampQ > 0.0f ){
					lampQ = lampTimes( lampQ, lampTilt( dot( wi, n ), dot( wi, gn ) ) * lampTilt( dot( d, gn ), dot( d, n ) ) );
					if( !reflected ) lampQ *= entering ? ior * ior : 1.0f / ( ior * ior );
				}
#endif
				if( causticCovered && !m.causticCaster )
					causticCovered = false;		// photons don't come this way
				if( m.photonFallback ) causticFb = true;
				if( mneeTrack ){
					if( !reflected && m.mneeGlass && mneeLen < mn::MAXV && !mneeR ){
						if( mneeLen++ == 0 ) mneeSurf = surf;
					}
					else mneeTrack = false;
				}
				specular = true;
				pdfPrev = 0.0f;
				pPrev = p;
				tShell = 0.0f;
				prevFog = false;
				d = normalize( wi );
				o = leave( p, gn, d );
				return true;
			};
#ifdef MRT_RUN_SWITCHES
			if( bounces == 0 && params.lampAll.split ) splitting = true;
#else
			if( bounces == 0 ) splitting = true;
#endif
			bool two = false;			// follow both ways (path.cc)
#ifdef MRT_MESH_JOIN
			eyeW = max3( meanBeta() );
#endif
			Both w;
			if( splitting && bounces == 0 && numWaiting < split::MAX_WAITING && depth < split::LONG ){
				const float F = glassReflectance( d, n, gn, ior, roughGlass, m.glass.blur, u, v );
				two = F < 1.0f;
				if( two && !bothWays( f3( F ), c, c2, depth, w ) ) break;
			}
			if( two && w.both ) branchNow( waiting[numWaiting], depth );		// as it is now: the way followed now starts here
			bool lost = false;
			for( int way = two && w.both ? 0 : 1; way < 2; way++ ){		// 0: the one that waits
				const bool r = ( way == 0 ) != w.reflectLast;
				if( two ) takeShare( r, w, depth );
				lost = !goOn( !two ? c : r ? -1.0f : 2.0f );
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
			// blur: a rough GGX dielectric (mrt-95), unless `gloss_cone on`
			const bool roughGlass = m.glass.blur > 0.0f && !params.glossCone;
			if( roughGlass ){
				float gw;
				if( !glassScatterRough( d, n, gn, ior, m.glass.blur, u, v, c, wi, reflected, gw ) )
					break;
				beta = beta * gw;
				scaleX( gw );
			}
			else if( !glassScatter( d, n, gn, ior, m.glass.blur, u, v, c, wi, reflected ) )
				break;
			// mrt-170 (path.cc): by way of one glass ball, off it or through it
			if( ballHere >= 0 ){ lampBall = ballHere;  lampIn = reflected ? 0 : 1;  lampOpen = !reflected;  lampD0 = d; }
			else if( lampBall >= 0 ){
				if( !lampOpen || entering || params.lamp.balls[lampBall].surf != surf || ( reflected && ++lampIn > glassjoin::MAX_IN ) ) lampBall = -1;
				else lampOpen = reflected;
			}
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
			if( mneeTrack ){
				if( !reflected && m.mneeGlass && mneeLen < mn::MAXV && !mneeR ){
					if( mneeLen++ == 0 ) mneeSurf = surf;
				}
				else mneeTrack = false;
			}
			specular = true;
			pdfPrev = 0.0f;
			pPrev = p;
			tShell = 0.0f;
			prevFog = false;
			d = normalize( wi );
			o = leave( p, gn, d );
			// Russian roulette after bounce 3
			if( depth >= 3 ){
#endif
				float q = AIM_ENDS( fmaxf_( split::least<float>( depth ), 1.0f - max3( plainBeta() ) AIM_SHARE ) );
				if( nS > 0 ){		// mrt-102 (path.cc roulette): on the lanes' mean throughput
					float cs = cw0;
					for( int j = 0; j < nS; j++ ) cs += cwX[j];
					q = AIM_ENDS( fmaxf_( split::least<float>( depth ), 1.0f - max3( plainSum() / cs ) AIM_SHARE ) );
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
		// the side the ray arrived on, read from the surface, not the relief's normal
		const bool ngFront = dot( ng, wo ) >= 0.0f;
		const float3 ns = ngFront ? n : -n;
		const float3 ngs = ngFront ? ng : -ng;
		// relief (bump, normal map): light from below the true surface is dropped and the
		//  shadow terminator softened (path.cc); no relief: 1
		//  (cloth.h: light from the far side is the sheet's too: no terminator)
		const bool relief = ( n.x != ng.x || n.y != ng.y || n.z != ng.z ) && ( walkExit || m.kind != MAT_CLOTH );
		const float cosNgNs = fmaxf_( 1e-6f, dot( ngs, ns ) );
		// a spectral scene: the colour's and F0's reflectance at the path's wavelength (spectral.h)
		const bool spec = S.on && lambda > 0.0f;
		float3 albedo = toLinear( color ), f0Lin = toLinear( m.f0 );
		if( spec ){
			const int refl = S.mat[surf].refl;		// `reflectance` / `pigment`
			albedo = f3( refl >= 0 ? curveAt( S.pool + refl, lambda ) : specReflectance( S, albedo, lambda ) );
			f0Lin = f3( specReflectance( S, f0Lin, lambda ) );
		}
		// thin film (thin_film.h): over the bare metal, or the layers' top interface
		thinfilm::Film film;
		const bool hasFilm = !walkExit && m.film && ( m.kind == MAT_METAL || m.kind == MAT_LAYERED );
		if( hasFilm ){
			float3 n3 = f3( 1.5f ), k3 = f3( 0 );		// the clearcoat's index
			if( !( m.kind == MAT_LAYERED && m.coat > 0.0f ) ){
				if( m.metal ) thinfilm::metalIndex( toLinear( m.f0 ), n3, k3 );
				else n3 = f3( m.ior );					// the plastic
			}
			film = filmAt( m, p, 1.0f, n3, k3 );
		}
		Bsdf bs;
		if( walkExit )                bs.initWalkExit( ns, wo );
		else if( m.kind == MAT_HAIR ) bs.initHair( m, hairT, n, wo, strandSigma( m, h ) );
		else if( m.kind == MAT_CLOTH ) bs.initCloth( albedo, ns, wo, m.clothF );
		else                          bs.init( m, albedo, f0Lin, p, ns, wo, hasFilm ? &film : nullptr, params.glossCone != 0,
		                                       params.layersWeighted != 0, params.shadingPhong != 0,
		                                       params.lobeTables, maps.rough, maps.spec, maps.bumpVar );
#ifdef MRT_GLOSS_LIGHTS
		// not where no bounce follows: the samples would bring light that the bounces never do
		bs.setMirrorLights( MRT_ROUGH_ON && !( bounces >= maxBounces || depth + 1 >= maxVertices ) );
#endif
		// mrt-102: each secondary's kd and F0 at its wavelength (lane 0's: bs.kd, bs.f0). The
		//  Phong base's colour and a bare metal's Fresnel depend on it; the rest (hair, the
		//  walk's exit, the film, built from the RGB f0) is lambda-free and reuses lane 0's f
		const bool laneSurf = spec && !walkExit && ( m.kind == MAT_PHONG || m.kind == MAT_CLOTH || ( m.kind == MAT_METAL && !hasFilm ) );
		float3 kdX[3], f0X[3], kflX[3];
		float lamSX[3], flRatioX[3];
		for( int j = 0; j < nS; j++ ){
			kdX[j] = bs.kd;  f0X[j] = bs.f0;  kflX[j] = f3( 0 );
			lamSX[j] = 0.0f;  flRatioX[j] = 0.0f;
			if( !laneSurf ) continue;
			if( m.kind == MAT_METAL ){
				f0X[j] = f3( specReflectance( S, toLinear( m.f0 ), lamX[j] ) );
				continue;
			}
			const int refl = S.mat[surf].refl;
			const float3 a = f3( refl >= 0 ? curveAt( S.pool + refl, lamX[j] ) : specReflectance( S, toLinear( color ), lamX[j] ) );
			kdX[j] = mul( a, f3( 1.0f - bs.R.x, 1.0f - bs.R.y, 1.0f - bs.R.z ) );
		}

		// subsurface: its share of the diffuse. The random walk (default) takes it at every
		//  vertex, as a lobe of the bounce; the profile its share of the first hit's direct light
		const float sssShare = ( !walkExit && m.sss > 0.0f && m.kind != MAT_LAYERED && m.kind != MAT_HAIR
				&& ( m.sssWalk || rdepth == 0 ) ) ? m.sss : 0.0f;
		const float dShare = 1.0f - sssShare;
		// a fluorescent dye on a diffuse surface (spectral.h): the base reflects 1 - a(lambda)
		//  of the light (kd), and the dye gives out F(lambda) (kfl) of the light at shorter
		//  wavelengths, read at lamS (one wavelength drawn for the light samples here)
		const GpuFluor* fl = ( !walkExit && spec && m.kind == MAT_PHONG && S.mat[surf].fluor >= 0 ) ? &S.fluors[S.mat[surf].fluor] : nullptr;
		float3 kfl = f3( 0 );
		float src = 1.0f, srcX[3] = { 1.0f, 1.0f, 1.0f };		// mrt-185: the draw's weight
		float lamS = 0.0f, flRatio = 0.0f;		// flRatio: an RGB source at lamS, W(lamS) / W(lambda)
		if( fl ){
			bs.kd = bs.kd * ( 1.0f - fluorAbsorb( S, *fl, lambda ) );
			float u1, u2;
			ps.sample2D( depth, PSLOT_FLUOR, u1, u2 );
			lamS = fluorSource( S, *fl, u1, lambda, src );
			if( lamS > 0.0f ){
				kfl = ( f3( 1 ) - bs.R ) * fluorReemission( S, *fl, lambda );
				flRatio = specWhite( S, lamS ) / specWhite( S, lambda ) * src;
			}
			// mrt-102: the secondaries' dye, from the same draw u1
			for( int j = 0; j < nS; j++ ){
				kdX[j] = kdX[j] * ( 1.0f - fluorAbsorb( S, *fl, lamX[j] ) );
				lamSX[j] = fluorSource( S, *fl, fl->draw >= 0 ? optics::heroU( u1, j + 1 ) : u1, lamX[j], srcX[j] );
				if( lamSX[j] > 0.0f ){
					kflX[j] = ( f3( 1 ) - bs.R ) * fluorReemission( S, *fl, lamX[j] );
					flRatioX[j] = specWhite( S, lamSX[j] ) / specWhite( S, lamX[j] ) * srcX[j];
				}
			}
			const float aR = mean3( bs.R );
			bs.aD = mean3( bs.kd + kfl );
			bs.pMirror = aR <= 0.0f ? 0.0f : bs.aD <= 0.0f ? 1.0f : clampf( aR / ( aR + bs.aD ), 0.05f, 0.95f );
			if( bs.ggxSpec ) bs.setSpecPick();
		}
		// mrt-102: the diffuse's pick by the lanes' mean albedo, one pdf for all of them (path.cc)
		if( nS > 0 && m.kind == MAT_PHONG ){
			float aD = mean3( bs.kd + kfl );
			for( int j = 0; j < nS; j++ ) aD += mean3( kdX[j] + kflX[j] );
			bs.aD = aD / ( nS + 1 );
			const float aR = mean3( bs.R );
			bs.pMirror = aR <= 0.0f ? 0.0f : bs.aD <= 0.0f ? 1.0f : clampf( aR / ( aR + bs.aD ), 0.05f, 0.95f );
			if( bs.ggxSpec ) bs.setSpecPick();
		}
		auto evalF = [&]( float3 wi ) -> float3 {
			const float3 f = bs.evalF( wi, dShare );
			return relief ? f * reliefTerminator( ngs, ns, cosNgNs, wi ) : f;
		};

#ifdef MRT_LAMP_ALL
#include "lamp_here.cuh"
#include "merge_here.cuh"
		// mrt-180 (path.cc): and is this the last surface before a lamp for one, so that the light samples
		//  share with it? Not where the camera sees it first (lamp_paths.h)
		float lampHere = 0.0f;
		if( walkExit ) lampHere = walkLook ? 0.0f : walkQ;		// (walkLook: as where the camera sees it first)
		else if( !lampSeenHere ) lampHere = lampOn;
		if( lampHere > 0.0f && farAsk ){
			const float q = farSeen();
			lampOn *= q;  lampPc *= q;  lampQ *= q;  walkQ *= q;  lampHere *= q;
		}
#endif

		////////// direct light //////////
		// mrt-116: in a continuation callable (__continuation_callable__direct above, SBT callable 1)
		DirectIn din;
		din.bs = &bs;  din.ps = &ps;  din.fl = fl;
		din.p = p;  din.gn = gn;  din.ns = ns;  din.ngs = ngs;  din.kfl = kfl;
		din.cosNgNs = cosNgNs;  din.dShare = dShare;  din.lambda = lambda;  din.lamS = lamS;  din.flRatio = flRatio;  din.src = src;
		din.depth = depth;  din.rdepth = rdepth;  din.skip = skip;  din.nS = nS;
		din.x1 = bounces == 0;
		din.last = bounces >= maxBounces || depth + 1 >= maxVertices;
		din.relief = relief;  din.laneSurf = laneSurf;
		din.glowWhole = sssShare > 0.0f && !m.sssWalk;
#ifdef MRT_LAMP_ALL
		din.lampHere = din.last ? 0.0f : lampHere;		// (the last vertex: no bounce, no lamp path)
		din.lampG = walkExit ? walkG : lampG;
		din.lampSurf = walkExit ? -1 : surf;
		// mrt-179 (path.cc): light that no lamp path shares is the bounce's alone: aimed by the lamp paths
		int aim = -1;
		if( params.aim.on && !din.last && m.kind == MAT_PHONG && !fl && !( sssShare > 0.0f && !walkExit ) && bs.aD > 0.0f && params.caustics.n <= 0 ){
			if( farAsk ){
				const float q = farSeen();
				lampOn *= q;  lampPc *= q;  lampQ *= q;
			}
			if( !( walkExit ? walkQ > 0.0f : lampOn > 0.0f || lampPc > 0.0f ) ) aim = aimRoot( p );
		}
		din.aim = aim;
#endif
		for( int j = 0; j < 3; j++ ){
			din.lamX[j] = lamX[j];
			if( j >= nS ) continue;
			din.lamSX[j] = lamSX[j];  din.flRatioX[j] = flRatioX[j];  din.srcX[j] = srcX[j];
			din.kdX[j] = kdX[j];  din.f0X[j] = f0X[j];  din.kflX[j] = kflX[j];
		}
		DirectOut dout;
		optixContinuationCall<void, const DirectIn*, DirectOut*>( 1, &din, &dout );
		float3 direct = dout.direct;
		float3 directX[3] = { dout.directX[0], dout.directX[1], dout.directX[2] };		// the secondaries'
		if( sssShare > 0.0f && !m.sssWalk ){
			// mrt-102: lambda-free here (the RGB albedo), every lane's
			const float3 Ess = calcSubsurface( m, surf, p, n, toLinear( color ), ps, ps.stratify && depth == 0, h, d );
			direct += Ess * sssShare;
			for( int j = 0; j < nS; j++ ) directX[j] += Ess * sssShare;
		}
		if( nS == 0 ) addRadiance( L, mul( beta, direct ), rdepth );
		else{
			float3 c = mul( beta, direct ) * cw0;
			for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], directX[j] ) * cwX[j];
			addRadiance( L, c, rdepth );
		}
		if( M.numGrids > 0 && dout.glowPdfB >= 0.0f ){		// mrt-167, `aim_at_glow`
			GpuGlowRay r;
			r.p = p;  r.o = leave( p, gn, dout.glowWi );  r.wi = dout.glowWi;
			r.f = mul( beta, dout.glowF );
			if( nS > 0 ){
				r.f = r.f * cw0;
				for( int j = 0; j < nS; j++ ) r.f += mul( betX[j], dout.glowFX[j] ) * cwX[j];
			}
			r.pdfB = dout.glowPdfB;  r.depth = rdepth;  r.skip = skip;
			L = aimGlow( r, glowNow, numGlow, ps, L );
		}

		// the caustic map, at the path's first diffuse vertex (not clamped: it is smooth)
		bool causticHere = false;
		if( params.caustics.n > 0 && !causticLooked && !walkExit && m.kind == MAT_PHONG && bs.aD > 0.0f ){
			causticLooked = causticHere = true;
			const float3 E = causticIrradiance( params.caustics, p, ns );
			if( sum3( E ) > 0.0f && nS == 0 )
				addRadiance( L, mul( beta, mul( bs.kd, E ) ) * ( dShare * INV_PI * ( bs.ggxSpec ? ( 1.0f - bs.Eo ) * bs.shK : 1.0f ) ), 0 );		// path.cc: ( 1 - sss ) / pi
			else if( sum3( E ) > 0.0f ){		// mrt-102: each lane's kd (path.cc kdK)
				float3 c = mul( beta, mul( bs.kd, E ) ) * cw0;
				for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], mul( kdX[j], E ) ) * cwX[j];
				addRadiance( L, c * ( dShare * INV_PI * ( bs.ggxSpec ? ( 1.0f - bs.Eo ) * bs.shK : 1.0f ) ), 0 );
			}
		}

#ifndef MRT_LAMP_ALL
#include "lamp_here.cuh"		// mrt-160: can a lamp path come here?
#endif

		// traced caustics: the chains through glass or a mirror to the lights
		const bool mneeHere = params.mneeOn && !walkExit && m.kind == MAT_PHONG && !fl && bs.aD > 0.0f;
		if( mneeHere ){
			// per light, the callable (mnee.cuh) finds the chains; the BSDF is ours
			MneeIn in;
			in.p = p;  in.gn = ngs;  in.lambda = lambda;  in.time = ps.time;
			ps.sample2D( depth, PSLOT_MNEE, in.u, in.v );		// the light point
			ps.sample2D( depth, PSLOT_MNEE_B, in.um, in.ug );	// mirror pick, glass-object pick
			ps.sample2D( depth, PSLOT_MNEE_C, in.ua, in.ub );	// the glass seed's direction
			in.lamS = lambda;  in.lamFac = f3( 1 );
			if( params.mneeDisp && lambda <= 0.0f ){		// mrt-108: dispersive glass, an RGB path
				float ul, unused;
				ps.sample2D( depth, PSLOT_MNEE_D, ul, unused );
				in.lamS = sampleWavelength( params.lambdaW, params.lambdaCdf, ul, in.lamFac );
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
#ifdef MRT_MESH_JOIN
				in.lampAsk = farAsk;
#endif
				if( params.numMneeGlass > 0 && !( lampShares && in.lampK >= 2 && params.lamp.allGlass && dot( lampG, bs.ns ) > 0.999999f
#ifdef MRT_MESH_JOIN
						&& !farAsk
#endif
						) ){		// mrt-156: the callable's light point and glass pick
					float3 y = Lt.position, ny;
					float area;
					if( lightIsArea( Lt ) ) y = lightSurfacePoint( Lt, in.u, in.v, ny, area );
					in.glass = mneeTakes( Lt, mneeFrom, y, min( params.numMneeGlass - 1, (int)( in.ug * params.numMneeGlass ) ) );
				}
				if( !in.glass && params.numMneeMirrors <= 0 ) continue;
				MneeOut out;
#ifdef MRT_MESH_JOIN
				const Rng rng0 = ps.rng;
#endif
				optixContinuationCall<void, const MneeIn*, Rng*, MneeOut*>( 0, &in, &ps.rng, &out );
#ifdef MRT_MESH_JOIN
				if( out.ask ){		// (again, from the same random numbers, now that it is known)
					const float q = farSeen();
					lampOn *= q;  lampPc *= q;  lampQ *= q;
					if( !( q > 0.0f ) ) in.lampG = f3( 0 );
					in.lampAsk = false;
					ps.rng = rng0;
					optixContinuationCall<void, const MneeIn*, Rng*, MneeOut*>( 0, &in, &ps.rng, &out );
				}
#endif
				for( int i = 0; i < out.n; i++ ){
					const float3 f = evalF( out.wi[i] );
					if( !( sum3( f ) > 0.0f ) ) continue;
					const float3 c = mul( f, out.w[i] );
					if( isfinite( c.x + c.y + c.z ) ) E += c;
				}
			}
			if( sum3( E ) > 0.0f )
				addRadiance( L, mul( beta, E ), rdepth );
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
		if( sssShare > 0.0f && m.sssWalk && bs.kind != MAT_METAL && c >= bs.pMirror && !bs.specPicked( c )
				&& ps.rng.uniform() < sssShare ){
			terminateSecondary();		// mrt-102: the walk depends on the albedo
			float3 pi, ni, gi, T;
#ifdef MRT_LAMP_WAX
			SssEnds e;
			if( !sssWalk( m, surf, h, p, ngs, albedo, ps, pi, ni, gi, T, &e ) )
				break;		// absorbed inside
#ifdef MRT_MESH_JOIN
			if( eyeFar ) lampPc = 0.0f;		// (not through the glass)
#endif
			if( lampFirst && lampPc > 0.0f && ( params.lamp.surf[surf].bits & LAMP_WAX ) ){		// mrt-173: seen directly (not in a ball), a lamp path may bring this light too
				walkQ = lamp::walkSeen( lampPc, sssShare * ( 1.0f - lampPick( m, bs ) ), -dot( e.in, ngs ), -dot( e.in, lampG ) );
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
			// mrt-193 (path.cc waxLook): seen through glass alone, where the look was made (lookRad: there both
			//  branches above did nothing, lampPc is 0 and lampOn was never set). The lamp paths' hits near where the
			//  walk comes out are merged there (merge_here.cuh). walkQ: a matt surface's lampOn after its look, 1 x
			//  1 / (pi rad^2); the walk itself is in the camera's path up to there, which the look and the bounce share
			if( lookRad > 0.0f && ( params.lamp.surf[surf].bits & LAMP_EVEN ) ){
				walkLook = true;
				walkQ = lookSeen;
				walkG = gi;
			}
#endif
#else
			if( !sssWalk( m, surf, h, p, ngs, albedo, ps, pi, ni, gi, T ) )
				break;		// absorbed inside
#endif
			// T stands in for albedo in bs.kd: the walk gets the (1 - R) the mirror
			//  leaves, and a fluorescent dye's 1 - a(lambda), as kd (path.cc)
			float3 kR = f3( 1 ) - bs.R;
			if( fl ) kR = kR * ( 1.0f - fluorAbsorb( S, *fl, lambda ) );
			beta = mul( mul( beta, T ), kR ) / ( 1.0f - bs.pMirror );
			if( bs.ggxSpec )		// the diffuse's albedo under the GGX lobe, over its pick
				beta = beta * ( ( 1.0f - bs.Eo ) * bs.shK / ( 1.0f - bs.pS ) );
			if( max3( beta ) <= 0.0f ) break;
			p = pi;
			gn = gi;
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
#ifdef MRT_LAMP_ALL
		BounceSample b;
		float3 aimX[3];
		const bool aimGo = aim >= 0 && c >= bs.pMirror;
		if( aimGo ){
			// mrt-179 (path.cc aimedAt): half by the tree, half as the surface would, and the weight of both
			if( bounces > 0 ){		// a later one ends by the surface's colour
				const float on = clampf( bs.aD + ( bs.ggxSpec ? bs.pS : 0.0f ), 0.05f, 0.95f );
				if( c2 >= on ) break;
				beta = beta / on;
				scaleX( 1.0f / on );
			}
			const int rays = bs.pMirror <= 0.0f && !fanned ? AIM_RAYS : 1;
			const unsigned long long own = ps.branch;
			b.ok = false;  b.specular = false;  b.countsBounce = true;  b.diffuse = true;  b.dScale = 1.0f;
			b.cosH = b.gRatio = 0.0f;
			for( int i = 0; i < rays; i++ ){
				float ui = u, vi = v;
				if( i ){
					ps.branch = split::name( own, depth + 1024 * i );
					ps.sample2D( depth, PSLOT_BSDF, ui, vi );
				}
				float cc = rays > 1 ? ( i + c ) / rays : ( c - bs.pMirror ) / ( 1.0f - bs.pMirror );
				float3 wi;
				if( cc < AIM_ALPHA ) wi = aimSample( aim, ui, vi );
				else{
					cc = ( cc - AIM_ALPHA ) / ( 1.0f - AIM_ALPHA );
					const BounceSample s = bs.sample( d, ui, vi, fminf_( bs.pMirror + cc * ( 1.0f - bs.pMirror ), 0.9999999f ) );
					if( !s.ok || s.specular ) continue;
					wi = s.wi;
				}
				if( !( dot( wi, ns ) > 0.0f ) ) continue;
				const float pdf = aimMix( bs, aim, wi );
				if( !( pdf > 0.0f ) ) continue;
				const float3 f = evalF( wi ) / ( pdf * rays );
				float3 fX[3];
				for( int j = 0; j < 3; j++ ){
					fX[j] = f;
					if( j >= nS || !laneSurf ) continue;
					const float3 kd0 = bs.kd, f00 = bs.f0;
					bs.kd = kdX[j];  bs.f0 = f0X[j];
					fX[j] = evalF( wi ) / ( pdf * rays );
					bs.kd = kd0;  bs.f0 = f00;
				}
				if( i ){
					typename Fan::Ray& r = fan->ray[fanLeft++];
					r.wi = wi;  r.pdf = pdf;  r.name = i;
					r.beta = mul( beta, f );
					for( int j = 0; j < 3; j++ ) r.betX[j] = mul( betX[j], fX[j] );
					continue;
				}
				b.ok = true;  b.wi = wi;  b.pdf = pdf;  b.weight = f;
				for( int j = 0; j < 3; j++ ) aimX[j] = fX[j];
			}
			ps.branch = own;
			if( rays > 1 ){
				branchNow( fan->at, depth );
				fan->at.o = fan->at.pPrev = p;
				fan->at.tShell = 0.0f;
				fan->at.rd = noDiff();
				fan->gn = gn;  fan->bounces = bounces + 1;  fan->mnee = mneeHere;
				fanned = true;
			}
		}
		else b = bs.sample( d, u, v, c );
#else
		const BounceSample b = bs.sample( d, u, v, c );
#endif
		if( !b.ok ) break;
		if( fl && b.diffuse && nS > 0 ){
			// mrt-102: picked by the lanes' summed albedos (path.cc); the dye's light goes on
			//  in the hero alone
			float ul, uw;
			ps.sample2D( depth, PSLOT_FLUOR_B, ul, uw );
			float sKd = mean3( bs.kd ), sKfl = mean3( kfl );
			for( int j = 0; j < nS; j++ ){ sKd += mean3( kdX[j] );  sKfl += mean3( kflX[j] ); }
			const float pE = sKd / ( sKd + sKfl );
			if( bs.ggxSpec ){ beta = beta * b.dScale;  scaleX( b.dScale ); }
			if( ul < pE ){
				beta = mul( beta, bs.kd ) / ( pE * ( 1.0f - bs.pMirror ) );
				for( int j = 0; j < nS; j++ ) betX[j] = mul( betX[j], kdX[j] ) / ( pE * ( 1.0f - bs.pMirror ) );
			}
			else{
				terminateSecondary();
				float moved;
				const float ls = fluorSource( S, *fl, uw, lambda, moved );
				if( ls <= 0.0f ) break;
				moved = specWhite( S, ls ) / specWhite( S, lambda ) * moved;
				beta = mul( beta, kfl ) * ( moved
					/ ( ( 1.0f - pE ) * ( 1.0f - bs.pMirror ) ) );
				if( lampDrawn ) plain0 = plain0 / moved;
				lambda = ls;
			}
		}
		else if( fl && b.diffuse ){
			// the diffuse bounce: the base's reflection or the dye's light, picked by their
			//  albedos; the dye's comes from a shorter wavelength, where the path goes on
			float ul, uw;
			ps.sample2D( depth, PSLOT_FLUOR_B, ul, uw );
			const float pE = mean3( bs.kd ) / ( mean3( bs.kd ) + mean3( kfl ) );
			if( bs.ggxSpec ) beta = beta * b.dScale;		// the coupled diffuse over its pick
			if( ul < pE )
				beta = mul( beta, bs.kd ) / ( pE * ( 1.0f - bs.pMirror ) );
			else{
				float moved;
				const float ls = fluorSource( S, *fl, uw, lambda, moved );
				if( ls <= 0.0f ) break;
				moved = specWhite( S, ls ) / specWhite( S, lambda ) * moved;
				beta = mul( beta, kfl ) * ( moved
					/ ( ( 1.0f - pE ) * ( 1.0f - bs.pMirror ) ) );
				if( lampDrawn ) plain0 = plain0 / moved;
				lambda = ls;
			}
		}
		else{
			beta = mul( beta, b.weight );
			// mrt-102: the secondaries' weight for the same bounce: a diffuse's kd and a bare
			//  metal's Fresnel at their wavelengths; the other lobes' are lambda-free
			for( int j = 0; j < nS; j++ )
#ifdef MRT_LAMP_ALL
				if( aimGo ) betX[j] = mul( betX[j], aimX[j] );
				else
#endif
				betX[j] = mul( betX[j], !laneSurf ? b.weight : b.diffuse ? kdX[j] / ( 1.0f - bs.pMirror ) * b.dScale
					: ( bs.kind == MAT_METAL && !bs.hasFilm ) ? ggx::schlick( f0X[j], b.cosH ) * b.gRatio : b.weight );
		}
		prevFog = false;
#ifdef MRT_GLOSS_LIGHTS
		prevRough = bs.mirrorA > 0.0f;
#endif
		prevX1 = bounces == 0;		// (before its own bounce is counted, below)
		pdfPrev = b.pdf;
		specular = b.specular;
		if( b.countsBounce ) bounces++;
#ifdef MRT_LAMP_WAX
		if( walkQ > 0.0f ){		// mrt-173: the matt bounce where a walk came out
			lampQ = dot( b.wi, walkG ) > 0.0f ? walkQ : 0.0f;
			lampFirst = lampGl = false;
#ifdef MRT_LAMP_ALL
			lampDeep = !walkLook;  lampCos = dot( ns, b.wi );  lampDens = 1.0f;		// (walkLook: as where the camera sees it first)
			lampQ *= lampTilt( lampCos, dot( b.wi, walkG ) );
#endif
		}
		else
#endif
		if( lampSeenHere || lampQ > 0.0f ){		// mrt-160: after a sharp mirror (not the first vertex), or as matt
			if( !b.specular ) lampQ = lampPc > 0.0f ? lampPc * lampSeen( m, bs, b.wi ) : lampOn;
			else if( lampSeenHere || !lampOk || m.gloss > 0.0f || m.photonFallback ) lampQ = 0.0f;
			if( dot( b.wi, lampG ) <= 0.0f ) lampQ = 0.0f;
			lampFirst = lampGl = false;
#ifdef MRT_LAMP_ALL
			lampQ *= lampTilt( dot( ns, b.wi ), dot( b.wi, lampG ) );
			if( b.specular ){
				if( m.kind != MAT_PHONG ) lampQ = 0.0f;
				lampQ *= lampTilt( dot( wo, lampG ), dot( wo, ns ) );
				lampGl = lampQ > 0.0f;
			}
			else{
				lampDeep = !lampSeenHere;  lampCos = dot( ns, b.wi );
				lampDens = lampDeep && lampQ > 0.0f ? lampSeen( m, bs, b.wi ) : 1.0f;
			}
#endif
		}
#ifdef MRT_LAMP_ALL
		if( aimGo ){ lampQ = 0.0f;  lampFirst = lampGl = lampDeep = false;  aimed = true; }		// mrt-179: no lamp path shares it
		else if( !b.specular ) aimed = false;
#endif
		lampBall = -1;		// always: what was met may stand in the ball
#if defined( MRT_MESH_JOIN ) && defined( MRT_LAMP_ALL )
		// mrt-193 (path.cc eyeMirror): a sharp mirror share is glass to the look: the next surface that is neither
		//  merges the lamp paths' hits. The path's length goes on through it
		//  The lamp images' points go by it as well (lamp_image.h), where its chance is the material's own: pointsGo, and k as theirs
		//  (mesh_join.cuh imageRay): the chance of this share and that of going on with this throughput. 0: no point goes this way
		if( b.specular && !b.countsBounce && m.kind == MAT_PHONG && eyeWas >= 0 && ( eyeWas & ( EYE_MIRROR - 1 ) ) < IMAGE_FAR ){
			const bool pointsGo = params.lampSeen.on && params.lampSeen.mirror && ( params.lamp.surf[surf].bits & LAMP_IMAGE_MIRROR );
			if( params.merge.hits || pointsGo ){
				eyeLen = ( eyeWas + 1 ) | EYE_MIRROR;  eyeDist += tHit;
				eyeK = pointsGo ? split::alongMirror( eyeK, bs.pMirror, max3( meanBeta() ), depth, splitting ) : 0.0f;
			}
		}
#endif
		if( b.specular ){		// the mirror lobe: a chain's R vertex, or not a chain
			if( mneeTrack ){
				if( mneeLen == 0 && !b.countsBounce && m.kind == MAT_PHONG && m.mneeMirror && !relief && !walkExit ){ mneeLen = 1;  mneeR = true; }
				else mneeTrack = false;
			}
		}
		else{		// a new start for a manifold chain (or none)
			mneeTrack = mneeHere;
			mneeLen = 0;
			mneeR = false;
		}
		if( m.kind != MAT_PHONG )
			causticCovered = false;
		else if( b.specular ){
			if( causticCovered && !m.causticCaster ) causticCovered = false;	// photons don't come this way
			if( m.photonFallback ) causticFb = true;
		}
		else if( !b.diffuse )
			causticCovered = false;		// the GGX lobe: photons don't come this way
		else{
			causticCovered = causticHere;
			causticFb = false;
		}
#ifdef MRT_LAMP_ALL
		if( relief && !aimGo ){		// (in evalF)
#else
		if( relief ){
#endif
			const float g = reliefTerminator( ngs, ns, cosNgNs, b.wi );
			if( g <= 0.0f ) break;		// into the surface: lost
			beta = beta * g;
			scaleX( g );
		}
		// mrt-102: a dead hero goes on while a secondary lives (path.cc deadAll)
		bool deadX = true;
		for( int j = 0; j < nS; j++ ) if( max3( betX[j] ) > 0.0f ) deadX = false;
		if( max3( beta ) <= 0.0f && deadX ) break;
		pPrev = p;
		tShell = 0.0f;
		// texture filtering: a perfect mirror carries the differentials; any other bounce drops them
		if( b.specular && !b.countsBounce )
			rd = tfTransfer( rd, th, p, ns, ngFront ? 1.0f : -1.0f, []( float3 dd, float3 nv, float3& out ){
				out = dd - nv * ( 2.0f * dot( dd, nv ) );
				return true;
			} );
		else
			rd = noDiff();
		o = leave( p, gn, b.wi );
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
			const float q = AIM_ENDS( fmaxf_( b.specular ? split::least<float>( depth ) : 0.05f, 1.0f - max3( plainSum() / w ) AIM_SHARE ) );
			if( c2 < q ) break;
			beta = beta / ( 1.0f - q );
			for( int j = 0; j < nS; j++ ) betX[j] = betX[j] / ( 1.0f - q );
		}
		else if( depth >= 3 ){
			const float q = AIM_ENDS( fmaxf_( b.specular ? split::least<float>( depth ) : 0.05f, 1.0f - max3( plainBeta() ) AIM_SHARE ) );
			if( c2 < q ) break;
			beta = beta / ( 1.0f - q );
		}
#ifdef MRT_GLASS_SPLIT
		over = false;
		} while( false );
		if( !over ) continue;
		if( camSplit && !splitDone ) *camSplit += L;
#ifdef MRT_LAMP_ALL
		if( fanLeft > 0 ){		// mrt-179 (path.cc): the next ray of the fan
			const typename Fan::Ray& r = fan->ray[--fanLeft];
			take( fan->at );
			ps.branch = split::name( fan->at.name, fan->at.depth + 1024 * r.name );
			o = leave( fan->at.o, fan->gn, r.wi );
			d = r.wi;
			beta = r.beta;
			for( int j = 0; j < 3; j++ ) betX[j] = r.betX[j];
			depth = fan->at.depth;
			if( camSplit && !splitDone ) *camSplit = *camSplit - L;
			bounces = fan->bounces;
			specular = false;
			pdfPrev = r.pdf;
			prevFog = false;
			prevX1 = fan->bounces == 1;
#ifdef MRT_GLOSS_LIGHTS
			prevRough = false;
#endif
			skip = -1;
			causticCovered = causticFb = false;
			mneeTrack = fan->mnee != 0;
			mneeR = false;
			mneeLen = 0;
			lampFirst = lampGl = lampDeep = false;
			lampBall = -1;
			lampQ = 0.0f;
			eyeLen = -1;
			eyeFar = farAsk = false;
			aimed = fanned = true;
			continue;
		}
		aimed = fanned = false;
#endif
		if( numWaiting == 0 ) break;
		// the next branch, from the glass where it was left (path.cc)
		const Branch& next = waiting[--numWaiting];
		take( next );
		if( lampDrawn ) plain0 = specPlain( S, lambda );
		depth = next.depth;
		if( camSplit && !splitDone ) *camSplit = *camSplit - L;
		bounces = 0;
		specular = true;
		pdfPrev = 0.0f;
		prevFog = false;
		skip = -1;
		causticCovered = causticFb = false;
		mneeTrack = mneeR = false;
		mneeLen = 0;
		lampFirst = lampGl = false;
		lampQ = 0.0f;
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
	r.seed( params.seed, pixel, 0 );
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
	//  share (wMis), the hero's alone (wHero), the stars' part of a directly seen
	//  emitter (wSkip) and the stars themselves
	float3 wHero, wMis, wSkip, stars;
	// mrt-102 (mray.cc samplePixel): a spectral scene's four wavelengths as path lanes
	//  (n = 1: the hero alone, as before)
	CamLanes lanes;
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
//  wavelength the film point whose ray reaches it; its PSF density in the tail over the
//  draw's density
//  (a template on the raygen's GLARE only so that each raygen has its own copy: a
//  second call site could change how it is inlined into the stars' raygen, mrt-92)
template<bool GLARE>
#ifdef MRT_CAMERA_AIM
static __device__ float3 starNee( const float* rect, float fx0, float fy0, const float* lams, const float* lbs, float u, float v, PixelSampler& ps ){
#else
static __device__ float3 starNee( float fx0, float fy0, const float* lams, const float* lbs, float u, float v, PixelSampler& ps ){
#endif
	const GpuCamera& cam = params.cam;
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
	const bool box = params.camAim.psfSums != nullptr;		// mrt-186 (mray.cc starNee)
	const optics::V3<float> pr = optics::sampleExitPupil<float>( L, box ? 0.5f * ( rect[0] + rect[2] ) : fx0,
		box ? 0.5f * ( rect[1] + rect[3] ) : fy0, u, v, area0 );
#else
	const optics::V3<float> pr = optics::sampleExitPupil<float>( L, fx0, fy0, u, v, area0 );
#endif
	auto V = []( float3 a ){ return optics::v3<float>( a.x, a.y, a.z ); };
	optics::LensFrame<float> F;
	// relative to the eye: float keeps its precision far from the origin
	F.eye = optics::v3<float>( 0, 0, 0 );  F.U = V( cam.U );  F.V = V( cam.V );  F.W = V( cam.W );
	F.unitsPerMm = 1.0f / L.mmPerUnit;  F.pupilZ = L.pupilZ;
	const optics::PsfView P = { cam.psfRow, cam.psfCol, cam.psfN, cam.psfPerUnit };
	float3 out = f3( 0 );
	for( int k = 0; k < optics::HERO_N; k++ ){
		float fx, fy, jac;
		optics::V3<float> ow, dw, o2, d2;
		if( !optics::solveFilmFor<float>( L, F, V( y - cam.eye ), V( ny ), pr.x, pr.y, lams[k], fx0, fy0, fx, fy, ow, dw, jac ) )
			continue;
#ifdef MRT_CAMERA_AIM
		const float pd = optics::psfTail<float>( P, cam.kPsf, lams[k], (float)optics::STAR_CORE, fx0, fy0, fx, fy, box );
#else
		const float pd = optics::psfTail<float>( P, cam.kPsf, lams[k], (float)optics::STAR_CORE, fx0, fy0, fx, fy );
#endif
		if( !( pd > 0.0f ) ) continue;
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
		const float w = pd * optics::filmWeight<float>( L, fx, fy, pr.x, pr.y ) * area0 / ( pA * jac ) / optics::HERO_N;
		out = out + f3( E.x * lbs[3 * k] * w, E.y * lbs[3 * k + 1] * w, E.z * lbs[3 * k + 2] * w );
	}
	return out;
}
//  STARS: the stars' next-event estimation (starNee) is compiled in. Only the stars'
//  raygen (__raygen__renderStars) has it: inlined into the plain one it changed the
//  compiler's choices elsewhere, and old scenes moved by a level (mrt-85)
//  GLARE (mrt-92): the veiling glare's draw is compiled in, for the same reason (the
//  glare raygens); its scatter is the caller's, after the ink lines (glareCamera)
template<bool STARS, bool GLARE>
static __device__ typename CamOf<GLARE>::T cameraSample( unsigned px, unsigned py, PixelSampler& ps ){
	const GpuCamera& cam = params.cam;
	int cell = 0, slice = 0;
#ifdef MRT_CAMERA_AIM
	// (the first pass may take more samples than the grid has cells)
	if( !params.noiseMode ) samplePlan( ps.pixel, params.camAim.hits ? params.sampleIndex % ( params.nGrid * params.nGrid ) : params.sampleIndex, cell, slice );
#else
	if( !params.noiseMode && !BLOCKS_ON ) samplePlan( ps.pixel, params.sampleIndex, cell, slice );
#endif
	// mrt-197 (mray.cc samplePixel): a pixel of its own count has no n x n cells: the noise target's points
	const int n = params.nGrid, nSqrd = n * n;
	const double ss = 1.0 / n;
	double x, y;
	if( params.noiseMode || BLOCKS_ON ){		// mray.cc noise-target sampling: the sub-pixel point from DIM_PIXEL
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
	const double jitter = ps.rng.uniformD();
	double time = ( jitter + slice ) / nSqrd;
	if( ps.stratify && !params.whitted && nSqrd > 1 ) time = ps.shutterTimeStratified( jitter );
	if( params.noiseMode || BLOCKS_ON ) time = ps.stratify ? ps.shutterTimeStratified( jitter ) : jitter;
	ps.time = (float)time;
	// mrt-76: the camera's wavelength (traced lens, diffraction), then the traced lens.
	//  mrt-85: four of them, the hero's u rotated by quarters (camera_optics.h)
	r.lambda = 0.0f;  r.lbeta = f3( 1 );  r.weight = 1.0f;
	r.wHero = r.wMis = f3( 1 );  r.wSkip = r.stars = f3( 0 );
	r.lanes.n = 1;
	float lams[optics::HERO_N], lbs[3 * optics::HERO_N];
	// mrt-102 (mray.cc camLanes): a spectral scene's path lanes, each wavelength's share
	//  of wMis (heroLens's wLane); lane k's contribution weight wLane[k] / the lens's
	//  weight (which stays outside), so the lanes' sum is wMis's estimator
	const bool camLanes = cam.pickLambda && !cam.hero && params.spectralLanes > 1;
	float wLane[optics::HERO_N] = { 0.0f, 0.0f, 0.0f, 0.0f };
	auto setLanes = [&](){
		if( !camLanes || r.weight <= 0.0f || !( wLane[1] > 0.0f || wLane[2] > 0.0f || wLane[3] > 0.0f ) ) return;
		r.lanes.n = optics::HERO_N;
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
			if( camLanes ) u = optics::heroStratU( u, v );
		}
		else u = (float)ps.rng.uniformD();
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
#else
		if( STARS && cam.stars && !glScat ) r.stars = starNee<GLARE>( fx0, fy0, lams, lbs, u, v, ps );
#endif
		optics::V3<float> lo, ld;
		float w, wh[3], wm[3], ws[3];
		if( !optics::heroLens<float>( cam.lens, cam.diffract ? &psfView : nullptr, cam.kPsf, fx0, fy0, rect, lams, lbs,
				u, v, su, sv, lo, ld, w, wh, wm, cam.stars && !glScat ? (float)optics::STAR_CORE : 0.0f, ws,
				camLanes ? wLane : nullptr
#ifdef MRT_CAMERA_AIM
				, params.camAim.psfSums
#endif
				) ){
			r.weight = 0.0f;		// the lens blocks it: vignetting (the stars stay)
#ifdef MRT_CAMERA_AIM
			if constexpr( GLARE ) r.stars = r.stars * r.glW;
#endif
			r.diff = noDiff();
			return r;
		}
		r.weight = w;
		setLanes();
		r.wHero = f3( wh[0], wh[1], wh[2] );  r.wMis = f3( wm[0], wm[1], wm[2] );
		if( cam.stars && !glScat ) r.wSkip = f3( ws[0], ws[1], ws[2] );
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
			params.camAim.psfSums, rect, (float)ur, (float)vr );
#else
		optics::heroPsf<float>( psfView, cam.kPsf, lams, lbs, su, sv, dx, dy, wh, wm, camLanes ? wLane : nullptr );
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
static __device__ float3 pinholeDirAt( double xx, double yy ){
	const GpuCamera& cam = params.cam;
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
	const GpuCamera& cam = params.cam;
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
		float3 di = pinholeDirAt( r.x + w.inkPixels * cosf( a ), r.y + w.inkPixels * sinf( a ) );
		if( cam.traced )
			di = d + normalize( di ) - normalize( pinholeDirAt( r.x, r.y ) );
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
		const GpuCamera& cam = params.cam;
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
	if( params.join.counts && ( ( __float_as_uint( x ) & 0x7f800000u ) == 0x7f800000u || x > limit ) ) joinCount( what );
}
#endif
// a camera sample into its pixel's sums
static __forceinline__ __device__ void addSample( unsigned long long pixel, float3 c, Aov aov ){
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
	float4& a = params.accum[pixel];
	a = make_float4( a.x + c.x, a.y + c.y, a.z + c.z, a.w + 1.0f );
	if( params.filmCells ){		// film_grains (mrt-96): film_grains.h FilmSamples::add
		const int K = params.filmK;
		const unsigned long long w = params.cam.numX;
		const int px = (int)( pixel % w ), py = (int)( pixel / w );
		const int cx = min( K - 1, max( 0, (int)( ( aov.filmX - px ) * K ) ) );
		const int cy = min( K - 1, max( 0, (int)( ( aov.filmY - py ) * K ) ) );
		float4& f = params.filmCells[pixel * K * K + cy * K + cx];
		f = make_float4( f.x + c.x, f.y + c.y, f.z + c.z, f.w + 1.0f );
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
static __forceinline__ __device__ void accumulate( unsigned long long pixel, float3 c, Aov aov ){
#ifdef MRT_LAMP_ALL
	countBad( c, JOIN_BAD_CAMERA );
	if( BLOCKS_ON && params.blocks.sub < 0 ){		// mrt-197: into the sample's own slot; the pass's sums add it in (blockSums)
		GpuBlockSlot& s = params.blocks.slots[params.blocks.first + optixGetLaunchIndex().x];
		s.c = c;  s.ink = aov.ink;  s.albedo = aov.albedo;  s.normal = aov.normal;  s.filmX = aov.filmX;  s.filmY = aov.filmY;
		return;
	}
#endif
	addSample( pixel, c, aov );
}

// camera sample number `sample` of `count` of pixel (px, py) (mray.cc samplePixel); STARS: with the stars (cameraSample);
//  GLARE (mrt-92): with the veiling glare. idx: the launch's index (the first pass of glare_aimed writes by it)
template<bool STARS, bool GLARE>
static __device__ __forceinline__ void cameraSampleAt( const uint3 idx, const unsigned px, const unsigned py, const unsigned long long pixel,
		const int sample, const int count ){
	const GpuCamera& cam = params.cam;
	// mray.cc samplePixel: this sample's own stream and Sobol points
	PixelSampler ps;
	ps.stratify = params.stratify != 0;
	ps.even = params.stratify == 2;
	ps.seed = params.seed;  ps.pixel = pixel;
	ps.k = sample;  ps.count = count;
	ps.rng.seed( params.seed, pixel, (uint64_t)sample + 1 );

	if( params.whitted ){
		Aov aov;
		const float3 c = whittedSample<GLARE>( px, py, ps, aov );
		accumulate( pixel, c, aov );
		return;
	}

	typename CamOf<GLARE>::T r = cameraSample<STARS, GLARE>( px, py, ps );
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
#ifdef MRT_CAMERA_AIM
	if( params.inkOn && !looking ){
#else
	if( params.inkOn ){
#endif
		float3 c;
		if( inkSample( r, ps.time, c, aov ) ){ accumulate( pixel, c, aov );  return; }
	}
	// mrt-92: veiling glare (mray.cc samplePixel): the scatter and the glare's direct
	//  light; glMis: a scattered camera ray leaves the lamps it hits directly to it
	float3 glNee = f3( 0 );
	bool glScat = false, glMis = false;
	if constexpr( GLARE ){
		if( cam.glareF > 0.0f ) glareCamera( r, ps, cam.glareNee != 0, cam.hero ? r.lambda : 0.0f, glNee );
		glScat = r.glScat != 0;
		glMis = glScat && cam.glareNee;
#ifdef MRT_CAMERA_AIM
		if( !( r.glW > 0.0f ) ){		// mrt-186: this ray brings nothing
			if( !looking ) accumulate( pixel, cam.pickLambda && cam.hero ? mul( r.wMis, glNee ) : glNee * r.weight, aov );
			return;
		}
#endif
	}
	const float dl = length( r.dRaw );
	// mrt-85 (mray.cc samplePixel): radiance the four wavelengths share takes wMis, what
	//  only the hero's path could carry (after a dispersive glass) wHero. One call site:
	//  a second one changed the compiler's inlining, and old scenes moved by a level
	const bool hero = cam.pickLambda && cam.hero;
	float3 pre = f3( 0 );
	typename DirectOf<GLARE>::T direct;
	if constexpr( GLARE ){ direct.c = f3( 0 );  direct.pdf = 0.0f;  direct.pdfOn = glMis; }
	else direct = f3( 0 );
#ifdef MRT_CAMERA_AIM
	float3 c =
#else
	const float3 c =
#endif
		tracePath( r.o, r.dRaw / dl, dl, ps.time, ps, aov, r.diff, r.lambda, hero ? f3( 1 ) : r.lbeta,
		hero ? &pre : nullptr, ( hero && cam.stars && !glScat ) || glMis ? &direct : nullptr,
		r.lanes.n > 1 ? &r.lanes : nullptr );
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
	if constexpr( GLARE ){
		// (pdfOn has tracePath report the traced lights too; direct.pdf is unused now)
		if( hero ){
			if( glMis )
				accumulate( pixel, mul( r.wMis, pre - direct.c + glNee ) + mul( r.wHero, c - pre ), aov );
			else
				accumulate( pixel, mul( r.wMis, pre + glNee ) - mul( r.wSkip, direct.c ) + mul( r.wHero, c - pre ) + r.stars, aov );
		}
		else
			accumulate( pixel, ( glMis ? c - direct.c + glNee : c + glNee ) * r.weight, aov );
	}
	else if( hero )
		accumulate( pixel, mul( r.wMis, pre ) - mul( r.wSkip, direct ) + mul( r.wHero, c - pre ) + r.stars, aov );
	else
		accumulate( pixel, c * r.weight, aov );
}
#ifdef MRT_LAMP_ALL
// mrt-197 (gpu_host.cc blockSamples): pass k's list of camera samples, one a thread, so that no thread loops over the path
//  tracer (OptiX inlines everything that calls its device functions into the program, OptiX 9.1 Programming Guide 13: a
//  loop around it kept the biggest compile task going past 790 s and 10.9 GB, against 278 s and 5.5 GB). Block by block, in each its pixels
//  row by row and each pixel's share of the pass in sample order: the threads that run together are at one pixel or at
//  its neighbours. at[b]: block b's first place in the list
static __forceinline__ __device__ int shareOf( int b ){		// block b's samples a pixel in this pass
	const int nb = params.blocks.n[b];
	return mrt::blocks::firstOf( params.sampleIndex + 1, nb, params.blocks.passes ) - mrt::blocks::firstOf( params.sampleIndex, nb, params.blocks.passes );
}
// place e of the list: its pixel, the sample's number and the pixel's count; false past the list's end
static __forceinline__ __device__ bool blockPlace( unsigned e, unsigned& px, unsigned& py, int& sample, int& count ){
	const unsigned* at = params.blocks.at;
	if( e >= at[params.blocks.numBlocks] ) return false;
	int lo = 0, hi = params.blocks.numBlocks;		// at[lo] <= e < at[hi]; a block of no share has at[b] = at[b + 1]
	while( hi - lo > 1 ){
		const int m = ( lo + hi ) >> 1;
		if( at[m] <= e ) lo = m;  else hi = m;
	}
	const unsigned x0 = (unsigned)( lo % params.blocks.cols ) * mrt::blocks::SIDE, y0 = (unsigned)( lo / params.blocks.cols ) * mrt::blocks::SIDE;
	const unsigned bw = min( (unsigned)mrt::blocks::SIDE, params.cam.numX - x0 ), d = (unsigned)shareOf( lo ), l = e - at[lo], p = l / d;
	px = x0 + p % bw;  py = y0 + p / bw;
	count = params.blocks.n[lo];
	sample = mrt::blocks::firstOf( params.sampleIndex, count, params.blocks.passes ) + (int)( l % d );
	return true;
}
// the pass's sums: pixel (px, py) adds its slots, in sample order (the order of the sums one launch a sample made)
static __forceinline__ __device__ void blockSums( unsigned px, unsigned py ){
	if( px >= params.cam.numX || py >= params.cam.numY ) return;
	const int b = mrt::blocks::blockOf( (int)px, (int)py, params.blocks.cols ), d = shareOf( b );
	const unsigned x0 = (unsigned)( b % params.blocks.cols ) * mrt::blocks::SIDE, y0 = (unsigned)( b / params.blocks.cols ) * mrt::blocks::SIDE;
	const unsigned bw = min( (unsigned)mrt::blocks::SIDE, params.cam.numX - x0 );
	const GpuBlockSlot* s = params.blocks.slots + params.blocks.at[b] + ( ( py - y0 ) * bw + ( px - x0 ) ) * (unsigned)d;
	const unsigned long long pixel = (unsigned long long)py * params.cam.numX + px;
	for( int j = 0; j < d; j++ ){
		Aov aov;
		aov.albedo = s[j].albedo;  aov.normal = s[j].normal;  aov.ink = s[j].ink;  aov.filmX = s[j].filmX;  aov.filmY = s[j].filmY;
		addSample( pixel, s[j].c, aov );
	}
}
#endif
// a camera sample of this launch's pixel in this pass (mrt-197, blocks on: of this thread's place in the pass's list)
template<bool STARS, bool GLARE>
static __device__ __forceinline__ void renderSample(){
	const uint3 idx = optixGetLaunchIndex();
	const GpuCamera& cam = params.cam;
	unsigned px = idx.x, py = params.rowStart + idx.y;
	int sample = params.sampleIndex, count = params.sampleCount;
#ifdef MRT_LAMP_ALL
	if( BLOCKS_ON ){
		if( params.blocks.sums ){ blockSums( px, py );  return; }
		if( params.blocks.sub < 0 ){ if( !blockPlace( params.blocks.first + idx.x, px, py, sample, count ) ) return; }
		else if( px < cam.numX && py < cam.numY ){		// (MRT_BLOCK_SLOTS=0: a launch a sample number, as before b3ff94a)
			count = blockCount( (unsigned long long)py * cam.numX + px );
			sample = mrt::blocks::firstOf( params.sampleIndex, count, params.blocks.passes ) + params.blocks.sub;
			if( sample >= mrt::blocks::firstOf( params.sampleIndex + 1, count, params.blocks.passes ) ) return;
		}
	}
#endif
	if( px >= cam.numX || py >= cam.numY ) return;
	const unsigned long long pixel = (unsigned long long)py * cam.numX + px;
	// adaptive pass 2: only the pixels pass 1 flagged
	if( params.adaptive && params.sampleIndex >= ADAPT_BASE && !params.refine[pixel] ) return;
	// noise-target sampling: only the pixels still sampling
	if( params.noiseMode && !params.refine[pixel] ) return;
	// one call: cameraSampleAt holds the path tracer, and a second call site would inline a second copy of it
	cameraSampleAt<STARS, GLARE>( idx, px, py, pixel, sample, count );
}
// each of these four is the whole path tracer, and OptiX compiles every one that is in the IR, used or not. The biggest
//  IRs (MRT_LAMP_ALL, MRT_LAMP_LENS) have the plain one alone, and the other three are in others (MRT_CAMERA_LENS, mrt-179)
#ifndef MRT_CAMERA_LENS
extern "C" __global__ void __raygen__render(){ renderSample<false, false>(); }
#endif
#if !defined( MRT_RUN_SWITCHES ) || defined( MRT_CAMERA_LENS )
// mrt-85: the traced camera with diffraction sampling the lamps (GpuCamera::stars)
extern "C" __global__ void __raygen__renderStars(){ renderSample<true, false>(); }
// mrt-92: the veiling glare (GpuCamera::glareF > 0), without and with the stars
extern "C" __global__ void __raygen__renderGlare(){ renderSample<false, true>(); }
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
//  path length when stored (lights without falloff). Stored at the first diffuse surface
//  after a specular one; on along that surface's mirror lobe if it is a caustic mirror
static __device__ void tracePhoton( float3 o, float3 d, float3 phi, bool unfold, Rng& rng ){
	int specularCount = 0;
	bool fallback = false;		// met a photonFallback caster (LaunchParams::causticFallback)
	float pathLen = 0.0f, lambda = 0.0f;
	d = normalize( d );
	for( int depth = 0; depth < 24; depth++ ){
		const Hit h = traceClosest( o, d, 0.0f, INF );
		if( h.kind == HIT_MISS ) return;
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
				float gw;
				if( !glassScatterRough( d, n, sh.gn, ior, m.glass.blur, u, v, c, wi, reflected, gw ) ) return;
				phi = phi * gw;
			}
			else if( !glassScatter( d, n, sh.gn, ior, m.glass.blur, u, v, c, wi, reflected ) ) return;
			specularCount++;
			if( m.photonFallback ) fallback = true;
			d = normalize( wi );
			o = leave( p, sh.gn, d );
			continue;
		}
		if( m.metal ) return;		// not a Lambertian surface: ends unstored
		// a diffuse surface: store, if light got here through glass or a mirror
		if( specularCount > 0 && ( !params.causticFallback || fallback ) ){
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
		phi = mul( phi, R ) / pMirror;
		if( max3( phi ) <= 0.0f ) return;
		specularCount++;
		if( m.photonFallback ) fallback = true;
		d = wi;
		o = leave( p, sh.gn, d );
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
		if( Lt.directional ){
			// parallel photons over a disc covering the target, from outside the scene
			const float3 w = normalize( Lt.direction );
			float3 a, b;
			frameAround( w, a, b );
			const float r = E.tr * sqrtf( u ), ph = 2.0f * PI * v;
			const float3 o = E.tc + w * ( 2.0f * E.sceneR + E.tr ) + a * ( r * cosf( ph ) ) + b * ( r * sinf( ph ) );
			tracePhoton( o, -w, C * ( PI * PI * E.tr * E.tr / perSource ), false, rng );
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
			tracePhoton( offsetRay( o, nl ), d, Le * ( c * area / ( pdf * perSource ) ), false, rng );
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
		if( Lt.spot ){
			const float sp = lightSpot( Lt, Lt.position + d );
			if( sp <= 0.0f ) return;
			tracePhoton( o, d, C * ( PI * sp / ( pdf * perSource ) ), true, rng );
			return;
		}
		tracePhoton( o, d, C * ( PI / ( pdf * perSource ) ), true, rng );
		return;
	}
	// the emissive surfaces: a point by power, then a direction in the cone
	const float u0 = rng.uniform(), u1 = rng.uniform(), u2 = rng.uniform();
	float3 y, ny;
	float pA;
	const float3 Le = sampleEmitter( params, u0, u1, u2, y, ny, pA );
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
	tracePhoton( offsetRay( y, ny ), d, Le * ( c / ( pA * pdf * perSource ) ), false, rng );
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

#ifdef MRT_MESH_JOIN
// Scene::lampPath's join through a mesh, one solve at a time: J's own start, then (Scene::meshOwns) the earlier starts of
//  its cell and chain: the first start that finds a path has it. true: there is one more to ask
static __noinline__ __device__ bool joinStep( GpuJoinJob& J ){
	const GpuLamps& P = params.lamp;
	const GpuJoinStart& own = params.join.starts[J.start];
	JoinIn in;
	in.D = J.D;  in.surf = J.surf;  in.time = J.time;
	in.film = J.next >= 0;
	in.start = in.film ? J.next++ : J.start;
	if( in.film ){ in.fx = J.fx;  in.fy = J.fy; }
	JoinOut f;
	const bool found = joinSolve( in, f );
	if( in.film ? found : !found ) return false;
	if( !in.film ){
		if( !( dot( f.back, J.G ) > 0.0f && dot( f.back, J.N ) > 0.0f )
			|| !( f.fx >= 0.0f && f.fy >= 0.0f && f.fx < (float)P.cam.w && f.fy < (float)P.cam.h ) ) return false;
		J.T = f.T;  J.back = f.back;  J.fx = f.fx;  J.fy = f.fy;  J.keep = f.keep;  J.area = f.area;
		const int i = (int)floorf( ( own.fx + own.offx ) / params.join.cell ), j = (int)floorf( ( own.fy + own.offy ) / params.join.cell );
		J.next = i < 0 || j < 0 || i >= params.join.nx || j >= params.join.ny ? J.start : params.join.first[(size_t)j * params.join.nx + i];
	}
	for( ; J.next < J.start; J.next++ ){
		const GpuJoinStart& w = params.join.starts[J.next];
		if( w.key == own.key && w.len == own.len && w.surf == own.surf && joinAbout( w, J.D ) ) return true;
	}
	const GpuMaterial& m = params.materials[J.surf];
	float3 fc = J.f;
	float dens = 1.0f;
	if( !( P.surf[J.surf].bits & LAMP_MATT ) ) fc = lampGlossyF( m, J.f, J.D, J.N, J.back, -J.d, dens );
#ifdef MRT_LAMP_ALL
	const float r = lamp::ratio( lampPaths(), J.pA, J.pw, J.cosL, J.keep / ( J.area * own.often ) * dens * J.Fx );
#else
	const float r = lamp::ratio( (float)P.cam.w * P.cam.h, J.pA, J.pw, J.cosL, J.keep / ( J.area * own.often ) * dens );
#endif
	if( !( r > 0.0f ) ) return false;
	const float3 e = mul( mul( J.beta, fc ), J.T ) * ( 1.0f / ( J.gi * J.area * own.often ) );
	if( !isfinite( e.x + e.y + e.z ) ) return false;
	joinCount( JOIN_ANSWERS );
	joinCount( JOIN_BY_LAMP, mean3( e ) );
	lampAdd( (unsigned long long)(unsigned)J.fy * P.cam.w + (unsigned)J.fx, e * lamp::share( r, 1.0f + J.sX ) );
	return false;
}
// into the queue, or all of it now if that is full
static __noinline__ __device__ void joinLater( GpuJoinJob& J ){
	const GpuJoinQueue& Q = params.joinQueue;
	const unsigned at = atomicAdd( Q.count, 1u );
	if( at < Q.cap ) Q.more[at] = J;
	else while( joinStep( J ) );
}
#endif

#ifdef MRT_LAMP_LENS
// a lit point joined to a camera with a lens, through a point of the lens picked evenly
struct LensJoin {
	float3 q, c;		// where the camera's rays start (the lens point, or a traced lens's front glass), and the unit direction to it
	float Pc, gain;		// the camera's density, for the weight; a pixel's light over it
	int n;				// the film points that see it, and their colours (thin: one, white)
	float fx[optics::HERO_N], fy[optics::HERO_N];
	float ux, uy;		// LampSeen's
	float3 col[optics::HERO_N];
};
// Scene::lampSees, with the pick of q. G, N: the face and the smooth normal; false: not seen
static __device__ __noinline__ bool lensJoin( float3 p, float3 G, float3 N, Rng& rng, LensJoin& J ){
	const lamp::LensCam<float3, float>& C = params.lampCam;
	J.q = C.eye;		// (a pinhole: a program of lamp_paths_everywhere has both)
	if( C.lens ){
		const float u1 = rng.uniform(), u2 = rng.uniform();
		J.q = lamp::lensPoint( C, u1, u2 );
	}
	J.c = normalize( J.q - p );
	J.n = 0;
	if( !( dot( J.c, G ) > 0.0f && dot( J.c, N ) > 0.0f ) ) return false;
	float x, y;
	J.Pc = C.lens ? lamp::lensDensity( C, J.q, p, G ) : lamp::pixelDensity( C, p, G, x, y );
	J.gain = 1.0f;
	if( !( J.Pc > 0.0f ) ) return false;
	auto put = [&]( float x, float y, float3 col ){
		if( !( x >= 0.0f && y >= 0.0f && x < (float)C.w && y < (float)C.h ) ) return;
		J.fx[J.n] = x;  J.fy[J.n] = y;  J.col[J.n++] = col;
	};
	// mrt-189, as Scene::lampSees: the glare's turn, and the diffraction's shift of the film point at one nm
	float g[optics::LAMP_TURN_DIMS] = { 1.0f, 0.0f, 0.0f, 0.0f }, sx = 0.0f, sy = 0.0f;
	if( C.turn ) for( int k = 0; k < optics::LAMP_TURN_DIMS; k++ ) g[k] = rng.uniform();
	const float F = C.turn & lamp::TURN_GLARE ? params.cam.glareF : 0.0f;
	if( C.turn & lamp::TURN_DIFFRACT ){
		optics::samplePsf<float>( params.cam.psfRow, params.cam.psfCol, params.cam.psfN, params.cam.psfPerUnit, g[2], g[3], sx, sy );
		sx *= params.cam.kPsf;  sy *= params.cam.kPsf;
	}
	if( C.lens != lamp::LENS_TRACED ){
		if( C.lens == lamp::LENS_THIN ) lamp::thinFilm( C, J.q, p, x, y );
		J.ux = x;  J.uy = y;
		if( !C.turn ){
			put( x, y, f3( 1 ) );
			return J.n > 0;
		}
		const optics::V3<float> d = optics::v3<float>( dot( J.c, C.U ), dot( J.c, C.Vv ), dot( J.c, C.W ) ), t = optics::lampTurn<float>( glareView(), F, d, g );
		if( !( t.z > 0.0f ) ) return false;
		if( t.x != d.x || t.y != d.y ) lamp::thinFilm( C, J.q, J.q - ( C.U * t.x + C.Vv * t.y + C.W * t.z ), x, y );
		const float f = d.z / t.z, f3x = f * f * f;
		if( !( C.turn & lamp::TURN_DIFFRACT ) ){
			put( x, y, f3( f3x ) );
			return J.n > 0;
		}
		const float u = rng.uniform();
		for( int k = 0; k < optics::HERO_N; k++ ){
			float3 col;
			const float lam = sampleWavelength( params.lambdaW, params.lambdaCdf, optics::heroU( u, k ), col );
			put( x - sx * lam / C.ru, y - sy * lam / C.rv, col * ( f3x / optics::HERO_N ) );
		}
		return J.n > 0;
	}
	J.Pc *= C.dens;
	J.gain = C.gain / C.dens;
	const optics::LensSystem& L = params.cam.lens;
	const float3 e = J.q - C.eye;
	optics::V3<float> ql = optics::v3<float>( dot( e, C.U ) * L.mmPerUnit, dot( e, C.Vv ) * L.mmPerUnit, L.pupilZ );
	optics::V3<float> d = optics::v3<float>( dot( J.c, C.U ), dot( J.c, C.Vv ), dot( J.c, C.W ) );
	float back, f = 1.0f;
	if( !( d.z > 0.0f ) || !optics::lampFront<float>( L, ql, d, back ) ) return false;
	const float dist = length( J.q - p ) - back / L.mmPerUnit;
	if( !( dist > 0.0f ) ) return false;		// inside the lens
	J.q = p + J.c * dist;
	if( C.turn && !optics::lampTurnFront<float>( L, glareView(), F, ql, d, g, f ) ) return false;
	const float u = rng.uniform();
	for( int k = 0; k < optics::HERO_N; k++ ){
		float3 col;
		const float lam = sampleWavelength( params.lambdaW, params.lambdaCdf, optics::heroU( u, k ), col );
		if( !optics::lampFilm<float>( L, ql, d, lam, x, y ) ) continue;
		put( ( -( x - sx * lam ) / C.filmScale - C.llu ) / C.ru, ( -( y - sy * lam ) / C.filmScale - C.llv ) / C.rv, col * ( f / optics::HERO_N ) );
	}
	J.ux = J.fx[0];  J.uy = J.fy[0];
	return J.n > 0;
}
static __device__ void lampAdd( const LensJoin& J, float3 e ){
	for( int k = 0; k < J.n; k++ )
		lampAdd( (unsigned long long)(unsigned)J.fy[k] * params.lampCam.w + (unsigned)J.fx[k], mul( e, J.col[k] ) * J.gain );
}
#endif
#ifdef MRT_LAMP_ALL
// mrt-193 (merge.h): a lamp path's hit, kept for this pass's camera paths: the next free place of the store, and
//  first in the list of its grid cell's bucket (merge_grid.h). Any thread; the camera reads after all have written
static __device__ void mergeKeep( float3 p, float3 wi, float3 power, float kF, float sX, int surf, int v, bool more ){
	const GpuMerge& M = params.merge;
	const unsigned i = atomicAdd( M.count, 1u );
	if( i >= M.cap ) return;		// lost: the host sees the count, and traces these paths again into a larger store
	const int level = merge::levelOf( length( p - M.eye ), M.ref );
	const float inv = merge::levelInv( M.inv0, level );
	GpuMergeHit& h = M.hits[i];
	h.p = p;  h.wi = wi;  h.power = power;  h.kF = kF;  h.sX = sX;  h.surf = surf;
	h.bits = (unsigned)( v < 65535 ? v : 65535 ) | (unsigned)level << 16 | ( more ? MERGE_MORE : 0u );
	h.next = atomicExch( M.head + merge::bucketOf( merge::cellAt( p.x, inv ), merge::cellAt( p.y, inv ), merge::cellAt( p.z, inv ), level, M.mask ), (int)i );
}
#endif

#ifdef MRT_LAMP_LENS
// Scene::lensLampJoin (mrt-181): join number `index`
static __device__ __noinline__ void lensLampJoin( unsigned long long index ){
	const GpuLensLamps& T = params.lensLamps;
	const lamp::LensCam<float3, float>& C = params.lampCam;
	float u[lenslamps::DIMS];
	for( int k = 0; k < lenslamps::DIMS; k++ )
		u[k] = (float)( ( T.shift[k] + index * lenslamps::evenStep( k ) ) >> 40 ) * ( 1.0f / 16777216.0f );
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
	const float g = lenslamps::dirDensity( C, -dot( w, C.W ) );
	if( !( g > 0.0f ) ) return;
	// where it lands on the film, and where the camera's ray starts
	LensJoin J;
	J.n = 0;
	J.gain = 1.0f;
	J.q = q;
	float back = 0.0f;
	auto put = [&]( float x, float y, float3 col ){
		if( !( x >= 0.0f && y >= 0.0f && x < (float)C.w && y < (float)C.h ) ) return;
		J.fx[J.n] = x;  J.fy[J.n] = y;  J.col[J.n++] = col;
	};
	float x, y;
	if( C.lens == lamp::LENS_THIN ){
		lamp::thinFilm( C, q, q + w * far, x, y );
		put( x, y, f3( 1 ) );
	}
	else{
		J.gain = C.gain / C.dens;
		const optics::LensSystem& L = params.cam.lens;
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
	const float3 e = l.Le * ( g * J.gain / ( l.p * pw ) * r / ( 1.0f + r ) );
	for( int k = 0; k < J.n; k++ ){
		long long* at = T.out + 3 * ( (unsigned long long)(unsigned)J.fy[k] * C.w + (unsigned)J.fx[k] );
		for( int c = 0; c < 3; c++ ){
			const float v = comp( e, c ) * comp( J.col[k], c ) / T.unit;
			if( v > 0.0f ) atomicAdd( (unsigned long long*)at + c, (unsigned long long)( v < 4.6e18f ? v + 0.5f : 4.6e18f ) );
		}
	}
}
#endif

// Scene::joinBall and lampPath's shared(): a lamp path's vertex p (number v, lit along d by beta;
//  N, G its shading and true normal on the lit side) joined to the camera through glass ball b.
//  pA, pw, cosL: lamp::ratio's
struct LampJoin { float3 p, d, N, G, face, beta, color, R;  float pA, pw, cosL, gi, si, time;  int v, surf;  bool even;
#ifdef MRT_LAMP_ALL
	float sX, Fx;		// lamp::sampledRatio at the path's first surface, and the tilts (__raygen__lamps)
#endif
};
static __device__ __noinline__ void joinBall( int b, const LampJoin& J, const TexHit& at ){
	namespace gj = glassjoin;
	const GpuLamps& L = params.lamp;
#ifdef MRT_LAMP_ALL
	const float sX = J.sX;
#define LAMP_JFX * J.Fx
#else
#define LAMP_JFX
#endif
	const GpuLampBall& B = L.balls[b];
	const GpuMaterial& m = params.materials[J.surf];
	const int bits = L.surf[J.surf].bits;
#ifdef MRT_LAMP_ALL
	const float pixels = lampPaths();
#else
	const float pixels = (float)L.cam.w * L.cam.h;
#endif
	gj::Pair<float3, float> P;
	if( !gj::pairOf( B.q, L.cam.eye, J.p, P ) ) return;
	for( int in = 0; in <= gj::MAX_IN; in++ ){
		if( J.v + in + 1 >= params.maxVertices ) break;		// the camera's path has these too
		float t[gj::MAX_WAYS];
		int way[gj::MAX_WAYS];
		const int k = gj::ways( P, B.q.n, in, t, way );
		for( int i = 0; i < k; i++ ){
			const float s = sinf( t[i] );
			float3 x[gj::MAX_IN + 3];		// the eye, the ball's points, p
			x[0] = L.cam.eye;
			for( int j = 0; j <= in; j++ ) x[j + 1] = gj::vertex( B.q, P, way[i], t[i], s, j );
			x[in + 2] = J.p;
			const float3 c = normalize( x[in + 1] - J.p ), w = normalize( x[1] - x[0] );
			if( !( dot( c, J.G ) > 0.0f && dot( c, J.N ) > 0.0f ) ) continue;
			float fx, fy;
			if( !( lamp::pixelDensity( L.cam, x[1], w, fx, fy ) > 0.0f )
				|| !( fx >= 0.0f && fy >= 0.0f && fx < (float)L.cam.w && fy < (float)L.cam.h ) ) continue;
			const float Pc = gj::density( L.cam, B.q, B.oneIn, J.p, w, in, dot( c, J.G ) );
			if( !( Pc > 0.0f ) ) continue;
			// each segment, from the side of the surface it runs on; the ball's own points 1e-4 of
			//  its radius clear of it, which a float ray needs near grazing (the CPU: 1e-6)
			bool clear = true;
			for( int j = 0; j <= in + 1 && clear; j++ ){
				const float3 along = normalize( x[j + 1] - x[j] );
				float3 a = x[j], z = x[j + 1];
				const float side = j > 0 && j <= in ? -1e-4f : 1e-4f;		// inside the ball or outside
				if( j > 0 ) a = a + ( a - B.q.c ) * side;
				if( j <= in ) z = z + ( z - B.q.c ) * side;
				else z = leave( z, J.face, -along );
				// not traced: inside an empty ball, and the gap where the ball rests on p's surface, if
				//  these two shifts close half of it (a ray would start behind the surface)
				const bool gap = j == in + 1 && dot( a - z, J.G ) < 0.5f * dot( x[j] - J.p, J.G );
				if( !gap && !( j > 0 && j <= in && B.empty ) ){
					float3 e;
					const float len = shadowToward( a, z, e );
					clear = len > 0.0f && mneeVisible( a, e, len, J.time );
				}
				// a `geometry off` light stops a bounce (tracePath; not the camera's own ray)
				float tl;
				if( j && clear ) for( int q = 0; q < params.numLights; q++ ){
					const GpuLight& Lt = params.lights[q];
					if( !Lt.traced && lightHitBy( Lt, x[j], along, tl ) && tl < length( x[j + 1] - x[j] ) && lightEmitsToward( Lt, x[j] ) ) clear = false;
				}
			}
			if( !clear ) continue;
			// the colour as the camera's path sees it: its differentials carried through the ball
			float3 seen = toLinear( J.color );
			bool flat = J.even;
			if( params.texFilter && hasTexture( m ) ){
				RayDiffG rd;
				rd.valid = 1;
				rd.ox = rd.oy = L.cam.eye;
				lamp::pixelRays( L.cam, fx, fy, rd.dx, rd.dy );
				for( int j = 1; j <= in + 1; j++ ){
					TexHit h = {};
					h.p = x[j];
					h.n = normalize( x[j] - B.q.c );
					h.sphere = true;  h.center = h.fc = B.q.c;  h.radius = h.fr = B.q.r;
					tfFootprint( h, rd, x[j] );
					const float eta = in == 0 || ( j > 1 && j <= in ) ? 0.0f : j == 1 ? 1.0f / B.q.n : B.q.n;		// 0: reflected
					const float sg = j == 1 ? 1.0f : -1.0f;		// turned against the ray
					rd = tfTransfer( rd, h, x[j], h.n * sg, sg, [eta]( float3 dd, float3 nv, float3& out ){
						const float ci = fminf_( 1.0f, -dot( dd, nv ) );
						if( eta <= 0.0f ){ out = dd + nv * ( 2.0f * ci );  return true; }
						const float s2 = eta * eta * fmaxf_( 0.0f, 1.0f - ci * ci );
						if( s2 >= 1.0f ) return false;
						out = dd * eta + nv * ( eta * ci - sqrtf( 1.0f - s2 ) );
						return true;
					} );
				}
				TexHit th = at;
				tfFootprint( th, rd, J.p );
				float3 ns = at.n;
				seen = toLinear( surfaceAlbedo( m, params.images, params.procTex, th, ns ) );
				flat = ns.x == at.n.x && ns.y == at.n.y && ns.z == at.n.z;
			}
			const float3 kdSeen = mul( seen, f3( 1 ) - J.R );
			if( !flat || !( ( bits & LAMP_MATT ) || m.kind != MAT_PHONG || mean3( kdSeen ) > 0.0f ) ) continue;
			float3 e;
			if( bits & LAMP_MATT ){
				const float r = lamp::ratio( pixels, J.pA, J.pw, J.cosL, Pc LAMP_BLOCK_XY LAMP_JFX );
				e = mul( J.beta, kdSeen ) * ( J.si / ( J.gi * PI ) * Pc * lamp::share( r, LAMP_ONE ) );
			}
			else{
				float dens;
				const float3 fc = lampGlossyF( m, seen, J.p, J.N, c, -J.d, dens );
				const float r = lamp::ratio( pixels, J.pA, J.pw, J.cosL, Pc * dens LAMP_BLOCK_XY LAMP_JFX );
				e = mul( J.beta, fc ) * ( Pc / J.gi * lamp::share( r, LAMP_ONE ) );
			}
			lampAdd( (unsigned long long)(unsigned)fy * L.cam.w + (unsigned)fx,
				mul( e, beer( params.materials[B.surf].glass.ext, gj::inside( B.q.n, B.q.r, in, s ) ) ) );
		}
	}
}

// Scene::lampPath: path number params.lamp.first + x, its light added to the pixels that
//  see the matt surfaces it lands on
extern "C" __global__ void __raygen__lamps(){
#ifdef MRT_MESH_JOIN
	if( params.lampSeen.run ){ imageLane();  return; }		// mrt-182
	if( params.joinQueue.run ){		// mrt-179
		GpuJoinJob J = params.joinQueue.jobs[optixGetLaunchIndex().x];
		if( joinStep( J ) ) joinLater( J );
		return;
	}
#endif
#ifdef MRT_LAMP_LENS
	if( params.lensLamps.joining ){
		lensLampJoin( params.lensLamps.first + optixGetLaunchIndex().x );
		return;
	}
#endif
	const GpuLamps& P = params.lamp;
	Rng rng;
	rng.seed( params.seed ^ 0x1A3B5C7D9E0F2143ULL, P.first + optixGetLaunchIndex().x, 1 );
	const int maxBounces = params.maxBounces, maxVertices = params.maxVertices;		// tracePath's
#ifdef MRT_LAMP_ALL
	const float pixels = lampPaths();
#else
	const float pixels = (float)P.cam.w * P.cam.h;
#endif
	// mrt-170: the glass ball this path joins the camera through, or none (LampTracer::pickBall):
	//  one choice for a whole block of 32 neighbours, as the card runs those together and one that
	//  joins makes the others wait (the CPU chooses at each vertex). Spread evenly over the blocks
	//  from a random start: each path has the same chance, and the number that join hardly varies
	int ball = -1;
	if( P.numBalls > 0 ){
		uint64_t h = params.seed ^ 0x5E2D58D8B3BCDF1AULL;
		const unsigned block = (unsigned)( ( P.first + optixGetLaunchIndex().x ) >> 5 );
		const unsigned u = block * 2654435769u + (unsigned)splitmix64( h );
		for( ball = 0; ball < P.numBalls && u >= P.balls[ball].upTo; ) ball++;
		if( ball == P.numBalls ) ball = -1;
	}

	// a point on a lamp, by power; its radiance; the direction into a glass object's sphere
	const float pick = rng.uniform(), a = rng.uniform(), b = rng.uniform();
	float3 y, ny, Le;
	float pA;
#ifdef MRT_LAMP_ALL
	// mrt-180: lamp::sampledRatio at the path's first surface x, 0 where that is glass or a mirror; the
	//  light it left (-1: an emitter, of density pE)
	float sX = 0.0f, pE = 0.0f;
	int from = -1;
#endif
	if( pick < P.emitShare ){
		int e;
		Le = sampleEmitter( params, pick / P.emitShare, a, b, y, ny, pA, &e );
		if( !params.emitters[e].star ) return;
#ifdef MRT_LAMP_ALL
		pE = pA;
#endif
		pA *= P.emitShare;
	}
	else{
		int i = 0;
		while( i < P.numLights - 1 && pick >= P.lights[i].upTo ) i++;
		const GpuLight& Lt = params.lights[P.lights[i].light];
		float area;
		y = lightSurfacePoint( Lt, a, b, ny, area );
		Le = Lt.color * ( PI / lightSolidAngle( Lt, y ) );
		pA = P.lights[i].pA;
#ifdef MRT_LAMP_ALL
		from = P.lights[i].light;
#endif
	}
#ifdef MRT_LAMP_ALL
	const bool aimed = params.lampAll.aimShare > 0.0f && rng.uniform() < params.lampAll.aimShare;
	const int j = aimed ? lamp::pickTarget( P.targets, P.numTargets, rng.uniform() ) : 0;
#else
	const int j = lamp::pickTarget( P.targets, P.numTargets, rng.uniform() );
#endif
	const float ua = rng.uniform(), ph = 2.0f * PI * rng.uniform();
	const float time = rng.uniform();		// in the shutter: what moves can stand in the light's way
#ifdef MRT_LAMP_ALL
	float3 d;
	if( aimed ) d = normalize( lamp::aim( P.targets[j], y, ua, sinf( ph ), cosf( ph ) ) );
	else{		// by the cosine about ny
		float3 e1, e2;
		frameAround( ny, e1, e2 );
		const float st = sqrtf( ua );
		d = normalize( e1 * ( st * cosf( ph ) ) + e2 * ( st * sinf( ph ) ) + ny * sqrtf( 1.0f - ua ) );
	}
#else
	float3 d = normalize( lamp::aim( P.targets[j], y, ua, sinf( ph ), cosf( ph ) ) );
#endif
	const float cosL = dot( ny, d );
	if( !( cosL > 0.0f && pA > 0.0f ) ) return;
#ifdef MRT_LAMP_ALL
	const float pw = lampPdfW( y, d, cosL );
#else
	const float pw = lamp::aimPdf( P.targets, P.numTargets, y, d );
#endif
	if( !( pw > 0.0f ) ) return;
	float3 beta = Le * ( cosL / ( pA * pw ) );
	float3 o = offsetRay( y, ny );
#ifdef MRT_LAMP_ALL
	float F = 1.0f;			// mrt-180: the product of lamp::tilt so far; Fx: with this surface's own
#define LAMP_FX * Fx
#else
#define LAMP_FX
#endif
	int matt = 0;			// matt vertices the path has bounced off
	int most = maxBounces;	// and may have: tracePath stops at a mirror once they are used up
	// vertex v: the camera's path to it and on to the lamp has v + 1, tracePath's limit maxVertices
	for( int v = 1; v < maxVertices; v++ ){
		const Hit h = traceClosestSorted( o, d, 0.0f, INF, -1, time, v );		// mrt-193: the threads in order here
		if( h.kind != HIT_TRIANGLE && h.kind != HIT_SPHERE ) return;
		float tl;
		bool front;
		if( params.numTraced > 0 && nearestTracedLight( params, o, d, 0.0f, h.t, tl, front ) >= 0 ) return;
		const int surf = hitSurface( h ), bits = P.surf[surf].bits;
#ifdef MRT_LAMP_ALL
		if( !( bits & ( LAMP_GLASS | LAMP_BASE | LAMP_GLOSSY ) ) ) return;
#else
		if( !( bits & ( v == 1 ? LAMP_AIMED : LAMP_GLASS | LAMP_BASE | LAMP_GLOSSY ) ) ) return;
#endif
		const Shade sh = decodeHit( h, o, d );
		const float3 p = sh.p, n = sh.n, face = sh.gn;
		const GpuMaterial& m = params.materials[surf];
		// a `geometry off` light stops a bounce (not a shadow ray): tracePath, going the other way
		for( int i = 0; i < params.numLights; i++ ){
			const GpuLight& Lt = params.lights[i];
			if( !Lt.traced && lightHitBy( Lt, p, -d, tl ) && tl < h.t && lightEmitsToward( Lt, p ) ) return;
		}
		const float gi = fabsf( dot( d, face ) ), si = fabsf( dot( d, n ) );
		if( !( gi > 1e-6f && si > 1e-6f ) ) return;
#ifdef MRT_LAMP_ALL
		const float Fx = F * lampTilt( si, gi );
#endif

		if( bits & LAMP_GLASS ){
			// mrt-193: the side by the true face (glassScatter, lamp::glassWay)
			if( dot( d, face ) >= 0.0f ) beta = mul( beta, beer( m.glass.ext, h.t ) );
			float3 wi;
			bool reflected;
			if( !glassScatter( d, n, face, m.glass.ior, 0.0f, 0.0f, 0.0f, rng.uniform(), wi, reflected ) ) return;
			if( !reflected ){		// no eta^2, as the path tracer (Scene::lampPath)
				const float eta = dot( d, face ) < 0.0f ? 1.0f / m.glass.ior : m.glass.ior;
				beta = beta * ( eta * eta );
#ifdef MRT_LAMP_ALL
				F *= eta * eta;
#endif
			}
			// (mrt-193: glassScatter's lamp::glassWay in mrt-180's lamp::faceAllows' place)
			d = normalize( wi );
			// light's own direction of travel at an interpolated normal (Veach 1997, 5.3.2)
			const float so = fabsf( dot( d, n ) );
			if( !( so > 1e-6f ) ) return;
			beta = beta * ( fabsf( dot( d, face ) ) * si / ( so * gi ) );
#ifdef MRT_LAMP_ALL
			F = lampTimes( F, lampTilt( si, gi ) * lampTilt( dot( d, face ), so ) );
#endif
			o = leave( p, face, d );
			continue;
		}

		// matt and mirror, as tracePath picks between them
		float3 nb = n;
		const float3 color = hasTexture( m ) ? surfaceAlbedo( m, params.images, params.procTex, sh.th, nb ) : m.color;
		const bool even = nb.x == n.x && nb.y == n.y && nb.z == n.z;		// no relief
		const float3 R = m.kind == MAT_PHONG ? clamp01( m.reflect ) : f3( 0 ), kd = mul( toLinear( color ), f3( 1 ) - R );
		const float aD = mean3( kd ), aR = mean3( R );
		const float pMirror = aR <= 0.0f ? 0.0f : aD <= 0.0f ? 1.0f : clampf( aR / ( aR + aD ), 0.05f, 0.95f );
		const float3 N = dot( d, n ) < 0.0f ? n : -n, G = dot( d, face ) < 0.0f ? face : -face;
		if( dot( N, G ) <= 0.0f ) return;		// lit on one side by the face, on the other by its smooth normal

#ifdef MRT_LAMP_ALL
		// mrt-180 (Scene::lampPath): lit by the lamp itself: not joined, that path is the light samples'
		const bool straight = v == 1;
		const float xPl = !straight ? 0.0f : from >= 0 ? lightPdfToward( params.lights[from], p, -d, h.t ) : pE * h.t * h.t / cosL;
#define LAMP_JOINS !straight &&
#else
#define LAMP_JOINS
#endif
		// joined to the camera
		if( LAMP_JOINS ( bits & ( LAMP_MATT | LAMP_GLOSSY ) ) && matt < most ){
#ifdef MRT_LAMP_LENS
			LensJoin J;
			if( lensJoin( p, G, N, rng, J ) ){
				const float3 c = J.c;
				const float Pc = J.Pc;
				{
					const float3 from = leave( p, face, c );
					float3 ws;
					const float far = shadowToward( from, J.q, ws );
#else
			const float3 c = normalize( P.cam.eye - p );
			float fx, fy;
			if( dot( c, G ) > 0.0f && dot( c, N ) > 0.0f ){
				const float Pc = lamp::pixelDensity( P.cam, p, face, fx, fy );
				if( Pc > 0.0f && fx >= 0.0f && fy >= 0.0f && fx < (float)P.cam.w && fy < (float)P.cam.h ){
					const float3 from = leave( p, face, c );
					float3 ws;
					const float far = shadowToward( from, P.cam.eye, ws );
#endif
					// the colour as the camera's path sees it: filtered over its pixel, and so the relief
					float3 seen = toLinear( color ), kdSeen = kd;
					bool flat = even;
					if( params.texFilter && hasTexture( m ) ){
						RayDiffG rd;
						rd.valid = 1;
#ifdef MRT_LAMP_LENS
						rd.ox = rd.oy = J.q;
						lamp::lensRays( params.lampCam, J.ux, J.uy, J.q, -c, rd.dx, rd.dy );
#else
						rd.ox = rd.oy = P.cam.eye;
						lamp::pixelRays( P.cam, fx, fy, rd.dx, rd.dy );
#endif
						TexHit th = sh.th;
						tfFootprint( th, rd, p );
						float3 ns = n;
						seen = toLinear( surfaceAlbedo( m, params.images, params.procTex, th, ns ) );
						kdSeen = mul( seen, f3( 1 ) - R );
						flat = ns.x == n.x && ns.y == n.y && ns.z == n.z;
					}
					// (a glossy Phong surface with no diffuse: the path tracer keeps all its light)
					const bool joins = ( bits & LAMP_MATT ) || m.kind != MAT_PHONG || mean3( kdSeen ) > 0.0f;
					if( flat && joins && far > 0.0f && mneeVisible( from, ws, far, time ) ){
#ifdef MRT_LAMP_LENS
						const LensJoin& at = J;
#else
						const unsigned long long at = (unsigned long long)(unsigned)fy * P.cam.w + (unsigned)fx;
#endif
						if( bits & LAMP_MATT ){
							const float r = lamp::ratio( pixels, pA, pw, cosL, Pc LAMP_BLOCK LAMP_FX );
							lampAdd( at, mul( beta, kdSeen ) * ( si / ( gi * PI ) * Pc * lamp::share( r, LAMP_ONE ) ) );
						}
						else{		// mrt-169
							float dens;
							const float3 fc = lampGlossyF( m, seen, p, N, c, -d, dens );
							const float r = lamp::ratio( pixels, pA, pw, cosL, Pc * dens LAMP_BLOCK LAMP_FX );
							lampAdd( at, mul( beta, fc ) * ( Pc / gi * lamp::share( r, LAMP_ONE ) ) );
						}
					}
				}
			}
		}

		// mrt-170: joined to the camera through this path's glass ball
		if( LAMP_JOINS ball >= 0 && ( bits & ( LAMP_MATT | LAMP_GLOSSY ) ) && matt < most ){
#ifdef MRT_LAMP_ALL
			const LampJoin J = { p, d, N, G, face, beta, color, R, pA, pw, cosL, gi, si, time, v, surf, even, sX, Fx };
#else
			const LampJoin J = { p, d, N, G, face, beta, color, R, pA, pw, cosL, gi, si, time, v, surf, even };
#endif
			joinBall( ball, J, sh.th );
		}
#ifdef MRT_MESH_JOIN
		// mrt-174 (Scene::lampPath): joined to the camera through glass
		if( LAMP_JOINS ( bits & LAMP_JOIN ) && even && matt < most && ( m.kind != MAT_PHONG || aD > 0.0f ) ){
			JoinWalk w;
			w.enter( p, 0, 1.0f, rng );
			for( int start; ( start = w.next( p, surf, rng ) ) >= 0; ){
				if( v + params.join.starts[start].len >= maxVertices ) continue;
				GpuJoinJob J;
				J.D = p;  J.d = d;  J.N = N;  J.G = G;  J.beta = beta;
				J.f = bits & LAMP_MATT ? kd * ( si / PI ) : toLinear( color );
				J.pA = pA;  J.pw = pw;  J.cosL = cosL;  J.gi = gi;  J.time = time;
#ifdef MRT_LAMP_ALL
				J.Fx = Fx;  J.sX = sX;
#else
				J.Fx = 1.0f;  J.sX = 0.0f;
#endif
				J.surf = surf;  J.start = start;  J.next = -1;
				joinLater( J );
			}
		}
#endif
#ifdef MRT_LAMP_ALL
		// mrt-193 (Scene::lampPath): kept for the camera's paths that see this point through glass (merge.h): what
		//  the joins above cannot reach. The same hits the camera is joined to, with what their weight needs
		if( params.merge.hits && !straight && ( bits & ( LAMP_MATT | LAMP_GLOSSY ) ) && even && matt < most && Fx > 0.0f )
			mergeKeep( p, -d, beta / gi, pA * pw * PI / ( cosL * Fx ), sX, surf, v, matt + 1 < most );		// (more: as the walk below)
#endif

		// on (not from a metal or layers)
		if( !even || !( bits & LAMP_BASE ) ) return;
		if( rng.uniform() < pMirror ){
			if( m.gloss > 0.0f || m.photonFallback ) return;
			if( matt == 0 ) most = maxBounces - 1;
			d = normalize( d - N * ( 2.0f * dot( d, N ) ) );
			if( dot( d, G ) <= 0.0f ) return;
			beta = mul( beta, R ) * ( fabsf( dot( d, face ) ) / ( gi * pMirror ) );		// |d.n| is the same after it
#ifdef MRT_LAMP_ALL
			F = Fx * lampTilt( dot( d, face ), si );
#endif
		}
		else{
#ifdef MRT_LAMP_GLOSS
			if( bits & LAMP_GLOSSY ){		// mrt-176
				if( !( aD > 0.0f ) ) return;		// (tracePath: shared only with a diffuse)
				const float3 albedo = toLinear( color );
#ifdef MRT_RUN_SWITCHES
				if( !params.lampAll.gloss && !( bits & LAMP_WAX ) ) return;
#endif
				bool walk;
				float pWalk;
				float3 out, w;
				if( !lampGlossOn( m, albedo, p, N, G, d, ( bits & LAMP_WAX ) != 0, pMirror, rng, walk, pWalk, out, w ) ) return;
				if( !walk ){
#ifdef MRT_RUN_SWITCHES
					if( !params.lampAll.gloss ) return;
#endif
#ifdef MRT_LAMP_ALL
					if( straight ){		// the camera's bounce at x toward the lamp
						float dens;
						lampGlossyF( m, albedo, p, N, out, -d, dens );
						sX = lamp::sampledRatio( xPl, si, dens );
					}
#endif
					if( ++matt >= most ) return;
#ifdef MRT_LAMP_ALL
					F = Fx;
#endif
					o = leave( p, face, out );
				}
				else{
					if( matt + 1 >= most || v + 1 >= maxVertices ) return;
#ifdef MRT_LAMP_ALL
					if( straight ) sX = lamp::sampledRatio( xPl, si, 1.0f );		// (the camera's walk comes out here: matt)
#endif
					float3 x, nx, gx, T;
					SssEnds e;
					PixelSampler ps;		// (the walk reads only these two)
					ps.rng = rng;  ps.time = time;
					if( !sssWalk( m, surf, h, p, G, albedo, ps, x, nx, gx, T, &e ) ) return;
					rng = ps.rng;
					const float cosS = dot( e.out, nx ), cosG = dot( e.out, gx );
					if( !( cosS > 0.0f && cosG > 0.0f ) ) return;
					const float3 out0 = mul( T, f3( 1 ) - R ) * ( si / ( gi * ( 1.0f - pMirror ) * pWalk ) * m.sss * ( cosS / cosG ) );
					// joined to the camera where it comes out, as below
#ifdef MRT_LAMP_LENS
					LensJoin at;
					float pS;
					if( lensJoin( x, gx, nx, rng, at ) ){
						const float3 c = at.c;
						const float Pc = at.Pc;
						{
#else
					const float3 c = normalize( P.cam.eye - x );
					float fx, fy, pS;
					if( dot( c, gx ) > 0.0f && dot( c, nx ) > 0.0f ){
						const float Pc = lamp::pixelDensity( P.cam, x, gx, fx, fy );
						if( Pc > 0.0f && fx >= 0.0f && fy >= 0.0f && fx < (float)P.cam.w && fy < (float)P.cam.h ){
#endif
							const float Eo = lampCoat( m, albedo, x, nx, c, pS );
							const float seen = lamp::walkSeen( Pc, m.sss * ( 1.0f - pS ), cosS, cosG );
							const float3 from = leave( x, gx, c );
							float3 ws;
#ifdef MRT_LAMP_LENS
							const float far = shadowToward( from, at.q, ws );
#else
							const float far = shadowToward( from, P.cam.eye, ws );
#endif
							if( seen > 0.0f && far > 0.0f && mneeVisible( from, ws, far, time ) ){
								const float r = lamp::ratio( pixels, pA, pw, cosL, seen LAMP_BLOCK LAMP_FX );
#ifndef MRT_LAMP_LENS
								const unsigned long long at = (unsigned long long)(unsigned)fy * P.cam.w + (unsigned)fx;
#endif
								lampAdd( at, mul( beta, out0 ) * ( ( 1.0f - Eo ) * INV_PI * Pc * lamp::share( r, LAMP_ONE ) ) );
							}
						}
					}
#ifdef MRT_RUN_SWITCHES
					if( !params.lampAll.gloss ) return;
#endif
					// and on from there, evenly about the true face as from a matt surface
					matt += 2;
					v++;
					if( matt >= most ) return;
					const float u1 = rng.uniform(), u2 = rng.uniform();
					float lx, ly, lz;
					sssw::cosineHemisphere( u1, u2, lx, ly, lz );
					float3 e1, e2;
					frameAround( gx, e1, e2 );
					out = normalize( e1 * lx + e2 * ly + gx * lz );
					if( dot( out, nx ) <= 0.0f ) return;
					w = out0 * ( 1.0f - lampCoat( m, albedo, x, nx, out, pS ) );
#ifdef MRT_LAMP_ALL
					F = Fx * lampTilt( cosS, cosG );
#endif
					o = leave( x, gx, out );
				}
				const float live = fminf_( 1.0f, max3( w ) );
				if( !( live > 0.0f ) || rng.uniform() >= live ) return;
				beta = mul( beta, w ) / live;
				d = out;
				continue;
			}
#elif defined( MRT_LAMP_WAX )
			if( ( bits & LAMP_WAX ) && aD > 0.0f ){
				// mrt-173 (Scene::lampPath): through the wax, and where the light comes out joined to
				//  the camera (sssWalk turns ni to gi's side, both along e.out)
				if( matt + 1 >= most || v + 1 >= maxVertices ) return;
				float3 x, nx, gx, T;
				SssEnds e;
				PixelSampler ps;		// (the walk reads only these two; the path ends here)
				ps.rng = rng;  ps.time = time;
				const float3 albedo = toLinear( color );
				if( !sssWalk( m, surf, h, p, G, albedo, ps, x, nx, gx, T, &e ) ) return;
#ifdef MRT_LAMP_LENS
				LensJoin at;
				if( !lensJoin( x, gx, nx, ps.rng, at ) ) return;
				const float3 c = at.c;
				const float Pc = at.Pc;
				float pS;
#else
				const float3 c = normalize( P.cam.eye - x );
				if( !( dot( c, gx ) > 0.0f && dot( c, nx ) > 0.0f ) ) return;
				float fx, fy, pS;
				const float Pc = lamp::pixelDensity( P.cam, x, gx, fx, fy );
				if( !( Pc > 0.0f && fx >= 0.0f && fy >= 0.0f && fx < (float)P.cam.w && fy < (float)P.cam.h ) ) return;
#endif
				const float Eo = lampCoat( m, albedo, x, nx, c, pS );
				const float cosS = dot( e.out, nx ), cosG = dot( e.out, gx );
				const float seen = lamp::walkSeen( Pc, m.sss * ( 1.0f - pS ), cosS, cosG );
				if( !( seen > 0.0f ) ) return;
				const float3 from = leave( x, gx, c );
				float3 ws;
#ifdef MRT_LAMP_LENS
				const float far = shadowToward( from, at.q, ws );
#else
				const float far = shadowToward( from, P.cam.eye, ws );
#endif
				if( !( far > 0.0f && mneeVisible( from, ws, far, time ) ) ) return;
				const float r = lamp::ratio( pixels, pA, pw, cosL, seen LAMP_BLOCK LAMP_FX );
#ifdef MRT_LAMP_LENS
				lampAdd( at, mul( mul( beta, T ), f3( 1 ) - R )
#else
				lampAdd( (unsigned long long)(unsigned)fy * P.cam.w + (unsigned)fx, mul( mul( beta, T ), f3( 1 ) - R )
#endif
					* ( si / ( gi * PI * ( 1.0f - pMirror ) ) * m.sss * ( 1.0f - Eo ) * ( cosS / cosG ) * Pc * lamp::share( r, LAMP_ONE ) ) );
				return;
			}
#endif
			if( !( bits & LAMP_MATT ) || !( aD > 0.0f ) || ++matt >= most ) return;
#ifdef MRT_LAMP_ALL
			if( straight ) sX = lamp::sampledRatio( xPl, si, 1.0f );
#endif
			const float live = fminf_( 1.0f, max3( kd ) );
			if( rng.uniform() >= live ) return;
			const float u = rng.uniform(), q = 2.0f * PI * rng.uniform(), s = sqrtf( u );
			float3 e1, e2;
			frameAround( G, e1, e2 );
			d = normalize( e1 * ( s * cosf( q ) ) + e2 * ( s * sinf( q ) ) + G * sqrtf( 1.0f - u ) );
			if( dot( d, N ) <= 0.0f ) return;
			beta = mul( beta, kd ) * ( si / ( gi * live * ( 1.0f - pMirror ) ) );
#ifdef MRT_LAMP_ALL
			F = Fx;
#endif
		}
		o = leave( p, face, d );
	}
}
