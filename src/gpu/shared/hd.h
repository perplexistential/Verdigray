// *****************************************************************************
//    file: gpu/shared/hd.h
// purpose: The maths every GPU file shares (mray --gpu, gpu/README.md): float3
//          operators, frames and the robust ray offset, all __host__ __device__,
//          so the host-side scene builder (gpu_host.cc) and the OptiX programs
//          (programs.cu) use one copy. Feature code goes in the shared headers
//          next to this one, never as a private copy inside a .cu file.
//
// Floats, not the CPU's doubles: the RTX cards run doubles at 1/64 rate. Ray
// origins are pushed off the surface with Waechter & Binder's integer-ULP offset
// ("A Fast and Robust Method for Avoiding Self-Intersection", Ray Tracing Gems,
// ch. 6) in place of the CPU's t0 = 1e-10, which floats cannot resolve.
// *****************************************************************************

#ifndef MRT_GPU_HD_H
#define MRT_GPU_HD_H

#include <vector_types.h>
#include <vector_functions.h>
#include <cmath>
#include <cstdint>

#if defined( __CUDACC__ )
#  define MRT_HD __host__ __device__ __forceinline__
// a big function called from many places (a thin film's reflectance): one copy, called,
//  so the megakernel's compile time and register count don't grow with every call site
#  define MRT_HD_CALL __host__ __device__ __noinline__
#else
#  define MRT_HD inline
#  define MRT_HD_CALL inline
#endif

namespace mrt {

constexpr float PI     = 3.14159265358979323846f;
constexpr float INV_PI = 0.31830988618379067154f;
constexpr float INF    = 1e30f;		// "no hit" distances; finite so float maths stays clean

MRT_HD float fminf_( float a, float b ){ return a < b ? a : b; }
MRT_HD float fmaxf_( float a, float b ){ return a > b ? a : b; }
MRT_HD float clampf( float x, float lo, float hi ){ return fminf_( hi, fmaxf_( lo, x ) ); }

MRT_HD float3 f3( float x, float y, float z ){ return make_float3( x, y, z ); }
MRT_HD float3 f3( float s ){ return make_float3( s, s, s ); }
MRT_HD float3 operator+( float3 a, float3 b ){ return f3( a.x + b.x, a.y + b.y, a.z + b.z ); }
MRT_HD float3 operator-( float3 a, float3 b ){ return f3( a.x - b.x, a.y - b.y, a.z - b.z ); }
MRT_HD float3 operator-( float3 a ){ return f3( -a.x, -a.y, -a.z ); }
MRT_HD float3 operator*( float3 a, float s ){ return f3( a.x * s, a.y * s, a.z * s ); }
MRT_HD float3 operator*( float s, float3 a ){ return f3( a.x * s, a.y * s, a.z * s ); }
MRT_HD float3 operator/( float3 a, float s ){ float r = 1.0f / s; return a * r; }
MRT_HD float3 mul( float3 a, float3 b ){ return f3( a.x * b.x, a.y * b.y, a.z * b.z ); }	// per channel
MRT_HD float3& operator+=( float3& a, float3 b ){ a.x += b.x; a.y += b.y; a.z += b.z; return a; }
MRT_HD float dot( float3 a, float3 b ){ return a.x * b.x + a.y * b.y + a.z * b.z; }
MRT_HD float3 cross( float3 a, float3 b ){
	return f3( a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x );
}
MRT_HD float length( float3 a ){ return sqrtf( dot( a, a ) ); }
MRT_HD float3 normalize( float3 a ){ float l = length( a ); return l > 0.0f ? a / l : a; }
MRT_HD float mean3( float3 c ){ return ( c.x + c.y + c.z ) * ( 1.0f / 3.0f ); }
MRT_HD float max3( float3 c ){ return fmaxf_( c.x, fmaxf_( c.y, c.z ) ); }
MRT_HD float sum3( float3 c ){ return c.x + c.y + c.z; }
MRT_HD float comp( float3 c, int i ){ return i == 0 ? c.x : i == 1 ? c.y : c.z; }
MRT_HD bool finite3( float3 c ){ return c.x == c.x && c.y == c.y && c.z == c.z; }	// no NaN
MRT_HD float3 clamp01( float3 c ){ return f3( clampf( c.x, 0, 1 ), clampf( c.y, 0, 1 ), clampf( c.z, 0, 1 ) ); }

// any two unit vectors making an orthonormal frame with unit w (path.cc frameAround)
MRT_HD void frameAround( float3 w, float3& a, float3& b ){
	float3 ref = fabsf( w.x ) < 0.9f ? f3( 1, 0, 0 ) : f3( 0, 1, 0 );
	a = normalize( cross( ref, w ) );
	b = cross( w, a );
}

// sRGB transfer (tonemap.h srgbDecode, per channel)
MRT_HD float srgbDecode1( float c ){
	c = clampf( c, 0.0f, 1.0f );		// as tonemap.h: clamped first
	if( c <= 0.04045f ) return c / 12.92f;
	return powf( ( c + 0.055f ) / 1.055f, 2.4f );
}
MRT_HD float3 srgbDecode( float3 c ){ return f3( srgbDecode1( c.x ), srgbDecode1( c.y ), srgbDecode1( c.z ) ); }

// Waechter & Binder: p moved off the surface along the geometric normal n (on the
// side the new ray leaves from), by a few ULPs of p's own magnitude
MRT_HD float3 offsetRay( float3 p, float3 n ){
	const float origin = 1.0f / 32.0f, floatScale = 1.0f / 65536.0f, intScale = 256.0f;
	int ox = (int)( intScale * n.x ), oy = (int)( intScale * n.y ), oz = (int)( intScale * n.z );
#if defined( __CUDA_ARCH__ )
	float px = __int_as_float( __float_as_int( p.x ) + ( p.x < 0 ? -ox : ox ) );
	float py = __int_as_float( __float_as_int( p.y ) + ( p.y < 0 ? -oy : oy ) );
	float pz = __int_as_float( __float_as_int( p.z ) + ( p.z < 0 ? -oz : oz ) );
#else
	auto bump = []( float v, int o ){
		union { float f; int32_t i; } u;  u.f = v;  u.i += v < 0 ? -o : o;  return u.f; };
	float px = bump( p.x, ox ), py = bump( p.y, oy ), pz = bump( p.z, oz );
#endif
	return f3( fabsf( p.x ) < origin ? p.x + floatScale * n.x : px,
	           fabsf( p.y ) < origin ? p.y + floatScale * n.y : py,
	           fabsf( p.z ) < origin ? p.z + floatScale * n.z : pz );
}

// mrt-207: a ray's start on a triangle. One that lies in the face to a float's rounding is off by what the corners' size
//  and place make it, and so is the card's own test of the next ray against that face: offsetRay's step knows neither.
//  400 units wide it is 6 times too short (a level floor lost 5 % of its light, 28 % at 2000), and at 10 units from
//  the origin it jumps 2.4e-4 (over a hem 1e-4 in front). The bound per axis: NVIDIA's optix-toolkit,
//  SelfIntersectionAvoidanceImpl.h, getTrianglePointAndError. e1, e2: the edges from v0
//  (ulps: of the corners themselves, in half steps of a float: 1 as they are stored, more where they were blended)
MRT_HD float3 faceBound( float3 v0, float3 e1, float3 e2, float ulps = 1.0f ){
	const float c0 = 5.9604648328104529e-08f * ulps, c1 = 1.1920930376163769e-07f;
	const float ex = fabsf( e1.x ) + fabsf( e2.x ) + fabsf( e1.x - e2.x );
	const float ey = fabsf( e1.y ) + fabsf( e2.y ) + fabsf( e1.y - e2.y );
	const float ez = fabsf( e1.z ) + fabsf( e2.z ) + fabsf( e1.z - e2.z );
	const float e = c1 * fmaxf_( fmaxf_( ex, ey ), ez );
	return f3( c0 * fabsf( v0.x ) + e, c0 * fabsf( v0.y ) + e, c0 * fabsf( v0.z ) + e );
}
// the bound along the unit normal n (a few of a float's steps over, for its own sum)
MRT_HD float alongNormal( float3 bound, float3 n ){
	return ( bound.x * fabsf( n.x ) + bound.y * fabsf( n.y ) + bound.z * fabsf( n.z ) ) * ( 1.0f + 1e-6f );
}
// p moved by off along n, each axis rounded away from the face
MRT_HD float awayFrom( float p, float n, float off ){
#if defined( __CUDA_ARCH__ )
	return n > 0.0f ? __fmaf_ru( n, off, p ) : __fmaf_rd( n, off, p );
#else
	return n == 0.0f ? p : nextafterf( fmaf( n, off, p ), n > 0.0f ? INFINITY : -INFINITY );
#endif
}
MRT_HD float3 faceStart( float3 p, float3 n, float off ){
	return f3( awayFrom( p.x, n.x, off ), awayFrom( p.y, n.y, off ), awayFrom( p.z, n.z, off ) );
}

} // namespace mrt

#endif
