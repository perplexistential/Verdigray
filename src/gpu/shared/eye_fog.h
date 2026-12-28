// *****************************************************************************
//    file: gpu/shared/eye_fog.h
// purpose: One more point of the fog for a lamp path that passes close to the eye (mrt-212). One copy for
//          the CPU (in doubles) and the GPU (in floats).
//
// A point x of the fog close to the eye fills many pixels, so light on it that comes by a sharp mirror or through
// glass is a bright dot where the camera's bounce finds the lamp that way. A lamp path scatters there as rarely, for it
// draws its distance from the fog's density alone, and no shadow ray joins x to a place behind a mirror
// (near_join.h). Here every stretch of a lamp path in the fog that passes the eye within `reach` takes one more
// point, drawn equi-angularly about the eye (Kulla and Fajardo 2012, fog_lamp.h, there about a lamp), and is joined to the
// eye from it. The path itself goes on as before.
//
// With e the density of that draw per unit of length, and sigma Tr that of the path's own (Tr: what the fog lets by from
// the stretch's start), the point is made e / ( sigma Tr ) times as often as the path's own there. The balance heuristic
// (Veach 1997, 9.2) stays right with any other number in the place of that ratio, as long as all makers read the same, so it is
//    gain = e / sigma,
// a function of x, the light's direction there and the eye alone: the camera knows it at its bounce, before it knows how far the
// light comes. All lamp paths joined at x then count 1 + gain times: what the camera carries (path.cc LampTrack::q) is divided
// by that. The light that each of the two brings is the old join's, the new point's times what the stretch lets by up to it.
//
// The angles are those of the whole chord of the ball of `reach` about the eye, whatever part of it the stretch has:
// a point outside the stretch brings nothing, and nobody has to know where it ends.
// *****************************************************************************

#ifndef MRT_GPU_EYE_FOG_H
#define MRT_GPU_EYE_FOG_H

#include <math.h>

#if defined( __CUDACC__ )
#  define MRT_EF __host__ __device__ __forceinline__
#else
#  define MRT_EF inline
#endif

namespace mrt {
namespace eyefog {

// how far from the eye. seen: the density of a pixel's rays at 1 from the eye, on the axis; ask: nearjoin::askOf. A path joined there brings
//  the 0.01 of the limit where nearjoin::chance ends too
template<class R> MRT_EF R reachOf( R seen, R ask ){ return seen > R( 0 ) && ask > R( 0 ) ? R( sqrt( seen * ask / R( 0.01 ) ) ) : R( 0 ); }

// v: x less the eye, d: along the ray (unit, either way)
template<class R, class V> MRT_EF R gain( const V& v, const V& d, R reach, R sigma ){
	const V a = cross( v, d );
	const R v2 = R( dot( v, v ) ), D2 = R( dot( a, a ) ), r2 = reach * reach;
	if( !( v2 < r2 && D2 > R( 0 ) && D2 < r2 && sigma > R( 0 ) ) ) return R( 0 );
	const R D = R( sqrt( D2 ) );
	return D / ( R( 2 ) * R( atan( R( sqrt( r2 - D2 ) ) / D ) ) * v2 * sigma );
}

// the point for a random number u: how far along o + t d. False: the ray does not come so close
template<class R, class V> MRT_EF bool draw( const V& o, const V& d, const V& eye, R reach, R u, R& t ){
	const V w = eye - o, a = cross( w, d );
	const R D2 = R( dot( a, a ) ), r2 = reach * reach;
	if( !( D2 > R( 0 ) && D2 < r2 ) ) return false;
	const R D = R( sqrt( D2 ) );
	t = R( dot( w, d ) ) + D * R( tan( ( R( 2 ) * u - R( 1 ) ) * R( atan( R( sqrt( r2 - D2 ) ) / D ) ) ) );
	return true;
}

}	// namespace eyefog
}	// namespace mrt

#endif
