// *****************************************************************************
//    file: gpu/shared/fog_lamp.h
// purpose: A lamp in or near the fog: where along a ray its light is looked for. One copy for the
//          CPU (path.cc, in doubles) and the GPU (programs.cu, in floats).
//
// The path tracer draws the distance to a scattering from the fog's density alone. A lamp's light
// grows as 1 / distance^2, so the few paths that happened to scatter beside a small lamp brought huge
// light samples: bright dots. Here every ray through the fog also takes, for each lamp, one point drawn
// equi-angularly about it (Kulla and Fajardo, "Importance Sampling Techniques for Path Tracing in
// Participating Media", EGSR 2012, equations 5 to 7: the density goes as 1 / distance^2 to the lamp's centre;
// section 3.1: it holds for a sphere too), only on the part of the ray inside a spot's cone (section 2),
// and a light sample from there.
//
// The three ways to the same light share it by the balance heuristic (Veach 1997), each as the density of
// the distance times that of the direction: pd, pe: of the distance, by the fog and equi-angular; pl, f: of
// the direction, by the light sample and by the phase function:
//    fog, light sample             pd pl
//    fog, scattered into the lamp  pd f
//    equi-angular, light sample    pe pl
// Any pe gives the right mean, as long as all three read it here.
//
// Two choices of ours. D^2 has the lamp's radius^2 added, so that a ray through its centre has a density too.
// And the cone starts radius / sin( angle ) behind the centre: that one holds the cones of all of the
// lamp's points.
// *****************************************************************************

#ifndef MRT_GPU_FOG_LAMP_H
#define MRT_GPU_FOG_LAMP_H

#include <math.h>

#if defined( __CUDACC__ )
#  define MRT_FL __host__ __device__ __forceinline__
#else
#  define MRT_FL inline
#endif

namespace mrt {
namespace foglamp {

// the random numbers' dimensions: the path's own depth plus these (over any depth: RenderSettings::PATH_SAFETY is 2048)
enum { DEPTH_T = 2048, DEPTH_Y = 4096 };

// the part [a, b] of a ray o + t d where a lamp is looked for; t = tm + D tan( angle ), angle in [th0, th1]
template<class R> struct Range {
	bool on;
	R a, b, tm, D, th0, th1;
	R f0;		// where the ray enters the fog (a: or the cone)
};

// cuts [a, b] to a spot's cone from apex along s (unit), cosA > 0; false: none of it is inside
template<class R, class V> MRT_FL bool cutToCone( const V& o, const V& d, const V& apex, const V& s, R cosA, R& a, R& b ){
	const V v = o - apex;
	const R ds = R( dot( d, s ) ), vs = R( dot( v, s ) ), c2 = cosA * cosA;
	const R qa = ds * ds - c2, qb = vs * ds - c2 * R( dot( v, d ) ), qc = vs * vs - c2 * R( dot( v, v ) );
	const R disc = qb * qb - qa * qc;
	if( qa < R( 0 ) ){		// across the cone: between the two crossings, if they are on the lit side
		if( !( disc > R( 0 ) ) ) return false;
		const R q = R( sqrt( disc ) ), t0 = ( -qb + q ) / qa, t1 = ( -qb - q ) / qa;
		if( vs + R( 0.5 ) * ( t0 + t1 ) * ds < R( 0 ) ) return false;
		if( t0 > a ) a = t0;
		if( t1 < b ) b = t1;
	}
	else if( qa > R( 1e-6 ) ){		// along it: past the last crossing, or before the first
		const R q = disc > R( 0 ) ? R( sqrt( disc ) ) : R( 0 );
		if( ds > R( 0 ) ){ const R t = ( -qb + q ) / qa;  if( t > a ) a = t; }
		else{ const R t = ( -qb - q ) / qa;  if( t < b ) b = t; }
	}
	return a < b;		// (along the cone's side: all of it)
}

// the lamp at c, all of it within rad; o + t d (d unit) is in the fog for t in [a, b]
template<class R, class V> MRT_FL Range<R> range( const V& o, const V& d, R a, R b, const V& c, R rad,
		bool spot, const V& spotDir, R cosOuter ){
	Range<R> r;
	r.on = false;
	r.a = a;  r.b = b;  r.tm = r.D = r.th0 = r.th1 = R( 0 );
	r.f0 = a;
	if( !( a < b ) ) return r;
	if( spot && cosOuter > R( 0.01 ) && cosOuter < R( 0.99999 ) ){
		const V apex = c - spotDir * ( rad / R( sqrt( R( 1 ) - cosOuter * cosOuter ) ) );
		if( !cutToCone( o, d, apex, spotDir, cosOuter, r.a, r.b ) ) return r;
	}
	const V w = c - o;
	r.tm = R( dot( w, d ) );
	const V h = w - d * r.tm;
	r.D = R( sqrt( R( dot( h, h ) ) + rad * rad ) );
	if( !( r.D > R( 0 ) ) ) return r;
	r.th0 = R( atan( ( r.a - r.tm ) / r.D ) );
	r.th1 = R( atan( ( r.b - r.tm ) / r.D ) );
	r.on = r.th1 - r.th0 > R( 1e-6 );
	return r;
}

// the distance for a random number u
template<class R> MRT_FL R draw( const Range<R>& r, R u ){
	const R t = r.tm + r.D * R( tan( r.th0 + u * ( r.th1 - r.th0 ) ) );
	return t < r.a ? r.a : t > r.b ? r.b : t;
}

// its density at t, per unit of length
template<class R> MRT_FL R density( const Range<R>& r, R t ){
	if( !r.on || t < r.a || t > r.b ) return R( 0 );
	const R s = t - r.tm;
	return r.D / ( ( r.th1 - r.th0 ) * ( r.D * r.D + s * s ) );
}

// the density of the fog's own draw at t, a: where the ray enters it
template<class R> MRT_FL R fogDensity( R sigma, R a, R t ){ return sigma * R( exp( -sigma * ( t - a ) ) ); }

// mrt-203: where lamp paths share the light too (lamp.h), the equi-angular draw's part of the weight: its light samples
//  expected over the fog draw's, pe / pd. pe here is of the draw over all of the fog on the ray's line, not only
//  up to what the ray hits: a lamp path comes the other way and does not know that. It is never more than the
//  true pe, so no weight over pe grows
template<class R> MRT_FL R over( const Range<R>& whole, R pd, R t ){
	const R pe = density( whole, t );
	return pe > R( 0 ) ? pe < pd * R( 1e15 ) ? pe / pd : R( 1e15 ) : R( 0 );
}

} // namespace foglamp
} // namespace mrt

#endif
