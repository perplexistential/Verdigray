// *****************************************************************************
//    file: gpu/shared/lamp_draw.h
// purpose: Drawing a path's wavelength from the lamps (`lamp_wavelengths`, mrt-185;
//          CPU and GPU): a density made of 1 nm steps, in each a constant h times a
//          straight line between g's values at its ends, as a spectrum itself is one
//          (spectral.h Curve). So a lamp's line divided by its density is flat, up its
//          sides too. spectral.h LampDraw fills the tables; it also
//          has the limit on one path's weight.
//
// A table t of 3 N + 1 floats: h[N], g[N], and the running integral cum[N + 1] of h g
// from 300 nm; step i goes from 300 + i to 301 + i nm (the last h is 0).
// *****************************************************************************

#ifndef MRT_LAMP_DRAW_H
#define MRT_LAMP_DRAW_H

#include <math.h>

#if defined( __CUDACC__ )
#  define MRT_LD __host__ __device__ __forceinline__
#else
#  define MRT_LD inline
#endif

namespace mrt {
namespace lampdraw {

enum { N = 531, SIZE = 3 * N + 1 };		// spectral::N

// the step l is in, and how far into it
template<class T> MRT_LD int stepOf( T l, T& f ){
	const T x = l - (T)300;
	int i = x > (T)0 ? (int)x : 0;
	i = i < N - 2 ? i : N - 2;
	f = x - (T)i;
	return i;
}
// g at l; h is t[stepOf( l )]
template<class T> MRT_LD T lineAt( const float* t, T l ){
	T f;
	const int i = stepOf( l, f );
	return t[N + i] * ( (T)1 - f ) + t[N + i + 1] * f;
}
// the integral of h g from 300 nm to l
template<class T> MRT_LD T upTo( const float* t, T l ){
	if( !( l > (T)300 ) ) return (T)0;
	if( l >= (T)( 300 + N - 1 ) ) return t[3 * N];
	T f;
	const int i = stepOf( l, f );
	const T a = t[N + i], b = t[N + i + 1];
	return t[2 * N + i] + t[i] * ( a * f + ( b - a ) * f * f / (T)2 );
}
// a wavelength from u in [0, 1), in proportion to h g below l; 0: there is nothing there
template<class T> MRT_LD T draw( const float* t, T u, T l ){
	const T all = upTo( t, l );
	if( !( all > (T)0 ) ) return (T)0;
	const T want = u * all;
	const float* cum = t + 2 * N;
	int lo = 0, hi = N + 1;				// the first cum > want
	while( lo < hi ){
		const int mid = ( lo + hi ) >> 1;
		if( cum[mid] <= want ) lo = mid + 1; else hi = mid;
	}
	int i = lo - 1;
	i = i < 0 ? 0 : i > N - 2 ? N - 2 : i;
	while( i > 0 && !( cum[i + 1] > cum[i] ) ) i--;		// (rounding at the very end)
	// h ( a f + ( b - a ) f^2 / 2 ) = r
	const T a = t[N + i], b = t[N + i + 1], r = ( want - cum[i] ) / t[i];
	const T root = a * a + (T)2 * ( b - a ) * r, den = a + (T)sqrt( root > (T)0 ? root : (T)0 );
	T f = den > (T)0 ? (T)2 * r / den : (T)0;
	const T edge = (T)1e-3;				// g can be 0 at an end: not on it
	f = f > edge ? f : edge;
	f = f < (T)1 - edge ? f : (T)1 - edge;
	const T x = (T)( 300 + i ) + f;
	return x < l ? x : l;
}

// mrt-202, `--even-sets` (spectral.h evenShape): the shape by which the table's g was multiplied, N values
template<class T> MRT_LD T shapeAt( const float* shape, T l ){
	T f;
	const int i = stepOf( l, f );
	return shape[i] * ( (T)1 - f ) + shape[i + 1] * f;
}
// A path's n wavelengths stand at u0 + j / n, u0 in [0, 1 / n), and where it must go on with one (dispersive glass, a layered
//  material, a wax's walk) that is the one it began with. The shape is for the n together: alone, the red that it made rarer was worth
//  more each time. So the one is picked (v) as often as the shape made it rarer: then it is drawn as without the shape. Returned: which j.
//  often[k]: how often the k-th from there on (j + k, round) is picked, over an even pick's 1 / n; the one alone counts 1 / often[0].
//  The pick changes nothing while the n go on together, as they all count
template<class T> MRT_LD int loneLane( const float* t, const float* shape, T u0, int n, T v, T* often ){
	enum { MOST = 8 };
	T a[MOST], sum = (T)0;
	for( int j = 0; j < n; j++ ){
		const T l = draw( t, u0 + (T)j / (T)n, (T)( 300 + N - 1 ) ), s = l > (T)0 ? shapeAt( shape, l ) : (T)0;
		sum += a[j] = s > (T)0 ? (T)1 / s : (T)0;
	}
	T want = v * sum;
	int at = 0;
	for( int j = 0; j < n; j++ ) if( a[j] > (T)0 ){
		at = j;
		want -= a[j];
		if( want < (T)0 ) break;
	}
	for( int k = 0; k < n; k++ ) often[k] = sum > (T)0 ? a[( at + k ) % n] * (T)n / sum : (T)1;
	return at;
}

} // namespace lampdraw
} // namespace mrt

#endif
