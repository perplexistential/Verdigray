// *****************************************************************************
//    file: gpu/shared/glass_join.h
// purpose: Joins a lamp path's vertex to the camera through a clear glass ball (mrt-170,
//          `glass_join`): a surface lit through glass and seen in it. A straight ray joins
//          lamp paths to the camera only where nothing is in the way (lamp.h), so this light
//          was left to the camera's bounces, which find it by chance: bright dots in the ball.
//          Joining sub-paths through specular surfaces: Speierer, Hery, Villemin & Jakob
//          2018, "Caustic Connection Strategies for Bidirectional Path Tracing". One copy for
//          the CPU (doubles) and the GPU (floats): both tracers weigh a path alike.
//
// The eye E and the surface point D lie outside a ball (centre C, radius 1 here, index n > 1)
// at distances a and b. Every specular path between them stays in the plane of E, C and D and
// meets the ball at one angle of incidence t all along (sin t = s): it bounces off the outside
// (in = 0), or crosses it with `in` segments inside, in - 1 reflections there. Seen from C it
// turns from E to D by
//   turn(t) = 2 t - asin(s / a) - asin(s / b) + in (pi - 2 asin(s / n)).
// turn'(t) = 2 - cos t (1 / sqrt(a^2 - s^2) + 1 / sqrt(b^2 - s^2) + 2 in / sqrt(n^2 - s^2))
// only grows with t, as a, b, n > 1. So turn is convex on [0, pi/2], each value is taken at
// most twice, and Newton's method from the two ends finds both for certain: no random starts,
// no missed path. The path exists where turn is the angle ECD, gamma, or 2 pi - gamma, and so
// on round the ball.
//
// The measure: a tube of the eye's rays, sin e de dphi, meets D's side with the cross-section
// b^2 sin(gamma) |turn'| dt cos(delta) dphi (sin e = s / a, sin delta = s / b), so
//   steradians at E per unit area across the ray at D = s cos t / (a^2 b^2 cos e cos delta sin(gamma) |turn'|).
// The camera's paths take each branch at the glass by its Fresnel share, which goes into the
// density as picks() and into the light the same way; Beer's law goes into the light alone.
// *****************************************************************************

#ifndef MRT_GPU_GLASS_JOIN_H
#define MRT_GPU_GLASS_JOIN_H

#include "lamp.h"

namespace mrt {
namespace glassjoin {

// segments inside the ball at most (0: off its outside); what goes round longer stays the
//  camera paths' alone. MAX_WAYS: the paths for one `in` (turn < (in + 1) pi, two each)
enum { MAX_IN = 3, MAX_WAYS = 8 };

MRT_LP float  arcsin( float x ){ return asinf( x < 1.0f ? x : 1.0f ); }
MRT_LP double arcsin( double x ){ return asin( x < 1.0 ? x : 1.0 ); }
MRT_LP float  arc( float y, float x ){ return atan2f( y, x ); }
MRT_LP double arc( double y, double x ){ return atan2( y, x ); }
MRT_LP float  sine( float x ){ return sinf( x ); }
MRT_LP double sine( double x ){ return sin( x ); }
MRT_LP float  cosine( float x ){ return cosf( x ); }
MRT_LP double cosine( double x ){ return cos( x ); }
MRT_LP int newtonSteps( float ){ return 24; }		// enough where the root is double (it halves the error)
MRT_LP int newtonSteps( double ){ return 48; }
// fold: the least |turn'| joined. Where turn is flattest two paths merge and the density has no
//  bound, but turn' goes as the square root of what is left of turn, so a rounding error e in
//  turn is one of sqrt(e) in turn': a D that no path reaches can seem to have one, at almost any
//  density (floats drew a false bright arc in the ball). Both tracers get density 0 there and
//  the camera's paths keep that light. Measured in floats, lamp paths against doubles: up to 12
//  times too bright in a ring without it, within 0.02% from 0.003 up
template<class R> struct Num;
template<> struct Num<float>{ static MRT_LP float tiny( void ){ return 1e-7f; }  static MRT_LP float axis( void ){ return 1e-4f; }  static MRT_LP float fold( void ){ return 0.01f; } };
template<> struct Num<double>{ static MRT_LP double tiny( void ){ return 1e-15; }  static MRT_LP double axis( void ){ return 1e-9; }  static MRT_LP double fold( void ){ return 1e-6; } };

template<class V, class R> struct Ball { V c;  R r, n; };

// E and D around a ball: distances over r, unit directions from the centre, the angle between
template<class V, class R> struct Pair { R a, b, sinG, gamma;  V uE, side; };

template<class V, class R>
MRT_LP bool pairOf( const Ball<V, R>& q, const V& E, const V& D, Pair<V, R>& P ){
	const V e = E - q.c, d = D - q.c;
	const R le = lamp::root( dot( e, e ) ), ld = lamp::root( dot( d, d ) );
	P.a = le / q.r;  P.b = ld / q.r;
	if( !( P.a > R( 1.000001 ) && P.b > R( 1.000001 ) ) ) return false;		// both outside
	P.uE = e * ( R( 1 ) / le );
	const V u = d * ( R( 1 ) / ld ), x = cross( P.uE, u );
	P.sinG = lamp::root( dot( x, x ) );
	P.gamma = arc( P.sinG, dot( P.uE, u ) );
	V s = cross( x, P.uE );		// across uE, on D's side
	R l = lamp::root( dot( s, s ) );
	if( !( l > R( 0 ) ) ){		// in line with the centre: any side
		V k;
		k.x = k.y = k.z = R( 0 );
		if( (R)fabs( P.uE.x ) < R( 0.9 ) ) k.x = R( 1 ); else k.y = R( 1 );
		s = cross( k, P.uE );
		l = lamp::root( dot( s, s ) );
	}
	P.side = s * ( R( 1 ) / l );
	return true;
}

template<class R>
MRT_LP R turnRate( R a, R b, R n, int in, R s, R c ){
	const R s2 = s * s;
	return R( 2 ) - c * ( R( 1 ) / lamp::root( a * a - s2 ) + R( 1 ) / lamp::root( b * b - s2 )
		+ R( 2 * in ) / lamp::root( n * n - s2 ) );
}
template<class R>
MRT_LP R turn( R a, R b, R n, int in, R t, R s ){
	return R( 2 ) * t - arcsin( s / a ) - arcsin( s / b )
		+ R( in ) * ( R( 3.141592653589793 ) - R( 2 ) * arcsin( s / n ) );
}

// all paths with `in` segments inside: their angles of incidence, and the way round the
//  ball each takes (+1: toward P.side); the number found
template<class V, class R>
MRT_LP int ways( const Pair<V, R>& P, R n, int in, R* t, int* way ){
	const R half = R( 1.5707963267948966 ), pi = R( 3.141592653589793 );
	const R top = turn( P.a, P.b, n, in, half, R( 1 ) ), start = R( in ) * pi;
	// where turn is least
	R low = R( 0 ), least = start;
	if( turnRate( P.a, P.b, n, in, R( 0 ), R( 1 ) ) < R( 0 ) ){
		// turnRate = 0 as sum of w c / sqrt( A + c c ) = 2 in c = cos t: rising and concave,
		//  so Newton from c = 0 climbs to the root and never passes it
		const R A = P.a * P.a - R( 1 ), B = P.b * P.b - R( 1 ), M = n * n - R( 1 );
		R c = R( 0 );
		for( int i = newtonSteps( R( 0 ) ); i > 0; i-- ){
			const R cc = c * c, qa = R( 1 ) / ( A + cc ), qb = R( 1 ) / ( B + cc ), qm = R( 1 ) / ( M + cc );
			const R ra = lamp::root( qa ), rb = lamp::root( qb ), rm = lamp::root( qm ) * R( 2 * in );
			const R step = ( R( 2 ) - c * ( ra + rb + rm ) ) / ( A * qa * ra + B * qb * rb + M * qm * rm );
			c = c + step;
			if( !( step > R( 4 ) * Num<R>::tiny() * c ) ) break;
		}
		if( c > R( 1 ) ) c = R( 1 );
		const R sn = lamp::root( R( 1 ) - c * c );
		low = arc( sn, c );
		least = turn( P.a, P.b, n, in, low, sn );
	}
	int k = 0;
	for( int i = 0; i < 2 * MAX_IN; i++ ){
		const R g = i & 1 ? R( i + 1 ) * pi - P.gamma : R( i ) * pi + P.gamma;
		if( g > top && g > start ) break;
		if( g < least ) continue;
		for( int side = 0; side < 2 && k < MAX_WAYS; side++ ){
			if( side == 0 ? g > top : ( g > start || !( low > R( 0 ) ) ) ) continue;
			R x = side == 0 ? half : R( 0 );
			for( int j = newtonSteps( R( 0 ) ); j > 0; j-- ){
				const R s = sine( x ), d = turnRate( P.a, P.b, n, in, s, cosine( x ) );
				if( side == 0 ? !( d > R( 0 ) ) : !( d < R( 0 ) ) ) break;
				const R step = ( turn( P.a, P.b, n, in, x, s ) - g ) / d;
				x = x - step;
				if( side == 0 ? x < low : x > low ) x = low;
				if( (R)fabs( step ) < R( 4 ) * Num<R>::tiny() ) break;
			}
			t[k] = x;
			way[k++] = i & 1 ? -1 : 1;
		}
	}
	return k;
}

// steradians at the eye per unit area across the ray at D (see the top); s, c: sin and cos t
template<class R>
MRT_LP R spread( R a, R b, R n, R r, int in, R sinG, R s, R c ){
	const R d = (R)fabs( turnRate( a, b, n, in, s, c ) );
	if( !( d > Num<R>::fold() ) ) return R( 0 );
	// in line with the centre: s / sin(gamma) goes to 1 / |turn'|. (Not the bright ring behind
	//  the ball, s > 0 there: its density has no bound, and the weight takes care of it)
	const R q = sinG < Num<R>::axis() && s < R( 10 ) * Num<R>::axis() ? R( 1 ) / d : s / sinG;
	return q * c / ( a * a * b * b * r * r * d
		* lamp::root( R( 1 ) - s * s / ( a * a ) ) * lamp::root( R( 1 ) - s * s / ( b * b ) ) );
}

// the product of the Fresnel shares along the path, all at the same angle: path.cc's picks
template<class R>
MRT_LP R picks( R n, int in, R s, R c ){
	const R ct = lamp::root( R( 1 ) - s * s / ( n * n ) );
	const R rs = ( c - n * ct ) / ( c + n * ct ), rp = ( n * c - ct ) / ( n * c + ct );
	const R F = R( 0.5 ) * ( rs * rs + rp * rp );
	if( in == 0 ) return F;
	R f = ( R( 1 ) - F ) * ( R( 1 ) - F );
	for( int i = 1; i < in; i++ ) f = f * F;
	return f;
}
// its length inside the ball, for Beer's law
template<class R>
MRT_LP R inside( R n, R r, int in, R s ){ return R( 2 * in ) * r * lamp::root( R( 1 ) - s * s / ( n * n ) ); }

// vertex i (0 .. in) of a path, from the eye on
template<class V, class R>
MRT_LP V vertex( const Ball<V, R>& q, const Pair<V, R>& P, int way, R t, R s, int i ){
	const R f = t - arcsin( s / P.a ) + R( i ) * ( R( 3.141592653589793 ) - R( 2 ) * arcsin( s / q.n ) );
	return q.c + ( P.uE * cosine( f ) + P.side * ( R( way ) * sine( f ) ) ) * q.r;
}

// one pixel's camera rays along unit w, per steradian (lamp::pixelDensity's film part)
template<class V, class R>
MRT_LP R pixelRate( const lamp::Cam<V, R>& c, const V& w ){
	const R cf = (R)fabs( dot( w, c.W ) ), df = (R)fabs( c.wr ) / cf;
	return df * df / ( c.ru * c.rv * cf );
}

// lamp::pixelDensity through the ball: the density at D, per unit area of a surface whose
//  normal makes cosD with the path, of the camera paths that left the eye along w and went
//  `in` segments through ball q, where a lamp path tries this ball one time in K (a lamp path
//  is then a K-th as likely, the same as K times as many camera paths). For both tracers:
//  the camera's knows w and `in`, the lamp's found them by ways()
template<class V, class R>
MRT_LP R density( const lamp::Cam<V, R>& cam, const Ball<V, R>& q, R K, const V& D, const V& w, int in, R cosD ){
	Pair<V, R> P;
	if( !pairOf( q, cam.eye, D, P ) ) return R( 0 );
	const V x = cross( P.uE, w );
	const R s = P.a * lamp::root( dot( x, x ) );
	if( !( s < R( 1 ) ) ) return R( 0 );
	const R c = lamp::root( R( 1 ) - s * s );
	const R v = K * pixelRate( cam, w ) * spread( P.a, P.b, q.n, q.r, in, P.sinG, s, c ) * picks( q.n, in, s, c ) * (R)fabs( cosD );
	return v < R( 1e30 ) ? v : R( 0 );		// (on a focus of the eye's rays, or not a number)
}

// the share of the picture's pixels a ball covers, about (all of it, also what is off the
//  picture); 0: it is off the picture or behind the camera, or the camera is in it
template<class V, class R>
MRT_LP R covers( const lamp::Cam<V, R>& c, const Ball<V, R>& q ){
	const V v = q.c - c.eye;
	const R d2 = dot( v, v ), s2 = q.r * q.r / d2;
	if( !( s2 < R( 1 ) ) ) return R( 0 );
	const R u1 = c.llu + R( c.w ) * c.ru, v1 = c.llv + R( c.h ) * c.rv;
	const V z = c.W * c.wr, e[4] = { c.U * c.llu + c.Vv * c.llv + z, c.U * u1 + c.Vv * c.llv + z,
		c.U * u1 + c.Vv * v1 + z, c.U * c.llu + c.Vv * v1 + z }, mid = e[0] + e[2];
	if( dot( v, z ) < -q.r * lamp::root( dot( z, z ) ) ) return R( 0 );
	for( int i = 0; i < 4; i++ ){		// beyond one of the picture's four sides, seen from the eye
		const V n = cross( e[i], e[( i + 1 ) & 3] );
		const R side = dot( n, mid ) > R( 0 ) ? R( 1 ) : R( -1 );
		if( dot( n, v ) * side < -q.r * lamp::root( dot( n, n ) ) ) return R( 0 );
	}
	const R sr = R( 6.283185307179586 ) * s2 / ( R( 1 ) + lamp::root( R( 1 ) - s2 ) );
	return sr * pixelRate( c, v * ( R( 1 ) / lamp::root( d2 ) ) ) / ( R( c.w ) * R( c.h ) );
}

}	// namespace glassjoin
}	// namespace mrt

#endif
