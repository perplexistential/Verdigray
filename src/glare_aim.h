// *****************************************************************************
//    file: glare_aim.h
// purpose: mrt-186, `glare_aimed`: the veiling glare's scattered camera rays (camera_optics.h
//          glareScatter) aimed at the bright places. Host and GPU.
// *****************************************************************************
//
// A scattered ray turns from w0 to w. Drawn from the pattern g alone it keeps weight 1, so a
// small bright place far away is a rare hit at full strength: a dot. Here it is drawn from
//
//     q = g                                where w is near w0 (under AIM_NEAR; g's mass there is m)
//     q = (1 - a) g + a (1 - m) p          elsewhere (p may reach a little into the near part: + there too)
//
// with weight g / q (one-sample balance heuristic; Veach and Guibas 1995), a = GLARE_AIM_SHARE.
// p follows S(w) g(w | w0): S is the root mean square of the light from w in a small cell of
// directions, from a first pass whose samples are thrown away (mray.cc glareFirstPass). The
// mean is right for any S; the weight is at most 1 / (1 - a), also where the first pass missed
// a bright place. The near part is the pattern's alone because its peak (0.02 degrees) is far
// finer than a cell: p, flat in a cell, would only scatter those rays' weights.
//
// The map: directions on the equal-area octahedral square (Clarberg 2008), 2^AIM_LEVELS cells a
// side, with the sums over 2 x 2, 4 x 4, ... cells above it. For one w0, g is about the same
// all over a node that is small against its distance from w0, so p picks such a node (aimCut;
// Barnes and Hut 1986) by its sum x g there, and in it a cell by S alone.

#ifndef GLARE_AIM_H
#define GLARE_AIM_H

#include "camera_optics.h"

namespace optics {

enum { AIM_LEVELS = 10 };
#define GLARE_AIM_SHARE 0.5

// S summed over each node; level l starts at (4^l - 1) / 3, its 2^l x 2^l nodes row by row
struct AimView { const float* sum; };
OPT_HD int aimLevelStart( int l ){ return ( ( 1 << ( 2 * l ) ) - 1 ) / 3; }
OPT_HD float aimSum( const AimView& A, int l, int x, int y ){ return A.sum[aimLevelStart( l ) + ( y << l ) + x]; }

// the unit square to the unit sphere, equal areas to equal areas (Clarberg 2008), and back
template<class T> OPT_HD V3<T> aimDir( T sx, T sy ){
	const T u = T( 2 ) * sx - T( 1 ), v = T( 2 ) * sy - T( 1 ), au = ofabs( u ), av = ofabs( v );
	const T sd = T( 1 ) - ( au + av ), d = ofabs( sd ), r = T( 1 ) - d;
	const T ph = ( r == T( 0 ) ? T( 1 ) : ( av - au ) / r + T( 1 ) ) * T( 0.78539816339744831 );
	const T z = sd < T( 0 ) ? -( T( 1 ) - r * r ) : T( 1 ) - r * r, s = r * osqrt( T( 2 ) - r * r );
	const T x = s * ocos( ph ), y = s * osin( ph );
	return v3<T>( u < T( 0 ) ? -x : x, v < T( 0 ) ? -y : y, z );
}
template<class T> OPT_HD void aimSquare( V3<T> d, T& sx, T& sy ){
	const T x = ofabs( d.x ), y = ofabs( d.y ), z = ofabs( d.z );
	const T r = osqrt( T( 1 ) - z > T( 0 ) ? T( 1 ) - z : T( 0 ) );
	const T b = x == T( 0 ) && y == T( 0 ) ? T( 0 ) : oatan2( y, x ) * T( 0.63661977236758134 );
	T v = b * r, u = r - v;
	if( d.z < T( 0 ) ){ const T t = u;  u = T( 1 ) - v;  v = T( 1 ) - t; }
	sx = T( 0.5 ) * ( ( d.x < T( 0 ) ? -u : u ) + T( 1 ) );
	sy = T( 0.5 ) * ( ( d.y < T( 0 ) ? -v : v ) + T( 1 ) );
}
OPT_HD int aimClamp( int i, int n ){ return i < 0 ? 0 : i > n - 1 ? n - 1 : i; }

// the near part ends at this bin of the pattern's table: the first edge past AIM_NEAR degrees,
//  about 3 radii of a cell
#define AIM_NEAR 0.3
OPT_HD int aimNearBin( const GlareView& G ){
	return (int)( olog1p( (float)AIM_NEAR * 0.017453293f / G.a ) / G.ds ) + 1;
}

// g for the pick of a node, by the wings' formula (camera_optics.h), at d radians from w0 (any
//  positive function would do)
template<class T> OPT_HD T aimG( T d ){
	const T t = T( 1 ) / ( d * T( 57.295779513082321 ) + T( 0.02 ) );
	return ( T( 9.99498 ) * t + T( 9.98706 ) ) * t * t;
}

// The nodes p picks from, for w0: visit( level, x, y, weight ), in a fixed order
template<class T, class F> OPT_HD void aimCut( const AimView& A, V3<T> w0, F&& visit ){
	int stack[3 * AIM_LEVELS + 4], top = 0;			// level << 24 | y << 12 | x
	stack[top++] = 0;
	while( top ){
		const int e = stack[--top], l = e >> 24, y = ( e >> 12 ) & 4095, x = e & 4095;
		const T S = (T)aimSum( A, l, x, y );
		if( !( S > T( 0 ) ) ) continue;
		const T side = T( 1 ) / (T)( 1 << l ), r = T( 2 ) * side;	// the disc of the same area: 4 pi side^2 = pi r^2
		const V3<T> w = aimDir<T>( ( (T)x + T( 0.5 ) ) * side, ( (T)y + T( 0.5 ) ) * side ) - w0;
		const T d2 = dot( w, w );
		if( l < AIM_LEVELS && ( l < 3 || r * r > T( 0.25 ) * d2 ) ){
			for( int k = 3; k >= 0; k-- )
				stack[top++] = ( l + 1 ) << 24 | ( 2 * y + ( k >> 1 ) ) << 12 | ( 2 * x + ( k & 1 ) );
			continue;
		}
		// not the near part; and the pattern ends at 90 degrees
		if( d2 >= T( ( AIM_NEAR * 0.017453292519943296 ) * ( AIM_NEAR * 0.017453292519943296 ) ) && d2 < T( 2 ) )
			visit( l, x, y, S * aimG<T>( osqrt( d2 ) ) );
	}
}

// p's density a steradian in the cell (cx, cy), under a node of level l picked with chance pn
template<class T> OPT_HD T aimPdf( const AimView& A, int l, int nx, int ny, T pn, int cx, int cy ){
	return pn * (T)aimSum( A, AIM_LEVELS, cx, cy ) / (T)aimSum( A, l, nx, ny )
		* ( (T)( 1 << AIM_LEVELS ) * (T)( 1 << AIM_LEVELS ) / T( 12.566370614359173 ) );
}

// from the node (l, x, y) down to a cell, by S; (u, v) in: uniform, out: uniform again, for the
//  place in the cell (hierarchical sample warping, Clarberg and others 2005)
template<class T> OPT_HD void aimDescend( const AimView& A, int l, int& x, int& y, T& u, T& v ){
	for( ; l < AIM_LEVELS; l++ ){
		x *= 2;  y *= 2;
		const T s00 = (T)aimSum( A, l + 1, x, y ), s10 = (T)aimSum( A, l + 1, x + 1, y ),
			s01 = (T)aimSum( A, l + 1, x, y + 1 ), s11 = (T)aimSum( A, l + 1, x + 1, y + 1 );
		const T left = ( s00 + s01 ) / ( s00 + s10 + s01 + s11 );
		T low;
		if( u < left ){ u /= left;  low = s00 / ( s00 + s01 ); }
		else{ u = ( u - left ) / ( T( 1 ) - left );  x++;  low = s10 / ( s10 + s11 ); }
		if( v < low ) v /= low;
		else{ v = ( v - low ) / ( T( 1 ) - low );  y++; }
	}
}

}	// namespace optics

#endif
