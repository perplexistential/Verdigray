// *****************************************************************************
//    file: glare_aim.h
// purpose: mrt-186, `glare_aimed`: the veiling glare's scattered camera rays (camera_optics.h
//          glareScatter) aimed at the bright places. Host and GPU.
// *****************************************************************************
//
// The scattered rays turn from w0 to w by the pattern g. A share F of the camera rays, each at
// weight 1, makes a small bright place far away a rare hit at full strength: a dot. Here:
//
// * The near part of g, under AIM_NEAR degrees (its mass is m), stays as it is: those rays land
//   where the unscattered ones do, and g's peak (0.02 degrees) is far finer than the map.
// * The far part, F (1 - m) = Ff of the light, gets a share Pf of the pixel's camera rays
//   (aimFarShare), each with weight Ff / Pf; the other rays weigh (1 - Ff) / (1 - Pf). Two sums
//   of random terms are best sampled in proportion to share x root mean square, and the map has
//   both: the far glare's about the pixel, and the pixel's own. So a dark pixel in the halo of a
//   bright thing sends more rays far, a bright one hardly any. Pf is a power of 1/2 and the same
//   for the whole pixel, so its stratified samples split exactly and the weights add no noise.
// * A far ray is drawn from q = (1 - a) g / (1 - m) + a p, with weight g / (1 - m) / q (one-sample
//   balance heuristic; Veach and Guibas 1995), a = GLARE_AIM_SHARE. p follows S(w) g(w | w0): S is
//   the root mean square of the light from w in a small cell of directions, from a first pass whose
//   samples are thrown away (mray.cc glareFirstPass, gpu_host.cc; traced_camera.cc AimMap).
//
// The mean is right for any S and Pf. A far hit weighs at most Ff / Pf / (1 - a), also where the
// first pass missed a bright place.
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
#define GLARE_AIM_SHARE 0.75

// sum: S summed over each node; level l starts at (4^l - 1) / 3, its 2^l x 2^l nodes row by row.
//  own: a cell's root mean square with the lamps in direct view, which S leaves out (they are
//  glareDirect's): what a ray that is not scattered brings
struct AimView { const float* sum; const float* own; };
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
template<class T> OPT_HD int aimCell( V3<T> w ){
	const int N = 1 << AIM_LEVELS;
	T sx, sy;
	aimSquare<T>( w, sx, sy );
	return aimClamp( (int)( sy * (T)N ), N ) * N + aimClamp( (int)( sx * (T)N ), N );
}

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

// The nodes p picks from, for w0: visit( level, x, y, weight ), in a fixed order, until it says
//  true. It goes from node to node by their numbers alone: no stack, for the card
template<class T, class F> OPT_HD void aimCut( const AimView& A, V3<T> w0, F&& visit ){
	int l = 0, x = 0, y = 0;
	while( true ){
		bool down = false;
		const T S = (T)aimSum( A, l, x, y );
		if( S > T( 0 ) ){
			const T side = T( 1 ) / (T)( 1 << l ), r = T( 2 ) * side;	// the disc of the same area: 4 pi side^2 = pi r^2
			const V3<T> w = aimDir<T>( ( (T)x + T( 0.5 ) ) * side, ( (T)y + T( 0.5 ) ) * side ) - w0;
			const T d2 = dot( w, w );
			down = l < AIM_LEVELS && ( l < 3 || r * r > T( 0.25 ) * d2 );
			// not the near part; and the pattern ends at 90 degrees
			if( !down && d2 >= T( ( AIM_NEAR * 0.017453292519943296 ) * ( AIM_NEAR * 0.017453292519943296 ) ) && d2 < T( 2 )
					&& visit( l, x, y, S * aimG<T>( osqrt( d2 ) ) ) ) return;
		}
		if( down ){ l++;  x *= 2;  y *= 2;  continue; }
		while( l > 0 && ( x & 1 ) && ( y & 1 ) ){ l--;  x >>= 1;  y >>= 1; }		// the last of its four
		if( l == 0 ) return;
		if( x & 1 ){ x--;  y++; }
		else x++;
	}
}

// The pixel's far share Pf (above), w0 its middle's direction: a power of 1/2, 1/2 to 1/16
template<class T> OPT_HD T aimFarShare( const AimView& A, const GlareView& G, V3<T> w0, T Ff ){
	T far = 0;
	aimCut<T>( A, w0, [&]( int, int, int, T w ){ far += w;  return false; } );
	// from sums over cells of S x aimG to the integral of S x the pattern's density
	const T near = T( AIM_NEAR * 0.017453292519943296 );
	far *= glarePdf<T>( G, T( 0.25 ) * near * near ) / aimG<T>( near ) * T( 12.566370614359173 ) / ( (T)( 1 << AIM_LEVELS ) * (T)( 1 << AIM_LEVELS ) );
	const T own = ( T( 1 ) - Ff ) * (T)A.own[aimCell<T>( w0 )];
	far *= Ff / ( T( 1 ) - (T)G.cdf[aimNearBin( G )] );
	const T best = far + own > T( 0 ) ? far / ( far + own ) : T( 0 );
	return best > T( 0.35355339 ) ? T( 0.5 ) : best > T( 0.17677670 ) ? T( 0.25 ) : best > T( 0.08838835 ) ? T( 0.125 ) : T( 0.0625 );
}

// p's density a steradian in the cell (cx, cy), under a node of level l picked with chance pn
template<class T> OPT_HD T aimPdf( const AimView& A, int l, int nx, int ny, T pn, int cx, int cy ){
	return pn * (T)aimSum( A, AIM_LEVELS, cx, cy ) / (T)aimSum( A, l, nx, ny )
		* ( (T)( 1 << AIM_LEVELS ) * (T)( 1 << AIM_LEVELS ) / T( 12.566370614359173 ) );
}

// from the node (l, x, y) down to a cell, by S; (u, v) in: uniform, out: uniform again, for the
//  place in the cell (hierarchical sample warping, Clarberg and others 2005)
template<class T> OPT_HD void aimDescend( const AimView& A, int l, int& x, int& y, T& u, T& v ){
	const T most = T( 0.999999 );		// rounding never leads to a cell with no light
	for( ; l < AIM_LEVELS; l++ ){
		x *= 2;  y *= 2;
		const T s00 = (T)aimSum( A, l + 1, x, y ), s10 = (T)aimSum( A, l + 1, x + 1, y ),
			s01 = (T)aimSum( A, l + 1, x, y + 1 ), s11 = (T)aimSum( A, l + 1, x + 1, y + 1 );
		const T left = ( s00 + s01 ) / ( s00 + s10 + s01 + s11 );
		T low;
		bool upper;
		if( u < left || !( s10 + s11 > T( 0 ) ) ){ u /= left;  low = s00 / ( s00 + s01 );  upper = s01 > T( 0 ); }
		else{ u = ( u - left ) / ( T( 1 ) - left );  x++;  low = s10 / ( s10 + s11 );  upper = s11 > T( 0 ); }
		if( v < low || !upper ) v /= low;
		else{ v = ( v - low ) / ( T( 1 ) - low );  y++; }
		if( u > most ) u = most;
		if( v > most ) v = most;
	}
}

// A far scattered ray's direction about w0, by (u, v), and its weight: the far part of the
//  pattern (mass 1 - m, m that of its table's first `bin` bins) over the density it was drawn with
template<class T> OPT_HD V3<T> aimScatter( const AimView& A, const GlareView& G, V3<T> w0, T u, T v, int bin, T m, T& weight ){
	const int N = 1 << AIM_LEVELS;
	T total = 0, g;
	aimCut<T>( A, w0, [&]( int, int, int, T w ){ total += w;  return false; } );
	const T share = total > T( 0 ) ? T( GLARE_AIM_SHARE ) : T( 0 );
	V3<T> w;
	int l = -1, nx = 0, ny = 0, cx, cy;		// the node w is in, and the cell
	T wn = 0;
	if( u < share ){		// aimed
		T t = u / share * total;
		aimCut<T>( A, w0, [&]( int al, int ax, int ay, T aw ){
			l = al;  nx = ax;  ny = ay;  wn = aw;
			if( t < aw ) return true;
			t -= aw;
			return false;
		} );
		u = t / wn;
		if( u > T( 0.999999 ) ) u = T( 0.999999 );
		cx = nx;  cy = ny;
		aimDescend<T>( A, l, cx, cy, u, v );
		w = aimDir<T>( ( (T)cx + u ) / (T)N, ( (T)cy + v ) / (T)N );
	}
	else{					// by the pattern
		w = glareScatter<T>( G, w0, m + ( u - share ) / ( T( 1 ) - share ) * ( T( 1 ) - m ), v, g );
		T sx, sy;
		aimSquare<T>( w, sx, sy );
		cx = aimClamp( (int)( sx * (T)N ), N );  cy = aimClamp( (int)( sy * (T)N ), N );
		aimCut<T>( A, w0, [&]( int al, int ax, int ay, T aw ){
			if( cx >> ( AIM_LEVELS - al ) != ax || cy >> ( AIM_LEVELS - al ) != ay ) return false;
			l = al;  nx = ax;  ny = ay;  wn = aw;
			return true;
		} );
	}
	const T hv = glareHav<T>( w0, w ), p = l >= 0 ? aimPdf<T>( A, l, nx, ny, wn / total, cx, cy ) : T( 0 );
	g = hv < (T)G.h[bin] ? T( 0 ) : glarePdf<T>( G, hv ) / ( T( 1 ) - m );	// (an aimed ray in the near part: not its light)
	weight = g > T( 0 ) ? g / ( ( T( 1 ) - share ) * g + share * p ) : T( 0 );
	return w;
}

// A first pass's ray: the cell it went to (-1: none), the brightest channel of its light, without
//  the lamps in direct view and with them. One of these per launch pixel on the card
struct AimHit { int cell; float light, own; };
// the first pass takes one in AIM_PASS of the picture's samples; one in four of its rays (one in
//  two, if there are two) looks outside the frame
enum { AIM_PASS = 16 };
#define AIM_SEED 0x6D72742D313836ULL		// with the picture's
OPT_HD int aimPassSamples( int n ){ return n / AIM_PASS > 2 ? n / AIM_PASS : 2; }
OPT_HD bool aimOutside( int k ){ return k % 4 == 1; }

}	// namespace optics

#endif
