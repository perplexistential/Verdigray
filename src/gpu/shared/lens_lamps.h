// *****************************************************************************
//    file: gpu/shared/lens_lamps.h
// purpose: A lamp the camera sees straight through its lens, sharp or blurred (mrt-181): a
//          point on the lamp joined to the pixel. One copy of the densities and the weight
//          for the CPU (path.cc, lamp_paths.cc) and the GPU (programs.cu).
//
// A camera ray meets a blurred lamp with the chance s, the share of the lens that sees it, and
// then brings the lamp's whole radiance: 1 / s times the pixel's light, a dot. A join picks a
// lamp, a point q on the lens and a point y on the lamp as q sees it, and follows y to q on to
// the film (lamp_lens.h lampFilm, or lamp.h thinFilm): it always lands on a pixel that shows
// the lamp. Both make the same rays, so the balance heuristic shares them. Per unit solid
// angle at q, with S samples a pixel and `perPixel` S joins a pixel of the whole picture:
//     camera  S            dirDensity / (area of the lens)
//     join    S  perPixel  pixels  p  pw / (area of the lens)
// ( p the lamp's pick, pw the density of the direction q to y ) and ratio() is their quotient, a
// function of the ray and its lamp alone. Either maker's light is then at most what the join
// brings without a weight, Le dirDensity / ( perPixel pixels p pw ): no 1 / s in it.
// *****************************************************************************

#ifndef MRT_GPU_LENS_LAMPS_H
#define MRT_GPU_LENS_LAMPS_H

#include "lamp.h"

namespace mrt {
namespace lenslamps {

// joins that a pixel showing a lamp gets for each of its camera samples (perPixel is chosen for
//  it, at most 1). Its lamp light then has the noise of this many times its samples
enum { JOINS = 16 };
enum { DIMS = 7 };		// of a join's random point: lamp, lens (2), lamp point (2), wavelength, time

// a lamp, or one face of it, with its part of the joins: those whose first coordinate (64 bits, so
//  that a small lamp among large ones, or one of many faces, has its exact chance) is below upTo
struct Pick {
	unsigned long long upTo;
	int lamp, emitter;			// emitter: the face (Scene::emitters), -1: a ball or a light
};
MRT_LP const Pick& pickOf( const Pick* P, int n, unsigned long long at ){
	int lo = 0, hi = n - 1;
	while( lo < hi ){
		const int mid = ( lo + hi ) >> 1;
		if( at < P[mid].upTo ) hi = mid; else lo = mid + 1;
	}
	return P[lo];
}

// The i-th of a set of evenly spread points, coordinate k: a Kronecker sequence, the steps
//  2^64 / g^(k + 1) with g^8 = g + 1 (the golden ratio's kin in 7 dimensions; Roberts 2018), as
//  whole numbers so that no precision is lost at any i. shift: random, one a coordinate
MRT_LP unsigned long long evenStep( int k ){
	const unsigned long long a[DIMS] = { 0xE95E1DD17D35800DULL, 0xD4BC74E13F3C782FULL, 0xC1EDBC5B5C68AC25ULL,
		0xB0C8AC50F0EDEF5DULL, 0xA127A31C56D1CDB5ULL, 0x92E852C80D153DB3ULL, 0x85EB75C3024385C3ULL };
	return a[k];
}

// the density of one pixel's camera rays per unit solid angle at the lens point q (lamp.h
//  lensDensity x distance^2 / cos at the lamp). cf: the ray against the axis
template<class V, class R>
MRT_LP R dirDensity( const lamp::LensCam<V, R>& c, R cf ){
	if( !( cf > c.least ) ) return R( 0 );		// (least: 0 but for a very wide lens, mrt-211)
	return c.lens == lamp::LENS_THIN ? c.wr * c.wr / ( c.ru * c.rv * cf * cf * cf ) : c.dens * cf;
}

// joins over camera rays, see the top
template<class R>
MRT_LP R ratio( R perPixel, R pixels, R p, R pw, R dirDens ){
	return dirDens > R( 0 ) ? perPixel * pixels * p * pw / dirDens : R( 0 );
}

// where the camera's ray from o along unit w crosses the plane of q; false: outside the disc the
//  joins draw from, so no join makes it
template<class V, class R>
MRT_LP bool lensPointOf( const lamp::LensCam<V, R>& c, const V& o, const V& w, V& q ){
	if( c.lens == lamp::LENS_THIN ){ q = o;  return true; }
	q = o - w * ( dot( o - c.eye, c.W ) / dot( w, c.W ) );
	const V e = q - c.eye;
	return dot( e, e ) < c.radius * c.radius;
}

// about how many pixels show a lamp inside the ball (at, r): its image and the lens's blur
//  (paraxial, enough for a pick's chance), and one more; 0: out of the picture. focus <= 0: infinity
template<class V, class R>
MRT_LP R covers( const lamp::LensCam<V, R>& c, const V& at, R r, R focus ){
	const R all = (R)c.w * (R)c.h;
	const V v = at - c.eye;
	const R z = -dot( v, c.W );
	if( !( z + r > R( 0 ) ) ) return R( 0 );
	if( !( z > R( 1.5 ) * r ) ){		// beside the lens or around it: 4096 rays over the film and the lens tell
		int seen = 0;
		for( int i = 0; i < 256; i++ ){
			R u = c.llu + (R)( i % 16 ) / R( 15 ) * (R)c.w * c.ru, y = c.llv + (R)( i / 16 ) / R( 15 ) * (R)c.h * c.rv;
			if( c.distort != R( 0 ) ) lamp::bend( c, u, y );
			bool any = false;
			for( int k = 0; k < 16 && !any; k++ ){
				const V q = lamp::lensPoint( c, ( (R)( k % 4 ) + R( 0.5 ) ) / R( 4 ), ( (R)( k / 4 ) + R( 0.5 ) ) / R( 4 ) );
				V d = c.U * u + c.Vv * y + c.W * c.wr;
				if( focus > R( 0 ) ) d = c.eye + d * ( -focus / c.wr ) - q;
				const V e = at - q;
				const R along = dot( e, d ), e2 = dot( e, e );
				any = e2 < r * r || ( along > R( 0 ) && ( e2 - r * r ) * dot( d, d ) < along * along );
			}
			seen += any;
		}
		return (R)seen / R( 256 ) * all;
	}
	const R blur = c.radius * (R)fabs( R( 1 ) / z - ( focus > R( 0 ) ? R( 1 ) / focus : R( 0 ) ) );
	const R size = ( r / ( z - r ) + blur ) * (R)fabs( c.wr ), a = size / (R)fabs( c.ru ), b = size / (R)fabs( c.rv );
	const R t = -c.wr / z;
	R fx = ( dot( v, c.U ) * t - c.llu ) / c.ru, fy = ( dot( v, c.Vv ) * t - c.llv ) / c.rv, more = R( 1 );
	if( c.distort != R( 0 ) ){		// mrt-211: its image is `more` times as large in area (lamp.h unbend), at the frame's corner `rim`
		const R K = c.distort, rim = R( 1 ) / ( ( R( 1 ) + K ) * ( R( 1 ) + R( 3 ) * K ) );
		R x = fx, y = fy;
		more = lamp::unbend( c, x, y );
		if( K > R( 0 ) ){
			if( more < rim ) more = rim;
			// the frame's rays reach 1 + K times as far out (for K < 0 less far than its corners: no change)
			fx = ( ( c.llu + fx * c.ru ) / ( R( 1 ) + K ) - c.llu ) / c.ru;
			fy = ( ( c.llv + fy * c.rv ) / ( R( 1 ) + K ) - c.llv ) / c.rv;
		}
		else if( !( more > R( 0 ) && more < rim ) ) more = rim;
	}
	// room for what the paraxial picture leaves out: the glass's distortion and colour
	const R mx = R( 1.2 ) * a + R( 0.05 ) * (R)c.w + R( 2 ), my = R( 1.2 ) * b + R( 0.05 ) * (R)c.h + R( 2 );
	if( fx < -mx || fy < -my || fx > (R)c.w + mx || fy > (R)c.h + my ) return R( 0 );
	const R n = R( 1 ) + R( 3.141592653589793 ) * a * b * more;
	return n < all ? n : all;
}

}	// namespace lenslamps
}	// namespace mrt

#endif
