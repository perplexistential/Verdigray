// *****************************************************************************
//    file: gpu/shared/strand.h
// purpose: Lamp paths at a hair (lamp_paths.cc, programs.cu __raygen__lamps) and the camera's weights there (path.cc,
//          programs.cu tracePath): one copy for both, in doubles and in floats.
//
// The hair model (hair_bsdf.h) has the light go through the fibre: what comes in at one place leaves at the same place,
// whichever side it is on. So a camera's light sample may start on the far side of the strand from the lamp, and its ray
// skips the segment it leaves (hair.h hairSkip). A straight line crosses a strand twice, and a lamp path that is to make
// every path the camera makes must stand at both crossings:
//   x1, where it strikes, and x2, where the same line leaves the tube (leaves() below), lit if nothing else is between.
// Joined to the camera: both, each if its side faces the camera. The light there: beta f cos / |n.wi| (n.wi of either sign).
// Going on: the way o is drawn from the model as seen from where the light came from (wi); then a crossing whose side faces
// o: of two, either (1/2), of one, that one. Both crossings have the same offset h across the fibre, so the draw is the same.
//   the light:        f cos( wi seen from o ) |n.o| / ( |n.wi| chance q ),  q: the draw's density
//   lamp::tilt's part of the weight: the density of the camera's bounce over the lamp path's: onFactor()
// A weight may be any function of the path alone: pick() is what the chance would be on a straight strand, asked of the one
// crossing that both sides know. Checked against the camera's own makers: straight, bent and one strand behind another
// (mrt-206; surface_check on_strand.h).
//
// A strand ends in flat discs, across it. On a disc the hair model is asked with the normal of the tube (out from the middle line,
// so h is as on the side), but light and camera meet the disc by its own true face, along the strand: that is n here.
//
// n: the tube's normal at the crossing, T: along the strand, wi: toward the light, o or wo: the way out: all unit.
// *****************************************************************************

#ifndef MRT_GPU_STRAND_H
#define MRT_GPU_STRAND_H

#include "layered_walk.h"

namespace mrt {
namespace strand {

using lw::V3;
using lw::dotv;

// |n.wi| and |n.o| under this: no lamp path stands there
template< class R > MRT_LW R least( void ){ return R( 1e-6 ); }

// the chance that a lamp path takes this crossing for its way out o
template< class R > MRT_LW R pick( V3<R> T, V3<R> n, V3<R> wi, V3<R> o ){
	if( !( dotv( n, o ) > R( 0 ) ) ) return R( 0 );
	const V3<R> across = wi - T * dotv( wi, T );
	const R l2 = dotv( across, across );
	if( !( l2 > R( 0 ) ) ) return R( 1 );
	const V3<R> other = n - across * ( R( 2 ) * dotv( n, across ) / l2 );		// (the other crossing's normal)
	return dotv( other, o ) > R( 0 ) ? R( 0.5 ) : R( 1 );
}
// pdf: of the camera's bounce toward the light; drawn: pick() times the density of o as seen from the light
template< class R > MRT_LW R onFactor( R pdf, R cosOut, R cosIn, R drawn ){
	const R i = lw::absr( cosIn );
	return drawn > R( 0 ) && i > least<R>() ? pdf * lw::absr( cosOut ) / ( i * drawn ) : R( 0 );
}
// The chance that a lamp path goes on from a strand. f: the greatest of f cos, the light seen from o; pdf: of the camera's bounce there.
// So it is what the hair keeps of the light, without the light's cosines |n.o| / |n.wi|, as at a matt surface. They are in onFactor() too,
// and no weight knows this chance: with them in it, a path that left along the fibre's edge (|n.o| = .04) and lived was made 25 times
// brighter with a share as great as before: right on average, and a bright dot (mrt-206, measured: cheetah_a, ten strands, 96 times).
template< class R > MRT_LW R lives( R f, R pdf ){
	return !( pdf > R( 0 ) && f > R( 0 ) ) ? R( 0 ) : f < pdf ? f / pdf : R( 1 );
}
// `seen` of lamp::ratio(), where the camera sees the strand first with density Pc
template< class R > MRT_LW R seen( R Pc, R cosIn, R pdf ){
	const R i = lw::absr( cosIn );
	return i > least<R>() ? Pc * lw::pi<R>() * pdf / i : R( 0 );
}
// Surface::dens for sampledRatio(), whose cosine is 1 there
template< class R > MRT_LW R dens( R pdf ){ return lw::pi<R>() * pdf; }

// One segment of a strand (hair.h: a uniform cubic B-spline with a radius), its control points from a point close by
template< class R > struct Piece { V3<R> c[4];  R r[4]; };
// the middle line at u, its first and second derivative, the radius and its derivative
template< class R > MRT_LW void middle( const Piece<R>& P, R u, V3<R>& c, V3<R>& c1, V3<R>& c2, R& r, R& r1 ){
	const R t = R( 1 ) - u, k = R( 1 ) / R( 6 );
	const R b[4] = { t * t * t * k, ( R( 3 ) * u * u * u - R( 6 ) * u * u + R( 4 ) ) * k, ( R( -3 ) * u * u * u + R( 3 ) * u * u + R( 3 ) * u + R( 1 ) ) * k, u * u * u * k },
		d[4] = { R( -0.5 ) * t * t, R( 1.5 ) * u * u - R( 2 ) * u, R( -1.5 ) * u * u + u + R( 0.5 ), R( 0.5 ) * u * u },
		e[4] = { t, R( 3 ) * u - R( 2 ), R( 1 ) - R( 3 ) * u, u };
	c = P.c[0] * b[0] + P.c[1] * b[1] + P.c[2] * b[2] + P.c[3] * b[3];
	c1 = P.c[0] * d[0] + P.c[1] * d[1] + P.c[2] * d[2] + P.c[3] * d[3];
	c2 = P.c[0] * e[0] + P.c[1] * e[1] + P.c[2] * e[2] + P.c[3] * e[3];
	r = P.r[0] * b[0] + P.r[1] * b[1] + P.r[2] * b[2] + P.r[3] * b[3];
	r1 = P.r[0] * d[0] + P.r[1] * d[1] + P.r[2] * d[2] + P.r[3] * d[3];
}
// how far x is outside that tube; u: goes to the nearest place of the middle line from where it is; n: outward there (the strand's
//  taper in it, as Embree's); past: under 0 or over 0: the nearest place is past that end of the segment
template< class R > MRT_LW R outside( const Piece<R>& P, V3<R> x, R& u, V3<R>& n, R& r, int& past ){
	V3<R> c, c1, c2;
	R r1, step = R( 0 );
	past = 0;
	for( int i = 0; ; i++ ){
		middle( P, u, c, c1, c2, r, r1 );
		const V3<R> e = x - c;
		const R l1 = dotv( c1, c1 ), df = l1 - dotv( e, c2 );
		if( i == 4 || !( df > R( 0 ) ) || !( l1 > R( 0 ) ) ){
			const R l = sqrt( dotv( e, e ) );
			n = l > R( 0 ) && l1 > R( 0 ) ? lw::normalizev( e * ( R( 1 ) / l ) - c1 * ( r1 / l1 ) ) : lw::v3s( R( 0 ) );
			return l - r;
		}
		step = u + dotv( e, c1 ) / df;
		past = step < R( -1e-3 ) ? -1 : step > R( 1.001 ) ? 1 : 0;
		u = step < R( 0 ) ? R( 0 ) : step > R( 1 ) ? R( 1 ) : step;
	}
}
// Where a line that struck a strand leaves it again: from the crossing, at u of its segment (normal n), along unit d, t far on; k: on that
//  segment (0) or a neighbour (-1, 1), at u; n: the normal there. piece( k, P ): the segment k on, about the crossing; false: there is none, and P stays.
//  tip: on which end's disc it struck, and then on which it leaves (-1: the root's, 1: the tip's, 0: the side); closed: the ends have discs.
//  False: it is not found there: the line runs along the strand, or through an open end (as the rays' self-hit rule: hair.h). Newton's rule from
//  where it would be on a straight strand
template< class R, class F > MRT_LW bool leaves( F&& piece, V3<R> d, V3<R>& n, R& u, R& t, int& k, int& tip, bool closed ){
	Piece<R> P;
	k = 0;
	R cosIn = -dotv( n, d );
	if( !( cosIn > least<R>() ) || !piece( 0, P ) ) return false;
	V3<R> c, T, c2;
	R r, r1;
	middle( P, u, c, T, c2, r, r1 );
	const R along = dotv( d, T ), l2 = dotv( T, T ), off = l2 > R( 0 ) ? R( 1 ) - along * along / l2 : R( 0 );		// (off: the sine to the strand, squared)
	if( !( off > R( 1e-6 ) ) ) return false;
	if( tip ) cosIn = sqrt( off );		// (from a disc: at most right across)
	tip = 0;
	t = R( 2 ) * cosIn * r / off;
	int turned = 0, past = 0;		// (turned: the way it went from one segment to the next since t moved last)
	R step = r;
	for( int i = 0; i < 24; i++ ){
		const R g = outside( P, d * t, u, n, r, past ), out = dotv( n, d );
		if( past && k + past >= -1 && k + past <= 1 && turned != -past ){
			if( piece( k + past, P ) ){
				turned = past;
				k += past;
				u = past > 0 ? R( 0 ) : R( 1 );
				continue;
			}
			if( closed ){		// the strand's end: by its disc?
				V3<R> e, E;
				R re, r1e;
				middle( P, past > 0 ? R( 1 ) : R( 0 ), e, E, c2, re, r1e );
				E = E * R( past );
				const R away = dotv( d, E ), on = away > R( 0 ) ? dotv( e, E ) / away : R( 0 );
				const V3<R> at = d * on - e;
				if( on > R( 0 ) && dotv( at, at ) <= re * re ){
					t = on;
					u = past > 0 ? R( 1 ) : R( 0 );
					n = lw::normalizev( E );
					tip = past;
					return true;
				}
			}
		}
		turned = 0;
		if( !( out > R( 0.02 ) * cosIn ) ){		// not over the middle yet: on, past the exit if need be (g is convex: Newton comes back to it from there)
			if( g > R( 0 ) ) return false;
			t += r;
			continue;
		}
		step = g / out;
		t -= step;
		if( !( t > R( 0 ) ) ) return false;
		if( lw::absr( step ) < R( sizeof( R ) > 4 ? 1e-7 : 1e-4 ) * r ) break;
	}
	return !past && lw::absr( step ) < R( 0.01 ) * r;		// (floats may not come to the last step's rule)
}

} // namespace strand
} // namespace mrt

#endif
