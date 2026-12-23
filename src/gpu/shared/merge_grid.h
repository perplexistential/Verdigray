// *****************************************************************************
//    file: gpu/shared/merge_grid.h
// purpose: Lamp paths merged with the camera's (merge.h, mrt-193): where a kept hit goes in the
//          grid, which cells a camera path looks in, and the weight; one copy for the CPU
//          (merge.h, path.cc, in doubles) and the GPU (programs.cu, in floats).
//
// A camera path looks within rad = coef x (its length to the surface), so a far surface is looked
// at with a large radius and a near one with a small one. One cell size for all of them made a far
// look go through (2 L / ref + 1)^3 cells. So a hit has a LEVEL, by its straight distance d from
// the eye: level l holds d in [ref 2^(l - LEVEL_ONE), twice that), in cells of 2 coef ref
// 2^(l - LEVEL_ONE): between one and two radii of a path that came straight. A look goes through
// the levels that hits within rad of it can have (mostly one, at a boundary two) and, in each,
// through the cells its ball meets: 2 to 4 a side, however far away. A path longer than its straight
// distance (a near surface seen in a far mirror, or after many turns inside glass) meets more, so
// the radius stops growing at LONGEST times the straight distance (radius()): 9 cells a side at
// most at its own level, 17 at the one below.
//
// A level is found by exact halvings and a cell by one product, so the lamp path that keeps a
// hit and the camera path that looks for it get the same numbers.
// *****************************************************************************

#ifndef MRT_GPU_MERGE_GRID_H
#define MRT_GPU_MERGE_GRID_H

#include <math.h>
#include "lamp.h"

namespace mrt {
namespace merge {

enum { LEVELS = 32, LEVEL_ONE = 16 };		// level LEVEL_ONE: from ref to twice ref from the eye
enum { LONGEST = 4 };						// radius()

// the radius a camera path looks within at a surface: coef x its length L to there, and no more than
//  coef x LONGEST x the straight distance d from the eye. Without that limit a look went through
//  (2 L / d + 1)^3 cells, and through every level below its own once the radius passed d: on the
//  card a launch that does not end. LONGEST has no source. It bounds the work; the radius is free
//  (any gives the same light in the mean, merge.h), and both sides of the weight take this one
template<class R>
MRT_LP R radius( R coef, R L, R d ){
	const R most = R( LONGEST ) * d;
	return coef * ( L < most ? L : most );
}

// floor( log2( d / ref ) ) + LEVEL_ONE, kept in 0 .. LEVELS - 1: never falls as d grows
template<class R>
MRT_LP int levelOf( R d, R ref ){
	R x = d / ref;
	int l = LEVEL_ONE;
	while( x >= R( 2 ) && l < LEVELS - 1 ){ x *= R( 0.5 );  l++; }
	while( x < R( 1 ) && l > 0 ){ x *= R( 2 );  l--; }
	return l;
}
// 1 / (a level's cell): inv0 = 1 / ( 2 coef ref ) at LEVEL_ONE
template<class R>
MRT_LP R levelInv( R inv0, int level ){
	R v = inv0;
	for( int l = LEVEL_ONE; l < level; l++ ) v *= R( 0.5 );
	for( int l = LEVEL_ONE; l > level; l-- ) v *= R( 2 );
	return v;
}
// the levels of the hits that can lie within rad of a point d from the eye (a little wider than
//  d - rad .. d + rad: the two sides round their distances apart)
template<class R>
MRT_LP void levelsNear( R d, R rad, R ref, int& lo, int& hi ){
	lo = levelOf( ( d - rad ) * R( 0.9999 ), ref );
	hi = levelOf( ( d + rad ) * R( 1.0001 ), ref );
}
// a coordinate's cell (inv: its level's)
template<class R>
MRT_LP long long cellAt( R x, R inv ){ return (long long)floor( x * inv ); }
// a cell's bucket in a table of mask + 1
MRT_LP unsigned bucketOf( long long x, long long y, long long z, int level, unsigned mask ){
	const unsigned long long h = (unsigned long long)x * 0x9E3779B97F4A7C15ULL ^ (unsigned long long)y * 0xC2B2AE3D27D4EB4FULL
		^ (unsigned long long)z * 0x165667B19E3779F9ULL ^ (unsigned long long)level * 0xD6E8FEB86659FD93ULL;
	return (unsigned)( h >> 32 ) & mask;
}

// what stands in the place of the pixel's density `seen` in lamp::ratio() where a path is merged
//  within rad: 1 / (pi rad^2) (Georgiev and others 2012, equation 8)
template<class R>
MRT_LP R seen( R rad ){ return rad > R( 0 ) ? R( 1 ) / ( R( 3.141592653589793 ) * rad * rad ) : R( 0 ); }
// lamp::ratio() of a kept hit: kF = pA pw pi / (cosL F) from its lamp path, `paths` lamp paths a
//  pass, dens: lamp::glossySeen's factor at the camera's surface (matt: 1)
template<class R>
MRT_LP R ratio( R paths, R kF, R seen, R dens ){
	return seen > R( 0 ) && dens > R( 0 ) ? paths * kF / ( seen * dens ) : R( 0 );
}

}	// namespace merge
}	// namespace mrt

#endif
