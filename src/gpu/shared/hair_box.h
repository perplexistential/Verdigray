// *****************************************************************************
//    file: gpu/shared/hair_box.h
// purpose: Where a ray can start inside a strand of hair at all (mrt-206): a few boxes that hold
//          every strand, made by gpu_host.cc, read by programs.cu maybeInsideStrand before a search traces its
//          own ray. With one strand in a scene every ray asked, a street away from it too.
//
// A box holds each control point grown by the widest radius of its strand's points: a B-spline
// stays in the hull of its points and its radius under theirs, and between two shutter keys the
// points move in straight lines. They are grown once more for the floats' rounding, so a start in
// no box is in no strand, and the answer is the one the ray would have brought.
//
// And from where a ray that comes from far off is asked for strands: hair_far.h.
// *****************************************************************************

#ifndef MRT_GPU_HAIR_BOX_H
#define MRT_GPU_HAIR_BOX_H

#include "hd.h"
#include "hair_far.h"

#ifndef __CUDACC__
#include <algorithm>
#include <vector>
#endif

namespace mrt {

constexpr int HAIR_BOXES = 8;		// tests a ray at most (a head, its brows and a few birds)

struct HairBox {
	float3 lo, hi;
};

MRT_HD bool nearHair( const HairBox* box, int n, float3 p ){
	for( int i = 0; i < n; i++ )
		if( p.x >= box[i].lo.x && p.x <= box[i].hi.x && p.y >= box[i].lo.y && p.y <= box[i].hi.y
			&& p.z >= box[i].lo.z && p.z <= box[i].hi.z ) return true;
	return false;
}

// How far along d (a unit vector) the ray from o comes to the first box that is farther off than `from` (hair_far.h); INF: to none
MRT_HD float farHair( const HairBox* box, int n, float from, float3 o, float3 d ){
	float first = INF;
	const float at[3] = { o.x, o.y, o.z }, along[3] = { d.x, d.y, d.z };		// (own copies: the boxes are launch parameters, another kind of memory)
	for( int i = 0; i < n; i++ ){
		const float lo[3] = { box[i].lo.x, box[i].lo.y, box[i].lo.z }, hi[3] = { box[i].hi.x, box[i].hi.y, box[i].hi.z };
		const float in = boxEntry( lo, hi, hairRim( lo, hi, at ), at, along );
		if( in > from && in < first ) first = in;
	}
	return first;
}

#ifndef __CUDACC__
inline HairBox hairBoxOf( const HairBox& a, const HairBox& b ){
	return HairBox{ f3( std::min( a.lo.x, b.lo.x ), std::min( a.lo.y, b.lo.y ), std::min( a.lo.z, b.lo.z ) ),
	                f3( std::max( a.hi.x, b.hi.x ), std::max( a.hi.y, b.hi.y ), std::max( a.hi.z, b.hi.z ) ) };
}
inline double hairBoxArea( const HairBox& b ){
	const double x = (double)b.hi.x - b.lo.x, y = (double)b.hi.y - b.lo.y, z = (double)b.hi.z - b.lo.z;
	return x * y + y * z + z * x;
}

// one box a hair surface in, at most HAIR_BOXES out: the two whose common box adds the least area become one,
//  and go on doing so where that adds none
inline void joinHairBoxes( std::vector<HairBox>& b ){
	while( b.size() > 256 ){		// (the search below goes by all pairs: neighbours in the list first)
		std::vector<HairBox> half;
		for( size_t i = 0; i < b.size(); i += 2 ) half.push_back( i + 1 < b.size() ? hairBoxOf( b[i], b[i + 1] ) : b[i] );
		b.swap( half );
	}
	while( b.size() > 1 ){
		size_t bi = 0, bj = 1;
		double least = 1e300;
		for( size_t i = 0; i < b.size(); i++ ) for( size_t j = i + 1; j < b.size(); j++ ){
			const double more = hairBoxArea( hairBoxOf( b[i], b[j] ) ) - hairBoxArea( b[i] ) - hairBoxArea( b[j] );
			if( more < least ){ least = more;  bi = i;  bj = j; }
		}
		if( b.size() <= (size_t)HAIR_BOXES && least > 0.0 ) return;
		b[bi] = hairBoxOf( b[bi], b[bj] );
		b.erase( b.begin() + bj );
	}
}

// room for rounding: a ray's start and a strand's point are each off by a few of a float's steps at their distance from 0
inline HairBox grownHairBox( HairBox b, float radius ){
	float far = 0.0f;
	for( float x : { b.lo.x, b.lo.y, b.lo.z, b.hi.x, b.hi.y, b.hi.z } ) far = std::max( far, std::fabs( x ) );
	const float r = 1.01f * radius + 1e-5f * far;
	b.lo = b.lo - f3( r );
	b.hi = b.hi + f3( r );
	return b;
}
#endif

}	// namespace mrt
#endif
