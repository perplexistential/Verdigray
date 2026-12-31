// *****************************************************************************
//    file: gpu/shared/near_set.h
// purpose: From where a ray that comes from far off is asked for what is small (mrt-223); plain numbers, for the card
//          (programs.cu firstPiece, gpu_host.cc) and the CPU (accel_embree.cc), and what is small is found here for both.
//
// A float's step 50 km along a ray is 4 mm. What is thinner than that is no longer told apart by the boxes of a tree, so a ray
// through hair or fine meshes tests thousands of them. MEASURED (OptiX 9.1, RTX 4070, hair and fine meshes with land drawn
// 50 km round them, 320 x 180): lamp paths 76 s a pass; with the far land drawn in to 3 km 0.15 s; without hair 0.9 s.
//
// So the scene is told in two: the NEAR SET is all that lies wholly in one of a few boxes, and the boxes are drawn round every
// strand and every fine mesh. The rest, the sea and the hills with it, is asked at any distance. A ray goes in pieces:
//   - up to the edge of the first box that is far off it asks for the rest alone: nothing of the near set is there;
//   - from that edge on, a new start of the same ray with fine steps, it asks for everything, up to the next far box.
// The first piece with a hit has the ray's first hit. A ray that comes to no box never looks at the near set.
// The same ray and the same light: nothing is left out, and nothing asked twice counts twice (`back` below).
// A scene without anything far off has no boxes here, and its rays go whole, as ever.
// *****************************************************************************

#ifndef MRT_GPU_NEAR_SET_H
#define MRT_GPU_NEAR_SET_H

#include "hair_far.h"

#ifndef __CUDACC__
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
#endif

namespace mrt {
namespace nearset {

constexpr int BOXES = 8;		// tests a piece at most
constexpr int PIECES = BOXES + 1;	// and pieces a ray: the last one asks for everything, whatever lies ahead

struct Box { float lo[3], hi[3]; };

// Does the ray from o along the unit vector d come to a box no farther off than `far` (or start in one)? next: how far off the first of
//  the others is; 1e30: there is none. A box is taken with a rim of many float's steps, for o is rounded. A direction that is no number: yes
template<class R>
MRT_HF bool ahead( const Box* box, int n, R far, const R* o, const R* d, R& next ){
	bool close = false;
	next = R( 1e30 );
	for( int i = 0; i < n; i++ ){
		const R lo[3] = { box[i].lo[0], box[i].lo[1], box[i].lo[2] }, hi[3] = { box[i].hi[0], box[i].hi[1], box[i].hi[2] };
		const R g = hairRim( lo, hi, o );
		R in = R( -1 ), out = R( 1e30 );
		bool past = false;
		for( int k = 0; k < 3; k++ ){
			const R a = lo[k] - g - o[k], b = hi[k] + g - o[k];
			if( d[k] < R( 1e-30 ) && d[k] > R( -1e-30 ) ){		// along the faces: between them or not
				if( a > R( 0 ) || b < R( 0 ) ) past = true;
				continue;
			}
			const R s = a / d[k], t = b / d[k], e = s < t ? s : t, f = s < t ? t : s;
			if( e > in ) in = e;
			if( f < out ) out = f;
		}
		if( past || in > out || out < R( 0 ) ) continue;
		if( in > far ){ if( in < next ) next = in; }
		else close = true;
	}
	return close;
}

// A piece of the ray: from its start `gone` along the whole ray, between `from` and `to`. all: it asks for everything, else for all but the near set
template<class R>
struct Piece {
	R from, to, gone, next;
	int k;
	bool all, last;
};
template<class R>
MRT_HF void aim( Piece<R>& p, const Box* box, int n, R far, const R* at, const R* d, R tmin, R tmax ){
	p.all = ahead( box, n, far, at, d, p.next );
	if( ++p.k >= PIECES ){ p.all = true;  p.next = R( 1e30 ); }
	p.last = !( p.next < tmax - p.gone );
	p.from = tmin - p.gone > R( 0 ) ? tmin - p.gone : R( 0 );
	p.to = p.last ? tmax - p.gone : p.next;
}
template<class R>
MRT_HF void first( Piece<R>& p, const Box* box, int n, R far, const R* o, const R* d, R tmin, R tmax ){
	p.gone = R( 0 );  p.k = 0;
	aim( p, box, n, far, o, d, tmin, tmax );
	if( p.gone == R( 0 ) ) p.from = tmin;
}
// where the piece after p starts: `back` before p's end, for that start is rounded and no gap may be between them
template<class R>
MRT_HF void step( Piece<R>& p, R back ){ p.gone += p.next - back; }

#ifndef __CUDACC__
////////////////////////////////////////////////////////////////////////
// what is near, for a whole scene

constexpr size_t MANY = 1024;		// so many small triangles make a mesh fine: fewer cost no ray much

// one object: its box over the whole shutter; far > 0: it is fine, and to be asked from no farther off than this
struct Thing {
	double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 };
	double far = 0.0;
	size_t small = 0;		// (triangles counted by smallOne)
	double sizes = 0.0;
	void grow( double x, double y, double z ){
		const double p[3] = { x, y, z };
		for( int a = 0; a < 3; a++ ){ lo[a] = std::min( lo[a], p[a] );  hi[a] = std::max( hi[a], p[a] ); }
	}
	bool any( void ) const { return lo[0] <= hi[0]; }
	void smallOne( double size, double under ){ if( size < under ){ small++;  sizes += size; } }
	void meshDone( void ){ if( small >= MANY ) far = std::max( 1e-6, sizes / (double)small * 524288.0 ); }		// 2^19: a float's step is 1/16 of them
	void strands( double radius ){ if( radius > 0.0 ) far = hairFarFrom( (float)radius ); }
};
// how far the scene reaches, and under what size a triangle is small there
inline double reachOf( const std::vector<Thing>& t ){
	double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 }, s = 0.0;
	for( const Thing& x : t ) if( x.any() ) for( int a = 0; a < 3; a++ ){ lo[a] = std::min( lo[a], x.lo[a] );  hi[a] = std::max( hi[a], x.hi[a] ); }
	for( int a = 0; a < 3; a++ ) if( lo[a] <= hi[a] ) s += ( hi[a] - lo[a] ) * ( hi[a] - lo[a] );
	return std::sqrt( s );
}
inline double smallUnder( double reach ){ return reach / 1048576.0; }		// 2^-20

struct Set {
	std::vector<Box> boxes;			// none: every ray goes whole
	std::vector<char> in;			// a thing is of the near set
	double far = 1e30, back = 0.0;
	size_t fine = 0, held = 0;		// (fine things, things in the near set)
	const char* off = nullptr;		// why there are none, if that is a fault
};

inline double areaOf( const Thing& b ){
	const double x = b.hi[0] - b.lo[0], y = b.hi[1] - b.lo[1], z = b.hi[2] - b.lo[2];
	return x * y + y * z + z * x;
}
inline Thing unionOf( const Thing& a, const Thing& b ){
	Thing u = a;
	u.grow( b.lo[0], b.lo[1], b.lo[2] );  u.grow( b.hi[0], b.hi[1], b.hi[2] );
	return u;
}

inline Set make( const std::vector<Thing>& things, double reach ){
	Set s;
	s.in.assign( things.size(), 0 );
	std::vector<Thing> b;
	for( const Thing& t : things ) if( t.far > 0.0 && t.any() ){ b.push_back( t );  s.far = std::min( s.far, t.far ); }
	s.fine = b.size();
	double most = 0.0;
	for( const Thing& t : things ) if( t.any() ) for( int a = 0; a < 3; a++ ) most = std::max( most, std::max( std::fabs( t.lo[a] ), std::fabs( t.hi[a] ) ) );
	s.back = ( most + reach ) / 1048576.0;		// some of a float's steps at the far end
	s.far = std::max( s.far, 64.0 * s.back );
	if( b.empty() || !( reach > s.far ) ) return s;		// nothing is that far from anything
	// a box each, then the two whose common box adds the least area become one, until they are few and that adds something
	while( b.size() > 1024 ){		// (the search below goes by all pairs: neighbours in the list first)
		std::vector<Thing> half;
		for( size_t i = 0; i < b.size(); i += 2 ) half.push_back( i + 1 < b.size() ? unionOf( b[i], b[i + 1] ) : b[i] );
		b.swap( half );
	}
	while( b.size() > 1 ){
		size_t bi = 0, bj = 1;
		double least = 1e300;
		for( size_t i = 0; i < b.size(); i++ ) for( size_t j = i + 1; j < b.size(); j++ ){
			const double more = areaOf( unionOf( b[i], b[j] ) ) - areaOf( b[i] ) - areaOf( b[j] );
			if( more < least ){ least = more;  bi = i;  bj = j; }
		}
		if( b.size() <= (size_t)BOXES && least > 0.0 ) break;
		b[bi] = unionOf( b[bi], b[bj] );
		b.erase( b.begin() + bj );
	}
	for( const Thing& t : b ){		// (rounded outwards; the rays take a rim besides)
		Box x;
		for( int a = 0; a < 3; a++ ){ x.lo[a] = std::nextafterf( (float)t.lo[a], -INFINITY );  x.hi[a] = std::nextafterf( (float)t.hi[a], INFINITY ); }
		s.boxes.push_back( x );
	}
	// whatever lies wholly in a box is of the near set. CHECKED: every fine thing is
	for( size_t i = 0; i < things.size(); i++ ){
		if( !things[i].any() ) continue;
		for( const Box& x : s.boxes ){
			bool in = true;
			for( int a = 0; a < 3; a++ ) in = in && things[i].lo[a] >= x.lo[a] && things[i].hi[a] <= x.hi[a];
			if( in ){ s.in[i] = 1;  break; }
		}
		if( s.in[i] ) s.held++;
		else if( things[i].far > 0.0 ) s.off = "a fine object lies in no box";
	}
	if( s.off ){ s.boxes.clear();  s.in.assign( things.size(), 0 );  s.held = 0; }
	return s;
}
#endif

}	// namespace nearset
}	// namespace mrt
#endif
