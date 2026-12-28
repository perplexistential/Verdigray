// *************************************************************************
// file:    tie_faces.h
// purpose: Faces of two objects in one plane (a glass on a table: its base lies in the table's face). At one distance
//          the CPU gives a ray to the opaque one before clear glass or a thin-walled sheet, else to the object listed
//          first in the scene (accel.h, "Ties"); on the card float rounding decided, ray by ray, and a path that left
//          the glass there was moved past the table (offsetRay) and lost. Found here once a scene, on the host: a
//          triangle that lies in the plane of one that wins over it and shares some of its area gets GpuTriangle::tie,
//          where LaunchParams::ties lists the winners by place. programs.cu tieFirst then takes the first of them that
//          holds the point. No ray more. And a ray that starts on the winner starts far enough to clear the others
//          (GpuTriangle::tieOff).
//          "In the plane": nearer than what float can tell apart there (planeError), so a gap a scene writes stays one.
//          Objects that move are compared at every key of either. Not here: meshes with vertex keys (motion_file),
//          strands, spheres (two alike in one place: the CPU takes the last), edge shells
//          What two objects share hangs on those two alone. So with --sequence it is remembered with a checksum of all
//          that find() reads of either (Kept), and looked for again only where one of the two is not as it was (mrt-195)
// *************************************************************************
#ifndef TIE_FACES_H
#define TIE_FACES_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <vector>
#include "../parallel.h"
#include "shared/hd.h"
#include "shared/types.h"

namespace mrt { namespace tieFaces {

struct V { double x, y, z; };
inline V sub( V a, V b ){ return { a.x - b.x, a.y - b.y, a.z - b.z }; }
inline double dot( V a, V b ){ return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V cross( V a, V b ){ return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }

struct Tri { V v[3]; };

// a triangle's plane: unit normal, and how far float corners may stand from where the scene has them, along it
struct Plane { V n; double longest; bool ok; };
inline Plane planeOf( const Tri& t ){
	const V a = sub( t.v[1], t.v[0] ), b = sub( t.v[2], t.v[0] ), c = sub( t.v[2], t.v[1] );
	V n = cross( a, b );
	const double l = std::sqrt( dot( n, n ) ), e = std::sqrt( std::max( dot( a, a ), std::max( dot( b, b ), dot( c, c ) ) ) );
	if( !( l > 1e-12 * e * e ) ) return { { 0, 0, 0 }, e, false };
	return { { n.x / l, n.y / l, n.z / l }, e, true };
}
inline double planeError( const Tri& t, V n ){
	double m[3] = { 0, 0, 0 };
	for( const V& v : t.v ){ m[0] = std::max( m[0], std::fabs( v.x ) );  m[1] = std::max( m[1], std::fabs( v.y ) );  m[2] = std::max( m[2], std::fabs( v.z ) ); }
	return 6e-8 * ( std::fabs( n.x ) * m[0] + std::fabs( n.y ) * m[1] + std::fabs( n.z ) * m[2] );
}

// a and b in one plane: the smaller one's corners against the larger one's plane
inline bool onePlane( const Tri& a, const Plane& pa, const Tri& b, const Plane& pb ){
	if( !pa.ok || !pb.ok || std::fabs( dot( pa.n, pb.n ) ) < 0.999 ) return false;
	const bool aLarge = pa.longest >= pb.longest;
	const Tri& L = aLarge ? a : b;
	const Tri& S = aLarge ? b : a;
	const V n = aLarge ? pa.n : pb.n;
	const double tol = 4.0 * ( planeError( L, n ) + planeError( S, n ) ) + 1e-9 * ( aLarge ? pb.longest : pa.longest );
	for( const V& v : S.v ) if( std::fabs( dot( sub( v, L.v[0] ), n ) ) > tol ) return false;
	return true;
}

// a and b, in one plane of normal n, share more than an edge (separating axes, across every edge of either)
inline bool overlap( const Tri& a, const Tri& b, V n, double eps ){
	for( int k = 0; k < 6; k++ ){
		const Tri& t = k < 3 ? a : b;
		V ax = cross( n, sub( t.v[( k + 1 ) % 3], t.v[k % 3] ) );
		const double l = std::sqrt( dot( ax, ax ) );
		if( !( l > 0 ) ) return false;
		double lo[2] = { 1e300, 1e300 }, hi[2] = { -1e300, -1e300 };
		for( int c = 0; c < 3; c++ ){
			const double p = dot( ax, sub( a.v[c], t.v[k % 3] ) ) / l, q = dot( ax, sub( b.v[c], t.v[k % 3] ) ) / l;
			lo[0] = std::min( lo[0], p );  hi[0] = std::max( hi[0], p );
			lo[1] = std::min( lo[1], q );  hi[1] = std::max( hi[1], q );
		}
		if( std::min( hi[0], hi[1] ) - std::max( lo[0], lo[1] ) <= eps ) return false;
	}
	return true;
}

struct Found { size_t triangles = 0, most = 0; };		// triangles with a list, and the most a ray there looks at

// an object as find() sees it: 128 bits over its triangles in their order and its time keys (which of two wins is not
//  remembered: it is looked at anew)
struct Id { uint64_t a = 0, b = 0;  bool operator<( const Id& o ) const { return a != o.a ? a < o.a : b < o.b; } };
inline uint64_t stir( uint64_t h, uint64_t w ){ h = ( h ^ w ) * 0x9E3779B97F4A7C15ull;  h ^= h >> 32;  h *= 0xD6E8FEB86659FD93ull;  return h ^ ( h >> 29 ); }
inline void stir( Id& id, uint64_t w ){ id.a = stir( id.a, w );  id.b = stir( id.b, w ^ 0xA5A5A5A55A5A5A5Aull ); }

struct Box { float lo[3], hi[3]; };
inline Box noBox(){ return { { 1e30f, 1e30f, 1e30f }, { -1e30f, -1e30f, -1e30f } }; }
inline void grow( Box& b, const Box& c ){ for( int a = 0; a < 3; a++ ){ b.lo[a] = std::min( b.lo[a], c.lo[a] );  b.hi[a] = std::max( b.hi[a], c.hi[a] ); } }
inline bool meet( const Box& b, const Box& c ){
	return b.lo[0] <= c.hi[0] && c.lo[0] <= b.hi[0] && b.lo[1] <= c.hi[1] && c.lo[1] <= b.hi[1] && b.lo[2] <= c.hi[2] && c.lo[2] <= b.hi[2];
}

// a tree of boxes over some triangles: halves by the middle of the longest side
struct Tree {
	struct Node { Box b;  unsigned first, n, right; };		// n > 0: a leaf; else its left child is the next node
	std::vector<Node> node;
	std::vector<unsigned> idx;
	void build( const std::vector<Box>& box ){
		struct Job { unsigned first, n;  int parent; };
		std::vector<Job> jobs( 1, Job{ 0u, (unsigned)idx.size(), -1 } );
		node.reserve( idx.size() / 2 + 1 );
		while( !jobs.empty() && !idx.empty() ){
			const Job j = jobs.back();  jobs.pop_back();
			const unsigned me = (unsigned)node.size();
			if( j.parent >= 0 ) node[j.parent].right = me;
			Node nd = { noBox(), j.first, j.n, 0 };
			for( unsigned k = j.first; k < j.first + j.n; k++ ) grow( nd.b, box[idx[k]] );
			if( j.n > 8 ){
				int ax = 0;
				for( int a = 1; a < 3; a++ ) if( nd.b.hi[a] - nd.b.lo[a] > nd.b.hi[ax] - nd.b.lo[ax] ) ax = a;
				const unsigned half = j.n / 2;
				std::nth_element( idx.begin() + j.first, idx.begin() + j.first + half, idx.begin() + j.first + j.n, [&]( unsigned p, unsigned q ){
					return box[p].lo[ax] + box[p].hi[ax] < box[q].lo[ax] + box[q].hi[ax]; } );
				nd.n = 0;
				jobs.push_back( Job{ j.first + half, j.n - half, (int)me } );		// the right one, after all of the left
				jobs.push_back( Job{ j.first, half, -1 } );
			}
			node.push_back( nd );
		}
	}
	template<class Fn> void at( const std::vector<Box>& box, const Box& b, std::vector<unsigned>& stack, Fn fn ) const {
		if( node.empty() ) return;
		stack.assign( 1, 0u );
		while( !stack.empty() ){
			const unsigned k = stack.back();  stack.pop_back();
			const Node& nd = node[k];
			if( !meet( nd.b, b ) ) continue;
			if( nd.n == 0 ){ stack.push_back( nd.right );  stack.push_back( k + 1 );  continue; }
			for( unsigned i = nd.first; i < nd.first + nd.n; i++ ) if( meet( box[idx[i]], b ) ) fn( idx[i] );
		}
	}
};

// what the last picture's search found, pair by pair: triangles (the first object's, the second's) by their places in
//  them, that lie in one plane and share some area. Most pairs that come near each other have none
struct Kept {
	std::map<std::pair<Id, Id>, std::vector<std::pair<unsigned, unsigned> > > pairs;
	std::map<Id, Box> whole;
	size_t again = 0, searched = 0;		// (pairs, this picture)
};

// tri[0, count): the scene's triangles, an object's in its faces' order; motionOf[surface]: its GpuMotion or -1;
//  skip[i]: a triangle with vertex keys; clear[surface]: glass or a sheet. Fills tri[].tie (0: none) and ties, where at `tie` stands (types.h TIE_...):
//  a grid over the triangle, seen along the axis its plane faces most, and for each cell the triangles that reach
//  into it, the one that wins over the others first. ties stays empty where nothing is found
inline Found find( std::vector<GpuTriangle>& tri, size_t count, const std::vector<int>& motionOf, const std::vector<char>& skip,
		const std::vector<char>& clear,
		const std::vector<GpuMotion>& motions, const std::vector<float>& motionKeys, std::vector<int>& ties, Kept* kept = nullptr ){
	Found out;
	ties.clear();
	for( GpuTriangle& t : tri ){ t.tie = 0;  t.tieOff = 0.0f; }
	auto at = [&]( size_t i, double time ) -> Tri {		// triangle i's corners (surface_t::matrixAtTime)
		const GpuTriangle& t = tri[i];
		Tri r = { { { t.v0.x, t.v0.y, t.v0.z }, { t.v1.x, t.v1.y, t.v1.z }, { t.v2.x, t.v2.y, t.v2.z } } };
		const int mo = motionOf[t.surface];
		if( mo < 0 || !( time > 0 ) ) return r;
		const GpuMotion& m = motions[mo];
		const double x = std::min( time, 1.0 ) * ( m.nKeys - 1 );
		const int k = std::min( m.nKeys - 2, (int)x );
		const float* A = &motionKeys[12 * (size_t)( m.first + k )];
		double M[12];
		for( int j = 0; j < 12; j++ ) M[j] = A[j] + ( (double)A[12 + j] - A[j] ) * ( x - k );
		for( V& v : r.v ) v = { M[0] * v.x + M[1] * v.y + M[2] * v.z + M[3], M[4] * v.x + M[5] * v.y + M[6] * v.z + M[7],
			M[8] * v.x + M[9] * v.y + M[10] * v.z + M[11] };
		return r;
	};
	auto keysOf = [&]( size_t i ){ const int mo = motionOf[tri[i].surface];  return mo < 0 ? 1 : motions[mo].nKeys; };

	// each triangle's box over the shutter, a little more than onePlane lets through, and each object's
	const int S = (int)motionOf.size();
	std::vector<Box> box( count ), whole( S, noBox() );
	std::vector<char> boxed( count, 0 );
	std::vector<std::vector<unsigned> > of( S );
	for( size_t i = 0; i < count; i++ ) if( !skip[i] ) of[tri[i].surface].push_back( (unsigned)i );
	auto boxIt = [&]( size_t i ){
		if( boxed[i] ) return;
		boxed[i] = 1;
		Box& b = box[i];
		b = noBox();
		const int K = keysOf( i );
		for( int k = 0; k < K; k++ ){
			const Tri t = at( i, K > 1 ? k / (double)( K - 1 ) : 0.0 );
			for( const V& v : t.v ){
				const float c[3] = { (float)v.x, (float)v.y, (float)v.z };
				for( int a = 0; a < 3; a++ ){ b.lo[a] = std::min( b.lo[a], c[a] );  b.hi[a] = std::max( b.hi[a], c[a] ); }
			}
		}
		for( int a = 0; a < 3; a++ ){
			const float g = 2e-6f * std::max( std::fabs( b.lo[a] ), std::fabs( b.hi[a] ) ) + 1e-8f * ( b.hi[a] - b.lo[a] ) + 1e-12f;
			b.lo[a] -= g;  b.hi[a] += g;
		}
	};
	std::vector<Id> id( kept ? S : 0 );
	Kept now;
	std::vector<char> allBoxed( S, 0 );
	auto boxAll = [&]( int s ){
		if( allBoxed[s] ) return;
		allBoxed[s] = 1;
		parallel::loop( of[s].size(), [&]( size_t from, size_t to, int ){ for( size_t k = from; k < to; k++ ) boxIt( of[s][k] ); } );
	};
	for( int s = 0; s < S; s++ ){
		if( of[s].empty() ) continue;
		if( kept ){
			const std::vector<unsigned>& T = of[s];
			std::vector<Id> part( parallel::parts( T.size() ) );
			parallel::loop( T.size(), [&]( size_t from, size_t to, int p ){		// (summed, each with its place in it: no matter how it is cut)
				for( size_t k = from; k < to; k++ ){
					Id h;
					stir( h, k );
					const float3 c[4] = { tri[T[k]].v0, tri[T[k]].v1, tri[T[k]].v2, tri[T[k]].n };
					uint64_t w[6];
					static_assert( sizeof( c ) == sizeof( w ), "" );
					std::memcpy( w, c, sizeof( w ) );
					for( uint64_t x : w ) stir( h, x );
					part[p].a += h.a;  part[p].b += h.b;
				}
			} );
			Id h;
			for( const Id& p : part ){ h.a += p.a;  h.b += p.b; }
			stir( h, T.size() );
			if( motionOf[s] >= 0 ){
				const GpuMotion& m = motions[motionOf[s]];
				stir( h, (uint64_t)m.nKeys );
				for( int k = 0; k < 12 * m.nKeys; k++ ){ uint32_t w;  std::memcpy( &w, &motionKeys[12 * (size_t)m.first + k], 4 );  stir( h, w ); }
			}
			id[s] = h;
			const auto had = kept->whole.find( h );
			if( had != kept->whole.end() ){ whole[s] = now.whole[h] = had->second;  continue; }
		}
		boxAll( s );
		for( unsigned i : of[s] ) grow( whole[s], box[i] );
		if( kept ) now.whole[id[s]] = whole[s];
	}

	std::vector<std::vector<unsigned> > won( count );		// (empty ones take no memory of their own)
	std::vector<unsigned> stack, near;
	for( int w = 0; w < S; w++ ){		// w: the object listed first
		if( of[w].empty() ) continue;
		Box later = noBox();			// what the objects listed after it can reach of it
		std::vector<int> who;
		auto lies = [&]( int s, unsigned i, unsigned j ){		// i of s and j of w share some of a plane
			const bool later = clear[w] && !clear[s];		// i wins, though its object is listed later
			const unsigned win = later ? i : j, lose = later ? j : i;
			won[lose].push_back( win );
			// a ray that starts on the winner must not meet the other, which may be far larger and so less sure (hd.h faceBound)
			const GpuTriangle& t = tri[lose];
			tri[win].tieOff = std::max( tri[win].tieOff, alongNormal( faceBound( t.v0, t.v1 - t.v0, t.v2 - t.v0 ), tri[win].n ) );
		};
		for( int s = w + 1; s < S; s++ ) if( !of[s].empty() && meet( whole[w], whole[s] ) ){
			if( kept ){
				const auto key = std::make_pair( id[w], id[s] );
				auto had = now.pairs.find( key );		// (the same two again in one scene)
				if( had == now.pairs.end() ){
					const auto last = kept->pairs.find( key );
					if( last != kept->pairs.end() ) had = now.pairs.emplace( key, std::move( last->second ) ).first;
				}
				if( had != now.pairs.end() ){
					for( const auto& p : had->second ) lies( s, of[s][p.second], of[w][p.first] );
					now.again++;
					continue;
				}
			}
			who.push_back( s );
			grow( later, whole[s] );
		}
		if( who.empty() ) continue;
		boxAll( w );
		Tree tree;
		for( unsigned j : of[w] ) if( meet( box[j], later ) ) tree.idx.push_back( j );
		if( !tree.idx.empty() ) tree.build( box );
		for( int s : who ){
			std::vector<std::pair<unsigned, unsigned> > shared;
			struct Put { Kept* k;  Kept& now;  std::pair<Id, Id> key;  std::vector<std::pair<unsigned, unsigned> >& v;
				~Put(){ if( k ){ now.searched++;  now.pairs[key] = std::move( v ); } } } put{ kept, now, kept ? std::make_pair( id[w], id[s] ) : std::pair<Id, Id>(), shared };
			if( tree.idx.empty() ) continue;
			bool any = false;		// (most objects whose boxes meet stand clear of each other)
			tree.at( box, whole[s], stack, [&]( unsigned ){ any = true; } );
			if( !any ) continue;
			boxAll( s );
			for( size_t place = 0; place < of[s].size(); place++ ){
				const unsigned i = of[s][place];
				if( !meet( box[i], tree.node[0].b ) ) continue;
				near.clear();
				tree.at( box, box[i], stack, [&]( unsigned j ){ near.push_back( j ); } );
				if( near.empty() ) continue;
				const Tri a = at( i, 0.0 );
				const Plane pa = planeOf( a );
				for( unsigned j : near ){
					const Tri b = at( j, 0.0 );
					const Plane pb = planeOf( b );
					if( !onePlane( a, pa, b, pb ) ) continue;
					if( motionOf[s] == motionOf[w] ){
						if( !overlap( a, b, pa.n, 1e-6 * std::min( pa.longest, pb.longest ) ) ) continue;
					}
					else{		// one moves over the other: in its plane at every key (where they meet, the card looks)
						bool all = true;
						for( int K : { keysOf( i ), keysOf( j ) } )
							for( int q = 1; q < K && all; q++ ){
								const Tri a2 = at( i, q / (double)( K - 1 ) ), b2 = at( j, q / (double)( K - 1 ) );
								all = onePlane( a2, planeOf( a2 ), b2, planeOf( b2 ) );
							}
						if( !all ) continue;
					}
					lies( s, i, j );
					if( kept ) shared.emplace_back( (unsigned)( std::lower_bound( of[w].begin(), of[w].end(), j ) - of[w].begin() ), (unsigned)place );
				}
			}
		}
	}

	auto putFloat = [&]( float f ){ int v;  static_assert( sizeof( v ) == sizeof( f ), "" );  std::memcpy( &v, &f, sizeof( v ) );  ties.push_back( v ); };
	std::vector<std::vector<int> > cell;
	for( size_t i = 0; i < count; i++ ){
		std::vector<unsigned>& L = won[i];
		if( L.empty() ) continue;
		std::sort( L.begin(), L.end(), [&]( unsigned p, unsigned q ){
			const char cp = clear[tri[p].surface], cq = clear[tri[q].surface];
			if( cp != cq ) return cp < cq;
			return tri[p].surface != tri[q].surface ? tri[p].surface < tri[q].surface : p < q; } );
		boxIt( i );
		for( unsigned j : L ) boxIt( j );
		const V n = planeOf( at( i, 0.0 ) ).n;
		const double nx = std::fabs( n.x ), ny = std::fabs( n.y ), nz = std::fabs( n.z );
		const int drop = nx >= ny && nx >= nz ? 0 : ny >= nz ? 1 : 2, u = drop == 0 ? 1 : 0, v = drop == 2 ? 1 : 2;
		const Box& b = box[i];
		const float du = std::max( b.hi[u] - b.lo[u], 1e-20f ), dv = std::max( b.hi[v] - b.lo[v], 1e-20f );
		int nu = 1, nv = 1;
		if( L.size() > 4 ){		// about two a cell
			nu = (int)std::min( 1024.0, std::max( 1.0, std::ceil( std::sqrt( 0.5 * L.size() * du / dv ) ) ) );
			nv = (int)std::min( 1024.0, std::max( 1.0, std::ceil( 0.5 * L.size() / nu ) ) );
		}
		const float su = nu / du, sv = nv / dv;
		// (a point the card finds may stand off by its float error)
		const float far = 1e-5f * std::max( std::max( std::fabs( b.lo[u] ), std::fabs( b.hi[u] ) ), std::max( std::fabs( b.lo[v] ), std::fabs( b.hi[v] ) ) );
		cell.assign( (size_t)nu * nv, std::vector<int>() );
		for( unsigned j : L ){
			const Box& c = box[j];
			const auto place = [&]( float x, float lo, float s, int m ){ return (int)std::min( (double)( m - 1 ), std::max( 0.0, std::floor( ( (double)x - lo ) * s ) ) ); };
			const int u0 = place( c.lo[u] - far, b.lo[u], su, nu ), u1 = place( c.hi[u] + far, b.lo[u], su, nu );
			const int v0 = place( c.lo[v] - far, b.lo[v], sv, nv ), v1 = place( c.hi[v] + far, b.lo[v], sv, nv );
			for( int y = v0; y <= v1; y++ ) for( int x = u0; x <= u1; x++ ) cell[(size_t)y * nu + x].push_back( (int)j );
		}
		if( ties.empty() ) ties.push_back( 0 );		// place 0 is "none"
		tri[i].tie = (int)ties.size();
		ties.push_back( drop );  ties.push_back( nu );  ties.push_back( nv );
		putFloat( b.lo[u] );  putFloat( b.lo[v] );  putFloat( su );  putFloat( sv );
		int from = (int)ties.size() + (int)cell.size() + 1;		// (places in ties itself)
		for( const std::vector<int>& c : cell ){ ties.push_back( from );  from += (int)c.size();  out.most = std::max( out.most, c.size() ); }
		ties.push_back( from );
		for( const std::vector<int>& c : cell ) ties.insert( ties.end(), c.begin(), c.end() );
		out.triangles++;
	}
	if( kept ) *kept = std::move( now );
	return out;
}

} }	// namespace mrt::tieFaces

#endif
