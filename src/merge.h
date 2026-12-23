// *****************************************************************************
//    file: merge.h
// purpose: Lamp paths merged with the camera's (mrt-193): the light a camera path finds only by
//          chance where it sees a surface through glass, because no lamp path can be joined to
//          the eye from there.
//
// Vertex merging (Georgiev, Krivanek, Davidovic and Slusallek, "Light Transport Simulation with
// Vertex Connection and Merging", 2012). A lamp path's hit on a surface is kept. A camera path
// whose first surface that is no glass, x1, was seen through glass (or by a surface's sharp mirror
// share, which the camera follows with its chance: path.cc eyeMirror) takes every kept hit within
// `rad` of x1 as the end of a lamp path that came to x1 itself: light f cos x the hit's power
// / (pi rad^2 x lamp paths).
//
// The weight is the lamp paths' own (gpu/shared/lamp.h): a merged path is expected
// pi rad^2 x (the lamp paths' density at x1) times a camera sample (the paper's equation 8,
// p_VM = pi rad^2 p(x*) p_VC), so lamp::ratio() holds with 1 / (pi rad^2) in the place of the
// pixel's density `seen`. The camera's own makers of the same path (its bounce, a light sample
// further on) use the same number, so nothing is counted twice.
//
// Merging blurs the light over rad. rad = coef x the length of the camera's path to x1 (at most
// coef x 4 x x1's straight distance from the eye: merge_grid.h radius()), and coef
// falls with the pass as pass^(-1/6) (the paper's alpha = 2/3, its appendix B), so the blur goes
// to nothing. Each pass has its own lamp paths; their hits are thrown away after it.
//
// The hits are found in a hashed grid whose cells grow with the distance from the eye, as the
// radius does (gpu/shared/merge_grid.h, the card's too).
// *****************************************************************************

#ifndef MERGE_H
#define MERGE_H

#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>
#include "gpu/shared/merge_grid.h"

class surface_t;

namespace merge {

// a lamp path's hit
struct Hit {
	double p[3];			// where
	float wi[3];			// unit, towards where its light came from
	float power[3];			// its light over |wi . the true face's normal|
	float kF;				// pA pw pi / (cosL F): lamp::ratio() without the paths' number and `seen`
	float sX;				// lamp::sampledRatio at the lamp path's first surface (0: glass or a mirror)
	const surface_t* s;		// the surface
	uint16_t v;				// its number on the lamp path (the first surface the lamp lights: 1)
	uint8_t glass;			// only glass between the lamp and here (for the tags)
	uint8_t level;			// merge_grid.h's, by its distance from the eye (build())
	uint8_t more;			// the camera's path may make two bounces before it, not one: a walk through wax and the bounce
							//  where it comes out (the look there, path.cc walkLook), as the lamp paths' own walks ask
};

// where this thread's lamp paths put their hits (null: nowhere)
extern thread_local std::vector<Hit>* sink;

// (--merge-tags) a picture's light of TAGS kinds, a pixel's mean (TAGS floats a pixel, no header)
enum { TAG_BOUNCE = 0,		// camera: eye, glass, first surface, glass, lamp, by its bounce
	TAG_MERGED,				// the same, merged
	TAG_MERGED_MORE,		// merged, other surfaces on the lamp's way too
	TAG_MESH,				// joined through glass by the table (mrt-174's mesh join, gone with mrt-193: always 0)
	TAG_MIRROR_BOUNCE,		// camera: eye, a sharp mirror share (glass too), first surface, glass, lamp, by its bounce
	TAG_MIRROR_MERGED,		// the same, merged
	TAG_MIRROR_MERGED_MORE,	// merged behind a sharp mirror share, other surfaces on the lamp's way too
	TAGS };

struct Store {
	bool on = false;
	double c0 = 0.0;			// rad at the first pass, in pixel widths at x1
	double pix = 0.0;			// a pixel's width at distance 1
	double ref = 0.0;			// the distance looked at: the grid's level LEVEL_ONE starts there (merge_grid.h)
	double eye[3] = { 0.0, 0.0, 0.0 };		// the levels are by the distance from here
	double coef = 0.0;			// this pass: rad = coef x the camera path's length to x1
	double paths = 0.0;			// lamp paths whose hits are kept this pass
	std::vector<std::vector<Hit> > byChunk;		// as the lamp paths left them
	std::vector<Hit> hits;		// in the order of their buckets
	std::vector<uint32_t> first;	// bucket b: hits[first[b]] .. hits[first[b + 1] - 1]
	uint32_t mask = 0;
	double inv[mrt::merge::LEVELS] = {};		// 1 / (a level's cell), this pass
	// counted over the picture (cells, tried: the cells and the hits the looks went through; limited: the looks
	//  whose radius stopped at LONGEST times the straight distance, merge_grid.h radius())
	std::atomic<uint64_t> kept{ 0 }, asked{ 0 }, taken{ 0 }, cells{ 0 }, tried{ 0 }, limited{ 0 };
	// the light of eye, glass, first surface, glass, lamp where both sides can make it, unweighted,
	//  by each alone: two estimates of one number (apart from the blur)
	//  byBounceW: the part of byBounce whose weight was under 1: what the bounce itself took as shared
	std::atomic<double> byBounce{ 0.0 }, byBounceW{ 0.0 }, byMerge{ 0.0 };
	// the same where the first surface was seen by a sharp mirror share (path.cc eyeMirror). Its bounce is counted
	//  whether a lamp path shares it or not (and so with lamps that send none): with the look off the line reads
	//  the camera's light against 0, not 0 against 0
	std::atomic<double> byBounceM{ 0.0 }, byBounceWM{ 0.0 }, byMergeM{ 0.0 };
	// mrt-193, the look where a walk through wax comes out (path.cc walkLook): eye, glass, wax, the walk, its exit,
	//  glass, lamp, unweighted. byBounceX: the camera's bounce at the exit, shared or not; byBounceWX: the part of it
	//  whose weight was under 1; byMergeX: the hits merged at the exit that only glass lies before
	std::atomic<double> byBounceX{ 0.0 }, byBounceWX{ 0.0 }, byMergeX{ 0.0 };
	// that look is made. false (MRT_MERGE_WAX=0): as before it, to the bit, and its check reads the bounce against 0
	bool wax = true;
	// the look is made behind a sharp mirror share too. false (MRT_MERGE_MIRROR=0): as before, to see its check fail. The CPU alone: the card always looks
	bool mirror = true;
	// --merge-tags
	std::vector<std::atomic<double> > tags;
	size_t tagPixels = 0;

	static void add( std::atomic<double>& a, double v ){
		double o = a.load( std::memory_order_relaxed );
		while( !a.compare_exchange_weak( o, o + v, std::memory_order_relaxed ) );
	}
	void tag( size_t pixel, int kind, double v ){ if( pixel < tagPixels ) add( tags[pixel * TAGS + kind], v ); }

	double fromEye( const double p[3] ) const {
		const double x = p[0] - eye[0], y = p[1] - eye[1], z = p[2] - eye[2];
		return std::sqrt( x * x + y * y + z * z );
	}

	// before pass `pass` (from 0) of lamp paths in `chunks` parts
	void begin( int pass, int chunks, double lampPaths ){
		coef = c0 * pix * std::pow( (double)( pass + 1 ), -1.0 / 6.0 );
		for( int l = 0; l < mrt::merge::LEVELS; l++ ) inv[l] = mrt::merge::levelInv( 1.0 / ( 2.0 * coef * ref ), l );
		paths = lampPaths;
		byChunk.resize( chunks );
		for( std::vector<Hit>& c : byChunk ) c.clear();
	}
	// after its lamp paths: the grid. The parts in their own order, so that the threads' order changes nothing
	void build( void ){
		size_t n = 0;
		for( const std::vector<Hit>& c : byChunk ) n += c.size();
		kept += n;
		uint32_t size = 1024;
		while( size < n && size < ( 1u << 30 ) ) size <<= 1;
		mask = size - 1;
		first.assign( (size_t)size + 1, 0 );
		namespace g = mrt::merge;
		auto of = [&]( const Hit& h ){ const double v = inv[h.level];
			return g::bucketOf( g::cellAt( h.p[0], v ), g::cellAt( h.p[1], v ), g::cellAt( h.p[2], v ), h.level, mask ); };
		for( std::vector<Hit>& c : byChunk ) for( Hit& h : c ){ h.level = (uint8_t)g::levelOf( fromEye( h.p ), ref );  first[of( h ) + 1]++; }
		for( uint32_t b = 0; b < size; b++ ) first[b + 1] += first[b];
		hits.resize( n );
		std::vector<uint32_t> at( first.begin(), first.end() - 1 );
		for( const std::vector<Hit>& c : byChunk ) for( const Hit& h : c ) hits[at[of( h )]++] = h;
	}
	// every kept hit within rad of p
	template<class F> void each( const double p[3], double rad, F f ){
		if( hits.empty() ) return;
		namespace g = mrt::merge;
		int lo, hi;
		g::levelsNear( fromEye( p ), rad, ref, lo, hi );
		const double r2 = rad * rad;
		uint64_t nc = 0, nt = 0;
		for( int l = lo; l <= hi; l++ ){
			const double v = inv[l];
			long long a[3], b[3];
			for( int k = 0; k < 3; k++ ){ a[k] = g::cellAt( p[k] - rad, v );  b[k] = g::cellAt( p[k] + rad, v ); }
			for( long long z = a[2]; z <= b[2]; z++ ) for( long long y = a[1]; y <= b[1]; y++ ) for( long long x = a[0]; x <= b[0]; x++ ){
				const uint32_t bk = g::bucketOf( x, y, z, l, mask );
				nc++;
				for( uint32_t i = first[bk]; i < first[bk + 1]; i++ ){
					const Hit& h = hits[i];
					nt++;
					// (another cell may share the bucket: a hit is taken in its own cell only)
					if( h.level != l || g::cellAt( h.p[0], v ) != x || g::cellAt( h.p[1], v ) != y || g::cellAt( h.p[2], v ) != z ) continue;
					const double dx = h.p[0] - p[0], dy = h.p[1] - p[1], dz = h.p[2] - p[2];
					if( dx * dx + dy * dy + dz * dz <= r2 ) f( h );
				}
			}
		}
		cells.fetch_add( nc, std::memory_order_relaxed );
		tried.fetch_add( nt, std::memory_order_relaxed );
	}
};

}	// namespace merge

#endif
