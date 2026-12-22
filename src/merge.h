// *****************************************************************************
//    file: merge.h
// purpose: Lamp paths merged with the camera's (mrt-193): the light a camera path finds only by
//          chance where it sees a surface through glass, because no lamp path can be joined to
//          the eye from there.
//
// Vertex merging (Georgiev, Krivanek, Davidovic and Slusallek, "Light Transport Simulation with
// Vertex Connection and Merging", 2012). A lamp path's hit on a surface is kept. A camera path
// whose first surface that is no glass, x1, was seen through glass takes every kept hit within
// `rad` of x1 as the end of a lamp path that came to x1 itself: light f cos x the hit's power
// / (pi rad^2 x lamp paths).
//
// The weight is the lamp paths' own (gpu/shared/lamp.h): a merged path is expected
// pi rad^2 x (the lamp paths' density at x1) times a camera sample (the paper's equation 8,
// p_VM = pi rad^2 p(x*) p_VC), so lamp::ratio() holds with 1 / (pi rad^2) in the place of the
// pixel's density `seen`. The camera's own makers of the same path (its bounce, a light sample
// further on) use the same number, so nothing is counted twice.
//
// Merging blurs the light over rad. rad = coef x the length of the camera's path to x1, and coef
// falls with the pass as pass^(-1/6) (the paper's alpha = 2/3, its appendix B), so the blur goes
// to nothing. Each pass has its own lamp paths; their hits are thrown away after it.
// *****************************************************************************

#ifndef MERGE_H
#define MERGE_H

#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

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
};

// where this thread's lamp paths put their hits (null: nowhere)
extern thread_local std::vector<Hit>* sink;

// (--merge-tags) a picture's light of four kinds, a pixel's mean
enum { TAG_BOUNCE = 0,		// camera: eye, glass, first surface, glass, lamp, by its bounce
	TAG_MERGED,				// the same, merged
	TAG_MERGED_MORE,		// merged, other surfaces on the lamp's way too
	TAG_MESH,				// joined through glass by the table (mesh_join.h)
	TAGS };

struct Store {
	bool on = false;
	double c0 = 0.0;			// rad at the first pass, in pixel widths at x1
	double pix = 0.0;			// a pixel's width at distance 1
	double ref = 0.0;			// a path length that few camera paths exceed: sets the grid's cells
	double coef = 0.0;			// this pass: rad = coef x the camera path's length to x1
	double paths = 0.0;			// lamp paths whose hits are kept this pass
	std::vector<std::vector<Hit> > byChunk;		// as the lamp paths left them
	std::vector<Hit> hits;		// in the order of their buckets
	std::vector<uint32_t> first;	// bucket b: hits[first[b]] .. hits[first[b + 1] - 1]
	uint32_t mask = 0;
	double cell = 1.0;
	// counted over the picture
	std::atomic<uint64_t> kept{ 0 }, asked{ 0 }, taken{ 0 };
	// the light of eye, glass, first surface, glass, lamp where both sides can make it, unweighted,
	//  by each alone: two estimates of one number (apart from the blur)
	//  byBounceW: the part of byBounce whose weight was under 1: what the bounce itself took as shared
	std::atomic<double> byBounce{ 0.0 }, byBounceW{ 0.0 }, byMerge{ 0.0 };
	// --merge-tags
	std::vector<std::atomic<double> > tags;
	size_t tagPixels = 0;

	static void add( std::atomic<double>& a, double v ){
		double o = a.load( std::memory_order_relaxed );
		while( !a.compare_exchange_weak( o, o + v, std::memory_order_relaxed ) );
	}
	void tag( size_t pixel, int kind, double v ){ if( pixel < tagPixels ) add( tags[pixel * TAGS + kind], v ); }

	static int64_t cellOf( double x, double cell ){ return (int64_t)std::floor( x / cell ); }
	uint32_t bucket( int64_t x, int64_t y, int64_t z ) const {
		const uint64_t h = (uint64_t)x * 0x9E3779B97F4A7C15ULL ^ (uint64_t)y * 0xC2B2AE3D27D4EB4FULL ^ (uint64_t)z * 0x165667B19E3779F9ULL;
		return (uint32_t)( h >> 32 ) & mask;
	}

	// before pass `pass` (from 0) of lamp paths in `chunks` parts
	void begin( int pass, int chunks, double lampPaths ){
		coef = c0 * pix * std::pow( (double)( pass + 1 ), -1.0 / 6.0 );
		cell = coef * ref;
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
		auto of = [&]( const Hit& h ){ return bucket( cellOf( h.p[0], cell ), cellOf( h.p[1], cell ), cellOf( h.p[2], cell ) ); };
		for( const std::vector<Hit>& c : byChunk ) for( const Hit& h : c ) first[of( h ) + 1]++;
		for( uint32_t b = 0; b < size; b++ ) first[b + 1] += first[b];
		hits.resize( n );
		std::vector<uint32_t> at( first.begin(), first.end() - 1 );
		for( const std::vector<Hit>& c : byChunk ) for( const Hit& h : c ) hits[at[of( h )]++] = h;
	}
	// every kept hit within rad of p
	template<class F> void each( const double p[3], double rad, F f ) const {
		if( hits.empty() ) return;
		int64_t lo[3], hi[3];
		for( int a = 0; a < 3; a++ ){ lo[a] = cellOf( p[a] - rad, cell );  hi[a] = cellOf( p[a] + rad, cell ); }
		const double r2 = rad * rad;
		for( int64_t z = lo[2]; z <= hi[2]; z++ ) for( int64_t y = lo[1]; y <= hi[1]; y++ ) for( int64_t x = lo[0]; x <= hi[0]; x++ ){
			const uint32_t b = bucket( x, y, z );
			for( uint32_t i = first[b]; i < first[b + 1]; i++ ){
				const Hit& h = hits[i];
				// (another cell may share the bucket: a hit is taken in its own cell only)
				if( cellOf( h.p[0], cell ) != x || cellOf( h.p[1], cell ) != y || cellOf( h.p[2], cell ) != z ) continue;
				const double dx = h.p[0] - p[0], dy = h.p[1] - p[1], dz = h.p[2] - p[2];
				if( dx * dx + dy * dy + dz * dz <= r2 ) f( h );
			}
		}
	}
};

}	// namespace merge

#endif
