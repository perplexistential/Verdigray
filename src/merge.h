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
// A point of the fog or of a volume seen so (mrt-203) takes the hits in the same medium in the ball of that radius:
// f x the hit's power / (4/3 pi rad^3 sigma x lamp paths), sigma the medium's extinction at the camera's point, and that
// number is in the place of 1 / (pi rad^2) (merge_grid.h fogSeen).
//
// Wax seen directly (mrt-206): the lamp paths walk through it and are joined to the eye where they come out, but not
// where a texture gives each point its own colour, which the walk needs before it starts. There the camera walks, with
// its own point's colour, and the hits within rad of where it comes out are taken as above.
//
// mrt-212: x1 is not the only place. Where the camera leaves x1 by a narrow lobe (metal, a coat, a highlight, rough glass), a lamp path joined or
// merged AT x1 brings light of that lobe's strength, a bright dot. The path is then collected at a wider surface further on, merged
// there in the same way: surface.h narrowness() says which, for the camera, the light samples and the lamp paths alike.
//
// And where x1 is seen directly and lies close to the eye, there is nothing to merge: a few lamp paths of the pass leave the places
// they lit (Place), and the camera's sample joins x1 to one of them (gpu/shared/near_join.h).
// (Where a walk comes out is matt, the widest there is: it collects whatever comes.)
//
// `--frost-merged` (off by default): wide rough glass seen through clear glass is such an x1 too, from inside it or from outside. Its f is the glass's
//  (surface.h RoughGlass), light from either side counts, and a hit is taken on the side of the face its light came to. The lamp straight onto it
//  is no hit, as at a surface: the camera's light samples there are good at it; but one without a size is, for they leave it out.
//
// Merging blurs the light over rad. rad = coef x the length of the camera's path to x1 (at most
// coef x 4 x x1's straight distance from the eye: merge_grid.h radius()), and coef
// falls with the pass as pass^(-1/6) (the paper's alpha = 2/3, its appendix B), so the blur goes
// to nothing. Each pass has its own lamp paths; their hits are thrown away after it.
//
// The second look (`--second-look`, off by default). A lamp in glass lights a ceiling, the ceiling a page, and the
// page is seen in a ring. No lamp path is joined to the camera by way of a mirror, and of the hits, aimed as far as the ceiling,
// hardly one lies on the page beside the ring; the one that does is a bright dot. So the camera's path goes on from the page, x1, to
// the ceiling, x2, and looks for the hits there, where they lie close. Who brings a path is a rule on the path alone, as with the
// narrow surfaces above. It is the second look's if
//   - x1, seen through glass or by a mirror, sends it on wide (class 0), and x2, the next surface that is no glass or mirror, is matt;
//   - the light got to its first surface after the lamp through glass or by a sharp mirror, so that no light sample can bring it
//     (Hit::deep), and it left a surface of a size, no sun, sky or glowing gas;
//   - the way from x1 to x2, mirrors and glass between them counted in, is at least FAR_LOOK times x1's distance from the eye
//     (the short ways stay the look's at x1, which is good there).
// Of such a path x1 merges no hit any more. Left are the hits about x2 and the bounce that meets the lamp by luck, which share it by
// the balance heuristic with 1 / (pi rad^2) of the look at x2. Every other path keeps its makers and their weights. The blur at x2 is
// out of sight behind a matt bounce, so rad is WIDE_LOOK times as wide there, within radius()'s limit. An x1 that the camera sees
// straight keeps its joined lamp paths. Not with fog, volumes or spectra. The card takes it by the same rule (programs.cu MRT_SECOND).
//
// The hits are found in a hashed grid whose cells grow with the distance from the eye, as the
// radius does (gpu/shared/merge_grid.h, the card's too).
// *****************************************************************************

#ifndef MERGE_H
#define MERGE_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>
#include "sampler.h"
#include "camera_optics.h"
#include "gpu/shared/merge_grid.h"
#include "gpu/shared/near_join.h"
#include "gpu/shared/eye_fog.h"

class surface_t;

namespace merge {

const double FAR_LOOK = 2.0, WIDE_LOOK = 4.0;		// the second look; both tried out, any value gives the same light. FAR_LOOK .5 made dots in a mirror
												//  ball beside a lampshade: a near x2 may be a small bright patch, which the bounce meets seldom

// a lamp path's hit
struct Hit {
	enum { NONE = 255 };
	double p[3];			// where
	float wi[3];			// unit, towards where its light came from
	float power[3];			// its light over |wi . the true face's normal|
	float lane[4];			// mrt-201, a spectral scene: `power` at each of the pass's wavelengths, over it (else unset)
	float kF;				// pA pw pi / (cosL F): lamp::ratio() without the paths' number and `seen`; under 0 (mrt-203):
							//  from a light without a size, that no bounce meets (lamp.h pointPdf)
	float sX;				// lamp::sampledRatio at the lamp path's first surface (0: glass or a mirror)
	const surface_t* s;		// the surface; null (mrt-203): a point of the fog or a volume, `med`
	uint16_t v;				// its number on the lamp path (the first surface the lamp lights: 1)
	uint8_t glass;			// only glass between the lamp and here (for the tags)
	uint8_t level;			// merge_grid.h's, by its distance from the eye (build())
	uint8_t more;			// how many bounces the camera's path may make up to here, the one here counted (255: or more). One is
							//  enough at a first surface; a walk through wax before it, or a rough mirror passed, needs one more
	int16_t med;			// -1: the fog, else the volume's number
	uint8_t kind;			// LampCheck's kind of its light (NONE: not counted there)
	uint8_t past;			// mrt-212: the lowest class of the surfaces between the lamp and here (surface.h narrowness; NOWHERE: none)
	int16_t pts;			// under 0: no way of the lamp images' points (lamp_image.h) leads from here to the light; else the bounces it has behind here
	bool fogged;			// mrt-212: it scattered in the fog or a volume, and every surface since lets that collect (surface.h fogTakes)
	bool dye;				// mrt-202: what the dye here gives out: `lane` has it at each of the pass's wavelengths, x the body alone, without a colour
	bool outer;				// on rough glass: its light came to the face's outer side (its two sides lie at one place)
	bool chained;			// from a lamp by one flat mirror: not the hits' where the surface is wide (lamp_paths.h lampChainAt)
	bool deep;				// the second look: it may be an x2's, as far as the light's way to it says
	float back;				// ... and how far behind this one its last matt surface lies, if that was such an x2 (else 0)
	uint32_t tell;			// --heavy-check: its surfaces from the lamp to here (finds.h Way)
	bool coloured;			// mrt-203: it came through dispersive glass, at the pass's wavelength; `power` is without that one's
							//  colour weight (merge_grid.h owesColour)
};

// where this thread's lamp paths put their hits (null: nowhere)
extern thread_local std::vector<Hit>* sink;

// mrt-212 (gpu/shared/near_join.h): a place that a lamp path lit, for the camera's first point to be joined to
struct Place {
	double p[3];			// where
	float lane[4];			// mrt-202, a spectral scene: `out` at each of the pass's wavelengths, over it (else 0; not matt: before f there too)
	float out[3];			// a matt surface: the light it sends every way, per steradian and |cos| to `face`; the fog: that before its phase function;
							//  any other surface: Hit::power, before its f (`s` and what follows it: Scene::placeSeen)
	float n[3], face[3];	// a surface's normal (smooth) and its true face's, to the side that is lit; the fog: n: the way the light goes
	float kF, sX;			// Hit's; lit by the lamp itself (`lit`), sX is still to be divided by the fog's phase function, or by the
							//  density of the camera's bounce toward the lamp (Surface::dens; matt: 1)
	float g;				// the fog's
	const void* owed;		// ... and the light whose equi-angular draw is another maker (Light; null: none)
	int16_t med;			// NONE: a surface; -1: the fog, else the volume's number
	uint16_t v;				// Hit's
	uint8_t more;			// Hit's
	uint8_t lit;
	uint8_t past;			// Hit's
	bool fogged;			// Hit's, up to here; in the fog: is it collected along the camera's rays?
	bool chained;			// Hit's
	bool dye;				// Hit's: what a dye gives out here, a place of its own (not matt)
	bool mirror;			// what a rough mirror share here sends, a place of its own, on matt too: `out` (and `lane`) x its reflectance, `rough` its alpha
	int16_t pts;			// Hit's
	const surface_t* s;		// a surface that is not matt: what it sends depends on the way to x1; else null
	float d[3], b[3];		// ... the way the light came, and the normal with the relief
	float kd[3];			// ... the body's colour (what a mirror share leaves of it; in a spectral scene all of it, as RGB)
	float rough, spec, bump;	// ... what its maps say (hit.h)
	enum { NONE = -2 };
	int list( void ) const { return s ? mrt::nearjoin::OTHER : mrt::nearjoin::EVEN; }
};
extern thread_local std::vector<Place>* places;		// as sink

// (--merge-tags) a picture's light of TAGS kinds, a pixel's mean (TAGS floats a pixel, no header)
enum { TAG_BOUNCE = 0,		// camera: eye, glass, first surface, glass, lamp, by its bounce
	TAG_MERGED,				// the same, merged
	TAG_MERGED_MORE,		// merged, other surfaces on the lamp's way too
	TAG_MESH,				// joined through glass by the table (mrt-174's mesh join, gone with mrt-193: always 0)
	TAG_MIRROR_BOUNCE,		// camera: eye, a sharp mirror share (glass too), first surface, glass, lamp, by its bounce
	TAG_MIRROR_MERGED,		// the same, merged
	TAG_MIRROR_MERGED_MORE,	// merged behind a sharp mirror share, other surfaces on the lamp's way too
	TAGS };

// mrt-212: the hits in the fog and the volumes, for looks along a whole ray: a tree of boxes over their points, as the paper's
//  (merge_grid.h raySeen) for the same look. The points are halved at the middle of their longest side until `each` part has LEAF or
//  fewer, so the parts are the same at every count of threads and need no links: node k has the children 2 k and 2 k + 1, and
//  part j of `parts` holds the points n j / parts to n ( j + 1 ) / parts
struct RayTree {
	enum { LEAF = 8 };
	struct Point { float p[3];  uint32_t hit; };
	struct Box { float lo[3], hi[3]; };
	std::vector<Point> at;
	std::vector<Box> box;
	size_t parts = 0;
	size_t from( size_t j ) const { return at.size() * j / parts; }
	void split( size_t node, size_t a, size_t b, int threads ){		// parts a to b - 1
		Box& x = box[node];
		for( int c = 0; c < 3; c++ ){ x.lo[c] = 1e30f;  x.hi[c] = -1e30f; }
		const size_t i0 = from( a ), i1 = from( b );
		for( size_t i = i0; i < i1; i++ ) for( int c = 0; c < 3; c++ ){ x.lo[c] = std::min( x.lo[c], at[i].p[c] );  x.hi[c] = std::max( x.hi[c], at[i].p[c] ); }
		if( b - a < 2 ) return;
		int l = 0;
		for( int c = 1; c < 3; c++ ) if( x.hi[c] - x.lo[c] > x.hi[l] - x.lo[l] ) l = c;
		const size_t m = ( a + b ) / 2;
		std::nth_element( at.begin() + i0, at.begin() + from( m ), at.begin() + i1, [l]( const Point& u, const Point& v ){ return u.p[l] != v.p[l] ? u.p[l] < v.p[l] : u.hit < v.hit; } );
		if( threads > 1 && i1 - i0 > 20000 ){
			std::thread other( [&](){ split( 2 * node, a, m, threads / 2 ); } );
			split( 2 * node + 1, m, b, threads - threads / 2 );
			other.join();
			return;
		}
		split( 2 * node, a, m, 1 );
		split( 2 * node + 1, m, b, 1 );
	}
	void build( const std::vector<Hit>& hits, int threads = 1 ){
		at.clear();
		for( size_t i = 0; i < hits.size(); i++ ) if( !hits[i].s ) at.push_back( Point{ { (float)hits[i].p[0], (float)hits[i].p[1], (float)hits[i].p[2] }, (uint32_t)i } );
		parts = at.empty() ? 0 : 1;
		while( parts && parts * LEAF < at.size() ) parts *= 2;
		box.resize( 2 * parts );
		if( parts ) split( 1, 0, parts, threads );
	}
	// every point that lies within its radius of the ray o + t d, 0 < t < tMax: f( hit's number, t, rad ). radAt( t ): the radius there, at most
	//  coef x ( before + t )
	template<class Rad, class F> void along( const double o[3], const double d[3], double tMax, double coef, double before, Rad radAt, F f ) const {
		if( !parts ) return;
		size_t wait[64];
		int n = 0;
		wait[n++] = 1;
		while( n ){
			const size_t k = wait[--n];
			const Box& x = box[k];
			// the box, wider by the largest radius of any point in it: does the ray meet it?
			double far2 = 0.0;
			for( int c = 0; c < 3; c++ ){ const double a = std::max( std::fabs( x.lo[c] - o[c] ), std::fabs( x.hi[c] - o[c] ) );  far2 += a * a; }
			const double wide = coef * ( before + std::sqrt( far2 ) ) * 1.0001;
			double t0 = 0.0, t1 = tMax;
			for( int c = 0; c < 3 && t0 <= t1; c++ ){
				const double lo = x.lo[c] - wide - o[c], hi = x.hi[c] + wide - o[c];
				if( std::fabs( d[c] ) < 1e-12 ){ if( lo > 0.0 || hi < 0.0 ) t1 = -1.0;  continue; }
				const double a = lo / d[c], b = hi / d[c];
				t0 = std::max( t0, std::min( a, b ) );  t1 = std::min( t1, std::max( a, b ) );
			}
			if( !( t0 <= t1 ) ) continue;
			if( k < parts ){ wait[n++] = 2 * k + 1;  wait[n++] = 2 * k;  continue; }
			for( size_t i = from( k - parts ); i < from( k - parts + 1 ); i++ ){
				const double v[3] = { at[i].p[0] - o[0], at[i].p[1] - o[1], at[i].p[2] - o[2] }, t = v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
				if( !( t > 0.0 && t < tMax ) ) continue;
				const double rad = radAt( t ), u[3] = { v[0] - t * d[0], v[1] - t * d[1], v[2] - t * d[2] };		// (not |v|^2 - t^2: a far point's rounding)
				if( u[0] * u[0] + u[1] * u[1] + u[2] * u[2] <= rad * rad ) f( (size_t)at[i].hit, t, rad );
			}
		}
	}
};

struct Store {
	bool on = false;
	bool rays = false;			// mrt-212: camera paths look for the fog's hits along their rays too (LampTracer::fogRays)
	RayTree fogTree;			// ... which are here as well, this pass's
	double c0 = 0.0;			// rad at the first pass, in pixel widths at x1
	double pix = 0.0;			// a pixel's width at distance 1
	double ref = 0.0;			// the distance looked at: the grid's level LEVEL_ONE starts there (merge_grid.h)
	double eye[3] = { 0.0, 0.0, 0.0 };		// the levels are by the distance from here
	double coef = 0.0;			// this pass: rad = coef x the camera path's length to x1
	double paths = 0.0;			// lamp paths whose hits are kept this pass
	std::vector<std::vector<Hit> > byChunk;		// as the lamp paths left them
	// mrt-212: the places, and near_join.h's numbers for this pass. ask 0: no join (no lamp paths everywhere, or a spectral scene with `--lamp-lanes off`)
	std::vector<std::vector<Place> > placesBy;
	std::vector<Place> lit[mrt::nearjoin::LISTS];
	double ask = 0.0, K[mrt::nearjoin::LISTS] = {}, placePaths = 0.0;		// placePaths: the lamp paths that leave places, a pass
	std::atomic<uint64_t> joined{ 0 }, joinedLit{ 0 };	// joins tried over the picture; and those that brought light
	uint64_t placesKept[mrt::nearjoin::LISTS] = {};
	bool nearAll = false;		// at every surface, not from matt to matt alone (`--near-all`)
	bool second = false;		// the second look is taken
	std::atomic<uint64_t> looks2{ 0 }, took2{ 0 };
	bool nearMirror = false;	// ... and by its rough mirror share where a lamp path left a place (`--near-mirror`, with nearAll)
	double nearChance( double seen ) const { return on && ( K[0] > 0.0 || K[1] > 0.0 ) ? mrt::nearjoin::chance( seen, ask ) : 0.0; }
	bool nearList( int l ) const { return K[l] > 0.0 && !lit[l].empty(); }		// (else no draw from it, and no shadow ray)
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
	//  whether a lamp path shares it or not (and so with lamps that send none)
	std::atomic<double> byBounceM{ 0.0 }, byBounceWM{ 0.0 }, byMergeM{ 0.0 };
	// mrt-193, the look where a walk through wax comes out (path.cc walkLook): eye, glass, wax, the walk, its exit,
	//  glass, lamp, unweighted. byBounceX: the camera's bounce at the exit, shared or not; byBounceWX: the part of it
	//  whose weight was under 1; byMergeX: the hits merged at the exit that only glass lies before
	std::atomic<double> byBounceX{ 0.0 }, byBounceWX{ 0.0 }, byMergeX{ 0.0 };
	// mrt-212: a path's lamp paths are collected at its widest surface, not always at its first (surface.h narrowness)
	bool classes( void ) const { return on; }
	// ... its check: the light of eye, narrow surfaces, the widest one, .. , lamp (one that a bounce can meet), unweighted: by the camera's
	//  bounce, where it took a merged lamp path to share it, and by those lamp paths. looksN: how many looks were made there
	std::atomic<double> byBounceN{ 0.0 }, byMergeN{ 0.0 };
	std::atomic<uint64_t> looksN{ 0 };
	std::atomic<uint64_t> raysN{ 0 }, raysTook{ 0 };		// ... of them those along a ray (fogTree), and the hits they took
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

	// before a picture: nothing of the last one's (--sequence), whose lights are gone; what runs before the first pass finds nothing
	void forget( void ){ ask = 0.0;  for( int l = 0; l < mrt::nearjoin::LISTS; l++ ){ K[l] = 0.0;  lit[l].clear(); }  hits.clear();  fogTree.build( hits ); }
	// before pass `pass` (from 0) of lamp paths in `chunks` parts
	void begin( int pass, int chunks, double lampPaths ){
		coef = c0 * pix * std::pow( (double)( pass + 1 ), -1.0 / 6.0 );
		for( int l = 0; l < mrt::merge::LEVELS; l++ ) inv[l] = mrt::merge::levelInv( 1.0 / ( 2.0 * coef * ref ), l );
		paths = lampPaths;
		byChunk.resize( chunks );
		for( std::vector<Hit>& c : byChunk ) c.clear();
		for( int l = 0; l < mrt::nearjoin::LISTS; l++ ) K[l] = pass == 0 ? 1.0 / 3.0 : lit[l].empty() ? 0.0 : placePaths / (double)lit[l].size();		// (the pass's before)
		placesBy.resize( chunks );
		for( std::vector<Place>& c : placesBy ) c.clear();
	}
	// after its lamp paths: the grid. The parts in their own order, so that the threads' order changes nothing
	void build( int threads ){
		size_t n = 0;
		for( const std::vector<Hit>& c : byChunk ) n += c.size();
		kept += n;
		for( std::vector<Place>& l : lit ) l.clear();
		for( const std::vector<Place>& c : placesBy ) for( const Place& p : c ) lit[p.list()].push_back( p );
		for( int l = 0; l < mrt::nearjoin::LISTS; l++ ) placesKept[l] += lit[l].size();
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
		if( rays ) fogTree.build( hits, threads );
	}
	// mrt-212: every kept hit of the fog and the volumes within the radius of the ray o + t d, up to tMax; before: the path's length up to o. f( hit, t, rad )
	double rayRad( const double o[3], const double d[3], double t, double before ) const {
		const double p[3] = { o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2] };
		return mrt::merge::radius( coef, before + t, fromEye( p ) );
	}
	template<class F> void along( const double o[3], const double d[3], double tMax, double before, F f ) const {
		fogTree.along( o, d, tMax, coef, before, [&]( double t ){ return rayRad( o, d, t, before ); }, [&]( size_t i, double t, double rad ){ f( hits[i], t, rad ); } );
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

// mrt-201, a spectral scene: one set of wavelengths a pass, for all its lamp paths and all its camera
//  samples, so that every hit is of use at every look: pbrt-v4's SPPMIntegrator::Render ("Sample
//  wavelengths for SPPM pass"; Pharr, Jakob, Humphreys), and Wilkie and others 2014, "Hero Wavelength
//  Spectral Sampling", 4.2 (photons that all carry "the same n wavelengths" can all be used). What a
//  set leaves in colour, every pixel then shares: a tint and not grain. So the sets are stratified over
//  the passes: the draws u of the hero (the others at u + k / lanes) take each of `passes` equal parts of
//  [0, 1 / lanes) once, at a random point in it. Each is as likely everywhere, so the mean is exact.
//  (Which of the set is a camera path's hero is its own pick: path.cc hero0.)
//  mrt-203: an RGB scene with dispersive glass has a set of one (lanes = 1), for the paths that meet such glass
//  The sets' order is the van der Corput sequence's, its index Owen-scrambled (sampler.h): the radius falls
//  with the pass and a pixel's cell goes with it (pixel_plan.h), and neither may go with the wavelength.
//  So a run cut short has them nearly even too: where `passes` is a power of two, its first 2^k have one in each of 2^k equal parts, else nearly
inline std::vector<double> passWavelengths( uint64_t seed, int passes, int lanes ){
	rngSeed( seed ^ 0x3C6EF372FE94F82BULL, 0 );
	const uint32_t P = nextPow2( (uint32_t)passes ), scramble = (uint32_t)( rngNext() >> 32 );
	std::vector<std::pair<uint32_t, int> > at( passes );
	for( int k = 0; k < passes; k++ ) at[k] = { reverseBits32( owenIndex( (uint32_t)k, scramble, P ) ), k };
	std::sort( at.begin(), at.end() );
	std::vector<double> u( passes );
	for( int i = 0; i < passes; i++ )
		u[at[i].second] = ( i + (double)( rngNext() >> 11 ) * std::ldexp( 1.0, -53 ) ) / ( (double)passes * lanes );
	return u;
}

// mrt-202: a camera whose lens or diffraction asks for the wavelength before the path begins: one of the pass's own set, u in 0..1 picking which. Returns its
//  number in the set (PathLanes::hero0), u then that wavelength's
inline int passHero( double passU, int lanes, double& u ){
	const int k = std::min( lanes - 1, (int)( u * lanes ) );
	u = optics::heroU( passU, k * optics::HERO_N / lanes );
	return k;
}

// mrt-206, a scene where something moves in the shutter: one time a pass, for all its lamp paths and all its
//  camera samples, or a hit would lie where its surface is not when the camera looks: pbrt-v4's
//  SPPMIntegrator::Render again (one `timeSample` an iteration for the camera's rays and the photons), and
//  LuxCore's bidirvmcputhread.cpp ("Using the same time for all rays in the same pass is required by the
//  current implementation (i.e. I can not mix paths with different times)").
//  What the times leave, every pixel shares: faint copies of what moves and not grain. So each of `passes` equal
//  parts of the shutter is taken once, at a random point in it. The order is the second dimension of
//  the Sobol sequence whose first gives the wavelengths, at the same scrambled index (so the two are
//  stratified together), under a random digital shift of its own
inline std::vector<double> passTimes( uint64_t seed, int passes ){
	rngSeed( seed ^ 0x3C6EF372FE94F82BULL, 0 );		// (passWavelengths' scramble)
	const uint32_t P = nextPow2( (uint32_t)passes ), scramble = (uint32_t)( rngNext() >> 32 );
	rngSeed( seed ^ 0x510E527FADE682D1ULL, 0 );
	const uint32_t shift = (uint32_t)( rngNext() >> 32 );
	std::vector<std::pair<uint32_t, int> > at( passes );
	for( int k = 0; k < passes; k++ ){
		uint32_t a, b;
		sobol2D( owenIndex( (uint32_t)k, scramble, P ), a, b );
		at[k] = { b ^ shift, k };
	}
	std::sort( at.begin(), at.end() );
	std::vector<double> t( passes );
	for( int i = 0; i < passes; i++ )
		t[at[i].second] = ( i + (double)( rngNext() >> 11 ) * std::ldexp( 1.0, -53 ) ) / (double)passes;
	return t;
}

}	// namespace merge

#endif
