// *****************************************************************************
//    file: lamp_image.h
// purpose: A lamp seen through glass alone, found on purpose (mrt-182, `lamp_images`, on by
//          default): eye, glass, lamp. A camera path finds it only when it happens to come out at
//          the lamp. Where the lamp's image fills a share q of a pixel, a find is 1 / q times
//          the light there, and at the rim of any glass q goes to 0: bright dots. No lamp path
//          helps, as there is no matt surface to join (lamp_paths.h). And light led round inside
//          a glass by total reflection comes out by ways of dozens of surfaces, each seen in
//          slivers that no search for the images is sure to meet.
//
// So nothing is searched for. Every pixel that shows glass, and those beside it, gets `points`
// film points of its own, spread evenly over it. Each goes through the glass both ways at every
// surface and meets a lamp by whatever way it is seen. With n camera samples a pixel, k the
// expected number of camera branches that keep to a way (glass_split.h), T the light it lets
// through and Le the lamp's radiance, the finds at a film point have the density
//   S = n k + points x share( T ),  share( T ) = min( 1, T / FAINT )
// per pixel of film, and each of them, the camera's or a point's, adds T Le / S: the balance
// heuristic, whose weights add to 1 (Veach 1997, 9.2). share() is the chance a point's branch has
// to go on, so that faint ways need few rays and none is cut off. One find is then
// at most Le x max( T, FAINT ) / points, by any way, however small the image: `points` is the
// count that makes this LIMIT of white, and the camera's samples are not needed for it.
//
// mrt-193: the points go where the images are. On the wine two of three such pixels hold no image
// at all, and a third of the rays went into them. So a pixel is cut into CELLS x CELLS cells and
// the points come in two passes. The marking points first, 1 / MARK of a pixel's, spread evenly
// over it: the cell in which one of them finds a lamp, by any way, is marked, and then every cell
// that touches a marked one, in the next pixel too. They add nothing to the picture. Then the
// points that count: a marked cell gets its part of the pixel's, points / CELLS^2, any other cell
// SHARE of that and at least 1, spread evenly over the cell. With P the cell's points as a pixel's
// (its count x CELLS^2), the finds at a film point in it have the density
//   S = n k + P x share( T )
// and each adds T Le / S as before, a point's or a camera sample's that falls into the cell: the
// camera's weight looks its cell up. The marks are whole before the first camera sample, and made
// by random numbers of their own. With the marks given, P is a fixed function of the film point
// and the two makers' weights add to 1 at every one of them, so the picture is exact for any
// marks, and so is its mean over them. It would not be had the points that count, or the camera's
// samples, said where more of them go: sampling by what the same samples found bends the mean
// (Kirk and Arvo 1991, "Unbiased sampling techniques for image synthesis"). One find in a cell
// without a mark is at most LIMIT / SHARE: an image that no marking point met is not lost, and
// not dropped, only coarser.
//
// mrt-193: the points behind a sharp mirror share. A grape is wax under a sharp mirror of 7%, which
// the camera takes with a chance p of the material's (path.cc pMirror) and counts as no bounce. A
// lamp's own image in it was the camera's alone, at full weight: bright dots. So a way goes on by
// such a share too, by the reflection only, before glass, after it or by several: T takes the
// mirror's reflectance R, as the camera's throughput does with R / p, and k takes p and the chance
// the camera has to go on after it (alongMirror), so that n k is still the camera's finds. A pixel
// that shows such a surface gets points as one that shows glass. The body under the mirror ends
// the way: its light is found by other means. Only where p is the same for a point as for the
// camera (lamp_paths.h lampImageMirror); by any other mirror share the camera's find keeps its
// whole weight. MRT_POINT_MIRROR=0, for the check: no way by a mirror share, as before.
//
// Left to the camera alone: glass so small that no ray of the first pass meets it in the pixel
// or beside it, ways of over FAR surfaces, and a mirror share over a texture or on what moves.
// *****************************************************************************

#ifndef LAMP_IMAGE_H
#define LAMP_IMAGE_H

#include <atomic>
#include <cstdint>
#include <vector>
#include <gmVec3.h>
#include "gpu/shared/glass_split.h"

namespace lampimage {

// a += v, for the report's sums (mrt-193: from mesh_join.h, gone)
inline void addTo( std::atomic<double>& a, double v ){ double o = a.load( std::memory_order_relaxed );  while( !a.compare_exchange_weak( o, o + v, std::memory_order_relaxed ) ); }

const double LIMIT = 0.02;		// the most one find brings its pixel, of white at the picture's exposure
const double FAINT = 0.1;		// (sets the cost and the noise, not the limit; at 1, with 2.3 times fewer rays, a faint dot was left)
const int MOST = 1 << 20;		// points a pixel; a lamp too bright for them has a higher limit, which the report gives
const int FAR = 1000;			// surfaces (RenderSettings::PATH_SAFETY ends paths at 1024)
const int GRID = 4;				// rays a pixel's side that look for glass
// mrt-193: none of the three has a source: each is set from the wine's two-seed dot count.
//  For that only, the environment gives others (buildLampImages): MRT_POINT_CELLS, MRT_POINT_MARK, MRT_POINT_SHARE
const int CELLS = 4;			// cells a pixel's side (1, 2, 4 or 8)
const int MARK = 16;			// of so many of a pixel's points, one is a marking point
const double SHARE = 1.0 / 16.0;	// of a marked cell's points, what a cell without a mark gets (1: every cell is full)

inline double share( double T ){ return T < FAINT ? T / FAINT : 1.0; }

// mrt-193: k past a sharp mirror share at vertex number depth (glass_split.h along, for glass): the camera
//  takes the share with the chance p and then, with throughput w, goes on as path.cc's ends() says. split:
//  it has come to glass before with glass_split on, so the floor; else the roulette from vertex 3 on
inline double alongMirror( double k, double p, double w, int depth, bool split ){
	return mrt::split::alongMirror( k, p, w, depth, split );		// (glass_split.h: the card's too)
}

// a way through glass alone from a film point to a lamp (LampPaths::lights)
struct Way { int lamp;  gmVector3 T;  double k;  bool mirror; };	// k: camera branches that keep to it, expected; mirror: or by a sharp mirror share (mrt-193)

struct Table {
	bool on = false;
	bool mirror = false;		// mrt-193: the points go by sharp mirror shares too (MRT_POINT_MIRROR=0: not)
	double n = 0.0;				// camera samples a pixel
	int points = 0;				// an open pixel's own, if all its cells are marked: full x cells^2
	double limit = 0.0;			// the most one find brings, linear (in a cell without a mark: x full / few)
	std::vector<char> open;		// by pixel
	std::vector<int> pixels;	// the open ones
	// mrt-193: the cells. marked: by cell, cells x the picture's width in a row; whole, the cells beside a
	//  marked one too, before the first camera sample (the CPU's: Scene::markLampImages; the card keeps its own)
	int cells = CELLS;			// a pixel's side
	int full = 0, few = 0;		// the points of a marked cell, and of any other
	int markEach = 0;			// marking points a pixel
	std::vector<unsigned char> marked;
	// a cell's points as a pixel's: the P of the header
	double perPixel( bool mark ) const { return (double)( mark ? full : few ) * cells * cells; }
};

// the marks, spread to every cell that touches a marked one (the 8 around it); w x h cells
inline void spread( std::vector<unsigned char>& m, size_t w, size_t h ){
	std::vector<unsigned char> row( m.size() );
	for( size_t y = 0; y < h; y++ ) for( size_t x = 0; x < w; x++ )
		row[y * w + x] = m[y * w + x] | ( x ? m[y * w + x - 1] : 0 ) | ( x + 1 < w ? m[y * w + x + 1] : 0 );
	for( size_t y = 0; y < h; y++ ) for( size_t x = 0; x < w; x++ )
		m[y * w + x] = row[y * w + x] | ( y ? row[( y - 1 ) * w + x] : 0 ) | ( y + 1 < h ? row[( y + 1 ) * w + x] : 0 );
}
// of the open pixels' cells, how many are marked (m: Table::marked's layout, w: the picture's width in pixels)
inline uint64_t markedCells( const Table& t, const std::vector<unsigned char>& m, size_t w ){
	uint64_t n = 0;
	for( int pixel : t.pixels ) for( int c = 0; c < t.cells * t.cells; c++ )
		n += m[( pixel % w * t.cells + c % t.cells ) + ( pixel / w * t.cells + c / t.cells ) * ( w * t.cells )] != 0;
	return n;
}

// for the report: the light found, unweighted
struct Counts {
	std::atomic<double> byCamera{ 0.0 }, byPoints{ 0.0 }, missed{ 0.0 };	// missed: by the camera, in other pixels
	// mrt-193: the same finds with their weights, as they are in the picture. Their sum is the light whatever the marks, if both
	//  sides read the same mark at a film point. A sample that reads another cell's adds too much where the images are (its own
	//  cell marked, the other not) and too little only where there is no light: with few points in a cell without a mark the sum rises
	std::atomic<double> camWeighed{ 0.0 }, pointsWeighed{ 0.0 };
	std::atomic<uint64_t> finds{ 0 }, misses{ 0 }, strong{ 0 }, hits{ 0 };	// strong: misses that brought their pixel over the limit
	// mrt-193: the points traced and their rays, marking and counting; the open pixels' cells with a mark
	std::atomic<uint64_t> markPoints{ 0 }, markRays{ 0 }, points{ 0 }, rays{ 0 }, cellsMarked{ 0 };
	// mrt-193: byCamera, byPoints, finds and hits of the ways that hold a sharp mirror share (the others': glass alone)
	std::atomic<double> byCameraM{ 0.0 }, byPointsM{ 0.0 };
	std::atomic<uint64_t> findsM{ 0 }, hitsM{ 0 };
};
extern Counts counts;

}

#endif
