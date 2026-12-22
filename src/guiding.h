// *************************************************************************
//    file: guiding.h
// purpose: Path guiding for the CPU path tracer (mrt-118): an SD-tree that learns
//          where the light at each point comes from, so a bounce can be aimed there.
//
// The method is Mueller, Gross and Novak, "Practical Path Guiding for Efficient
//  Light-Transport Simulation", EGSR 2017 (Computer Graphics Forum 36(4)). It is an
//  S-tree (a binary kd-tree over the scene's box, splitting at the middle along
//  x, y, z in turn) whose leaves each hold a D-tree: a quadtree over the square
//  [0,1]^2 of the cylindrical map (cos theta, phi / 2 pi). That map keeps areas, so a
//  density p on the square is p / 4 pi per steradian on the sphere.
//
//  Training (mray.cc): passes of 1, 2, 4, ... samples per pixel from their own seed.
//   Each pass records every non-specular bounce's incident radiance estimate
//   Li / pdf in the leaf at its point (record). Between passes (refine), each leaf's
//   collected energy becomes the distribution the next pass samples. A leaf that
//   took more than C sqrt(2^k) samples in pass k splits in two (the paper's c = 12000).
//   A quadtree node whose share of its tree's energy is above RHO = 1% splits into
//   four, and one under it collapses (max depth 20).
//  Rendering: the last distribution is frozen. With fixed sampling the training passes'
//   samples are kept in the frame, weighted by their count (mrt-121: each pass is
//   unbiased given the tree before it, so the sum is). tracePath picks
//   a bounce from the guide with probability ALPHA = 0.5, else from the BSDF, and
//   weighs it by f / (the mixture's pdf), the pdf exact (sample and pdf walk the same
//   float sums). A guided bounce's Russian roulette is adjoint-driven (path.cc adrrs,
//   mrt-121): radiance() and the training passes' pixel estimate decide its survival.
//
//  Layout: flat arrays (one S-tree node array; all leaves' sampling quadtrees in one
//   QNode array, absolute child indices, floats), so a GPU can take them as they are.
// *************************************************************************

#ifndef GUIDING_H
#define GUIDING_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>
#include <gm.h>

namespace guiding {

const double ALPHA = 0.5;		// the share of guided bounces (the paper's 0.5)
const double RHO = 0.01;		// a quadtree node over this share of the energy splits
const double SPATIAL_C = 12000.0;	// a leaf splits after C sqrt(2^k) samples in pass k
//  (the paper's c; the scene's guiding_spatial overrides it. Scaling it down with the
//  pixel count, 333 at 160 x 160, made gap_room's MSE worse: 0.036 vs 0.022, mrt-118)
const int MAX_QDEPTH = 20;

// quadrant i of a node: x in the upper half if i & 1, y if i & 2.
//  child[i] < 0: a leaf quadrant (its energy is sum[i]); else the node it is.
struct QNode { float sum[4]; int32_t child[4]; };
// an S-tree node: leaf >= 0 is its leaf's index; else child[0] (lower half of axis)
//  and child[1] (upper half)
struct SNode { int32_t child[2]; int32_t axis; int32_t leaf; };

class SDTree {
public:
	// the box the points fall in (padded; points outside are clamped to it)
	void init( const double lo[3], const double hi[3] );
	// the S-tree's split constant (default SPATIAL_C)
	void setSpatialC( double c ){ spatialC = c; }
	double spatialCValue( void ) const { return spatialC; }

	// a distribution to sample (after the first pass)
	bool ready( void ) const { return iteration > 0; }
	int passes( void ) const { return iteration; }

	// the leaf at p
	int leafAt( const gmVector3& p ) const;
	// the leaf's sampling tree has energy (else don't guide there)
	bool usable( int leaf ) const { return leaf >= 0 && total[leaf] > 0.0f; }
	// a direction from the leaf's distribution; pdf per steradian
	gmVector3 sample( int leaf, double u, double v, double& pdf ) const;
	double pdf( int leaf, const gmVector3& w ) const;
	// mrt-121: the incident radiance the leaf learnt from w (scalar: the mean of RGB), for
	//  adjoint-driven roulette. The recorded Li / pdf summed over the leaf's N samples is
	//  N times the integral of Li over the sphere, and the pdf spreads it by direction, so
	//  Li(w) ~ pdf(w) x total / N. 0 where the guide saw no light
	double radiance( int leaf, const gmVector3& w ) const { return pdf( leaf, w ) * radScale[leaf]; }

	// training: one bounce's estimate Li / pdf toward w from p (value 0 still counts
	//  as a sample for the S-tree). Thread-safe (atomic adds into a fixed structure)
	void record( const gmVector3& p, const gmVector3& w, double value );
	// the end of a training pass: the energy recorded becomes the sampling
	//  distribution, the S-tree splits, the D-trees refine; recording starts afresh
	void refine( void );

	// mrt-179: as they are, for the GPU (roots: -1 where usable() says no)
	void flat( std::vector<SNode>& places, std::vector<QNode>& nodes, std::vector<int32_t>& roots, double l[3], double e[3] ) const {
		places = snodes;  nodes = qs;  roots = sampleRoot;
		for( size_t i = 0; i < roots.size(); i++ ) if( !usable( (int)i ) ) roots[i] = -1;
		for( int a = 0; a < 3; a++ ){ l[a] = lo[a];  e[a] = ext[a]; }
	}

	size_t leaves( void ) const { return sampleRoot.size(); }
	size_t sampleNodes( void ) const { return qs.size(); }

private:
	struct Building {
		std::vector<QNode> topo;					// sums unused; the shape recorded into
		std::unique_ptr<std::atomic<double>[]> acc;	// 4 per node (leaf quadrants only)
		std::atomic<long> count{ 0 };
		void reset( std::vector<QNode>&& t );
	};
	double lo[3] = { 0, 0, 0 }, ext[3] = { 1, 1, 1 };
	std::vector<SNode> snodes;
	std::vector<int32_t> sampleRoot;		// per leaf: its sampling tree's root in qs
	std::vector<float> total;				// per leaf: its sampling tree's energy
	std::vector<double> radScale;			// per leaf: energy / samples recorded (mrt-121)
	std::vector<QNode> qs;					// every leaf's sampling tree
	std::vector<std::unique_ptr<Building>> build;	// per leaf
	int iteration = 0;
	double spatialC = SPATIAL_C;
};

// the sphere <-> the square, area-preserving (z = cos theta)
gmVector3 squareToDir( double x, double y );
void dirToSquare( const gmVector3& w, double& x, double& y );

}

#endif
