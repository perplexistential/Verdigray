// *****************************************************************************
//    file: mesh_join.h
// purpose: Joins a lamp path's vertex to the camera through glass meshes (mrt-174, `mesh_join`,
//          on by default; the GPU's side: gpu/mesh_join.cuh): a surface lit through glass and seen through (or
//          mirrored in) glass. A straight ray joins lamp paths to the camera only where nothing
//          is in the way (lamp.h), so this light is left to the camera's bounces, which find it
//          by chance: bright dots in bottles and glasses. Joining sub-paths through specular
//          surfaces: Speierer, Hery, Villemin & Jakob 2018, "Caustic Connection Strategies for
//          Bidirectional Path Tracing". Stored rays that only say where a solver starts:
//          Lee, Jhang & Chang 2024, "Photon-Driven Manifold Sampling" (its abstract).
//
// The camera's ray at film point x, taken through a given row of reflections and refractions
// (a chain), lands on a surface at land(x). Which x land on the point D? Before the picture the
// rays of a grid over the film are traced through the glass, both ways at each surface, and
// each landing point is stored with the derivative of land there: a start, for the grid cell and
// the chain (a cell on the edge of a chain borrows its neighbour's). To look up D:
//   1. the starts whose cell, by that derivative, lands about D;
//   2. from each, Newton's method on x, tracing the real chain at every step, until land(x) = D;
//   3. the answer counts only if x is in the start's own cell: so no path is found twice.
// The starts carry no light and make no density: only chains that end on D do.
//
// The density of the camera's paths at D is 1 / |d land / d x|, the area of D's surface a pixel's
// worth of film lands on, from the exact derivative of the chain (each face's plane, the normal
// interpolated over it, Snell's law), times the chance that a camera path keeps to the chain.
//
// Whether a start finds a chain to D is a function of D alone (and the time). A lamp path tries
// each start with a chance of its own (Start::often), and adds what it finds over that chance,
// with the balance heuristic's weight r / (1 + r). A camera path that met the lamp by way of D
// asks the one start of its cell and chain: if that finds this very path it takes 1 / (1 + r),
// else all of its light. So a chain the starts miss (a second one in a cell, across a mesh's
// crease, past MAX_LEN surfaces, too weak for the grid) costs noise, never light.
//
// `mesh_join_fill` (mrt-179, off by default): that noise is bright dots where glass is thick. In the
// foot of a wine glass light goes round by total reflection, land() is another map from one mesh
// face to the next, and a cell holds several film points that land on one D; one start a cell left
// 36% of this light to chance. With it a cell gets as many starts as it needs (fillCell): fixed
// points of the cell are tested, and one whose own path no start finds becomes a start. More than
// one start may then find a path: it is the first one's, by the cell's order, for both sides.
// *****************************************************************************

#ifndef MESH_JOIN_H
#define MESH_JOIN_H

#include <atomic>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <gmVec3.h>

class surface_t;

namespace meshjoin {

enum { MAX_LEN = 12, FILL_LEN = 32, GRID = 512 };		// surfaces in a chain (with mesh_join_fill); grid cells across the picture
// mesh_join_fill: a cell with glass is tested at 4, 16 .. 4^FILL_EVEN points, and about a point where
//  a start was missing down to quarters of quarters, FILL_DEEP deep. A start whose `often` is under
//  FILL_OFTEN of what the point's own would be does not count: the light found by it would be weighted down
enum { FILL_EVEN = 3, FILL_DEEP = 3 };
const double FILL_OFTEN = 0.25;
// the grid follows a chain down to this throughput (glass_split.h's floor is 0.01: a hit on the
//  lamp past a weaker chain is as bright as one at the floor, and ever rarer)
const double WEAKEST = 0.003;
const double SOLVED = 1e-5, SAME = 1e-4;	// pixels: Newton's last step; one film point
const double OFF = 1e-4;		// how far D may lie off the surface the chain lands on, over its size: the rounding of a float hit point

// which surfaces, and which way at each: bit i of bits is 1 where surface i reflects
struct Chain { uint64_t key = 0;  uint32_t bits = 0;  int len = 0; };
inline uint64_t nextKey( uint64_t key, const surface_t* s, bool reflected ){
	uint64_t z = key * 0x9e3779b97f4a7c15ULL + ( (uint64_t)(uintptr_t)s | ( reflected ? 1 : 0 ) ) + 1;
	z = ( z ^ ( z >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
	z = ( z ^ ( z >> 27 ) ) * 0x94d049bb133111ebULL;
	return z ^ ( z >> 31 );
}

// where a chain lands
struct Land {
	Chain chain;
	surface_t* s = nullptr;
	double fx = 0.0, fy = 0.0;	// its film point, pixels
	gmVector3 p, dp[2];			// the point; its derivative by fx and fy, in the surface's plane
	gmVector3 back;				// from p to the chain's last surface, unit
	gmVector3 T;				// the light it lets through: Fresnel's shares, Beer's law
	double keep = 1.0;			// camera paths that follow it, expected, for one that sets out
	double area = 0.0;			// |dp[0] x dp[1]|: the surface's area for one pixel of film
	bool more = false;			// it did not land: glass again after the chain's last surface
	surface_t* via[FILL_LEN];	// the chain's surfaces
};

// a start: from film point (fx, fy) the chain lands on p of s. It answers for the grid cell whose
//  middle is off[] pixels from there
struct Start { gmVector3 p, dp[2];  double fx, fy, off[2], often;  Chain chain;  surface_t* s; };
struct Node { double lo[3], hi[3], often;  int left, count; };	// often: the most of any start in it; count > 0: order[left .. left + count - 1]

struct Table {
	bool on = false;
	double cell = 1.0;			// a grid cell's side, pixels
	int maxLen = MAX_LEN;		// surfaces in a chain
	int nx = 0, ny = 0;
	std::vector<Start> starts;	// by cell: cell c's are first[c] .. first[c + 1] - 1
	std::vector<int> first, order;
	std::vector<Node> nodes;
	std::unordered_map<uint64_t, std::vector<surface_t*> > via;	// by chain key, its surfaces (for the GPU, which numbers them)
	void build( void );			// the tree over the places the starts' cells land on
	// may start w's cell hold a film point (a, b), pixels from the start's own, that lands on D?
	bool about( const Start& w, const gmVector3& D, double& a, double& b ) const;
	// such starts on s, each with its own chance: a node is entered with its `often` over its
	//  parent's, so what is seldom wanted is seldom even looked at
	void pick( const gmVector3& D, const surface_t* s, std::vector<int>& out ) const;
};

// what the lookups did, for the report after the picture. byCamera, byLamp: the light both tracers
//  share, summed without its weights from the camera's paths alone and from the lamp's alone: two
//  estimates of one number, so a gap over the noise is a fault in a density
struct Counts { std::atomic<uint64_t> lookups{ 0 }, tried{ 0 }, traced{ 0 }, answers{ 0 }, asked{ 0 }, shared{ 0 }, noStart{ 0 }, unsolved{ 0 };  std::atomic<double> byCamera{ 0.0 }, byLamp{ 0.0 }; };
inline void addTo( std::atomic<double>& a, double v ){ double o = a.load( std::memory_order_relaxed );  while( !a.compare_exchange_weak( o, o + v, std::memory_order_relaxed ) ); }
extern Counts counts;

}	// namespace meshjoin

#endif
