// light_tree.h: which light a path vertex samples, for `light_sampler` (mrt-124).
//
// `light_sampler all` (the default) is the renderer as before: next-event
// estimation (path.cc) takes every light at every vertex plus one point on the
// emissive surfaces chosen by power. The other modes pick ONE light per vertex
// among the sampled non-directional lights and the emissive triangles/spheres
// (the "leaves"); its contribution is divided by the probability Psel it was
// picked with, and the MIS weights use Psel x the light's own density:
//   uniform  Psel = 1 / N
//   power    Psel = weight / total, weight = I + F (below; no geometry)
//   tree     a light BVH over the leaves (pbrt-v4's BVHLightSampler, Pharr, Jakob
//            and Humphreys, "Physically Based Rendering", 4th ed., section 12.6.3,
//            after Conty Estevez and Kulla 2018, "Importance Sampling of Many
//            Lights with Adaptive Tree Splitting"): each node bounds its lights'
//            box, the cone of their emission directions (axis w, spread theta_o,
//            emission falloff theta_e) and their power. The vertex walks from the
//            root, choosing a child in proportion to its importance at (p, n), so
//            near, bright lights facing p are picked often and far or turned-away
//            ones rarely or never (importance 0 = the light cannot reach p).
//            The paper's adaptive splitting (several lights per vertex where a
//            node is large and near) is not done, as pbrt-v4 does not.
//
// Units. A light's importance at p is (I / d^2 + F) x cos(theta') x cos(theta_i'):
//   I  for light that falls off as 1/d^2: an emitter's mean radiance x area (a
//      sphere's x its cross-section), a traced lamp's pi C Dref^2 (its Le x A)
//   F  for the lights without falloff (scene.h Light): a point light and an
//      untraced (`geometry off`) area light give irradiance pi C at any distance
//   theta' the angle from the cone to p less the box's angular radius (pbrt's
//   LightBounds::Importance); theta_i' the angle between p's normal n and the box,
//   two-sided (|n.wi|: glass and thin sheets take light from behind); n = 0 drops it.
#ifndef LIGHT_TREE_H
#define LIGHT_TREE_H

#include <vector>
#include <cstdint>
#include "gm.h"

enum LightSamplerMode { LIGHTSEL_ALL = 0, LIGHTSEL_UNIFORM = 1, LIGHTSEL_POWER = 2, LIGHTSEL_TREE = 3 };
const char* lightSamplerName( int mode );

// One leaf's (or node's) bounds
struct LightBounds {
	double lo[3] = { 0, 0, 0 }, hi[3] = { 0, 0, 0 };
	gmVector3 w = gmVector3( 0, 0, 1 );	// emission cone axis
	double cosO = -1.0;					// cos theta_o: the axes' spread around w (-1: any)
	double cosE = 0.0;					// cos theta_e: emission around each axis (0: a hemisphere)
	double I = 0.0, F = 0.0;			// falloff and no-falloff power (above)
	double importance( const gmVector3& p, const gmVector3& n ) const;
};

class LightSampler {
	public:
		// mode != LIGHTSEL_ALL; the leaves in the caller's order (black ones are kept but
		//  never picked: weight 0)
		void build( int mode, const std::vector<LightBounds>& leaves );
		bool empty( void ) const { return numLeaves == 0; }
		// a leaf for the vertex (p, n) from u in [0,1), and its probability; -1 if none
		int sample( const gmVector3& p, const gmVector3& n, double u, double& pmf ) const;
		// the probability sample() picks `leaf` at (p, n) (0 if never)
		double pmf( const gmVector3& p, const gmVector3& n, int leaf ) const;
		int nodes( void ) const { return (int)tree.size(); }
		int depth( void ) const { return maxDepth; }

	private:
		struct Node {
			LightBounds b;
			int  child = -1;		// interior: the second child (the first is this + 1)
			int  leaf = -1;			// leaf: the caller's leaf index
		};
		int mode = LIGHTSEL_ALL;
		int numLeaves = 0;
		std::vector<double> cdf;	// uniform/power: cumulative weights
		double total = 0.0;
		std::vector<double> weight;
		std::vector<Node> tree;
		std::vector<uint64_t> trail;	// tree: the path to each leaf (bit d: second child at depth d)
		std::vector<int> leafNode;		// tree: each leaf's node (-1: not in the tree)
		int maxDepth = 0;
		int buildNode( std::vector<int>& idx, int start, int end, const std::vector<LightBounds>& leaves,
				int depth, uint64_t bits );
};

#endif
