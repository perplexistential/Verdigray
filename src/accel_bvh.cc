// *************************************************************************
//    file: accel_bvh.cc
// purpose: Our own bounding volume hierarchy.
//
//  Build: top-down, binned surface area heuristic (SAH). At each node the
//    prims' centroids are dropped into BINS buckets along each axis, and the
//    split between buckets with the lowest
//        cost = A(left)*N(left) + A(right)*N(right)
//    (A = box surface area, N = prim count) is taken, unless making a leaf
//    is cheaper. Nodes are stored in one flat array in depth-first order:
//    a node's left child is the next node, its right child is node.right.
//  Traversal: iterative, with a small explicit stack. Both children's boxes
//    are tested; the nearer one is visited first and the farther pushed, and
//    a box farther than the best hit so far is skipped.
//  Prims are intersected with the original double precision code
//    (intersectPrim), so a hit is exactly what the brute loop would compute.
// *************************************************************************

#include "accel.h"
#include <algorithm>
#include <cmath>
#include <limits>

using namespace std;

namespace {

const int BINS = 16;		// SAH buckets per axis
const int MAX_LEAF = 4;		// a node this small may stay a leaf
const int MAX_DEPTH = 48;	// deeper nodes become leaves, so...
const int STACK = 64;		// ...the traversal stack can never overflow
const double INF = numeric_limits<double>::infinity();

struct Box{
	double lo[3], hi[3];
	Box(){ for( int a=0; a < 3; a++ ){ lo[a] = INF; hi[a] = -INF; } }
	void grow( const double* l, const double* h ){
		for( int a=0; a < 3; a++ ){
			lo[a] = min( lo[a], l[a] );
			hi[a] = max( hi[a], h[a] );
		}
	}
	void grow( const Box& b ){ grow( b.lo, b.hi ); }
	double area( void ) const {
		double dx = hi[0]-lo[0], dy = hi[1]-lo[1], dz = hi[2]-lo[2];
		if( dx < 0 ) return 0;	// empty
		return 2.0 * ( dx*dy + dy*dz + dz*dx );
	}
};

struct Node{
	double lo[3], hi[3];
	int first;		// leaf: index of its first prim
	int count;		// leaf: number of prims; 0 for an interior node
	int right;		// interior: index of the right child (left is this+1)
};

inline double centroid( const AccelPrim& p, int axis ){
	return 0.5 * ( p.lo[axis] + p.hi[axis] );
}

class Bvh{
	public:
		vector<AccelPrim> prims;
		vector<Node> nodes;

		void build( void ){
			nodes.clear();
			if( prims.empty() )
				return;
			nodes.reserve( 2 * prims.size() );
			buildNode( 0, (int)prims.size(), 0 );
		}

		// Nearest prim passing f in [t0,t1], tie rule applied (considerPrim)
		bool query( ray_t& ray, double t0, double t1, double time,
				const PrimFilter& f, PrimHit& best ) const
		{
			if( nodes.empty() )
				return false;
			Slab s( ray );
			int stack[STACK], sp = 0, n = 0;
			// boxes are culled against the best hit so far (+1 ulp for ties; past glass, an opaque face in its place)
			auto limit = [&]{ return best.prim ? best.prim->clear ? best.t() + SAME_PLACE : nextafter( best.t(), INF ) : t1; };
			if( s.enter( nodes[0], t0, t1 ) == INF )
				return false;

			while( true ){
				const Node& node = nodes[n];
				if( node.count > 0 ){
					for( int i = node.first; i < node.first + node.count; i++ )
						considerPrim( prims[i], ray, t0, t1, time, f, best, false );
				}
				else{
					int l = n + 1, r = node.right;
					double tl = s.enter( nodes[l], t0, limit() ),
						   tr = s.enter( nodes[r], t0, limit() );
					if( tl != INF && tr != INF ){
						if( tr < tl ) swap( l, r );
						stack[sp++] = r;	// visit the nearer child first
						n = l;
						continue;
					}
					if( tl != INF ){ n = l; continue; }
					if( tr != INF ){ n = r; continue; }
				}
				// pop the next node whose box is still in front of the best hit
				do{
					if( sp == 0 )
						return best.prim != NULL;
					n = stack[--sp];
				}while( s.enter( nodes[n], t0, limit() ) == INF );
			}
		}

		// Any hit in [t0,t1]?
		bool any( ray_t& ray, double t0, double t1, double time ) const {
			if( nodes.empty() )
				return false;
			Slab s( ray );
			hit_t hit;
			int stack[STACK], sp = 0;
			stack[sp++] = 0;
			while( sp > 0 ){
				const Node& node = nodes[stack[--sp]];
				if( s.enter( node, t0, t1 ) == INF )
					continue;
				if( node.count > 0 ){
					for( int i = node.first; i < node.first + node.count; i++ )
						if( intersectPrim( prims[i], ray, t0, t1, hit, time ) )
							return true;
				}
				else{
					stack[sp++] = node.right;
					stack[sp++] = (int)( &node - &nodes[0] ) + 1;
				}
			}
			return false;
		}

	private:
		// ray/box slab test; returns the entry distance, or INF on a miss
		struct Slab{
			double o[3], inv[3];
			Slab( ray_t& ray ){
				gmVector3 org = ray.get_origin(), d = ray.get_dir_norm();
				for( int a=0; a < 3; a++ ){
					o[a] = org[a];
					inv[a] = 1.0 / d[a];	// +-inf for an axis-parallel ray
				}
			}
			double enter( const Node& n, double t0, double t1 ) const {
				double tmin = t0, tmax = t1;
				for( int a=0; a < 3; a++ ){
					double ta = ( n.lo[a] - o[a] ) * inv[a],
						   tb = ( n.hi[a] - o[a] ) * inv[a];
					if( ta > tb ) swap( ta, tb );
					// an axis-parallel ray gives +-inf here; NaN (origin exactly
					// on a slab plane, 0*inf) fails both comparisons below and
					// leaves the interval unchanged
					if( ta > tmin ) tmin = ta;
					if( tb < tmax ) tmax = tb;
					if( tmin > tmax ) return INF;
				}
				return tmin;
			}
		};

		Box boundsOf( int start, int end ) const {
			Box b;
			for( int i = start; i < end; i++ )
				b.grow( prims[i].lo, prims[i].hi );
			return b;
		}

		// builds the subtree for prims [start,end); returns its node index
		int buildNode( int start, int end, int depth ){
			int index = (int)nodes.size();
			nodes.push_back( Node() );
			Box b = boundsOf( start, end );
			for( int a=0; a < 3; a++ ){
				nodes[index].lo[a] = b.lo[a];
				nodes[index].hi[a] = b.hi[a];
			}
			int count = end - start;

			// centroid bounds pick the bucket ranges
			double clo[3], chi[3];
			for( int a=0; a < 3; a++ ){ clo[a] = INF; chi[a] = -INF; }
			for( int i = start; i < end; i++ )
				for( int a=0; a < 3; a++ ){
					clo[a] = min( clo[a], centroid(prims[i], a) );
					chi[a] = max( chi[a], centroid(prims[i], a) );
				}

			// best SAH split over all axes and bucket boundaries
			double bestCost = INF;
			int bestAxis = -1, bestSplit = -1;
			for( int a=0; a < 3; a++ ){
				double extent = chi[a] - clo[a];
				if( !( extent > 0 ) )
					continue;
				Box bin[BINS];
				int num[BINS] = { 0 };
				for( int i = start; i < end; i++ ){
					int k = bucket( prims[i], a, clo[a], extent );
					bin[k].grow( prims[i].lo, prims[i].hi );
					num[k]++;
				}
				// sweep from the right, then from the left
				double rightArea[BINS];
				int rightNum[BINS];
				Box acc;
				int accN = 0;
				for( int k = BINS-1; k > 0; k-- ){
					acc.grow( bin[k] );
					accN += num[k];
					rightArea[k] = acc.area();
					rightNum[k] = accN;
				}
				acc = Box();
				accN = 0;
				for( int k = 1; k < BINS; k++ ){	// split between k-1 and k
					acc.grow( bin[k-1] );
					accN += num[k-1];
					if( accN == 0 || rightNum[k] == 0 )
						continue;
					double cost = acc.area() * accN + rightArea[k] * rightNum[k];
					if( cost < bestCost ){
						bestCost = cost;
						bestAxis = a;
						bestSplit = k;
					}
				}
			}

			// leaf if no split exists, or a small node is cheaper unsplit
			// (cost of a leaf: N prim tests; of a split: one more box test
			// plus the area-weighted prim tests of the two children)
			double leafCost = count,
				   splitCost = 1.0 + bestCost / max( b.area(), 1e-300 );
			if( bestAxis < 0 || depth >= MAX_DEPTH
					|| ( count <= MAX_LEAF && leafCost <= splitCost ) ){
				nodes[index].first = start;
				nodes[index].count = count;
				nodes[index].right = -1;
				return index;
			}

			double ext = chi[bestAxis] - clo[bestAxis];
			AccelPrim* mid = std::partition( &prims[start], &prims[0] + end,
				[&]( const AccelPrim& p ){
					return bucket( p, bestAxis, clo[bestAxis], ext ) < bestSplit;
				} );
			int m = (int)( mid - &prims[0] );
			if( m == start || m == end )	// cannot happen; split in half anyway
				m = ( start + end ) / 2;

			nodes[index].count = 0;
			nodes[index].first = -1;
			buildNode( start, m, depth+1 );				// left = index+1
			int r = buildNode( m, end, depth+1 );
			nodes[index].right = r;
			return index;
		}

		static int bucket( const AccelPrim& p, int axis, double lo, double extent ){
			int k = (int)( BINS * ( centroid(p, axis) - lo ) / extent );
			return min( max( k, 0 ), BINS-1 );
		}
};

////////////////////////////////////////////////////////////////////////
class BvhAccel : public PrimAccel{
	public:
		BvhAccel( std::list<surface_t*>& surfaces ){
			gatherAccelPrims( surfaces, trees[MAIN].prims, trees[SHELL].prims );
			trees[MAIN].build();
			trees[SHELL].build();
			hasShells = !trees[SHELL].prims.empty();
		}
		const char* name( void ) const { return "bvh"; }

		size_t numPrims( void ) const { return trees[0].prims.size() + trees[1].prims.size(); }
		size_t numNodes( void ) const { return trees[0].nodes.size() + trees[1].nodes.size(); }

	protected:
		bool query( Set set, ray_t& ray, double t0, double t1, double time,
				const PrimFilter& f, PrimHit& out ){
			return trees[set].query( ray, t0, t1, time, f, out );
		}
		bool any( Set set, ray_t& ray, double t0, double t1, double time ){
			return trees[set].any( ray, t0, t1, time );
		}

	private:
		Bvh trees[2];	// MAIN, SHELL
};

}	// namespace

Accel* makeBvhAccel( std::list<surface_t*>& surfaces ){
	BvhAccel* a = new BvhAccel( surfaces );
	cerr << "bvh: " << a->numPrims() << " prims, " << a->numNodes() << " nodes" << endl;
	return a;
}
