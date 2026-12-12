// *************************************************************************
//    file: guiding.cc
// purpose: The SD-tree of guiding.h (Mueller, Gross and Novak, "Practical Path
//          Guiding for Efficient Light-Transport Simulation", EGSR 2017).
// *************************************************************************

#include "guiding.h"
#include <algorithm>
#include <cmath>
#include <utility>

namespace guiding {

gmVector3 squareToDir( double x, double y ){
	const double z = 2.0 * x - 1.0, r = sqrt( std::max( 0.0, 1.0 - z * z ) ), phi = 2.0 * M_PI * y;
	return gmVector3( r * cos( phi ), r * sin( phi ), z );
}

void dirToSquare( const gmVector3& w, double& x, double& y ){
	x = std::min( 1.0, std::max( 0.0, 0.5 * ( w[2] + 1.0 ) ) );
	double phi = atan2( w[1], w[0] );
	if( phi < 0.0 ) phi += 2.0 * M_PI;
	y = std::min( 1.0, std::max( 0.0, phi / ( 2.0 * M_PI ) ) );
}

// the first shape: 16 equal cells (two levels)
static std::vector<QNode> startTopo( void ){
	std::vector<QNode> t( 5 );
	for( int i = 0; i < 4; i++ ){
		t[0].child[i] = i + 1;
		for( int j = 0; j < 4; j++ ) t[i + 1].child[j] = -1;
	}
	for( QNode& q : t ) for( float& s : q.sum ) s = 0.0f;
	return t;
}

void SDTree::Building::reset( std::vector<QNode>&& t ){
	topo = std::move( t );
	acc.reset( new std::atomic<double>[ topo.size() * 4 ] );
	for( size_t i = 0; i < topo.size() * 4; i++ ) acc[i].store( 0.0, std::memory_order_relaxed );
	count.store( 0, std::memory_order_relaxed );
}

void SDTree::init( const double l[3], const double h[3] ){
	for( int a = 0; a < 3; a++ ){
		const double e = std::max( 1e-6, h[a] - l[a] ), pad = 1e-3 * e;
		lo[a] = l[a] - pad;
		ext[a] = e + 2.0 * pad;
	}
	snodes.assign( 1, SNode{ { -1, -1 }, 0, 0 } );
	sampleRoot.clear();  total.clear();  radScale.clear();  qs.clear();
	build.clear();
	build.emplace_back( new Building );
	build[0]->reset( startTopo() );
	iteration = 0;
}

int SDTree::leafAt( const gmVector3& p ) const {
	double c[3];
	for( int a = 0; a < 3; a++ ) c[a] = std::min( 1.0, std::max( 0.0, ( p[a] - lo[a] ) / ext[a] ) );
	int n = 0;
	while( snodes[n].leaf < 0 ){
		const int a = snodes[n].axis;
		if( c[a] < 0.5 ){ c[a] *= 2.0;  n = snodes[n].child[0]; }
		else{ c[a] = 2.0 * c[a] - 1.0;  n = snodes[n].child[1]; }
	}
	return snodes[n].leaf;
}

// Sampling and the pdf walk the same nodes with the same float sums, so the pdf of a
//  sampled direction is the density it was drawn with. At each node: the x half by
//  its share, then the y half within it (so one 2D point is warped, not redrawn);
//  the density on the square doubles per level times the quadrant's share x 4.
gmVector3 SDTree::sample( int leaf, double u, double v, double& pdf ) const {
	int n = sampleRoot[leaf];
	double ox = 0.0, oy = 0.0, size = 1.0, p = 1.0;
	for( ;; ){
		const QNode& q = qs[n];
		const double tot = (double)q.sum[0] + q.sum[1] + q.sum[2] + q.sum[3];
		if( !( tot > 0.0 ) ) break;		// uniform over this node (pdf walks the same)
		const double pL = ( (double)q.sum[0] + q.sum[2] ) / tot;
		int xh;
		if( u < pL ){ xh = 0;  u = u / pL; }
		else{ xh = 1;  u = ( u - pL ) / ( 1.0 - pL ); }
		const double a = q.sum[xh], b = q.sum[xh + 2], pB = a / ( a + b );
		int yh;
		if( v < pB ){ yh = 0;  v = v / pB; }
		else{ yh = 1;  v = ( v - pB ) / ( 1.0 - pB ); }
		u = std::min( std::max( u, 0.0 ), 1.0 );
		v = std::min( std::max( v, 0.0 ), 1.0 );
		const int i = xh | ( yh << 1 );
		p *= 4.0 * q.sum[i] / tot;
		size *= 0.5;
		ox += xh * size;  oy += yh * size;
		if( q.child[i] < 0 ) break;
		n = q.child[i];
	}
	pdf = p / ( 4.0 * M_PI );
	return squareToDir( ox + u * size, oy + v * size );
}

double SDTree::pdf( int leaf, const gmVector3& w ) const {
	double x, y;
	dirToSquare( w, x, y );
	int n = sampleRoot[leaf];
	double p = 1.0;
	for( ;; ){
		const QNode& q = qs[n];
		const double tot = (double)q.sum[0] + q.sum[1] + q.sum[2] + q.sum[3];
		if( !( tot > 0.0 ) ) break;
		const int xh = x >= 0.5, yh = y >= 0.5, i = xh | ( yh << 1 );
		if( !( q.sum[i] > 0.0f ) ) return 0.0;
		p *= 4.0 * q.sum[i] / tot;
		x = 2.0 * x - xh;  y = 2.0 * y - yh;
		if( q.child[i] < 0 ) break;
		n = q.child[i];
	}
	return p / ( 4.0 * M_PI );
}

void SDTree::record( const gmVector3& p, const gmVector3& w, double value ){
	Building& b = *build[leafAt( p )];
	b.count.fetch_add( 1, std::memory_order_relaxed );
	if( !( value > 0.0 ) || !std::isfinite( value ) ) return;
	double x, y;
	dirToSquare( w, x, y );
	int n = 0;
	for( ;; ){
		const int xh = x >= 0.5, yh = y >= 0.5, i = xh | ( yh << 1 );
		x = 2.0 * x - xh;  y = 2.0 * y - yh;
		const int c = b.topo[n].child[i];
		if( c < 0 ){
			std::atomic<double>& a = b.acc[4 * n + i];
			double old = a.load( std::memory_order_relaxed );
			while( !a.compare_exchange_weak( old, old + value, std::memory_order_relaxed ) ) {}
			return;
		}
		n = c;
	}
}

// the recorded energy as a tree with every node's quadrant sums (dst, from index 0)
static double gather( const std::vector<QNode>& topo, const std::atomic<double>* acc, int n, std::vector<QNode>& dst ){
	const int me = (int)dst.size();
	dst.push_back( QNode() );
	double tot = 0.0;
	for( int i = 0; i < 4; i++ ){
		const int c = topo[n].child[i];
		double e;
		int ci = -1;
		if( c < 0 ) e = acc[4 * n + i].load( std::memory_order_relaxed );
		else{ ci = (int)dst.size();  e = gather( topo, acc, c, dst ); }
		dst[me].child[i] = ci;
		dst[me].sum[i] = (float)e;
		tot += e;
	}
	return tot;
}

// the next shape from the energy in src (node s; s < 0: a leaf quadrant of energy e
//  spread evenly): a quadrant over RHO of the total splits, others stay leaves
static int grow( const std::vector<QNode>& src, int s, double e, double totalE, int depth, std::vector<QNode>& dst ){
	const int me = (int)dst.size();
	dst.push_back( QNode() );
	for( int i = 0; i < 4; i++ ){
		const double ei = s >= 0 ? (double)src[s].sum[i] : 0.25 * e;
		const int si = s >= 0 ? src[s].child[i] : -1;
		dst[me].sum[i] = 0.0f;
		dst[me].child[i] = -1;
		if( ei / totalE > RHO && depth < MAX_QDEPTH ){
			const int c = grow( src, si, ei, totalE, depth + 1, dst );
			dst[me].child[i] = c;
		}
	}
	return me;
}

void SDTree::refine( void ){
	const size_t nOld = build.size();
	// 1. what each leaf recorded becomes its sampling tree
	std::vector<std::vector<QNode>> trees( nOld );
	std::vector<double> counts( nOld );
	for( size_t l = 0; l < nOld; l++ ){
		gather( build[l]->topo, build[l]->acc.get(), 0, trees[l] );
		counts[l] = (double)build[l]->count.load();
	}
	// 2. the S-tree: a leaf over C sqrt(2^k) samples splits (its halves take its tree
	//  and half its count each, and split again while that is still over)
	const double thr = spatialC * sqrt( pow( 2.0, iteration ) );
	std::vector<std::pair<int, int>> oldLeaves;		// (S-node, old leaf)
	for( size_t sn = 0; sn < snodes.size(); sn++ )
		if( snodes[sn].leaf >= 0 ) oldLeaves.push_back( { (int)sn, snodes[sn].leaf } );
	std::vector<std::vector<QNode>> newTrees;
	std::vector<double> newCounts;		// the old leaf's whole count (mrt-121: radScale)
	newTrees.reserve( oldLeaves.size() );
	struct Job { int sn; double count; };
	for( const auto& ol : oldLeaves ){
		std::vector<Job> stack{ { ol.first, counts[ol.second] } };
		while( !stack.empty() ){
			const Job j = stack.back();
			stack.pop_back();
			if( j.count > thr && snodes.size() < ( 1u << 22 ) ){
				const int a = snodes[j.sn].axis, c0 = (int)snodes.size();
				snodes.push_back( SNode{ { -1, -1 }, ( a + 1 ) % 3, -1 } );
				snodes.push_back( SNode{ { -1, -1 }, ( a + 1 ) % 3, -1 } );
				snodes[j.sn].child[0] = c0;  snodes[j.sn].child[1] = c0 + 1;
				snodes[j.sn].leaf = -1;
				stack.push_back( { c0, 0.5 * j.count } );
				stack.push_back( { c0 + 1, 0.5 * j.count } );
			}
			else{
				snodes[j.sn].leaf = (int)newTrees.size();
				newTrees.push_back( trees[ol.second] );
				newCounts.push_back( counts[ol.second] );
			}
		}
	}
	// 3. flatten the sampling trees; each leaf's next shape from its energy
	const size_t nNew = newTrees.size();
	qs.clear();
	sampleRoot.assign( nNew, 0 );
	total.assign( nNew, 0.0f );
	radScale.assign( nNew, 0.0 );
	build.clear();
	build.reserve( nNew );
	for( size_t l = 0; l < nNew; l++ ){
		const std::vector<QNode>& t = newTrees[l];
		const int off = (int)qs.size();
		sampleRoot[l] = off;
		for( QNode q : t ){
			for( int i = 0; i < 4; i++ ) if( q.child[i] >= 0 ) q.child[i] += off;
			qs.push_back( q );
		}
		const double tot = (double)t[0].sum[0] + t[0].sum[1] + t[0].sum[2] + t[0].sum[3];
		total[l] = (float)tot;
		// a split leaf's halves both carry the whole tree, so the whole count divides it
		radScale[l] = newCounts[l] > 0.0 ? tot / newCounts[l] : 0.0;
		build.emplace_back( new Building );
		if( tot > 0.0 ){
			std::vector<QNode> shape;
			grow( t, 0, tot, tot, 1, shape );
			build[l]->reset( std::move( shape ) );
		}
		else
			build[l]->reset( startTopo() );
	}
	iteration++;
}

}
