// light_tree.cc: the `light_sampler` modes (light_tree.h; mrt-124)
#include "light_tree.h"
#include <algorithm>
#include <cmath>

const char* lightSamplerName( int mode ){
	switch( mode ){
		case LIGHTSEL_UNIFORM: return "uniform";
		case LIGHTSEL_POWER:   return "power";
		case LIGHTSEL_TREE:    return "tree";
		default:               return "all";
	}
}

static inline double safeSqrt( double x ){ return std::sqrt( std::max( 0.0, x ) ); }
// cos(max(0, a - b)) and sin(max(0, a - b)) from the angles' cosines and sines
static inline double cosSub( double sa, double ca, double sb, double cb ){
	return ca > cb ? 1.0 : ca * cb + sa * sb;
}
static inline double sinSub( double sa, double ca, double sb, double cb ){
	return ca > cb ? 0.0 : sa * cb - ca * sb;
}

// pbrt-v4 LightBounds::Importance, with the two kinds of power (light_tree.h)
double LightBounds::importance( const gmVector3& p, const gmVector3& n ) const {
	const gmVector3 pc( 0.5 * ( lo[0] + hi[0] ), 0.5 * ( lo[1] + hi[1] ), 0.5 * ( lo[2] + hi[2] ) );
	const gmVector3 diag( hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2] );
	const double r2 = 0.25 * dot( diag, diag );		// the bounding sphere's radius^2
	gmVector3 wi = p - pc;
	const double d2 = dot( wi, wi );
	// the directions the box covers from p (pbrt BoundSubtendedDirections): all of
	//  them from inside its bounding sphere
	double cosB = -1.0;
	if( d2 > r2 ) cosB = safeSqrt( 1.0 - r2 / d2 );
	const double sinB = safeSqrt( 1.0 - cosB * cosB );
	if( d2 > 0.0 ) wi = wi / std::sqrt( d2 );
	else wi = gmVector3( 0, 0, 1 );		// p at the centre: cosB = -1 decides alone
	// theta': the angle from the cone to p, less theta_o and the box's angular radius
	const double cosW = dot( w, wi ), sinW = safeSqrt( 1.0 - cosW * cosW );
	const double sinO = safeSqrt( 1.0 - cosO * cosO );
	const double cosX = cosSub( sinW, cosW, sinO, cosO ), sinX = sinSub( sinW, cosW, sinO, cosO );
	const double cosP = cosSub( sinX, cosX, sinB, cosB );
	if( cosP <= cosE ) return 0.0;
	double imp = ( I / std::max( std::max( d2, r2 ), 1e-12 ) + F ) * cosP;
	if( n[0] != 0.0 || n[1] != 0.0 || n[2] != 0.0 ){
		const double cosI = std::fabs( dot( wi, n ) ), sinI = safeSqrt( 1.0 - cosI * cosI );
		imp *= cosSub( sinI, cosI, sinB, cosB );
	}
	return std::max( imp, 0.0 );
}

// the cone holding both cones (pbrt-v4 Union(DirectionCone, DirectionCone)); cos = -1: all
static void coneUnion( const gmVector3& wa, double ca, const gmVector3& wb, double cb, gmVector3& w, double& c ){
	const double ta = std::acos( std::clamp( ca, -1.0, 1.0 ) ), tb = std::acos( std::clamp( cb, -1.0, 1.0 ) );
	const double td = std::acos( std::clamp( dot( wa, wb ), -1.0, 1.0 ) );
	if( std::min( td + tb, M_PI ) <= ta ){ w = wa;  c = ca;  return; }
	if( std::min( td + ta, M_PI ) <= tb ){ w = wb;  c = cb;  return; }
	const double to = 0.5 * ( ta + td + tb );
	gmVector3 wr = cross( wa, wb );
	if( to >= M_PI || dot( wr, wr ) == 0.0 ){ w = gmVector3( 0, 0, 1 );  c = -1.0;  return; }
	wr.normalize();
	const double tr = to - ta;		// wa turned toward wb by tr about wr (wa is normal to wr)
	w = wa * std::cos( tr ) + cross( wr, wa ) * std::sin( tr );
	w.normalize();
	c = std::cos( to );
}

static LightBounds unite( const LightBounds& a, const LightBounds& b ){
	if( a.I + a.F <= 0.0 ) return b;
	if( b.I + b.F <= 0.0 ) return a;
	LightBounds u;
	for( int k = 0; k < 3; k++ ){
		u.lo[k] = std::min( a.lo[k], b.lo[k] );
		u.hi[k] = std::max( a.hi[k], b.hi[k] );
	}
	coneUnion( a.w, a.cosO, b.w, b.cosO, u.w, u.cosO );
	u.cosE = std::min( a.cosE, b.cosE );
	u.I = a.I + b.I;
	u.F = a.F + b.F;
	return u;
}

// pbrt-v4 BVHLightSampler::EvaluateCost: power x the orientation measure M_Omega x
//  the box's surface area, x Kr (long thin boxes split across their length)
static double splitCost( const LightBounds& b, const double ext[3], int dim ){
	const double to = std::acos( std::clamp( b.cosO, -1.0, 1.0 ) ), te = std::acos( std::clamp( b.cosE, -1.0, 1.0 ) );
	const double tw = std::min( to + te, M_PI ), sinO = safeSqrt( 1.0 - b.cosO * b.cosO );
	const double mOmega = 2.0 * M_PI * ( 1.0 - b.cosO )
		+ M_PI / 2.0 * ( 2.0 * tw * sinO - std::cos( to - 2.0 * tw ) - 2.0 * to * sinO + b.cosO );
	const double kr = std::max( { ext[0], ext[1], ext[2] } ) / std::max( ext[dim], 1e-300 );
	const double dx = b.hi[0] - b.lo[0], dy = b.hi[1] - b.lo[1], dz = b.hi[2] - b.lo[2];
	const double area = 2.0 * ( dx * dy + dy * dz + dz * dx );
	return ( b.I + b.F ) * mOmega * kr * area;
}

int LightSampler::buildNode( std::vector<int>& idx, int start, int end, const std::vector<LightBounds>& leaves,
		int depth, uint64_t bits ){
	maxDepth = std::max( maxDepth, depth );
	const int me = (int)tree.size();
	tree.push_back( Node() );
	if( end - start == 1 ){
		tree[me].b = leaves[idx[start]];
		tree[me].leaf = idx[start];
		trail[idx[start]] = bits;
		leafNode[idx[start]] = me;
		return me;
	}
	// the centroids' box and the whole box
	double clo[3] = { INFINITY, INFINITY, INFINITY }, chi[3] = { -INFINITY, -INFINITY, -INFINITY };
	double blo[3] = { INFINITY, INFINITY, INFINITY }, bhi[3] = { -INFINITY, -INFINITY, -INFINITY };
	for( int i = start; i < end; i++ ){
		const LightBounds& b = leaves[idx[i]];
		for( int k = 0; k < 3; k++ ){
			const double c = 0.5 * ( b.lo[k] + b.hi[k] );
			clo[k] = std::min( clo[k], c );  chi[k] = std::max( chi[k], c );
			blo[k] = std::min( blo[k], b.lo[k] );  bhi[k] = std::max( bhi[k], b.hi[k] );
		}
	}
	const double ext[3] = { bhi[0] - blo[0], bhi[1] - blo[1], bhi[2] - blo[2] };
	// the cheapest of 12 buckets' 11 planes on each axis (pbrt-v4 buildBVH); deep in the
	//  tree, or with all centroids at one point, the middle by count instead (the
	//  trail's 64 bits must hold the depth)
	enum { NB = 12 };
	double best = INFINITY;
	int bestDim = -1, bestCut = -1;
	if( depth < 32 )
		for( int dim = 0; dim < 3; dim++ ){
			if( !( chi[dim] > clo[dim] ) ) continue;
			LightBounds bucket[NB];
			bool used[NB] = { false };
			for( int i = start; i < end; i++ ){
				const LightBounds& b = leaves[idx[i]];
				const double c = 0.5 * ( b.lo[dim] + b.hi[dim] );
				int k = std::min( NB - 1, (int)( NB * ( c - clo[dim] ) / ( chi[dim] - clo[dim] ) ) );
				bucket[k] = used[k] ? unite( bucket[k], b ) : b;
				used[k] = true;
			}
			for( int cut = 0; cut < NB - 1; cut++ ){
				LightBounds a, b;
				bool ua = false, ub = false;
				for( int k = 0; k <= cut; k++ ) if( used[k] ){ a = ua ? unite( a, bucket[k] ) : bucket[k];  ua = true; }
				for( int k = cut + 1; k < NB; k++ ) if( used[k] ){ b = ub ? unite( b, bucket[k] ) : bucket[k];  ub = true; }
				if( !ua || !ub ) continue;
				const double cost = splitCost( a, ext, dim ) + splitCost( b, ext, dim );
				if( cost < best ){ best = cost;  bestDim = dim;  bestCut = cut; }
			}
		}
	int mid = -1;
	if( bestDim >= 0 ){
		const double lo = clo[bestDim], span = chi[bestDim] - clo[bestDim];
		int* m = std::partition( idx.data() + start, idx.data() + end, [&]( int i ){
			const double c = 0.5 * ( leaves[i].lo[bestDim] + leaves[i].hi[bestDim] );
			return std::min( NB - 1, (int)( NB * ( c - lo ) / span ) ) <= bestCut;
		} );
		mid = (int)( m - idx.data() );
	}
	if( mid <= start || mid >= end ){
		int dim = 0;
		for( int k = 1; k < 3; k++ ) if( chi[k] - clo[k] > chi[dim] - clo[dim] ) dim = k;
		mid = ( start + end ) / 2;
		std::nth_element( idx.data() + start, idx.data() + mid, idx.data() + end, [&]( int a, int b ){
			return leaves[a].lo[dim] + leaves[a].hi[dim] < leaves[b].lo[dim] + leaves[b].hi[dim]; } );
	}
	buildNode( idx, start, mid, leaves, depth + 1, bits );
	const int second = buildNode( idx, mid, end, leaves, depth + 1, bits | ( uint64_t( 1 ) << depth ) );
	tree[me].child = second;
	tree[me].b = unite( tree[me + 1].b, tree[second].b );
	return me;
}

void LightSampler::build( int m, const std::vector<LightBounds>& leaves ){
	mode = m;
	numLeaves = (int)leaves.size();
	cdf.clear();  weight.clear();  tree.clear();  trail.clear();  leafNode.clear();
	total = 0.0;
	maxDepth = 0;
	if( mode == LIGHTSEL_UNIFORM || mode == LIGHTSEL_POWER ){
		for( const LightBounds& b : leaves ){
			const double wt = b.I + b.F <= 0.0 ? 0.0 : mode == LIGHTSEL_UNIFORM ? 1.0 : b.I + b.F;
			weight.push_back( wt );
			total += wt;
			cdf.push_back( total );
		}
		if( !( total > 0.0 ) ) numLeaves = 0;
		return;
	}
	// the tree over the leaves with power (a black light is never picked)
	std::vector<int> idx;
	for( int i = 0; i < numLeaves; i++ )
		if( leaves[i].I + leaves[i].F > 0.0 ) idx.push_back( i );
	trail.assign( numLeaves, 0 );
	leafNode.assign( numLeaves, -1 );
	if( idx.empty() ){ numLeaves = 0;  return; }
	tree.reserve( 2 * idx.size() );
	buildNode( idx, 0, (int)idx.size(), leaves, 0, 0 );
}

// u in [0,1) kept below 1 as it is rescaled down the tree
static const double ONE_MINUS = 0x1.fffffffffffffp-1;

int LightSampler::sample( const gmVector3& p, const gmVector3& n, double u, double& pmf ) const {
	pmf = 0.0;
	if( numLeaves == 0 ) return -1;
	if( mode != LIGHTSEL_TREE ){
		const double target = u * total;
		int i = (int)( std::upper_bound( cdf.begin(), cdf.end(), target ) - cdf.begin() );
		if( i >= numLeaves ) i = numLeaves - 1;
		while( i > 0 && weight[i] <= 0.0 ) i--;		// (u * total rounded onto a step)
		if( weight[i] <= 0.0 ) return -1;
		pmf = weight[i] / total;
		return i;
	}
	int node = 0;
	double pr = 1.0;
	if( tree[0].leaf >= 0 ){
		if( !( tree[0].b.importance( p, n ) > 0.0 ) ) return -1;
		pmf = 1.0;
		return tree[0].leaf;
	}
	while( tree[node].leaf < 0 ){
		const double i0 = tree[node + 1].b.importance( p, n ), i1 = tree[tree[node].child].b.importance( p, n );
		const double s = i0 + i1;
		if( !( s > 0.0 ) ) return -1;
		const double p0 = i0 / s;
		if( u < p0 ){
			u = std::min( u / p0, ONE_MINUS );
			pr *= p0;
			node = node + 1;
		}
		else{
			u = std::min( ( u - p0 ) / ( 1.0 - p0 ), ONE_MINUS );
			pr *= 1.0 - p0;
			node = tree[node].child;
		}
	}
	pmf = pr;
	return tree[node].leaf;
}

double LightSampler::pmf( const gmVector3& p, const gmVector3& n, int leaf ) const {
	if( numLeaves == 0 || leaf < 0 || leaf >= numLeaves ) return 0.0;
	if( mode != LIGHTSEL_TREE )
		return weight[leaf] / total;
	if( leafNode[leaf] < 0 ) return 0.0;
	if( tree[0].leaf >= 0 )
		return tree[0].b.importance( p, n ) > 0.0 ? 1.0 : 0.0;
	const uint64_t bits = trail[leaf];
	int node = 0, depth = 0;
	double pr = 1.0;
	while( tree[node].leaf < 0 ){
		const double i0 = tree[node + 1].b.importance( p, n ), i1 = tree[tree[node].child].b.importance( p, n );
		const double s = i0 + i1;
		if( !( s > 0.0 ) ) return 0.0;
		const double p0 = i0 / s;
		if( !( ( bits >> depth ) & 1 ) ){
			pr *= p0;
			node = node + 1;
		}
		else{
			pr *= 1.0 - p0;
			node = tree[node].child;
		}
		depth++;
	}
	return pr;
}
