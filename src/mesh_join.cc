// Lamp paths joined to the camera through glass meshes: see mesh_join.h.

#include "scene.h"
#include "mesh_join.h"
#include "photon.h"
#include "functions.h"
#include "rng.h"
#include "gpu/shared/glass_split.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <thread>

using std::cerr;
using std::endl;
using meshjoin::Land;
using meshjoin::Start;
using meshjoin::Node;
using meshjoin::Table;

static inline gmVector3 mul( const gmVector3& a, const gmVector3& b ){
	return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] );
}
static inline double max3( const gmVector3& c ){ return std::max( c[0], std::max( c[1], c[2] ) ); }
static inline gmVector3 toG( const mrt::mnee::D3& v ){ return gmVector3( v.x, v.y, v.z ); }

// e = a u + b v in the plane of u and v (least squares); false: they are parallel
static bool inPlane( const gmVector3& u, const gmVector3& v, const gmVector3& e, double& a, double& b ){
	const double uu = dot( u, u ), uv = dot( u, v ), vv = dot( v, v ), det = uu * vv - uv * uv;
	if( !( det > 1e-24 * uu * vv ) ) return false;
	const double eu = dot( e, u ), ev = dot( e, v );
	a = ( vv * eu - uv * ev ) / det;
	b = ( uu * ev - uv * eu ) / det;
	return true;
}

////////// the tree //////////

// where a lamp path's point may land on q, and wider by how far a hit point can lie off its surface
//  (its rounding, by the size of all its coordinates: over a flat floor the box is otherwise as
//  thin as nothing, and on the card 1 in 80 lookups there missed it, mrt-174)
static void neighbourhood( const Start& q, double cell, double lo[3], double hi[3] ){
	double big = 1.0;
	for( int k = 0; k < 3; k++ ) big = std::max( big, fabs( q.p[k] ) );
	for( int k = 0; k < 3; k++ ){
		const double m = q.p[k] + q.dp[0][k] * q.off[0] + q.dp[1][k] * q.off[1];
		const double r = cell * ( fabs( q.dp[0][k] ) + fabs( q.dp[1][k] ) ) * 1.05 + 1e-4 * big;
		lo[k] = m - r;
		hi[k] = m + r;
	}
}

// The tree. A node is entered with its `often` over its parent's, the most of any start in it, so one
//  start that is wanted often keeps a branch open for all that are not: split by place alone, a
//  lookup in the wine opened 265 nodes for 0.09 starts picked. So starts are told apart by how often
//  they are wanted as well: the split that costs least, (its box's surface) x often x (starts) summed
//  over both sides (the surface area heuristic, MacDonald & Booth 1990, with the chance of
//  entering in it), of BINS places along x, y, z and log2 often
void Table::build( void ){
	enum { BINS = 32, LEAF = 8, DEEP = 40 };		// DEEP: the lookups' stacks hold more (JoinWalk::DEEP)
	nodes.clear();
	order.resize( starts.size() );
	for( size_t i = 0; i < order.size(); i++ ) order[i] = (int)i;
	if( starts.empty() ) return;
	struct Box {
		double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 }, often = 0.0;
		int n = 0;
		void add( const Box& b ){
			for( int k = 0; k < 3; k++ ){ lo[k] = std::min( lo[k], b.lo[k] );  hi[k] = std::max( hi[k], b.hi[k] ); }
			often = std::max( often, b.often );
			n += b.n;
		}
		double area( void ) const {
			const double x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2];
			return n ? x * y + y * z + z * x : 0.0;
		}
		double cost( void ) const { return area() * often * n; }
	};
	struct Item { Box b;  double at[4]; };
	std::vector<Item> items( starts.size() );
	for( size_t i = 0; i < items.size(); i++ ){
		Item& t = items[i];
		neighbourhood( starts[i], cell, t.b.lo, t.b.hi );
		t.b.often = starts[i].often;
		t.b.n = 1;
		for( int k = 0; k < 3; k++ ) t.at[k] = 0.5 * ( t.b.lo[k] + t.b.hi[k] );
		t.at[3] = log2( std::max( starts[i].often, 1e-300 ) );
	}
	struct Job { int node, from, to, depth; };
	std::vector<Job> jobs;
	nodes.push_back( Node() );
	jobs.push_back( { 0, 0, (int)starts.size(), 0 } );
	while( !jobs.empty() ){
		const Job j = jobs.back();
		jobs.pop_back();
		const int count = j.to - j.from;
		Box all;
		double lo[4], hi[4];
		for( int k = 0; k < 4; k++ ){ lo[k] = 1e300;  hi[k] = -1e300; }
		for( int i = j.from; i < j.to; i++ ){
			const Item& t = items[order[i]];
			all.add( t.b );
			for( int k = 0; k < 4; k++ ){ lo[k] = std::min( lo[k], t.at[k] );  hi[k] = std::max( hi[k], t.at[k] ); }
		}
		int halvings = 0;		// from here to leaves by halves: they must still fit
		while( ( LEAF << halvings ) < count ) halvings++;
		int by = -1, bin = 0;
		auto binOf = [&]( int start, int k ){ return std::min( BINS - 1, (int)( ( items[start].at[k] - lo[k] ) / ( hi[k] - lo[k] ) * BINS ) ); };
		if( count > 1 && j.depth + halvings < DEEP ){
			// (two more boxes to look at against the starts left together)
			double best = count <= LEAF ? all.cost() - 2.0 * all.area() * all.often : 1e300;
			for( int k = 0; k < 4; k++ ) if( hi[k] > lo[k] ){
				Box b[BINS], right[BINS], left;
				for( int i = j.from; i < j.to; i++ ) b[binOf( order[i], k )].add( items[order[i]].b );
				for( int i = BINS - 1; i > 0; i-- ){ right[i] = b[i];  if( i < BINS - 1 ) right[i].add( right[i + 1] ); }
				for( int i = 1; i < BINS; i++ ){
					left.add( b[i - 1] );
					if( left.n && right[i].n && left.cost() + right[i].cost() < best ){ best = left.cost() + right[i].cost();  by = k;  bin = i; }
				}
			}
		}
		int mid = -1;
		if( by >= 0 ) mid = (int)( std::partition( order.begin() + j.from, order.begin() + j.to, [&]( int s ){ return binOf( s, by ) < bin; } ) - order.begin() );
		else if( count > LEAF ) mid = ( j.from + j.to ) / 2;		// all in one place, or too deep
		Node n;
		for( int k = 0; k < 3; k++ ){ n.lo[k] = all.lo[k];  n.hi[k] = all.hi[k]; }
		n.often = all.often;
		n.left = mid < 0 ? j.from : (int)nodes.size();
		n.count = mid < 0 ? count : 0;
		nodes[j.node] = n;
		if( mid < 0 ) continue;
		nodes.push_back( Node() );
		nodes.push_back( Node() );
		jobs.push_back( { n.left, j.from, mid, j.depth + 1 } );
		jobs.push_back( { n.left + 1, mid, j.to, j.depth + 1 } );
	}
}

bool Table::about( const Start& w, const gmVector3& D, double& a, double& b ) const {
	if( !( inPlane( w.dp[0], w.dp[1], D - w.p, a, b ) && fabs( a - w.off[0] ) <= cell && fabs( b - w.off[1] ) <= cell ) ) return false;
	// and in its own box: D may lie far off the plane, where only a wider box of the tree would lead
	//  to w. The camera's side asks w without the tree, and must not count on what that gave
	double lo[3], hi[3];
	neighbourhood( w, cell, lo, hi );
	for( int k = 0; k < 3; k++ ) if( !( D[k] >= lo[k] && D[k] <= hi[k] ) ) return false;
	return true;
}

void Table::pick( const gmVector3& D, const surface_t* s, std::vector<int>& out ) const {
	out.clear();
	int stack[128], n = 0;
	auto enter = [&]( int i, double from ){
		const Node& q = nodes[i];
		for( int k = 0; k < 3; k++ ) if( !( D[k] >= q.lo[k] && D[k] <= q.hi[k] ) ) return;
		if( q.often >= from || randDouble() * from < q.often ) stack[n++] = i;
	};
	if( !nodes.empty() ) enter( 0, 1.0 );
	while( n ){
		const Node& q = nodes[stack[--n]];
		if( !q.count ){ enter( q.left, q.often );  enter( q.left + 1, q.often );  continue; }
		double a, b;
		for( int i = q.left; i < q.left + q.count; i++ ){
			const Start& w = starts[order[i]];
			if( w.s == s && ( w.often >= q.often || randDouble() * q.often < w.often ) && about( w, D, a, b ) ) out.push_back( order[i] );
		}
	}
}

////////// the chains //////////

// a surface where lamp paths are joined that way: its colour the same at every pixel's footprint
bool Scene::meshJoinable( surface_t* s ){
	material* m = s->getMaterial();
	return !m->isTextureMapped() && !m->usesUVs() && !m->hasProcTexture() && !s->movesWithTime() && !m->isHair()
		&& !( m->isDielectric() && m->getRefractIndex() > 0.0 );
}

// what a chain's last ray meets: a lamp (its front), or a surface; o.more: glass
void Scene::chainEnd( const gmVector3& from, const gmVector3& dir, bool past, double time, Land& o, lampimage::Exit& out ){
	const double inf = std::numeric_limits<double>::infinity(), t0 = past ? gmEPSILON : 0.0;
	ray_t ray;
	ray.set_origin( from );
	ray.set_dir( dir );
	hit_t hit;
	surface_t* s = checkIntersections( ray, t0, inf, hit, time );
	double t = s ? hit.getT() : inf, tl;
	const gmVector3 d = ray.get_dir_norm();
	out.from = from;
	out.d = d;
	out.lamp = nullptr;
	bool front = false;
	if( !tracedLights.empty() ) if( Light* l = nearestLight( from, d, t0, t, tl, front ) ){ out.lamp = front ? l : nullptr;  t = tl;  s = nullptr; }
	if( past ) for( Light* k : lightsInScene )
		if( !k->isTraced() && k->hitBy( from, d, tl ) && tl < t && k->emitsToward( from ) ){ out.lamp = nullptr;  s = nullptr; }
	o.more = s && lampGlass( s );
	out.s = o.more ? s : nullptr;
	out.hit = hit;
	out.p = ray.get_p();
}

// The camera's ray at film point (fx, fy) through the first len surfaces it meets, all glass,
//  reflected at surface i where bit i of `bits` is 1, and on to the next surface, with
//  tracePath's own rules (path.cc: what is in the way, the normals, Snell, Fresnel, Beer).
//  False: it does not go that way, or not to such a surface.
// With `out` (lamp_image.h): only as far as it comes out of the last of them, wherever it goes
//  then; o.more: into glass. o0, out0: what that gave for fewer surfaces of the chain, to go on from
bool Scene::meshChain( double fx, double fy, uint32_t bits, int len, double time, Land& o, lampimage::Exit* out, const Land* o0, const lampimage::Exit* out0 ){
	const double inf = std::numeric_limits<double>::infinity();
	const LampCam& c = lamp.cam;
	const gmVector3 fu = toG( c.U ) * c.ru, fv = toG( c.Vv ) * c.rv;
	gmVector3 d = toG( c.U ) * ( c.llu + fx * c.ru ) + toG( c.Vv ) * ( c.llv + fy * c.rv ) + toG( c.W ) * c.wr;
	const double l = d.length();
	d = d / l;
	gmVector3 dd[2] = { ( fu - d * dot( d, fu ) ) / l, ( fv - d * dot( d, fv ) ) / l };
	gmVector3 from = toG( c.eye ), df[2];
	o.fx = fx;  o.fy = fy;
	o.T = gmVector3( 1.0, 1.0, 1.0 );
	o.keep = 1.0;
	o.chain = meshjoin::Chain();
	o.more = false;
	double scale = 1.0;			// glass_split.h: a weak branch goes on at the floor
	int first = 0;
	if( out0 ){
		first = o0->chain.len;
		o.T = o0->T;  o.keep = o0->keep;  o.chain = o0->chain;
		for( int i = 0; i < first; i++ ) o.via[i] = o0->via[i];
		scale = out0->scale;  from = out0->from;  d = out0->d;
		for( int a = 0; a < 2; a++ ){ df[a] = out0->df[a];  dd[a] = out0->dd[a]; }
	}
	for( int i = first; ; i++ ){
		if( out && i == len ){ chainEnd( from, d, i > 0, time, o, *out );  out->scale = scale;  for( int a = 0; a < 2; a++ ){ out->df[a] = df[a];  out->dd[a] = dd[a]; }  o.chain.bits = bits;  o.chain.len = len;  return true; }
		hit_t hit;
		surface_t* s;
		gmVector3 p;
		if( out0 && i == first ){		// chainEnd() has been there, with nothing in the way
			if( !( s = out0->s ) ) return false;
			hit = out0->hit;
			p = out0->p;
		}
		else{
			ray_t ray;
			ray.set_origin( from );
			ray.set_dir( d );
			const double t0 = i ? gmEPSILON : 0.0;
			s = checkIntersections( ray, t0, inf, hit, time );
			if( !s ) return false;
			d = ray.get_dir_norm();
			const double t = hit.getT();
			double tl;
			bool front;
			if( !tracedLights.empty() && nearestLight( from, d, t0, t, tl, front ) ) return false;
			if( i ) for( Light* k : lightsInScene )
				if( !k->isTraced() && k->hitBy( from, d, tl ) && tl < t && k->emitsToward( from ) ) return false;
			p = ray.get_p();
		}
		const double t = hit.getT();
		gmVector3 n = hit.getNormal();
		n.normalize();
		gmVector3 face;
		if( !lampFace( s, hit, n, face ) ) return false;
		const double cf = dot( d, face );
		if( !( fabs( cf ) > 1e-9 ) ) return false;
		gmVector3 dp[2];
		for( int a = 0; a < 2; a++ ){
			dp[a] = df[a] + dd[a] * t;
			dp[a] = dp[a] - d * ( dot( dp[a], face ) / cf );
		}
		const bool glass = lampGlass( s );
		if( i == len ){
			o.more = glass;
			if( glass || !meshJoinable( s ) ) return false;
			const gmVector3 x = cross( dp[0], dp[1] );
			o.s = s;
			o.p = p;
			o.dp[0] = dp[0];  o.dp[1] = dp[1];
			o.back = -d;
			o.area = x.length();
			o.chain.bits = bits;
			o.chain.len = len;
			return o.area > 0.0;
		}
		if( !glass ) return false;

		// how the normal turns as p moves: interpolated over a face (plane::intersect), a sphere's, or not at all
		gmVector3 dn[2];
		if( hit.getSphereRadius() > 0.0 ){
			const double k = ( dot( p - hit.getSphereCenter(), n ) > 0.0 ? 1.0 : -1.0 ) / hit.getSphereRadius();
			dn[0] = dp[0] * k;  dn[1] = dp[1] * k;
		}
		else if( hit.getFace() && hit.getFace()->getCornerNormals() ){
			const plane* f = hit.getFace();
			const gmVector3* N = f->getCornerNormals();
			const gmVector3 q0 = f->corner( 0 ), e1 = f->corner( 1 ) - q0, e2 = f->corner( 2 ) - q0;
			const double d11 = dot( e1, e1 ), d12 = dot( e1, e2 ), d22 = dot( e2, e2 ), den = d11 * d22 - d12 * d12;
			if( !( fabs( den ) > 1e-300 ) ) return false;
			auto turn = [&]( const gmVector3& e, double& w1, double& w2 ){
				const double p1 = dot( e, e1 ), p2 = dot( e, e2 );
				w1 = ( d22 * p1 - d12 * p2 ) / den;
				w2 = ( d11 * p2 - d12 * p1 ) / den;
			};
			double w1, w2;
			turn( p - q0, w1, w2 );
			gmVector3 sn = N[0] * ( 1.0 - w1 - w2 ) + N[1] * w1 + N[2] * w2;
			const double k = sn.length();
			if( !( k > 1e-12 ) ) return false;
			sn = sn / k;
			const double side = ( dot( sn, n ) < 0.0 ? -1.0 : 1.0 ) / k;
			for( int a = 0; a < 2; a++ ){
				turn( dp[a], w1, w2 );
				const gmVector3 e = ( N[1] - N[0] ) * w1 + ( N[2] - N[0] ) * w2;
				dn[a] = ( e - sn * dot( sn, e ) ) * side;
			}
		}
		else if( strcmp( s->name(), "polygon" ) ) return false;		// curved, and its curvature is not known here

		material* m = s->getMaterial();
		const bool entering = dot( d, n ) < 0.0;
		if( !entering ){
			const gmVector3 e = m->getRefractExtinction();
			o.T = mul( o.T, gmVector3( exp( -e[0] * t ), exp( -e[1] * t ), exp( -e[2] * t ) ) );
		}
		const double ior = m->getRefractIndex(), eta = entering ? 1.0 / ior : ior, sgn = entering ? 1.0 : -1.0;
		const gmVector3 nn = n * sgn;
		const double ci = std::min( 1.0, -dot( d, nn ) ), s2 = eta * eta * std::max( 0.0, 1.0 - ci * ci );
		double F = 1.0, ct = 0.0;
		if( s2 < 1.0 ){
			ct = sqrt( 1.0 - s2 );
			const double rs = ( eta * ci - ct ) / ( eta * ci + ct ), rp = ( ci - eta * ct ) / ( ci + eta * ct );
			F = 0.5 * ( rs * rs + rp * rp );
		}
		const bool reflected = bits >> i & 1;
		const double share = reflected ? F : 1.0 - F;
		if( !( share > 0.0 ) || ( !reflected && !( ct > 0.0 ) ) ) return false;
		o.T = o.T * share;
		if( settings.glassSplit ){
			const double k = std::min( 1.0, scale * max3( o.T ) / 0.01 );
			if( !( k > 0.0 ) ) return false;
			o.keep *= k;
			scale /= k;
		}
		else o.keep *= share;
		o.chain.key = meshjoin::nextKey( o.chain.key, s, reflected );
		o.via[i] = s;
		gmVector3 wi, dw[2];
		for( int a = 0; a < 2; a++ ){
			const gmVector3 da = dn[a] * sgn;
			const double dc = -( dot( dd[a], nn ) + dot( d, da ) );
			if( reflected ) dw[a] = dd[a] + ( nn * dc + da * ci ) * 2.0;
			else dw[a] = dd[a] * eta + nn * ( eta * dc - eta * eta * ci * dc / ct ) + da * ( eta * ci - ct );
		}
		wi = reflected ? d + nn * ( 2.0 * ci ) : d * eta + nn * ( eta * ci - ct );
		const double k = wi.length();
		if( !( k > gmEPSILON ) ) return false;
		d = wi / k;
		from = p;
		for( int a = 0; a < 2; a++ ){
			dd[a] = ( dw[a] - d * dot( d, dw[a] ) ) / k;
			df[a] = dp[a];
		}
	}
}

////////// the lookup //////////

meshjoin::Counts meshjoin::counts;
using meshjoin::counts;

// from start w to the chain that lands on D, a point of surface s: a function of w, D, s and the
//  time alone. False: none found in w's cell
bool Scene::meshSolve( const Start& w, const gmVector3& D, surface_t* s, double time, Land& o ){
	const double cell = meshJoin.cell, mx = w.fx + w.off[0], my = w.fy + w.off[1];		// its cell's middle
	double gx = w.fx, gy = w.fy, sx, sy, err = ( D - w.p ).length();
	if( w.s != s || !meshJoin.about( w, D, sx, sy ) ) return false;
	bool ok = false;
	int traced = 0;
	while( traced < 12 ){
		const double x = gx + sx, y = gy + sy;
		if( !( fabs( x - mx ) <= 3.0 * cell && fabs( y - my ) <= 3.0 * cell ) ) break;
		double e = 0.0, a = 0.0, b = 0.0;
		traced++;
		const bool on = meshChain( x, y, w.chain.bits, w.chain.len, time, o ) && o.s == s && o.chain.key == w.chain.key
			&& inPlane( o.dp[0], o.dp[1], D - o.p, a, b );
		if( on ) e = ( D - o.p ).length();
		if( on && fabs( a ) < meshjoin::SOLVED && fabs( b ) < meshjoin::SOLVED ){
			ok = e < meshjoin::OFF * ( 1.0 + D.length() ) && fabs( x - mx ) <= 0.5 * cell && fabs( y - my ) <= 0.5 * cell;
			break;
		}
		if( !on || !( e < err ) ){		// too far: half of it
			sx *= 0.5;  sy *= 0.5;
			continue;
		}
		gx = x;  gy = y;  sx = a;  sy = b;  err = e;
	}
	counts.tried.fetch_add( 1, std::memory_order_relaxed );
	counts.traced.fetch_add( traced, std::memory_order_relaxed );
	return ok;
}

// for ratio()'s `seen` (lamp.h): the density at D of the camera's paths that come by chain f, which
//  a lamp path looks for `often` of the time
static double farDensity( const Land& f, double often ){ return f.keep / ( f.area * often ); }

// is what start number i found at D its own: does no start before it in its cell find it too?
//  (without mesh_join_fill a cell has one start a chain)
bool Scene::meshOwns( int i, const gmVector3& D, surface_t* s, double time, const Land& f ){
	if( !settings.meshJoinFill ) return true;
	const Start& w = meshJoin.starts[i];
	const size_t at = (size_t)floor( ( w.fy + w.off[1] ) / meshJoin.cell ) * meshJoin.nx + (size_t)floor( ( w.fx + w.off[0] ) / meshJoin.cell );
	Land g;
	for( int k = meshJoin.first[at]; k < i; k++ ){
		const Start& q = meshJoin.starts[k];
		if( q.chain.key == w.chain.key && q.chain.len == w.chain.len && meshSolve( q, D, s, time, g )
			&& fabs( g.fx - f.fx ) < meshjoin::SAME && fabs( g.fy - f.fy ) < meshjoin::SAME ) return false;
	}
	return true;
}

// a lamp path's vertex D on s: each chain found from there to the camera, given to add() with its
//  chance and that density
void Scene::meshFind( const gmVector3& D, surface_t* s, double time, const std::function<void( const Land&, double, double )>& add ){
	static thread_local std::vector<int> near;
	meshJoin.pick( D, s, near );
	uint64_t answers = 0;
	Land f;
	for( int i : near ){
		const Start& w = meshJoin.starts[i];
		if( !meshSolve( w, D, s, time, f ) || !meshOwns( i, D, s, time, f ) ) continue;
		answers++;
		add( f, w.often, farDensity( f, w.often ) );
	}
	counts.lookups.fetch_add( 1, std::memory_order_relaxed );
	counts.answers.fetch_add( answers, std::memory_order_relaxed );
}

// the same density for the camera path along camDir whose chain (key, len) met D on s; 0: a lamp
//  path does not find it, and the camera keeps its light
double Scene::meshSeen( const gmVector3& D, surface_t* s, const gmVector3& camDir, uint64_t key, int len, double time ){
	const LampCam& c = lamp.cam;
	const mrt::mnee::D3 v = mrt::mnee::d3( camDir[0], camDir[1], camDir[2] );
	const double t = c.wr / dot( v, c.W );
	if( !( t > 0.0 ) ) return 0.0;
	const double fx = ( dot( v, c.U ) * t - c.llu ) / c.ru, fy = ( dot( v, c.Vv ) * t - c.llv ) / c.rv;
	counts.asked.fetch_add( 1, std::memory_order_relaxed );
	const int i = (int)floor( fx / meshJoin.cell ), j = (int)floor( fy / meshJoin.cell );
	if( i < 0 || j < 0 || i >= meshJoin.nx || j >= meshJoin.ny ) return 0.0;
	const size_t at = (size_t)j * meshJoin.nx + i;
	Land f;
	bool any = false, solved = false;
	for( int k = meshJoin.first[at]; k < meshJoin.first[at + 1]; k++ ){
		const Start& w = meshJoin.starts[k];
		if( w.chain.key != key || w.chain.len != len ) continue;
		any = true;
		if( !meshSolve( w, D, s, time, f ) ) continue;
		solved = true;
		if( !( fabs( f.fx - fx ) < meshjoin::SAME && fabs( f.fy - fy ) < meshjoin::SAME ) ) continue;
		counts.shared.fetch_add( 1, std::memory_order_relaxed );
		return farDensity( f, w.often );
	}
	if( !any ) counts.noStart.fetch_add( 1, std::memory_order_relaxed );
	else if( !solved ) counts.unsolved.fetch_add( 1, std::memory_order_relaxed );
	return 0.0;
}

void Scene::meshJoinReport( void ){
	if( !meshJoin.on ) return;
	const double n = std::max<uint64_t>( 1, counts.lookups );
	cerr << "mesh join: " << counts.lookups << " lookups, each " << counts.tried / n << " starts tried with "
		<< counts.traced / n << " chains traced, " << counts.answers / n << " answers; the camera's paths asked for " << counts.asked
		<< " of their own and " << 100.0 * counts.shared / std::max<uint64_t>( 1, counts.asked ) << "% were found ("
		<< counts.noStart << " had no start, " << counts.unsolved << " no answer)" << endl;
	cerr << "mesh join: the shared light, unweighted: by the camera's paths " << counts.byCamera << ", by the lamp's " << counts.byLamp / lamp.pixels() << endl;
}

////////// the grid //////////

// every chain from film point (fx, fy), both ways at every surface, depth first. False: the camera's
//  ray there meets no glass. plain: the surface a pixel covers there where nothing is in the way
bool Scene::meshStarts( double fx, double fy, std::vector<Start>& out, double* plain ){
	struct Try { uint32_t bits; int len; };
	Try todo[2 * meshjoin::FILL_LEN + 4];
	int n = 0;
	bool glass = false;
	todo[n++] = { 0u, 0 };
	while( n ){
		const Try q = todo[--n];
		Land o;
		if( meshChain( fx, fy, q.bits, q.len, 0.5, o ) ){
			if( !q.len ){ if( plain ) *plain = o.area; }
			else if( max3( o.T ) >= meshjoin::WEAKEST && !lamp.ballTakes( o.via, q.len ) )
				out.push_back( { o.p, { o.dp[0], o.dp[1] }, fx, fy, { 0.0, 0.0 }, max3( o.T ) / o.area, o.chain, o.s } );
			continue;
		}
		// it went as asked, and met more glass? (o.T: the light up to where it stopped)
		if( o.more ) glass = true;
		if( !o.more || q.len >= meshJoin.maxLen || max3( o.T ) < meshjoin::WEAKEST ) continue;
		todo[n++] = { q.bits, q.len + 1 };
		todo[n++] = { q.bits | 1u << q.len, q.len + 1 };
	}
	return glass;
}

// mesh_join_fill: more starts for cell (i, j), until the test points about every start that was
//  missing are found. The points are fixed: the middles of the cell's quarters, of theirs, and so on.
//  one: buildMeshJoin's. The cell's starts are kept with the most often wanted first, as that one
//  owns a path that several find
void Scene::fillCell( int i, int j, double one, std::vector<Start>& all ){
	const double cell = meshJoin.cell, mx = ( i + 0.5 ) * cell, my = ( j + 0.5 ) * cell;
	auto before = []( const Start& a, const Start& b ){ return a.often > b.often; };
	std::stable_sort( all.begin(), all.end(), before );
	std::vector<Start> here;
	// does a start of the cell find q's own path, asked for q's landing point? Its number, or -1
	auto ownerOf = [&]( const Start& q ){
		Land f;
		for( size_t k = 0; k < all.size(); k++ )
			if( all[k].chain.key == q.chain.key && all[k].chain.len == q.chain.len && meshSolve( all[k], q.p, q.s, 0.5, f )
				&& fabs( f.fx - q.fx ) < meshjoin::SAME && fabs( f.fy - q.fy ) < meshjoin::SAME ) return (int)k;
		return -1;
	};
	bool glass = !all.empty();
	for( int c = 0; c < 4 && !glass; c++ ) glass = meshStarts( mx + ( c & 1 ? 0.25 : -0.25 ) * cell, my + ( c & 2 ? 0.25 : -0.25 ) * cell, here );
	if( !glass ) return;
	struct Piece { double x, y, h; int level; };		// its middle, half its side
	std::vector<Piece> todo( 1, { mx, my, 0.5 * cell, 0 } );
	while( !todo.empty() ){
		const Piece q = todo.back();
		todo.pop_back();
		for( int c = 0; c < 4; c++ ){
			const Piece k = { q.x + ( c & 1 ? 0.5 : -0.5 ) * q.h, q.y + ( c & 2 ? 0.5 : -0.5 ) * q.h, 0.5 * q.h, q.level + 1 };
			here.clear();
			meshStarts( k.x, k.y, here );
			bool missed = false;
			for( Start& w : here ){
				w.often = std::min( 1.0, w.often * one );
				w.off[0] = mx - w.fx;
				w.off[1] = my - w.fy;
				const int o = ownerOf( w );
				if( o >= 0 && all[o].often >= meshjoin::FILL_OFTEN * w.often ) continue;
				all.insert( std::upper_bound( all.begin(), all.end(), w, before ), w );
				missed = true;
			}
			if( k.level < ( missed ? (int)meshjoin::FILL_DEEP : (int)meshjoin::FILL_EVEN ) ) todo.push_back( k );
		}
	}
}

bool Scene::ownAccel( void ){
	if( accel ) return false;
	accel = makeAccel( defaultAccelName(), *getSurfaceList() );
	return true;
}
void Scene::dropAccel( void ){ delete accel;  accel = NULL; }

void Scene::buildMeshJoin( int threads ){
	meshJoin = Table();
	if( settings.meshJoinFill ) meshJoin.maxLen = meshjoin::FILL_LEN;
	if( !settings.meshJoin || !lamp.on || lamp.targets.empty() ) return;
	const auto t0 = std::chrono::steady_clock::now();
	// with --gpu no picture is traced here, so there is no tree yet: one for the grid alone
	struct Own {
		Accel*& a;
		bool made;
		~Own(){ if( made ){ delete a;  a = NULL; } }
	} own = { accel, !accel };
	if( own.made ) accel = makeAccel( defaultAccelName(), *getSurfaceList() );
	const LampCam& c = lamp.cam;
	const double cell = meshJoin.cell = std::max( c.w, c.h ) / (double)meshjoin::GRID;
	const int nx = meshJoin.nx = (int)ceil( c.w / cell - 1e-9 ), ny = meshJoin.ny = (int)ceil( c.h / cell - 1e-9 );
	std::vector<std::vector<Start> > at( (size_t)nx * ny );
	std::vector<double> plain;		// surface a pixel covers where nothing is in the way
	for( int j = 0; j < ny; j++ ) for( int i = 0; i < nx; i++ ){
		const double fx = ( i + 0.5 ) * cell, fy = ( j + 0.5 ) * cell;
		double area = 0.0;
		meshStarts( fx, fy, at[(size_t)j * nx + i], &area );
		if( area > 0.0 ) plain.push_back( area );
	}
	// A pixel gets a chain's light from as many lamp vertices as lie on the surface it covers. With
	//  the chance (surface a plain pixel covers) x (light let through) / (surface covered here) that
	//  is as many as a plain pixel gets, fewer for a weak chain. 1 / the chance goes into the light
	double one = 1.0;
	if( !plain.empty() ){
		std::nth_element( plain.begin(), plain.begin() + plain.size() / 2, plain.end() );
		one = plain[plain.size() / 2];
	}
	one *= settings.meshJoinOften;
	size_t cells = 0;
	std::vector<std::vector<Start> > full( (size_t)nx * ny );
	auto cellStarts = [&]( int i, int j ){
		std::vector<Start>& all = full[(size_t)j * nx + i];
		all = at[(size_t)j * nx + i];
		// the chains of the cells around that its own middle does not take, the nearest's first
		static const int by[8][2] = { { -1, 0 }, { 1, 0 }, { 0, -1 }, { 0, 1 }, { -1, -1 }, { 1, -1 }, { -1, 1 }, { 1, 1 } };
		for( const int* b : by ){
			const int x = i + b[0], y = j + b[1];
			if( x < 0 || y < 0 || x >= nx || y >= ny ) continue;
			for( const Start& w : at[(size_t)y * nx + x] ){
				bool have = false;
				for( const Start& a : all ) if( a.chain.key == w.chain.key && a.chain.len == w.chain.len ) have = true;
				if( have ) continue;
				all.push_back( w );
				all.back().off[0] = -b[0] * cell;
				all.back().off[1] = -b[1] * cell;
			}
		}
		for( Start& w : all ) w.often = std::min( 1.0, w.often * one );
		if( settings.meshJoinFill ) fillCell( i, j, one, all );
	};
	{
		std::atomic<int> row{ 0 };
		auto work = [&](){ for( int j; ( j = row++ ) < ny; ) for( int i = 0; i < nx; i++ ) cellStarts( i, j ); };
		std::vector<std::thread> th;
		if( settings.meshJoinFill ) for( int t = 1; t < threads; t++ ) th.emplace_back( work );
		work();
		for( std::thread& t : th ) t.join();
	}
	meshJoin.first.push_back( 0 );
	for( std::vector<Start>& all : full ){
		meshJoin.starts.insert( meshJoin.starts.end(), all.begin(), all.end() );
		meshJoin.first.push_back( (int)meshJoin.starts.size() );
		if( !all.empty() ) cells++;
		std::vector<Start>().swap( all );
	}
	for( const Start& w : meshJoin.starts ){		// each chain's surfaces
		std::vector<surface_t*>& via = meshJoin.via[w.chain.key];
		Land o;
		if( via.empty() && meshChain( w.fx, w.fy, w.chain.bits, w.chain.len, 0.5, o ) ) via.assign( o.via, o.via + w.chain.len );
	}
	counts.tried = 0;  counts.traced = 0;		// (the tests')
	if( meshJoin.starts.empty() ) return;
	meshJoin.build();
	meshJoin.on = true;
	cerr << "mesh join: " << meshJoin.starts.size() << " starts in " << cells << " of " << (size_t)nx * ny << " grid cells, " << std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;
}
