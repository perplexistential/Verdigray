// lamp_learn.cc: the table of lamp_learn.h (mrt-203)
#include "lamp_learn.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

using namespace std;

namespace learn {

bool near = false;
thread_local Part* here = nullptr;
thread_local uint32_t path = 0;
thread_local double weight = 0.0;
vector<Start> starts;
thread_local uint64_t rays = 0;
double perPath = 1.0;

namespace {
enum { BINS = 32, DEEPEST = 48 };
const double WALK = 3e-4;		// the time that one more ball adds to the picture's, of it (every weight walks through the tree; MEASURED: 1140 balls, a copper ball under a sky and a sun, +32 %)
const double LEAST = 1e-6;		// the least radius, of the scene's

struct Point { float at[3];  double g;  uint32_t item; };		// g: what it adds to its ball's mean square
struct Box {
	double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 }, g = 0.0;
	size_t n = 0;
	void add( const Point& p ){ for( int k = 0; k < 3; k++ ){ lo[k] = min( lo[k], (double)p.at[k] );  hi[k] = max( hi[k], (double)p.at[k] ); }  g += p.g;  n++; }
	void add( const Box& b ){ for( int k = 0; k < 3; k++ ){ lo[k] = min( lo[k], b.lo[k] );  hi[k] = max( hi[k], b.hi[k] ); }  g += b.g;  n += b.n; }
	double half( void ) const { double s = 0.0;  for( int k = 0; k < 3; k++ ) s += ( hi[k] - lo[k] ) * ( hi[k] - lo[k] );  return 0.5 * sqrt( s ); }
	double wider( void ) const { return 1.0 + 1.0 / sqrt( (double)n ); }
	double cost( double least ) const { return n ? max( least, half() * wider() ) * sqrt( g ) : 0.0; }		// its paths, but for a factor
};

// the balls about points. out: the leaves only, in p what cost() says
struct Cuts {
	vector<Point>& p;
	double least;
	// what the points [from, to) cost in one ball of that radius: each half of them ( `item` even, odd ) with the paths that the other half would give it. Sets their g for the choice of a cut
	function<double( size_t, size_t, double )> cost;
	struct Node { LampAim ball;  size_t from, to;  double cost, best;  int one = -1, two = -1; };		// and its points, and its halves
	vector<Node> nodes, leaves;
	// All the way down first, then from below ( leave() ) each cut is taken back that costs more than the one ball: halving an even patch never pays by itself (two balls about
	//  its halves cost 1.12 of one about it), but the bright spot in it is found only by going on. A cut that only follows chance costs the other half more. Returns its place in `nodes`
	int grow( size_t from, size_t to, int depth ){
		Box about;
		for( size_t i = from; i < to; i++ ) about.add( p[i] );
		const mrt::mnee::D3 c = mrt::mnee::d3( 0.5 * ( about.lo[0] + about.hi[0] ), 0.5 * ( about.lo[1] + about.hi[1] ), 0.5 * ( about.lo[2] + about.hi[2] ) );
		double r = 0.0;
		for( size_t i = from; i < to; i++ ){ const double x = p[i].at[0] - c.x, y = p[i].at[1] - c.y, z = p[i].at[2] - c.z;  r = max( r, x * x + y * y + z * z ); }
		r = max( least, sqrt( r ) * about.wider() );
		const int me = (int)nodes.size();
		const double one = cost( from, to, r );
		nodes.push_back( { { c, r, 0.0, 0 }, from, to, one, one } );
		if( about.n < 2 * FEWEST || depth >= DEEPEST ) return me;
		int axis = -1, at = 0;
		double best = 1e300;
		for( int k = 0; k < 3; k++ ){
			const double w = about.hi[k] - about.lo[k];
			if( !( w > 0.0 ) ) continue;
			Box bin[BINS], right[BINS];
			for( size_t i = from; i < to; i++ ) bin[min( BINS - 1, (int)( ( p[i].at[k] - about.lo[k] ) / w * BINS ) )].add( p[i] );
			right[BINS - 1] = bin[BINS - 1];
			for( int b = BINS - 2; b > 0; b-- ){ right[b] = right[b + 1];  if( bin[b].n ) right[b].add( bin[b] ); }
			Box left;
			for( int b = 1; b < BINS; b++ ){
				if( bin[b - 1].n ) left.add( bin[b - 1] );
				if( left.n < FEWEST || right[b].n < FEWEST ) continue;
				const double c = left.cost( least ) + right[b].cost( least );
				if( c < best ){ best = c;  axis = k;  at = b; }
			}
		}
		if( axis < 0 ) return me;
		const double w = about.hi[axis] - about.lo[axis], lo = about.lo[axis];
		const size_t mid = (size_t)( stable_partition( p.begin() + from, p.begin() + to, [&]( const Point& q ){
			return min( BINS - 1, (int)( ( q.at[axis] - lo ) / w * BINS ) ) < at; } ) - p.begin() );
		const int half = grow( from, mid, depth + 1 ), two = grow( mid, to, depth + 1 );
		Node& m = nodes[me];
		m.one = half;  m.two = two;
		m.best = min( m.cost, nodes[half].best + nodes[two].best );
		return me;
	}
	// what is left of the cuts where each has to bring `pays`
	double leave( int me, double pays ){
		const Node m = nodes[me];
		if( m.one >= 0 && m.best < m.cost ){
			const size_t before = leaves.size();
			const double both = leave( m.one, pays ) + leave( m.two, pays ) + pays;
			if( both < m.cost ) return both;
			leaves.resize( before );
		}
		leaves.push_back( m );
		return m.cost;
	}
	void cut( double walk ){
		grow( 0, p.size(), 0 );
		leave( 0, walk * nodes[0].best );
	}
};

// Cuts' cost where a place's paths are alone there, but for a factor: the least of S / d + pi r^2 d is at d = sqrt( S / pi ) / r, S the sum of g
double alone( const vector<Point>& p, size_t from, size_t to, double r ){
	double s[2] = { 0.0, 0.0 };
	for( size_t k = from; k < to; k++ ) s[p[k].item & 1] += p[k].g;
	if( !( s[0] > 0.0 && s[1] > 0.0 ) ) return s[0] + s[1] > 0.0 ? 1e200 : 0.0;
	return r * ( s[1] / sqrt( s[0] ) + s[0] / sqrt( s[1] ) + sqrt( s[0] ) + sqrt( s[1] ) );
}
// one tree of the balls [from, to), halved where the two halves' discs x their balls are the least; each node's ball no larger than it must be
void plant( vector<LampAim>& t, vector<LampAim>& b, size_t from, size_t to ){
	const size_t n = to - from, me = t.size();
	if( n == 1 ){ t.push_back( b[from] );  t.back().skip = (int)me + 1;  return; }
	struct Wide {
		double lo[3] = { 1e300, 1e300, 1e300 }, hi[3] = { -1e300, -1e300, -1e300 };
		void add( const LampAim& a ){ const double c[3] = { a.c.x, a.c.y, a.c.z };  for( int k = 0; k < 3; k++ ){ lo[k] = min( lo[k], c[k] - a.r );  hi[k] = max( hi[k], c[k] + a.r ); } }
		double disc( void ) const { double s = 0.0;  for( int k = 0; k < 3; k++ ) s += ( hi[k] - lo[k] ) * ( hi[k] - lo[k] );  return s; }
	};
	auto by = [&]( int k ){ sort( b.begin() + from, b.begin() + to, [k]( const LampAim& x, const LampAim& y ){
		const double a[4] = { x.c.x, x.c.y, x.c.z, x.r }, c[4] = { y.c.x, y.c.y, y.c.z, y.r };
		for( int i = 0; i < 4; i++ ) if( a[( k + i ) % 4] != c[( k + i ) % 4] ) return a[( k + i ) % 4] < c[( k + i ) % 4];
		return x.p < y.p; } ); };
	int axis = 0;
	size_t mid = from + n / 2;
	double best = 1e300;
	vector<double> right( n );
	for( int k = 0; k < 4; k++ ){		// (and by size: a wide one beside small ones)
		by( k );
		Wide l, r;
		for( size_t i = n - 1; i > 0; i-- ){ r.add( b[from + i] );  right[i] = r.disc() * (double)( n - i ); }
		for( size_t i = 1; i < n; i++ ){ l.add( b[from + i - 1] );  const double c = l.disc() * (double)i + right[i];  if( c < best ){ best = c;  axis = k;  mid = from + i; } }
	}
	by( axis );
	Wide all;
	double p = 0.0, r = 0.0;
	for( size_t i = from; i < to; i++ ){ all.add( b[i] );  p += b[i].p; }
	const mrt::mnee::D3 c = mrt::mnee::d3( 0.5 * ( all.lo[0] + all.hi[0] ), 0.5 * ( all.lo[1] + all.hi[1] ), 0.5 * ( all.lo[2] + all.hi[2] ) );
	for( size_t i = from; i < to; i++ ){ const mrt::mnee::D3 a = b[i].c - c;  r = max( r, sqrt( dot( a, a ) ) + b[i].r ); }
	t.push_back( LampAim{ c, r * ( 1.0 + 1e-9 ), p, 0 } );
	plant( t, b, from, mid );
	plant( t, b, mid, to );
	t[me].skip = (int)t.size();
}
// balls, whose chances add up to some share of the paths, as they are read
void put( LampAims& a, vector<LampAim>& balls ){
	a.tree.clear();
	a.share = 0.0;
	for( const LampAim& b : balls ) a.share += b.p;
	if( balls.empty() ) return;
	for( LampAim& b : balls ) b.p /= a.share;
	plant( a.tree, balls, 0, balls.size() );
	for( int i = (int)a.tree.size() - 1; i >= 0; i-- ) if( a.tree[i].skip != i + 1 ) a.tree[i].p = a.tree[i + 1].p + a.tree[a.tree[i + 1].skip].p;
}
// ... fewer of them: one ball about a whole branch where that costs less. A ball costs its walk, by every weight; one about many at most all of their paths besides.
//  From below, so that a strong small ball keeps its place among many weak ones
void thin( LampAims& a ){
	const vector<LampAim>& t = a.tree;
	vector<double> cost( t.size() );
	vector<char> one( t.size(), 1 );
	for( int i = (int)t.size() - 1; i >= 0; i-- ){
		cost[i] = WALK;
		if( t[i].skip == i + 1 ) continue;
		const double whole = WALK + t[i].p * a.share, halves = cost[i + 1] + cost[t[i + 1].skip];
		one[i] = whole < halves;
		cost[i] = min( whole, halves );
	}
	vector<LampAim> balls;
	for( int i = 0; i < (int)t.size(); ){
		if( !one[i] ){ i++;  continue; }
		balls.push_back( { t[i].c, t[i].r, t[i].p * a.share, 0 } );
		i = t[i].skip;
	}
	put( a, balls );
}
void mix( vector<LampAim>& to, vector<LampAim> balls, double share ){
	double sum = 0.0;
	for( const LampAim& b : balls ) sum += b.p;
	for( LampAim& b : balls ){ b.p *= share / sum;  if( b.p > 0.0 ) to.push_back( b ); }
}
}

void Worth::add( const vector<Part>& parts, size_t size, const vector<float>& bright ){
	auto value = [&]( double v, uint32_t pixel ) -> double { return pixel < bright.size() && bright[pixel] > 0.0f ? v / bright[pixel] : 0.0; };
	struct Of { double v2 = 0.0, w = 0.0; };
	vector<Of> of( starts.size() );		// (a lamp path's finds are one, as in Learner::add)
	for( const Part& p : parts ){
		for( const Hit& h : p.hits ) if( h.path < of.size() ){
			const double v = value( h.v, h.pixel );
			of[h.path].v2 += v * v;  of[h.path].w += v * v * h.w;
		}
		for( const Own& o : p.own ) if( const double v = value( o.v, o.pixel ); v > 0.0 ) finds.push_back( { (float)( v * v * o.count ), o.w } );
		for( const Shade& h : p.shades ) if( const double v = value( 1.0, (uint32_t)h.pixel ); v > 0.0 ){
			Shades& s = shades[h.samples];
			s.n++;  s.v2 += h.v2 * v * v;
		}
	}
	for( const Of& o : of ) if( o.v2 > 0.0 ) finds.push_back( { (float)o.v2, (float)( o.w / o.v2 ) } );
	samples += (double)size;
}
double Worth::noise( double more, int k ) const {
	double will = 0.0;
	for( const Find& f : finds ) will += f.v2 / max( 1e-9, 1.0 - f.w + f.w * more );
	if( k > 0 ) for( const auto& [ R, of ] : shades ) if( k < R ) will += of.v2 * ( 1.0 / k - 1.0 / R );
	return will;
}
double Worth::shadowRays( int k ) const {
	double n = 0.0;
	for( const auto& [ R, of ] : shades ) n += of.n * ( k > 0 ? min( k, R ) : R );
	return samples > 0.0 ? n / samples : 0.0;
}
Worth::Best Worth::best( int most, int was, double eyeRays, double lampRays ) const {
	const int all = shades.empty() ? 1 : shades.rbegin()->first;
	vector<int> ks = { 0 };		// (0 first: all)
	for( int k = 1; k < all; k += max( 1, k / 4 ) ) ks.push_back( k );
	const double eye = eyeRays - shadowRays( 2 );
	auto time = [&]( int n, int k ){ return EYE_RAY * eye + SHADOW_RAY * shadowRays( k ) + ( k > 0 ? CHOICE * shadowRays( 0 ) : 0.0 ) + n * lampRays; };
	struct Of { int n, k;  double noise, cost; };
	vector<Of> of;
	double least = numeric_limits<double>::infinity();
	const double shade = noise( 1.0, 0 );
	vector<double> add;
	for( int k : ks ) add.push_back( noise( 1.0, k ) - shade );
	for( int n = most; n > 0; n-- ){
		const double lamp = noise( (double)n / was, 0 );
		for( size_t i = 0; i < ks.size(); i++ ){
			of.push_back( { n, ks[i], lamp + add[i], ( lamp + add[i] ) * time( n, ks[i] ) } );
			least = min( least, of.back().cost );
		}
	}
	// of all that are nearly the best the one with the least noise
	const Of* it = &of[0];
	if( least > 0.0 ){
		it = nullptr;
		for( const Of& o : of ) if( o.cost <= ( 1.0 + NEARLY ) * least && ( !it || o.noise < it->noise ) ) it = &o;
	}
	return { it->n, it->k, of[0].noise > 0.0 ? it->noise / of[0].noise : 1.0, time( it->n, it->k ) / time( most, 0 ) };
}

void Learner::add( vector<Part>& parts, const vector<float>& bright ){
	if( !passes++ ) places.clear();		// (the first look)
	struct Of { double v2 = 0.0, w = 0.0; };
	vector<Of> of( starts.size() );		// a lamp path's finds are one, however many pixels they are in: at one place the squares add up
	auto value = [&]( float v, uint32_t pixel ) -> double { return pixel < bright.size() && bright[pixel] > 0.0f ? (double)v / bright[pixel] : 0.0; };
	for( const Part& p : parts ) for( const Hit& h : p.hits ) if( h.path < of.size() ){
		const double v = value( h.v, h.pixel );
		of[h.path].v2 += v * v;  of[h.path].w += v * v * h.w;
	}
	auto take = [&]( const Start& s, double v, double w, double count ){
		if( s.of < 0 || !( v > 0.0 && w > 0.0 && s.pw > 0.0f ) ) return;
		items[s.of].push_back( { s, (float)v, (float)w, (float)count } );
	};
	for( size_t i = 0; i < of.size(); i++ ) if( of[i].v2 > 0.0 ) take( starts[i], sqrt( of[i].v2 ), of[i].w / of[i].v2, 1.0 );
	for( Part& p : parts ){
		for( const Own& o : p.own ) take( o.at, value( o.v, o.pixel ), o.w, o.count );
		places.insert( places.end(), p.seen.begin(), p.seen.end() );
		p = Part();
	}
	if( places.size() > MOST / 4 ){		// (as many of them, evenly)
		const size_t n = MOST / 4;
		for( size_t i = 0; i < n; i++ ) places[i] = places[(size_t)( ( (double)i + 0.5 ) / n * places.size() )];
		places.resize( n );
	}
	// too many: each by the chance of its part of the sum, the strong ones surely, and then it counts for as many (so the sums stay the same in the mean)
	for( vector<Item>& all : items ) if( all.size() > MOST ){
		auto part = []( const Item& i ){ return (double)i.count * i.v * i.v * i.w / i.at.pw; };
		double lo = -200.0, hi = 200.0;
		for( int k = 0; k < 40; k++ ){
			const double m = 0.5 * ( lo + hi ), full = exp2( m );
			double n = 0.0;
			for( const Item& i : all ) n += min( 1.0, part( i ) / full );
			if( n > (double)MOST ) lo = m; else hi = m;
		}
		const double full = exp2( hi );
		uint64_t state = 0x9E3779B97F4A7C15ULL * (uint64_t)passes;
		size_t kept = 0;
		for( Item i : all ){
			state += 0x9E3779B97F4A7C15ULL;		// (splitmix64)
			uint64_t z = ( state ^ state >> 30 ) * 0xBF58476D1CE4E5B9ULL;
			z = ( z ^ z >> 27 ) * 0x94D049BB133111EBULL;
			const double chance = min( 1.0, part( i ) / full );
			if( (double)( ( z ^ z >> 31 ) >> 11 ) * 0x1p-53 >= chance ) continue;
			i.count = (float)( i.count / chance );
			all[kept++] = i;
		}
		all.resize( kept );
	}
}

void Learner::start( const vector<gmVector3>& looked, const vector<LampAim>& things ){
	places.clear();
	for( const gmVector3& q : looked ) places.push_back( { { (float)q[0], (float)q[1], (float)q[2] }, 1.0f } );
	listed = things;
}

// How the paths that are not learned are shared out, by the lists, where the camera's went, and evenly: give as they are without finds. The finds say which of them bring light
//  (a spot's paths to a thing outside its cone bring none): shares by which the least of their variance is left, but each keeps a part of what it had, for what is not found yet
void Learner::share( From of, double* give, const vector<LampAim>& things, const vector<LampAim>& met, double paths, double sceneR, double more ) const {
	const size_t n = items[of].size();
	if( n < FEWEST || !( paths > 0.0 ) ) return;
	LampAims only[3];
	for( int j = 0; j < 2; j++ ){ vector<LampAim> b;  if( give[j] > 0.0 ) mix( b, j ? met : things, 1.0 );  put( only[j], b ); }
	struct Of { double q, a, b[3]; };		// v^2 x how many, 1 - w, and by a share: w x its paths over those that were
	vector<Of> f;
	const size_t step = 1 + n / SOME;
	for( size_t k = 0; k < n; k += step ){
		const Item& i = items[of][k];
		const mrt::mnee::D3 at = mrt::mnee::d3( i.at.at[0], i.at.at[1], i.at.at[2] ), along = mrt::mnee::d3( i.at.along[0], i.at.along[1], i.at.along[2] );
		const double away = i.at.away;
		Of o = { (double)i.count * i.v * i.v, 1.0 - i.w, { 0.0, 0.0, 0.0 } };
		for( int j = 0; j < 3; j++ ) if( give[j] > 0.0 ) o.b[j] = i.w * more / i.at.pw * ( of == NEAR ? only[j].toward( at - along * away, along, i.at.base ) / ( away * away ) : only[j].across( at, along, sceneR ) );
		f.push_back( o );
	}
	double x[3] = { give[0], give[1], give[2] };
	for( int turn = 0; turn < 40; turn++ ){
		double g[3] = { 0.0, 0.0, 0.0 }, sum = 0.0;
		for( const Of& o : f ){
			const double t = max( 1e-9, o.a + x[0] * o.b[0] + x[1] * o.b[1] + x[2] * o.b[2] );
			for( int j = 0; j < 3; j++ ) g[j] += o.q * o.b[j] / ( t * t );
		}
		for( int j = 0; j < 3; j++ ) sum += x[j] = x[j] * sqrt( g[j] );
		if( !( sum > 0.0 ) ) return;
		for( double& s : x ) s /= sum;
	}
	const double sure = (double)n / ( (double)n + 8.0 * FEWEST );
	for( int j = 0; j < 3; j++ ) give[j] = ( 1.0 - sure ) * give[j] + sure * ( KEPT * give[j] + ( 1.0 - KEPT ) * x[j] );
}

vector<LampAim> Learner::used( double sceneR ) const {
	vector<LampAim> things = listed;
	if( places.size() < FEWEST ) return things;
	const double least = LEAST * sceneR;
	const size_t step = 1 + places.size() / LOOKS;
	double was = 0.0, sum = 0.0;
	vector<double> use;
	for( const LampAim& b : things ){
		const double r2 = max( b.r * b.r, least * least );
		double s = 0.0;
		for( size_t i = 0; i < places.size(); i += step ){
			const Seen& q = places[i];
			const double x = q.at[0] - b.c.x, y = q.at[1] - b.c.y, z = q.at[2] - b.c.z;
			s += q.v / max( x * x + y * y + z * z, r2 );
		}
		use.push_back( b.p * sqrt( r2 * s ) );
		was += b.p;  sum += use.back();
	}
	if( !( was > 0.0 && sum > 0.0 ) ) return things;
	for( size_t k = 0; k < things.size(); k++ ) things[k].p = KEPT * things[k].p / was + ( 1.0 - KEPT ) * use[k] / sum;
	return things;
}

vector<LampAim> Learner::meets( double sceneR ) const {
	const double least = LEAST * sceneR;
	vector<LampAim> met;
	if( places.size() >= FEWEST ){
		vector<Point> p;
		for( const Seen& s : places ) p.push_back( { { s.at[0], s.at[1], s.at[2] }, s.v, (uint32_t)p.size() } );
		Cuts cuts{ p, least, [&]( size_t from, size_t to, double r ){ return alone( p, from, to, r ); }, {}, {} };
		cuts.cut( WALK );
		for( const Cuts::Node& l : cuts.leaves ){ double s = 0.0;  for( size_t k = l.from; k < l.to; k++ ) s += p[k].g;  met.push_back( { l.ball.c, l.ball.r, l.ball.r * sqrt( s ), 0 } ); }
	}
	return met;
}

LampAims Learner::settle( From of, double paths, double sceneR, double more ) const {
	LampAims a, fixed;
	a.on = true;
	const double least = LEAST * sceneR;
	// what is not learned, for all of the paths: by the lists, where the camera's paths went, and evenly
	vector<LampAim> balls;
	double give[3] = { listed.empty() ? 0.0 : LISTED, places.size() < FEWEST ? 0.0 : MET, EVEN };
	const double some = 1.0 / ( give[0] + give[1] + give[2] );
	for( double& g : give ) g *= some;
	const vector<LampAim> met = meets( sceneR ), things = used( sceneR );
	share( of, give, things, met, paths, sceneR, more );
	if( !things.empty() ) mix( balls, things, give[0] );
	a.listed = (int)balls.size();
	if( !met.empty() ) mix( balls, met, give[1] );
	a.seen = (int)balls.size() - a.listed;
	for( int k = 0; k < 3; k++ ) a.give[k] = give[k];
	{ vector<LampAim> b = balls;  put( fixed, b ); }
	const size_t n = items[of].size();
	a.learned = n < FEWEST || !( paths > 0.0 ) ? 0.0 : LEARNED * (double)n / ( (double)n + 8.0 * FEWEST );		// (few finds say little)
	if( a.learned > 0.0 ){
		const double want = a.learned * paths;
		struct Find { double q, a, b; };		// v^2 w / rho (x how many it stands for), 1 - w + w fixed / rho, w / rho: rho = paths / more x across()
		vector<Find> I( n );
		vector<Point> p( n );
		for( size_t k = 0; k < n; k++ ){
			const Item& i = items[of][k];
			const double w = i.w, b = w * more / ( paths * i.at.pw );
			const mrt::mnee::D3 at = mrt::mnee::d3( i.at.at[0], i.at.at[1], i.at.at[2] ), along = mrt::mnee::d3( i.at.along[0], i.at.along[1], i.at.along[2] );
			const double away = i.at.away, rest = of == NEAR ? fixed.toward( at - along * away, along, i.at.base ) / ( away * away ) : fixed.across( at, along, sceneR );
			I[k] = { (double)i.count * i.v * i.v * b, 1.0 - w + w * more * ( 1.0 - a.learned ) * rest / i.at.pw, b };
			p[k] = { { i.at.at[0], i.at.at[1], i.at.at[2] }, 0.0, (uint32_t)k };
		}
		// the learned density (paths an area) at which the finds [from, to), in a ball of radius r, have the level L; 0: they have it already. half: 0, 1: by those finds alone; else by all
		auto dense = [&]( size_t from, size_t to, double r, double L, int half ) -> double {
			const double full = L * L * M_PI * r * r * passes * ( half < 2 ? 0.5 : 1.0 );
			auto over = [&]( double d ){ double s = 0.0;  for( size_t k = from; k < to; k++ ) if( half > 1 || (int)( p[k].item & 1 ) == half ){ const Find& i = I[p[k].item];  const double t = i.a + d * i.b;  s += i.q / ( t * t ); }  return s > full; };
			if( !over( 0.0 ) ) return 0.0;
			double lo = 0.0, hi = 1.0 / ( M_PI * r * r );
			while( over( hi ) && hi < 1e30 ){ lo = hi;  hi *= 16.0; }
			for( int k = 0; k < 8; k++ ){ const double m = lo > 0.0 ? sqrt( lo * hi ) : 0.5 * hi;  if( over( m ) ) lo = m; else hi = m; }
			return hi; };
		// the level that brings out the paths there are. It falls as they rise
		auto level = [&]( auto&& paths, double lo, double hi ) -> double {
			for( int k = 0; k < 20; k++ ){ const double m = 0.5 * ( lo + hi );  if( paths( exp2( m ) ) > want ) lo = m; else hi = m; }
			return exp2( 0.5 * ( lo + hi ) ); };
		// twice: the balls by the makers as they are, then by what they are to be
		double L = 0.0;
		vector<LampAim> found;
		for( int turn = 0; turn < 2; turn++ ){
			Cuts cuts{ p, least, [&]( size_t from, size_t to, double r ) -> double {
				if( !turn ){		// (the learned paths alone: v^2 rho / w)
					for( size_t k = from; k < to; k++ ){ const Find& i = I[p[k].item];  p[k].g = (double)i.q / ( (double)i.b * i.b ); }
					return alone( p, from, to, r );
				}
				const double d[2] = { dense( from, to, r, L, 0 ), dense( from, to, r, L, 1 ) }, all = 0.5 * ( d[0] + d[1] );
				double s = 0.0;
				for( size_t k = from; k < to; k++ ){
					const Find& i = I[p[k].item];
					const double t = max( 1e-9, i.a + all * i.b );
					p[k].g = i.q / ( t * t );
					s += i.q / ( i.b * max( 1e-9, i.a + d[!( p[k].item & 1 )] * i.b ) );
				}
				return s + L * L * M_PI * r * r * passes * all;		// the variance, and L^2 x the paths
			}, {}, {} };
			cuts.cut( turn ? WALK : 0.0 );
			auto its = [&]( const Cuts::Node& l, double L ){ return M_PI * l.ball.r * l.ball.r * dense( l.from, l.to, l.ball.r, L, 2 ); };
			auto all = [&]( double L ){ double s = 0.0;  for( const Cuts::Node& l : cuts.leaves ) s += its( l, L );  return s; };
			const double mid = turn ? log2( L ) : 0.0;
			L = level( all, mid - ( turn ? 8.0 : 40.0 ), mid + ( turn ? 4.0 : 40.0 ) );
			found.clear();
			for( const Cuts::Node& l : cuts.leaves ) if( const double x = its( l, L ); x > 0.0 ) found.push_back( { l.ball.c, l.ball.r, x, 0 } );
		}
		if( found.empty() ) a.learned = 0.0;
		for( LampAim& b : balls ) b.p *= 1.0 - a.learned;
		if( !found.empty() ) mix( balls, found, a.learned );
		a.found = (int)found.size();
		a.places = found;
	}
	put( a, balls );
	thin( a );
	return a;
}

LampAims Learner::again( const LampAims& taught, double sceneR ) const {
	LampAims a;
	a.on = true;
	a.places = taught.places;
	a.found = (int)a.places.size();
	a.learned = a.places.empty() ? 0.0 : taught.learned;
	// the shares as they were learned; a list that the other picture did not have gets what it gets without finds, a list that is not here nothing
	const bool here[3] = { !listed.empty(), places.size() >= FEWEST, true };
	const double usual[3] = { LISTED, MET, EVEN };
	double all = 0.0, known = 0.0, fresh = 0.0;
	for( int j = 0; j < 3; j++ ) if( here[j] ) all += usual[j];
	for( int j = 0; j < 3; j++ ) if( here[j] ) ( taught.give[j] > 0.0 ? known : fresh ) += taught.give[j] > 0.0 ? taught.give[j] : usual[j] / all;
	for( int j = 0; j < 3; j++ ) a.give[j] = !here[j] ? 0.0 : taught.give[j] > 0.0 ? taught.give[j] / known * ( 1.0 - fresh ) : usual[j] / all;
	vector<LampAim> balls;
	const double rest = 1.0 - a.learned;
	if( here[0] ) mix( balls, used( sceneR ), a.give[0] * rest );
	a.listed = (int)balls.size();
	if( here[1] ) mix( balls, meets( sceneR ), a.give[1] * rest );
	a.seen = (int)balls.size() - a.listed;
	if( a.learned > 0.0 ) mix( balls, a.places, a.learned );
	put( a, balls );
	thin( a );
	return a;
}

}
