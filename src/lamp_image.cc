// A lamp seen through glass alone: see lamp_image.h.

#include "scene.h"
#include "lamp_image.h"
#include "functions.h"
#include "rng.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <thread>

using std::cerr;
using std::endl;
using meshjoin::Land;
using lampimage::Box;
using lampimage::Exit;

lampimage::Counts lampimage::counts;
using lampimage::counts;

static inline double max3( const gmVector3& c ){ return std::max( c[0], std::max( c[1], c[2] ) ); }

// f( i ) for every i under n, by some threads; what they make must not depend on the order
template<class F> static void inParallel( size_t n, int threads, const F& f ){
	std::atomic<size_t> next( 0 );
	auto work = [&](){ for( size_t i; ( i = next.fetch_add( 1 ) ) < n; ) f( i ); };
	std::vector<std::thread> t;
	for( int i = 1; i < threads; i++ ) t.emplace_back( work );
	work();
	for( std::thread& x : t ) x.join();
}

// where the ray that comes out passes light l, in units of its half sizes: on it where |g[0]| and
//  |g[1]| are under 1 (a sphere: where g is shorter than 1), and the derivatives by the film point.
//  False: it goes away from it, or meets its back
static bool passes( Light* l, const Exit& o, double g[2], double J[2][2] ){
	gmVector3 u, v, q, dq[2];
	if( l->isRect() ){
		gmVector3 n;
		double area;
		const gmVector3 c = l->surfacePoint( 0.5, 0.5, n, area );
		const double dn = dot( o.d, n );
		if( !( dn < -1e-6 ) ) return false;
		const double t = dot( c - o.from, n ) / dn;
		if( !( t > 0.0 ) ) return false;
		u = l->surfacePoint( 1.0, 0.5, n, area ) - c;
		v = l->surfacePoint( 0.5, 1.0, n, area ) - c;
		u = u / dot( u, u );
		v = v / dot( v, v );
		q = o.from + o.d * t - c;
		for( int a = 0; a < 2; a++ ){
			dq[a] = o.df[a] + o.dd[a] * t;
			dq[a] = dq[a] - o.d * ( dot( dq[a], n ) / dn );
		}
	}
	else{
		const gmVector3 w = l->getVector() - o.from;
		const double t = dot( w, o.d );
		if( !( t > 0.0 ) ) return false;
		gmVector3 n;
		double area;
		l->surfacePoint( 0.5, 0.5, n, area );
		const double r = sqrt( area / ( 4.0 * M_PI ) );
		u = cross( fabs( o.d[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), o.d );
		u.normalize();
		v = cross( o.d, u ) / r;
		u = u / r;
		q = o.d * t - w;
		for( int a = 0; a < 2; a++ ) dq[a] = o.df[a] + o.dd[a] * t;
	}
	g[0] = dot( q, u );  g[1] = dot( q, v );
	for( int a = 0; a < 2; a++ ){ J[0][a] = dot( dq[a], u );  J[1][a] = dot( dq[a], v ); }
	return true;
}

// the nearest film point, from x, on the lamp's image as the derivatives have it: g + J step in
//  the lamp's square. False: no such image
static bool towardLamp( const double g[2], const double J[2][2], double step[2] ){
	const double det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
	if( !( fabs( det ) > 1e-300 ) ) return false;
	// step = I ( s - g ), I the inverse, s in the square (a little inside): by turns the best s[0] and s[1]
	const double I[2][2] = { { J[1][1] / det, -J[0][1] / det }, { -J[1][0] / det, J[0][0] / det } };
	const double in = 0.9;
	double s[2];
	for( int a = 0; a < 2; a++ ) s[a] = std::min( in, std::max( -in, g[a] ) );
	for( int turn = 0; turn < 24; turn++ ) for( int a = 0; a < 2; a++ ){
		const int b = 1 - a;
		const double ll = I[0][a] * I[0][a] + I[1][a] * I[1][a], x0 = I[0][b] * ( s[b] - g[b] ), y0 = I[1][b] * ( s[b] - g[b] );
		s[a] = std::min( in, std::max( -in, g[a] - ( x0 * I[0][a] + y0 * I[1][a] ) / ll ) );
	}
	for( int a = 0; a < 2; a++ ) step[a] = I[a][0] * ( s[0] - g[0] ) + I[a][1] * ( s[1] - g[1] );
	return true;
}

namespace {

// a film point where a chain comes out at a lamp
struct Seed {
	bool heard = false;		// only that the chain is in the next pixel: x is no film point of it
	double add = 0.0;		// what one find of the camera's may bring there, by the camera alone (sweep's)
	int pixel, lamp, len;
	uint32_t bits;
	uint64_t key;
	double x[2], J[2][2];
	bool before( const Seed& o ) const {		// (not by key: it is made of addresses)
		if( pixel != o.pixel ) return pixel < o.pixel;
		if( lamp != o.lamp ) return lamp < o.lamp;
		if( len != o.len ) return len < o.len;
		return bits < o.bits;
	}
};
struct Rect { double c[2], e[2][2]; };

}

struct LampImageFinder {
	Scene& scene;
	const LampCam& cam;
	const std::vector<Light*>& lights;
	double samples, seen;
	std::vector<double> radiance;		// the lights', brightest channel
	double top;
	std::vector<gmVector3> middle;
	std::vector<double> size;			// of the lights: half the diagonal, or the radius
	// what one find of a camera path adds to its pixel: T Le / k over the samples
	double find( const Land& o, double Le ) const { return max3( o.T ) * Le / ( o.keep * samples ); }
	// what a find by the box's chain may bring, by the camera alone (0: the search met no lamp there)
	double brings( const Box& b ){
		Land o;
		Exit out;
		return scene.meshChain( b.at[0], b.at[1], b.bits, b.len, 0.5, o, &out ) && out.lamp == lights[b.lamp] ? find( o, radiance[b.lamp] ) : 0.0;
	}
	// how many of a pixel's camera paths keep to the seed's chain, at its film point
	double expected( const Seed& s ){
		Land o;
		Exit out;
		return scene.meshChain( s.x[0], s.x[1], s.bits, s.len, 0.5, o, &out ) ? o.keep * samples : 0.0;
	}
	double lo( int pixel, int a ) const { return a ? pixel / cam.w : pixel % cam.w; }

	// does film point x see the lamp by the seed's chain?
	bool sees( const Seed& s, double x, double y, Land& o, Exit& out ){
		return scene.meshChain( x, y, s.bits, s.len, 0.5, o, &out ) && out.lamp == lights[s.lamp] && o.chain.key == s.key;
	}

	// from the grid's film point (x, y): every chain through the glass, and the lamps near where it comes out
	//  With `meets`: only the lamp each comes out at, if any, given to it
	//  Returns a number for the set of chains it met: film points with different ones have an edge of the glass between them
	uint64_t search( double x, double y, double reach, std::vector<Seed>& found, const std::function<void( const Land&, int )>* meets = nullptr ){
		struct Try { uint32_t bits; int len; };
		Try todo[2 * meshjoin::MAX_LEN + 4];
		Land land[meshjoin::MAX_LEN + 1];		// by length, along the chain being followed
		Exit end[meshjoin::MAX_LEN + 1];
		int n = 0;
		uint64_t set = 0;
		todo[n++] = { 0u, 0 };
		while( n ){
			const Try q = todo[--n];
			Land& o = land[q.len];
			Exit& out = end[q.len];
			if( !( q.len ? scene.meshChain( x, y, q.bits, q.len, 0.5, o, &out, &land[q.len - 1], &end[q.len - 1] ) : scene.meshChain( x, y, 0u, 0, 0.5, o, &out ) )
				|| max3( o.T ) < meshjoin::WEAKEST || find( o, top ) < seen ) continue;		// (it only falls along a chain)
			if( meets ){ for( size_t l = 0; q.len && l < lights.size(); l++ ) if( out.lamp == lights[l] && find( o, radiance[l] ) >= seen ) ( *meets )( o, (int)l ); }
			else if( q.len ) for( size_t l = 0; l < lights.size(); l++ ) if( find( o, radiance[l] ) >= seen ) approach( x, y, q.bits, q.len, (int)l, reach, o, out, found );
			set += o.chain.key * 0x9e3779b97f4a7c15ULL + 1;
			if( !o.more || q.len >= meshjoin::MAX_LEN ) continue;
			todo[n++] = { q.bits, q.len + 1 };
			todo[n++] = { q.bits | 1u << q.len, q.len + 1 };
		}
		return set;
	}

	// four film points in the square of side h about (x, y), and on into it while they see different chains
	void edges( double x, double y, double h, int deeper, uint64_t set, std::vector<Seed>& found, size_t& tried ){
		uint64_t s[4];
		bool same = true;
		for( int k = 0; k < 4; k++ ){
			s[k] = search( x + ( k & 1 ? 0.25 : -0.25 ) * h, y + ( k & 2 ? 0.25 : -0.25 ) * h, 2.0 * h, found );
			same &= s[k] == set;
		}
		tried += 4;
		if( !same && deeper > 1 ) for( int k = 0; k < 4; k++ ) edges( x + ( k & 1 ? 0.25 : -0.25 ) * h, y + ( k & 2 ? 0.25 : -0.25 ) * h, 0.5 * h, deeper - 1, s[k], found, tried );
	}

	// between two film points that see different chains lies an edge of the glass, and along it light may
	//  skip over the surface in a strip a thousandth of a pixel wide: halves the way down to that
	void across( const double* a, const double* b, uint64_t sa, uint64_t sb, int deeper, std::vector<Seed>& found, size_t& tried ){
		if( !deeper || sa == sb ) return;
		const double m[2] = { 0.5 * ( a[0] + b[0] ), 0.5 * ( a[1] + b[1] ) };
		const uint64_t s = search( m[0], m[1], 2.0 * std::max( fabs( a[0] - b[0] ), fabs( a[1] - b[1] ) ), found );
		tried++;
		across( a, m, sa, s, deeper - 1, found, tried );
		if( s == sa || deeper > 8 ) across( m, b, s, sb, deeper - 1, found, tried );
	}

	// Newton's method on the film point, to the nearest point of the lamp's image, no farther than reach
	void approach( double x0, double y0, uint32_t bits, int len, int lamp, double reach, const Land& o0, const Exit& out0, std::vector<Seed>& found ){
		Land o = o0;
		Exit out = out0;
		double x = x0, y = y0, step[2] = { 0.0, 0.0 };
		Seed s;
		s.lamp = lamp;  s.len = len;  s.bits = bits;  s.key = o0.chain.key;
		for( int turn = 0; turn < 10; turn++ ){
			double g[2];
			const bool on = passes( lights[lamp], out, g, s.J );
			if( out.lamp == lights[lamp] && on ){
				if( !( x >= 0.0 && y >= 0.0 && x < cam.w && y < cam.h ) ) return;
				s.pixel = (int)x + (int)y * cam.w;
				s.x[0] = x;  s.x[1] = y;
				found.push_back( s );
				return;
			}
			if( !on || !towardLamp( g, s.J, step ) ) return;
			if( !turn && !( fabs( step[0] ) <= reach && fabs( step[1] ) <= reach ) ) return;
			// there, or half way, or less, if the chain does not go there
			int half = 0;
			for( ; half < 5; half++, step[0] *= 0.5, step[1] *= 0.5 ){
				const double nx = x + step[0], ny = y + step[1];
				if( !( fabs( nx - x0 ) <= 1.5 * reach && fabs( ny - y0 ) <= 1.5 * reach ) ) continue;
				Land no;
				Exit nout;
				if( !scene.meshChain( nx, ny, bits, len, 0.5, no, &nout ) || no.chain.key != s.key ) continue;
				x = nx;  y = ny;  o = no;  out = nout;
				break;
			}
			if( half == 5 ) return;
		}
	}

	// The seed's chain over its pixel: the film points of a raster that see the lamp, and points
	//  between two of them beside each other where its last ray may sweep across the lamp. That ray turns
	//  without a jump inside a chain, over the edges of a smooth mesh too, but near total reflection
	//  it swings through half the room in a hundredth of a pixel, where Newton's steps find nothing. So:
	//  the way between two points is halved while the arc from the one's direction to the other's comes
	//  near the lamp. Returns how many of the raster's `side` x `side` see it
	struct Look { bool on = false, sees = false;  double x[2];  gmVector3 d, w;  double r = 0.0; };		// d: the last ray's; w: from there to the lamp's middle, r: its size there, as an angle
	Look look( const Seed& s, double x, double y, std::vector<Seed>& found ){
		Look a;
		Land o;
		Exit out;
		a.x[0] = x;  a.x[1] = y;
		if( !scene.meshChain( x, y, s.bits, s.len, 0.5, o, &out ) || o.chain.key != s.key ) return a;
		a.on = true;
		a.d = out.d;
		a.w = middle[s.lamp] - out.from;
		const double l = a.w.length();
		a.w = a.w / l;
		a.r = std::min( 1.5, size[s.lamp] / l );
		if( out.lamp == lights[s.lamp] ){
			a.sees = true;
			if( find( o, radiance[s.lamp] ) < seen ) return a;
			Seed t = s;
			t.x[0] = x;  t.x[1] = y;
			t.heard = false;
			t.add = find( o, radiance[s.lamp] );
			found.push_back( t );
		}
		return a;
	}
	void between( const Seed& s, const Look& a, const Look& b, int deeper, std::vector<Seed>& found ){
		if( !deeper || ( !a.on && !b.on ) || ( a.sees && b.sees ) ) return;
		if( a.on && b.on ){
			// the arc's nearest point to the lamp's middle, on the straight line between the two directions
			const gmVector3 e = b.d - a.d, w = ( a.w + b.w ) * 0.5;
			const double l = dot( e, e ), turn = sqrt( l );
			const double t = l > 0.0 ? std::min( 1.0, std::max( 0.0, dot( w - a.d, e ) / l ) ) : 0.0;
			gmVector3 m = a.d + e * t;
			const double ml = m.length();
			if( turn < 0.25 * a.r || ( ml > 0.1 && ( m / ml - w ).length() > a.r + 0.5 * turn ) ) return;
		}
		const Look m = look( s, 0.5 * ( a.x[0] + b.x[0] ), 0.5 * ( a.x[1] + b.x[1] ), found );
		between( s, a, m, deeper - 1, found );
		between( s, m, b, deeper - 1, found );
	}
	static double across( int k, int n ){ return 0.0002 + 0.9996 * k / ( n - 1 ); }		// n points from one side of a pixel to the other
	int sweep( const Seed& s, int side, std::vector<Seed>& found, bool& strips ){
		std::vector<Look> at( (size_t)side * side );
		const double l[2] = { lo( s.pixel, 0 ), lo( s.pixel, 1 ) };
		int hits = 0;
		for( int k = 0; k < side * side; k++ ){
			at[k] = look( s, l[0] + across( k % side, side ), l[1] + across( k / side, side ), found );
			hits += at[k].sees;
		}
		if( hits < lampimage::WHOLE * side * side ) for( int k = 0; k < side * side; k++ ){
			if( k % side + 1 < side ) between( s, at[k], at[k + 1], 10, found );
			if( k / side + 1 < side ) between( s, at[k], at[k + side], 10, found );
		}
		// near the glass's edge a chain lives in strips beside the mesh's edges, a few thousandths of a
		//  pixel wide but long: combs of close points across the pixel, both ways, meet them
		int on = 0, met = 0;
		for( const Look& q : at ) on += q.on;
		strips = false;
		// an image smaller than the raster's step, inside one cell of it: Newton's method
		if( !hits ) for( const Look& q : at ) if( q.on ){
			Land o;
			Exit out;
			if( !scene.meshChain( q.x[0], q.x[1], s.bits, s.len, 0.5, o, &out ) || find( o, radiance[s.lamp] ) < seen ) continue;
			const size_t was = found.size();
			approach( q.x[0], q.x[1], s.bits, s.len, s.lamp, 2.0 / side, o, out, found );
			for( size_t k = was; k < found.size(); k++ ) found[k].add = find( o, radiance[s.lamp] );
			for( size_t k = was; k < found.size(); ) if( found[k].pixel != s.pixel || found[k].key != s.key ) found.erase( found.begin() + k ); else k++;
		}
		if( on >= 0.95 * side * side ) return hits;
		const int teeth = std::max( 64, lampimage::TEETH / cam.w );
		for( int k = 0; k < 2 * lampimage::COMBS; k++ ){
			const double c = across( k / 2, lampimage::COMBS );
			Look was;
			for( int i = 0; i < teeth; i++ ){
				const double t = ( i + 0.5 ) / teeth;
				const Look now = look( s, l[0] + ( k % 2 ? c : t ), l[1] + ( k % 2 ? t : c ), found );
				if( i ) between( s, was, now, 3, found );
				was = now;
				met += now.on;
			}
		}
		strips = on + met > 0;
		return hits;
	}

	// a rectangle of film, along the image's long and short axes, round the part of it in the seed's pixel, by its derivatives
	Rect guess( const Seed& s ){
		double g[2], J[2][2];
		Land o;
		Exit out;
		Rect r;
		const double l[2] = { lo( s.pixel, 0 ), lo( s.pixel, 1 ) };
		// the pixel itself, where nothing better is known
		r.c[0] = l[0] + 0.5;  r.c[1] = l[1] + 0.5;
		r.e[0][0] = 0.5;  r.e[0][1] = 0.0;  r.e[1][0] = 0.0;  r.e[1][1] = 0.5;
		if( !scene.meshChain( s.x[0], s.x[1], s.bits, s.len, 0.5, o, &out ) || !passes( lights[s.lamp], out, g, J ) ) return r;
		const double det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
		if( !( fabs( det ) > 1e-300 ) ) return r;
		const double I[2][2] = { { J[1][1] / det, -J[0][1] / det }, { -J[1][0] / det, J[0][0] / det } };
		// the image's four corners, cut to the pixel (Sutherland and Hodgman 1974)
		std::vector<std::pair<double, double> > poly, cut;
		static const double corner[4][2] = { { -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, 1 } };
		for( const double* c : corner ){
			const double a = c[0] - g[0], b = c[1] - g[1];
			poly.push_back( { s.x[0] + I[0][0] * a + I[0][1] * b, s.x[1] + I[1][0] * a + I[1][1] * b } );
		}
		for( int side = 0; side < 4 && !poly.empty(); side++ ){
			const int a = side >> 1;
			const double at = l[a] + ( side & 1 ), sg = side & 1 ? -1.0 : 1.0;
			auto in = [&]( const std::pair<double, double>& p ){ return sg * ( ( a ? p.second : p.first ) - at ); };
			cut.clear();
			for( size_t i = 0; i < poly.size(); i++ ){
				const auto &p = poly[i], &q = poly[( i + 1 ) % poly.size()];
				const double dp = in( p ), dq = in( q );
				if( dp >= 0.0 ) cut.push_back( p );
				if( ( dp >= 0.0 ) != ( dq >= 0.0 ) ){
					const double t = dp / ( dp - dq );
					cut.push_back( { p.first + ( q.first - p.first ) * t, p.second + ( q.second - p.second ) * t } );
				}
			}
			poly.swap( cut );
		}
		if( poly.size() < 3 ) return r;
		// the axes: I's singular vectors
		const double A = I[0][0] * I[0][0] + I[0][1] * I[0][1], B = I[0][0] * I[1][0] + I[0][1] * I[1][1], C = I[1][0] * I[1][0] + I[1][1] * I[1][1];
		const double th = 0.5 * atan2( 2.0 * B, A - C ), ax[2][2] = { { cos( th ), sin( th ) }, { -sin( th ), cos( th ) } };
		double c[2], h[2];
		for( int a = 0; a < 2; a++ ){
			double from = 1e300, to = -1e300;
			for( const auto& p : poly ){
				const double v = p.first * ax[a][0] + p.second * ax[a][1];
				from = std::min( from, v );
				to = std::max( to, v );
			}
			c[a] = 0.5 * ( from + to );
			h[a] = std::max( 1e-9, 0.75 * ( to - from ) );		// and half as much again: the image is not quite so
		}
		for( int a = 0; a < 2; a++ ){
			r.c[a] = c[0] * ax[0][a] + c[1] * ax[1][a];
			r.e[0][a] = ax[0][a] * h[0];
			r.e[1][a] = ax[1][a] * h[1];
		}
		return r;
	}

	// the boxes round what a raster over r sees of the image in the seed's pixel; edge: it is seen next to that side of the pixel.
	//  Returns the share of the raster that sees it
	double fit( const Seed& s, Rect r, int depth, std::vector<Box>& boxes, bool edge[4], Seed at[4] ){
		enum { N = lampimage::RASTER };
		int count = 0, from[2] = { N, N }, to[2] = { -1, -1 };
		const double l[2] = { lo( s.pixel, 0 ), lo( s.pixel, 1 ) };
		for( int j = 0; j < N; j++ ) for( int i = 0; i < N; i++ ){
			const double a = ( i + 0.5 ) / N * 2.0 - 1.0, b = ( j + 0.5 ) / N * 2.0 - 1.0;
			const double x[2] = { r.c[0] + a * r.e[0][0] + b * r.e[1][0], r.c[1] + a * r.e[0][1] + b * r.e[1][1] };
			if( !( x[0] >= l[0] && x[1] >= l[1] && x[0] < l[0] + 1.0 && x[1] < l[1] + 1.0 ) ) continue;
			Land o;
			Exit out;
			if( !sees( s, x[0], x[1], o, out ) ) continue;
			count++;
			from[0] = std::min( from[0], i );  to[0] = std::max( to[0], i );
			from[1] = std::min( from[1], j );  to[1] = std::max( to[1], j );
			for( int k = 0; k < 4; k++ ){		// the pixel's sides: left, right, bottom, top
				const double d = k & 1 ? l[k >> 1] + 1.0 - x[k >> 1] : x[k >> 1] - l[k >> 1];
				if( d < 0.15 && !edge[k] ){ edge[k] = true;  at[k] = s;  at[k].x[0] = x[0];  at[k].x[1] = x[1]; }
			}
		}
		if( !count ){
			// thinner than the raster is fine: about the seed itself, where the image is
			if( depth >= 6 ) return 0.0;
			Rect q = r;
			q.c[0] = s.x[0];  q.c[1] = s.x[1];
			for( int a = 0; a < 2; a++ ){ q.e[1][a] *= 0.25;  if( depth & 1 ) q.e[0][a] *= 0.25; }
			return fit( s, q, depth + 1, boxes, edge, at );
		}
		// the part that sees it, and one point more all round
		double a0[2], a1[2];
		int cells = 1;
		for( int k = 0; k < 2; k++ ){
			a0[k] = ( from[k] - 1.0 ) / N * 2.0 - 1.0;
			a1[k] = ( to[k] + 2.0 ) / N * 2.0 - 1.0;
			cells *= to[k] - from[k] + 3;
		}
		Rect q;
		for( int a = 0; a < 2; a++ ){
			q.c[a] = r.c[a] + 0.5 * ( a0[0] + a1[0] ) * r.e[0][a] + 0.5 * ( a0[1] + a1[1] ) * r.e[1][a];
			for( int k = 0; k < 2; k++ ) q.e[k][a] = r.e[k][a] * 0.5 * ( a1[k] - a0[k] );
		}
		// it goes on past a side of r (and that is in the pixel still): the raster again, wider there
		if( depth < 6 ){
			bool on = false;
			Rect w = r;
			for( int k = 0; k < 2; k++ ) for( int side = 0; side < 2; side++ ){
				if( side ? to[k] < N - 1 : from[k] > 0 ) continue;
				const double sg = side ? 1.0 : -1.0, x = r.c[0] + sg * r.e[k][0] * ( 1.0 + 1.0 / N ), y = r.c[1] + sg * r.e[k][1] * ( 1.0 + 1.0 / N );
				if( !( x >= l[0] && y >= l[1] && x < l[0] + 1.0 && y < l[1] + 1.0 ) ) continue;
				on = true;
				for( int a = 0; a < 2; a++ ){ w.c[a] += 0.5 * sg * r.e[k][a];  w.e[k][a] += 0.5 * r.e[k][a]; }
			}
			if( on ) return fit( s, w, depth + 1, boxes, edge, at );
		}
		const double share = (double)count / cells;
		if( depth < 6 && share < 0.3 ){
			if( cells < N * N / 2 ) return fit( s, q, depth + 1, boxes, edge, at );
			// bent, or two images: each half of its longer side for itself
			const double l0 = hypot( q.e[0][0], q.e[0][1] ), l1 = hypot( q.e[1][0], q.e[1][1] );
			const int k = l0 >= l1 ? 0 : 1;
			double most = 0.0;
			for( int side = -1; side <= 1; side += 2 ){
				Rect h = q;
				for( int a = 0; a < 2; a++ ){ h.c[a] += 0.5 * side * q.e[k][a];  h.e[k][a] *= 0.5; }
				if( any( s, h ) ) most = std::max( most, fit( s, h, depth + 1, boxes, edge, at ) );
			}
			return most;
		}
		Box b;
		b.pixel = s.pixel;  b.lamp = s.lamp;  b.key = s.key;  b.bits = s.bits;  b.len = s.len;
		b.count = std::min( (int)lampimage::MOST, (int)ceil( lampimage::FINDS / share ) );
		for( int a = 0; a < 2; a++ ){ b.c[a] = q.c[a];  b.e[0][a] = q.e[0][a];  b.e[1][a] = q.e[1][a]; }
		b.at[0] = s.x[0];  b.at[1] = s.x[1];
		boxes.push_back( b );
		return share;
	}
	// is the image anywhere in r? (a half with nothing in it is not searched on)
	bool any( const Seed& s, const Rect& r ){
		enum { N = lampimage::RASTER };
		const double l[2] = { lo( s.pixel, 0 ), lo( s.pixel, 1 ) };
		for( int j = 0; j < N; j++ ) for( int i = 0; i < N; i++ ){
			const double a = ( i + 0.5 ) / N * 2.0 - 1.0, b = ( j + 0.5 ) / N * 2.0 - 1.0;
			const double x = r.c[0] + a * r.e[0][0] + b * r.e[1][0], y = r.c[1] + a * r.e[0][1] + b * r.e[1][1];
			Land o;
			Exit out;
			if( x >= l[0] && y >= l[1] && x < l[0] + 1.0 && y < l[1] + 1.0 && sees( s, x, y, o, out ) ) return true;
		}
		return false;
	}
};

// The boxes in a file (mrt-179), so that one search serves every run of a scene from one camera,
//  whatever its seed and samples (a box of another sample count costs noise, never light). A
//  chain's key is made of addresses, so the file has its surfaces' numbers
static const char FILE_MARK[8] = { 'm', 'r', 'a', 'y', 'b', 'o', 'x', '1' };
template<class T> static void put( std::ostream& o, const T& v ){ o.write( (const char*)&v, sizeof( T ) ); }
template<class T> static bool get( std::istream& i, T& v ){ return (bool)i.read( (char*)&v, sizeof( T ) ); }

// what a file must agree on: the film, the camera, the lamps, the number of surfaces
static std::vector<double> filedFor( const LampCam& c, const std::vector<Light*>& lights, size_t surfaces ){
	std::vector<double> v = { (double)c.w, (double)c.h, c.llu, c.llv, c.ru, c.rv, c.wr, (double)surfaces, (double)lights.size() };
	for( const auto& a : { c.eye, c.U, c.Vv, c.W } ){ v.push_back( a.x );  v.push_back( a.y );  v.push_back( a.z ); }
	for( Light* l : lights ){
		gmVector3 n;
		double area;
		const gmVector3 p = l->surfacePoint( 0.25, 0.25, n, area );
		for( int k = 0; k < 3; k++ ) v.push_back( p[k] );
		v.push_back( area );
	}
	return v;
}

bool Scene::saveLampImages( const std::string& name ){
	std::map<const surface_t*, int> number;
	for( surface_t* s : *getSurfaceList() ){ const int i = (int)number.size();  number[s] = i; }
	std::map<uint64_t, int> at;			// each chain's place in the file
	std::vector<std::vector<int> > chains;
	size_t lost = 0;
	for( const Box& b : lampImages.boxes ){
		if( at.count( b.key ) ) continue;
		Land o;
		Exit out;
		if( !meshChain( b.at[0], b.at[1], b.bits, b.len, 0.5, o, &out ) || o.chain.key != b.key ) continue;
		at[b.key] = (int)chains.size();
		chains.push_back( { (int)b.bits } );
		for( int i = 0; i < b.len; i++ ) chains.back().push_back( number[o.via[i]] );
	}
	std::ofstream f( name, std::ios::binary );
	f.write( FILE_MARK, sizeof( FILE_MARK ) );
	const std::vector<double> scene = filedFor( lamp.cam, lamp.lights, number.size() );
	put( f, (int)scene.size() );
	for( double v : scene ) put( f, v );
	put( f, lampImages.n );
	put( f, (int)chains.size() );
	for( const std::vector<int>& c : chains ){ put( f, (int)c.size() );  for( int v : c ) put( f, v ); }
	put( f, (int)lampImages.boxes.size() );
	for( const Box& b : lampImages.boxes ){
		const auto k = at.find( b.key );
		lost += k == at.end();
		Box w = b;
		w.key = k == at.end() ? ~(uint64_t)0 : (uint64_t)k->second;
		put( f, w );
	}
	put( f, (int)lampImages.first.size() );
	for( int v : lampImages.first ) put( f, v );
	f.close();
	if( !f ){ cerr << "lamp images: cannot write " << name << endl;  return false; }
	cerr << "lamp images: " << lampImages.boxes.size() << " boxes of " << chains.size() << " chains written to " << name;
	if( lost ) cerr << " (" << lost << " without their chain, of no use)";
	cerr << endl;
	return true;
}

bool Scene::loadLampImages( const std::string& name, double samples ){
	lampImages = lampimage::Table();
	if( !settings.lampImages || !lamp.on || lamp.lights.empty() ) return true;
	std::ifstream f( name, std::ios::binary );
	auto bad = [&]( const char* why ){ cerr << "lamp images: " << name << ": " << why << endl;  lampImages = lampimage::Table();  return false; };
	char mark[sizeof( FILE_MARK )];
	if( !f.read( mark, sizeof( mark ) ) || memcmp( mark, FILE_MARK, sizeof( mark ) ) ) return bad( "not such a file" );
	std::vector<surface_t*> surfaces;
	for( surface_t* s : *getSurfaceList() ) surfaces.push_back( s );
	int n = 0;
	double was = 0.0;
	const std::vector<double> scene = filedFor( lamp.cam, lamp.lights, surfaces.size() );
	if( !get( f, n ) || n != (int)scene.size() ) return bad( "made for another scene" );
	for( double v : scene ){ double w = 0.0;  if( !get( f, w ) || w != v ) return bad( "made for another scene or camera" ); }
	if( !get( f, was ) || !get( f, n ) || n < 0 ) return bad( "cut short" );
	std::vector<uint64_t> keys( n, 0 );
	for( uint64_t& key : keys ){
		int len = 0, bits = 0, v = 0;
		if( !get( f, len ) || len < 1 || len > meshjoin::MAX_LEN + 1 || !get( f, bits ) ) return bad( "cut short" );
		for( int i = 0; i + 1 < len; i++ ){
			if( !get( f, v ) || v < 0 || v >= (int)surfaces.size() ) return bad( "cut short" );
			key = meshjoin::nextKey( key, surfaces[v], (uint32_t)bits >> i & 1 );
		}
	}
	if( !get( f, n ) || n < 0 ) return bad( "cut short" );
	lampImages.boxes.resize( n );
	for( Box& b : lampImages.boxes ){
		if( !get( f, b ) || b.lamp < 0 || b.lamp >= (int)lamp.lights.size() ) return bad( "cut short" );
		b.key = b.key < keys.size() ? keys[b.key] : 0;
	}
	if( !get( f, n ) || n != lamp.cam.w * lamp.cam.h + 1 ) return bad( "cut short" );
	lampImages.first.resize( n );
	int last = 0;
	for( int& v : lampImages.first ){ if( !get( f, v ) || v < last || v > (int)lampImages.boxes.size() ) return bad( "cut short" );  last = v; }
	lampImages.n = samples;
	lampImages.on = !lampImages.boxes.empty();
	cerr << "lamp images: " << lampImages.boxes.size() << " boxes of " << keys.size() << " chains read from " << name << " (searched for " << was << " samples a pixel)" << endl;
	return true;
}

void Scene::buildLampImages( double samples, int threads ){
	lampImages = lampimage::Table();
	if( !settings.lampImages || !lamp.on || lamp.lights.empty() ) return;
	const auto t0 = std::chrono::steady_clock::now();
	// with --gpu: as buildMeshJoin()
	struct Own {
		Accel*& a;
		bool made;
		~Own(){ if( made ){ delete a;  a = NULL; } }
	} own = { accel, !accel };
	if( own.made ) accel = makeAccel( defaultAccelName(), *getSurfaceList() );
	const LampCam& c = lamp.cam;
	LampImageFinder f = { *this, c, lamp.lights, samples, lampimage::SEEN * pow( 2.0, -settings.exposure ), {}, 0.0, {}, {} };
	for( Light* l : lamp.lights ){
		gmVector3 n;
		double area;
		const gmVector3 m = l->isRect() ? l->surfacePoint( 0.5, 0.5, n, area ) : l->getVector();
		f.middle.push_back( m );
		f.size.push_back( ( l->surfacePoint( l->isRect() ? 1.0 : 0.0, 1.0, n, area ) - m ).length() );
	}
	for( Light* l : lamp.lights ){ f.radiance.push_back( max3( lampRadianceOf( l ) ) );  f.top = std::max( f.top, f.radiance.back() ); }
	const size_t pixels = (size_t)c.w * c.h;
	const int grid = settings.lampImageGrid > 0 ? settings.lampImageGrid : std::max( 1, std::min( 4, (int)ceil( 3840.0 / std::max( c.w, c.h ) - 1e-9 ) ) );

	// is glass in the pixel's middle?
	std::vector<char> glass( pixels, 0 );
	inParallel( c.h, threads, [&]( size_t y ){
		for( int x = 0; x < c.w; x++ ){
			Land o;
			Exit out;
			glass[y * c.w + x] = meshChain( x + 0.5, y + 0.5, 0u, 0, 0.5, o, &out ) && o.more;
		}
	} );
	// The search: `grid` x `grid` film points in each pixel that glass is in or beside; then, twice
	//  as many a side each time, in the pixels where, or beside which, the last level still found an image no box held
	//  (a mesh breaks an image into heaps of small ones), until none does. Nothing here is random
	std::vector<std::vector<Box> > have( pixels );
	std::vector<char> look( pixels, 0 );
	for( int y = 0; y < c.h; y++ ) for( int x = 0; x < c.w; x++ )
		for( int j = std::max( 0, y - 1 ); j <= std::min( c.h - 1, y + 1 ); j++ )
			for( int i = std::max( 0, x - 1 ); i <= std::min( c.w - 1, x + 1 ); i++ ) if( glass[(size_t)j * c.w + i] ) look[(size_t)y * c.w + x] = 1;
	size_t tried = 0;
	std::vector<uint64_t> sets( pixels * grid * grid, 0 );		// the first level's, in rows over the whole film
	// a box for each seed, pixel by pixel; an image that reaches a pixel's side is looked for in the next one
	auto boxes = [&]( std::vector<Seed>& seeds ){
	for( int round = 0; round < 4096 && !seeds.empty(); round++ ){
		std::stable_sort( seeds.begin(), seeds.end(), []( const Seed& a, const Seed& b ){ return a.before( b ); } );
		std::vector<size_t> start;
		for( size_t i = 0; i < seeds.size(); i++ ) if( !i || seeds[i].pixel != seeds[i - 1].pixel ) start.push_back( i );
		start.push_back( seeds.size() );
		std::vector<std::vector<Seed> > next( start.size() - 1 );
		inParallel( next.size(), threads, [&]( size_t g ){
			std::vector<Box>& mine = have[seeds[start[g]].pixel];
			for( size_t i = start[g]; i < start[g + 1]; i++ ){
				const Seed& s = seeds[i];
				bool known = false;
				for( const Box& b : mine )
					if( b.lamp == s.lamp && b.len == s.len && b.bits == s.bits && b.key == s.key && ( !b.count || b.holds( s.x[0], s.x[1] ) ) ) known = true;
				if( known ) continue;
				bool edge[4] = { false, false, false, false };
				Seed at[4];
				// all of the pixel?
				Rect all;
				all.c[0] = f.lo( s.pixel, 0 ) + 0.5;  all.c[1] = f.lo( s.pixel, 1 ) + 0.5;
				all.e[0][0] = all.e[1][1] = 0.5;
				all.e[0][1] = all.e[1][0] = 0.0;
				bool first = true;		// this chain and lamp's first box in the pixel?
				for( const Box& b : mine ) if( b.lamp == s.lamp && b.len == s.len && b.bits == s.bits && b.key == s.key ) first = false;
				enum { N = 2 * lampimage::RASTER };
				std::vector<Seed> more;
				// (few of the camera's paths may go that way, and each then brings much: boxes too)
				bool strips = false;
				double add = s.add;
				const int hits = first ? f.sweep( s, N, more, strips ) : 0;
				for( const Seed& t : more ) add = std::max( add, t.add );
				if( first && hits >= lampimage::WHOLE * N * N && !more.empty() && f.expected( more[more.size() / 2] ) >= lampimage::FINDS ){
					Box b;
					b.pixel = s.pixel;  b.lamp = s.lamp;  b.key = s.key;  b.bits = s.bits;  b.len = s.len;  b.count = 0;
					b.at[0] = more[0].x[0];  b.at[1] = more[0].x[1];
					for( int a = 0; a < 2; a++ ){ b.c[a] = all.c[a];  b.e[0][a] = all.e[0][a];  b.e[1][a] = all.e[1][a]; }
					mine.push_back( b );
					for( int k = 0; k < 4; k++ ){ edge[k] = true;  at[k] = s; }
				}
				else if( strips && add >= 0.25 * lampimage::DOT / lampimage::SEEN * f.seen ){		// (it may bring more elsewhere in the pixel)
					Box b;
					b.pixel = s.pixel;  b.lamp = s.lamp;  b.key = s.key;  b.bits = s.bits;  b.len = s.len;
					// a find brings T Le / (samples k + count), and T Le = add samples k; k is at most 1
					b.count = (int)std::min( (double)lampimage::SURE, ceil( 2.0 * samples * std::max( 2.0, add / ( lampimage::DOT / lampimage::SEEN * f.seen ) ) ) );
					const Seed& on = more.empty() ? s : more[0];
					for( int a = 0; a < 2; a++ ){ b.c[a] = all.c[a];  b.e[0][a] = all.e[0][a];  b.e[1][a] = all.e[1][a];  b.at[a] = on.x[a]; }
					mine.push_back( b );
				}
				else{
					if( !s.heard ) f.fit( s, f.guess( s ), 0, mine, edge, at );
					// a mesh's edges cut the image in pieces: those the sweep met
					for( const Seed& t : more ){
						bool in = false;
						for( const Box& b : mine ) if( b.lamp == s.lamp && b.len == s.len && b.bits == s.bits && b.key == s.key && b.holds( t.x[0], t.x[1] ) ) in = true;
						if( !in ) f.fit( t, f.guess( t ), 0, mine, edge, at );
					}
				}
				static const int dx[4] = { -1, 1, 0, 0 }, dy[4] = { 0, 0, -1, 1 };
				for( int k = 0; k < 4; k++ ) if( edge[k] ){
					const int px = s.pixel % c.w + dx[k], py = s.pixel / c.w + dy[k];
					if( px < 0 || py < 0 || px >= c.w || py >= c.h ) continue;
					// from there Newton's method again, now into that pixel
					double x[2] = { at[k].x[0], at[k].x[1] };
					if( k < 2 ) x[0] = px + ( k ? 0.02 : 0.98 );
					else x[1] = py + ( k == 3 ? 0.02 : 0.98 );
					Land o;
					Exit out;
					if( !meshChain( x[0], x[1], s.bits, s.len, 0.5, o, &out ) || o.chain.key != s.key ) continue;
					const size_t was = next[g].size();
					f.approach( x[0], x[1], s.bits, s.len, s.lamp, 0.5, o, out, next[g] );
					if( next[g].size() > was && next[g].back().pixel != px + py * c.w ) next[g].pop_back();
				}
			}
		} );
		seeds.clear();
		for( const std::vector<Seed>& s : next ) seeds.insert( seeds.end(), s.begin(), s.end() );
	}
	};
	for( int side = grid, level = 0; level <= settings.lampImageFiner; side *= 2, level++ ){
	std::vector<size_t> todo;
	for( size_t i = 0; i < pixels; i++ ) if( look[i] ) todo.push_back( i );
	if( todo.empty() ) break;
	tried += todo.size() * side * side;
	std::vector<std::vector<Seed> > found( todo.size() );
	inParallel( todo.size(), threads, [&]( size_t i ){
		const int x = (int)( todo[i] % c.w ), y = (int)( todo[i] / c.w );
		for( int k = 0; k < side * side; k++ )
		{
			const uint64_t set = f.search( x + ( k % side + 0.5 ) / side, y + ( k / side + 0.5 ) / side, 4.0 / side, found[i] );
			if( !level ) sets[( (size_t)y * side + k / side ) * c.w * side + x * side + k % side] = set;
		}
	} );
	if( !level && settings.lampImageEdges > 0 ){		// and where two of them beside each other see different chains
		const int w = c.w * side, h = c.h * side;
		std::atomic<size_t> more( 0 );
		inParallel( todo.size(), threads, [&]( size_t i ){
			const int x = (int)( todo[i] % c.w ), y = (int)( todo[i] / c.w );
			size_t n = 0;
			for( int k = 0; k < side * side; k++ ){
				const int a = x * side + k % side, b = y * side + k / side;
				const uint64_t set = sets[(size_t)b * w + a];
				if( ( a > 0 && sets[(size_t)b * w + a - 1] != set ) || ( a + 1 < w && sets[(size_t)b * w + a + 1] != set )
					|| ( b > 0 && sets[(size_t)( b - 1 ) * w + a] != set ) || ( b + 1 < h && sets[(size_t)( b + 1 ) * w + a] != set ) )
					f.edges( ( a + 0.5 ) / side, ( b + 0.5 ) / side, 1.0 / side, settings.lampImageEdges, set, found[i], n );
				const double p[2] = { ( a + 0.5 ) / side, ( b + 0.5 ) / side }, right[2] = { ( a + 1.5 ) / side, p[1] }, down[2] = { p[0], ( b + 1.5 ) / side };
				if( a + 1 < w ) f.across( p, right, set, sets[(size_t)b * w + a + 1], 10, found[i], n );
				if( b + 1 < h ) f.across( p, down, set, sets[(size_t)( b + 1 ) * w + a], 10, found[i], n );
			}
			more += n;
		} );
		tried += more;
	}
	std::vector<Seed> seeds;
	for( const std::vector<Seed>& q : found ) seeds.insert( seeds.end(), q.begin(), q.end() );
	std::vector<size_t> had( pixels );
	for( size_t i = 0; i < pixels; i++ ) had[i] = have[i].size();

	boxes( seeds );
	std::fill( look.begin(), look.end(), 0 );
	for( int y = 0; y < c.h; y++ ) for( int x = 0; x < c.w; x++ ) if( have[(size_t)y * c.w + x].size() > had[(size_t)y * c.w + x] )
		for( int j = std::max( 0, y - 1 ); j <= std::min( c.h - 1, y + 1 ); j++ )
			for( int i = std::max( 0, x - 1 ); i <= std::min( c.w - 1, x + 1 ); i++ ) look[(size_t)j * c.w + i] = 1;
	}
	// and in each pixel for the chains of the pixels beside it that could make a dot there; once: such a chain may wander on over all of the glass, ever fainter
	{
		std::vector<std::vector<Seed> > bright( pixels );
		inParallel( pixels, threads, [&]( size_t i ){
			for( const Box& b : have[i] ){
				Seed s;
				s.lamp = b.lamp;  s.key = b.key;  s.bits = b.bits;  s.len = b.len;
				s.x[0] = b.at[0];  s.x[1] = b.at[1];
				s.heard = true;
				s.add = f.brings( b );
				if( s.add < lampimage::DOT / lampimage::SEEN * f.seen ) continue;
				bool has = false;
				for( Seed& q : bright[i] ) if( q.lamp == b.lamp && q.len == b.len && q.bits == b.bits && q.key == b.key ){ has = true;  q.add = std::max( q.add, s.add ); }
				if( !has ) bright[i].push_back( s );
			}
		} );
		std::vector<Seed> seeds;
		for( int y = 0; y < c.h; y++ ) for( int x = 0; x < c.w; x++ ){
			const size_t me = (size_t)y * c.w + x, was = seeds.size();
			for( int j = std::max( 0, y - 1 ); j <= std::min( c.h - 1, y + 1 ); j++ ) for( int i = std::max( 0, x - 1 ); i <= std::min( c.w - 1, x + 1 ); i++ )
				for( Seed s : bright[(size_t)j * c.w + i] ){
					bool has = false;
					for( const Box& q : have[me] ) has |= q.lamp == s.lamp && q.len == s.len && q.bits == s.bits && q.key == s.key;
					for( size_t k = was; k < seeds.size(); k++ ) if( seeds[k].lamp == s.lamp && seeds[k].len == s.len && seeds[k].bits == s.bits && seeds[k].key == s.key ){ has = true;  seeds[k].add = std::max( seeds[k].add, s.add ); }
					if( has ) continue;
					s.pixel = (int)me;
					seeds.push_back( s );
				}
		}
		boxes( seeds );
	}
	size_t points = 0, wholes = 0;
	lampImages.first.push_back( 0 );
	for( const std::vector<Box>& h : have ){
		for( const Box& b : h ){ lampImages.boxes.push_back( b );  points += b.count;  wholes += !b.count; }
		lampImages.first.push_back( (int)lampImages.boxes.size() );
	}
	if( lampImages.boxes.empty() ) return;
	lampImages.n = samples;
	lampImages.on = true;
	cerr << "lamp images: " << lampImages.boxes.size() - wholes << " boxes round a lamp seen through glass, " << points << " points (" << (double)points / pixels
		<< " a pixel), and " << wholes << " whole pixels, from " << tried << " film points, "
		<< std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;

	// --lamp-images-check N: what did the search miss? N x N random film points in each pixel at
	//  the glass, through every chain; those that end at a lamp outside its boxes stand for the
	//  finds the camera's paths will have there, each of them a possible dot
	const int check = settings.lampImageCheck;
	if( check < 1 ) return;
	struct Sum { double finds = 0.0, strong = 0.0, in = 0.0; };
	std::vector<Sum> sums( c.h );
	std::vector<std::string> where( c.h );
	inParallel( c.h, threads, [&]( size_t y ){
		std::vector<Seed> none;
		for( int x = 0; x < c.w; x++ ){
			bool near = false;
			for( int j = std::max( 0, (int)y - 1 ); j <= std::min( c.h - 1, (int)y + 1 ); j++ )
				for( int i = std::max( 0, x - 1 ); i <= std::min( c.w - 1, x + 1 ); i++ ) near |= glass[(size_t)j * c.w + i] != 0;
			if( !near ) continue;
			rngSeed( 0x7A3D915E, (uint64_t)y * c.w + x );
			double here = 0.0;
			for( int k = 0; k < check * check; k++ ){
				const double fx = x + ( k % check + randDouble() ) / check, fy = y + ( k / check + randDouble() ) / check;
				const std::function<void( const Land&, int )> meets = [&]( const Land& o, int l ){
					uint32_t bits;
					bool all;
					const double finds = samples * o.keep / ( check * check );
					if( lampImageDensity( (int)( x + y * c.w ), o.chain.key, o.chain.len, l, fx, fy, bits, all ) > 0.0 || all ){ sums[y].in += finds;  return; }
					sums[y].finds += finds;
					if( f.find( o, f.radiance[l] ) >= 10.0 * f.seen ){ sums[y].strong += finds;  here += finds; }
				};
				f.search( fx, fy, 0.0, none, &meets );
			}
			if( here > 0.0 ) where[y] += " (" + std::to_string( x ) + "," + std::to_string( y ) + "):" + std::to_string( here ).substr( 0, 5 );
		}
	} );
	Sum all;
	std::string list;
	for( int y = 0; y < c.h; y++ ){ all.finds += sums[y].finds;  all.strong += sums[y].strong;  all.in += sums[y].in;  list += where[y]; }
	cerr << "lamp images, check: camera finds a picture outside every box: " << all.finds << " that add over " << f.seen << " to their pixel, " << all.strong << " of them over " << 10.0 * f.seen
		<< "; in boxes and whole pixels " << all.in << ". The pixels of those " << all.strong << ":" << list << endl;
}

// the boxes' density at film point (x, y) of a pixel, chain and lamp; any: there is an entry, if only a whole pixel's
double Scene::lampImageDensity( int pixel, uint64_t key, int len, int light, double x, double y, uint32_t& bits, bool& any ) const {
	double sum = 0.0;
	any = false;
	for( int i = lampImages.first[pixel]; i < lampImages.first[pixel + 1]; i++ ){
		const Box& b = lampImages.boxes[i];
		if( b.key != key || b.len != len || b.lamp != light ) continue;
		bits = b.bits;
		if( !b.count ){ any = true;  continue; }
		if( b.holds( x, y ) ) sum += b.density();
	}
	return sum;
}

// the weight of a camera path along camDir that met light l by glass alone, the chain (key, len);
//  light: what it brings, for the report
double Scene::lampImageWeight( Light* l, const gmVector3& camDir, uint64_t key, int len, double time, double light ){
	const LampCam& c = lamp.cam;
	const mrt::mnee::D3 v = mrt::mnee::d3( camDir[0], camDir[1], camDir[2] );
	const double t = c.wr / dot( v, c.W );
	const double fx = ( dot( v, c.U ) * t - c.llu ) / c.ru, fy = ( dot( v, c.Vv ) * t - c.llv ) / c.rv;
	if( !( t > 0.0 && fx >= 0.0 && fy >= 0.0 && fx < c.w && fy < c.h ) ) return 1.0;
	int which = -1;
	for( size_t i = 0; i < lamp.lights.size(); i++ ) if( lamp.lights[i] == l ) which = (int)i;
	uint32_t bits = 0;
	bool whole = false;
	const double boxes = which < 0 ? 0.0 : lampImageDensity( (int)fx + (int)fy * c.w, key, len, which, fx, fy, bits, whole );
	Land o;
	Exit out;
	if( !( boxes > 0.0 ) || !meshChain( fx, fy, bits, len, time, o, &out ) || out.lamp != l || o.chain.key != key ){
		meshjoin::addTo( whole ? counts.whole : counts.missed, light );
		if( !whole ) counts.misses.fetch_add( 1, std::memory_order_relaxed );
		return 1.0;
	}
	meshjoin::addTo( counts.byCamera, light );
	counts.finds.fetch_add( 1, std::memory_order_relaxed );
	const double cam = lampImages.n * o.keep;
	return cam / ( cam + boxes );
}

// the light the boxes of a pixel bring
gmVector3 Scene::lampImagePixel( uint64_t seed, size_t pixel ){
	gmVector3 sum;
	for( int i = lampImages.first[pixel]; i < lampImages.first[pixel + 1]; i++ ){
		const Box& b = lampImages.boxes[i];
		if( !b.count ) continue;
		rngSeed( seed ^ 0x5D8E3A1B7C4F2069ULL, (uint64_t)i );
		const double u0 = randDouble(), v0 = randDouble();
		const gmVector3 Le = lampRadianceOf( lamp.lights[b.lamp] );
		uint64_t hits = 0;
		for( int k = 0; k < b.count; k++ ){
			// evenly spread (the R2 sequence, Roberts 2018), all shifted by one random step
			double u = u0 + k * 0.7548776662466927, v = v0 + k * 0.5698402909980532;
			u = 2.0 * ( u - floor( u ) ) - 1.0;
			v = 2.0 * ( v - floor( v ) ) - 1.0;
			const double x = b.c[0] + u * b.e[0][0] + v * b.e[1][0], y = b.c[1] + u * b.e[0][1] + v * b.e[1][1];
			if( !( x >= 0.0 && y >= 0.0 && x < lamp.cam.w && y < lamp.cam.h ) || (size_t)x + (size_t)y * lamp.cam.w != pixel ) continue;
			Land o;
			Exit out;
			if( !meshChain( x, y, b.bits, b.len, randDouble(), o, &out ) || out.lamp != lamp.lights[b.lamp] || o.chain.key != b.key ) continue;
			uint32_t bits;
			bool whole;
			const double boxes = lampImageDensity( (int)pixel, b.key, b.len, b.lamp, x, y, bits, whole );
			if( !( boxes > 0.0 ) ) continue;		// (b's own edge, rounded)
			const gmVector3 light( Le[0] * o.T[0], Le[1] * o.T[1], Le[2] * o.T[2] );
			sum += light / ( lampImages.n * o.keep + boxes );
			meshjoin::addTo( counts.byBoxes, ( light[0] + light[1] + light[2] ) / 3.0 / boxes );
			hits++;
		}
		counts.points.fetch_add( b.count, std::memory_order_relaxed );
		counts.hits.fetch_add( hits, std::memory_order_relaxed );
	}
	return sum;
}

void Scene::lampImageReport( void ){
	if( !lampImages.on ) return;
	const double n = lampImages.n, c = counts.byCamera / n, w = counts.whole / n, m = counts.missed / n, all = std::max( 1e-300, c + w + m );
	cerr << "lamp images: " << 100.0 * counts.hits / std::max<uint64_t>( 1, counts.points ) << "% of the boxes' points came to the lamp; the light in the boxes, unweighted: by the camera's paths "
		<< c << " (" << counts.finds << " finds), by the boxes " << counts.byBoxes << endl;
	cerr << "lamp images: of the lamps' light through glass alone " << 100.0 * c / all << "% is in boxes, " << 100.0 * w / all << "% in whole pixels, " << 100.0 * m / all << "% outside both (" << counts.misses << " finds)" << endl;
}
