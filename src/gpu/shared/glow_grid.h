// *****************************************************************************
//    file: gpu/shared/glow_grid.h
// purpose: where the glowing gas is, for rays aimed at it (mrt-167; Scene::gasAimed).
//          Each glowing volume has a
//          grid of cells, each with its share of the volume's glow. A point is drawn by
//          that share, but only its DIRECTION from x is kept, and all the glow along
//          the ray counts (Simon et al. 2017, "Line Integration for Rendering
//          Heterogeneous Emissive Volumes", 3.4; drawing cells by their glow: Villemin
//          & Hery 2013, "Practical Illumination from Flames"). Every point on the ray
//          gives that direction, so its density per solid angle is the integral of the
//          points' density x t^2 along the whole ray (their eq. 15), exact here, since
//          the density is constant in a cell.
//          The renderer's own code on both sides: R is double on the CPU, float on the GPU.
// *****************************************************************************

#ifndef MRT_GPU_GLOW_GRID_H
#define MRT_GPU_GLOW_GRID_H

#if defined( __CUDACC__ )
#  define MRT_GG __host__ __device__ __forceinline__
#else
#  define MRT_GG inline
#endif

namespace mrt {

struct GlowGrid {
	float lo[3], cell[3];	// the corner, a cell's sides
	int   n[3];				// cells along x, y, z
	float centre[3], r2;	// of the glow: its middle, its mean squared distance from there
	float power;			// all of it: the integral of sigma_t x Le (mean of R, G, B) x what gets out
	// n[1] + 1 running shares of the layers (y), then n[2] + 1 of each layer's rows (z), then
	//  n[0] + 1 of each row's cells (x)
	const float* cdf;
	const float* rho;		// each cell's density per volume, as drawn from cdf ([y][z][x])
};

namespace glow {

// the i with c[i] <= u < c[i + 1] of n, and how far u is between them
template<class R> MRT_GG int invert( const float* c, int n, R u, R& f ){
	int a = 0, b = n;
	while( b - a > 1 ){
		const int m = ( a + b ) / 2;
		if( (R)c[m] <= u ) a = m;
		else b = m;
	}
	const R w = (R)c[a + 1] - (R)c[a];
	f = w > 0 ? ( u - (R)c[a] ) / w : (R)0.5;
	f = f < 0 ? (R)0 : f > 1 ? (R)1 : f;
	return a;
}

// a volume's weight at x: its glow over its squared distance, so that a weak fire close by
//  is aimed at too
template<class R> MRT_GG R weightAt( const GlowGrid& g, const R x[3] ){
	const R a = x[0] - (R)g.centre[0], b = x[1] - (R)g.centre[1], c = x[2] - (R)g.centre[2];
	return (R)g.power / ( a * a + b * b + c * c + (R)g.r2 );
}

// the light the glow can send to x with nothing in the way, for f x cos = 1
template<class R> MRT_GG R reach( const GlowGrid* g, int n, const R x[3] ){
	R all = 0;
	for( int i = 0; i < n; i++ ) all += weightAt( g[i], x );
	return all;
}

// how often to send a ray that can bring about `est` when the path has found `found` already:
//  always, unless est is under PART of that. Sent with chance q it counts 1 / q times, so it
//  never brings much more than PART of what is there: no dot, and the mean is the same. PART
//  sets cost against grain, not light (0.03 to 1 tried: at 0.3 the candle's grain is as at
//  0.03, a campfire outshone by its embers takes 1.6 times the time of no aiming, not 2.6)
template<class R> MRT_GG R keep( R est, R found ){
	const R PART = (R)0.3, a = PART * found;
	return est < a ? est / a : (R)1;
}

// along o + t d (d unit), t > 0: each cell's rho and the stretch [t0 + s, t0 + e] of the ray in it, given to `each`
template<class R, class F> MRT_GG void walk( const GlowGrid& g, const R o[3], const R d[3], F& each ){
	const R BIG = (R)1e30;
	R t0 = 0, t1 = BIG;
	for( int k = 0; k < 3; k++ ){
		const R lo = (R)g.lo[k], hi = lo + (R)g.cell[k] * g.n[k];
		if( d[k] < (R)1e-12 && d[k] > (R)-1e-12 ){
			if( o[k] < lo || o[k] > hi ) return;
			continue;
		}
		R a = ( lo - o[k] ) / d[k], b = ( hi - o[k] ) / d[k];
		if( a > b ){ const R s = a;  a = b;  b = s; }
		if( a > t0 ) t0 = a;
		if( b < t1 ) t1 = b;
	}
	if( !( t0 < t1 ) || t1 >= BIG ) return;
	// from cell to cell; s: how far past t0 (small, so exact in floats too)
	const R end = t1 - t0;
	int   i[3], step[3];
	R     next[3], over[3];
	for( int k = 0; k < 3; k++ ){
		const R c = (R)g.cell[k], q = o[k] + d[k] * t0 - (R)g.lo[k];
		int j = (int)( q / c );
		i[k] = j < 0 ? 0 : j >= g.n[k] ? g.n[k] - 1 : j;
		if( d[k] < (R)1e-12 && d[k] > (R)-1e-12 ){ step[k] = 0;  next[k] = over[k] = BIG;  continue; }
		step[k] = d[k] > 0 ? 1 : -1;
		over[k] = c / ( d[k] > 0 ? d[k] : -d[k] );
		next[k] = ( ( i[k] + ( d[k] > 0 ? 1 : 0 ) ) * c - q ) / d[k];
	}
	R s = 0;
	for( int hops = g.n[0] + g.n[1] + g.n[2] + 3; hops > 0; hops-- ){
		const int k = next[0] < next[1] ? ( next[0] < next[2] ? 0 : 2 ) : ( next[1] < next[2] ? 1 : 2 );
		const R e = next[k] < end ? next[k] : end;
		if( e > s ){
			each.add( (R)g.rho[( i[1] * g.n[2] + i[2] ) * g.n[0] + i[0]], t0, s, e );
			s = e;
		}
		if( !( next[k] < end ) ) break;
		i[k] += step[k];
		if( i[k] < 0 || i[k] >= g.n[k] ) break;
		next[k] += over[k];
	}
}
// the integral of rho t^2 along the ray
template<class R> struct Squares {
	R sum;
	MRT_GG void add( R rho, R t0, R s, R e ){
		const R a = t0 + s, b = t0 + e;
		sum += rho * ( e - s ) * ( a * a + a * b + b * b ) / 3;
	}
};
template<class R> MRT_GG R along( const GlowGrid& g, const R o[3], const R d[3] ){
	Squares<R> q;
	q.sum = 0;
	walk( g, o, d, q );
	return q.sum;
}
// mrt-203: the integral of rho itself, and of rho t
template<class R> struct Column {
	R sum, first;
	MRT_GG void add( R rho, R t0, R s, R e ){
		const R part = rho * ( e - s );
		sum += part;
		first += part * ( t0 + (R)0.5 * ( s + e ) );
	}
};

// the density per solid angle of the direction d (unit) from x under draw()
template<class R> MRT_GG R pdf( const GlowGrid* g, int n, const R x[3], const R d[3] ){
	if( n == 1 ) return along( g[0], x, d );
	R sum = 0, all = 0;
	for( int i = 0; i < n; i++ ){
		const R w = weightAt( g[i], x );
		all += w;
		sum += w * along( g[i], x, d );
	}
	return all > 0 ? sum / all : (R)0;
}

// a point y of one volume: the layer, the row and the cell by their shares, and evenly in the cell
template<class R> MRT_GG void inside( const GlowGrid& G, R uy, R uz, R ux, R y[3] ){
	const int nx = G.n[0], ny = G.n[1], nz = G.n[2];
	R fx, fy, fz;
	const int j = invert( G.cdf, ny, uy, fy );
	const int k = invert( G.cdf + ( ny + 1 ) + j * ( nz + 1 ), nz, uz, fz );
	const int i = invert( G.cdf + ( ny + 1 ) + ny * ( nz + 1 ) + ( j * nz + k ) * ( nx + 1 ), nx, ux, fx );
	y[0] = (R)G.lo[0] + ( i + fx ) * (R)G.cell[0];
	y[1] = (R)G.lo[1] + ( j + fy ) * (R)G.cell[1];
	y[2] = (R)G.lo[2] + ( k + fz ) * (R)G.cell[2];
}

// mrt-203: a point the glow leaves, for a path from the gas (lamp_paths.h): the volume by its power, then inside(). And its
//  density per volume
template<class R> MRT_GG void start( const GlowGrid* g, int n, R pick, R uy, R uz, R ux, R y[3] ){
	R all = 0;
	for( int i = 0; i < n; i++ ) all += (R)g[i].power;
	R left = pick * all;
	int v = 0;
	for( ; v < n - 1; v++ ){
		if( left < (R)g[v].power ) break;
		left -= (R)g[v].power;
	}
	inside( g[v], uy, uz, ux, y );
}
template<class R> MRT_GG R startPdf( const GlowGrid* g, int n, const R y[3] ){
	R sum = 0, all = 0;
	for( int v = 0; v < n; v++ ){
		const GlowGrid& G = g[v];
		all += (R)G.power;
		int c[3];
		bool in = true;
		for( int k = 0; k < 3; k++ ){
			const R q = ( y[k] - (R)G.lo[k] ) / (R)G.cell[k];
			if( !( q >= 0 && q <= (R)G.n[k] ) ){ in = false;  break; }
			c[k] = (int)q < G.n[k] ? (int)q : G.n[k] - 1;
		}
		if( in ) sum += (R)G.power * (R)G.rho[( c[1] * G.n[2] + c[2] ) * G.n[0] + c[0]];
	}
	return all > 0 ? sum / all : (R)0;
}
// A path from the gas along the line through x and x + d (d unit) could have left any point of it on that side. So its
//  density per unit area across the line and steradian is the integral of startPdf's density along the line (times its
//  way's per steradian), in the place of a lamp's per area over its cosine (lamp.h ratio). x: the path's first vertex.
//  mean: how far from x the paths leave, on average
template<class R> MRT_GG R lineDensity( const GlowGrid* g, int n, const R x[3], const R d[3], R& mean ){
	R sum = 0, first = 0, all = 0;
	for( int v = 0; v < n; v++ ){
		Column<R> c;
		c.sum = c.first = 0;
		walk( g[v], x, d, c );
		const R w = (R)g[v].power;
		all += w;
		sum += w * c.sum;
		first += w * c.first;
	}
	mean = sum > 0 ? first / sum : (R)0;
	return all > 0 ? sum / all : (R)0;
}

// a point y in the glowing gas for a ray from x: the volume by pick, then the layer, the row
//  and the cell
template<class R> MRT_GG void draw( const GlowGrid* g, int n, const R x[3], R pick, R uy, R uz, R ux, R y[3] ){
	int v = 0;
	if( n > 1 ){
		R all = 0;
		for( int i = 0; i < n; i++ ) all += weightAt( g[i], x );
		R left = pick * all;
		for( ; v < n - 1; v++ ){
			const R w = weightAt( g[v], x );
			if( left < w ) break;
			left -= w;
		}
	}
	const GlowGrid& G = g[v];
	inside( G, uy, uz, ux, y );
}

} // namespace glow
} // namespace mrt

#endif
