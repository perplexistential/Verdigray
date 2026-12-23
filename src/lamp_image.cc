// A lamp seen through glass alone: see lamp_image.h.

#include "scene.h"
#include "gpu/shared/glass_split.h"
#include "lamp_image.h"
#include "functions.h"
#include "rng.h"
#include "tonemap.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <thread>

using std::cerr;
using std::endl;

lampimage::Counts lampimage::counts;
using lampimage::counts;

static inline double max3( const gmVector3& c ){ return std::max( c[0], std::max( c[1], c[2] ) ); }
static inline double mean3( const gmVector3& c ){ return ( c[0] + c[1] + c[2] ) / 3.0; }
static inline gmVector3 mul( const gmVector3& a, const gmVector3& b ){ return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] ); }

// which pixels get points, and how many
void Scene::buildLampImages( double samples, int threads, bool mirror ){
	lampImages = lampimage::Table();
	if( !settings.lampImages || !lamp.on || lamp.lights.empty() ) return;
	if( lamp.cam.lens ){		// as the mesh join
		cerr << "lamp images: off (not with a lens or glare)" << endl;
		return;
	}
	const auto t0 = std::chrono::steady_clock::now();
	double top = 0.0;
	for( Light* l : lamp.lights ) top = std::max( top, max3( lampRadianceOf( l ) ) );
	if( !( top > 0.0 ) ) return;
	// mrt-193: by sharp mirror shares too (lamp_image.h), or, for the check, as before
	if( const char* e = getenv( "MRT_POINT_MIRROR" ) ) mirror = mirror && e[0] != '0';
	// with --gpu: as buildMeshJoin()
	struct Own {
		Accel*& a;
		bool made;
		~Own(){ if( made ){ delete a;  a = NULL; } }
	} own = { accel, !accel };
	if( own.made ) accel = makeAccel( defaultAccelName(), *getSurfaceList() );
	const LampCam& c = lamp.cam;
	auto G = []( const mrt::mnee::D3& v ){ return gmVector3( v.x, v.y, v.z ); };
	std::vector<char> glass( (size_t)c.w * c.h, 0 );
	std::atomic<int> next( 0 );
	auto rows = [&](){
		for( int y; ( y = next.fetch_add( 1 ) ) < c.h; ) for( int x = 0; x < c.w; x++ )
			for( int k = 0; k < lampimage::GRID * lampimage::GRID && !glass[(size_t)y * c.w + x]; k++ ){
				const double fx = x + ( k % lampimage::GRID + 0.5 ) / lampimage::GRID, fy = y + ( k / lampimage::GRID + 0.5 ) / lampimage::GRID;
				ray_t ray;
				ray.set_origin( G( c.eye ) );
				ray.set_dir( G( c.U ) * ( c.llu + fx * c.ru ) + G( c.Vv ) * ( c.llv + fy * c.rv ) + G( c.W ) * c.wr );
				hit_t hit;
				surface_t* s = checkIntersections( ray, 0.0, std::numeric_limits<double>::infinity(), hit, 0.5 );
				glass[(size_t)y * c.w + x] = s && ( lampGlass( s ) || ( mirror && lampImageMirror( s ) ) );		// (a lamp before it: points that find nothing)
			}
	};
	std::vector<std::thread> others;
	for( int i = 1; i < threads; i++ ) others.emplace_back( rows );
	rows();
	for( std::thread& t : others ) t.join();

	lampImages.open.assign( glass.size(), 0 );
	for( int y = 0; y < c.h; y++ ) for( int x = 0; x < c.w; x++ ){
		bool any = false;
		for( int j = std::max( 0, y - 1 ); j <= std::min( c.h - 1, y + 1 ); j++ )
			for( int i = std::max( 0, x - 1 ); i <= std::min( c.w - 1, x + 1 ); i++ ) any |= glass[(size_t)j * c.w + i] != 0;
		if( !any ) continue;
		lampImages.open[(size_t)y * c.w + x] = 1;
		lampImages.pixels.push_back( y * c.w + x );
	}
	if( lampImages.pixels.empty() ) return;
	lampImages.on = true;
	lampImages.mirror = mirror;
	lampImages.n = samples;
	lampImages.points = (int)std::min( (double)lampimage::MOST, std::max( 1.0, ceil( top / ( lampimage::LIMIT * pow( 2.0, -settings.exposure ) ) ) ) );
	// mrt-193: the cells (lamp_image.h). The three numbers, or the environment's for a sweep
	lampimage::Table& T = lampImages;
	int mark = lampimage::MARK;
	double part = lampimage::SHARE;
	if( const char* e = getenv( "MRT_POINT_CELLS" ) ){
		const int v = atoi( e );
		if( v == 1 || v == 2 || v == 4 || v == 8 ) T.cells = v;
		else cerr << "lamp images: MRT_POINT_CELLS=" << e << " is not 1, 2, 4 or 8: " << T.cells << ", as without it" << endl;
	}
	if( const char* e = getenv( "MRT_POINT_MARK" ) ){
		const int v = atoi( e );
		if( v >= 1 ) mark = v;
		else cerr << "lamp images: MRT_POINT_MARK=" << e << " is no count: " << mark << ", as without it" << endl;
	}
	if( const char* e = getenv( "MRT_POINT_SHARE" ) ){
		const double v = atof( e );
		if( v > 0.0 && v <= 1.0 ) part = v;
		else cerr << "lamp images: MRT_POINT_SHARE=" << e << " is not over 0 and at most 1: " << part << ", as without it" << endl;
	}
	// (all rounded up: no limit is over what it says)
	const int cc = T.cells * T.cells;
	T.full = ( T.points + cc - 1 ) / cc;
	T.points = T.full * cc;
	T.few = std::min( T.full, std::max( 1, (int)ceil( part * T.full ) ) );
	T.markEach = ( T.points + mark - 1 ) / mark;
	T.limit = top / T.points;
	cerr << "lamp images: " << T.pixels.size() << " pixels show glass; " << T.points << " points in each, so that one find of a lamp brings at most "
		<< T.limit << ", " << std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;
	cerr << "lamp images: a pixel is " << T.cells << " x " << T.cells << " cells: " << T.markEach << " marking points a pixel first (1 of " << mark << "), then " << T.full
		<< " points in a cell where one of them found a lamp or beside such a cell, " << T.few << " in any other (" << part << " of it; one find there at most "
		<< top / T.perPixel( false ) << ")" << endl;
}

// mrt-193 (lamp_image.h): the marking points. Before the first camera sample: its weight reads the marks
void Scene::markLampImages( uint64_t seed, int threads ){
	lampimage::Table& T = lampImages;
	if( !T.on ) return;
	const auto t0 = std::chrono::steady_clock::now();
	const LampCam& c = lamp.cam;
	const size_t cw = (size_t)c.w * T.cells, ch = (size_t)c.h * T.cells;
	counts.points = counts.rays = counts.markPoints = counts.markRays = 0;		// (this picture's)
	if( T.few == T.full ){		// every cell is full whatever its mark (MRT_POINT_SHARE=1): the points as before the cells, and no marking points
		T.marked.assign( cw * ch, 1 );
		counts.cellsMarked = lampimage::markedCells( T, T.marked, c.w );
		return;
	}
	T.marked.assign( cw * ch, 0 );
	std::atomic<int> next( 0 );
	std::atomic<uint64_t> rays( 0 );
	// (a row of pixels at a time: a point marks a cell of its own pixel, so no two threads write one cell)
	auto rows = [&](){
		uint64_t r = 0;
		for( int y; ( y = next.fetch_add( 1 ) ) < c.h; ) for( int x = 0; x < c.w; x++ ){
			const size_t pixel = (size_t)y * c.w + x;
			if( !T.open[pixel] ) continue;
			// random numbers of their own: neither the camera's nor those of the points that count (lampImagePixel)
			rngSeed( seed ^ 0xB7E151628AED2A6BULL, (uint64_t)pixel );
			const double u0 = randDouble(), v0 = randDouble();
			for( int i = 0; i < T.markEach; i++ ){
				// evenly spread over the pixel, as lampImagePixel's over a cell
				double u = u0 + i * 0.7548776662466927, v = v0 + i * 0.5698402909980532;
				u -= floor( u );  v -= floor( v );
				unsigned char& m = T.marked[( (size_t)x * T.cells + (size_t)( u * T.cells ) ) + ( (size_t)y * T.cells + (size_t)( v * T.cells ) ) * cw];
				r += glassWays( x + u, y + v, randDouble(), [&]( const lampimage::Way& w ){ if( max3( w.T ) > 0.0 ) m = 1; } );
			}
		}
		rays += r;
	};
	const RngState mine = tlsRng;		// (this thread's numbers stay as they were)
	std::vector<std::thread> others;
	for( int i = 1; i < threads; i++ ) others.emplace_back( rows );
	rows();
	for( std::thread& t : others ) t.join();
	tlsRng = mine;
	const uint64_t found = lampimage::markedCells( T, T.marked, c.w );
	lampimage::spread( T.marked, cw, ch );
	counts.cellsMarked = lampimage::markedCells( T, T.marked, c.w );
	counts.markPoints = (uint64_t)T.pixels.size() * T.markEach;
	counts.markRays = rays.load();
	cerr << "lamp images: " << counts.cellsMarked << " of " << T.pixels.size() * T.cells * T.cells << " cells marked (in " << found << " a marking point found a lamp, the others touch one), "
		<< std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;
}

// every way from film point (fx, fy) through glass alone to a lamp, given to `found`: meshChain()'s
//  rules, but both ways on at every surface, each kept with the chance lampimage::share() of the light it
//  lets through. The weaker first: a way with n others waiting has at most 2^-n of
//  the light, and under FAINT at most one of the two goes on, so the list is short.
//  Returns the rays it took (mrt-193, for the report)
//  mrt-193: and on by a sharp mirror share, one way (lamp_image.h)
int Scene::glassWays( double fx, double fy, double time, const std::function<void( const lampimage::Way& )>& found ){
	const double inf = std::numeric_limits<double>::infinity();
	const LampCam& c = lamp.cam;
	auto G = []( const mrt::mnee::D3& v ){ return gmVector3( v.x, v.y, v.z ); };
	struct At { gmVector3 from, d, T;  double k, p;  int len;  bool glass, mirror; } wait[24];		// glass, mirror: it has met one
	int n = 0;
	At a;
	a.from = G( c.eye );
	a.d = G( c.U ) * ( c.llu + fx * c.ru ) + G( c.Vv ) * ( c.llv + fy * c.rv ) + G( c.W ) * c.wr;
	a.d = a.d / a.d.length();
	a.T = gmVector3( 1.0, 1.0, 1.0 );
	a.k = a.p = 1.0;  a.len = 0;
	a.glass = a.mirror = false;
	for( int rays = 1; ; rays++ ){
		const double t0 = a.len ? gmEPSILON : 0.0;
		ray_t ray;
		ray.set_origin( a.from );
		ray.set_dir( a.d );
		hit_t hit;
		surface_t* s = checkIntersections( ray, t0, inf, hit, time );
		const gmVector3 d = ray.get_dir_norm();
		double t = s ? hit.getT() : inf, tl;
		bool front = false, on = false;
		Light* lit = tracedLights.empty() ? nullptr : nearestLight( a.from, d, t0, t, tl, front );
		if( lit ) t = tl;
		if( a.len ) for( Light* k : lightsInScene )
			if( !k->isTraced() && k->hitBy( a.from, d, tl ) && tl < t && k->emitsToward( a.from ) ){ lit = k;  front = false; }
		if( lit ){
			if( front && a.len ) for( size_t l = 0; l < lamp.lights.size(); l++ )
				if( lamp.lights[l] == lit ) found( { (int)l, a.T, a.k, a.mirror } );
		}
		else if( s && lampGlass( s ) && a.len < lampimage::FAR ){
			gmVector3 nn = hit.getNormal();
			nn.normalize();
			// mrt-193: the side by the true face, the way by the normal turned to the ray (lamp::glassWay)
			gmVector3 gface;
			const bool blended = glassFace( hit, nn, nn, gface );
			const bool entering = dot( d, gface ) < 0.0;
			if( dot( d, nn ) >= 0.0 ) nn = -nn;
			material* m = s->getMaterial();
			if( !entering ){
				const gmVector3 e = m->getRefractExtinction();
				a.T = mul( a.T, gmVector3( exp( -e[0] * t ), exp( -e[1] * t ), exp( -e[2] * t ) ) );
			}
			const double ior = m->getRefractIndex(), eta = entering ? 1.0 / ior : ior;
			const double ci = std::min( 1.0, -dot( d, nn ) ), s2 = eta * eta * std::max( 0.0, 1.0 - ci * ci );
			double F = 1.0, ct = 0.0;
			if( s2 < 1.0 ){
				ct = sqrt( 1.0 - s2 );
				const double rs = ( eta * ci - ct ) / ( eta * ci + ct ), rp = ( ci - eta * ct ) / ( ci + eta * ct );
				F = 0.5 * ( rs * rs + rp * rp );
			}
			const double w = max3( a.T ) / a.k, u = randDouble();
			const At was = a;
			// [0] the weaker way, followed now; [1] the other, which waits
			for( int q = 1; q >= 0; q-- ){
				const bool reflected = ( q == 0 ) == ( F <= 0.5 );
				const double share = reflected ? F : 1.0 - F;
				At b = was;
				b.T = b.T * share;
				b.p = lampimage::share( max3( b.T ) );
				if( !( q ? 1.0 - u < b.p / was.p : u < b.p / was.p ) || !( w > 0.0 ) ) continue;
				b.k = settings.glassSplit ? mrt::split::along( was.k, share, w, was.len ) : mrt::split::alongOne( was.k, share, w, was.len );
				b.d = reflected ? d + nn * ( 2.0 * ci ) : d * eta + nn * ( eta * ci - ct );
				const double l = b.d.length();
				if( !( l > gmEPSILON ) || !( b.k > 0.0 ) ) continue;
				b.d = b.d / l;
				if( blended && !mrt::lamp::glassWay( reflected, dot( d, gface ), dot( b.d, gface ) ) ) continue;
				b.from = ray.get_p();
				b.len = was.len + 1;
				b.glass = true;
				if( q && n < 24 ) wait[n++] = b;
				else if( !q ){ a = b;  on = true; }
			}
		}
		else if( s && lampImages.mirror && lampImageMirror( s ) && a.len < lampimage::FAR && settings.bounceLimit() > 0 ){
			// mrt-193: a sharp mirror share, as path.cc's bounce takes it (`c < pMirror`): R and the chance from
			//  the material's own colour, the reflection off the normal turned to the ray. (bounceLimit: with
			//  `max_bounces 0` the camera ends at every surface but glass)
			gmVector3 nn = hit.getNormal();
			nn.normalize();
			if( dot( nn, d ) > 0.0 ) nn = -nn;
			material* m = s->getMaterial();
			gmVector3 R = m->getReflect();
			for( int ch = 0; ch < 3; ch++ ) R[ch] = std::min( 1.0, std::max( 0.0, R[ch] ) );
			const gmVector3 base = settings.tonemap != TONEMAP_NONE ? tonemap::srgbDecode( m->getColor() ) : m->getColor();
			const double pick = mirrorPick( mean3( R ), mean3( mul( base, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) ) ) );
			At b = a;
			b.T = mul( a.T, R );
			b.p = lampimage::share( max3( b.T ) );
			// (the camera's throughput after the share, T R / ( k pick ), is what its roulette reads)
			b.k = lampimage::alongMirror( a.k, pick, max3( b.T ) / ( a.k * pick ), a.len, settings.glassSplit && a.glass );
			b.d = d - nn * ( 2.0 * dot( d, nn ) );
			const double l = b.d.length();
			// (kept with the chance share() gives, as a way at glass)
			if( randDouble() < b.p / a.p && b.k > 0.0 && l > gmEPSILON && dot( b.d, nn ) > 0.0 ){
				b.d = b.d / l;
				b.from = ray.get_p();
				b.len = a.len + 1;
				b.mirror = true;
				a = b;  on = true;
			}
		}
		if( on ) continue;
		if( !n ) return rays;
		a = wait[--n];
	}
}

// the weight of a camera path along camDir that met a lamp by glass alone, by a way that k of the camera's
//  branches are expected to keep to and that lets T through (its brightest channel); light: what it brings, for the report
//  mirror: by a sharp mirror share on the way (mrt-193: counted apart)
double Scene::lampImageWeight( const gmVector3& camDir, double k, double T, double light, bool mirror ){
	const LampCam& c = lamp.cam;
	const mrt::mnee::D3 v = mrt::mnee::d3( camDir[0], camDir[1], camDir[2] );
	const double t = c.wr / dot( v, c.W );
	const double fx = ( dot( v, c.U ) * t - c.llu ) / c.ru, fy = ( dot( v, c.Vv ) * t - c.llv ) / c.rv;
	if( !( t > 0.0 && fx >= 0.0 && fy >= 0.0 && fx < c.w && fy < c.h ) || !lampImages.open[(size_t)fx + (size_t)fy * c.w] ){
		meshjoin::addTo( counts.missed, light );
		counts.misses.fetch_add( 1, std::memory_order_relaxed );
		if( light > lampImages.n * lampImages.limit ) counts.strong.fetch_add( 1, std::memory_order_relaxed );
		return 1.0;
	}
	// (mrt-197: n is the pixel's own count where blocks differ, blocks.h; the points ask the same pixel's. The report
	//  divides the camera's sums by the picture's n, so a sample goes in at n over its pixel's own count: per)
	const double own = byBlock.count( (size_t)fx + (size_t)fy * c.w, lampImages.n ), cam = own * k, per = lampImages.n / own;
	meshjoin::addTo( mirror ? counts.byCameraM : counts.byCamera, light * per );
	( mirror ? counts.findsM : counts.finds ).fetch_add( 1, std::memory_order_relaxed );
	// mrt-193: against the points of the cell this sample fell into (the marks: markLampImages, before any sample)
	const int cells = lampImages.cells;
	const bool mark = lampImages.marked[(size_t)( fx * cells ) + (size_t)( fy * cells ) * ( (size_t)c.w * cells )] != 0;
	const double w = cam / ( cam + lampImages.perPixel( mark ) * lampimage::share( T ) );
	meshjoin::addTo( counts.camWeighed, light * w * per );
	return w;
}

// what a pixel's own points bring
gmVector3 Scene::lampImagePixel( uint64_t seed, size_t pixel ){
	gmVector3 sum;
	if( !lampImages.open[pixel] ) return sum;
	std::vector<gmVector3> Le;
	for( Light* l : lamp.lights ) Le.push_back( lampRadianceOf( l ) );
	rngSeed( seed ^ 0x5D8E3A1B7C4F2069ULL, (uint64_t)pixel );
	const size_t px = pixel % lamp.cam.w, py = pixel / lamp.cam.w;
	const int cells = lampImages.cells;
	uint64_t hits = 0, hitsM = 0, points = 0, rays = 0;
	double light = 0.0, lightM = 0.0, weighed = 0.0;		// (M: by a sharp mirror share, mrt-193)
	// mrt-193: cell by cell, each with the points its mark gives it
	for( int cy = 0; cy < cells; cy++ ) for( int cx = 0; cx < cells; cx++ ){
		const bool mark = lampImages.marked[( px * cells + cx ) + ( py * cells + cy ) * ( (size_t)lamp.cam.w * cells )] != 0;
		const int count = mark ? lampImages.full : lampImages.few;
		const double P = lampImages.perPixel( mark );
		const double u0 = randDouble(), v0 = randDouble();
		for( int i = 0; i < count; i++ ){
			// evenly spread over the cell (the R2 sequence, Roberts 2018), all shifted by one random step
			const double u = u0 + i * 0.7548776662466927, v = v0 + i * 0.5698402909980532;
			//  (with 1 cell: px + u - floor( u ), the film point of before the cells to the bit)
			rays += glassWays( ( px * cells + cx + u - floor( u ) ) / cells, ( py * cells + cy + v - floor( v ) ) / cells, randDouble(), [&]( const lampimage::Way& w ){
				const double own = P * lampimage::share( max3( w.T ) );
				const gmVector3 E = mul( Le[w.lamp], w.T );
				sum += E / ( byBlock.count( pixel, lampImages.n ) * w.k + own );
				weighed += ( E[0] + E[1] + E[2] ) / 3.0 / ( byBlock.count( pixel, lampImages.n ) * w.k + own );
				( w.mirror ? lightM : light ) += ( E[0] + E[1] + E[2] ) / 3.0 / own;		// (alone, the cell's points bring the mean of E / share: still the pixel's)
				( w.mirror ? hitsM : hits )++;
			} );
		}
		points += count;
	}
	meshjoin::addTo( counts.byPoints, light );
	meshjoin::addTo( counts.pointsWeighed, weighed );
	counts.hits.fetch_add( hits, std::memory_order_relaxed );
	if( hitsM ){
		meshjoin::addTo( counts.byPointsM, lightM );
		counts.hitsM.fetch_add( hitsM, std::memory_order_relaxed );
	}
	counts.points.fetch_add( points, std::memory_order_relaxed );
	counts.rays.fetch_add( rays, std::memory_order_relaxed );
	return sum;
}

void Scene::lampImageReport( void ){
	if( !lampImages.on ) return;
	const double n = lampImages.n;
	cerr << "lamp images: the lamps' light through glass alone, unweighted: by the camera's paths " << counts.byCamera / n << " (" << counts.finds << " finds), by the points "
		<< counts.byPoints << " (" << counts.hits << "); in pixels without points " << counts.missed / n << " (" << counts.misses << " finds, " << counts.strong << " of them over the limit)" << endl;
	// mrt-193: the ways that hold a sharp mirror share (not in the line above; the two agree in the mean)
	if( lampImages.mirror )
		cerr << "lamp images: the lamps' light by a sharp mirror share, with glass or without, unweighted: by the camera's paths " << counts.byCameraM / n << " (" << counts.findsM
			<< " finds), by the points " << counts.byPointsM << " (" << counts.hitsM << ")" << endl;
	else cerr << "lamp images: no points by a sharp mirror share (MRT_POINT_MIRROR=0): the camera's alone, as before" << endl;
	// mrt-193: what is in the picture, both kinds. The two weights add to 1 at every film point, so the sum is the light (the points' two unweighted sums together), for any marks
	cerr << "lamp images: the same with their weights: the camera's " << counts.camWeighed / n << " + the points' " << counts.pointsWeighed << " = " << counts.camWeighed / n + counts.pointsWeighed
		<< ", against " << counts.byPoints + counts.byPointsM << endl;
	// mrt-193: the cells. With every cell full (MRT_POINT_SHARE=1) the counting points are `all` and their rays the method's before the cells
	const lampimage::Table& T = lampImages;
	const double cellsAll = (double)T.pixels.size() * T.cells * T.cells, all = (double)T.pixels.size() * T.points, part = (double)T.few / T.full;
	const double marked = counts.cellsMarked / cellsAll;
	cerr << "lamp images: " << counts.cellsMarked << " of " << (uint64_t)cellsAll << " cells marked (" << marked << "); marking points " << counts.markPoints << " (" << counts.markRays
		<< " rays), counting points " << counts.points << " (" << counts.rays << " rays): " << ( counts.markPoints + counts.points ) / all << " of the " << (uint64_t)all
		<< " points of full cells; forecast, and of their rays (MRT_POINT_SHARE=1: its counting points'): " << counts.markPoints / all + part + marked * ( 1.0 - part )
		<< " (marking + share + marked x (1 - share))" << endl;
}
