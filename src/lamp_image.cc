// A lamp seen through glass alone: see lamp_image.h.

#include "scene.h"
#include "gpu/shared/glass_split.h"
#include "lamp_image.h"
#include "functions.h"
#include "rng.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <thread>

using std::cerr;
using std::endl;

lampimage::Counts lampimage::counts;
using lampimage::counts;

static inline double max3( const gmVector3& c ){ return std::max( c[0], std::max( c[1], c[2] ) ); }
static inline gmVector3 mul( const gmVector3& a, const gmVector3& b ){ return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] ); }

// which pixels get points, and how many
void Scene::buildLampImages( double samples, int threads ){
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
				glass[(size_t)y * c.w + x] = s && lampGlass( s );		// (a lamp before it: points that find nothing)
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
	lampImages.n = samples;
	lampImages.points = (int)std::min( (double)lampimage::MOST, std::max( 1.0, ceil( top / ( lampimage::LIMIT * pow( 2.0, -settings.exposure ) ) ) ) );
	lampImages.limit = top / lampImages.points;
	cerr << "lamp images: " << lampImages.pixels.size() << " pixels show glass; " << lampImages.points << " points in each, so that one find of a lamp brings at most "
		<< lampImages.limit << ", " << std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;
}

// every way from film point (fx, fy) through glass alone to a lamp, given to `found`: meshChain()'s
//  rules, but both ways on at every surface, each kept with the chance lampimage::share() of the light it
//  lets through. The weaker first: a way with n others waiting has at most 2^-n of
//  the light, and under FAINT at most one of the two goes on, so the list is short
void Scene::glassWays( double fx, double fy, double time, const std::function<void( const lampimage::Way& )>& found ){
	const double inf = std::numeric_limits<double>::infinity();
	const LampCam& c = lamp.cam;
	auto G = []( const mrt::mnee::D3& v ){ return gmVector3( v.x, v.y, v.z ); };
	struct At { gmVector3 from, d, T;  double k, p;  int len; } wait[24];
	int n = 0;
	At a;
	a.from = G( c.eye );
	a.d = G( c.U ) * ( c.llu + fx * c.ru ) + G( c.Vv ) * ( c.llv + fy * c.rv ) + G( c.W ) * c.wr;
	a.d = a.d / a.d.length();
	a.T = gmVector3( 1.0, 1.0, 1.0 );
	a.k = a.p = 1.0;  a.len = 0;
	for( ;; ){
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
				if( lamp.lights[l] == lit ) found( { (int)l, a.T, a.k } );
		}
		else if( s && lampGlass( s ) && a.len < lampimage::FAR ){
			gmVector3 nn = hit.getNormal();
			nn.normalize();
			const bool entering = dot( d, nn ) < 0.0;
			if( !entering ) nn = -nn;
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
				b.from = ray.get_p();
				b.len = was.len + 1;
				if( q && n < 24 ) wait[n++] = b;
				else if( !q ){ a = b;  on = true; }
			}
		}
		if( on ) continue;
		if( !n ) return;
		a = wait[--n];
	}
}

// the weight of a camera path along camDir that met a lamp by glass alone, by a way that k of the camera's
//  branches are expected to keep to and that lets T through (its brightest channel); light: what it brings, for the report
double Scene::lampImageWeight( const gmVector3& camDir, double k, double T, double light ){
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
	meshjoin::addTo( counts.byCamera, light );
	counts.finds.fetch_add( 1, std::memory_order_relaxed );
	// (mrt-197: n is the pixel's own count where blocks differ, blocks.h; the points ask the same pixel's)
	const double cam = byBlock.count( (size_t)fx + (size_t)fy * c.w, lampImages.n ) * k;
	return cam / ( cam + lampImages.points * lampimage::share( T ) );
}

// what a pixel's own points bring
gmVector3 Scene::lampImagePixel( uint64_t seed, size_t pixel ){
	gmVector3 sum;
	if( !lampImages.open[pixel] ) return sum;
	std::vector<gmVector3> Le;
	for( Light* l : lamp.lights ) Le.push_back( lampRadianceOf( l ) );
	rngSeed( seed ^ 0x5D8E3A1B7C4F2069ULL, (uint64_t)pixel );
	const double u0 = randDouble(), v0 = randDouble();
	const double px = (double)( pixel % lamp.cam.w ), py = (double)( pixel / lamp.cam.w );
	uint64_t hits = 0;
	double light = 0.0;
	for( int i = 0; i < lampImages.points; i++ ){
		// evenly spread (the R2 sequence, Roberts 2018), all shifted by one random step
		const double u = u0 + i * 0.7548776662466927, v = v0 + i * 0.5698402909980532;
		glassWays( px + u - floor( u ), py + v - floor( v ), randDouble(), [&]( const lampimage::Way& w ){
			const double own = lampImages.points * lampimage::share( max3( w.T ) );
			const gmVector3 E = mul( Le[w.lamp], w.T );
			sum += E / ( byBlock.count( pixel, lampImages.n ) * w.k + own );
			light += ( E[0] + E[1] + E[2] ) / 3.0 / own;
			hits++;
		} );
	}
	meshjoin::addTo( counts.byPoints, light );
	counts.hits.fetch_add( hits, std::memory_order_relaxed );
	return sum;
}

void Scene::lampImageReport( void ){
	if( !lampImages.on ) return;
	const double n = lampImages.n;
	cerr << "lamp images: the lamps' light through glass alone, unweighted: by the camera's paths " << counts.byCamera / n << " (" << counts.finds << " finds), by the points "
		<< counts.byPoints << " (" << counts.hits << "); in pixels without points " << counts.missed / n << " (" << counts.misses << " finds, " << counts.strong << " of them over the limit)" << endl;
}
