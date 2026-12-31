// *************************************************************************
//    file: image_texture.cc
// purpose: image textures for UV mapping; see image_texture.h
// *************************************************************************

#include <atomic>
#include "image_texture.h"
#include "clock_log.h"
#include "file_stamp.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include "stb_image.h"		// the implementation is compiled in env.cc

// a stored channel value as 0..1. An 8-bit v is v * 257 / 65535 widened to 16 bits,
//  which is v / 255: one correctly rounded division of the same number either way
static inline float unit( uint8_t v ){ return v / 255.0f; }
static inline float unit( uint16_t v ){ return v / 65535.0f; }

void image_texture::StbFree::operator()( void* p ) const { stbi_image_free( p ); }

namespace {
struct CachedImage { std::shared_ptr<image_texture> image; filestamp::Stamp stamp; unsigned long long frame; };
std::map<std::string, CachedImage> cache;
std::mutex cacheLock;
unsigned long long cacheFrame = 0;
}

uint64_t image_texture::nextId( void ){
	static std::atomic<uint64_t> n( 0 );
	return ++n;
}

void image_texture::endFrame( void ){
	std::lock_guard<std::mutex> g( cacheLock );
	for( auto it = cache.begin(); it != cache.end(); )
		it = it->second.frame == cacheFrame ? std::next( it ) : cache.erase( it );
	cacheFrame++;
}

void image_texture::uses( const std::string& path ){
	std::lock_guard<std::mutex> g( cacheLock );
	const auto it = cache.find( path );
	if( it != cache.end() ) it->second.frame = cacheFrame;
}

std::shared_ptr<image_texture> image_texture::load( const std::string& path ){
	std::lock_guard<std::mutex> g( cacheLock );
	const filestamp::Stamp stamp = filestamp::of( path );
	auto it = cache.find( path );
	if( it != cache.end() && it->second.stamp == stamp ){
		it->second.frame = cacheFrame;
		return it->second.image;
	}

	clocklog::In timed( clocklog::pictures );
	int w = 0, h = 0, comp = 0;
	auto t = std::make_shared<image_texture>();
	// 16 bits per channel when the file has them (displacement maps do), else 8
	if( stbi_is_16_bit( path.c_str() ) )
		t->px16.reset( stbi_load_16( path.c_str(), &w, &h, &comp, 3 ) );
	else
		t->px8.reset( stbi_load( path.c_str(), &w, &h, &comp, 3 ) );
	if( !t->px8 && !t->px16 ){
		filestamp::miss( path, std::string( "picture: " ) + stbi_failure_reason() );
		return nullptr;
	}
	t->w = w;
	t->h = h;
	t->file = path;
	// the same picture under another name: that one is shared, here and on the card
	const auto twin = std::find_if( cache.begin(), cache.end(), [&]( const auto& c ){ return t->sameAs( *c.second.image ); } );
	std::cerr << "image texture '" << path << "': " << w << " x " << h << ", "
			  << comp << " channel(s) in the file, " << ( t->px16 ? 16 : 8 ) << " bits";
	if( twin != cache.end() ){
		t = twin->second.image;
		std::cerr << ", the same picture as '" << t->file << "'";
	}
	std::cerr << std::endl;
	cache[path] = CachedImage{ t, stamp, cacheFrame };
	return t;
}

std::shared_ptr<image_texture> image_texture::slopeMoments( const std::shared_ptr<image_texture>& normal ){
	if( !normal ) return nullptr;
	static std::map<uint64_t, std::weak_ptr<image_texture>> made;
	static std::mutex lock;
	std::lock_guard<std::mutex> g( lock );
	for( auto it = made.begin(); it != made.end(); ) it = it->second.expired() ? made.erase( it ) : std::next( it );
	auto it = made.find( normal->id );
	if( it != made.end() ) if( auto t = it->second.lock() ) return t;
	auto t = std::make_shared<image_texture>();
	t->w = normal->w;  t->h = normal->h;
	t->file = normal->file + " (slopes)";
	t->pxf.resize( (size_t)t->w * t->h * 3 );
	for( int y = 0; y < t->h; y++ )
		for( int x = 0; x < t->w; x++ ){
			const gmVector3 c = normal->texel( x, y );
			const double z = std::max( 0.1, 2.0 * c[2] - 1.0 );
			const double sx = -( 2.0 * c[0] - 1.0 ) / z, sy = -( 2.0 * c[1] - 1.0 ) / z;
			float* o = &t->pxf[( (size_t)y * t->w + x ) * 3];
			o[0] = (float)sx;  o[1] = (float)sy;  o[2] = (float)( sx * sx + sy * sy );
		}
	made[normal->id] = t;
	return t;
}

gmVector3 image_texture::texel( int x, int y ) const {
	x %= w; if( x < 0 ) x += w;
	y %= h; if( y < 0 ) y += h;
	const size_t i = ( (size_t)y * w + x ) * 3;
	if( !pxf.empty() ) return gmVector3( pxf[i], pxf[i + 1], pxf[i + 2] );
	if( px8 ){
		const uint8_t* p = &px8[i];
		return gmVector3( unit( p[0] ), unit( p[1] ), unit( p[2] ) );
	}
	const uint16_t* p = &px16[i];
	return gmVector3( unit( p[0] ), unit( p[1] ), unit( p[2] ) );
}

void image_texture::copyLevel( int l, size_t first, size_t n, float* out ) const {
	if( l > 0 ){
		const float* p = mips[l - 1].rgb.data() + first;
		std::copy( p, p + n, out );
	}
	else if( !pxf.empty() )
		std::copy( pxf.begin() + first, pxf.begin() + first + n, out );
	else if( px8 )
		for( size_t i = 0; i < n; i++ ) out[i] = unit( px8[first + i] );
	else
		for( size_t i = 0; i < n; i++ ) out[i] = unit( px16[first + i] );
}

TexelForm image_texture::texelForm( int l ) const {
	if( !pxf.empty() ) return TEXEL_FLOAT;
	return l == 0 && px8 ? TEXEL_BYTE : TEXEL_WORD;
}

void image_texture::packLevel( int l, size_t first, size_t n, unsigned char* out ) const {
	const size_t wide = texelForm( l );
	if( l > 0 && wide == TEXEL_WORD ){
		const float* p = mips[l - 1].rgb.data() + first;
		uint16_t* o = (uint16_t*)out;
		for( size_t i = 0; i < n; i++ ) o[i] = (uint16_t)std::lrint( std::min( 1.0f, std::max( 0.0f, p[i] ) ) * 65535.0 );
		return;
	}
	const void* p = l > 0 ? (const void*)mips[l - 1].rgb.data() : !pxf.empty() ? (const void*)pxf.data() : px8 ? (const void*)px8.get() : px16.get();
	memcpy( out, (const unsigned char*)p + first * wide, n * wide );
}

bool image_texture::sameAs( const image_texture& o ) const {
	if( w != o.w || h != o.h || !px8 != !o.px8 || !px16 != !o.px16 ) return false;
	const size_t n = (size_t)w * h * 3;
	return px8 ? !memcmp( px8.get(), o.px8.get(), n ) : !memcmp( px16.get(), o.px16.get(), n * 2 );
}

gmVector3 image_texture::sample( double u, double v ) const {
	// texel centres at (i + 0.5) / w; v flipped (row 0 is the top of the image)
	double x = u * w - 0.5, y = ( 1.0 - v ) * h - 0.5;
	if( !std::isfinite( x ) || !std::isfinite( y ) )
		return texel( 0, 0 );
	double fx = std::floor( x ), fy = std::floor( y );
	double tx = x - fx, ty = y - fy;
	// wrap the integer part first so huge UVs keep their precision
	long long ix = (long long)fx % w, iy = (long long)fy % h;
	int x0 = (int)ix, y0 = (int)iy;
	gmVector3 a = texel( x0, y0 ), b = texel( x0 + 1, y0 ),
			  c = texel( x0, y0 + 1 ), d = texel( x0 + 1, y0 + 1 );
	return ( a * ( 1 - tx ) + b * tx ) * ( 1 - ty ) + ( c * ( 1 - tx ) + d * tx ) * ty;
}

////////// texture filtering: the mip pyramid and EWA (pbrt-v4, util/mipmap.cpp) //////////

// One output row/column of an area-weighted box resample from n to m texels
//  (m < n): output i covers source [i n/m, (i+1) n/m); each source texel it
//  overlaps is weighted by the overlap, the weights summing to 1.
struct BoxTap{ int first; std::vector<double> wts; };
static std::vector<BoxTap> boxTaps( int n, int m ){
	std::vector<BoxTap> taps( m );
	const double r = (double)n / m;
	for( int i = 0; i < m; i++ ){
		const double a = i * r, b = ( i + 1 ) * r;
		int j0 = (int)std::floor( a ), j1 = std::min( n - 1, (int)std::ceil( b ) - 1 );
		taps[i].first = j0;
		for( int j = j0; j <= j1; j++ ){
			const double lo = std::max( a, (double)j ), hi = std::min( b, (double)( j + 1 ) );
			taps[i].wts.push_back( std::max( 0.0, hi - lo ) / r );
		}
	}
	return taps;
}

void image_texture::buildPyramid( void ) const {
	std::call_once( mipsOnce, [this]{
		int sw = w, sh = h;
		while( sw > 1 || sh > 1 ){
			const int dw = std::max( 1, sw / 2 ), dh = std::max( 1, sh / 2 );
			const std::vector<BoxTap> tx = boxTaps( sw, dw ), ty = boxTaps( sh, dh );
			// x, then y, in double. Output row y needs only source rows ty[y]: the rows
			//  resampled in x are kept in a window that slides down the image, not all at once
			//  (a 4K image's would be 200 MB, for each thread building one)
			size_t window = 1;
			for( const BoxTap& t : ty ) window = std::max( window, t.wts.size() );
			std::vector<double> tmp( window * dw * 3 );		// source row j at j % window
			std::vector<float> row( (size_t)sw * 3 );		// the source level's row
			auto resampleRow = [&]( int j ){
				copyLevel( (int)mips.size(), (size_t)j * sw * 3, row.size(), row.data() );
				double* out = &tmp[( j % window ) * dw * 3];
				for( int x = 0; x < dw; x++ ){
					double c[3] = { 0, 0, 0 };
					const BoxTap& t = tx[x];
					for( size_t k = 0; k < t.wts.size(); k++ ){
						const float* p = &row[( t.first + k ) * 3];
						for( int ch = 0; ch < 3; ch++ ) c[ch] += t.wts[k] * p[ch];
					}
					for( int ch = 0; ch < 3; ch++ ) out[x * 3 + ch] = c[ch];
				}
			};
			Level L;
			L.w = dw;  L.h = dh;
			L.rgb.resize( (size_t)dw * dh * 3 );
			int done = 0;		// source rows resampled so far
			for( int y = 0; y < dh; y++ ){
				const BoxTap& t = ty[y];
				for( const int end = t.first + (int)t.wts.size(); done < end; done++ ) resampleRow( done );
				for( int x = 0; x < dw; x++ ){
					double c[3] = { 0, 0, 0 };
					for( size_t k = 0; k < t.wts.size(); k++ ){
						const double* p = &tmp[( ( t.first + k ) % window * dw + x ) * 3];
						for( int ch = 0; ch < 3; ch++ ) c[ch] += t.wts[k] * p[ch];
					}
					for( int ch = 0; ch < 3; ch++ ) L.rgb[( (size_t)y * dw + x ) * 3 + ch] = (float)c[ch];
				}
			}
			mips.push_back( std::move( L ) );
			sw = dw;  sh = dh;
		}
	} );
}

double image_texture::least( void ) const {
	std::call_once( leastOnce, [this]{
		double v = 1.0;
		for( int y = 0; y < h; y++ ) for( int x = 0; x < w; x++ ) v = std::min( v, texel( x, y )[0] );
		leastValue = v;
	} );
	return leastValue;
}

gmVector3 image_texture::texelAt( int level, int x, int y ) const {
	if( level == 0 ) return texel( x, y );
	const Level& L = mips[level - 1];
	x %= L.w; if( x < 0 ) x += L.w;
	y %= L.h; if( y < 0 ) y += L.h;
	const float* p = &L.rgb[( (size_t)y * L.w + x ) * 3];
	return gmVector3( p[0], p[1], p[2] );
}

// pbrt-v4 MIPMap::EWA at one level; (s, t) in 0..1 image coordinates (t down),
//  the ellipse axes (ds0, dt0), (ds1, dt1) in the same units
gmVector3 image_texture::ewa( int level, double s, double t, double ds0, double dt0, double ds1, double dt1 ) const {
	const int nLevels = 1 + (int)mips.size();
	if( level >= nLevels )
		return texelAt( nLevels - 1, 0, 0 );
	const int lw = levelWidth( level ), lh = levelHeight( level );
	s = s * lw - 0.5;  t = t * lh - 0.5;
	ds0 *= lw;  dt0 *= lh;  ds1 *= lw;  dt1 *= lh;
	// the ellipse's implicit form, never thinner than a texel (the + 1)
	double A = dt0 * dt0 + dt1 * dt1 + 1;
	double B = -2 * ( ds0 * dt0 + ds1 * dt1 );
	double C = ds0 * ds0 + ds1 * ds1 + 1;
	const double invF = 1 / ( A * C - B * B * 0.25 );
	A *= invF;  B *= invF;  C *= invF;
	// its bounding box
	const double det = -B * B + 4 * A * C, invDet = 1 / det;
	const double uSqrt = std::sqrt( std::max( 0.0, det * C ) ), vSqrt = std::sqrt( std::max( 0.0, A * det ) );
	const int s0 = (int)std::ceil( s - 2 * invDet * uSqrt ), s1 = (int)std::floor( s + 2 * invDet * uSqrt );
	const int t0 = (int)std::ceil( t - 2 * invDet * vSqrt ), t1 = (int)std::floor( t + 2 * invDet * vSqrt );
	// Gaussian weights inside it (pbrt's MIPFilterLUT, alpha 2, computed instead of tabled)
	const double e2 = std::exp( -2.0 );
	gmVector3 sum;
	double sumW = 0;
	for( int it = t0; it <= t1; it++ ){
		const double tt = it - t;
		for( int is = s0; is <= s1; is++ ){
			const double ss = is - s;
			const double r2 = A * ss * ss + B * ss * tt + C * tt * tt;
			if( r2 < 1 ){
				const double wgt = std::exp( -2.0 * r2 ) - e2;
				sum += wgt * texelAt( level, is, it );
				sumW += wgt;
			}
		}
	}
	return sumW > 0 ? sum / sumW : texelAt( level, (int)std::floor( s + 0.5 ), (int)std::floor( t + 0.5 ) );
}

gmVector3 image_texture::filter( double u, double v, double dudx, double dvdx, double dudy, double dvdy ) const {
	auto sane = []( double d ){ return std::isfinite( d ) ? std::max( -1e8, std::min( 1e8, d ) ) : 0.0; };
	// image coordinates: t runs down the image (v up), so the v derivatives flip
	double ds0 = sane( dudx ), dt0 = -sane( dvdx ), ds1 = sane( dudy ), dt1 = -sane( dvdy );
	if( ds0 * ds0 + dt0 * dt0 < ds1 * ds1 + dt1 * dt1 ){
		std::swap( ds0, ds1 );  std::swap( dt0, dt1 );
	}
	const double major = std::sqrt( ds0 * ds0 + dt0 * dt0 );
	double minor = std::sqrt( ds1 * ds1 + dt1 * dt1 );
	if( minor * MAX_ANISO < major && minor > 0 ){
		const double sc = major / ( minor * MAX_ANISO );
		ds1 *= sc;  dt1 *= sc;  minor *= sc;
	}
	if( minor == 0 || !std::isfinite( u ) || !std::isfinite( v ) )
		return sample( u, v );
	buildPyramid();
	// wrap to [0, 1) (the image tiles); the lookups wrap texel indices too
	double s = u - std::floor( u ), t = ( 1.0 - v ) - std::floor( 1.0 - v );
	// the level whose texels are as wide as the minor axis (pbrt: L - 1 + log2(minor))
	const double lod = std::max( 0.0, std::log2( minor * std::max( w, h ) ) );
	const int il = (int)std::floor( lod );
	const double f = lod - il;
	const gmVector3 a = ewa( il, s, t, ds0, dt0, ds1, dt1 );
	if( f == 0 ) return a;
	return a * ( 1 - f ) + ewa( il + 1, s, t, ds0, dt0, ds1, dt1 ) * f;
}
