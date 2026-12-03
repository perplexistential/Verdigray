// *****************************************************************************
//    file: bloom.cc
// purpose: Bloom and glare on the linear image (see bloom.h).
// *****************************************************************************

#include "bloom.h"

#include <algorithm>
#include <cmath>
#include <thread>

namespace {

struct Plane {					// RGB floats, interleaved, row 0 first
	int w, h;
	std::vector<float> v;
	Plane( int w_, int h_ ) : w( w_ ), h( h_ ), v( (size_t)w_ * h_ * 3, 0.0f ) {}
	float*       row( int y )		{ return &v[ (size_t)y * w * 3 ]; }
	const float* row( int y ) const	{ return &v[ (size_t)y * w * 3 ]; }
};

// work( y0, y1 ) over rows [0, n), split between numThreads threads
template<class F>
void parallelRows( int n, int numThreads, F work ){
	const int t = std::max( 1, std::min( numThreads, n ) );
	std::vector<std::thread> threads;
	for( int i = 1; i < t; i++ )
		threads.emplace_back( work, (int)( (long)n * i / t ), (int)( (long)n * ( i + 1 ) / t ) );
	work( 0, n / t );
	for( auto& th : threads )
		th.join();
}

// Separable Gaussian, in place; zero outside the plane.
void gaussianBlur( Plane& p, double sigma, int numThreads ){
	const int r = std::max( 1, (int)std::ceil( 3.0 * sigma ) );
	std::vector<float> k( 2 * r + 1 );
	double sum = 0.0;
	for( int i = -r; i <= r; i++ )
		sum += k[i + r] = (float)std::exp( -0.5 * i * i / ( sigma * sigma ) );
	for( float& x : k )
		x = (float)( x / sum );

	Plane tmp( p.w, p.h );
	parallelRows( p.h, numThreads, [&]( int y0, int y1 ){		// along the rows
		for( int y = y0; y < y1; y++ ){
			const float* s = p.row( y );
			float* d = tmp.row( y );
			for( int i = std::max( -r, 1 - p.w ); i <= std::min( r, p.w - 1 ); i++ ){
				const float wt = k[i + r];
				for( int j = 3 * std::max( 0, -i ); j < 3 * std::min( p.w, p.w - i ); j++ )
					d[j] += wt * s[j + 3 * i];
			}
		}
	} );
	parallelRows( p.h, numThreads, [&]( int y0, int y1 ){		// down the columns
		for( int y = y0; y < y1; y++ ){
			float* d = p.row( y );
			std::fill( d, d + 3 * p.w, 0.0f );
			for( int i = std::max( -r, -y ); i <= std::min( r, p.h - 1 - y ); i++ ){
				const float wt = k[i + r];
				const float* s = tmp.row( y + i );
				for( int j = 0; j < 3 * p.w; j++ )
					d[j] += wt * s[j];
			}
		}
	} );
}

// src reduced f x f (box mean; zero outside)
Plane reduced( const Plane& src, int f, int numThreads ){
	Plane small( ( src.w + f - 1 ) / f, ( src.h + f - 1 ) / f );
	parallelRows( small.h, numThreads, [&]( int y0, int y1 ){
		const float k = 1.0f / ( (float)f * f );
		for( int sy = y0; sy < y1; sy++ )
			for( int y = sy * f; y < std::min( ( sy + 1 ) * f, src.h ); y++ )
				for( int x = 0; x < src.w; x++ )
					for( int c = 0; c < 3; c++ )
						small.row( sy )[3 * ( x / f ) + c] += k * src.row( y )[3 * x + c];
	} );
	return small;
}

// out += weight x (small, enlarged f x f, bilinear)
void addEnlarged( Plane& out, const Plane& small, int f, float weight, int numThreads ){
	parallelRows( out.h, numThreads, [&]( int y0, int y1 ){
		for( int y = y0; y < y1; y++ ){
			const double v = ( y + 0.5 ) / f - 0.5;
			const int    j = (int)std::floor( v );
			const float  ty = (float)( v - j );
			const float* a = small.row( std::min( std::max( j, 0 ), small.h - 1 ) );
			const float* b = small.row( std::min( std::max( j + 1, 0 ), small.h - 1 ) );
			float* d = out.row( y );
			for( int x = 0; x < out.w; x++ ){
				const double u = ( x + 0.5 ) / f - 0.5;
				const int    i = (int)std::floor( u );
				const float  tx = (float)( u - i );
				const int    i0 = 3 * std::min( std::max( i, 0 ), small.w - 1 ),
							 i1 = 3 * std::min( std::max( i + 1, 0 ), small.w - 1 );
				for( int c = 0; c < 3; c++ ){
					const float lo = a[i0 + c] + tx * ( a[i1 + c] - a[i0 + c] ),
								hi = b[i0 + c] + tx * ( b[i1 + c] - b[i0 + c] );
					d[3 * x + c] += weight * ( lo + ty * ( hi - lo ) );
				}
			}
		}
	} );
}

// out += weight x (src blurred with a Gaussian of `sigma` pixels). A wide blur is
// done on a reduced copy, then scaled back up.
void addBlurred( Plane& out, const Plane& src, double sigma, float weight, int numThreads ){
	int f = 1;
	while( sigma / f >= 8.0 )
		f *= 2;
	Plane small = reduced( src, f, numThreads );
	// the box reduction and the bilinear enlargement blur by about f/2 themselves
	const double own = f > 1 ? 0.25 * f * f : 0.0;
	gaussianBlur( small, std::max( 0.5, std::sqrt( std::max( 0.0, sigma * sigma - own ) ) / f ), numThreads );
	addEnlarged( out, small, f, weight, numThreads );
}

// dst(p) += wt x src(p - (ox, oy)), bilinear, zero outside
void addShifted( Plane& dst, const Plane& src, double ox, double oy, float wt, int y0, int y1 ){
	const int   ix = (int)std::floor( -ox ), iy = (int)std::floor( -oy );
	const float tx = (float)( -ox - ix ),    ty = (float)( -oy - iy );
	for( int dy = 0; dy < 2; dy++ )
		for( int dx = 0; dx < 2; dx++ ){
			const float w = wt * ( dx ? tx : 1.0f - tx ) * ( dy ? ty : 1.0f - ty );
			if( w == 0.0f )
				continue;
			const int sx = ix + dx, sy = iy + dy;
			for( int y = std::max( y0, -sy ); y < std::min( y1, src.h - sy ); y++ ){
				const float* s = src.row( y + sy );
				float* d = dst.row( y );
				for( int j = 3 * std::max( 0, -sx ); j < 3 * std::min( src.w, src.w - sx ); j++ )
					d[j] += w * s[j + 3 * sx];
			}
		}
}

// out += weight x (src smeared along `angle`, tail exp(-t / len) for t >= 0 pixels).
// Pass k adds four taps 4^k pixels apart, so the passes together hold every
// t < 4^passes once, weighted a^t.
void addStreak( Plane& out, const Plane& src, double angle, double len, float weight, int numThreads ){
	const double dx = std::cos( angle ), dy = std::sin( angle ), a = std::exp( -1.0 / len );
	Plane cur = src;
	for( int step = 1; step < 5.0 * len; step *= 4 ){
		double wt[4], sum = 0.0;
		for( int s = 0; s < 4; s++ )
			sum += wt[s] = std::pow( a, (double)step * s );
		Plane next( src.w, src.h );
		parallelRows( src.h, numThreads, [&]( int y0, int y1 ){
			for( int s = 0; s < 4; s++ )
				addShifted( next, cur, dx * step * s, dy * step * s, (float)( wt[s] / sum ), y0, y1 );
		} );
		cur.v.swap( next.v );
	}
	for( size_t i = 0; i < out.v.size(); i++ )
		out.v[i] += weight * cur.v[i];
}

// the part of luminance Y above T, with a quadratic knee from T/2 to 3T/2
double aboveThreshold( double Y, double T ){
	const double k = 0.5 * T;
	if( Y <= T - k )	return 0.0;
	if( Y < T + k )		return ( Y - T + k ) * ( Y - T + k ) / ( 4.0 * k );
	return Y - T;
}

} // namespace

void applyBloomGlare( std::vector<gmVector3>& img, int w, int h, const BloomSettings& s,
		double exposure, int numThreads ){
	if( !s.on() || w <= 0 || h <= 0 )
		return;
	const double gain = std::pow( 2.0, exposure );

	Plane bright( w, h );
	parallelRows( h, numThreads, [&]( int y0, int y1 ){
		for( int y = y0; y < y1; y++ )
			for( int x = 0; x < w; x++ ){
				const gmVector3& c = img[ (size_t)y * w + x ];
				const double Y = gain * ( 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] );
				if( !std::isfinite( Y ) || Y <= 0.0 )
					continue;		// one NaN would spread over the whole image
				const double k = aboveThreshold( Y, s.bloomThreshold ) / Y;
				for( int ch = 0; ch < 3; ch++ )
					bright.row( y )[3 * x + ch] = (float)( k * std::max( 0.0, c[ch] ) );
			}
	} );

	Plane glow( w, h );
	if( s.bloom > 0.0 ){
		const int LAYERS = 5;
		for( int i = 0; i < LAYERS; i++ )
			addBlurred( glow, bright, s.bloomRadius * w / ( 1 << ( LAYERS - 1 - i ) ),
					(float)( s.bloom / LAYERS ), numThreads );
	}
	if( s.glare > 0.0 ){
		// streaks are soft: a wide image makes them on a reduced copy (about 640 wide)
		const int f = std::max( 1, w / 640 );
		const Plane src = reduced( bright, f, numThreads );
		Plane star( src.w, src.h );
		const double TILT = 15.0 * M_PI / 180.0;		// a level spike looks like a fault
		const double len = std::max( 1.0, 0.07 * w / f );	// the tail's 1/e length
		for( int i = 0; i < s.glareStreaks; i++ )
			addStreak( star, src, TILT + 2.0 * M_PI * i / s.glareStreaks, len,
					(float)( s.glare / s.glareStreaks ), numThreads );
		addEnlarged( glow, star, f, 1.0f, numThreads );
	}

	for( size_t i = 0; i < img.size(); i++ )
		for( int ch = 0; ch < 3; ch++ )
			img[i][ch] += glow.v[3 * i + ch];
}
