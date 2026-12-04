// *****************************************************************************
//    file: lens.cc
// purpose: Chromatic aberration, vignetting and film grain (lens.h).
// *****************************************************************************
#include "lens.h"
#include "rng.h"

#include <algorithm>
#include <cmath>
#include <thread>

static gmVector3 bilinear( const std::vector<gmVector3>& img, int w, int h, double x, double y ){
	x = std::min( std::max( x, 0.0 ), w - 1.0 );
	y = std::min( std::max( y, 0.0 ), h - 1.0 );
	const int x0 = (int)x, y0 = (int)y;
	const int x1 = std::min( x0 + 1, w - 1 ), y1 = std::min( y0 + 1, h - 1 );
	const double fx = x - x0, fy = y - y0;
	return ( img[x0 + (size_t)y0*w] * ( 1 - fx ) + img[x1 + (size_t)y0*w] * fx ) * ( 1 - fy )
		 + ( img[x0 + (size_t)y1*w] * ( 1 - fx ) + img[x1 + (size_t)y1*w] * fx ) * fy;
}

void applyChromaticAberration( std::vector<gmVector3>& img, int w, int h, double s, int numThreads ){
	const std::vector<gmVector3> src = img;
	const double cx = 0.5 * ( w - 1 ), cy = 0.5 * ( h - 1 );
	auto rows = [&]( int first ){
		for( int y = first; y < h; y += numThreads )
			for( int x = 0; x < w; x++ ){
				const double dx = x - cx, dy = y - cy;
				// about two taps per pixel of red-blue separation
				const int half = std::min( 1 + (int)ceil( 2.0 * fabs( s ) * sqrt( dx*dx + dy*dy ) ), 48 );
				double sum[3] = { 0, 0, 0 }, norm[3] = { 0, 0, 0 };
				for( int i = -half; i <= half; i++ ){
					const double t = (double)i / half;		// -1 blue ... +1 red
					const double m = 1.0 / ( 1.0 + s * t );
					const gmVector3 c = bilinear( src, w, h, cx + dx * m, cy + dy * m );
					for( int ch = 0; ch < 3; ch++ ){
						const double d = ( t - ( 1 - ch ) ) / 0.45;
						const double wt = exp( -d * d );
						sum[ch] += wt * c[ch];
						norm[ch] += wt;
					}
				}
				img[x + (size_t)y*w] = gmVector3( sum[0] / norm[0], sum[1] / norm[1], sum[2] / norm[2] );
			}
	};
	std::vector<std::thread> workers;
	for( int t = 0; t < numThreads; t++ )
		workers.emplace_back( rows, t );
	for( auto& t : workers )
		t.join();
}

static double cos4( double tan2 ){ return 1.0 / ( ( 1.0 + tan2 ) * ( 1.0 + tan2 ) ); }

void applyVignette( std::vector<gmVector3>& img, int w, int h, const LensSettings& s, double halfDiagTan ){
	const double halfDiag2 = 0.25 * ( (double)w * w + (double)h * h );
	for( int y = 0; y < h; y++ )
		for( int x = 0; x < w; x++ ){
			const double dx = x + 0.5 - 0.5 * w, dy = y + 0.5 - 0.5 * h;
			const double r2 = ( dx*dx + dy*dy ) / halfDiag2;
			const double f = ( 1.0 - s.vignette + s.vignette * cos4( r2 ) )
				* ( 1.0 - s.naturalVignette + s.naturalVignette * cos4( r2 * halfDiagTan * halfDiagTan ) );
			img[x + (size_t)y*w] = img[x + (size_t)y*w] * f;
		}
}

FilmGrain::FilmGrain( int w, int h, double strength_, double size_, uint64_t seed, uint64_t frame )
	: strength( strength_ ), size( std::max( size_, 1.0 ) )
{
	cols = (int)( w / size ) + 2;
	const int rows = (int)( h / size ) + 2;
	lattice.resize( (size_t)cols * rows );
	uint64_t x = seed ^ 0x2545f4914f6cdd1dULL;
	x = splitmix64( x ) ^ ( frame * 0xd6e8feb86659fd93ULL );
	x = splitmix64( x );
	for( float& g : lattice ){
		const double u = ( ( splitmix64( x ) >> 11 ) + 1 ) * ( 1.0 / 9007199254740993.0 );
		const double v = ( splitmix64( x ) >> 11 ) * ( 1.0 / 9007199254740992.0 );
		g = (float)( sqrt( -2.0 * log( u ) ) * cos( 2.0 * M_PI * v ) );
	}
}

gmVector3 FilmGrain::apply( const gmVector3& c, int x, int y ) const {
	const double gx = x / size, gy = y / size;
	const int ix = (int)gx, iy = (int)gy;
	const double fx = gx - ix, fy = gy - iy;
	const double w00 = ( 1 - fx ) * ( 1 - fy ), w10 = fx * ( 1 - fy ), w01 = ( 1 - fx ) * fy, w11 = fx * fy;
	const size_t i = ix + (size_t)iy * cols;
	// divided by the weights' length, so the grain is as strong between lattice points as on them
	const double g = ( w00 * lattice[i] + w10 * lattice[i+1] + w01 * lattice[i+cols] + w11 * lattice[i+cols+1] )
		/ sqrt( w00*w00 + w10*w10 + w01*w01 + w11*w11 );
	const double L = std::min( 1.0, std::max( 0.0, 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] ) );
	const double d = strength * g * ( 0.25 + 0.75 * sqrt( 4.0 * L * ( 1.0 - L ) ) );
	gmVector3 r( c[0] + d, c[1] + d, c[2] + d );
	r.clamp( 0.0, 1.0 );
	return r;
}
