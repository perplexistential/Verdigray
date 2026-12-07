// *****************************************************************************
//    file: film_grains.cc
// purpose: The Boolean film grain model (film_grains.h): Newson et al. 2017's
//          pixel-wise algorithm (their Algorithm 3 in IPOL), written for mray.
// *****************************************************************************
#include "film_grains.h"
#include "rng.h"

#include <algorithm>
#include <cmath>
#include <thread>

namespace {

// a small counter-based generator: one per grid cell
struct CellRng {
	uint64_t s;
	explicit CellRng( uint64_t seed ) : s( seed ) {}
	double uniform( void ){ return ( splitmix64( s ) >> 11 ) * ( 1.0 / 9007199254740992.0 ); }
	double gauss( void ){
		const double u = ( ( splitmix64( s ) >> 11 ) + 1 ) * ( 1.0 / 9007199254740993.0 ), v = uniform();
		return sqrt( -2.0 * log( u ) ) * cos( 2.0 * M_PI * v );
	}
	// Poisson with mean m, L = exp(-m) (Knuth's product method; m is small here, under ~5)
	int poisson( double L ){
		int k = 0;
		double p = uniform();
		while( p > L && k < 1000 ){ k++;  p *= uniform(); }
		return k;
	}
};

// splitmix64 advances its argument: copy, then mix
inline uint64_t mix( uint64_t x ){ return splitmix64( x ); }
inline uint64_t cellSeed( int64_t cx, int64_t cy, int layer, uint64_t base ){
	uint64_t x = mix( base ^ ( (uint64_t)cx * 0x9e3779b97f4a7c15ULL ) );
	x = mix( x ^ ( (uint64_t)cy * 0xc2b2ae3d27d4eb4fULL ) );
	return mix( x ^ ( (uint64_t)layer * 0x165667b19e3779f9ULL ) );
}

}

void developFilm( std::vector<gmVector3>& img, int w, int h, const FilmGrainSettings& s,
		uint64_t seed, uint64_t frame, int numThreads ){
	const std::vector<gmVector3> src = img;
	const double mu = s.radius, sd = s.spread * s.radius;
	// log-normal radius (Newson: sigma_r = 0 is constant radius)
	const double logSig2 = sd > 0.0 ? log( 1.0 + sd * sd / ( mu * mu ) ) : 0.0;
	const double logSig = sqrt( logSig2 ), logMu = log( mu ) - 0.5 * logSig2;
	const double Er2 = sd > 0.0 ? exp( 2.0 * logMu + 2.0 * logSig2 ) : mu * mu;	// E[r^2]
	// the largest radius looked for (Newson: the 0.999 quantile)
	const double rMax = sd > 0.0 ? exp( logMu + 3.09 * logSig ) : mu;
	const double delta = 1.0 / ceil( 1.0 / rMax );		// cell size, whole cells per pixel
	const double uMax = 1.0 - 1e-4;
	const double sigmaF = 0.8;
	const int N = std::max( 1, s.samples );
	uint64_t seedMix = seed ^ 0x6a09e667f3bcc909ULL;
	const uint64_t base = splitmix64( seedMix ) ^ ( frame * 0xbb67ae8584caa73bULL );

	// per pixel and layer: exp(-the expected grains in one cell), from the pixel's value
	//  u (clamped as the film can hold it): lambda delta^2 = log(1 / (1 - u)) delta^2 / (pi E[r^2])
	std::vector<float> cellL( (size_t)w * h * 3 );
	for( size_t i = 0; i < (size_t)w * h; i++ )
		for( int layer = 0; layer < 3; layer++ ){
			const double u = std::min( std::max( src[i][layer], 0.0 ), uMax );
			cellL[3 * i + layer] = (float)exp( -log( 1.0 / ( 1.0 - u ) ) * delta * delta / ( M_PI * Er2 ) );
		}
	auto cellExp = [&]( int64_t cx, int64_t cy, int layer ){		// the cell's pixel's
		const int px = std::min( std::max( (int)floor( ( cx + 0.5 ) * delta ), 0 ), w - 1 );
		const int py = std::min( std::max( (int)floor( ( cy + 0.5 ) * delta ), 0 ), h - 1 );
		return (double)cellL[3 * ( px + (size_t)py * w ) + layer];
	};

	auto rows = [&]( int first ){
		for( int y = first; y < h; y += numThreads )
			for( int x = 0; x < w; x++ ){
				gmVector3 out;
				for( int layer = 0; layer < 3; layer++ ){
					// the film-plane points of this pixel: a fixed pattern per pixel and layer
					CellRng pr( cellSeed( x, y, layer + 16, base ) );
					int covered = 0;
					for( int k = 0; k < N; k++ ){
						const double fx = x + 0.5 + sigmaF * pr.gauss(), fy = y + 0.5 + sigmaF * pr.gauss();
						const int64_t c0x = (int64_t)floor( ( fx - rMax ) / delta ), c1x = (int64_t)floor( ( fx + rMax ) / delta );
						const int64_t c0y = (int64_t)floor( ( fy - rMax ) / delta ), c1y = (int64_t)floor( ( fy + rMax ) / delta );
						bool hit = false;
						for( int64_t cy = c0y; cy <= c1y && !hit; cy++ )
							for( int64_t cx = c0x; cx <= c1x && !hit; cx++ ){
								const double L = cellExp( cx, cy, layer );
								if( L >= 1.0 ) continue;		// u = 0: no grains
								CellRng g( cellSeed( cx, cy, layer, base ) );
								const int count = g.poisson( L );
								for( int i = 0; i < count; i++ ){
									const double gx = ( cx + g.uniform() ) * delta, gy = ( cy + g.uniform() ) * delta;
									// the radius's two uniforms are always drawn (the cell's grains stay
									//  the same), its log-normal worked out only for a grain within reach
									const uint64_t ra = splitmix64( g.s ), rb = splitmix64( g.s );
									const double dx = fx - gx, dy = fy - gy, d2 = dx * dx + dy * dy;
									if( d2 >= rMax * rMax ) continue;
									double r = mu;
									if( sd > 0.0 ){
										const double u1 = ( ( ra >> 11 ) + 1 ) * ( 1.0 / 9007199254740993.0 ), u2 = ( rb >> 11 ) * ( 1.0 / 9007199254740992.0 );
										r = std::min( exp( logMu + logSig * sqrt( -2.0 * log( u1 ) ) * cos( 2.0 * M_PI * u2 ) ), rMax );
									}
									if( d2 < r * r ){ hit = true;  break; }
								}
							}
						covered += hit;
					}
					out[layer] = (double)covered / N;
				}
				img[x + (size_t)y * w] = out;
			}
	};
	numThreads = std::max( 1, numThreads );
	std::vector<std::thread> th;
	for( int t = 0; t < numThreads; t++ ) th.emplace_back( rows, t );
	for( auto& t : th ) t.join();
}
