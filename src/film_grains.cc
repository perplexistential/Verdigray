// *****************************************************************************
//    file: film_grains.cc
// purpose: The Boolean film grain model (film_grains.h): Newson et al. 2017's
//          pixel-wise algorithm (their Algorithm 3 in IPOL), written for mray.
// *****************************************************************************
#include "film_grains.h"
#include "rng.h"
#include "tonemap.h"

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

void developFilm( std::vector<gmVector3>& img, int w, int h, const FilmGrainSettings& s, double exposureEV,
		uint64_t seed, uint64_t frame, int numThreads, const FilmSamples* samples ){
	// the exposure each layer received, in units of the speed h0 (see film_grains.h)
	std::vector<float> H( (size_t)w * h * 3 );
	const double gain = pow( 2.0, exposureEV ) / FILM_SPEED;
	for( size_t i = 0; i < (size_t)w * h; i++ )
		for( int layer = 0; layer < 3; layer++ )
			H[3 * i + layer] = (float)std::max( 0.0, img[i][layer] * gain );
	// mrt-96: the camera samples' exposure, cell by cell (film_grains.h): each pixel's
	//  cells scaled to the finished pixel by their mean (equal areas); an empty cell
	//  reads the pixel
	const int K = samples && samples->on() ? samples->K : 0, KK = K * K;
	std::vector<float> Hc( (size_t)w * h * KK * 3 );
	for( size_t i = 0; K > 0 && i < (size_t)w * h; i++ ){
		const float* c = &samples->cells[i * KK * 4];
		for( int layer = 0; layer < 3; layer++ ){
			double v[FILM_CELLS * FILM_CELLS], mean = 0.0;
			int filled = 0;
			for( int j = 0; j < KK; j++ ){
				v[j] = -1.0;
				if( !( c[4 * j + 3] > 0.0f ) ) continue;
				double x = c[4 * j + layer] / (double)c[4 * j + 3];
				if( samples->display ) x = tonemap::srgbDecode( gmVector3( x, x, x ) )[0];
				v[j] = std::max( 0.0, x );
				mean += v[j];
				filled++;
			}
			mean = filled ? mean / filled : 0.0;
			const double Hp = H[3 * i + layer];
			for( int j = 0; j < KK; j++ )
				Hc[( i * KK + j ) * 3 + layer] = (float)( v[j] < 0.0 || !( mean > 0.0 ) ? Hp : Hp * v[j] / mean );
		}
	}
	// the exposure at a point of the film (pixel units): the samples' cell it is in;
	//  without them (`image`), bilinear between pixel centres
	auto exposureAt = [&]( double x, double y, int layer ){
		if( K > 0 ){
			const int px = std::min( w - 1, std::max( 0, (int)floor( x ) ) ), py = std::min( h - 1, std::max( 0, (int)floor( y ) ) );
			const int cx = std::min( K - 1, std::max( 0, (int)floor( ( x - px ) * K ) ) );
			const int cy = std::min( K - 1, std::max( 0, (int)floor( ( y - py ) * K ) ) );
			return (double)Hc[( ( (size_t)py * w + px ) * KK + (size_t)cy * K + cx ) * 3 + layer];
		}
		const double fx = std::min( std::max( x - 0.5, 0.0 ), w - 1.0 ), fy = std::min( std::max( y - 0.5, 0.0 ), h - 1.0 );
		const int x0 = std::min( (int)fx, w - 2 < 0 ? 0 : w - 2 ), y0 = std::min( (int)fy, h - 2 < 0 ? 0 : h - 2 );
		const int x1 = std::min( x0 + 1, w - 1 ), y1 = std::min( y0 + 1, h - 1 );
		const double tx = fx - x0, ty = fy - y0;
		auto at = [&]( int xx, int yy ){ return (double)H[3 * ( xx + (size_t)yy * w ) + layer]; };
		return ( at( x0, y0 ) * ( 1 - tx ) + at( x1, y0 ) * tx ) * ( 1 - ty ) + ( at( x0, y1 ) * ( 1 - tx ) + at( x1, y1 ) * tx ) * ty;
	};

	const double mu = s.radius, sd = s.spread * s.radius;
	// log-normal radius (Newson: sigma_r = 0 is constant radius)
	const double logSig2 = sd > 0.0 ? log( 1.0 + sd * sd / ( mu * mu ) ) : 0.0;
	const double logSig = sqrt( logSig2 ), logMu = log( mu ) - 0.5 * logSig2;
	const double Er2 = sd > 0.0 ? exp( 2.0 * logMu + 2.0 * logSig2 ) : mu * mu;	// E[r^2]
	// the largest radius looked for (Newson: the 0.999 quantile)
	const double rMax = sd > 0.0 ? exp( logMu + 3.09 * logSig ) : mu;
	const double delta = 1.0 / ceil( 1.0 / rMax );		// cell size, whole cells per pixel
	// the emulsion: grains everywhere at the density that covers FILM_DMAX of the film
	//  when every one is developed; exp(-the expected grains in one cell)
	const double cellL = exp( -log( 1.0 / ( 1.0 - FILM_DMAX ) ) / ( M_PI * Er2 ) * delta * delta );
	const double sigmaF = 0.8;
	const double logDmax = log( 1.0 / ( 1.0 - FILM_DMAX ) );

	// the film's characteristic curve: the mean covered share C(H) for an even exposure H,
	//  1 - exp( -lambda0 pi E[ r^2 P(H, r) ] ), radii at 64 quantiles of their distribution
	//  (clamped at rMax, as the grains are); a table over log H to undo it (the scan)
	const int RQ = 64, HT = 1024;
	const double lhMin = log( 1e-6 ), lhMax = log( 64.0 );
	std::vector<double> rq( RQ ), curve( HT );
	for( int i = 0; i < RQ; i++ ){
		// the normal quantile by bisection on erfc (once per frame)
		const double p = ( i + 0.5 ) / RQ;
		double lo = -9.0, hi = 9.0;
		for( int it = 0; it < 80; it++ ){
			const double m = 0.5 * ( lo + hi );
			if( 0.5 * erfc( -m / sqrt( 2.0 ) ) < p ) lo = m;
			else hi = m;
		}
		rq[i] = sd > 0.0 ? std::min( exp( logMu + logSig * 0.5 * ( lo + hi ) ), rMax ) : mu;
	}
	for( int j = 0; j < HT; j++ ){
		const double Hj = exp( lhMin + ( lhMax - lhMin ) * j / ( HT - 1 ) );
		double e = 0.0;
		for( int i = 0; i < RQ; i++ ) e += rq[i] * rq[i] * ( 1.0 - exp( -Hj * rq[i] * rq[i] / Er2 ) );
		curve[j] = 1.0 - exp( -logDmax * e / RQ / Er2 );
	}
	// the shoulder: past 0.98 of the film's full cover the curve is too flat to read (C^-1
	//  would turn the grain's noise there into fireflies), so the scan clips, as a
	//  negative's densest part prints white
	const double cTop = 0.98 * FILM_DMAX;
	auto scanRaw = [&]( double c ){		// C^-1: the exposure a covered share c means
		if( c <= curve[0] ) return c / curve[0] * exp( lhMin );
		if( c >= curve[HT - 1] ) return exp( lhMax );
		const int j = (int)( std::upper_bound( curve.begin(), curve.end(), c ) - curve.begin() ) - 1;
		const double t = ( c - curve[j] ) / ( curve[j + 1] - curve[j] );
		return exp( lhMin + ( lhMax - lhMin ) * ( j + t ) / ( HT - 1 ) );
	};
	const double hTop = scanRaw( cTop );
	auto scan = [&]( double c ){ return c >= cTop ? hTop : scanRaw( c ); };

	uint64_t seedMix = seed ^ 0x6a09e667f3bcc909ULL;
	const uint64_t base = splitmix64( seedMix ) ^ ( frame * 0xbb67ae8584caa73bULL );

	// mrt-85: the film is rasterised. Each developed grain marks the points of an S x S
	//  grid per pixel that it covers; the enlarger's Gaussian then averages the grid.
	//  (Newson's pixel-wise algorithm draws N random points per pixel instead; with
	//  hundreds of grains under the filter, 64 points counted more noise than the grain
	//  made.) Bands of rows run in parallel, each with a margin of 3 sigma.
	const int S = 8, M = (int)ceil( 3.0 * sigmaF );
	const double inv2s2 = 1.0 / ( 2.0 * sigmaF * sigmaF );
	const int BAND = 16, bands = ( h + BAND - 1 ) / BAND;
	const int Wb = ( w + 2 * M ) * S;
	// the Gaussian's taps from a pixel's centre to the grid points M pixels either side
	const int T = ( 2 * M + 1 ) * S;
	std::vector<double> tap( T );
	for( int t = 0; t < T; t++ ){
		const double d = ( t + 0.5 ) / S - ( M + 0.5 );
		tap[t] = exp( -d * d * inv2s2 );
	}
	auto work = [&]( int first ){
		std::vector<unsigned char> bits;
		std::vector<double> hsum;
		for( int b = first; b < bands; b += numThreads ){
			const int y0 = b * BAND, y1 = std::min( h, y0 + BAND );
			const int Hb = ( y1 - y0 + 2 * M ) * S;
			const double ox = -M, oy = y0 - M;			// the grid's corner, pixel units
			bits.assign( (size_t)Wb * Hb, 0 );
			hsum.assign( (size_t)w * Hb, 0.0 );
			for( int layer = 0; layer < 3; layer++ ){
				std::fill( bits.begin(), bits.end(), 0 );
				const int64_t c0x = (int64_t)floor( ( ox - rMax ) / delta ), c1x = (int64_t)floor( ( ox + Wb / (double)S + rMax ) / delta );
				const int64_t c0y = (int64_t)floor( ( oy - rMax ) / delta ), c1y = (int64_t)floor( ( oy + Hb / (double)S + rMax ) / delta );
				for( int64_t cy = c0y; cy <= c1y; cy++ )
					for( int64_t cx = c0x; cx <= c1x; cx++ ){
						CellRng g( cellSeed( cx, cy, layer, base ) );
						const int count = g.poisson( cellL );
						for( int i = 0; i < count; i++ ){
							const double gx = ( cx + g.uniform() ) * delta, gy = ( cy + g.uniform() ) * delta;
							// the radius's two uniforms and the development's: always drawn, so the
							//  cell's grains stay the same
							const uint64_t ra = splitmix64( g.s ), rb = splitmix64( g.s ), rd = splitmix64( g.s );
							double r = mu;
							if( sd > 0.0 ){
								const double u1 = ( ( ra >> 11 ) + 1 ) * ( 1.0 / 9007199254740993.0 ), u2 = ( rb >> 11 ) * ( 1.0 / 9007199254740992.0 );
								r = std::min( exp( logMu + logSig * sqrt( -2.0 * log( u1 ) ) * cos( 2.0 * M_PI * u2 ) ), rMax );
							}
							// developed? one hit: the light the grain caught, over its area
							const double P = 1.0 - exp( -exposureAt( gx, gy, layer ) * r * r / Er2 );
							if( !( ( rd >> 11 ) * ( 1.0 / 9007199254740992.0 ) < P ) ) continue;
							// the grid points (centres ( X + 0.5 ) / S from the corner) inside the disc
							const double lx = ( gx - ox ) * S - 0.5, ly = ( gy - oy ) * S - 0.5, rs = r * S;
							const int X0 = std::max( 0, (int)ceil( lx - rs ) ), X1 = std::min( Wb - 1, (int)floor( lx + rs ) );
							const int Y0 = std::max( 0, (int)ceil( ly - rs ) ), Y1 = std::min( Hb - 1, (int)floor( ly + rs ) );
							for( int Y = Y0; Y <= Y1; Y++ ){
								const double dy = Y - ly;
								unsigned char* row = &bits[(size_t)Y * Wb];
								for( int X = X0; X <= X1; X++ ){
									const double dx = X - lx;
									if( dx * dx + dy * dy < rs * rs ) row[X] = 1;
								}
							}
						}
					}
				// the Gaussian, across: each grid row, at each pixel's centre
				for( int Y = 0; Y < Hb; Y++ ){
					const unsigned char* row = &bits[(size_t)Y * Wb];
					for( int x = 0; x < w; x++ ){
						const unsigned char* p = row + (size_t)x * S;		// grid column of pixel x - M
						double a = 0.0;
						for( int t = 0; t < T; t++ ) if( p[t] ) a += tap[t];
						hsum[(size_t)Y * w + x] = a;
					}
				}
				// and down
				double norm = 0.0;
				for( int t = 0; t < T; t++ ) for( int u = 0; u < T; u++ ) norm += tap[t] * tap[u];
				for( int y = y0; y < y1; y++ ){
					const int Ybase = ( y - y0 ) * S;			// grid row of pixel y - M
					for( int x = 0; x < w; x++ ){
						double a = 0.0;
						for( int t = 0; t < T; t++ ) a += tap[t] * hsum[(size_t)( Ybase + t ) * w + x];
						// scanned: the exposure this much silver means, back in the image's units
						img[x + (size_t)y * w][layer] = scan( a / norm ) * FILM_SPEED / pow( 2.0, exposureEV );
					}
				}
			}
		}
	};
	numThreads = std::max( 1, numThreads );
	std::vector<std::thread> th;
	for( int t = 0; t < numThreads; t++ ) th.emplace_back( work, t );
	for( auto& t : th ) t.join();
}
