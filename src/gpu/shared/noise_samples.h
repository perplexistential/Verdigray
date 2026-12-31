// *****************************************************************************
//    file: gpu/shared/noise_samples.h
// purpose: More camera samples where the picture is noisy: how many each pixel takes in
//          the next pass, one copy for the CPU (mray.cc) and the card (gpu_host.cc,
//          programs.cu). It asks nothing about materials, lamps or the scene.
//
// A picture is made in passes 0 .. N-1. In pass j pixel i takes m samples, 1 to Rule::most,
// and brings their MEAN; the picture is the plain mean of the
// passes. Two things keep that mean right, whatever m is:
//
//  1. The first sample of pass j is sample j of the picture, as without this rule. All others of a pixel, the extras, come
//     from ONE second sequence (extraSeed), each going on where the pixel's last one stopped, whatever pass that was in: so
//     they too are the first so many points of a sequence, spread evenly, none left out. (With a sequence for each s, point j
//     in pass j, a pixel skipped the points of the passes before s was switched on.) Every point of either sequence falls
//     evenly over pixel, shutter, lens and lamps, and all samples of a pass share its lamp paths, wavelengths and time where
//     merging gives a pass its own. So all m have the same expectation, and a pass brings the same light with m = 1 and m = 8.
//  2. A pixel's count comes from the pixels AROUND it, and only from the FIRST sample (s = 0) each of them took in
//     each pass (and the second, in the passes where all take one: pair()). Every pixel has random numbers of its own and always takes that sample, so what the rule reads
//     hangs neither on what the pixel itself has found nor on any count. (By its own finds: a pixel that has met its
//     bright spot asks for more samples just when its remaining strata hold less of that light, and the mean leans.
//     By all of its neighbours' samples: their number follows from its own finds a count before, and the same comes
//     back in small.) The light add() is given goes by the pixel its camera rays were SENT from: where a lens lets a
//     ray's wavelengths land in other pixels, a pixel's own find would else come back to it from there.
//     One thing in the rule sees the pixel itself: the picture's mean light M, one part in as many as there are pixels.
//
// Nothing is thrown away, clamped or blurred, and the lamp paths' weights stay: weights
// that add up to 1 are right with any number of samples, each maker averaged over its own.
//
// What it cannot do: noise the lamp paths bring themselves (their number a pass is fixed),
// and noise all of a pass's samples share (its wavelengths, its lamp paths' picks). So it asks for none there (mrt-223): in a few passes, fixed
// beforehand (pair()), every pixel takes two samples at least. The two share all that the pass shares, so their difference is only the noise that
// more samples lower. Its share of the whole is read around the pixel, and the count goes by that share. (Light through glass, seen by merging:
// 8 samples a pass left all the noise of the noisiest pixels, at four times the time.)
// *****************************************************************************

#ifndef MRT_NOISE_SAMPLES_H
#define MRT_NOISE_SAMPLES_H

#include <cstdint>

namespace mrt { namespace noise {

struct Rule {
	int   most  = 8;		// samples a pixel and pass; 1: off (at most MOST)
	float goal  = 0.03f;	// the grain a pixel may keep in the finished picture, as a share of its light
};
// counts are bytes. Two windows, 2 REACH + 1 and 2 FAR + 1 pixels wide, and the one that asks for more is heard: rare bright
//  points (one in ten pixels of a finished picture) are not in the small one until most passes are over
constexpr int MOST = 32, REACH = 2, FAR = 8;
constexpr int START = 2;			// passes before the first count (a power of two)
constexpr int PAIRS = 8;			// every so many passes, and in pass 1, two samples a pixel at least
constexpr float DARK = 0.1f;		// this share of M is added to a pixel's light: grain in the dark is seen less

#if defined( __CUDACC__ )
static __host__ __device__ __forceinline__
#else
static inline
#endif
uint64_t extraSeed( uint64_t seed ){		// the extras' sequence
	uint64_t x = seed + 0x9E3779B97F4A7C15ULL;		// (splitmix64)
	x = ( x ^ ( x >> 30 ) ) * 0xBF58476D1CE4E5B9ULL;
	x = ( x ^ ( x >> 27 ) ) * 0x94D049BB133111EBULL;
	return x ^ ( x >> 31 );
}

static inline int extrasMost( const Rule& r, int passes ){ return ( r.most - 1 ) * passes; }		// how many of them a pixel can take

}}	// namespace mrt::noise

#if !defined( __CUDACC__ )
#include <algorithm>
#include <cmath>
#include <vector>

namespace mrt { namespace noise {

// The counts. begin(), then for each pass: take samples( i ) in every pixel, then the light of each one's first (and where pair() the second) to add(),
// or idle() where asks() says that no later count hangs on it (the last passes).
//
// The noise of one sample, s2, is read from pairs of pixels side by side: D = A(i) - A(i + 1) of one pass, against the
// same D a pass before. An edge between the two is in both and goes out, and so, but for a colour edge, does what a whole pass
// shares (its wavelengths). What stays has the variance 4 s2.
// The counts change after 2, 4, 8, 16 ... passes and stay in between: 2^k passes from pass 2^k on are a set of points that
// lie evenly (sampling.h), and one count over them keeps it so.
// A count is share s2 / ( N goal^2 light^2 ), rounded up: with it in every pass the grain that samples can lower is `goal` in the finished pixel.
// share: that of s2 which two samples of one pass do not have in common, by the FAR window
struct Plan {
	Rule rule;
	int w = 0, h = 0, passes = 0, done = 0;
	std::vector<unsigned char> count;		// samples a pass, a pixel (samples() takes them)
	double taken = 0.0;						// samples so far, all pixels

	bool on() const { return w > 0; }
	bool asks() const {		// does the pass just made go into a count still to come?
		if( rule.most < 2 ) return false;
		int p = START;
		while( p <= done ) p *= 2;
		return p < passes;
	}
	bool pair() const { return ( done == 1 || ( done > 0 && done % PAIRS == 0 ) ) && asks(); }		// does the next pass take two in every pixel?
	int samples( size_t i ) const { return pair() ? std::max( 2, (int)count[i] ) : count[i]; }		// in the next pass
	void idle(){ taken += perPass() * count.size();  done++; }
	void begin( int width, int height, int numPasses, const Rule& r ){
		rule = r;
		rule.most = std::min( std::max( rule.most, 1 ), MOST );
		w = width;  h = height;  passes = numPasses;  done = 0;  taken = 0.0;
		const size_t n = (size_t)w * h;
		each = n;
		count.assign( n, 1 );  ones = n;
		diff.assign( 3 * n, 0.0f );
		var.assign( n, 0.0f );  light.assign( n, 0.0f );  own.assign( n, 0.0f );  whole.assign( n, 0.0f );  share.assign( n, 1.0f );
	}
	// at( i, rgb ): the light pixel i's first sample brought in this pass, whole, wherever it lands
	//  second: the same of its second sample, asked only where pair(). Returns true where the counts have changed
	template<class At, class At2> bool add( At at, At2 second ){
		const bool two = pair();
		float a[3], b[3];
		double root = 0.0;
		for( int y = 0; y < h; y++ ){
			read( at, (size_t)y * w, a );
			for( int x = 0; x < w; x++ ){
				const size_t i = x + (size_t)y * w;
				light[i] += ( a[0] + a[1] + a[2] ) / 3.0f;
				root += std::sqrt( (double)light[i] / ( done + 1 ) );
				if( two ){
					float s[3];
					read( second, i, s );
					for( int c = 0; c < 3; c++ ) own[i] += ( a[c] - s[c] ) * ( a[c] - s[c] ) / 6.0f;
				}
				if( x + 1 == w ) break;
				read( at, i + 1, b );
				double v = 0.0;
				for( int c = 0; c < 3; c++ ){
					const float d = a[c] - b[c];
					const double e = (double)d - diff[3 * i + c];
					v += e * e;
					diff[3 * i + c] = d;
					a[c] = b[c];
				}
				if( done > 0 ) var[i] += (float)( v / 3.0 );
				if( two ) whole[i] += (float)( v / 12.0 );
			}
		}
		idle();
		if( done < START || ( done & ( done - 1 ) ) || rule.most < 2 ) return false;
		root /= (double)w * h;
		decide( DARK * root * root );		// (M by the mean of roots: a few bright points do not move it)
		return true;
	}
	// what the passes to come hang on, to go on after a stop (pieces.h): put( p, bytes ), get( p, bytes ), false: no more. read(): after begin()
	template<class Put> bool write( Put put ) const {
		const int more = asks();
		return put( &done, sizeof done ) && put( &taken, sizeof taken ) && put( count.data(), count.size() )
			&& ( !more || ( put( diff.data(), diff.size() * sizeof( float ) ) && put( var.data(), var.size() * sizeof( float ) ) && put( light.data(), light.size() * sizeof( float ) )
				&& put( own.data(), own.size() * sizeof( float ) ) && put( whole.data(), whole.size() * sizeof( float ) ) ) );
	}
	template<class Get> bool read( Get get ){
		if( !get( &done, sizeof done ) || !get( &taken, sizeof taken ) || !get( count.data(), count.size() ) ) return false;
		for( unsigned char c : count ) if( c < 1 || c > rule.most ) return false;
		sumUp();
		return !asks() || ( get( diff.data(), diff.size() * sizeof( float ) ) && get( var.data(), var.size() * sizeof( float ) ) && get( light.data(), light.size() * sizeof( float ) )
			&& get( own.data(), own.size() * sizeof( float ) ) && get( whole.data(), whole.size() * sizeof( float ) ) );
	}
	double perPass() const {
		if( count.empty() ) return 0.0;
		return (double)( pair() ? each + ones : each ) / count.size();
	}		// samples a pixel in the next pass
	// the share of the pixels that take the most in the next pass, for the report
	double atMost() const {
		size_t n = 0;
		for( unsigned char c : count ) n += c >= rule.most;
		return count.empty() ? 0.0 : (double)n / count.size();
	}

private:
	size_t each = 0, ones = 0;				// the sum of the counts; how many are 1
	std::vector<float> diff;				// D of the last pass, 3 a pixel
	std::vector<float> var, light;			// sums over the passes: of ( D - D before )^2, of the light
	std::vector<float> own, whole, share;	// sums over the passes with pairs: s2 by the two samples, s2 by D; the first over the second around the pixel

	template<class At> static void read( At& at, size_t i, float* c ){
		at( i, c );
		if( !( std::isfinite( c[0] ) && std::isfinite( c[1] ) && std::isfinite( c[2] ) ) ) c[0] = c[1] = c[2] = 0.0f;
		for( int k = 0; k < 3; k++ ) c[k] = std::min( std::max( c[k], 0.0f ), 1e4f );		// (for the counts alone: a sum that slides loses the small ones beside larger)
	}
	void decide( double floor ){
		window( FAR, floor, false );
		window( REACH, floor, true );
		sumUp();
	}
	void sumUp(){
		each = ones = 0;
		for( unsigned char c : count ){ each += c;  ones += c == 1; }
	}
	// the count each pixel needs by the window of `reach` around it; more: only where it is higher than the one there
	void window( int reach, double floor, bool more ){
		struct Sum { double v = 0.0, l = 0.0, o = 0.0, t = 0.0; };
		std::vector<Sum> col( w );		// a column's sums over the window's rows
		auto row = [&]( int y, double sign ){
			const size_t o = (size_t)y * w;
			for( int x = 0; x < w; x++ ){ col[x].v += sign * var[o + x];  col[x].l += sign * light[o + x];  col[x].o += sign * own[o + x];  col[x].t += sign * whole[o + x]; }
		};
		for( int y = 0; y < std::min( reach, h ); y++ ) row( y, 1.0 );
		for( int y = 0; y < h; y++ ){
			if( y + reach < h ) row( y + reach, 1.0 );
			if( y - reach - 1 >= 0 ) row( y - reach - 1, -1.0 );
			const int rows = std::min( h - 1, y + reach ) - std::max( 0, y - reach ) + 1;
			const size_t o = (size_t)y * w;
			Sum s;
			auto side = [&]( int x, double sign ){ s.v += sign * col[x].v;  s.l += sign * col[x].l;  s.o += sign * col[x].o;  s.t += sign * col[x].t; };
			for( int x = 0; x < std::min( reach, w ); x++ ) side( x, 1.0 );
			for( int x = 0; x < w; x++ ){
				if( x + reach < w ) side( x + reach, 1.0 );
				if( x - reach - 1 >= 0 ) side( x - reach - 1, -1.0 );
				const int x0 = std::max( 0, x - reach ), x1 = std::min( w - 1, x + reach ), n = rows * ( x1 - x0 + 1 ) - 1;
				const int pairs = rows * ( std::min( w - 2, x1 ) - x0 + 1 ) - ( x < w - 1 ? 1 : 0 ) - ( x > 0 ? 1 : 0 );		// (pair i: pixels i and i + 1)
				// without the pixel's own light and the two pairs that hold it
				const size_t i = o + x;
				const double v = s.v - var[i] - ( x > 0 ? var[i - 1] : 0.0f );
				int m = 1;
				if( pairs > 0 && n > 0 ){
					if( reach == FAR ){
						const double t = ( s.t - whole[i] - ( x > 0 ? whole[i - 1] : 0.0f ) ) / pairs;
						share[i] = t > 0.0 ? (float)std::min( 1.0, std::max( 0.0, s.o - own[i] ) / n / t ) : 1.0f;
					}
					const double b = std::max( 0.0, s.l - light[i] ) / ( (double)n * done ) + floor, want = share[i] * v / ( 4.0 * pairs * ( done - 1 ) );
					const double unit = passes * (double)rule.goal * rule.goal * b * b;
					m = !( want > unit ) ? 1 : want >= unit * rule.most ? rule.most : (int)std::ceil( want / unit );
				}
				m = std::min( std::max( m, 1 ), rule.most );
				count[i] = (unsigned char)( more ? std::max( m, (int)count[i] ) : m );
			}
		}
	}
};

}}	// namespace mrt::noise
#endif

#endif
