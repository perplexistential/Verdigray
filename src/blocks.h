// *****************************************************************************
//    file: blocks.h
// purpose: Camera samples where the grain is (mrt-197): one count for each block of SIDE x SIDE
//          pixels, fixed before the picture from a pilot that is not in it.
//
// The pilot is two pictures A and B of `half` samples a pixel, of the same method and of seeds
// of their own. Their difference is noise alone: Dammertz, Hanika, Keller and Lensch, "A
// Hierarchical Automatic Stopping Condition for Monte Carlo Global Illumination" (WSCG 2010),
// 2.1: "We compare two independently computed images with the same number of samples", a pixel's
// error |I - A| = |A - B| / 2 over sqrt( I ), and a block's the mean over its pixels: "it is not
// sufficient to look at the variation inside a single pixel". Two things differ from the paper:
//   - Its samples are the picture's own, and it goes on until the error is small. Here the counts
//     are fixed from A and B, which are thrown away. A pixel's value is then the plain mean of n
//     samples of its light whatever n the pilot gave it, since n was fixed before they were drawn
//     and they do not depend on the pilot: its mean is exact. (Samples that both decide and
//     are added bend the mean: Kirk and Arvo, "Unbiased Sampling Techniques for Image Synthesis",
//     SIGGRAPH 1991; the abstract and pbrt-v3 7.11's account of it are all that was read.)
//   - In the place of sqrt( I ), which the paper takes for the eye's answer to luminance, the
//     slope of this picture's own tone map (tonemap.h) at the pixel's mean: the difference in the
//     screen's steps of 255, which is what the picture's grain is judged in.
// A normal spread s has a mean |A - B| of 2 s / sqrt( pi x half ), so one sample's spread in a
// block is sqrt( pi x half ) / 2 x the mean of |A - B| there: s_b.
//
// A block takes the largest s of itself and the 8 around it: a grainy thing that reaches a few
// pixels into a calm block is lost in that block's mean. Then n_b = s_b^2 / tau^2, at least
// `least`, with the one tau for which the counts add up to the picture's passes x pixels: the same
// samples as without, every block at the same grain tau (in the screen's steps) or under it.
//
// How grain answers to the count. A pixel's variance has a part the camera's samples make, Vc,
// and a part the lamp paths make, Vl, whose number does not change. With the weights of
// gpu/shared/lamp.h a path's second moment is f^2 / (n pc + L pl) (n camera samples of density pc,
// L lamp paths of density pl), so at n = t x passes it is at most Vl + Vc / t, and falls at
// first exactly as Vc / t does. Vl stays: the counts even out the camera's grain only.
// *****************************************************************************

#ifndef BLOCKS_H
#define BLOCKS_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <gm.h>
#include "gpu/shared/blocks.h"

namespace blocks {

using mrt::blocks::SIDE;

// the pilot: samples a pixel in each of its two pictures. With the paper's two pictures a pixel gives one
//  difference whatever their size, and a block 64 of them; more samples only bring each nearer a normal spread.
//  At most a sixteenth of the picture's samples in all (halfOf); under 32 samples a pixel there is no pilot
const int HALF = 8;
inline int halfOf( int passes ){ return std::min( HALF, passes / 32 ); }
// the pilot's two seeds. Not the picture's own: a new seed for every frame of a film then leaves a still
//  scene's counts as they were, and no block's grain changes from frame to frame because its count did.
//  (A picture whose seed is one of them takes two others: the pilot's samples must not be the picture's)
inline uint64_t pilotSeed( int which, uint64_t picture ){
	const uint64_t a = 0x6D72742D31393741ULL, b = 0x6D72742D31393742ULL, s = which ? b : a;
	return picture == a || picture == b ? ~s : s;
}
// the fewest samples a block takes, as a share of the picture's: what the pilot did not meet in a block is
//  1 / LEAST times as bright in a sample there as without
const double LEAST = 0.25;

struct Table {
	bool on = false;			// off: every pixel takes the picture's own count
	int w = 0, h = 0;			// the picture
	int cols = 0, rows = 0;		// of blocks
	int passes = 0;				// the picture's passes: its samples a pixel without this, and with it in the mean
	std::vector<uint16_t> n;	// a block's samples a pixel

	int at( size_t pixel ) const { return n[mrt::blocks::blockOf( (int)( pixel % w ), (int)( pixel / w ), cols )]; }
	bool holds( size_t pixel ) const { return on && pixel < (size_t)w * h; }
	// THE count every weight uses. A pixel's samples over the picture's: the factor on the pixel's density Pc
	//  wherever camera samples are weighed against lamp paths or joins, whose number goes by `passes`
	//  (path.cc lampSeenAt; lamp_paths.cc shared(), the wax's way out, the lens joins both ways).
	//  Not asked by the joins through glass by a table (mesh_join.h), on neither side: the picture is made by
	//  passes (--merge) wherever counts differ, and there they are off
	double share( size_t pixel ) const { return holds( pixel ) ? (double)at( pixel ) / passes : 1.0; }
	// n in the density of a lamp seen through glass alone (lamp_image.cc): a pixel's samples (off: `other`).
	//  In the pilot it is the picture's count (weighAs): the points' number is the picture's, and the pilot is to
	//  show the camera's grain under the picture's weights, not under those of its own few samples
	double weighAs = 0.0;
	double count( size_t pixel, double other ) const { return !holds( pixel ) ? other : weighAs > 0.0 ? weighAs : (double)at( pixel ); }

	void size( int W, int H, int P ){
		w = W;  h = H;  passes = P;
		cols = mrt::blocks::colsOf( W );  rows = mrt::blocks::colsOf( H );
	}
	// every block `count` samples
	void even( int W, int H, int P, int count ){
		size( W, H, P );
		n.assign( (size_t)cols * rows, (uint16_t)count );
		on = true;  weighAs = 0.0;
	}
	// pixels of block (bx, by)
	int pixelsOf( int bx, int by ) const {
		return ( std::min( w, ( bx + 1 ) * SIDE ) - bx * SIDE ) * ( std::min( h, ( by + 1 ) * SIDE ) - by * SIDE );
	}
	uint64_t samples( void ) const {
		uint64_t s = 0;
		for( int by = 0; by < rows; by++ ) for( int bx = 0; bx < cols; bx++ ) s += (uint64_t)n[(size_t)by * cols + bx] * pixelsOf( bx, by );
		return s;
	}
};

struct Report {
	double tau = 0.0;		// the grain every block above the least count is brought to, in the screen's steps
	double before = 0.0;	// the pilot's grain of the picture at its own count, mean of the blocks (their pixels)
	double after = 0.0;		// the same forecast with the counts
	double worst = 0.0;		// the largest block's grain at the picture's own count
	int least = 0, most = 0;	// counts
	double atLeast = 0.0;	// share of the pixels at the least count
	uint64_t samples = 0;
};

// one sample's spread in each block, in the screen's steps, from the pilot's two pictures A and B (linear, `half`
//  samples each): of the part a of A and b of B (the whole: A and B again; the camera's samples alone; the lamp
//  paths' alone), seen at the whole pictures' mean.
//  shown( c ): what the screen shows of linear c, in its steps of 255 (tonemap.h apply x 255)
template<class Shown>
inline std::vector<double> spreads( const Table& t, const std::vector<gmVector3>& A, const std::vector<gmVector3>& B,
		const std::vector<gmVector3>& a, const std::vector<gmVector3>& b, int half, Shown shown ){
	std::vector<double> s( (size_t)t.cols * t.rows, 0.0 );
	const double e = 1.0 / 64.0;		// the slope's step, of a - b: small beside the tone map's bends (no light is changed by it)
	for( int y = 0; y < t.h; y++ ) for( int x = 0; x < t.w; x++ ){
		const size_t i = (size_t)y * t.w + x;
		const gmVector3 m = ( A[i] + B[i] ) * 0.5, d = ( a[i] - b[i] ) * e;
		// (0 <= a <= A and 0 <= b <= B, so m - d and m + d are not under 0)
		const gmVector3 up = shown( m + d ), dn = shown( m - d );
		// the mean of the three channels, as the grain's tables take it
		const double v = fabs( ( up[0] - dn[0] ) + ( up[1] - dn[1] ) + ( up[2] - dn[2] ) ) / ( 3.0 * 2.0 * e );
		if( std::isfinite( v ) ) s[mrt::blocks::blockOf( x, y, t.cols )] += v;
	}
	const double k = sqrt( M_PI * half ) / 2.0;
	for( int by = 0; by < t.rows; by++ ) for( int bx = 0; bx < t.cols; bx++ ) s[(size_t)by * t.cols + bx] *= k / t.pixelsOf( bx, by );
	return s;
}

// How a block's variance answers to its count t (its samples over the picture's passes), over that at t = 1, where
//  sigma is the share of its variance at t = 1 that the camera's samples make and the rest the lamp paths', whose
//  number stays. DERIVED, and MEASURED on the wine (36 passes; every pixel 1/4, 1 and 4 times the count;
//  topics/verdigray-samples-by-block):
//    t <= 1: ( 1 - sigma ) + sigma / t. The weights of t = 1 kept: exact for them, and the balance heuristic is
//            not worse but for Veach's bound (1997, theorem 9.2). Measured at t = 1/4: 1.6 to 2.9, as this says.
//    t >= 1: 1 / ( ( 1 - sigma ) + sigma t ). Two makers of the same light, each weighed by the other's variance:
//            the camera's falls as 1 / t. Measured at t = 4: 0.32 to 0.52, this says 0.36 to 0.64.
//  The two meet at t = 1 with the same slope, -sigma: the slope the weights give there (the task's note).
inline double answer( double sigma, double t ){
	return t <= 1.0 ? ( 1.0 - sigma ) + sigma / t : 1.0 / ( ( 1.0 - sigma ) + sigma * t );
}

// The rule the counts are made by. MRT_BLOCK_RULE=0, 1, 2, for the checks
enum Rule {
	RULE_PLAIN = 0,		// n ~ s^2: every block to the same grain if all grain fell as 1 / n (Dammertz 2010's measure
						//  with a fixed budget). The lamp paths' grain does not, so it sends samples where they change little
	RULE_EVEN = 1,		// every block to the same grain by answer(): the count that brings s^2 answer( t ) to one level
	RULE_LEAST_SUM = 2	// the least summed variance of the picture for its budget: one more sample gains the same in
						//  every block, s^2 answer'( t ) alike (Neyman 1934's allocation, here with answer() for 1 / n)
};
// MEASURED (mrt-197, the wine at 480x270, 576 passes, seeds 8107 and 8108, no points, CPU and card alike): against
//  fixed counts, rule 2 takes the worst half-area's grain from 2.14 to 1.5 screen steps, the pear's darker half from
//  2.1 to 1.0, the dots from 41 to 15; the calm table and wall lose 3 to 10%; every area's mean holds. Rule 0 does less
//  in the glass (1.88), rule 1 is worse than fixed counts in the glass, the bottle and the wall
const Rule RULE = RULE_LEAST_SUM;
inline Rule ruleByEnv( Rule other ){
	const char* e = getenv( "MRT_BLOCK_RULE" );
	return e && e[0] >= '0' && e[0] <= '2' ? (Rule)( e[0] - '0' ) : other;
}

// the counts from the blocks' spreads (the whole `own`, the camera's samples' `cam`, the lamp paths' `lamp`): t.size() was called
inline Report allot( Table& t, const std::vector<double>& own, const std::vector<double>& cam, const std::vector<double>& lamp, double least, Rule rule ){
	const size_t N = (size_t)t.cols * t.rows;
	// of a block and the 8 around: the largest variance (a grainy thing that reaches a few pixels into a calm block
	//  is lost in that block's mean), and the camera's share of all nine's (576 pixels: good to 6%)
	std::vector<double> V( N, 0.0 ), sg( N, 1.0 );
	for( int by = 0; by < t.rows; by++ ) for( int bx = 0; bx < t.cols; bx++ ){
		double m = 0.0, c2 = 0.0, l2 = 0.0;
		for( int j = std::max( 0, by - 1 ); j <= std::min( t.rows - 1, by + 1 ); j++ )
			for( int i = std::max( 0, bx - 1 ); i <= std::min( t.cols - 1, bx + 1 ); i++ ){
				const size_t b = (size_t)j * t.cols + i;
				m = std::max( m, own[b] );  c2 += cam[b] * cam[b];  l2 += lamp[b] * lamp[b];
			}
		const size_t b = (size_t)by * t.cols + bx;
		V[b] = m * m;
		if( rule != RULE_PLAIN && c2 + l2 > 0.0 ) sg[b] = c2 / ( c2 + l2 );
	}
	const int lo = std::max( 1, (int)ceil( least * t.passes ) ), hi = 65535;
	const uint64_t all = (uint64_t)t.w * t.h * t.passes;
	// a block's count over the passes at the rule's one number a, with which it grows.
	//  RULE_EVEN (RULE_PLAIN: sigma = 1): V answer( t ) = 1 / a. RULE_LEAST_SUM: -V answer'( t ) = 1 / a
	auto shareOf = [&]( double a, size_t b ) -> double {
		const double v = V[b], sig = sg[b];
		if( !( v > 0.0 ) || !( sig > 0.0 ) ) return 0.0;		// (nothing the camera's count changes)
		if( rule == RULE_LEAST_SUM ){
			const double r = sqrt( v * sig * a );
			return r <= 1.0 ? r : ( r - ( 1.0 - sig ) ) / sig;
		}
		const double q = 1.0 / ( a * v );
		return q >= 1.0 ? sig / ( q - ( 1.0 - sig ) ) : ( 1.0 / q - ( 1.0 - sig ) ) / sig;
	};
	auto countOf = [&]( double a, size_t b ){ return (int)std::min( (double)hi, std::max( (double)lo, floor( shareOf( a, b ) * t.passes + 0.5 ) ) ); };
	auto total = [&]( double a ){
		uint64_t sum = 0;
		for( int by = 0; by < t.rows; by++ ) for( int bx = 0; bx < t.cols; bx++ ) sum += (uint64_t)countOf( a, (size_t)by * t.cols + bx ) * t.pixelsOf( bx, by );
		return sum;
	};
	double top = 0.0;
	for( double v : V ) top = std::max( top, v );
	Report r;
	t.n.assign( N, (uint16_t)t.passes );
	t.on = true;  t.weighAs = 0.0;
	if( top > 0.0 && lo < t.passes ){
		// the largest a whose counts do not pass `all`
		double a0 = 0.0, a1 = 1.0 / top;
		for( int i = 0; i < 200 && total( a1 ) <= all; i++ ){ a0 = a1;  a1 *= 2.0; }
		if( total( a1 ) > all ) for( int i = 0; i < 100; i++ ){
			const double a = 0.5 * ( a0 + a1 );
			if( total( a ) <= all ) a0 = a; else a1 = a;
		}
		else a0 = a1;		// (every block that has any grain at the most a block may take)
		if( a0 > 0.0 ) for( size_t b = 0; b < N; b++ ) t.n[b] = (uint16_t)countOf( a0, b );
		r.tau = a0 > 0.0 && rule != RULE_LEAST_SUM ? 1.0 / sqrt( a0 * t.passes ) : 0.0;
	}
	// (no grain anywhere, or no room under the picture's count: the picture's count everywhere)
	r.least = hi;
	uint64_t pix = 0, low = 0;
	for( int by = 0; by < t.rows; by++ ) for( int bx = 0; bx < t.cols; bx++ ){
		const size_t b = (size_t)by * t.cols + bx;
		const int p = t.pixelsOf( bx, by ), n = t.n[b];
		r.least = std::min( r.least, n );  r.most = std::max( r.most, n );
		if( n <= lo ) low += p;
		pix += p;
		const double at1 = own[b] / sqrt( (double)t.passes );
		r.before += p * at1;
		r.after += p * at1 * sqrt( answer( sg[b], (double)n / t.passes ) );
		r.worst = std::max( r.worst, at1 );
	}
	r.before /= pix;  r.after /= pix;
	r.atLeast = (double)low / pix;
	r.samples = t.samples();
	return r;
}

// From the pilot's two pictures to the picture's counts in t, with the report; the CPU (mray.cc blockPilot) and the
//  card (gpu_host.cc) alike. pic: the whole pictures, byCam and byLamp: the camera's samples and the lamp paths alone.
//  Environment, for the checks: MRT_BLOCK_LEAST=X: the least count as a share of the picture's (LEAST);
//  MRT_BLOCK_OUT=F: the counts as a 16-bit PGM, a pixel a block, rows as the picture's; MRT_BLOCK_SPREADS=F: one
//  sample's spread in each block, in the screen's steps, 3 floats a block: the whole, the camera's, the lamp paths'
template<class Shown>
inline void fromPilot( Table& t, int W, int H, int passes, int half, const std::vector<gmVector3>* pic, const std::vector<gmVector3>* byCam,
		const std::vector<gmVector3>* byLamp, Shown shown, const char* who, double seconds ){
	double least = LEAST;
	{ const char* e = getenv( "MRT_BLOCK_LEAST" );  if( e && atof( e ) > 0.0 ) least = std::min( 1.0, atof( e ) ); }
	t.size( W, H, passes );
	const std::vector<double> whole = spreads( t, pic[0], pic[1], pic[0], pic[1], half, shown ),
		c = spreads( t, pic[0], pic[1], byCam[0], byCam[1], half, shown ), l = spreads( t, pic[0], pic[1], byLamp[0], byLamp[1], half, shown );
	if( const char* e = getenv( "MRT_BLOCK_SPREADS" ) ){
		FILE* f = fopen( e, "wb" );
		if( f ){
			for( size_t b = 0; b < whole.size(); b++ ){ const float v[3] = { (float)whole[b], (float)c[b], (float)l[b] };  fwrite( v, sizeof( float ), 3, f ); }
			fclose( f );
		}
		else std::cerr << "MRT_BLOCK_SPREADS: cannot write " << e << std::endl;
	}
	const Rule rule = ruleByEnv( RULE );
	const Report r = allot( t, whole, c, l, least, rule );
	std::cerr << who << ": a pilot of 2 x " << half << " samples a pixel, " << seconds << " s; rule " << (int)rule << "; " << t.cols << " x " << t.rows << " blocks of " << (int)SIDE
		<< " pixels take " << r.least << " to " << r.most << " samples a pixel, " << (double)r.samples / ( (double)W * H ) << " in the mean (" << passes
		<< " without); " << r.atLeast << " of the pixels at the least" << std::endl;
	std::cerr << who << ": forecast grain in the screen's steps, mean of the blocks: " << r.before << " with " << passes << " everywhere (worst block "
		<< r.worst << "), " << r.after << " with these counts, by answer(); the level " << r.tau << std::endl;
	if( const char* e = getenv( "MRT_BLOCK_OUT" ) ){
		FILE* f = fopen( e, "wb" );
		if( f ){
			fprintf( f, "P5\n%d %d\n65535\n", t.cols, t.rows );
			for( uint16_t v : t.n ){ const unsigned char b[2] = { (unsigned char)( v >> 8 ), (unsigned char)( v & 255 ) };  fwrite( b, 1, 2, f ); }
			fclose( f );
		}
		else std::cerr << "MRT_BLOCK_OUT: cannot write " << e << std::endl;
	}
}
// MRT_BLOCK_EVEN=X, for the checks: no pilot, every pixel X times the picture's count in the picture's passes (how an
//  area's grain answers to the camera's count alone). True: t is set
inline bool evenByEnv( Table& t, int W, int H, int passes, const char* who ){
	const char* e = getenv( "MRT_BLOCK_EVEN" );
	if( !e || !( atof( e ) > 0.0 ) ) return false;
	const int c = std::max( 1, std::min( 65535, (int)floor( atof( e ) * passes + 0.5 ) ) );
	t.even( W, H, passes, c );
	std::cerr << who << ": no pilot (MRT_BLOCK_EVEN): every pixel takes " << c << " samples in " << passes << " passes" << std::endl;
	return true;
}
// MRT_BLOCK_BREAK=1, to see the light's check fail (CPU): the camera's side leaves the pixel's count out of its
//  weights and the lamp paths' side keeps it, so that the two no longer add up to 1
inline bool brokenByEnv( void ){ const char* e = getenv( "MRT_BLOCK_BREAK" );  return e && e[0] == '1'; }
// Off by default (the lead's decision of 2026-12-23: at the wine's grain and dots no count saved time, topics/verdigray-samples-
//  by-block): every pixel the picture's count as before mrt-197. MRT_BLOCKS=1 turns the part on (the pilot and the counts by block)
inline bool offByEnv( void ){ const char* e = getenv( "MRT_BLOCKS" );  return !( e && e[0] == '1' ); }

}	// namespace blocks

#endif
