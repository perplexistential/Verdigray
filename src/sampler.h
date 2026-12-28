// *****************************************************************************
//    file: sampler.h
// purpose: Stratified samples across the samples of one pixel, plus the first-hit
//          AOVs (albedo, normal) the denoiser reads.
//
// Before this, every camera sample drew its lens point, its area-light shadow
// points and its SSS probe offsets independently, so 4 samples of a pixel could
// all land on one side of the lens or of the light. Here the k-th camera sample
// of a pixel takes point k of a 2D Sobol (0,2)-sequence, so together the pixel's
// samples cover the lens (or light) evenly: any 2^m of them that start at a
// multiple of 2^m are one per 2^m-th of the square, in every elementary stratum
// shape. (The adaptive pass's first 4 samples are such a block.)
//
// Each pixel and each "dimension" (lens, light 0, light 1, SSS, ...) gets its own
// random digital shift (XOR of the point's bits: keeps the strata, adds the
// jitter) and its own Owen scramble of the sample index (owenIndex), both hashed from
// --seed and the pixel. Nothing is drawn from the per-sample random stream, and the same
// seed gives the same image. Until mrt-156 the index was only XORed: the sequence is
// linear over GF(2), so every dimension was every other XOR a constant, a path's bounces
// were not independent, and in a Cornell box the noise stopped falling after 256 samples.
//
// Only the camera ray's first hit is stratified; reflection and refraction rays,
// and everything with --stratify off, sample as before.
// *****************************************************************************

#ifndef SAMPLER_H
#define SAMPLER_H

#include <cstdint>
#include <cmath>
#include <gm.h>
#include "rng.h"

struct PixelSampler {
	bool      stratify = false;	// --stratify on (the default)
	bool      even = false;		// `even_light_samples on`: no gaps between the samples' points (stratified2D)
	bool      primary  = false;	// shading the camera ray's first hit (set per sample)
	uint64_t  seed = 0, pixel = 0;
	int       k = 0;				// this camera sample's index in the pixel
	int       count = 1;			// samples per pixel (the scene's n x n)
	uint64_t  branch = 0;			// which branch of the path (gpu/shared/glass_split.h); 0: the path itself

	// first-hit AOVs of this sample, for the denoiser
	bool      hit = false;
	bool      ink = false;			// the first hit is NPR ink (hatching, stippling, edges)
	gmVector3 albedo, normal;
	double    filmX = 0.0, filmY = 0.0;	// where the camera sample hit the film, pixel units (mrt-96)
	// mrt-211: what samplePixel multiplies the path's light by (glare_aimed), and did the glare turn the ray far (lampimage::TURN_FAR): for lampImageReport
	double    glareW = 1.0;
	double    share = 1.0;			// this sample's part of its pixel's pass: 1 / the pixel's samples in it (noise_samples)
	bool      glareFar = false;

	bool strata( void ) const { return stratify && primary; }
};

extern thread_local PixelSampler pixSamp;

// sample dimensions: each gets its own scramble
enum { DIM_LENS = 1, DIM_SSS = 2, DIM_TIME = 3,
	// mrt-76: noise-target sampling's sub-pixel point, the camera's wavelength, the
	//  diffraction draw (the GPU's sampling.h has the same numbers)
	DIM_PIXEL = 4, DIM_CAMLAMBDA = 5, DIM_DIFFRACT = 6,
	// mrt-85: the camera's next-event estimation for the stars (a point on an emitter)
	DIM_STAR_A = 7, DIM_STAR_B = 8,
	// mrt-92: the veiling glare's draw (scatter or not, the angle, the azimuth), and its
	//  next-event estimation (a point on an emitter)
	DIM_GLARE = 9, DIM_GLARE_A = 10, DIM_GLARE_B = 11,
	// mrt-115: the hash behind the traced lens's pupil index scramble
	DIM_PUPIL_INDEX = 12,
	// mrt-186: the veiling glare's lamp rays, with glare_aimed
	DIM_GLARE_RAYS = 13,
	// ... and a point of the environment, with glare_sky
	DIM_GLARE_SKY = 14,
	DIM_LIGHT = 16 /* + light index */ };

inline uint32_t nextPow2( uint32_t x ){
	uint32_t p = 1;
	while( p < x ) p <<= 1;
	return p;
}

// 64 bits hashed from (seed, pixel, dim), and the path's branch
inline uint64_t pixelHash( int dim ){
	uint64_t x = pixSamp.seed ^ 0x5851f42d4c957f2dULL;
	x = splitmix64( x ) ^ ( pixSamp.pixel * 0xd6e8feb86659fd93ULL );
	x = splitmix64( x ) ^ ( (uint64_t)dim * 0xa0761d6478bd642fULL );
	if( pixSamp.branch ) x = splitmix64( x ) ^ pixSamp.branch;
	return splitmix64( x );
}

inline uint32_t reverseBits32( uint32_t x ){
	x = ( x << 16 ) | ( x >> 16 );
	x = ( ( x & 0x00ff00ffu ) << 8 ) | ( ( x & 0xff00ff00u ) >> 8 );
	x = ( ( x & 0x0f0f0f0fu ) << 4 ) | ( ( x & 0xf0f0f0f0u ) >> 4 );
	x = ( ( x & 0x33333333u ) << 2 ) | ( ( x & 0xccccccccu ) >> 2 );
	return ( ( x & 0x55555555u ) << 1 ) | ( ( x & 0xaaaaaaaau ) >> 1 );
}

// sample index k Owen-scrambled within [0, P), P a power of two (hash-based, Burley
//  2020, with the Laine-Karras permutation): aligned 2^m blocks stay blocks
inline uint32_t owenIndex( uint32_t k, uint32_t seed, uint32_t P ){
	uint32_t x = reverseBits32( k );
	x += seed;           x ^= x * 0x6c50b47cu;
	x ^= x * 0xb82f1e52u;  x ^= x * 0xc7afe638u;  x ^= x * 0x8d22f6e6u;
	return reverseBits32( x ) & ( P - 1 );
}

// this camera sample's stratum in the dimension whose pixelHash is h: k Owen-scrambled
// per pixel and dim, in [0, nextPow2(count)). The digital shift takes h's bits, so the
// scramble's are hashed again
inline uint32_t shuffledK( uint64_t h ){
	return owenIndex( (uint32_t)pixSamp.k, (uint32_t)splitmix64( h ), nextPow2( (uint32_t)pixSamp.count ) );
}

// point i of the 2D Sobol (0,2)-sequence (van der Corput, and Sobol's second dimension)
inline void sobol2D( uint32_t i, uint32_t& a, uint32_t& b ){
	a = 0;  b = 0;
	for( uint32_t v = 1u << 31, w = 1u << 31; i; i >>= 1, v >>= 1, w ^= w >> 1 )
		if( i & 1 ){ a ^= v;  b ^= w; }
}

// Point j (of m) for this camera sample in dimension dim, in [0,1)^2. The pixel's
// count x m points are one stretch of the sequence: sample k's m points start at
// k' * nextPow2(m) (k' = the shuffled k). With m no power of two that leaves the block's other
// points out in every sample, and since the shift is the pixel's, those strips of the square for
// good: an error no number of samples lowers. `even` (mrt-184) starts them at k' * m: the scramble
// keeps aligned blocks, so 2^a samples are 2^a m points in a row, none left out. The same points
// where m is a power of two.
inline void stratified2D( int dim, int j, int m, double& u, double& v ){
	const uint64_t h = pixelHash( dim );
	const uint32_t M = nextPow2( (uint32_t)m );
	uint32_t a, b;
	sobol2D( shuffledK( h ) * ( pixSamp.even ? (uint32_t)m : M ) + (uint32_t)j, a, b );
	a ^= (uint32_t)h;   b ^= (uint32_t)( h >> 32 );
	u = ( a + 0.5 ) * ( 1.0 / 4294967296.0 );
	v = ( b + 0.5 ) * ( 1.0 / 4294967296.0 );
}

// mrt-115: the traced lens's pupil point: DIM_LENS's (0,2) points and digital shift,
//  with an Owen scramble of the index of its own (before mrt-156 stratified2D had none:
//  the pupil point was the wavelength's XOR a constant, MSE 1.86e-4 on dof at 144 spp,
//  1.11e-4 with this).
inline void pupilStratified( double& u, double& v ){
	const uint64_t h = pixelHash( DIM_LENS );
	const uint32_t P = nextPow2( (uint32_t)pixSamp.count );
	uint32_t a, b;
	sobol2D( owenIndex( (uint32_t)pixSamp.k, (uint32_t)pixelHash( DIM_PUPIL_INDEX ), P ), a, b );
	a ^= (uint32_t)h;   b ^= (uint32_t)( h >> 32 );
	u = ( a + 0.5 ) * ( 1.0 / 4294967296.0 );
	v = ( b + 0.5 ) * ( 1.0 / 4294967296.0 );
}

// This camera sample's shutter time in [0,1): its stratum from the van der Corput
// sequence, jitter r in [0,1) inside it. The index is Owen-scrambled (owenIndex), so the
// time stratum is not tied to the lens and light strata.
inline double shutterTimeStratified( double r ){
	uint64_t h = pixelHash( DIM_TIME );
	uint32_t P = nextPow2( (uint32_t)pixSamp.count );
	uint32_t k = owenIndex( (uint32_t)pixSamp.k, (uint32_t)h, P );
	uint32_t s = ( reverseBits32( k ) ^ (uint32_t)( h >> 32 ) ) / ( (uint32_t)( 0x100000000ull / P ) );
	return ( s + r ) / P;
}

// the unit square onto the unit disc, keeping strata compact (Shirley and Chiu 1997)
inline void concentricDisc( double u, double v, double& x, double& y ){
	double a = 2.0 * u - 1.0, b = 2.0 * v - 1.0;
	if( a == 0.0 && b == 0.0 ){ x = y = 0.0; return; }
	double r, th;
	if( fabs( a ) > fabs( b ) ){ r = a; th = ( M_PI / 4.0 ) * ( b / a ); }
	else                       { r = b; th = M_PI / 2.0 - ( M_PI / 4.0 ) * ( a / b ); }
	x = r * cos( th );   y = r * sin( th );
}

#endif
