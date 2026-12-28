// *****************************************************************************
//    file: gpu/shared/sampling.h
// purpose: The CPU's sample sequences on the GPU: rng.h's xoshiro256** stream and
//          sampler.h's per-pixel scrambled Sobol (0,2) points, bit for bit (the
//          integer parts; the final float is rounded once). A GPU sample k of
//          pixel p draws the same Sobol point in every path dimension (path.cc's
//          PDIM_*) as the CPU's sample k, so the noise has the same structure.
//
// The sub-pixel cell and shutter slice come from pixel_plan.h on both, jittered with the
// random stream; noise-target sampling takes the point from its own dimension (DIM_PIXEL).
// *****************************************************************************

#ifndef MRT_GPU_SAMPLING_H
#define MRT_GPU_SAMPLING_H

#include "hd.h"

namespace mrt {

// sampler.h's dimensions, and the GPU's sub-pixel position
enum { DIM_LENS = 1, DIM_SSS = 2, DIM_TIME = 3, DIM_PIXEL = 4, DIM_CAMLAMBDA = 5, DIM_DIFFRACT = 6,
	DIM_STAR_A = 7, DIM_STAR_B = 8,
	// mrt-92: the veiling glare's draw and its next-event estimation
	DIM_GLARE = 9, DIM_GLARE_A = 10, DIM_GLARE_B = 11, DIM_PUPIL_INDEX = 12, DIM_GLARE_RAYS = 13, DIM_GLARE_SKY = 14, DIM_LIGHT = 16 };
// path.cc's: dimension PDIM_BASE + depth * PDIM_PER_DEPTH + slot
enum { PDIM_BASE = 1000, PDIM_PER_DEPTH = 64,
	PSLOT_BSDF = 0, PSLOT_CHOICE = 1, PSLOT_EMIT_A = 2, PSLOT_EMIT_B = 3, PSLOT_FOG = 4, PSLOT_ENV = 5,
	PSLOT_LAMBDA = 6, PSLOT_FLUOR = 7, PSLOT_FLUOR_B = 8, PSLOT_MNEE = 9, PSLOT_MNEE_B = 10, PSLOT_MNEE_C = 11,
	PSLOT_MNEE_D = 12, PSLOT_MNEE_E = 13, PSLOT_MNEE_F = 14,		// E, F: rough glass, the microfacet normals of chain vertices 0, 1 (mrt-108)
	PSLOT_GLOW = 15,		// mrt-167
	PSLOT_LIGHT = 16 };

MRT_HD uint64_t splitmix64( uint64_t& x ){
	uint64_t z = ( x += 0x9e3779b97f4a7c15ULL );
	z = ( z ^ ( z >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
	z = ( z ^ ( z >> 27 ) ) * 0x94d049bb133111ebULL;
	return z ^ ( z >> 31 );
}

// rng.h: one sample's own random stream (xoshiro256**), seeded as mray.cc seeds it
struct Rng {
	uint64_t s[4];
	MRT_HD void seed( uint64_t a, uint64_t b = 0, uint64_t c = 0 ){
		uint64_t x = a;
		x = splitmix64( x ) ^ ( b * 0xd6e8feb86659fd93ULL );
		x = splitmix64( x ) ^ ( c * 0xa0761d6478bd642fULL );
		for( int i = 0; i < 4; i++ ) s[i] = splitmix64( x );
	}
	MRT_HD uint64_t next( void ){
		const uint64_t result = ( ( s[1] * 5 ) << 7 | ( s[1] * 5 ) >> 57 ) * 9;
		const uint64_t t = s[1] << 17;
		s[2] ^= s[0];  s[3] ^= s[1];  s[1] ^= s[2];  s[0] ^= s[3];
		s[2] ^= t;
		s[3] = ( s[3] << 45 ) | ( s[3] >> 19 );
		return result;
	}
	// [0,1): 24 bits, so the float never rounds up to 1
	MRT_HD float uniform( void ){ return (float)( next() >> 40 ) * ( 1.0f / 16777216.0f ); }
	// functions.cc randDouble (53 bits) and randInt [lo, hi): the CPU's numbers exactly
	MRT_HD double uniformD( void ){ return (double)( next() >> 11 ) * ( 1.0 / 9007199254740992.0 ); }
	MRT_HD int randInt( int lo, int hi ){ return lo + (int)( next() % (uint64_t)( hi - lo ) ); }
};

MRT_HD uint32_t nextPow2( uint32_t x ){
	uint32_t p = 1;
	while( p < x ) p <<= 1;
	return p;
}

// a float in [0,1) from 32 bits plus a half (sampler.h's (a + 0.5) / 2^32, kept below 1)
MRT_HD float unit32( uint32_t a ){
	float u = ( (float)( a >> 8 ) + 0.5f ) * ( 1.0f / 16777216.0f );
	return u < 1.0f ? u : 0.99999994f;
}

// sampler.h's PixelSampler, per GPU thread
MRT_HD uint32_t reverseBits32( uint32_t x ){
	x = ( x << 16 ) | ( x >> 16 );
	x = ( ( x & 0x00ff00ffu ) << 8 ) | ( ( x & 0xff00ff00u ) >> 8 );
	x = ( ( x & 0x0f0f0f0fu ) << 4 ) | ( ( x & 0xf0f0f0f0u ) >> 4 );
	x = ( ( x & 0x33333333u ) << 2 ) | ( ( x & 0xccccccccu ) >> 2 );
	return ( ( x & 0x55555555u ) << 1 ) | ( ( x & 0xaaaaaaaau ) >> 1 );
}

struct PixelSampler {
	bool     stratify = true;
	bool     even = false;		// `even_light_samples on` (sampler.h stratified2D)
	uint64_t seed = 0, pixel = 0;
	int      k = 0, count = 1;
#ifdef MRT_GLASS_SPLIT
	uint64_t branch = 0;		// which branch of the path (glass_split.h); 0: the path itself
#endif
	Rng      rng;
	float    time = 0.0f;		// this camera sample's shutter time (every trace carries it)
#ifdef MRT_MESH_JOIN
	int      camCell = -1;		// mrt-212: behind a lens, the lamp images' cell its film point lies in (GpuImages::marks); -1: none
#endif
#ifdef MRT_CAMERA_LENS
	// mrt-211, for the lamp images' report alone (sampler.h glareW x share, glareFar)
	float    camShare = 1.0f;
	int      camFar = 0;
#endif

	// sampler.h owenIndex
	static MRT_HD uint32_t owenIndex( uint32_t i, uint32_t sd, uint32_t P ){
		uint32_t x = reverseBits32( i );
		x += sd;               x ^= x * 0x6c50b47cu;
		x ^= x * 0xb82f1e52u;  x ^= x * 0xc7afe638u;  x ^= x * 0x8d22f6e6u;
		return reverseBits32( x ) & ( P - 1 );
	}
	// sampler.h pupilStratified (mrt-115): the traced lens's pupil point
	MRT_HD void pupilStratified( float& u, float& v ) const {
		const uint64_t h = hash( DIM_LENS );
		const uint32_t P = nextPow2( (uint32_t)count );
		uint32_t a, b;
		sobol2D( owenIndex( (uint32_t)k, (uint32_t)hash( DIM_PUPIL_INDEX ), P ), a, b );
		a ^= (uint32_t)h;   b ^= (uint32_t)( h >> 32 );
		u = unit32( a );
		v = unit32( b );
	}
	// sampler.h shutterTimeStratified: the time stratum from the Owen-scrambled van der
	//  Corput index, jitter r inside it
	MRT_HD double shutterTimeStratified( double r ) const {
		const uint64_t h = hash( DIM_TIME );
		const uint32_t P = nextPow2( (uint32_t)count );
		const uint32_t kk = owenIndex( (uint32_t)k, (uint32_t)h, P );
		const uint32_t st = ( reverseBits32( kk ) ^ (uint32_t)( h >> 32 ) ) / ( (uint32_t)( 0x100000000ull / P ) );
		return ( st + r ) / P;
	}

#ifdef MRT_GLASS_SPLIT
	// 64 bits hashed from (seed, pixel, dim), and the path's branch
	MRT_HD uint64_t hash( int dim ) const {
		uint64_t x = seed ^ 0x5851f42d4c957f2dULL;
		x = splitmix64( x ) ^ ( pixel * 0xd6e8feb86659fd93ULL );
		x = splitmix64( x ) ^ ( (uint64_t)dim * 0xa0761d6478bd642fULL );
		if( branch ) x = splitmix64( x ) ^ branch;
#else
	// 64 bits hashed from (seed, pixel, dim)
	MRT_HD uint64_t hash( int dim ) const {
		uint64_t x = seed ^ 0x5851f42d4c957f2dULL;
		x = splitmix64( x ) ^ ( pixel * 0xd6e8feb86659fd93ULL );
		x = splitmix64( x ) ^ ( (uint64_t)dim * 0xa0761d6478bd642fULL );
#endif
		return splitmix64( x );
	}
	static MRT_HD void sobol2D( uint32_t i, uint32_t& a, uint32_t& b ){
		a = 0;  b = 0;
		for( uint32_t v = 1u << 31, w = 1u << 31; i; i >>= 1, v >>= 1, w ^= w >> 1 )
			if( i & 1 ){ a ^= v;  b ^= w; }
	}
	// sampler.h shuffledK, from the dimension's hash h: the sample index, Owen-scrambled
	MRT_HD uint32_t shuffledK( uint64_t h ) const {
		return owenIndex( (uint32_t)k, (uint32_t)splitmix64( h ), nextPow2( (uint32_t)count ) );
	}
	// point j (of m) for this camera sample in dimension dim (sampler.h stratified2D)
	MRT_HD void stratified2D( int dim, int j, int m, float& u, float& v ) const {
		const uint64_t h = hash( dim );
		const uint32_t M = nextPow2( (uint32_t)m );
		uint32_t a, b;
		sobol2D( shuffledK( h ) * ( even ? (uint32_t)m : M ) + (uint32_t)j, a, b );
		a ^= (uint32_t)h;   b ^= (uint32_t)( h >> 32 );
		u = unit32( a );
		v = unit32( b );
	}
	// path.cc sample2D: a 2D point for this decision of the path
	MRT_HD void sample2D( int depth, int slot, float& u, float& v ){
		if( stratify )
			stratified2D( PDIM_BASE + depth * PDIM_PER_DEPTH + slot, 0, 1, u, v );
		else{
			u = rng.uniform();  v = rng.uniform();
		}
	}
};

// the unit square onto the unit disc, keeping strata compact (Shirley and Chiu 1997)
MRT_HD void concentricDisc( float u, float v, float& x, float& y ){
	float a = 2.0f * u - 1.0f, b = 2.0f * v - 1.0f;
	if( a == 0.0f && b == 0.0f ){ x = y = 0.0f; return; }
	float r, th;
	if( fabsf( a ) > fabsf( b ) ){ r = a; th = ( PI / 4.0f ) * ( b / a ); }
	else                         { r = b; th = PI / 2.0f - ( PI / 4.0f ) * ( a / b ); }
	x = r * cosf( th );   y = r * sinf( th );
}

} // namespace mrt

#endif
