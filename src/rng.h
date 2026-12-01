// *****************************************************************************
//    file: rng.h
// purpose: Per-thread random numbers (xoshiro256**), replacing glibc rand().
//          rand() takes a global lock on every call, which made 8 threads
//          slower than 1. Each thread owns its generator, so there is no
//          sharing; reseed it with rngSeed() for reproducible output.
// *****************************************************************************

#ifndef RNG_H
#define RNG_H

#include <cstdint>

struct RngState { uint64_t s[4]; };

extern thread_local RngState tlsRng;

inline uint64_t splitmix64( uint64_t& x )
{
	uint64_t z = ( x += 0x9e3779b97f4a7c15ULL );
	z = ( z ^ ( z >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
	z = ( z ^ ( z >> 27 ) ) * 0x94d049bb133111ebULL;
	return z ^ ( z >> 31 );
}

// Seed this thread's generator. Any inputs are mixed, so (seed, x, y) tuples
// give independent streams.
inline void rngSeed( uint64_t a, uint64_t b = 0, uint64_t c = 0 )
{
	uint64_t x = a;
	x = splitmix64( x ) ^ ( b * 0xd6e8feb86659fd93ULL );
	x = splitmix64( x ) ^ ( c * 0xa0761d6478bd642fULL );
	for( int i = 0; i < 4; i++ )
		tlsRng.s[i] = splitmix64( x );
}

inline uint64_t rngNext( void )
{
	uint64_t* s = tlsRng.s;
	const uint64_t result = ( ( s[1] * 5 ) << 7 | ( s[1] * 5 ) >> 57 ) * 9;
	const uint64_t t = s[1] << 17;
	s[2] ^= s[0];  s[3] ^= s[1];  s[1] ^= s[2];  s[0] ^= s[3];
	s[2] ^= t;
	s[3] = ( s[3] << 45 ) | ( s[3] >> 19 );
	return result;
}

#endif
