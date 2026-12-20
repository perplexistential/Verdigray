// *****************************************************************************
//    file: gpu/shared/pixel_plan.h
// purpose: Which cell of the pixel's n x n grid, and which of the n x n shutter slices,
//          camera sample k takes: one copy for the CPU (mray.cc) and the GPU
//          (programs.cu), so both render the same samples.
//
// Worked out for one k alone (mrt-156). Before, every GPU sample shuffled all n x n
// slices to read one of them, and that work grew with n x n: at n 32 it cost more than
// the light paths.
// *****************************************************************************

#ifndef MRT_GPU_PIXEL_PLAN_H
#define MRT_GPU_PIXEL_PLAN_H

#include <cstdint>

#if defined( __CUDACC__ )
#  define MRT_PP static __device__ __forceinline__
#else
#  define MRT_PP static inline
#endif

namespace mrt {

// element i of a random permutation of 0 .. l-1 chosen by p (Kensler, "Correlated
//  Multi-Jittered Sampling", Pixar Technical Memo 13-01, 2013: hash in the next power of
//  two, again while outside l). p is reduced before the last sum: his (i + p) % l wraps at
//  2^32 for a large p and gives some value twice
MRT_PP uint32_t permuteIndex( uint32_t i, uint32_t l, uint32_t p ){
	uint32_t w = l - 1;
	w |= w >> 1;  w |= w >> 2;  w |= w >> 4;  w |= w >> 8;  w |= w >> 16;
	do{
		i ^= p;              i *= 0xe170893du;
		i ^= p >> 16;        i ^= ( i & w ) >> 4;
		i ^= p >> 8;         i *= 0x0929eb3fu;
		i ^= p >> 23;        i ^= ( i & w ) >> 1;
		i *= 1u | p >> 27;   i *= 0x6935fa69u;
		i ^= ( i & w ) >> 11;  i *= 0x74dcb303u;
		i ^= ( i & w ) >> 2;   i *= 0x9e501cc3u;
		i ^= ( i & w ) >> 2;   i *= 0xc860a3dfu;
		i &= w;
		i ^= i >> 5;
	} while( i >= l );
	return ( i + p % l ) % l;
}

// next(): the pixel's own random stream, 64 bits a call. Adaptive: the first 4 samples
//  take one random cell of each quadrant, so the early ones are spread over the pixel (an
//  unrefined pixel weights them by quadrant area: mray.cc quadrantWeight); the rest, and
//  fixed sampling's, go row by row
template<class Next>
MRT_PP void pixelPlan( int n, int k, bool adaptive, Next next, int& cell, int& slice ){
	slice = (int)permuteIndex( (uint32_t)k, (uint32_t)( n * n ), (uint32_t)( next() >> 32 ) );
	cell = k;
	if( !adaptive ) return;
	int first[4];
	for( int q = 0; q < 4; q++ ){
		const int qx = q & 1, qy = q >> 1;
		const int x0 = qx * n / 2, x1 = ( qx + 1 ) * n / 2, y0 = qy * n / 2, y1 = ( qy + 1 ) * n / 2;
		const int a = x0 + (int)( next() % (uint64_t)( x1 - x0 ) );
		first[q] = a * n + y0 + (int)( next() % (uint64_t)( y1 - y0 ) );
	}
	if( k < 4 ){ cell = first[k];  return; }
	// the (k - 4)th cell none of them took: past each taken one at or before it, in order
	cell = k - 4;
	for( int t = 0, last = -1; t < 4; t++ ){
		int m = n * n;
		for( int q = 0; q < 4; q++ ) if( first[q] > last && first[q] < m ) m = first[q];
		if( cell >= m ) cell++;
		last = m;
	}
}

}	// namespace mrt

#endif
