// *****************************************************************************
//    file: gpu/shared/blocks.h
// purpose: Camera samples by block (mrt-197, blocks.h): which block a pixel lies in and which
//          of its samples a pass takes. One copy for the CPU (mray.cc) and the GPU
//          (programs.cu), so both give a pixel the same samples and the same count in its weights.
// *****************************************************************************

#ifndef MRT_GPU_BLOCKS_H
#define MRT_GPU_BLOCKS_H

#if defined( __CUDACC__ )
#  define MRT_BK static __host__ __device__ __forceinline__
#else
#  define MRT_BK static inline
#endif

namespace mrt {
namespace blocks {

// a block's side in pixels. The measure of a block is a mean of |A - B| over its pixels (blocks.h);
//  for a normal spread that mean is good to sqrt( pi / 2 - 1 ) / sqrt( pixels ): 9% with 64, and the
//  count, which goes by its square, to 19%
enum { SIDE = 8 };

MRT_BK int colsOf( int w ){ return ( w + SIDE - 1 ) / SIDE; }
// the block of pixel (x, y) in a table of `cols` columns
MRT_BK int blockOf( int x, int y, int cols ){ return ( y / SIDE ) * cols + x / SIDE; }

// A picture of `passes` passes, a pixel of n samples: pass k takes the samples numbered
//  firstOf( k ) .. firstOf( k + 1 ) - 1: n in all, spread evenly over the passes (n = passes: one each)
MRT_BK int firstOf( int k, int n, int passes ){ return (int)( (long long)k * n / passes ); }

}	// namespace blocks
}	// namespace mrt

#endif
