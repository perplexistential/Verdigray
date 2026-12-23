// *****************************************************************************
//    file: gpu/shared/glass_split.h
// purpose: Both ways at glass (`glass_split on`, the default): the rule, one copy for the
//          CPU (path.cc, in doubles) and the GPU (programs.cu, in floats).
//
// Until a path makes its first matt or glossy bounce, it follows both the reflection and
// the refraction at glass, each with its own share of the throughput, instead of one of
// them picked by Fresnel with all of it. The pick turned a lamp mirrored in glass at 4%
// into rare hits at full strength: bright dots. Splitting for a bright light beside dim
// surroundings is Arvo and Kirk's (1990, section 4).
//
// The number of branches is kept down by a floor, the lower bound of a weight window
// (Vorba and Krivanek 2016, section 5.1): a branch whose throughput is under FLOOR goes on
// with probability throughput / FLOOR, at FLOOR. Its expected throughput is unchanged, so
// FLOOR sets noise and time, never the light. 0.01 always follows the plain reflection
// off glass (0.04) and water (0.02).
//
// Total reflection and mirrors can keep a branch over the floor for ever, and in a closed
// room of them up to 1 / FLOOR branches would go on at once. So from its vertex LONG on a
// branch goes back to the pick. The path tracer's roulette starts at vertex 3; here it would
// bring back noise that the splitting removes.
//
// No path ends at glass or a mirror while it loses no light there (mrt-179). Until then at least
// 5% ended at each such vertex, and those that went on were made 1 / 0.95 stronger: light led
// round 140 times inside a wine glass by total reflection came out at 300 times its strength, as
// bright dots, in the glass and on all it lights. Only from vertex ROUND on do 5% end: none gets to
// the limit where light is cut (RenderSettings::PATH_SAFETY).
//
// The weaker of the two is followed first, which keeps the list of waiting branches short:
// where the two shares add up to the whole (a colourless reflectance), a path with k
// waiting carries at most 2^-k. Coloured films and branches that survive at the floor can
// go deeper. With MAX_WAITING the path goes back to the pick, which is right too.
//
// clamp_indirect caps throughput times radiance, so it cuts less from a share than from a
// path at full strength: only with the clamp off do both ways and the pick agree.
// *****************************************************************************

#ifndef MRT_GPU_GLASS_SPLIT_H
#define MRT_GPU_GLASS_SPLIT_H

#include <stdint.h>

#if defined( __CUDACC__ )
#  define MRT_GS __host__ __device__ __forceinline__
#else
#  define MRT_GS inline
#endif

namespace mrt {
namespace split {

enum { MAX_WAITING = 8, LONG = 16, ROUND = 512, BRANCH_BYTES = 176, POOL_PIXELS = 1 << 18 };

// the least share of the paths that end at glass or a mirror, vertex number depth
template<class R> MRT_GS R least( int depth ){ return depth < ROUND ? R( 0 ) : R( 0.05 ); }

// the chance a branch of throughput w (its brightest channel) has to go on; depth: of this vertex.
//  Everything that needs it reads it here: keep(), and along() for the weights of lamp_image.h
template<class R> MRT_GS R chance( R w, int depth ){
	const R FLOOR = R( 0.01 ), most = R( 1 ) - least<R>( depth );
	return w < most * FLOOR ? w / FLOOR : most;
}
// what it is multiplied by to go on; 0: it ends. u: a random number in [0, 1)
template<class R> MRT_GS R keep( R w, R u, int depth ){
	const R p = chance( w, depth );
	return u < p ? R( 1 ) / p : R( 0 );
}

// k: of the camera paths that set out, how many keep to one way through glass alone (lamp_image.h),
//  expected; this: the same past vertex number depth, where the way there has `share` of the
//  light and a path comes with throughput w: both ways are followed, or from LONG on one is picked
template<class R> MRT_GS R along( R k, R share, R w, int depth ){
	return depth < LONG ? k * chance( w * share, depth ) : k * share * chance( w, depth );
}
// ... with glass_split off: one is picked at each, and the path tracer's roulette ends some from vertex 3 on
template<class R> MRT_GS R alongOne( R k, R share, R w, int depth ){
	const R most = R( 1 ) - least<R>( depth );
	return k * share * ( depth < 3 ? R( 1 ) : w < most ? w : most );
}
// mrt-193 (lamp_image.h): k past a sharp mirror share at vertex number depth: the camera takes the share with
//  the chance p and then, with throughput w, goes on as the path tracer's end rule says. split: it has come to
//  glass before with glass_split on, so the floor; else the roulette from vertex 3 on. One function for the
//  camera and the points, CPU and card
template<class R> MRT_GS R alongMirror( R k, R p, R w, int depth, bool split ){
	return split ? k * p * chance( w, depth ) : alongOne( k, p, w, depth );
}

// the reflection's name at this depth of the branch called parent (the refraction keeps the
//  parent's): the sampler hashes it in, so every branch has random numbers of its own.
//  0 is the path without any
MRT_GS uint64_t name( uint64_t parent, int depth ){
	uint64_t z = parent ^ ( (uint64_t)( depth + 1 ) * 0xa0761d6478bd642fULL );
	z = ( z ^ ( z >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
	z = ( z ^ ( z >> 27 ) ) * 0x94d049bb133111ebULL;
	return ( z ^ ( z >> 31 ) ) | 1;
}

}	// namespace split
}	// namespace mrt

#endif
