// *****************************************************************************
//    file: gpu/shared/glass_split.h
// purpose: Both ways at glass: the rule, one copy for the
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
// bright dots, in the glass and on all it lights. Only from vertex ROUND on do 5% end: glass and
// mirrors alone bring none to the limit where light is cut (RenderSettings::PATH_SAFETY).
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

enum { MAX_WAITING = 8, LONG = 16, ROUND = 512, BRANCH_BYTES = 192, POOL_PIXELS = 1 << 18 };

// the chance of the reflection where one of the two ways is picked and the reflectance has a colour (a thin film, a thin-walled sheet): by its
//  mean, but never quite 0 or 1, or a way that a single colour goes would never be picked and its light lost. The path's light is divided by
//  the same chance, so where the ends are set moves noise alone
template<class R> MRT_GS R pickChance( R mean ){
	return !( mean > R( 0.001 ) ) ? R( 0.001 ) : mean > R( 0.999 ) ? R( 0.999 ) : mean; }

// the chance of a sharp mirror share over a body (path.cc pMirror), by the means of what the two reflect, aR and aD. bodyToo: the body is
//  followed at times where it is black as well: a dye of it gives out light, or the lamp images' points come by a narrow lobe of it
template<class R> MRT_GS R mirrorPick( R aR, R aD, bool bodyToo = false ){
	const R LEAST = R( 0.05 ), MOST = R( 0.95 );
	if( aR <= R( 0 ) ) return R( 0 );
	if( aD <= R( 0 ) ) return bodyToo ? MOST : R( 1 );
	const R p = aR / ( aR + aD );
	return !( p > LEAST ) ? LEAST : p > MOST ? MOST : p;
}

// the least share of the paths that end at glass or a mirror, vertex number depth
template<class R> MRT_GS R least( int depth ){ return depth < ROUND ? R( 0 ) : R( 0.05 ); }
// mrt-206: ... and at any other surface, hair or fog: none, ever. A path that loses nothing goes
//  on, and is not made 1 / 0.95 stronger at each bounce for those that ended: white fur, a white room and dense white fog lead light round
//  as total reflection does. No 5% from vertex ROUND on either: in white fur (.99) one path in 500 gets to vertex 1024, with all its light,
//  and those left would be 1e11 times too strong there. The limit itself ends them; it counts and reports them (PATH_SAFETY).
//  A lobe followed at least so often, whatever it gives (surface.h LEAST, a mirror share under 5%), still makes the other way's paths stronger.
//  sharp: glass or a mirror
template<class R> MRT_GS R ends( int depth, bool sharp ){ return sharp ? least<R>( depth ) : R( 0 ); }
// mrt-225: the throughput that the roulette below brings a weak path back to, the same lower bound as the branches' FLOOR (chance): over it a path goes on
//  surely. Until then it was 1: a path worth .05 went on once in 20 times and was 20 times as strong, and a lamp that it then met was a white dot, on fur
//  and skin the most (MEASURED: 14 of 44 lone dots in one picture). It sets noise and time, never the light
template<class R> MRT_GS R lift( void ){ return R( 0.1 ); }
// Russian roulette, from vertex 3 on: the chance that a path of throughput w (its brightest channel) ends at vertex number depth. Those that go
//  on are divided by the rest of it
template<class R> MRT_GS R roulette( R w, int depth, bool sharp ){
	const R q = R( 1 ) - w / lift<R>(), fewest = ends<R>( depth, sharp );
	return depth < 3 ? R( 0 ) : q > fewest ? q : fewest;
}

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
// ... where one is picked at each (past a matt surface), and the path tracer's roulette ends some from vertex 3 on
template<class R> MRT_GS R alongOne( R k, R share, R w, int depth ){
	const R most = R( 1 ) - least<R>( depth ), p = w / lift<R>();
	return k * share * ( depth < 3 ? R( 1 ) : p < most ? p : most );
}
// mrt-193 (lamp_image.h): k past a sharp mirror share at vertex number depth: the camera takes the share with
//  the chance p and then, with throughput w, goes on as the path tracer's end rule says. split: it has come to
//  glass before, so the floor; else the roulette from vertex 3 on. One function for the
//  camera and the points, CPU and card
template<class R> MRT_GS R alongMirror( R k, R p, R w, int depth, bool split ){
	return split ? k * p * chance( w, depth ) : alongOne( k, p, w, depth );
}

// mrt-203, dispersive glass: from there a path is one wavelength's, and its light takes that one's colour weight (spectrum.h
//  sampleWavelength: r + g + b = 3). k above goes by the light WITH it, on both sides, as the camera's end rule does. The points'
//  own chance (lamp_image.h share) may only fall along a way, and the weight can raise the light: it goes by the light WITHOUT it, in
//  this channel, the weight's largest. That is 1 at least, so the camera's side can divide it out again
template<class R> MRT_GS int strongest( R r, R g, R b ){ return r >= g && r >= b ? 0 : g >= b ? 1 : 2; }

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
