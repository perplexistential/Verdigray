// *****************************************************************************
//    file: gpu/shared/near_join.h
// purpose: The first point the camera sees, joined to a place that a lamp path lit (mrt-212). One copy
//          for the CPU (in doubles) and the GPU (in floats).
//
// A point x1 close to the eye, of the fog or of any surface, fills many pixels. A lamp path that is joined
// to the eye there brings much light at once, and few come; the camera's bounce from x1 rarely meets the
// small bright place x2 beside a lamp. Both leave lone bright dots. Here some of the lamp paths of a pass
// leave their places (surfaces and points of the fog, those the lamp itself lights too), and the
// camera's sample joins x1 to them, by one shadow ray for each of two lists: the connection of bidirectional
// path tracing with two vertices on the camera's side (Veach 1997, 10.2 and 10.3).
//
// The lists: matt surfaces and the fog (EVEN), and every other surface (OTHER), which sends most of its light one way. One place is
// drawn from each, all of a list as likely. In one list the many of one kind would take the draws of the other. x2's own surface says which
// list it is on, so every maker of the path knows it, and no path can come from both.
//
// The weight is the balance heuristic with all other makers of the path. Expected over camera paths, as
// lamp.h ratio():
//     this join          a K kF / ( p1 geom through )
//     a lamp path to the eye   N kF / q,  q the running number of the camera's path (path.cc LampTrack)
//  kF: pA pw pi / (cosL F) of the lamp path up to x2; p1: the density of the camera's bounce at x1 toward x2, per
//  steradian; geom: |cos| at x2 x dens / distance^2, dens the density of the camera's bounce at x2 toward the light over cos / pi
//  (surface.h Surface::dens; matt: 1), for a point of the fog pi f / distance^2, f its phase function;
//  through: what the fog lets by between the two, which a bounce and a lamp path must get through and a shadow ray need not;
//  K: the lamp paths that leave places over the places they leave on x2's list; a: chance().
// Where x1 or x2 is not matt, surface.h says f and both densities, as for every other maker, and its classes say whose the path is: this
//  join is made just where a lamp path would be joined to the eye at x1 (Surface::narrow there, Hit::past), and where a wider surface
//  further on collects the path, it is that one's alone, as is the fog's what a look along the camera's ray finds there (FOGGY). By a rough mirror share
//  (`reflect` with `gloss`) x2 sends light apart from its body, with a density of its own: a second place on OTHER, which only paths by that share count.
// Both have kF over a number of the camera's path alone, so one q holds both: shared(). What the camera
//  finds further on (its bounce, its light samples) then counts this join with no term of its own.
//
// chance(): x1 asks as often as a joined lamp path would be bright there: always where one brings over `limit`
//  of white to the pixel, else in proportion, and below LEAST never. The density `seen` of the camera's rays at x1 says it, so
//  every maker reads the same. Far points pay nothing.
//
// K is the pass's before (START at the first): every maker needs it before the pass's own places are
//  counted, and any number that all read alike is right.
// *****************************************************************************

#ifndef MRT_GPU_NEAR_JOIN_H
#define MRT_GPU_NEAR_JOIN_H

#if defined( __CUDACC__ )
#  define MRT_NJ __host__ __device__ __forceinline__
#else
#  define MRT_NJ inline
#endif

namespace mrt {
namespace nearjoin {

enum { EVEN = 0, OTHER = 1, LISTS = 2 };
enum { THIN = 4 };		// of the lamp paths of a camera sample of every pixel, one in so many leaves its places

// ask: lamp::Tracer's power over the paths, 1 / limit: see askOf
template<class R> MRT_NJ R chance( R seen, R ask ){
	const R a = seen * ask;
	return a >= R( 1 ) ? R( 1 ) : a > R( 0.01 ) ? a : R( 0 );		// (0.01: LEAST)
}
// total: LampTracer::sends, in the units of area x radiance (pi x that is power), paths: a camera sample; limit: at the exposure. A path scattered evenly at x1
//  brings pi total / paths x 1 / ( 4 pi ) x seen to its pixel
template<class R> MRT_NJ R askOf( R total, R paths, R limit ){ return total / ( R( 4 ) * paths * limit ); }

// what the camera's path takes along from x1: a / ( N p1 ); 0: no join. (x2 says its list, and so K)
template<class R> MRT_NJ R from( R a, R paths, R p1 ){ return p1 > R( 0 ) ? a / ( paths * p1 ) : R( 0 ); }
// q with this join in it. k: from() x K; at: geom x through at x2
template<class R> MRT_NJ R shared( R q, R k, R at ){ return k > R( 0 ) && at > R( 0 ) ? q / ( R( 1 ) + q * k / at ) : q; }
// this join's ratio, for x1's side
template<class R> MRT_NJ R ratio( R a, R K, R kF, R p1, R at ){ return p1 > R( 0 ) && at > R( 0 ) ? a * K * kF / ( p1 * at ) : R( 0 ); }
// what is left to a lamp path joined to the eye, whose weight without this join has `rest` below the line
//  (both kept in a float's range: a path that passed many blended faces may have them past it, and inf / inf is no number)
template<class R> MRT_NJ R leaves( R rest, R r ){
	const R most = R( 1e30 );
	if( !( r > R( 0 ) && rest > R( 0 ) ) ) return R( 1 );
	return R( 1 ) / ( R( 1 ) + ( r < most ? r : most ) / ( rest < most ? rest : most ) );
}

}	// namespace nearjoin
}	// namespace mrt

#endif
