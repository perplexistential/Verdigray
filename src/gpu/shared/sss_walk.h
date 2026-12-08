// *****************************************************************************
//    file: gpu/shared/sss_walk.h
// purpose: Subsurface scattering as a volumetric random walk (`subsurface_method
//          random_walk`, the default): the scalar maths shared by the CPU
//          (Scene::sssWalk in scene.cc, used by Whitted and path.cc) and the GPU
//          (programs.cu). No CUDA headers here, so the CPU build can include it.
//
// Light enters the closed surface, walks through a homogeneous, isotropic medium
// and leaves where it next meets the same surface (Chiang, Kutz & Burley,
// "Practical and Controllable Subsurface Scattering for Production Path
// Tracing", SIGGRAPH 2016 talk). Ported from Blender Cycles,
// intern/cycles/kernel/integrator/subsurface_random_walk.h (Apache-2.0): the
// spectral channel picked by throughput, the one-sample MIS over the three
// channels' free-flight pdfs, no Russian roulette inside, and Cycles' min_alpha.
//
// The material's `subsurface R G B radius strength` maps onto the medium per
// channel, with the shading point's colour as the albedo A:
//   single-scattering albedo alpha from A by the van de Hulst inversion (d'Eon,
//     "A Hitchhiker's Guide to Multiple Scattering" v0.3.2, eq. 53.7; Cycles'
//     remap at g = 0): s = 4.09712 + 4.20863 A - sqrt(9.59217 + 41.6808 A +
//     17.7126 A^2), alpha = 1 - s^2. A half-space walk then reflects A in total
//     (measured with no step cap: within 0.5% for A = 0.1 .. 0.99; MAX_STEPS
//     below trims the deepest walks, see there).
//   extinction sigma_t = 1 / (d sCB), d the profile width (sssRadius) and
//     sCB = 1.9 - A + 3.5 (A - 0.8)^2 (Christensen & Burley 2015, eq. 6, where
//     d = l / s): the walk's mean free path l is the profile's own, so the two
//     methods spread light about as far.
// *****************************************************************************

#ifndef MRT_GPU_SSS_WALK_H
#define MRT_GPU_SSS_WALK_H

#include <math.h>

#if defined( __CUDACC__ )
#  define MRT_SSSW __host__ __device__ __forceinline__
#else
#  define MRT_SSSW inline
#endif

namespace mrt {
namespace sssw {

// a walk gives up after this many scattering events, or when its throughput is
//  below MIN_T in every channel. Cycles stops at 256, but a lost walk drops its
//  light, and at high albedo the long walks still carry most of it: a half-space
//  (cosine entry, 200k walks) returned 0.884 / 0.910 / 0.919 of A = 0.9 / 0.95 /
//  0.99 at 256, and 0.901 / 0.950 / 0.979 at 4096 (mean 39 -> 161 steps there; a
//  finite object lets most walks out much sooner)
constexpr int MAX_STEPS = 4096;
constexpr double MIN_T = 1e-6;
// Cycles' min_alpha: below it alpha is raised and the throughput lowered to match,
//  so a very dark colour doesn't walk forever between nearly absorbing events
constexpr double MIN_ALPHA = 0.2;

// one channel's medium from its albedo A (0..1) and profile width d (scene units):
//  sigma_t, alpha (sigma_s / sigma_t) and the throughput's starting scale
template< class R >
MRT_SSSW void coefficients( R A, R d, R& sigmaT, R& alpha, R& scale ){
	A = A < R( 0 ) ? R( 0 ) : ( A > R( 1 ) ? R( 1 ) : A );
	const R s = R( 4.09712 ) + R( 4.20863 ) * A
		- sqrt( R( 9.59217 ) + R( 41.6808 ) * A + R( 17.7126 ) * A * A );
	alpha = R( 1 ) - s * s;
	alpha = alpha < R( 0 ) ? R( 0 ) : ( alpha > R( 0.999999 ) ? R( 0.999999 ) : alpha );
	scale = R( 1 );
	if( alpha < R( MIN_ALPHA ) ){
		scale = alpha / R( MIN_ALPHA );
		alpha = R( MIN_ALPHA );
	}
	const R sCB = R( 1.9 ) - A + R( 3.5 ) * ( A - R( 0.8 ) ) * ( A - R( 0.8 ) );
	const R l = d * sCB;
	sigmaT = R( 1 ) / ( l > R( 1e-16 ) ? l : R( 1e-16 ) );
}

// the channel pdf w (throughput over its sum) and the channel u picks;
//  -1 when the throughput is gone
template< class R >
MRT_SSSW int pickChannel( const R T[3], R u, R w[3] ){
	const R sum = T[0] + T[1] + T[2];
	if( !( sum > R( 0 ) ) ) return -1;
	for( int c = 0; c < 3; c++ ) w[c] = T[c] / sum;
	if( u < w[0] ) return 0;
	if( u < w[0] + w[1] ) return 1;
	return w[2] > R( 0 ) ? 2 : ( w[1] > R( 0 ) ? 1 : 0 );
}

// a free-flight distance in channel ch's medium (u in [0,1))
template< class R >
MRT_SSSW R distance( R sigmaT, R u ){
	return -log( R( 1 ) - u ) / sigmaT;
}

// a scattering event at distance t: T_c *= sigma_s,c Tr_c(t) / sum_k w_k sigma_t,k Tr_k(t)
template< class R >
MRT_SSSW void scatter( R T[3], const R w[3], const R sigmaT[3], const R alpha[3], R t ){
	R tr[3], pdf = R( 0 );
	for( int c = 0; c < 3; c++ ){
		tr[c] = exp( -sigmaT[c] * t );
		pdf += w[c] * sigmaT[c] * tr[c];
	}
	for( int c = 0; c < 3; c++ )
		T[c] = pdf > R( 0 ) ? T[c] * alpha[c] * sigmaT[c] * tr[c] / pdf : R( 0 );
}

// the walk reaches the boundary at distance t: T_c *= Tr_c(t) / sum_k w_k Tr_k(t)
template< class R >
MRT_SSSW void leave( R T[3], const R w[3], const R sigmaT[3], R t ){
	R tr[3], pdf = R( 0 );
	for( int c = 0; c < 3; c++ ){
		tr[c] = exp( -sigmaT[c] * t );
		pdf += w[c] * tr[c];
	}
	for( int c = 0; c < 3; c++ )
		T[c] = pdf > R( 0 ) ? T[c] * tr[c] / pdf : R( 0 );
}

// a uniform direction on the sphere (the isotropic phase function), (u, v) in [0,1)^2
template< class R >
MRT_SSSW void uniformSphere( R u, R v, R& x, R& y, R& z ){
	z = R( 1 ) - R( 2 ) * u;
	const R r = sqrt( ( R( 1 ) - z * z ) > R( 0 ) ? R( 1 ) - z * z : R( 0 ) );
	const R phi = R( 6.283185307179586 ) * v;
	x = r * cos( phi );
	y = r * sin( phi );
}

// a cosine-weighted direction about +z (the entry into the surface), (u, v) in [0,1)^2
template< class R >
MRT_SSSW void cosineHemisphere( R u, R v, R& x, R& y, R& z ){
	const R r = sqrt( u );
	const R phi = R( 6.283185307179586 ) * v;
	x = r * cos( phi );
	y = r * sin( phi );
	z = sqrt( R( 1 ) - u > R( 0 ) ? R( 1 ) - u : R( 0 ) );
}

} // namespace sssw
} // namespace mrt

#endif
