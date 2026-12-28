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
//
// The inside of the surface mirrors light back (mrt-209; the material's `subsurface_mirror on`; without the word none of this).
//  For new, thick bodies. A THIN wall passes less light than without it: MEASURED, a slab 2 d thick .45 instead of .65 of the
//  whitest channel, and a jade bowl lost a third of its green at the rim. A scene matched by eye without it keeps its look without it.
//  Without that the medium must swallow more to show the same colour: with the free path measured
//  in marble (Jensen et al. 2001, index 1.5) light fades to 1/e in 3.3 / 2.2 / 1.6 mm, not in 8.5 /
//  5.6 / 4.0, and a width set for the right depth makes the medium too thin. The cure is Burley
//  et al.'s, "The Design and Evolution of Disney's Hyperion Renderer", ACM TOG 37(3) 2018,
//  section 4.4.2: the index serves "only for calculating the fraction of energy internally
//  reflected", and albedo and extinction are matched anew. Theirs are fits for index 1.4;
//  these hold for any (`subsurface_ior`, material.cc):
//   turn, the share sent back: the mean over evenly spread light, turnShare below. A walk that
//     reaches the surface is sent back by that chance, about the true face by the cosine (the
//     boundary stays a diffuse one, as Chiang 2016 has it), else leaves. Its throughput
//     has no factor for it, and the walk stays the same both ways (lamp.h walkSeen).
//   alpha: A is what comes out of the light that went in (OpenPBR's subsurface_color:
//     Portsmouth, Kutz & Hill 2025, arXiv 2512.23696, eq. 44). With A0 what the medium
//     sends to its surface, per light that starts from there, and T = turn:
//     A = (1 - T) (A0 + T A0^2 + T^2 A0^3 + ...) = (1 - T) A0 / (1 - T A0), so
//     A0 = A / (1 - T + T A), and alpha is van de Hulst's from A0, as above.
//   sigma_t: the width d keeps saying how deep light goes. The less the medium swallows
//     the deeper light goes in it, so it is denser by the ratio of the two fades (fade below): the
//     same d and A fade alike with and without the mirroring (derived; measured in thick slabs too: 1/e depths equal within 0.5 %; up to A = 0.99; whiter, the
//     bounds on alpha and on the ratio end that, hundreds of d deep). So a measured medium
//     needs the d of its depth, not of its free path. 1 / (d sigma_t) at index 1.4 beside
//     Hyperion's fit: 2.31 / 2.01 at A = 0.2, 1.28 / 1.24 at 0.4, 0.79 / 0.84 at 0.6,
//     0.55 / 0.48 at 0.8, 0.50 / 0.36 at 0.9.
//  A walk has 1 / (1 - T) times as many steps for its way back and the denser medium's ratio
//   more: together 2.3 to 4.4 at 1.4 and 2.8 to 6 at 1.5, A = 0.1 to 0.9.
// *****************************************************************************

#ifndef MRT_GPU_SSS_WALK_H
#define MRT_GPU_SSS_WALK_H

#include <math.h>
#include "layered_walk.h"		// frDielectric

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
// ... where the surface sends light back in: walks are longer there (above). A white half-space, the worst case, would lose
//  4.8 % of its light at 4096 steps and loses 1.2 % here; a closed body lets its walks out sooner. With a colour under
//  0.9, MIN_T ends them first up to index 1.5 (marble's red: 12000 steps).
//  COUNTED at index 1.5 for the card, whose launch waits for its longest walk (the path tracer takes one a bounce): of a million walks in a
//  white ball the longest had 800, 2200, 7400, 23600 steps where its radius is 10, 20, 40, 75 mean free paths, and came to this limit
//  at 150. Only a body that is white AND that thick has such walks; no launch of fewer paths is shorter there, for one walk sets it
constexpr int MAX_STEPS_TURNED = 65536;
// Cycles' min_alpha: below it alpha is raised and the throughput lowered to match,
//  so a very dark colour doesn't walk forever between nearly absorbing events
constexpr double MIN_ALPHA = 0.2;

// the share of evenly spread light that a surface of index n > 1 mirrors back inside: 2 int F(mu) mu dmu there. Taken from
//  the same integral F outside, which is smooth (no total reflection): both sides pass the same light,
//  so 1 - inside = (1 - outside) / n^2. Host only: once for a material
inline double turnShare( double n ){
	if( !( n > 1.0 ) ) return 0.0;
	const int N = 4096;		// (the midpoint rule: within 1e-6 of the integral)
	double outside = 0.0;
	for( int i = 0; i < N; i++ ){
		const double mu = ( i + 0.5 ) / N;
		outside += 2.0 * mu * lw::frDielectric( mu, n ) / N;
	}
	return 1.0 - ( 1.0 - outside ) / ( n * n );
}

// van de Hulst's s = sqrt( 1 - alpha ) from the albedo A (d'Eon eq. 53.7)
template< class R >
MRT_SSSW R hulst( R A ){
	return R( 4.09712 ) + R( 4.20863 ) * A
		- sqrt( R( 9.59217 ) + R( 41.6808 ) * A + R( 17.7126 ) * A * A );
}
// how fast light fades far inside, per mean free path: 1 / its diffusion length. d'Eon & Krivanek, "Zero-Variance Theory for
//  Efficient Subsurface Scattering", SIGGRAPH 2020 course, eq. 67 (as Cycles' diffusion_length_dwivedi has it):
//  sqrt( 1 - alpha^p ), within 1e-4 of the exact root. Through 1 - alpha = s^2, which a float would lose in alpha near 1
template< class R >
MRT_SSSW R fade( R s ){
	const R lost = s * s < R( 1 - MIN_ALPHA ) ? s * s : R( 1 - MIN_ALPHA ), alpha = R( 1 ) - lost;		// (below MIN_ALPHA it is 1)
	return sqrt( -expm1( ( R( 2.44294 ) - R( 0.0215813 ) * alpha + R( 0.578637 ) / alpha ) * log1p( -lost ) ) );
}

// one channel's medium from its albedo A (0..1) and profile width d (scene units):
//  sigma_t, alpha (sigma_s / sigma_t) and the throughput's starting scale; turn: turnShare, or 0
template< class R >
MRT_SSSW void coefficients( R A, R d, R& sigmaT, R& alpha, R& scale, R turn ){
	A = A < R( 0 ) ? R( 0 ) : ( A > R( 1 ) ? R( 1 ) : A );
	const R s = hulst( turn > R( 0 ) ? A / ( R( 1 ) - turn + turn * A ) : A );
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
	if( turn > R( 0 ) ){
		// (from 0.99 on the ratio is all but its limit 1 / (1 - turn), and s, near 0 there, is van de Hulst's rounding)
		const R B = A < R( 0.99 ) ? A : R( 0.99 );
		sigmaT = sigmaT * fade( hulst( B ) ) / fade( hulst( B / ( R( 1 ) - turn + turn * B ) ) );
	}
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

// the same by v_c T_c. v: the start weights, > 0, fixed for the whole walk (T holds the walk alone). Any v known before the
//  walk gives each channel the right mean, scatter and leave below taking w as it is here; and neither of them raises
//  sum_c v_c T_c. So with v = the product of the path's earlier walks' T, that product stays <= 3 however often the path
//  goes in. With v = 1 it could grow threefold at each walk: 1287 after 8 (radii 1 .46 .22), rare paths that show as dots.
//  v = 1 gives pickChannel's w, bit for bit
template< class R >
MRT_SSSW int pickWeighted( const R T[3], const R v[3], R u, R w[3] ){
	const R g[3] = { v[0] * T[0], v[1] * T[1], v[2] * T[2] };
	return pickChannel( g, u, w );
}
// v from what the channels bring, a, over its largest. A channel that brings nothing does not walk (T starts at 0: nothing
//  would hold its T); a weak one counts as a millionth at least, so T stays in a float's range. All gone: as 1
template< class R >
MRT_SSSW void startWeights( const R a[3], R v[3], R T[3] ){
	const R m = a[0] > a[1] ? a[0] : a[1], most = m > a[2] ? m : a[2];
	for( int c = 0; c < 3; c++ ){
		v[c] = R( 1 );
		if( !( most > R( 0 ) ) ) continue;
		v[c] = a[c] / most;
		if( !( v[c] > R( 0 ) ) ) T[c] = R( 0 );
		else if( v[c] < R( 1e-6 ) ) v[c] = R( 1e-6 );
	}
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
