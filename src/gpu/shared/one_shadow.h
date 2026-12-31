// *****************************************************************************
//    file: one_shadow.h
// purpose: a few shadow rays for all the lamps that have a size and the glowing surfaces together, at each point of a path (mrt-223). The sun, the sky
//          and lamps without a size keep a ray of their own.
//
// Every light sample is drawn as ever, and what it would bring is worked out as if nothing stood in the way: c, their sum S. k of them are picked, at the
//  places ( u + j ) S / k, j = 0 .. k - 1, of the row of all c: one that is met m times is traced once and counts m S / ( k c ) times. It is met k c / S
//  times in the mean, so the mean is the sum of c V, V what a ray lets by, as with a ray for each. That needs c > 0 wherever c V is not 0, so c is taken
//  over all colours and lanes. Every weight against the bounces and the lamp paths stays what it was: the samples and their densities are the same.
// k: past the first surface 1; there from 1 to one for each sample, by what the passes that teach have found to be worth the time (lamp_learn.h Worth): one ray
//  for the 32 of two lamps saved a third of the time and made five times the noise in their soft shadows (MEASURED, the wine). Where nothing taught: all.
// (Resampled importance sampling, Talbot, Cline and Egbert 2005, as in Wyman et al. 2023, "A Gentle Introduction to ReSTIR", 3.1: "the target function
//  must be positive whenever f is non-zero". The candidates there share one integral; here each has its own, and the sum of them is wanted.)
// *****************************************************************************

#ifndef ONE_SHADOW_H
#define ONE_SHADOW_H

#ifdef __CUDACC__
#define MRT_OS static __forceinline__ __device__
#else
#define MRT_OS inline
#endif

namespace mrt { namespace oneshadow {

// how often the sample at [ before, before + c ) in the row of S is met by the k places
template<class R> MRT_OS int times( R before, R c, R S, int k, R u ){
	const R a = before / S * R( k ) - u, b = ( before + c ) / S * R( k ) - u;
	int lo = (int)a, hi = (int)b;		// (rounded up: the places j >= a, j < b)
	if( a > R( lo ) ) lo++;
	if( b > R( hi ) ) hi++;
	if( lo < 0 ) lo = 0;
	if( hi > k ) hi = k;
	return hi > lo ? hi - lo : 0;
}

} }

#endif
