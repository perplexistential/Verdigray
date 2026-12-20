// *****************************************************************************
//    file: gpu/shared/sss.h
// purpose: Subsurface scattering on the GPU: scene.cc's Christensen-Burley
//          profile (Pixar Tech Memo 15-04, 2015) in floats, and the stratum
//          offsets of Scene::calcSubsurface. The probe rays that find the entry
//          points, and their direct light, are programs.cu's calcSubsurface.
//
// R(r) = A ( e^(-r/d) + e^(-r/(3d)) ) / ( 8 pi d r ), d per channel.
// *****************************************************************************

#ifndef MRT_GPU_SSS_H
#define MRT_GPU_SSS_H

#include "hd.h"

namespace mrt {
namespace sss {

// the radial density (per unit area) of the profile of width d: R(r) / A
MRT_HD float pdfArea( float r, float d ){
	return ( expf( -r / d ) + expf( -r / ( 3.0f * d ) ) ) / ( 8.0f * PI * d * r );
}
// a radius from the profile: a mix of exponentials (weights 1/4, 3/4), u in [0,1)
MRT_HD float sampleR( float d, float u ){
	if( u < 0.25f )
		return d * -logf( 1.0f - u / 0.25f );
	return 3.0f * d * -logf( 1.0f - ( u - 0.25f ) / 0.75f );
}
// CDF(rMax) = 0.999
MRT_HD float rMax( float d ){ return 3.0f * d * logf( 750.0f ); }

// calcSubsurface's offsets (scene.cc): axis, channel, radius and angle strata
struct Strata {
	int axisOff, chOff, s, S, lightOff;
	int sCut;		// the slice of radius and angle (sampler.h openStratum)
	float rOff, phiOff;
	// h: the pixel's hash for DIM_SSS; s: its shuffled sample index; S: next pow2 of
	//  the pixel's sample count (sampler.h shuffledK)
	MRT_HD void fromHash( uint64_t h, int s_, int S_ ){
		S = S_;  s = sCut = s_;
		axisOff = (int)( ( h & 3 ) + s ) % 4;
		chOff = (int)( ( ( h >> 2 ) % 3 ) + s ) % 3;
		rOff = ( ( h >> 8 ) & 0xffffff ) / 16777216.0f;
		phiOff = ( ( h >> 32 ) & 0xffffff ) / 16777216.0f;
		lightOff = (int)( ( h >> 56 ) & 0xff );
	}
};

} // namespace sss
} // namespace mrt

#endif
