// *****************************************************************************
//    file: gpu/shared/fresnel.h
// purpose: A smooth face of glass, for the processor (doubles) and the card (floats, or
//          doubles for the lamp images): how much of the light it mirrors, and where the
//          mirrored and the refracted ray go. One copy for the camera's paths, the lamp
//          paths, the photons and the lamp images' points. The rough face is surface.h's
//          RoughGlass, by the same reflectance at its facet.
// *****************************************************************************

#ifndef MRT_GPU_FRESNEL_H
#define MRT_GPU_FRESNEL_H

#include <math.h>

#if defined( __CUDACC__ )
#  define MRT_FR __host__ __device__ __forceinline__
#else
#  define MRT_FR inline
#endif

namespace mrt {

// unpolarised Fresnel reflectance of a smooth dielectric (pbrt-v4 FrDielectric);
//  cosI, cosT > 0, eta = n_incident / n_transmitted
template<class R> MRT_FR R fresnelDielectric( R cosI, R cosT, R eta ){
	const R rs = ( eta * cosI - cosT ) / ( eta * cosI + cosT ), rp = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
	return R( 0.5 ) * ( rs * rs + rp * rp );
}

// a ray that meets such a face, or a facet of one, at the cosine cosI > 0
template<class R> struct Bend {
	R cosI, eta;
	R sin2T, cosT;		// the refracted ray's; sin2T from 1 on: there is none, total reflection (cosT 0, F 1)
	R F;				// the share that is mirrored
	MRT_FR Bend( R c, R e ): cosI( c ), eta( e ), cosT( R( 0 ) ), F( R( 1 ) ){
		const R s2 = R( 1 ) - c * c;
		sin2T = e * e * ( s2 > R( 0 ) ? s2 : R( 0 ) );
		if( sin2T < R( 1 ) ){
			cosT = sqrt( R( 1 ) - sin2T );
			F = fresnelDielectric( c, cosT, e );
		}
	}
	// where a ray along the unit d goes; n: the face's or the facet's normal, turned to the ray. (Not normalised)
	template<class V> MRT_FR V way( const V& d, const V& n, bool mirrored ) const {
		return mirrored ? d + n * ( R( 2 ) * cosI ) : d * eta + n * ( eta * cosI - cosT ); }
};

}	// namespace mrt

#endif
