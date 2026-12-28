// *****************************************************************************
//    file: gpu/shared/lamp_lens.h
// purpose: A lamp path's light through the traced lens to the film (mrt-171), one copy for
//          the CPU (lamp_paths.cc) and the GPU (programs.cu).
//
// Light on its way from a lit point toward a point q of the entrance pupil's plane meets
// only glass that bends it one way at each wavelength, so it lands on one film point or is
// stopped by the blades or a rim (camera_optics.h traceToFilm; pbrt-v4 has the same trace but
// leaves RealisticCamera::SampleWi out). Refraction keeps area x direction cosines (dA dx dy;
// camera_optics.h rayJacobianExact), so with the camera's film weight cos^4 / rearZ^2 x
// weightNorm a pixel of area Ap gets
//     weightNorm / Ap  integral dA(q) cos(q) dOmega  L ,
// and with q even on a disc of radius r: gain = weightNorm pi r^2 / Ap (lampLensSetup).
// *****************************************************************************

#ifndef MRT_GPU_LAMP_LENS_H
#define MRT_GPU_LAMP_LENS_H

#include "../../camera_optics.h"

namespace optics {

// Lens space: from in front of the lens along unit d (d.z > 0), a line through q
template<class T> OPT_HD V3<T> lampStart( const LensSystem& L, V3<T> q, V3<T> d ){
	return q + d * ( ( -(T)L.frontZ - (T)L.e[0].apRadius - q.z ) / d.z );
}

// how far before q the line meets the front glass (mm), where the camera's rays start
template<class T> OPT_HD bool lampFront( const LensSystem& L, V3<T> q, V3<T> d, T& back ){
	const LensElement& e = L.e[0];
	const V3<T> o = lampStart<T>( L, q, d );
	T t;
	V3<T> n;
	if( e.nd == 0.0f || e.radius == 0.0f ) t = ( -(T)L.frontZ - o.z ) / d.z;
	else if( !intersectElement<T>( e, -(T)L.frontZ, o, d, t, n ) ) return false;
	back = ( q.z - o.z ) / d.z - t;
	return true;
}

// the film point (mm) it reaches at wavelength lambda; false: stopped, or on a part of the
//  rear glass the camera draws no rays from (sampleExitPupil's bounds)
template<class T> OPT_HD bool lampFilm( const LensSystem& L, V3<T> q, V3<T> d, T lambda, T& fx, T& fy ){
	V3<T> pF, pR;
	if( !traceToFilm<T>( L, lampStart<T>( L, q, d ), d, lambda, pF, pR ) ) return false;
	fx = pF.x;  fy = pF.y;
	return pupilArea<T>( L, fx, fy, pR.x, pR.y ) > T( 0 );
}

}	// namespace optics

#endif
