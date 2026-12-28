// *****************************************************************************
//    file: gpu/shared/lamp_glare.h
// purpose: Lamp paths joined to a camera with `bloom` and `diffraction` (mrt-189), one copy for
//          the CPU (lamp_paths.cc) and the GPU (programs.cu).
//
// The camera's ray leaves the lens at o along w0 and is turned to w with chance F, by a pattern
// g that depends on the angle between the two alone (camera_optics.h glareScatter). So light that
// comes in along w is turned to w0 by the same draw, and F and g cancel between the two. Only a
// pixel's measure is that of w0 and not of w: the join's light, reckoned for w, is multiplied by
//     traced lens   |n.w0| / |n.w|, n the front glass's normal at o
//     thin lens     cos^3( w ) / cos^3( w0 ), cosines to the axis (a flat film)
// The weight between the two stays a function of the ray (o, w) alone: both know it.
// mrt-211: a lamp's image in glass, found by a point of a pinhole's film (lamp_image.h), is spread so too, by the thin lens's rule.
// Diffraction moves the film point by s x lambda x kPsf, s from the aperture's pattern: light that
// lands at f belongs to the pixel at f - s x lambda x kPsf.
// *****************************************************************************

#ifndef MRT_GPU_LAMP_GLARE_H
#define MRT_GPU_LAMP_GLARE_H

#include "lamp_lens.h"

namespace optics {

enum { LAMP_TURN_DIMS = 4 };

// Lens space (z the axis, toward the film): light along unit d, turned with chance F, by u[0..1]
template<class T> OPT_HD V3<T> lampTurn( const GlareView& G, T F, V3<T> d, const T* u ){
	if( !( u[0] < F ) ) return d;
	T pdf;
	return glareScatter<T>( G, d, u[0] / F, u[1], pdf );
}

// the traced lens: where the light on its way along d to q of the entrance pupil's plane meets
//  the front glass (q becomes that point), its direction from there, and its factor; false: lost
template<class T> OPT_HD bool lampTurnFront( const LensSystem& L, const GlareView& G, T F, V3<T>& q, V3<T>& d, const T* u, T& f ){
	f = T( 1 );
	if( !( u[0] < F ) ) return true;
	const LensElement& e = L.e[0];
	const V3<T> o = lampStart<T>( L, q, d );
	V3<T> n = v3<T>( 0, 0, -1 );
	T t;
	if( e.nd == 0.0f || e.radius == 0.0f ) t = ( -(T)L.frontZ - o.z ) / d.z;
	else if( !intersectElement<T>( e, -(T)L.frontZ, o, d, t, n ) ) return false;
	const V3<T> w = lampTurn<T>( G, F, d, u );
	const T a = -dot( n, w ), b = -dot( n, d );
	if( !( w.z > T( 0 ) && a > T( 0 ) && b > T( 0 ) ) ) return false;
	q = o + d * t;
	d = w;
	f = a / b;
	return true;
}

}	// namespace optics

#endif
