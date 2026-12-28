// *****************************************************************************
//    file: gpu/shared/cam_motion.h
// purpose: The camera at a time in the shutter (mrt-209), for a camera that moves, turns, zooms
//          or refocuses while the shutter is open. One copy for the CPU (mray.cc, lamp_paths.cc,
//          in doubles) and the GPU (in floats).
//
// Its states at evenly spaced shutter keys (view.h motion_view). Between two of them the eye goes
// in a straight line and the axes turn about one axis at an even rate (slerp), as pbrt-v4's
// AnimatedTransform::Interpolate has it (Pharr, Jakob, Humphreys: translation lerped, rotation
// slerped; its camera rays and its joins to the camera, PerspectiveCamera::SampleWi, both take the
// path's own time), and LuxCore's InterpolatedTransform::Sample. The plain numbers go in a
// straight line: they are few steps apart where they change (mray.cc cameraKeys).
//
// The weights: a camera path and a lamp path both draw the time evenly over the shutter, so its
// density cancels in every ratio (lamp.h ratio(), lens_lamps.h ratio()), and each density of the
// camera is the one of the camera at the path's own time.
// *****************************************************************************

#ifndef MRT_GPU_CAM_MOTION_H
#define MRT_GPU_CAM_MOTION_H

#include "lamp.h"

namespace mrt {
namespace cammotion {

template<class V, class R> struct Pose {
	V eye, U, Vv, W;
	R llu, llv, ru, rv, wr;		// lamp.h Cam's
	R halfDiag;
	R aperture, focus;			// the thin lens's; focus: a traced lens's too (<= 0: infinity)
	R filmScale, kPsf;			// mray.cc Camera's
};

template<class R> MRT_LP R mix( R a, R b, R s ){ return a + ( b - a ) * s; }
template<class V, class R> MRT_LP V mixV( const V& a, const V& b, R s ){ return a + ( b - a ) * s; }

// the key before `time` and how far on to the next (n >= 2 keys)
template<class R> MRT_LP int keyAt( int n, R time, R& s ){
	const R x = time * (R)( n - 1 );
	int k = (int)x;
	if( k > n - 2 ) k = n - 2;
	if( k < 0 ) k = 0;
	s = x - (R)k;
	return k;
}

// axes a turned to axes b, the share s of the way: about the one axis that takes a to b, by the angle x s
//  (the slerp of their quaternions, written with the rotation's own axis: b_i = Rot a_i, so the axis
//  lies along the sum of a_i x b_i, of length 2 sin(angle), and 1 + 2 cos(angle) is the sum of a_i . b_i).
//  A turn of nearly half a circle between two keys has no axis to be read off: then straight to the nearer key
template<class V, class R>
MRT_LP void turnAxes( const V& aU, const V& aV, const V& aW, const V& bU, const V& bV, const V& bW, R s, V& U, V& Vv, V& W ){
	const V x = ( cross( aU, bU ) + cross( aV, bV ) + cross( aW, bW ) ) * R( 0.5 );
	const R sn = lamp::root( dot( x, x ) ), cs = ( dot( aU, bU ) + dot( aV, bV ) + dot( aW, bW ) - R( 1 ) ) * R( 0.5 );
	if( !( sn > ( cs > R( 0 ) ? R( 1e-12 ) : R( 1e-5 ) ) ) ){		// no turn: a's own numbers, to the bit (and a half turn: floats and doubles alike)
		const bool a = cs > R( 0 ) || s < R( 0.5 );
		U = a ? aU : bU;  Vv = a ? aV : bV;  W = a ? aW : bW;
		return;
	}
	const V k = x * ( R( 1 ) / sn );
	const R th = (R)atan2( sn, cs ) * s, c = (R)cos( th ), n = (R)sin( th );
	// Rodrigues' formula
	U = aU * c + cross( k, aU ) * n + k * ( dot( k, aU ) * ( R( 1 ) - c ) );
	Vv = aV * c + cross( k, aV ) * n + k * ( dot( k, aV ) * ( R( 1 ) - c ) );
	W = aW * c + cross( k, aW ) * n + k * ( dot( k, aW ) * ( R( 1 ) - c ) );
}

template<class V, class R>
MRT_LP Pose<V, R> poseAt( const Pose<V, R>* keys, int n, R time ){
	R s;
	const int k = keyAt( n, time, s );
	const Pose<V, R>& a = keys[k];
	const Pose<V, R>& b = keys[k + 1];
	Pose<V, R> p;
	p.eye = mixV( a.eye, b.eye, s );
	turnAxes( a.U, a.Vv, a.W, b.U, b.Vv, b.W, s, p.U, p.Vv, p.W );
	p.llu = mix( a.llu, b.llu, s );  p.llv = mix( a.llv, b.llv, s );
	p.ru = mix( a.ru, b.ru, s );  p.rv = mix( a.rv, b.rv, s );
	p.wr = mix( a.wr, b.wr, s );  p.halfDiag = mix( a.halfDiag, b.halfDiag, s );
	p.aperture = mix( a.aperture, b.aperture, s );  p.focus = mix( a.focus, b.focus, s );
	p.filmScale = mix( a.filmScale, b.filmScale, s );  p.kPsf = mix( a.kPsf, b.kPsf, s );
	return p;
}

}	// namespace cammotion
}	// namespace mrt

#endif
