// *****************************************************************************
//    file: tonemap.h
// purpose: Filmic tone mapping of the linear image, after denoising and before
//          the 8-bit write: `tonemap none|aces|agx` and `exposure EV`.
//
//   none  the image as before: x 2^EV, clamped to [0,1], written with no sRGB
//         step (mray's colours have always been display values). The default.
//   aces  Stephen Hill's fit of the ACES RRT + sRGB ODT, from MJP's BakingLab
//         (BakingLab/ACES.hlsl, MIT licence, (c) 2016 MJP; the fit is Hill's),
//         then the sRGB transfer function.
//   agx   an AgX-style view transform, written here after Troy Sobotka's AgX
//         method (no AgX code is under a licence we can use: the iolite "minimal
//         AgX" post is all rights reserved, and sobotka/AgX has no licence):
//           1. inset: pull each colour a little toward its own grey (20%), so a
//              bright saturated colour goes to white instead of clipping to a
//              hue (AgX's "path to white");
//           2. log2 encoding relative to mid grey 0.18, over AgX's range
//              -12.47 .. +4.03 stops (white is ~16x mid grey);
//           3. a sigmoid per channel through mid grey (kept at 0.46 on screen, as
//              sRGB would show it), slope 3.0 there (2.4 would be sRGB's own
//              contrast; 3.0 is the "punchy" default: deeper blacks, less wash),
//              toe and shoulder of the form t / (1 + t^p)^(1/p) (Sobotka's
//              hyperbolic family), p = 2.0 in the toe (dark tones go to black
//              faster), 1.5 in the shoulder (soft roll-off to white);
//           4. back to linear (power 2.2), outset (the inset undone in full, so
//              mid tones keep their saturation), sRGB transfer.
//         It is not bit-exact AgX; it has AgX's shape and range.
// The sRGB transfer function is IEC 61966-2-1.
// *****************************************************************************

#ifndef TONEMAP_H
#define TONEMAP_H

#include <cmath>
#include <algorithm>
#include <gm.h>
#include "scene.h"

namespace tonemap {

inline double srgbOetf( double c ){
	c = std::min( 1.0, std::max( 0.0, c ) );
	return c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow( c, 1.0 / 2.4 ) - 0.055;
}

// sRGB-encoded -> linear, per channel (clamped to [0,1] first)
inline gmVector3 srgbDecode( const gmVector3& c ){
	gmVector3 r;
	for( int i = 0; i < 3; i++ ){
		double v = std::min( 1.0, std::max( 0.0, c[i] ) );
		r[i] = v <= 0.04045 ? v / 12.92 : std::pow( ( v + 0.055 ) / 1.055, 2.4 );
	}
	return r;
}

inline gmVector3 mat3( const double m[3][3], const gmVector3& c ){
	return gmVector3( m[0][0] * c[0] + m[0][1] * c[1] + m[0][2] * c[2],
	                  m[1][0] * c[0] + m[1][1] * c[1] + m[1][2] * c[2],
	                  m[2][0] * c[0] + m[2][1] * c[1] + m[2][2] * c[2] );
}

// ACES: BakingLab/ACES.hlsl (MIT), Stephen Hill's fit
inline gmVector3 aces( const gmVector3& c ){
	// sRGB => XYZ => D65_2_D60 => AP1 => RRT_SAT
	static const double in[3][3] = {
		{ 0.59719, 0.35458, 0.04823 },
		{ 0.07600, 0.90834, 0.01566 },
		{ 0.02840, 0.13383, 0.83777 } };
	// ODT_SAT => XYZ => D60_2_D65 => sRGB
	static const double out[3][3] = {
		{  1.60475, -0.53108, -0.07367 },
		{ -0.10208,  1.10813, -0.00605 },
		{ -0.00327, -0.07276,  1.07602 } };
	gmVector3 v = mat3( in, c ), r;
	for( int i = 0; i < 3; i++ ){
		double a = v[i] * ( v[i] + 0.0245786 ) - 0.000090537;
		double b = v[i] * ( 0.983729 * v[i] + 0.4329510 ) + 0.238081;
		r[i] = a / b;
	}
	r = mat3( out, r );
	r.clamp( 0.0, 1.0 );
	return r;
}

// AgX-style (see the top of this file)
static const double AGX_MIN_EV = -12.47393, AGX_MAX_EV = 4.026069;
static const double AGX_INSET = 0.20, AGX_OUTSET = AGX_INSET;
static const double AGX_SLOPE = 3.0, AGX_TOE_POWER = 2.0, AGX_SHOULDER_POWER = 1.5;

inline double agxHyperbola( double t, double p ){
	return t / std::pow( 1.0 + std::pow( t, p ), 1.0 / p );
}

// log-encoded x in [0,1] -> display-encoded y in [0,1]
inline double agxCurve( double x ){
	const double x0 = -AGX_MIN_EV / ( AGX_MAX_EV - AGX_MIN_EV );	// where mid grey lands
	const double y0 = std::pow( 0.18, 1.0 / 2.2 );					// ... and shows
	if( x >= x0 ){
		double k = AGX_SLOPE / ( 1.0 - y0 );
		const double p = AGX_SHOULDER_POWER;
		return y0 + ( 1.0 - y0 ) * agxHyperbola( k * ( x - x0 ), p ) / agxHyperbola( k * ( 1.0 - x0 ), p );
	}
	double k = AGX_SLOPE / y0;
	const double p = AGX_TOE_POWER;
	return y0 - y0 * agxHyperbola( k * ( x0 - x ), p ) / agxHyperbola( k * x0, p );
}

// mix each channel toward the colour's luminance (Rec.709 weights) by a
inline gmVector3 agxMixToGrey( const gmVector3& c, double a ){
	double Y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
	return c * ( 1.0 - a ) + gmVector3( Y, Y, Y ) * a;
}

inline gmVector3 agx( gmVector3 c ){
	for( int i = 0; i < 3; i++ ) c[i] = std::max( c[i], 0.0 );
	c = agxMixToGrey( c, AGX_INSET );
	gmVector3 y;
	for( int i = 0; i < 3; i++ ){
		double x = ( std::log2( std::max( c[i], 1e-10 ) / 0.18 ) - AGX_MIN_EV ) / ( AGX_MAX_EV - AGX_MIN_EV );
		x = std::min( 1.0, std::max( 0.0, x ) );
		y[i] = std::pow( agxCurve( x ), 2.2 );		// back to linear
	}
	// outset: undo most of the inset (the inverse of a mix toward grey by b)
	double Y = 0.2126 * y[0] + 0.7152 * y[1] + 0.0722 * y[2];
	y = ( y - gmVector3( Y, Y, Y ) * AGX_OUTSET ) / ( 1.0 - AGX_OUTSET );
	y.clamp( 0.0, 1.0 );
	return y;
}

// The whole step for one pixel: linear colour in, display value in [0,1] out.
inline gmVector3 apply( gmVector3 c, ToneMap tm, double exposure ){
	if( exposure != 0.0 )
		c = c * std::pow( 2.0, exposure );
	if( tm == TONEMAP_NONE ){
		c.clamp( 0.0, 1.0 );
		return c;
	}
	gmVector3 lin = tm == TONEMAP_ACES ? aces( c ) : agx( c );
	return gmVector3( srgbOetf( lin[0] ), srgbOetf( lin[1] ), srgbOetf( lin[2] ) );
}

} // namespace tonemap

#endif
