// *****************************************************************************
//    file: gpu/shared/spectral_gpu.h
// purpose: spectral.h on the GPU (feature group C): a camera path's wavelength and
//          its starting throughput, the reference white W, RGB colours as
//          reflectance spectra (the three-band upsampler), lamps with spectra
//          (path.cc lightAt) and fluorescent dyes (spectral::Fluorescence).
//          The curves are built by the CPU code (spectral.h) and copied into one
//          pool (gpu_host.cc); this only reads them, as Curve::at does.
// *****************************************************************************

#ifndef MRT_GPU_SPECTRAL_H
#define MRT_GPU_SPECTRAL_H

#include "hd.h"
#include "types.h"
#include "lamp_draw.h"
#include "glass.h"			// sampleWavelength (spectrum.h's table)

namespace mrt {

// spectral::Curve::at: linear between the 1 nm values, 0 outside 300 .. 830 nm
MRT_HD float curveAt( const float* c, float l ){
	const float x = l - SPEC_LMIN;
	if( !( x >= 0.0f ) || x > (float)( SPEC_N - 1 ) ) return 0.0f;
	int i = (int)x;
	i = i < SPEC_N - 2 ? i : SPEC_N - 2;
	const float f = x - i;
	return c[i] * ( 1.0f - f ) + c[i + 1] * f;
}

MRT_HD float specWhite( const GpuSpectral& S, float l ){ return curveAt( S.pool + S.white, l ); }

// spectral::reflectance: an RGB colour's reflectance at l (the throughput takes it as a grey)
MRT_HD float specReflectance( const GpuSpectral& S, float3 A, float l ){
	float rho = 0.0f;
	for( int c = 0; c < 3; c++ ){
		const float a = S.Minv[3 * c] * A.x + S.Minv[3 * c + 1] * A.y + S.Minv[3 * c + 2] * A.z;
		if( a > 0.0f ) rho += a * curveAt( S.pool + S.band[c], l );
	}
	return fminf_( rho, 1.0f );
}
// surface_look.h fuzzAt: the fuzz's RGB colour c at l; over its largest number, as c goes over 1; a grey one is itself
MRT_HD float specFuzz( const GpuSpectral& S, float3 c, float l ){
	if( c.x == c.y && c.y == c.z ) return c.x;
	const float m = max3( c );
	return m * specReflectance( S, c / m, l );
}
// spectral::bandShares, of a film's colour on rough glass; specExtinction then takes it to a wavelength (byBands). Minv: GpuSpectral's
MRT_HD float3 specShares( const float* Minv, float3 R ){
	float a[3];
	for( int c = 0; c < 3; c++ ) a[c] = clampf( Minv[3 * c] * R.x + Minv[3 * c + 1] * R.y + Minv[3 * c + 2] * R.z, 0.0f, 1.0f );
	return f3( a[0], a[1], a[2] );
}
// spectral::extinction: an RGB extinction (refract_extinct) at l, the three bands' mix of its numbers
MRT_HD float specExtinction( const GpuSpectral& S, float3 e, float l ){
	return e.x * curveAt( S.pool + S.band[0], l ) + e.y * curveAt( S.pool + S.band[1], l ) + e.z * curveAt( S.pool + S.band[2], l );
}

// a shadow ray through thin-walled sheets: what reaches the light at four wavelengths, in the three words that hold an
//  RGB path's: 11 bits a wavelength (a quarter nm), 13 bits its share (rounded by 6e-5 at a sheet)
MRT_HD void sheetsPack( const float* l, const float* t, unsigned* w ){
	unsigned v[4];
	for( int k = 0; k < 4; k++ ) v[k] = (unsigned)( clampf( ( l[k] - SPEC_LMIN ) / (float)( SPEC_N - 1 ), 0.0f, 1.0f ) * 2047.0f + 0.5f ) << 13
		| (unsigned)( clampf( t[k], 0.0f, 1.0f ) * 8191.0f + 0.5f );
	for( int c = 0; c < 3; c++ ) w[c] = v[c] | ( v[3] >> ( 8 * c ) & 255u ) << 24;
}
MRT_HD void sheetsUnpack( const unsigned* w, float* l, float* t ){
	const unsigned v[4] = { w[0] & 0xffffffu, w[1] & 0xffffffu, w[2] & 0xffffffu, w[0] >> 24 | w[1] >> 24 << 8 | w[2] >> 24 << 16 };
	for( int k = 0; k < 4; k++ ){
		l[k] = SPEC_LMIN + (float)( v[k] >> 13 ) * ( (float)( SPEC_N - 1 ) / 2047.0f );
		t[k] = (float)( v[k] & 8191u ) * ( 1.0f / 8191.0f );
	}
}

// spectral::cameraWavelength: lambda from u, and beta = w(lambda) / pdf x k x W(lambda)
MRT_HD float cameraWavelength( const GpuSpectral& S, const float* lambdaW, const float* lambdaCdf, float u, float3& beta ){
	if( S.draw >= 0 ){		// mrt-185: from the lamps (spectral.h LampDraw::wavelength)
		const float* t = S.pool + S.draw;
		const float l = lampdraw::draw( t, clampf( u, 0.0f, 0.99999994f ), SPEC_LMIN + ( SPEC_N - 1 ) );
		float f;
		const int i = lampdraw::stepOf( l, f ), b = i - (int)( LAMBDA_MIN_NM - SPEC_LMIN );
		const float p = t[i] * lampdraw::lineAt( t, l ) / t[3 * SPEC_N] * LAMBDA_BINS;
		beta = f3( 0 );
		if( b >= 0 && b < LAMBDA_BINS && p > 0.0f )
			beta = f3( lambdaW[3 * b] * S.k[0], lambdaW[3 * b + 1] * S.k[1], lambdaW[3 * b + 2] * S.k[2] ) * ( specWhite( S, l ) / p );
		return l;
	}
	float3 fac;
	const float l = sampleWavelength( lambdaW, lambdaCdf, u, fac );
	const float W = specWhite( S, l );
	beta = f3( fac.x * S.k[0] * W, fac.y * S.k[1] * W, fac.z * S.k[2] * W );
	return l;
}

// scene.h loneU (mrt-202; S.shape >= 0): the hero's u of the 4 that stand at u0 + k / 4, u0 below 1 / 4
MRT_HD float loneU( const GpuSpectral& S, float u0, float v, float* often ){
	const float u = u0 + 0.25f * (float)lampdraw::loneLane( S.pool + S.draw, S.pool + S.shape, u0, 4, v, often );
	return u < 1.0f ? u : 0.99999994f;
}

// spectral.h LampDraw::plain: what takes the draw's own factor out of a throughput; 1: off
MRT_HD float specPlain( const GpuSpectral& S, float l ){
	if( S.draw < 0 ) return 1.0f;
	const float* t = S.pool + S.draw;
	if( S.eye ) return lampdraw::lineAt( t, l ) / t[3 * SPEC_N];
	const float w = specWhite( S, l );
	return w > 0.0f ? 3.0f * LAMBDA_BINS * lampdraw::lineAt( t, l ) / ( w * t[3 * SPEC_N] ) : 0.0f;
}

// path.cc lightAt: light li's colour for light of wavelength l reaching a path whose
//  throughput holds the reference white at lr; l = lr, or an RGB path (0): getColor()
MRT_HD float3 lightAt( const GpuSpectral& S, const GpuLight& L, int li, float l, float lr ){
	const int spd = S.on ? S.lightSpd[li] : -1;
	if( l <= 0.0f || ( spd < 0 && l == lr ) )
		return L.color;
	const float W = specWhite( S, lr );
	if( spd >= 0 )
		return S.lightBase[li] * ( curveAt( S.pool + spd, l ) / W );
	return L.color * ( specWhite( S, l ) / W );
}

//////////// spectral::Fluorescence ////////////

MRT_HD float fluorAbsorb( const GpuSpectral& S, const GpuFluor& F, float l ){ return curveAt( S.pool + F.a, l ); }

// the integral of a(x) x from 300 nm to l
MRT_HD float fluorCumAt( const GpuSpectral& S, const GpuFluor& F, float l ){
	const float* cum = S.pool + F.cum;
	const float x = l - SPEC_LMIN;
	if( !( x > 0.0f ) ) return 0.0f;
	if( x >= (float)( SPEC_N - 1 ) ) return cum[SPEC_N - 1];
	const int j = (int)x;
	return cum[j] + S.pool[F.seg + j] * ( x - j );
}

// F(lo): the dye's re-emission at lo for unit light at every shorter wavelength
MRT_HD float fluorReemission( const GpuSpectral& S, const GpuFluor& F, float lo ){
	return lo > 0.0f ? F.yield * curveAt( S.pool + F.e, lo ) * fluorCumAt( S, F, lo ) / lo : 0.0f;
}

// the wavelength the light seen at lo came from, in proportion to a(l) l below lo; 0: none
MRT_HD float fluorSampleSource( const GpuSpectral& S, const GpuFluor& F, float u, float lo ){
	const float total = fluorCumAt( S, F, lo );
	if( total <= 0.0f ) return 0.0f;
	const float* cum = S.pool + F.cum;
	const float* seg = S.pool + F.seg;
	const float t = clampf( u, 0.0f, 0.99999994f ) * total;
	int lo_ = 0, hi = SPEC_N + 1;		// std::upper_bound: the first cum > t
	while( lo_ < hi ){
		const int mid = ( lo_ + hi ) >> 1;
		if( cum[mid] <= t ) lo_ = mid + 1; else hi = mid;
	}
	int j = lo_ - 1;
	j = j < 0 ? 0 : j > SPEC_N - 1 ? SPEC_N - 1 : j;
	while( j > 0 && seg[j] <= 0.0f ) j--;
	const float l = seg[j] > 0.0f ? SPEC_LMIN + j + ( t - cum[j] ) / seg[j] : SPEC_LMIN + j + 0.5f;
	return fminf_( l, lo );
}

// ... drawn from the lamps where the dye has a table (spectral.h LampDraw::source); r: the
//  weight that makes up for it (1: there is none)
MRT_HD float fluorSource( const GpuSpectral& S, const GpuFluor& F, float u, float lo, float& r ){
	r = 1.0f;
	if( F.draw < 0 ) return fluorSampleSource( S, F, u, lo );
	const float* t = S.pool + F.draw;
	const float l = lampdraw::draw( t, clampf( u, 0.0f, 0.99999994f ), lo );
	const float a = fluorCumAt( S, F, lo ), g = l > 0.0f ? lampdraw::lineAt( t, l ) : 0.0f;
	if( !( a > 0.0f && g > 0.0f ) ) return 0.0f;
	r = lampdraw::upTo( t, lo ) / ( a * g );
	return l;
}

} // namespace mrt

#endif
