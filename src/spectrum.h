// *****************************************************************************
//    file: spectrum.h
// purpose: Dispersion (`dispersion ABBE` on a glass or liquid): an index of
//          refraction that depends on the wavelength, so white light through a
//          prism or a gem splits into a rainbow. path.cc and photon.cc use it.
//
// The renderer is RGB. A path (or photon) stays RGB until it first meets a
// dispersive surface; there it picks ONE wavelength lambda, its throughput is
// multiplied by that wavelength's RGB weights (below), and from then on every
// dispersive surface it meets refracts with n(lambda). This is hero-wavelength
// spectral sampling (Wilkie, Nawaz, Droske, Weidlich and Hanika, "Hero
// Wavelength Spectral Sampling", EGSR 2014) collapsed to the hero wavelength at
// a dispersive specular event, as pbrt-v4 does (SampledWavelengths::
// TerminateSecondary(), called by its DielectricBxDF when the IOR varies with
// wavelength): the secondary wavelengths' pdfs through a delta refraction are 0,
// so only the hero survives. Here the "secondary wavelengths" before the event
// are the RGB channels themselves. Non-dispersive paths never pick one, and
// render exactly as before.
//
// The index: refract_index is n_d (at the helium d line, 587.6 nm) and ABBE is
// V_d = (n_d - 1) / (n_F - n_C), the number glass catalogues give (crown glass
// about 60, dense flint about 25, diamond about 55, water about 56). From them,
// Cauchy's two-term equation n(lambda) = A + B / lambda^2 (lambda in micrometres)
// is fitted through n_d with n_F - n_C = (n_d - 1) / V_d. Lower V, wider rainbow.
//
// Wavelength to RGB: the CIE 1931 colour matching functions by Wyman, Sloan and
// Shirley's multi-lobe Gaussian fit ("Simple Analytic Approximations to the CIE
// XYZ Color Matching Functions", JCGT 2(2), 2013), to linear sRGB (D65), with the
// negative (out-of-gamut) parts clipped, then each channel scaled so that its
// mean over the sampled wavelengths is 1: a white path stays white on average,
// and energy is kept per channel. Lambda is drawn from 360 to 830 nm in proportion
// to R + G + B (a 1 nm table), so the weights a path takes always sum to 3: the
// rainbow adds colour noise only, no brightness noise.
// *****************************************************************************

#ifndef SPECTRUM_H
#define SPECTRUM_H

#include <cmath>
#include <algorithm>
#include <gm.h>

namespace spectrum {

constexpr double LAMBDA_MIN = 360.0, LAMBDA_MAX = 830.0;	// nm
constexpr int    BINS = 470;							// 1 nm each

// the Fraunhofer lines the Abbe number is defined on (micrometres)
constexpr double LAMBDA_D = 0.5875618, LAMBDA_F = 0.4861327, LAMBDA_C = 0.6562725;

// n(lambda) for a glass of index nd and Abbe number V (Cauchy, A + B / lambda^2)
inline double cauchyIOR( double nd, double V, double lambdaNm ){
	if( V <= 0.0 )
		return nd;
	const double l = lambdaNm * 1e-3;
	const double B = ( nd - 1.0 ) / ( V * ( 1.0 / ( LAMBDA_F * LAMBDA_F ) - 1.0 / ( LAMBDA_C * LAMBDA_C ) ) );
	const double A = nd - B / ( LAMBDA_D * LAMBDA_D );
	return A + B / ( l * l );
}

// Wyman, Sloan and Shirley 2013, the multi-lobe fit (their eq. 2 - 4)
inline double piecewiseGauss( double x, double mu, double s1, double s2 ){
	const double t = ( x - mu ) / ( x < mu ? s1 : s2 );
	return exp( -0.5 * t * t );
}
inline void cieXYZ( double l, double& X, double& Y, double& Z ){
	X = 1.056 * piecewiseGauss( l, 599.8, 37.9, 31.0 ) + 0.362 * piecewiseGauss( l, 442.0, 16.0, 26.7 )
	  - 0.065 * piecewiseGauss( l, 501.1, 20.4, 26.2 );
	Y = 0.821 * piecewiseGauss( l, 568.8, 46.9, 40.5 ) + 0.286 * piecewiseGauss( l, 530.9, 16.3, 31.1 );
	Z = 1.217 * piecewiseGauss( l, 437.0, 11.8, 36.0 ) + 0.681 * piecewiseGauss( l, 459.0, 26.0, 13.8 );
}

// The table: per 1 nm bin, the RGB weight (each channel's mean over the range = 1)
//  and the CDF of R + G + B for sampling. Built once (a function-local static).
struct Table {
	double w[BINS][3];
	double cdf[BINS + 1];
	Table( void ){
		double sum[3] = { 0, 0, 0 };
		for( int i = 0; i < BINS; i++ ){
			double X, Y, Z;
			cieXYZ( LAMBDA_MIN + i + 0.5, X, Y, Z );
			const double rgb[3] = {
				 3.2406 * X - 1.5372 * Y - 0.4986 * Z,
				-0.9689 * X + 1.8758 * Y + 0.0415 * Z,
				 0.0557 * X - 0.2040 * Y + 1.0570 * Z };
			for( int c = 0; c < 3; c++ ){
				w[i][c] = std::max( 0.0, rgb[c] );
				sum[c] += w[i][c];
			}
		}
		cdf[0] = 0.0;
		for( int i = 0; i < BINS; i++ ){
			for( int c = 0; c < 3; c++ )
				w[i][c] *= BINS / sum[c];		// mean 1 over the bins
			cdf[i + 1] = cdf[i] + w[i][0] + w[i][1] + w[i][2];
		}
		for( int i = 1; i <= BINS; i++ )
			cdf[i] /= cdf[BINS];
	}
};
inline const Table& table( void ){
	static const Table t;
	return t;
}

// A wavelength from u in [0,1): lambda (nm), and the factor the throughput takes,
//  weight(lambda) / pdf(lambda): its mean is (1, 1, 1), its R + G + B is always 3.
inline double sampleWavelength( double u, gmVector3& factor ){
	const Table& t = table();
	u = std::min( std::max( u, 0.0 ), 1.0 - 1e-12 );
	int i = (int)( std::upper_bound( t.cdf, t.cdf + BINS + 1, u ) - t.cdf ) - 1;
	i = std::min( std::max( i, 0 ), BINS - 1 );
	while( i < BINS - 1 && t.cdf[i + 1] <= t.cdf[i] ) i++;		// skip empty bins
	const double span = t.cdf[i + 1] - t.cdf[i];
	const double frac = span > 0.0 ? ( u - t.cdf[i] ) / span : 0.5;
	const double s = t.w[i][0] + t.w[i][1] + t.w[i][2];
	factor = s > 0.0 ? gmVector3( t.w[i][0], t.w[i][1], t.w[i][2] ) * ( 3.0 / s ) : gmVector3( 1, 1, 1 );
	return LAMBDA_MIN + i + frac;
}

} // namespace spectrum

#endif
