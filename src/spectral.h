// *****************************************************************************
//    file: spectral.h
// purpose: Light and colour by wavelength, for the effects that need it: lamps
//          with real spectra (`spectrum` on a light) and fluorescent materials
//          (`fluorescence`). path.cc uses it; spectrum.h has the colour matching
//          functions and the wavelength sampling it builds on.
//
// A scene that uses none of these tokens never comes here: its paths stay RGB
// (and a dispersive one picks its wavelength at the glass, as before).
//
// A scene that does: every camera path picks one wavelength lambda (spectrum.h's
// sampleWavelength, the hero-wavelength sampling dispersion uses) and its
// throughput starts as
//     beta = w(lambda) / pdf(lambda) x k x W(lambda)
// w the CIE 1931 colour matching functions taken to linear sRGB (spectrum.h),
// W the reference white (below), k per-channel gains that make W come out (1, 1, 1).
// The W(lambda) in the throughput is what lets every RGB thing in the scene stay
// as it is: an RGB light, emission, background or sky of colour C is read as the
// spectrum C x W(lambda) (white light is the reference white), and adding it is
// the same mul(beta, C) as before. Its expected value over lambda is C again,
// exactly, so RGB parts of a spectral scene look as they did. A lamp with a
// spectrum S adds base x S(lambda) / W(lambda) in place of C. A fluorescent
// surface moves the path to a shorter wavelength lambda' (the light it absorbed):
// the throughput then takes W(lambda') / W(lambda), so RGB sources are read at
// lambda' from there on.
//
// The reference white is a 6504 K blackbody (Planck's law): RGB white light is
// daylight-coloured, and `blackbody 6500` (spectrum.h) is about white too. It
// is not the CIE D65 table (whose bumps would need its data); for these effects
// the difference does not show.
//
// Spectra here are tabulated every 1 nm from 300 to 830 nm (UV-A and the violet
// that a blacklight gives off, up to the end of the matching functions), linear
// in between, 0 outside.
// *****************************************************************************

#ifndef SPECTRAL_H
#define SPECTRAL_H

#include "spectrum.h"
#include "gpu/shared/lamp_draw.h"
#include <gmVec3.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <algorithm>
#include <vector>

namespace spectral {

constexpr double LMIN = 300.0, LMAX = 830.0;
constexpr int    N = 531;					// values at 300, 301, ... 830 nm

// a spectrum: values at 1 nm steps, linear in between
struct Curve {
	float v[N] = {};
	double at( double l ) const {
		const double x = l - LMIN;
		if( !( x >= 0.0 ) || x > N - 1 ) return 0.0;
		const int i = std::min( (int)x, N - 2 );
		const double f = x - i;
		return v[i] * ( 1.0 - f ) + v[i + 1] * f;
	}
	double area( void ) const {				// its integral (trapezoids), in value x nm
		double a = 0.0;
		for( int i = 0; i + 1 < N; i++ ) a += 0.5 * ( v[i] + v[i + 1] );
		return a;
	}
	void scale( double s ){ for( float& x : v ) x = (float)( x * s ); }
	// a Gaussian band of the given area at mu (nm), full width at half maximum
	//  fwhm (at least 1 nm: a spectral line becomes a 2 nm triangle), its area
	//  kept exact on the 1 nm grid
	void addBand( double mu, double fwhm, double areaNm ){
		const double s = std::max( fwhm, 1.0 ) / 2.354820045;
		double g[N], sum = 0.0;
		for( int i = 0; i < N; i++ ){
			const double t = ( LMIN + i - mu ) / s;
			g[i] = t * t < 80.0 ? exp( -0.5 * t * t ) : 0.0;
			sum += g[i];
		}
		if( sum <= 0.0 ) return;
		for( int i = 0; i < N; i++ ) v[i] = (float)( v[i] + areaNm * g[i] / sum );
	}
};

// Planck's law up to a constant (lambda in nm, T in kelvin)
inline double planck( double l, double T ){
	return 1.0 / ( pow( l * 1e-3, 5.0 ) * expm1( 1.4387769e7 / ( l * T ) ) );
}

// the camera's side: the reference white W and the gains k (W comes out (1, 1, 1))
struct Reference {
	Curve white;
	double k[3];
	Reference( void ){
		for( int i = 0; i < N; i++ ) white.v[i] = (float)planck( LMIN + i, 6504.0 );
		white.scale( ( N - 1 ) / white.area() );			// mean 1
		const gmVector3 m = response( white, false );
		for( int c = 0; c < 3; c++ ) k[c] = 1.0 / m[c];
	}
	// the mean of w x S over the camera's wavelengths (360 - 830 nm), as the camera
	//  samples it: uniform within each 1 nm bin (8 points a bin, for sharp lines)
	gmVector3 response( const Curve& S, bool gains ) const {
		const spectrum::Table& t = spectrum::table();
		double sum[3] = { 0, 0, 0 };
		for( int i = 0; i < spectrum::BINS; i++ ){
			double s = 0.0;
			for( int j = 0; j < 8; j++ ) s += S.at( spectrum::LAMBDA_MIN + i + ( j + 0.5 ) / 8.0 );
			s /= 8.0;
			for( int c = 0; c < 3; c++ ) sum[c] += t.w[i][c] * s;
		}
		gmVector3 r;
		for( int c = 0; c < 3; c++ ) r[c] = sum[c] / spectrum::BINS * ( gains ? k[c] : 1.0 );
		return r;
	}
};
inline const Reference& reference( void ){
	static const Reference r;
	return r;
}
inline double white( double l ){ return reference().white.at( l ); }

// the linear sRGB colour of a spectrum (the reference white is (1, 1, 1))
inline gmVector3 rgbOf( const Curve& S ){ return reference().response( S, true ); }

// a camera path's wavelength from u, and its starting throughput (see the top)
inline double cameraWavelength( double u, gmVector3& beta ){
	gmVector3 fac;
	const double l = spectrum::sampleWavelength( u, fac );
	const Reference& r = reference();
	const double W = r.white.at( l );
	beta = gmVector3( fac[0] * r.k[0] * W, fac[1] * r.k[1] * W, fac[2] * r.k[2] * W );
	return l;
}

///////////// RGB colours as reflectance spectra //////////////////////////////

// In a spectral scene a surface's RGB colour (albedo, texture, metal F0, a
// volume's albedo) must say how much it reflects at the path's wavelength, or a
// sodium lamp would leave a red ball red. The colour A becomes
//     rho(lambda) = sum over c of A'_c b_c(lambda),   A' = max(0, M^-1 A)
// with three smooth bands that add up to 1 everywhere, blue below about 490 nm,
// red above about 585 nm, green between (logistic edges 10 nm wide), and
// M_dc the colour (rgbOf) of band c under the reference white. So white stays
// a flat 1, and a colour that the three bands can make comes out exactly A
// under the reference white (the Cornell box's red .65 .06 .05 is within 0.03;
// pure sRGB primaries lose about a third of their saturation, as no smooth
// reflectance reaches them). The same idea as Smits' RGB-to-spectrum
// conversion ("An RGB-to-Spectrum Conversion for Reflectances", JGT 1999),
// with three bands in place of his seven and fitted to this renderer's white.
struct Upsampler {
	Curve b[3];							// red, green, blue bands
	double Minv[3][3];
	Upsampler( void ){
		auto sig = []( double x ){ return 1.0 / ( 1.0 + exp( -x ) ); };
		for( int i = 0; i < N; i++ ){
			const double l = LMIN + i;
			const double r = sig( ( l - 585.0 ) / 10.0 ), bl = 1.0 - sig( ( l - 490.0 ) / 10.0 );
			b[0].v[i] = (float)r;  b[2].v[i] = (float)bl;
			b[1].v[i] = (float)std::max( 0.0, 1.0 - r - bl );
		}
		double M[3][3];
		for( int c = 0; c < 3; c++ ){
			Curve t;
			for( int i = 0; i < N; i++ ) t.v[i] = b[c].v[i] * reference().white.v[i];
			const gmVector3 r = rgbOf( t );
			for( int d = 0; d < 3; d++ ) M[d][c] = r[d];
		}
		const double det = M[0][0] * ( M[1][1] * M[2][2] - M[1][2] * M[2][1] )
			- M[0][1] * ( M[1][0] * M[2][2] - M[1][2] * M[2][0] )
			+ M[0][2] * ( M[1][0] * M[2][1] - M[1][1] * M[2][0] );
		for( int i = 0; i < 3; i++ )
			for( int j = 0; j < 3; j++ ){
				// cofactor (j, i) over det
				const int r0 = ( j + 1 ) % 3, r1 = ( j + 2 ) % 3, c0 = ( i + 1 ) % 3, c1 = ( i + 2 ) % 3;
				Minv[i][j] = ( M[r0][c0] * M[r1][c1] - M[r0][c1] * M[r1][c0] ) / det;
			}
	}
	// the bands with A's own numbers, not fitted to the white: a coefficient, not a reflectance (no upper bound)
	double bands( const gmVector3& A, double l ) const { return A[0] * b[0].at( l ) + A[1] * b[1].at( l ) + A[2] * b[2].at( l ); }
	double at( const gmVector3& A, double l ) const {
		double rho = 0.0;
		for( int c = 0; c < 3; c++ ){
			const double a = Minv[c][0] * A[0] + Minv[c][1] * A[1] + Minv[c][2] * A[2];
			if( a > 0.0 ) rho += a * b[c].at( l );
		}
		return std::min( rho, 1.0 );		// a colour past the bands' reach: no energy gain
	}
};
// an RGB colour's reflectance at lambda, as a grey (the throughput is mul()'d by it)
inline const Upsampler& upsampler( void ){ static const Upsampler u;  return u; }
inline gmVector3 reflectance( const gmVector3& A, double l ){
	const double r = upsampler().at( A, l );
	return gmVector3( r, r, r );
}
// The three bands' shares of a film's reflectance R, each 0 to 1. With the curves' sum 1 everywhere, byBands() of them is reflectance() and
//  of 1 less them 1 less it, and it is linear: products and sums over many facets may be taken in these numbers and turned to a wavelength
//  last, and whoever sums differently (a bounce, a light sample, a lamp path) has the same light. reflectance() cuts colours past the
//  bands' reach, so of such sums it gave each of them another. For such a colour (a share past 1, very strong films alone) byBands() is a
//  little less than reflectance(): each share is cut at 1 here, there only their sum
inline gmVector3 bandShares( const gmVector3& R ){
	const Upsampler& u = upsampler();
	gmVector3 a;
	for( int c = 0; c < 3; c++ ) a[c] = std::min( 1.0, std::max( 0.0, u.Minv[c][0] * R[0] + u.Minv[c][1] * R[1] + u.Minv[c][2] * R[2] ) );
	return a;
}
inline double byBands( const gmVector3& a, double l ){ return upsampler().bands( a, l ); }
// an RGB extinction (refract_extinct, per unit length) at lambda: the three bands' mix of its numbers, so that
//  Beer's law holds over any way cut in pieces, and a grey one is itself
inline double extinction( const gmVector3& e, double l ){ return upsampler().bands( e, l ); }

// a spectrum through points (nm, value), nm increasing: linear between them,
//  held flat before the first and after the last (a measured reflectance, or one
//  designed in tools/metamer_pair.cc). NULL and a message if the list is bad
inline std::shared_ptr<Curve> fromPoints( const double* l, const double* v, int n, std::string& err ){
	if( n < 2 ){ err = "needs at least two wavelength-value pairs"; return nullptr; }
	for( int k = 0; k < n; k++ ){
		if( !( v[k] >= 0.0 ) ){ err = "values must be 0 or more"; return nullptr; }
		if( k > 0 && !( l[k] > l[k - 1] ) ){ err = "wavelengths must increase"; return nullptr; }
	}
	auto c = std::make_shared<Curve>();
	int k = 0;
	for( int i = 0; i < N; i++ ){
		const double x = LMIN + i;
		while( k + 2 < n && x > l[k + 1] ) k++;
		double t = ( x - l[k] ) / ( l[k + 1] - l[k] );
		t = std::min( 1.0, std::max( 0.0, t ) );
		c->v[i] = (float)( v[k] * ( 1.0 - t ) + v[k + 1] * t );
	}
	return c;
}

///////////// absorption in glass and liquids (`absorption` in begin_material) //

// The absorption coefficient sigma_a(lambda), per scene unit, of a preset
// (Beer-Lambert per wavelength: light crossing a distance x keeps exp(-sigma_a x)):
//   water M     pure water, a scene unit being M metres: Pope & Fry, "Absorption
//               spectrum (380-700 nm) of pure water. II. Integrating cavity
//               measurements", Applied Optics 36(33), 1997, every 10 nm from
//               380 to 727.5 nm (their table as omlc.org/spectra/water lists it),
//               flat past the ends. Water takes red out first: blue-green depths
//   didymium D  neodymium-praseodymium ("didymium") glass, the glassblower's
//               goggles that cut sodium's yellow flare: Gaussian bands at the
//               places Nd3+ and Pr3+ absorb (strongest at 584 nm, 18 nm wide,
//               then 527, 512, 740 and 800 nm, Pr's three blue lines at 445,
//               470 and 482 nm). A model of where the bands are, not a
//               measured curve; D is sigma_a at 584 nm. It looks lavender in
//               daylight and turns black under a sodium lamp
// NULL and a message for an unknown name.
inline std::shared_ptr<Curve> absorptionPreset( const std::string& name, double x, std::string& err ){
	if( !( x > 0.0 ) ){ err = "needs a positive number after the name"; return nullptr; }
	if( name == "water" ){
		static const double l[] = { 380, 390, 400, 410, 420, 430, 440, 450, 460, 470, 480, 490, 500, 510,
			520, 530, 540, 550, 560, 570, 580, 590, 600, 610, 620, 630, 640, 650, 660, 670, 680, 690, 700,
			710, 720, 727.5 };
		static const double a[] = { 0.01137, 0.00851, 0.00663, 0.00473, 0.00454, 0.00495, 0.00635, 0.00922,
			0.00979, 0.0106, 0.0127, 0.015, 0.0204, 0.0325, 0.0409, 0.0434, 0.0474, 0.0565, 0.0619, 0.0695,
			0.0896, 0.1351, 0.2224, 0.2644, 0.2755, 0.2916, 0.3108, 0.34, 0.41, 0.439, 0.465, 0.516, 0.624,
			0.827, 1.231, 1.678 };		// per metre
		auto c = fromPoints( l, a, 36, err );
		if( c ) c->scale( x );
		return c;
	}
	if( name == "didymium" ){
		auto c = std::make_shared<Curve>();
		// centre nm, width nm (FWHM), peak relative to the 584 nm band
		static const double b[][3] = { { 584, 18, 1.0 }, { 527, 12, 0.45 }, { 512, 10, 0.3 }, { 740, 18, 0.6 },
			{ 800, 20, 0.7 }, { 445, 8, 0.25 }, { 470, 8, 0.2 }, { 482, 8, 0.25 }, { 354, 10, 0.4 }, { 680, 10, 0.15 } };
		for( const auto& band : b ){
			const double s = band[1] / 2.354820045;
			for( int i = 0; i < N; i++ ){
				const double t = ( LMIN + i - band[0] ) / s;
				c->v[i] = (float)( c->v[i] + x * band[2] * exp( -0.5 * t * t ) );
			}
		}
		return c;
	}
	err = "unknown absorption '" + name + "' (water M, didymium D, or wavelength-value pairs)";
	return nullptr;
}

///////////// mixing paints (`pigment` in begin_material) ///////////////////////

// Kubelka-Munk, one constant: each paint's reflectance rho gives K/S =
// (1 - rho)^2 / (2 rho), a mix's K/S is the concentration-weighted sum, and back
// to rho = 1 + K/S - sqrt((K/S)^2 + 2 K/S) (Kubelka & Munk 1931; the one-constant
// form as in Duncan 1940 and Haase & Meyer 1992). Done per wavelength, blue and
// yellow make green, as paint does: blue paint reflects some green, yellow paint
// reflects green and red, and only the green survives both. (Averaging the RGB
// colours gives grey.) Each paint is an RGB colour (linear), read as a
// reflectance spectrum by reflectance(); weights are normalised.
inline std::shared_ptr<Curve> mixPaints( const double* weight, const gmVector3* rgb, int n ){
	double total = 0.0;
	for( int k = 0; k < n; k++ ) total += weight[k];
	if( n < 1 || !( total > 0.0 ) ) return nullptr;
	auto c = std::make_shared<Curve>();
	for( int i = 0; i < N; i++ ){
		double ks = 0.0;
		for( int k = 0; k < n; k++ ){
			const double r = std::min( 0.999, std::max( 0.001, reflectance( rgb[k], LMIN + i )[0] ) );
			ks += weight[k] / total * ( 1.0 - r ) * ( 1.0 - r ) / ( 2.0 * r );
		}
		c->v[i] = (float)( 1.0 + ks - sqrt( ks * ks + 2.0 * ks ) );
	}
	return c;
}

///////////// lamps (`spectrum NAME` in begin_light) /////////////////////////

// A lamp's spectrum, scaled to give off as much power from 300 to 830 nm as the
// reference white: at `color 1 1 1` a lamp has the watts of a white light of
// colour 1 1 1, so one that puts them where the eye is keen (sodium's yellow)
// looks brighter than white, and a blacklight looks almost dark. NULL and a
// message for an unknown name.
//   daylight          the reference white (6504 K blackbody)
//   blackbody K       Planck's law at K kelvin
//   candle            1850 K
//   incandescent      2856 K (a tungsten bulb; CIE illuminant A's temperature)
//   sodium            low-pressure sodium: the D lines at 588.995 and 589.592 nm
//                     (NIST), 2 : 1, and nothing else in the visible
//   fluorescent       an old cool-white tube (calcium halophosphate): mercury's
//                     lines at 404.66, 435.83, 546.07, 576.96 and 579.07 nm (NIST)
//                     over the phosphor's two broad bands, antimony's blue near
//                     480 nm and manganese's orange (placed at 600 nm, 110 nm
//                     wide, so the mix lands where CIE F2 does: the colour of a
//                     4200 K blackbody, a little greener). A model, not F2's table
//   blacklight        a "BLB" tube: the Eu2+ strontium borate band at 368 nm
//                     (about 18 nm wide) and mercury's 365.0 nm line, through
//                     Wood's glass, which lets a little of the 404.66 nm violet
//                     line out (the purple glow such a lamp has)
inline std::shared_ptr<Curve> lamp( const std::string& name, double K, std::string& err ){
	auto c = std::make_shared<Curve>();
	auto bb = [&]( double T ){ for( int i = 0; i < N; i++ ) c->v[i] = (float)planck( LMIN + i, T ); };
	if( name == "daylight" )			bb( 6504.0 );
	else if( name == "blackbody" ){
		if( !( K >= 500.0 && K <= 40000.0 ) ){ err = "'spectrum blackbody K' needs K from 500 to 40000"; return nullptr; }
		bb( K );
	}
	else if( name == "candle" )			bb( 1850.0 );
	else if( name == "incandescent" )	bb( 2856.0 );
	else if( name == "sodium" ){
		c->addBand( 588.995, 1.0, 2.0 );
		c->addBand( 589.592, 1.0, 1.0 );
	}
	else if( name == "fluorescent" ){
		c->addBand( 480.0, 110.0, 35.0 );		// Sb3+
		c->addBand( 600.0, 110.0, 62.0 );		// Mn2+
		c->addBand( 404.66, 1.0, 1.6 );			// Hg
		c->addBand( 435.83, 1.0, 4.5 );
		c->addBand( 546.07, 1.0, 5.0 );
		c->addBand( 576.96, 1.0, 1.2 );
		c->addBand( 579.07, 1.0, 1.3 );
	}
	else if( name == "blacklight" ){
		c->addBand( 368.0, 18.0, 100.0 );
		c->addBand( 365.02, 1.0, 12.0 );
		c->addBand( 404.66, 1.0, 1.5 );
	}
	else{
		err = "unknown spectrum '" + name + "' (daylight, blackbody K, candle, incandescent, sodium, fluorescent, blacklight)";
		return nullptr;
	}
	c->scale( reference().white.area() / c->area() );
	return c;
}

///////////// fluorescence (`fluorescence` in begin_material) ////////////////

// `fluorescence ABSORB EMIT [YIELD [WIDTH]]`: a dye that takes in light shorter
// than ABSORB nm and gives it out again as a band at EMIT nm.
//   absorptance a(lambda) = 0.95 below ABSORB, falling off above it as a Gaussian
//     (half of it gone 12.5 nm past ABSORB): "everything shorter than ABSORB",
//     the UV included, as dyes and optical brighteners take in UV-A;
//   emission e(lambda) a Gaussian band at EMIT nm, WIDTH nm across at half height
//     (default 40), normalised to 1 over the range;
//   YIELD the quantum yield, photons out per photon taken in (default 0.9).
// It sits on a diffuse surface, whose `color` is the base under the dye (white
// paper for a highlighter). Light of wavelength lambda_i taken in comes out at
// lambda_o >= lambda_i (never bluer), diffusely:
//   f(lambda_i -> lambda_o) = a(lambda_i) YIELD e(lambda_o) (lambda_i / lambda_o) / pi
// the last ratio turning photons into energy (a bluer photon carries more). The
// light the dye does not take in is reflected by the base as usual, times
// 1 - a(lambda). Seen from the camera's lambda_o the dye's whole re-emission is
//   F(lambda_o) = YIELD e(lambda_o) / lambda_o x integral of a(l) l dl, l < lambda_o
// and the wavelength it came from is drawn in proportion to a(l) l, so the path's
// throughput takes F(lambda_o) whatever it draws. This is Glassner's
// re-radiation matrix ("A Model for Fluorescence and Phosphorescence", EGWR
// 1994) with a Gaussian dye in place of measured data.
struct Fluorescence {
	double absorbNm = 0.0, emitNm = 0.0, yield = 0.9, widthNm = 40.0;
	Curve a, e;
	double seg[N] = {};			// a(l) l on [300 + j, 301 + j), at its middle
	double cum[N + 1] = {};		// its running integral from 300 nm
	void build( void ){
		const double sa = 12.5 / sqrt( 2.0 * log( 2.0 ) );	// half gone 12.5 nm past the edge
		for( int i = 0; i < N; i++ ){
			const double l = LMIN + i;
			const double t = ( l - absorbNm ) / sa;
			a.v[i] = (float)( l <= absorbNm ? 0.95 : 0.95 * exp( -0.5 * t * t ) );
		}
		e = Curve();
		e.addBand( emitNm, widthNm, 1.0 );
		cum[0] = 0.0;
		for( int j = 0; j < N; j++ ){
			const double l = LMIN + j + 0.5;
			seg[j] = j + 1 < N ? a.at( l ) * l : 0.0;
			cum[j + 1] = cum[j] + seg[j];
		}
	}
	double absorb( double l ) const { return a.at( l ); }
	double cumAt( double l ) const {			// integral of a(x) x, 300 to l
		const double x = l - LMIN;
		if( !( x > 0.0 ) ) return 0.0;
		if( x >= N - 1 ) return cum[N - 1];
		const int j = (int)x;
		return cum[j] + seg[j] * ( x - j );
	}
	// F(lambda_o) above: the dye's re-emission at lambda_o, for unit light at every
	//  shorter wavelength
	double reemission( double lo ) const {
		return lo > 0.0 ? yield * e.at( lo ) * cumAt( lo ) / lo : 0.0;
	}
	// the wavelength (nm) the light seen at lo came from, drawn in proportion to
	//  a(l) l below lo; 0 if there is none
	double sampleSource( double u, double lo ) const {
		const double total = cumAt( lo );
		if( total <= 0.0 ) return 0.0;
		const double t = std::min( std::max( u, 0.0 ), 1.0 - 1e-12 ) * total;
		int j = (int)( std::upper_bound( cum, cum + N + 1, t ) - cum ) - 1;
		j = std::min( std::max( j, 0 ), N - 1 );
		while( j > 0 && seg[j] <= 0.0 ) j--;
		const double l = seg[j] > 0.0 ? LMIN + j + ( t - cum[j] ) / seg[j] : LMIN + j + 0.5;
		return std::min( l, lo );
	}
};

// mrt-202: a measuring switch of the dyes, on unless the environment has NAME=0 (CPU and card, read once)
inline bool dyeSwitch( const char* name ){
	const char* e = getenv( name );
	return !( e && e[0] == '0' );
}
// MRT_DYE_LANES: past a dye's re-emission each of the path's wavelengths goes on, from a source wavelength of
//  its own (the way the light goes and every density on it hold no wavelength). 0: the hero alone, as mrt-102 had it
inline bool dyeLanes( void ){ static const bool on = dyeSwitch( "MRT_DYE_LANES" );  return on; }
// MRT_DYE_KINDS: what a dye's incoming wavelength is drawn from (LampDraw::build). 0: every dye in an equal part
inline bool dyeKinds( void ){ static const bool on = dyeSwitch( "MRT_DYE_KINDS" );  return on; }

///////////// the wavelengths drawn from the lamps (`lamp_wavelengths`, mrt-185) //

// Drawn from the eye's curves alone, a wavelength misses a sodium lamp's lines 19 times in 20
// and is then 134 times too bright: a dot. Here it is drawn in proportion to the eye times
// what the scene's lights send,
//     p(l) = e(l) G(l) / M,   G = sum over the M sources of S_j / I_j,   I_j = integral of e S_j,
// e the camera's three curves added up, so one wavelength brings at most M times a source's
// mean, whatever its shape and its power. A source: each different lamp spectrum; the
// reference white, if anything gives RGB light; the dyes together, each by what it gives out.
// A dye's incoming wavelength is drawn the same way, a(l) l in place of e. Every source has to
// be in: where G is 0, light is lost.
// mrt-202: at a dye the dyes' part is shared out by what this one can take in. An equal part for each gave the
// paper's blue, which feeds a yellow marker, 1 draw in 40 and 40 times the weight, and most of the rest to bands
// that the yellow lets pass. So each different emission band counts once, by the share of it that is taken in
// (at most 1 for all of them); and FLAT of a source goes to a(l) l alone, so that every wavelength this dye takes
// in has a chance, whatever sends it
// mrt-202, `--even-sets`: the camera's draw shaped so that the wavelengths a path carries, together, are nearly white. A path's four stand a
//  quarter of the draw apart. By p above every single one is worth the same in R + G + B, but the four of a set are not white together: on
//  grey their colour was off by .40 of the brightness, so that whatever noise a pixel had in brightness it had in colour too, as a haze of
//  coloured grain. Any p > 0 gives the same mean. So p s / Z is drawn, with s smooth and found for the scene's own lamps (evenShape): on
//  grey under daylight .05 is left, for no more work a path. Which p is no matter of this switch: without `lamp_wavelengths` it is the eye's
//  curves' own (LampDraw::eye), and the dyes and what judges a path stay as they are there. s is part of g in the table, so the draw, its density and plain() all have it,
//  on the card too; the dyes' own tables are as they were. EVEN_LEAST of p stays everywhere: no wavelength's worth grows by more than 1 over it.
//  A path that must go on with one of its four does so with one drawn as if there were no s: lamp_draw.h loneLane
inline bool evenSets = false;
inline bool topLane = false;		// `--top-lane`: a lamp path goes on past a surface by its strongest wavelength (lamp.h lanesTop)
struct LampDraw {
	typedef std::vector<float> Table;		// lamp_draw.h
	Table camera;
	bool eye = false;						// mrt-202, --even-sets without lamp_wavelengths: p is the eye's own (cameraWavelength's), no tables for the dyes
	Table shape;							// evenShape's, at the ends of the steps (lamp_draw.h loneLane); empty: none
	std::vector<std::pair<const Fluorescence*, Table>> dyes;
	int sources = 0;						// M, at the camera
	double most = 0.0;						// the most a wavelength is worth over its light's mean: M, or with evenShape more
	double evenWas[2] = {}, evenIs[2] = {};	// evenShape: a set on grey, off the mean's colour and brightness, rms over the latter, under the light where it is least and where most: before, after
	double evenPart = 0.0;					//  how much of the shape found is taken (0: none)

	// h per step, then the sources (each of integral 1 with h) added up
	struct Builder {
		std::vector<double> h, g;
		int n = 0;
		Builder( void ): h( N, 0.0 ), g( N, 0.0 ){}
		double integral( const Curve& s ) const {
			double a = 0.0;
			for( int i = 0; i + 1 < N; i++ ) a += h[i] * 0.5 * ( s.v[i] + s.v[i + 1] );
			return a;
		}
		bool add( const Curve& s, double share ){
			const double a = integral( s );
			if( !( a > 1e-20 ) ) return false;
			for( int i = 0; i < N; i++ ) g[i] += share * s.v[i] / a;
			return true;
		}
		Table table( void ) const {
			Table t( mrt::lampdraw::SIZE );
			double c = 0.0;
			for( int i = 0; i < N; i++ ){
				t[i] = (float)h[i];  t[N + i] = (float)g[i];  t[2 * N + i] = (float)c;
				if( i + 1 < N ) c += h[i] * 0.5 * ( g[i] + g[i + 1] );
			}
			t[3 * N] = (float)c;
			return t;
		}
	};

	static constexpr double EVEN_LEAST = 0.25;
	// s, into b.g: a random search over its logarithm at KNOTS wavelengths. What is made small: over SETS sets, evenly spread, the squares of
	//  what a set's colour is off the mean's, for a grey, a red, a yellow, a green and a blue surface, over its brightness and the grey's (a
	//  coloured one's counts FAINT of it); of each of the lights over what it is by the plain draw, so that none is served at another's cost.
	//  The sets move now and then, or s would fit those alone; and with 16 times as many, no light may be the worse for it, nor its grey, or less
	//  of s is taken. LONE: of what a single wavelength's worth then spreads by, for the paths that go on with one (dispersive glass, wax)
	void evenShape( Builder& b, const std::vector<const Curve*>& lights, int lanes ){
		enum { KNOTS = 34, SETS = 256, TRIES = 5000, TONES = 5 };
		const double lo = 385.0, hi = 715.0, FAINT = 0.25, LONE = 0.3;
		static const double tone[TONES][3] = { { 1, 1, 1 }, { .75, .05, .04 }, { .9, .75, .06 }, { .2, .6, .08 }, { .06, .15, .7 } };
		const spectrum::Table& T = spectrum::table();
		const int first = (int)( spectrum::LAMBDA_MIN - LMIN ), B = spectrum::BINS, lines = (int)lights.size() * TONES;
		std::vector<double> p0( B ), p( B ), s( B ), f( (size_t)B * lines * 3 ), mean( lines * 3 ), heavy( lines ), plain, now;
		double all = 0.0;
		for( int i = 0; i < B; i++ ) all += p0[i] = b.h[first + i] * 0.5 * ( b.g[first + i] + b.g[first + i + 1] );
		if( !( all > 0.0 ) ) return;
		for( double& q : p0 ) q /= all;
		for( int j = 0; j < lines; j++ ){
			const Curve& c = *lights[j / TONES];
			double m[3] = {};
			for( int i = 0; i < B; i++ ){
				const double l = spectrum::LAMBDA_MIN + i + 0.5, v = upsampler().bands( gmVector3( tone[j % TONES][0], tone[j % TONES][1], tone[j % TONES][2] ), l ) * c.at( l );
				for( int k = 0; k < 3; k++ ) m[k] += f[( (size_t)i * lines + j ) * 3 + k] = T.w[i][k] * reference().k[k] * v;
			}
			const double y = std::max( 1e-300, 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2] );
			for( int k = 0; k < 3; k++ ) mean[j * 3 + k] = m[k] / y;
			heavy[j] = j % TONES ? FAINT * std::min( 1.0, y / heavy[j - j % TONES] ) : y;		// (a grey's: its y, till its tones have read it)
			if( j % TONES == TONES - 1 ) heavy[j - j % TONES] = 1.0;
			for( int i = 0; i < B; i++ ) for( int k = 0; k < 3; k++ ) f[( (size_t)i * lines + j ) * 3 + k] /= y;
		}
		std::vector<double> sum;
		double lone = 0.0;
		auto shaped = [&]( const double* x ){
			double z = 0.0;
			for( int i = 0; i < B; i++ ){
				const double at = std::min( KNOTS - 1.0, std::max( 0.0, ( spectrum::LAMBDA_MIN + i + 0.5 - lo ) / ( hi - lo ) * ( KNOTS - 1 ) ) );
				const int a = std::min( (int)at, KNOTS - 2 );
				z += p0[i] * ( s[i] = exp( x[a] + ( x[a + 1] - x[a] ) * ( at - a ) ) );
			}
			lone = -1.0;
			for( int i = 0; i < B; i++ ){ p[i] = p0[i] * ( s[i] = EVEN_LEAST + ( 1.0 - EVEN_LEAST ) * s[i] / z );  lone += p0[i] / s[i]; }
		};
		// of each light, to e, and behind them of its grey alone; at: where in its part a set stands
		auto off = [&]( std::vector<double>& e, int sets, double at ){
			sum.assign( (size_t)sets * lines * 3, 0.0 );
			e.assign( 2 * lights.size(), 0.0 );
			double c = p[0];
			int i = 0;
			for( int n = 0; n < sets * lanes; n++ ){
				const double u = ( n % sets + at ) / ( (double)sets * lanes ) + n / sets / (double)lanes;
				while( i < B - 1 && c <= u ) c += p[++i];
				double* to = &sum[(size_t)( n % sets ) * lines * 3];
				const double* from = &f[(size_t)i * lines * 3];
				if( p[i] > 0.0 ) for( int k = 0; k < lines * 3; k++ ) to[k] += from[k] / p[i];
			}
			for( int n = 0; n < sets; n++ ) for( int j = 0; j < lines; j++ ){
				double d[3];
				for( int k = 0; k < 3; k++ ) d[k] = sum[( (size_t)n * lines + j ) * 3 + k] / lanes - mean[j * 3 + k];
				const double d2 = ( d[0] * d[0] + d[1] * d[1] + d[2] * d[2] ) * heavy[j] / sets;
				e[j / TONES] += d2;
				if( j % TONES == 0 ) e[lights.size() + j / TONES] += d2;
			}
		};
		auto cost = [&]( double at ){
			off( now, SETS, at );
			double c = LONE * lone * lights.size();
			for( size_t j = 0; j < now.size(); j++ ) c += ( j < lights.size() ? now[j] / ( plain[j] + 1e-3 ) : 0.0 ) + 10.0 * std::max( 0.0, now[j] - plain[j] ) / ( plain[j] + 1e-3 );
			return c;
		};
		double x[KNOTS] = {}, was[KNOTS], step = 0.3;
		uint64_t r = 0x9E3779B97F4A7C15ULL;		// (its own numbers: the same shape for the same lamps, whatever the seed)
		auto rnd = [&](){ r ^= r << 13;  r ^= r >> 7;  r ^= r << 17;  return (double)( r >> 11 ) * 0x1p-53; };
		shaped( x );
		off( plain, 16 * SETS, 0.5 );
		auto greys = [&]( const std::vector<double>& e, double* to ){
			to[0] = sqrt( *std::min_element( e.begin() + lights.size(), e.end() ) );  to[1] = sqrt( *std::max_element( e.begin() + lights.size(), e.end() ) ); };
		greys( plain, evenWas );  greys( plain, evenIs );
		double at = 0.5, best = cost( at );
		for( int t = 0; t < TRIES; t++ ){
			if( t % 100 == 99 ){ at = rnd();  shaped( x );  best = cost( at ); }
			std::copy( x, x + KNOTS, was );
			for( double& v : x ) if( rnd() < 0.25 ) v += step * ( rnd() + rnd() + rnd() + rnd() - 2.0 ) * 1.7;
			shaped( x );
			const double e = cost( at );
			if( e < best ){ best = e;  step = std::min( 0.6, step * 1.1 ); }
			else{ std::copy( was, was + KNOTS, x );  step = std::max( 0.01, step * 0.995 ); }
		}
		shaped( x );
		const std::vector<double> g( b.g ), whole( s );
		for( double part : { 1.0, 0.7, 0.5, 0.3, 0.15 } ){
			// g holds values at the ends of the steps, s is a step's: the mean of its neighbours'. The check is of what the table will hold
			double least = 1e300, sum1 = 0.0, gain = 0.0;
			for( int i = 0; i <= B; i++ ){
				const double at = i == 0 ? whole[0] : i == B ? whole[B - 1] : 0.5 * ( whole[i - 1] + whole[i] ), f = 1.0 + part * ( at - 1.0 );
				b.g[first + i] = g[first + i] * f;
				if( g[first + i] > 0.0 ) least = std::min( least, f );
			}
			for( int i = 0; i < B; i++ ) sum1 += p[i] = b.h[first + i] * 0.5 * ( b.g[first + i] + b.g[first + i + 1] );
			for( double& q : p ) q /= sum1;
			off( now, 16 * SETS, 0.5 );
			bool worse = false;
			for( size_t j = 0; j < now.size(); j++ ){
				worse = worse || now[j] > plain[j] * 1.02 + 1e-4;
				gain = std::max( gain, 1.0 - now[j] / ( plain[j] + 1e-3 ) );
			}
			if( worse || !( gain > 0.1 ) ) continue;		// (gain: a lamp of one line: its sets have one colour as they are)
			greys( now, evenIs );
			evenPart = part;
			shape.assign( N, 1.0f );
			for( int i = 0; i <= B; i++ ) shape[first + i] = (float)( 1.0 + part * ( ( i == 0 ? whole[0] : i == B ? whole[B - 1] : 0.5 * ( whole[i - 1] + whole[i] ) ) - 1.0 ) );
			most *= sum1 / all / least;
			return;
		}
		b.g = g;
	}

	// false: no source reaches the camera's wavelengths
	static constexpr double FLAT = 0.05;
	bool build( const std::vector<const Curve*>& lamps, bool rgb, const std::vector<const Fluorescence*>& fl, int lanes = 1, bool byEye = false, bool kinds = dyeKinds() ){
		eye = byEye;
		static_assert( mrt::lampdraw::N == N, "lamp_draw.h's tables are as long as a Curve" );
		std::vector<const Curve*> all( lamps ), src;
		if( rgb ) all.push_back( &reference().white );
		auto once = []( std::vector<const Curve*>& in, const Curve* c ){			// each different spectrum once
			bool had = false;
			for( const Curve* o : in )
				had |= std::equal( c->v, c->v + N, o->v, []( float a, float b ){ return fabsf( a - b ) <= 1e-4f * ( a + b ); } );
			if( !had ) in.push_back( c );
		};
		for( const Curve* c : all ) once( src, c );
		std::vector<const Curve*> bands;		// what the dyes give out
		if( kinds ) for( const Fluorescence* f : fl ) once( bands, &f->e );
		Curve flat;
		std::fill( flat.v, flat.v + N, 1.0f );
		std::vector<Curve> glow;				// what each dye gives out, seen by the camera
		for( const Fluorescence* f : fl ){
			Builder b;
			for( int i = 0; i + 1 < N; i++ ) b.h[i] = f->seg[i];
			for( const Curve* c : src ) b.add( *c, 1.0 );
			if( kinds ){
				std::vector<double> taken;
				double sum = 0.0;
				for( const Curve* e : bands ){
					double t = 0.0;
					for( int i = 0; i + 1 < N; i++ ) t += 0.5 * ( f->a.v[i] * e->v[i] + f->a.v[i + 1] * e->v[i + 1] );		// (e: of area 1)
					taken.push_back( t );
					sum += t;
				}
				for( size_t k = 0; k < bands.size(); k++ ) if( taken[k] > 0.0 ) b.add( *bands[k], taken[k] / std::max( 1.0, sum ) );
				b.add( flat, FLAT );
			}
			else for( const Fluorescence* o : fl ) b.add( o->e, 1.0 / fl.size() );
			dyes.push_back( { f, b.table() } );
			Curve out;
			for( int i = 0; i < N; i++ )
				out.v[i] = (float)( f->e.v[i] * mrt::lampdraw::upTo<double>( dyes.back().second.data(), LMIN + i ) / ( LMIN + i ) );
			glow.push_back( out );
		}
		Builder b;
		const spectrum::Table& t = spectrum::table();
		const int first = (int)( spectrum::LAMBDA_MIN - LMIN );
		for( int i = 0; i < spectrum::BINS; i++ )
			for( int c = 0; c < 3; c++ ) b.h[first + i] += t.w[i][c] * reference().k[c];
		if( eye ){		// (so that h g adds up to 1: plain)
			for( int i = 0; i < spectrum::BINS; i++ ) b.h[first + i] = ( t.w[i][0] + t.w[i][1] + t.w[i][2] ) / ( 3.0 * spectrum::BINS );
			std::fill( b.g.begin(), b.g.end(), 1.0 );
			sources = 1;
			dyes.clear();
		}
		else{
			for( const Curve* c : src ) sources += b.add( *c, 1.0 );
			bool some = false;
			for( const Curve& c : glow ) some |= b.add( c, 1.0 / glow.size() );
			sources += some;
		}
		most = sources;
		if( evenSets && lanes > 1 ){
			std::vector<const Curve*> lights( src );
			for( const Curve& c : glow ) lights.push_back( &c );
			lights.erase( std::remove_if( lights.begin(), lights.end(), [&]( const Curve* c ){ return !( b.integral( *c ) > 1e-20 ); } ), lights.end() );
			if( !lights.empty() ) evenShape( b, lights, lanes );
		}
		camera = b.table();
		return camera[3 * N] > 0.0f;
	}
	const float* dye( const Fluorescence* f ) const {
		for( const auto& d : dyes ) if( d.first == f ) return d.second.data();
		return nullptr;
	}

	// cameraWavelength, drawn so
	double wavelength( double u, gmVector3& beta ) const {
		const float* t = camera.data();
		const double l = mrt::lampdraw::draw<double>( t, u, LMAX );
		double f;
		const int i = mrt::lampdraw::stepOf( l, f ), b = i - (int)( spectrum::LAMBDA_MIN - LMIN );
		const double p = t[i] * mrt::lampdraw::lineAt( t, l ) / t[3 * N];
		beta = gmVector3();
		if( b >= 0 && b < spectrum::BINS && p > 0.0 )
			for( int c = 0; c < 3; c++ )
				beta[c] = spectrum::table().w[b][c] * reference().k[c] * white( l ) / p / spectrum::BINS;
		return l;
	}
	// what takes that wavelength's own factor out of a throughput again (R + G + B = 3): the
	//  roulette must see what the surfaces left. Under a sodium line W / p is far below 1, and
	//  it would end nearly every path that the lamp makes up for at its end
	double plain( double l ) const {
		const float* t = camera.data();
		if( eye ) return mrt::lampdraw::lineAt( t, l ) / t[3 * N];		// (the shape alone: the rest is judged as without it)
		const double w = white( l );
		return w > 0.0 ? 3.0 * spectrum::BINS * mrt::lampdraw::lineAt( t, l ) / ( w * t[3 * N] ) : 0.0;
	}
	// Fluorescence::sampleSource, drawn so, and the weight that makes up for it
	static double source( const float* t, const Fluorescence& f, double u, double lo, double& r ){
		r = 0.0;
		const double l = mrt::lampdraw::draw<double>( t, std::min( std::max( u, 0.0 ), 1.0 - 1e-12 ), lo );
		const double a = f.cumAt( lo ), g = l > 0.0 ? mrt::lampdraw::lineAt( t, l ) : 0.0;
		if( !( a > 0.0 && g > 0.0 ) ) return 0.0;
		r = mrt::lampdraw::upTo( t, lo ) / ( a * g );
		return l;
	}
};

} // namespace spectral

#endif
