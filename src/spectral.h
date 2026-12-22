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
inline gmVector3 reflectance( const gmVector3& A, double l ){
	static const Upsampler u;
	const double r = u.at( A, l );
	return gmVector3( r, r, r );
}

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

///////////// the wavelengths drawn from the lamps (`lamp_wavelengths`, mrt-185) //

// Drawn from the eye's curves alone, a wavelength misses a sodium lamp's lines 19 times in 20
// and is then 134 times too bright: a dot. Here it is drawn in proportion to the eye times
// what the scene's lights send,
//     p(l) = e(l) G(l) / M,   G = sum over the M sources of S_j / I_j,   I_j = integral of e S_j,
// e the camera's three curves added up, so one wavelength brings at most M times a source's
// mean, whatever its shape and its power. A source: each different lamp spectrum; the
// reference white, if anything gives RGB light; the dyes together, each by what it gives out.
// A dye's incoming wavelength is drawn the same way, a(l) l in place of e. Every source has to
// be in: where G is 0, light is lost. (folio topics/verdigray-lamp-spectrum-sampling)
struct LampDraw {
	typedef std::vector<float> Table;		// lamp_draw.h
	Table camera;
	std::vector<std::pair<const Fluorescence*, Table>> dyes;
	int sources = 0;						// M, at the camera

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

	// false: no source reaches the camera's wavelengths
	bool build( const std::vector<const Curve*>& lamps, bool rgb, const std::vector<const Fluorescence*>& fl ){
		static_assert( mrt::lampdraw::N == N, "lamp_draw.h's tables are as long as a Curve" );
		std::vector<const Curve*> all( lamps ), src;
		if( rgb ) all.push_back( &reference().white );
		for( const Curve* c : all ){			// each different spectrum once
			bool had = false;
			for( const Curve* o : src )
				had |= std::equal( c->v, c->v + N, o->v, []( float a, float b ){ return fabsf( a - b ) <= 1e-4f * ( a + b ); } );
			if( !had ) src.push_back( c );
		}
		std::vector<Curve> glow;				// what each dye gives out, seen by the camera
		for( const Fluorescence* f : fl ){
			Builder b;
			for( int i = 0; i + 1 < N; i++ ) b.h[i] = f->seg[i];
			for( const Curve* c : src ) b.add( *c, 1.0 );
			for( const Fluorescence* o : fl ) b.add( o->e, 1.0 / fl.size() );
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
		for( const Curve* c : src ) sources += b.add( *c, 1.0 );
		bool some = false;
		for( const Curve& c : glow ) some |= b.add( c, 1.0 / glow.size() );
		sources += some;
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
