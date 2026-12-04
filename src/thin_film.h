// *****************************************************************************
//    file: thin_film.h
// purpose: Thin-film iridescence for `integrator path`: soap bubbles, oil slicks,
//          tempered steel and anodised titanium, beetle shells, iridescent car
//          paint. A film a few hundred nanometres thick sits on a surface; light
//          reflected by its top and by its bottom interferes, so the Fresnel term
//          turns into a rainbow that shifts with the angle and the thickness.
//
// The model is Belcour & Barla, "A Practical Extension to Microfacet Theory for
// the Modeling of Varying Iridescence", ACM Transactions on Graphics 36(4)
// (SIGGRAPH 2017), with its supplemental code (belcour.github.io/blog/research/
// 2017/05/01/brdf-thin-film.html). The film's reflectance is the Airy sum of the
// waves bounced 0, 1, 2 ... times inside it (eq. 2 - 4). Instead of evaluating it
// at a few wavelengths and summing (which aliases: thick films turn into colour
// noise or false bands), they integrate it against the colour matching functions
// analytically: the Airy sum is a Fourier series in the optical path difference
// (OPD), and the colour matching functions, fitted by Gaussians, have closed-form
// Fourier transforms (eq. 10 - 13, the `evalSensitivity` of their code). So each
// order m of the series costs one cosine and one exponential per channel, and a
// thick film fades smoothly to its average colour instead of aliasing. As they
// do, the series stops after m = 3, s and p polarisations are summed separately
// and averaged, and the bottom interface may be a conductor (complex index), whose
// reflection phase is not 0 or pi (their fresnelConductor).
//
// What is ours:
//  * The result is white-balanced per channel: the sensitivities give XYZ, which
//    goes to linear sRGB (D65 primaries) and is divided by the sRGB of the m = 0
//    term (equal-energy white). Without it a plain film-less surface would read
//    pink (illuminant E in sRGB is 1.20 .95 .91); with it, as d -> 0 or as the
//    film gets thick, the reflectance tends to the ordinary Fresnel, colourless.
//    spectrum.h white-balances its wavelength weights the same way.
//  * A metal is given in mray as an F0 colour. Its complex index n + ik, per
//    channel, comes from Gulbrandsen, "Artist Friendly Metallic Fresnel", JCGT
//    3(4) 2014, with the edge tint = F0: the index whose normal-incidence
//    reflectance is exactly F0, so a metal under a vanishing film is unchanged.
//
// Scene keywords inside begin_material (thin_film_params::read):
//   thin_film D N           a film D nanometres thick, of index N (soap water 1.33,
//                           oil 1.4 - 1.5, titanium dioxide 2.4 - 2.6, iron oxide 2.6,
//                           chitin 1.56). It goes on the top interface: the
//                           clearcoat if the material has one, else the metal or
//                           plastic base, else the glass (refract_index).
//   thin_film_noise S A     the thickness varies: D (1 + A w(p)), w a swirled Perlin
//                           fBm (domain-warped, about -1..1) at the object-space
//                           point times S; so a bubble's colours swirl. Default off.
//   thin_walled on|off      for a glass (refract_index): the surface is a sheet with
//                           no inside (a soap bubble, a window pane): rays go
//                           straight through it, with no bending and no Beer
//                           absorption. With thin_film, the sheet IS the film:
//                           air | film | air, so a soap bubble is one sphere with
//                           `thin_walled on` and `thin_film 400 1.33`. Without
//                           thin_film, a pane of index refract_index (its two
//                           faces, reflections between them added incoherently:
//                           R = 2 r / (1 + r)). Shadow rays pass through a
//                           thin-walled sheet, dimmed by its transmission 1 - R.
//
// Whitted mode and the caustic photon map ignore all three.
// *****************************************************************************

#ifndef THIN_FILM_H
#define THIN_FILM_H

#include <cmath>
#include <complex>
#include <string>
#include <iostream>
#include <algorithm>
#include <gmVec3.h>

double perlinFbm( const gmVector3& q, int octaves );	// procedural_texture.cc

namespace thinfilm {

inline double sqr( double x ){ return x * x; }

// One interface, for the s and p polarisations: reflectance R and phase phi of
//  the reflected wave. [0] = p, [1] = s, as Belcour & Barla's code (vec2 x, y).
// Dielectric n1 -> n2, ct1 = cos theta in medium 1.
inline void fresnelDielectric( double ct1, double n1, double n2, double R[2], double phi[2] ){
	const double st1 = 1.0 - ct1 * ct1;		// sin^2
	const double nr = n1 / n2;
	if( sqr( nr ) * st1 > 1.0 ){			// total internal reflection
		R[0] = R[1] = 1.0;
		const double s = std::sqrt( st1 - 1.0 / sqr( nr ) );
		phi[0] = 2.0 * std::atan( -sqr( nr ) * s / ct1 );
		phi[1] = 2.0 * std::atan( -s / ct1 );
		return;
	}
	const double ct2 = std::sqrt( 1.0 - sqr( nr ) * st1 );
	const double rp = ( n2 * ct1 - n1 * ct2 ) / ( n2 * ct1 + n1 * ct2 );
	const double rs = ( n1 * ct1 - n2 * ct2 ) / ( n1 * ct1 + n2 * ct2 );
	phi[0] = rp < 0.0 ? M_PI : 0.0;
	phi[1] = rs < 0.0 ? M_PI : 0.0;
	R[0] = sqr( rp );
	R[1] = sqr( rs );
}

// Dielectric n1 -> conductor n2 + i k, from the complex Fresnel amplitudes
//  (pbrt-v4's FrComplex, kept per polarisation with its phase). The phase sign
//  matches the Airy sum below: tools/thin_film_check.cc compares reflectance()
//  with a per-wavelength complex Airy integral (agrees to about 0.02; the
//  opposite sign is off by up to 0.5).
inline void fresnelConductor( double ct1, double n1, double n2, double k, double R[2], double phi[2] ){
	if( k <= 0.0 ){
		fresnelDielectric( ct1, n1, n2, R, phi );
		return;
	}
	typedef std::complex<double> C;
	const C N( n2, k );
	const double st1 = std::max( 0.0, 1.0 - ct1 * ct1 );
	C ct2 = std::sqrt( 1.0 - ( n1 * n1 * st1 ) / ( N * N ) );
	if( ( N * ct2 ).imag() < 0.0 ) ct2 = -ct2;		// the wave decays into the metal
	const C rp = ( N * ct1 - n1 * ct2 ) / ( N * ct1 + n1 * ct2 );
	const C rs = ( n1 * ct1 - N * ct2 ) / ( n1 * ct1 + N * ct2 );
	R[0] = std::norm( rp );  phi[0] = std::arg( rp );
	R[1] = std::norm( rs );  phi[1] = std::arg( rs );
}

// The XYZ colour matching functions' Fourier transform at the OPD (nm), shifted by
//  a phase: Belcour & Barla's evalSensitivity (their Gaussian fits), made linear
//  sRGB. XYZ -> sRGB: IEC 61966-2-1 (the matrix spectrum.h uses).
inline gmVector3 sensitivityRaw( double opdNm, double shift ){
	const double phase = 2.0 * M_PI * opdNm * 1.0e-9;
	const double val[3] = { 5.4856e-13, 4.4201e-13, 5.2481e-13 };
	const double pos[3] = { 1.6810e+06, 1.7953e+06, 2.2084e+06 };
	const double var[3] = { 4.3278e+09, 9.3046e+09, 6.6121e+09 };
	double xyz[3];
	for( int i = 0; i < 3; i++ )
		xyz[i] = val[i] * std::sqrt( 2.0 * M_PI * var[i] ) * std::cos( pos[i] * phase + shift )
		       * std::exp( -var[i] * phase * phase );
	xyz[0] += 9.7470e-14 * std::sqrt( 2.0 * M_PI * 4.5282e+09 ) * std::cos( 2.2399e+06 * phase + shift )
	        * std::exp( -4.5282e+09 * phase * phase );
	for( int i = 0; i < 3; i++ ) xyz[i] /= 1.0685e-7;
	return gmVector3(  3.2406 * xyz[0] - 1.5372 * xyz[1] - 0.4986 * xyz[2],
	                  -0.9689 * xyz[0] + 1.8758 * xyz[1] + 0.0415 * xyz[2],
	                   0.0557 * xyz[0] - 0.2040 * xyz[1] + 1.0570 * xyz[2] );
}
// white-balanced: sensitivity(0, 0) = (1, 1, 1)
inline gmVector3 sensitivity( double opdNm, double shift ){
	static const gmVector3 white = sensitivityRaw( 0.0, 0.0 );
	const gmVector3 s = sensitivityRaw( opdNm, shift );
	return gmVector3( s[0] / white[0], s[1] / white[1], s[2] / white[2] );
}

// The film's reflectance, RGB: light in medium n1 at cos theta1 meets a film of
//  index nf, d nm thick, over a base of index n3 + i k3 (per channel; k3 = 0 for a
//  dielectric). Belcour & Barla's IridescenceTerm, per channel of the base.
inline gmVector3 reflectance( double cosTheta1, double n1, double nf, double dNm,
		const gmVector3& n3, const gmVector3& k3 ){
	cosTheta1 = std::min( 1.0, std::max( 1e-6, cosTheta1 ) );
	dNm = std::max( 0.0, dNm );
	// the film fades into the outer medium as d -> 0 (theirs: smoothstep(0, 30 nm))
	const double t = std::min( 1.0, dNm / 30.0 ), sm = t * t * ( 3.0 - 2.0 * t );
	const double n2 = n1 + ( nf - n1 ) * sm;
	const double sin2T2 = sqr( n1 / n2 ) * ( 1.0 - sqr( cosTheta1 ) );
	if( sin2T2 >= 1.0 )
		return gmVector3( 1, 1, 1 );			// total reflection at the top
	const double cosTheta2 = std::sqrt( 1.0 - sin2T2 );

	// first interface: n1 -> film
	double R12[2], phi12[2];
	fresnelDielectric( cosTheta1, n1, n2, R12, phi12 );
	double T121[2], phi21[2];
	for( int q = 0; q < 2; q++ ){
		T121[q] = 1.0 - R12[q];
		phi21[q] = M_PI - phi12[q];
	}
	const double OPD = 2.0 * n2 * dNm * cosTheta2;		// optical path difference, nm

	gmVector3 out;
	const bool sameBase = n3[0] == n3[1] && n3[1] == n3[2] && k3[0] == k3[1] && k3[1] == k3[2];
	for( int c = 0; c < 3; c++ ){
		if( sameBase && c > 0 ){ out[c] = 0.0; continue; }
		// second interface: film -> base
		double R23[2], phi23[2];
		fresnelConductor( cosTheta2, n2, n3[c], k3[c], R23, phi23 );
		gmVector3 I;
		for( int q = 0; q < 2; q++ ){
			const double R123 = std::min( 0.9999, R12[q] * R23[q] );
			const double r123 = std::sqrt( R123 );
			const double Rs = sqr( T121[q] ) * R23[q] / ( 1.0 - R123 );
			// m = 0: the incoherent sum; m > 0: the interference (pairs of Diracs)
			const double C0 = R12[q] + Rs;
			I += gmVector3( C0, C0, C0 );
			double Cm = Rs - T121[q];
			const double phi2 = phi21[q] + phi23[q];
			for( int m = 1; m <= 3; m++ ){
				Cm *= r123;
				I += sensitivity( m * OPD, m * phi2 ) * ( 2.0 * Cm );
			}
		}
		I = I * 0.5;		// unpolarised: the mean of s and p
		if( sameBase ){
			for( int j = 0; j < 3; j++ ) out[j] = std::min( 1.0, std::max( 0.0, I[j] ) );
			break;
		}
		out[c] = std::min( 1.0, std::max( 0.0, I[c] ) );
	}
	return out;
}

// A metal's F0 colour -> its complex index n + i k, per channel (Gulbrandsen 2014,
//  edge tint g = F0): ((n-1)^2 + k^2) / ((n+1)^2 + k^2) = F0 exactly.
inline void metalIndex( const gmVector3& f0, gmVector3& n, gmVector3& k ){
	for( int c = 0; c < 3; c++ ){
		const double r = std::min( 0.99, std::max( 0.0, f0[c] ) ), g = r;
		const double sr = std::sqrt( r );
		const double nMin = ( 1.0 - r ) / ( 1.0 + r ), nMax = ( 1.0 + sr ) / ( 1.0 - sr );
		n[c] = g * nMin + ( 1.0 - g ) * nMax;
		k[c] = std::sqrt( std::max( 0.0, ( r * sqr( n[c] + 1.0 ) - sqr( n[c] - 1.0 ) ) / ( 1.0 - r ) ) );
	}
}

// The film at one shading point: what reflectance() needs, but the angle.
struct Film {
	double n1 = 1.0, nf = 1.33, d = 0.0;
	gmVector3 n3 = gmVector3( 1.5, 1.5, 1.5 ), k3 = gmVector3( 0, 0, 0 );
	gmVector3 R( double cosTheta1 ) const { return reflectance( cosTheta1, n1, nf, d, n3, k3 ); }
	static double mean( const gmVector3& v ){ return ( v[0] + v[1] + v[2] ) / 3.0; }
};

} // namespace thinfilm

// The thin-film part of a material. read() takes one keyword (already read into
// cmd) and its arguments; it returns false for words it does not know.
struct thin_film_params {
	bool on = false;
	double thickness = 400.0, ior = 1.33;		// nm, index
	double noiseScale = 0.0, noiseAmount = 0.0;
	bool thinWalled = false;

	// the thickness at an object-space point: a swirled (domain-warped) fBm
	double thicknessAt( const gmVector3& objPt ) const {
		if( noiseAmount <= 0.0 || noiseScale <= 0.0 )
			return thickness;
		const gmVector3 q = objPt * noiseScale;
		const gmVector3 warp( perlinFbm( q + gmVector3( 5.2, 1.3, 7.7 ), 3 ),
		                      perlinFbm( q + gmVector3( 1.7, 9.2, 3.4 ), 3 ),
		                      perlinFbm( q + gmVector3( 8.3, 2.8, 4.1 ), 3 ) );
		const double w = std::min( 1.0, std::max( -1.0, 1.6 * perlinFbm( q + warp * 2.5, 4 ) ) );
		return std::max( 0.0, thickness * ( 1.0 + noiseAmount * w ) );
	}

	bool read( const std::string& cmd, std::istream& ins ){
		if( cmd == "thin_film" ){
			double d = 0.0, n = 0.0;
			ins >> d >> n;
			if( ins.fail() || d < 0.0 || n < 1.0 ){
				std::cerr << "material: 'thin_film D N' needs a thickness D >= 0 (nm) and an index N >= 1;"
					" using 400 1.33" << std::endl;
				if( ins.fail() && !ins.eof() ) ins.clear();
				d = 400.0;  n = 1.33;
			}
			thickness = d;  ior = n;  on = true;
		}
		else if( cmd == "thin_film_noise" ){
			double s = 0.0, a = 0.0;
			ins >> s >> a;
			if( ins.fail() || s < 0.0 || a < 0.0 ){
				std::cerr << "material: 'thin_film_noise SCALE AMOUNT' needs two numbers >= 0; ignored" << std::endl;
				if( ins.fail() && !ins.eof() ) ins.clear();
				s = a = 0.0;
			}
			noiseScale = s;  noiseAmount = a;
		}
		else if( cmd == "thin_walled" ){
			std::string w;
			ins >> w;
			if( w == "on" || w == "1" ) thinWalled = true;
			else if( w == "off" || w == "0" ) thinWalled = false;
			else std::cerr << "material: 'thin_walled' needs on or off; ignored" << std::endl;
		}
		else
			return false;
		return true;
	}
};

#endif
