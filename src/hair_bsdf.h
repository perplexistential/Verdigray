// *************************************************************************
//    file: hair_bsdf.h
// purpose: The hair fibre BSDF for path mode (begin_hair; hair.h): the
//          R, TT and TRT lobes plus the rest, with longitudinal (beta_m) and
//          azimuthal (beta_n) roughness, scale tilt (alpha) and absorption
//          inside the fibre from melanin or a colour.
//
//  Chiang, Bitterli, Tappan and Burley, "A Practical and Controllable Hair
//  and Fur Model for Production Path Tracing", Computer Graphics Forum 35(2),
//  2016 (EGSR); built on Marschner, Jensen, Cammarano, Worley and Hanrahan,
//  "Light Scattering from Human Hair Fibers", SIGGRAPH 2003. d'Eon et al.
//  2011 for the longitudinal term M_p.
//
//  Ported from pbrt-v4's HairBxDF (src/pbrt/bxdfs.h, bxdfs.cpp; Pharr, Jakob
//  and Humphreys, Apache License 2.0), with its helpers I0, LogI0, the
//  trimmed logistic and FrDielectric. Changes: double precision, RGB
//  instead of sampled spectra, and evalCos() returns f |cos theta_i| (the
//  value pbrt's integrator forms), as the other BSDFs here do.
//
//  The local frame (as in pbrt): x along the fibre (the curve's tangent),
//  y and z across it; sin theta = w.x, phi = atan2( w.z, w.y ); h in [-1, 1]
//  is where the ray struck across the fibre's width (0: dead centre).
//  The material keywords (begin_material inside begin_hair):
//    eumelanin E  pheomelanin P   the pigments (pbrt: black ~8, brown 1.3,
//                                 blonde 0.3; red hair adds pheomelanin)
//    hair_color R G B             or the colour directly (Chiang eq. 9)
//    hair_roughness B             beta_m, longitudinal (default 0.3)
//    hair_azimuthal_roughness B   beta_n (default 0.3)
//    hair_scale_angle DEG         alpha, the cuticle scales' tilt (default 2)
//    hair_ior N                   eta (default 1.55)
// *************************************************************************

#ifndef HAIR_BSDF_H
#define HAIR_BSDF_H

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <gmVec3.h>

struct hair_params {
	bool on = false;			// set by begin_hair for its material
	bool hasColor = false;
	gmVector3 color;			// hair_color
	double eumelanin = -1.0, pheomelanin = 0.0;	// eumelanin < 0: not given
	double beta_m = 0.3, beta_n = 0.3, alpha = 2.0, eta = 1.55;

	bool read( const std::string& cmd, std::istream& ins ){
		if( cmd == "hair" ){ on = true; return true; }
		if( cmd == "eumelanin" ){ ins >> eumelanin; return true; }
		if( cmd == "pheomelanin" ){ ins >> pheomelanin; if( eumelanin < 0 ) eumelanin = 0; return true; }
		if( cmd == "hair_color" ){ ins >> color; hasColor = true; return true; }
		if( cmd == "hair_roughness" ){ ins >> beta_m; return true; }
		if( cmd == "hair_azimuthal_roughness" ){ ins >> beta_n; return true; }
		if( cmd == "hair_scale_angle" ){ ins >> alpha; return true; }
		if( cmd == "hair_ior" ){ ins >> eta; return true; }
		return false;
	}

	// sigma_a per unit fibre radius (linear RGB)
	gmVector3 sigmaA( void ) const {
		const double bn = std::min( 1.0, std::max( 0.0, beta_n ) );
		if( hasColor ){
			// pbrt SigmaAFromReflectance (Chiang eq. 9)
			const double k = 5.969 - 0.215 * bn + 2.532 * bn*bn - 10.73 * pow( bn, 3 )
				+ 5.574 * pow( bn, 4 ) + 0.245 * pow( bn, 5 );
			gmVector3 s;
			for( int c = 0; c < 3; c++ ){
				const double l = log( std::min( 1.0, std::max( 1e-4, color[c] ) ) ) / k;
				s[c] = l * l;
			}
			return s;
		}
		// pbrt SigmaAFromConcentration (Donner and Jensen's melanin absorption)
		const double ce = eumelanin < 0 ? 1.3 : eumelanin, cp = pheomelanin;
		return gmVector3( 0.419, 0.697, 1.37 ) * ce + gmVector3( 0.187, 0.4, 1.05 ) * cp;
	}

	// roughly the colour the hair reads as (the denoiser's albedo guide):
	//  SigmaAFromReflectance inverted
	gmVector3 albedo( void ) const {
		const double bn = std::min( 1.0, std::max( 0.0, beta_n ) );
		const double k = 5.969 - 0.215 * bn + 2.532 * bn*bn - 10.73 * pow( bn, 3 )
			+ 5.574 * pow( bn, 4 ) + 0.245 * pow( bn, 5 );
		gmVector3 s = sigmaA(), a;
		for( int c = 0; c < 3; c++ )
			a[c] = exp( -sqrt( std::max( 0.0, s[c] ) ) * k );
		return a;
	}
};

namespace hairbsdf {

static const int pMax = 3;

inline double sqr( double x ){ return x * x; }
inline double safeSqrt( double x ){ return sqrt( std::max( 0.0, x ) ); }
inline double safeASin( double x ){ return asin( std::min( 1.0, std::max( -1.0, x ) ) ); }

inline double I0( double x ){
	// mrt-207: as many terms as it takes (pbrt stops at 10: 2% low at x = 12)
	double val = 1, term = 1;
	const double q = 0.25 * x * x;
	for( int i = 1; i < 30 && term > 1e-9 * val; ++i ){
		term *= q / ( i * i );
		val += term;
	}
	return val;
}
inline double logI0( double x ){
	// ln of e^x / sqrt( 2 pi x ) ( 1 + 1 / (8x) + 9 / (128 x^2) + ... ), Abramowitz & Stegun 9.7.1
	//  (mrt-207: pbrt halves the 1 / (8x): up to 0.5% low)
	if( x > 12 )
		return x + 0.5 * ( -log( 2 * M_PI ) + log( 1 / x ) ) + 1 / ( 8 * x ) + 1 / ( 16 * x * x );
	return log( I0( x ) );
}
inline double logistic( double x, double s ){
	x = fabs( x );
	return exp( -x / s ) / ( s * sqr( 1 + exp( -x / s ) ) );
}
inline double logisticCDF( double x, double s ){ return 1 / ( 1 + exp( -x / s ) ); }
inline double trimmedLogistic( double x, double s, double a, double b ){
	return logistic( x, s ) / ( logisticCDF( b, s ) - logisticCDF( a, s ) );
}
inline double sampleTrimmedLogistic( double u, double s, double a, double b ){
	const double pa = logisticCDF( a, s ), pb = logisticCDF( b, s );
	u = std::min( 1.0 - 1e-12, std::max( 1e-12, pa + u * ( pb - pa ) ) );
	const double x = -s * log( 1 / u - 1 );
	return std::min( b, std::max( a, x ) );
}
// unpolarised Fresnel reflectance of a dielectric (pbrt FrDielectric)
inline double frDielectric( double cosI, double eta ){
	cosI = std::min( 1.0, std::max( -1.0, cosI ) );
	if( cosI < 0 ){ eta = 1 / eta; cosI = -cosI; }
	const double sin2T = ( 1 - cosI * cosI ) / ( eta * eta );
	if( sin2T >= 1 ) return 1;
	const double cosT = safeSqrt( 1 - sin2T );
	const double rpa = ( eta * cosI - cosT ) / ( eta * cosI + cosT ),
	             rpe = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
	return ( rpa * rpa + rpe * rpe ) / 2;
}
inline double Mp( double cosTi, double cosTo, double sinTi, double sinTo, double v ){
	const double a = cosTi * cosTo / v, b = sinTi * sinTo / v;
	return v <= .1 ? exp( logI0( a ) - b - 1 / v + 0.6931 + log( 1 / ( 2 * v ) ) )
	               : ( exp( -b ) * I0( a ) ) / ( sinh( 1 / v ) * 2 * v );
}
inline double Phi( int p, double gammaO, double gammaT ){
	return 2 * p * gammaT - 2 * gammaO + p * M_PI;
}
inline double Np( double phi, int p, double s, double gammaO, double gammaT ){
	double dphi = phi - Phi( p, gammaO, gammaT );
	while( dphi > M_PI ) dphi -= 2 * M_PI;
	while( dphi < -M_PI ) dphi += 2 * M_PI;
	return trimmedLogistic( dphi, s, -M_PI, M_PI );
}
inline double avg( const gmVector3& c ){ return ( c[0] + c[1] + c[2] ) / 3.0; }
inline gmVector3 mulv( const gmVector3& a, const gmVector3& b ){
	return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] );
}

class BSDF {
	public:
		BSDF( double h, const hair_params& hp ) : h( std::min( 1.0, std::max( -1.0, h ) ) ) {
			eta = hp.eta;
			sigma_a = hp.sigmaA();
			const double bm = std::min( 1.0, std::max( 0.0, hp.beta_m ) ),
			             bn = std::min( 1.0, std::max( 0.0, hp.beta_n ) );
			v[0] = sqr( 0.726 * bm + 0.812 * sqr( bm ) + 3.7 * pow( bm, 20 ) );
			v[1] = .25 * v[0];
			v[2] = 4 * v[0];
			for( int p = 3; p <= pMax; ++p ) v[p] = v[2];
			v[0] = std::max( v[0], 1e-4 ); v[1] = std::max( v[1], 1e-4 );
			v[2] = std::max( v[2], 1e-4 ); v[3] = std::max( v[3], 1e-4 );
			s = 0.626657069 * ( 0.265 * bn + 1.194 * sqr( bn ) + 5.372 * pow( bn, 22 ) );
			s = std::max( s, 1e-3 );
			sin2kAlpha[0] = sin( hp.alpha * M_PI / 180.0 );
			cos2kAlpha[0] = safeSqrt( 1 - sqr( sin2kAlpha[0] ) );
			for( int i = 1; i < pMax; ++i ){
				sin2kAlpha[i] = 2 * cos2kAlpha[i-1] * sin2kAlpha[i-1];
				cos2kAlpha[i] = sqr( cos2kAlpha[i-1] ) - sqr( sin2kAlpha[i-1] );
			}
			gammaO = safeASin( this->h );
		}

		// f(wo, wi) |cos theta_i|: pbrt's f() without its divide by |wi.z|,
		//  which pbrt's integrator multiplies straight back
		gmVector3 evalCos( const gmVector3& wo, const gmVector3& wi ) const {
			const double sinTo = wo[0], cosTo = safeSqrt( 1 - sqr( sinTo ) );
			const double phiO = atan2( wo[2], wo[1] );
			const double sinTi = wi[0], cosTi = safeSqrt( 1 - sqr( sinTi ) );
			const double phiI = atan2( wi[2], wi[1] );
			const double sinTt = sinTo / eta, cosTt = safeSqrt( 1 - sqr( sinTt ) );
			double gammaT;
			const gmVector3 T = transmittance( sinTo, cosTo, cosTt, gammaT );
			const double phi = phiI - phiO;
			gmVector3 ap[pMax + 1];
			Ap( cosTo, T, ap );
			gmVector3 fsum;
			for( int p = 0; p < pMax; ++p ){
				double sinTpo, cosTpo;
				tilt( p, sinTo, cosTo, sinTpo, cosTpo );
				fsum += ap[p] * ( Mp( cosTi, cosTpo, sinTi, sinTpo, v[p] ) * Np( phi, p, s, gammaO, gammaT ) );
			}
			fsum += ap[pMax] * ( Mp( cosTi, cosTo, sinTi, sinTo, v[pMax] ) / ( 2 * M_PI ) );
			for( int c = 0; c < 3; c++ )
				if( !std::isfinite( fsum[c] ) ) return gmVector3();
			return fsum;
		}

		// the same fibre struck at another offset
		void setH( double at ){ h = std::min( 1.0, std::max( -1.0, at ) );  gammaO = safeASin( h ); }

		double pdf( const gmVector3& wo, const gmVector3& wi ) const {
			const double sinTo = wo[0], cosTo = safeSqrt( 1 - sqr( sinTo ) );
			const double phiO = atan2( wo[2], wo[1] );
			const double sinTi = wi[0], cosTi = safeSqrt( 1 - sqr( sinTi ) );
			const double phiI = atan2( wi[2], wi[1] );
			const double etap = safeSqrt( eta * eta - sqr( sinTo ) ) / std::max( cosTo, 1e-12 );
			const double gammaT = safeASin( h / etap );
			double apPdf[pMax + 1];
			ApPDF( cosTo, apPdf );
			const double phi = phiI - phiO;
			double pd = 0;
			for( int p = 0; p < pMax; ++p ){
				double sinTpo, cosTpo;
				tilt( p, sinTo, cosTo, sinTpo, cosTpo );
				pd += Mp( cosTi, cosTpo, sinTi, sinTpo, v[p] ) * apPdf[p] * Np( phi, p, s, gammaO, gammaT );
			}
			pd += Mp( cosTi, cosTo, sinTi, sinTo, v[pMax] ) * apPdf[pMax] / ( 2 * M_PI );
			return std::isfinite( pd ) ? pd : 0.0;
		}

		// samples wi for wo (u0 picks the lobe, then is reused for N_p, as in pbrt)
		bool sample( const gmVector3& wo, double u0, double u1, double u2, gmVector3& wi ) const {
			const double sinTo = wo[0], cosTo = safeSqrt( 1 - sqr( sinTo ) );
			const double phiO = atan2( wo[2], wo[1] );
			double apPdf[pMax + 1];
			ApPDF( cosTo, apPdf );
			int p = 0;
			double uc = u0;
			for( ; p < pMax; ++p ){
				if( uc < apPdf[p] ) break;
				uc -= apPdf[p];
			}
			uc = std::min( 1.0 - 1e-12, apPdf[p] > 0 ? uc / apPdf[p] : 0.5 );
			uc = std::max( 0.0, uc );
			double sinTpo, cosTpo;
			tilt( p, sinTo, cosTo, sinTpo, cosTpo );
			const double cosTheta = 1 + v[p] * log( std::max( u1, 1e-5 ) + ( 1 - u1 ) * exp( -2 / v[p] ) );
			const double sinTheta = safeSqrt( 1 - sqr( cosTheta ) );
			const double cosPhi = cos( 2 * M_PI * u2 );
			const double sinTi = std::min( 1.0, std::max( -1.0, -cosTheta * sinTpo + sinTheta * cosPhi * cosTpo ) );
			const double cosTi = safeSqrt( 1 - sqr( sinTi ) );
			const double etap = safeSqrt( eta * eta - sqr( sinTo ) ) / std::max( cosTo, 1e-12 );
			const double gammaT = safeASin( h / etap );
			const double dphi = p < pMax ? Phi( p, gammaO, gammaT ) + sampleTrimmedLogistic( uc, s, -M_PI, M_PI )
			                             : 2 * M_PI * uc;
			const double phiI = phiO + dphi;
			wi = gmVector3( sinTi, cosTi * cos( phiI ), cosTi * sin( phiI ) );
			return std::isfinite( wi[0] ) && std::isfinite( wi[1] ) && std::isfinite( wi[2] );
		}

	private:
		double h, eta, gammaO, s;
		gmVector3 sigma_a;
		double v[pMax + 1];
		double sin2kAlpha[pMax], cos2kAlpha[pMax];

		// the cuticle scales tilt each lobe's cone (pbrt: R by -2a, TT by a, TRT by 4a)
		void tilt( int p, double sinTo, double cosTo, double& sinTpo, double& cosTpo ) const {
			if( p == 0 ){
				sinTpo = sinTo * cos2kAlpha[1] - cosTo * sin2kAlpha[1];
				cosTpo = cosTo * cos2kAlpha[1] + sinTo * sin2kAlpha[1];
			}
			else if( p == 1 ){
				sinTpo = sinTo * cos2kAlpha[0] + cosTo * sin2kAlpha[0];
				cosTpo = cosTo * cos2kAlpha[0] - sinTo * sin2kAlpha[0];
			}
			else if( p == 2 ){
				sinTpo = sinTo * cos2kAlpha[2] + cosTo * sin2kAlpha[2];
				cosTpo = cosTo * cos2kAlpha[2] - sinTo * sin2kAlpha[2];
			}
			else{ sinTpo = sinTo; cosTpo = cosTo; }
			cosTpo = fabs( cosTpo );
		}

		// one pass through the fibre's inside
		gmVector3 transmittance( double sinTo, double cosTo, double cosTt, double& gammaT ) const {
			const double etap = safeSqrt( eta * eta - sqr( sinTo ) ) / std::max( cosTo, 1e-12 );
			const double sinGt = h / etap, cosGt = safeSqrt( 1 - sqr( sinGt ) );
			gammaT = safeASin( sinGt );
			const double len = 2 * cosGt / std::max( cosTt, 1e-12 );
			return gmVector3( exp( -sigma_a[0] * len ), exp( -sigma_a[1] * len ), exp( -sigma_a[2] * len ) );
		}

		void Ap( double cosTo, const gmVector3& T, gmVector3 ap[pMax + 1] ) const {
			const double cosGo = safeSqrt( 1 - sqr( h ) );
			const double f = frDielectric( cosTo * cosGo, eta );
			ap[0] = gmVector3( f, f, f );
			ap[1] = T * sqr( 1 - f );
			for( int p = 2; p < pMax; ++p )
				ap[p] = mulv( ap[p-1], T ) * f;
			gmVector3 rest;
			for( int c = 0; c < 3; c++ ){
				const double d = 1 - T[c] * f;
				rest[c] = d > 0 ? ap[pMax-1][c] * f * T[c] / d : 0.0;
			}
			ap[pMax] = rest;
		}

		void ApPDF( double cosTo, double apPdf[pMax + 1] ) const {
			const double sinTo = safeSqrt( 1 - sqr( cosTo ) );
			const double sinTt = sinTo / eta, cosTt = safeSqrt( 1 - sqr( sinTt ) );
			double gammaT;
			const gmVector3 T = transmittance( sinTo, cosTo, cosTt, gammaT );
			gmVector3 ap[pMax + 1];
			Ap( cosTo, T, ap );
			double sum = 0;
			for( int i = 0; i <= pMax; ++i ) sum += avg( ap[i] );
			for( int i = 0; i <= pMax; ++i ) apPdf[i] = sum > 0 ? avg( ap[i] ) / sum : ( i == 0 ? 1.0 : 0.0 );
		}
};

// A point of a strand as seen along unit wo, asked in the world's directions: T along the strand (any length), n the
//  tube's normal. The local frame: X along it, Z = wo across it, h = where across the fibre's width the ray struck (n on Y)
class At {
	public:
		At( const gmVector3& T, const gmVector3& n, const gmVector3& wo, const hair_params& hp ) : b( 0.0, hp ) {
			X = T;
			if( X.length() <= 0.0 ) X = cross( n, wo );
			X.normalize();
			nPerp = n - X * dot( n, X );
			look( wo );
		}
		// the same point seen from elsewhere
		At seenFrom( const gmVector3& wo ) const { At a = *this;  a.look( wo );  return a; }

		const gmVector3& along( void ) const { return X; }
		gmVector3 toLocal( const gmVector3& v ) const { return gmVector3( dot( v, X ), dot( v, Y ), dot( v, Z ) ); }
		gmVector3 evalCos( const gmVector3& wi ) const { return b.evalCos( wol, toLocal( wi ) ); }		// f |cos theta_i|
		double pdf( const gmVector3& wi ) const { return b.pdf( wol, toLocal( wi ) ); }
		// a way wi on: its density (0: none) and f |cos theta_i|
		double sample( double c, double u, double v, gmVector3& wi, gmVector3& f ) const {
			gmVector3 w;
			if( !b.sample( wol, c, u, v, w ) ) return 0.0;
			const double p = b.pdf( wol, w );
			if( !( p > 0.0 ) ) return 0.0;
			f = b.evalCos( wol, w );
			wi = X * w[0] + Y * w[1] + Z * w[2];
			return p;
		}

	private:
		BSDF b;
		gmVector3 X, Y, Z, nPerp, wol;

		void look( const gmVector3& wo ){
			Z = wo - X * dot( wo, X );
			if( Z.length() < 1e-9 ){		// (it looks along the strand)
				Z = cross( fabs( X[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), X );
			}
			Z.normalize();
			Y = cross( Z, X );
			b.setH( nPerp.length() > 0.0 ? dot( nPerp, Y ) / nPerp.length() : 0.0 );
			wol = toLocal( wo );
		}
};

}	// namespace hairbsdf

#endif
