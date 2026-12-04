// Checks thin_film.h's analytic (Belcour & Barla 2017) film reflectance against a
// brute-force one: the exact complex Airy reflectance at every 0.25 nm, s and p
// averaged, integrated against the CIE 1931 matching functions (spectrum.h's fit)
// and white-balanced the same way. Dielectric and conductor bases. Expect agreement
// to about 0.02 (the Gaussian fits and the series cut at m = 3 differ a little).
//   g++ -O2 -std=gnu++17 -Isrc -Isrc/libgm tools/thin_film_check.cc src/libgm/*.cc -o /tmp/tfc && /tmp/tfc
#include <complex>
#include <cstdio>
#include <cmath>
#include "thin_film.h"
#include "spectrum.h"

double perlinFbm( const gmVector3&, int ){ return 0.0; }	// (thin_film.h's noise; unused)

typedef std::complex<double> C;

static gmVector3 brute( double ct1, double n1, double nf, double d, double n3, double k3 ){
	double acc[3] = { 0, 0, 0 }, wsum[3] = { 0, 0, 0 };
	for( double l = 360.0; l < 830.0; l += 0.25 ){
		double X, Y, Z;
		spectrum::cieXYZ( l, X, Y, Z );
		const C N1( n1, 0 ), N2( nf, 0 ), N3( n3, k3 ), s1( std::sqrt( 1.0 - ct1 * ct1 ), 0 ), c1( ct1, 0 );
		const C c2 = std::sqrt( 1.0 - ( N1 / N2 ) * ( N1 / N2 ) * s1 * s1 );
		C c3 = std::sqrt( 1.0 - ( N1 / N3 ) * ( N1 / N3 ) * s1 * s1 );
		if( ( N3 * c3 ).imag() < 0.0 ) c3 = -c3;
		double R = 0.0;
		for( int pol = 0; pol < 2; pol++ ){
			C r12, r23;
			if( pol == 0 ){ r12 = ( N2 * c1 - N1 * c2 ) / ( N2 * c1 + N1 * c2 ); r23 = ( N3 * c2 - N2 * c3 ) / ( N3 * c2 + N2 * c3 ); }
			else          { r12 = ( N1 * c1 - N2 * c2 ) / ( N1 * c1 + N2 * c2 ); r23 = ( N2 * c2 - N3 * c3 ) / ( N2 * c2 + N3 * c3 ); }
			const C e = std::exp( C( 0, 1 ) * ( 4.0 * M_PI * N2 * d * c2 / l ) );
			R += 0.5 * std::norm( ( r12 + r23 * e ) / ( 1.0 + r12 * r23 * e ) );
		}
		const double rgb[3] = { 3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z,
		                        0.0557 * X - 0.2040 * Y + 1.0570 * Z };
		for( int c = 0; c < 3; c++ ){ acc[c] += R * rgb[c];  wsum[c] += rgb[c]; }
	}
	return gmVector3( acc[0] / wsum[0], acc[1] / wsum[1], acc[2] / wsum[2] );
}

int main( void ){
	struct Case { double ct, n1, nf, d, n3, k3; } cases[] = {
		{ 1.0, 1.0, 1.33, 100, 1.0, 0 }, { 1.0, 1.0, 1.33, 250, 1.0, 0 }, { 1.0, 1.0, 1.33, 400, 1.0, 0 },
		{ 0.5, 1.0, 1.33, 400, 1.0, 0 }, { 0.2, 1.0, 1.33, 700, 1.0, 0 }, { 1.0, 1.0, 1.33, 1500, 1.0, 0 },
		{ 0.8, 1.0, 1.45, 300, 1.33, 0 }, { 0.7, 1.0, 2.5, 150, 1.5, 0 }, { 0.9, 1.5, 1.33, 300, 1.0, 0 },
		{ 1.0, 1.0, 2.4, 100, 2.0, 3.0 }, { 1.0, 1.0, 2.4, 250, 2.0, 3.0 }, { 0.6, 1.0, 2.4, 250, 2.0, 3.0 },
		{ 1.0, 1.0, 1.5, 0, 2.0, 3.0 }, { 0.3, 1.0, 2.6, 60, 2.9, 3.1 } };
	double worst = 0.0;
	for( const Case& t : cases ){
		const gmVector3 a = thinfilm::reflectance( t.ct, t.n1, t.nf, t.d, gmVector3( t.n3, t.n3, t.n3 ), gmVector3( t.k3, t.k3, t.k3 ) );
		const gmVector3 b = brute( t.ct, t.n1, t.nf, t.d, t.n3, t.k3 );
		double e = 0.0;
		for( int c = 0; c < 3; c++ ) e = std::max( e, std::fabs( a[c] - b[c] ) );
		worst = std::max( worst, e );
		printf( "cos %.1f n1 %.2f film %.2f %5.0f nm base %.2f+%.1fi | analytic %.3f %.3f %.3f | brute %.3f %.3f %.3f | %.3f\n",
			t.ct, t.n1, t.nf, t.d, t.n3, t.k3, a[0], a[1], a[2], b[0], b[1], b[2], e );
	}
	printf( "worst difference %.3f: %s\n", worst, worst < 0.04 ? "ok" : "TOO FAR" );
	return worst < 0.04 ? 0 : 1;
}
