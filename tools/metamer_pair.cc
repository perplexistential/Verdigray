// tools/metamer_pair.cc: design a metamer for a colour. It prints a `reflectance`
// line whose colour under daylight (the renderer's white) is the given colour,
// but which looks different from that colour under another lamp.
//
//   g++ -O2 -std=gnu++17 -Isrc -Isrc/libgm tools/metamer_pair.cc src/libgm/*.cc -o /tmp/metamer_pair
//   /tmp/metamer_pair R G B LAMP [STRENGTH [pair]]
//
// R G B is a linear colour. A is that colour as the renderer reads it in a
// spectral scene: spectral::reflectance(), a smooth curve. B = A + t g, where g is
// a "metameric black": a curve the camera cannot see under daylight. Its three
// responses there, the integrals of w_c x W x g, are 0, so B and A have the same
// colour in daylight. g is the part of the camera's
// response under LAMP (w_c x L) that daylight's responses cannot see (projected
// off them), red minus green, so under LAMP B is redder and A greener. t is as
// large as 0 < B < 1 allows, times STRENGTH (default 1). With `pair`, both
// swatches are designed: B = A + t g and A2 = A - t g, so they part twice as far
// under LAMP (two "identical" greys in a shop, one warmer and one cooler at
// home); t is then as large as both allow. Each is sampled every
// 10 nm, 380 - 730, and nudged (by a mix of the daylight responses) until its
// daylight colour matches A's again after the sampling. Wyszecki & Stiles
// ("Color Science", 2nd ed., section 3.8) and Cohen & Kappauf's matrix R
// decomposition are where metameric blacks come from.
#include "spectral.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace spectral;

static const int NB = spectrum::BINS;			// the camera's 1 nm bins, 360 - 830
static double binL( int i ){ return spectrum::LAMBDA_MIN + i + 0.5; }

// response c of a reflectance r under light S: mean over the bins of k_c w_c S r
static gmVector3 colourOf( const std::vector<double>& r, const Curve& S ){
	const spectrum::Table& t = spectrum::table();
	gmVector3 c;
	for( int i = 0; i < NB; i++ )
		for( int k = 0; k < 3; k++ ) c[k] += reference().k[k] * t.w[i][k] * S.at( binL( i ) ) * r[i];
	return c / (double)NB;
}
static void solve3( double G[3][3], const double b[3], double x[3] ){
	double a[3][4];
	for( int i = 0; i < 3; i++ ){ for( int j = 0; j < 3; j++ ) a[i][j] = G[i][j];  a[i][3] = b[i]; }
	for( int c = 0; c < 3; c++ ){
		int p = c;
		for( int r = c + 1; r < 3; r++ ) if( fabs( a[r][c] ) > fabs( a[p][c] ) ) p = r;
		for( int j = 0; j < 4; j++ ) std::swap( a[c][j], a[p][j] );
		for( int r = 0; r < 3; r++ ) if( r != c ){
			const double f = a[r][c] / a[c][c];
			for( int j = 0; j < 4; j++ ) a[r][j] -= f * a[c][j];
		}
	}
	for( int i = 0; i < 3; i++ ) x[i] = a[i][3] / a[i][i];
}

int main( int argc, char** argv ){
	if( argc < 5 ){ fprintf( stderr, "usage: metamer_pair R G B LAMP [STRENGTH [pair]]\n" ); return 1; }
	const bool pair = argc > 6 && std::string( argv[6] ) == "pair";
	const gmVector3 X( atof( argv[1] ), atof( argv[2] ), atof( argv[3] ) );
	std::string err;
	auto L = lamp( argv[4], 0.0, err );
	if( !L ){ fprintf( stderr, "%s\n", err.c_str() ); return 1; }
	const double strength = argc > 5 ? atof( argv[5] ) : 1.0;
	const Curve& W = reference().white;
	const spectrum::Table& t = spectrum::table();

	// daylight's responses r_c and the lamp's q_c, per bin
	std::vector<double> r[3], q[3], A( NB );
	for( int k = 0; k < 3; k++ ){ r[k].resize( NB );  q[k].resize( NB ); }
	for( int i = 0; i < NB; i++ ){
		A[i] = reflectance( X, binL( i ) )[0];
		for( int k = 0; k < 3; k++ ){
			r[k][i] = t.w[i][k] * W.at( binL( i ) );
			q[k][i] = t.w[i][k] * L->at( binL( i ) );
		}
	}
	double G[3][3];
	for( int a = 0; a < 3; a++ ) for( int b = 0; b < 3; b++ ){
		G[a][b] = 0;
		for( int i = 0; i < NB; i++ ) G[a][b] += r[a][i] * r[b][i];
	}
	// project v off span{r}: v - R G^-1 R^T v
	auto project = [&]( std::vector<double> v ){
		double rv[3] = { 0, 0, 0 }, x[3];
		for( int a = 0; a < 3; a++ ) for( int i = 0; i < NB; i++ ) rv[a] += r[a][i] * v[i];
		solve3( G, rv, x );
		for( int i = 0; i < NB; i++ ) for( int a = 0; a < 3; a++ ) v[i] -= x[a] * r[a][i];
		return v;
	};
	std::vector<double> qr = project( q[0] ), qg = project( q[1] ), g( NB );
	double gmax = 0;
	for( int i = 0; i < NB; i++ ){ g[i] = qr[i] - qg[i];  gmax = std::max( gmax, fabs( g[i] ) ); }
	for( double& x : g ) x /= gmax;
	// the largest t with 0.02 <= A + t g <= 0.98
	double tmax = 1e9;
	for( int i = 0; i < NB; i++ ){
		if( g[i] > 1e-9 || ( pair && g[i] < -1e-9 ) ) tmax = std::min( tmax, ( 0.98 - A[i] ) / fabs( g[i] ) );
		if( g[i] < -1e-9 || ( pair && g[i] > 1e-9 ) ) tmax = std::min( tmax, ( A[i] - 0.02 ) / fabs( g[i] ) );
	}
	const double tt = std::max( 0.0, tmax ) * strength;

	// a swatch A + s g every 10 nm, nudged until its daylight colour is A's
	const int NP = 36;
	const gmVector3 XA = colourOf( A, W );
	auto design = [&]( double sgn, double* lp, double* vp, std::vector<double>& B ){
		for( int j = 0; j < NP; j++ ){
			lp[j] = 380 + 10 * j;
			const int i = std::min( NB - 1, std::max( 0, (int)( lp[j] - spectrum::LAMBDA_MIN ) ) );
			vp[j] = A[i] + sgn * tt * g[i];
		}
		B.assign( NB, 0.0 );
		for( int it = 0; it < 7; it++ ){
			auto c = fromPoints( lp, vp, NP, err );
			for( int i = 0; i < NB; i++ ) B[i] = c->at( binL( i ) );
			if( it == 6 ) break;
			const gmVector3 d = XA - colourOf( B, W );
			// a mix of the r_c that adds d: (k_c / NB) (G beta)_c = d_c
			double rhs[3], beta[3];
			for( int k = 0; k < 3; k++ ) rhs[k] = d[k] * NB / reference().k[k];
			solve3( G, rhs, beta );
			for( int j = 0; j < NP; j++ ){
				const int i = std::min( NB - 1, std::max( 0, (int)( lp[j] - spectrum::LAMBDA_MIN ) ) );
				for( int a = 0; a < 3; a++ ) vp[j] += beta[a] * r[a][i];
				vp[j] = std::min( 1.0, std::max( 0.0, vp[j] ) );
			}
		}
	};
	double lp[NP], vp[NP], lp2[NP], vp2[NP];
	std::vector<double> B, A2;
	design( 1.0, lp, vp, B );
	if( pair ) design( -1.0, lp2, vp2, A2 );
	else A2 = A;

	auto show = [&]( const char* name, const Curve& S ){
		const gmVector3 a = colourOf( A2, S ), b = colourOf( B, S );
		printf( "  %-12s A %.3f %.3f %.3f   B %.3f %.3f %.3f\n", name, a[0], a[1], a[2], b[0], b[1], b[2] );
	};
	printf( "# t = %.3f (of %.3f); linear colours under each lamp (equal power):\n", tt, tmax );
	const char* lamps[] = { "daylight", "incandescent", "candle", "fluorescent", "sodium" };
	for( const char* n : lamps ){ auto S = lamp( n, 0.0, err );  show( n, *S ); }
	auto line = [&]( const char* tag, const double* l, const double* v ){
		printf( "%sreflectance", tag );
		for( int j = 0; j < NP; j++ ) printf( " %g %.3f", l[j], v[j] );
		printf( "\n" );
	};
	if( pair ) line( "# A:\n", lp2, vp2 );
	line( pair ? "# B:\n" : "", lp, vp );
	return 0;
}
