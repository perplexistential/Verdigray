// mrt-115 probe. Build: g++ -O3 -std=gnu++17 -Isrc -Isrc/libgm tools/lens_noise_probe.cc -o /tmp/x -lpthread
//  args: tanHalfX aspect aperture focus [blades rotDeg]  (dof: 0.333333 1.333 0.22 18.604 6 15; daves_eye: 0.888889 1.777778 0.11 10.3752)
// mrt-115 probe: where the traced lens's camera-sample noise comes from, on a white scene.
#include "../src/traced_camera.cc"
#include "spectrum.h"
#include <chrono>
#include <cstdio>
#include <random>
using namespace optics;
int main( int argc, char** argv ){
	const double tanX = atof( argv[1] ), aspect = atof( argv[2] ), ap = atof( argv[3] ), focus = atof( argv[4] );
	const int blades = argc > 5 ? atoi( argv[5] ) : 0;  const double rot = argc > 6 ? atof( argv[6] ) * M_PI / 180 : 0;
	const int W = 320, H = (int)( W / aspect + 0.5 );
	TracedCameraSettings ts;  ts.fitTanX = tanX;
	autoTracedLens( tanX, aspect, ap, ts );
	TracedLens T;  std::string err;
	auto t0 = std::chrono::steady_clock::now();
	if( !buildTracedLens( ts, focus, aspect, blades, rot, T, err ) ){ printf( "ERR %s\n", err.c_str() ); return 1; }
	double setup = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
	const LensSystem& L = T.L;
	printf( "lens %s x%g f/%g setup %.2f s film %g x %g mm\n", ts.lens.c_str(), T.scale, T.fNumber, setup, L.filmHalfX, L.filmHalfY );
	const double pw = 2 * L.filmHalfX / W, ph = 2 * L.filmHalfY / H;
	std::mt19937_64 rng( 1 );  std::uniform_real_distribution<double> U( 0, 1 );
	const int NP = atoi( getenv( "NP" ) ? getenv( "NP" ) : "1500" ), M = 64;
	long calls = 0, blocked = 0, laneTry = 0, laneOk = 0, heroAlone = 0;
	double sumRelVar[4] = { 0, 0, 0, 0 }, sumMean[4] = {0,0,0,0};  int npx = 0;
	double tLens = 0;
	for( int p = 0; p < NP; p++ ){
		const int ix = (int)( U( rng ) * W ), iy = (int)( U( rng ) * H );
		const double x0 = -L.filmHalfX + ix * pw, y0 = -L.filmHalfY + iy * ph;
		const double rect[4] = { x0, y0, x0 + pw, y0 + ph };
		double s[4] = { 0, 0, 0, 0 }, s2[4] = { 0, 0, 0, 0 };
		auto a = std::chrono::steady_clock::now();
		for( int m = 0; m < M; m++ ){
			const double fx = x0 + U( rng ) * pw, fy = y0 + U( rng ) * ph;
			const double uh = U( rng );
			double lams[4], lbs[12];
			for( int k = 0; k < 4; k++ ){ gmVector3 f;  lams[k] = spectrum::sampleWavelength( heroU( uh, k ), f );  for( int c = 0; c < 3; c++ ) lbs[3*k+c] = f[c]; }
			V3<double> o, d;  double w, wh[3], wm[3] = { 0, 0, 0 }, wl[4];
			calls++;
			if( heroLens<double>( L, nullptr, 0.0, fx, fy, rect, lams, lbs, U( rng ), U( rng ), 0.0, 0.0, o, d, w, wh, wm, 0.0, nullptr, wl ) ){
				int n = 0;  for( int k = 1; k < 4; k++ ) n += wl[k] > 0;
				laneTry += 3;  laneOk += n;  heroAlone += n == 0;
			} else{ blocked++;  wm[0] = wm[1] = wm[2] = 0; }
			const double v[4] = { wm[0], wm[1], wm[2], ( wm[0] + wm[1] + wm[2] ) / 3 };
			for( int c = 0; c < 4; c++ ){ s[c] += v[c];  s2[c] += v[c] * v[c]; }
		}
		tLens += std::chrono::duration<double>( std::chrono::steady_clock::now() - a ).count();
		if( s[3] / M < 0.05 ) continue;		// dark corners
		npx++;
		for( int c = 0; c < 4; c++ ){ const double mu = s[c] / M, var = s2[c] / M - mu * mu;  sumRelVar[c] += var / ( mu * mu );  sumMean[c] += mu; }
	}
	// one plain trace for comparison
	auto a = std::chrono::steady_clock::now();  long nt = 0;  double acc = 0;
	for( int i = 0; i < 200000; i++ ){ V3<double> o, d;  double w;  if( generateRay<double>( L, U( rng ) * L.filmHalfX, U( rng ) * L.filmHalfY, U( rng ), U( rng ), 550.0, o, d, w ) ) acc += w;  nt++; }
	double tTrace = std::chrono::duration<double>( std::chrono::steady_clock::now() - a ).count() / nt;
	printf( "samples %ld blocked %.1f%% lanes kept %.1f%% hero alone %.1f%% (of unblocked)\n", calls, 100.0 * blocked / calls,
		100.0 * laneOk / laneTry, 100.0 * heroAlone / ( calls - blocked ) );
	printf( "per-sample rel. variance (lit pixels %d): R %.3f G %.3f B %.3f grey %.3f; mean R %.3f G %.3f B %.3f\n", npx,
		sumRelVar[0] / npx, sumRelVar[1] / npx, sumRelVar[2] / npx, sumRelVar[3] / npx, sumMean[0]/npx, sumMean[1]/npx, sumMean[2]/npx );
	printf( "time: heroLens %.2f us/sample, generateRay %.3f us (%.0fx)  [%g]\n", tLens / calls * 1e6, tTrace * 1e6, tLens / calls / tTrace, acc );
}
