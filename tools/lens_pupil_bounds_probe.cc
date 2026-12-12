// mrt-115 probe. Build: g++ -O3 -std=gnu++17 -Isrc -Isrc/libgm tools/lens_pupil_bounds_probe.cc -o /tmp/x -lpthread
//  args: tanHalfX aspect aperture focus [blades rotDeg]  (dof: 0.333333 1.333 0.22 18.604 6 15; daves_eye: 0.888889 1.777778 0.11 10.3752)
#include "../src/traced_camera.cc"
#include <cstdio>
#include <random>
using namespace optics;
int main( int argc, char** argv ){
	const double tanX = atof( argv[1] ), aspect = atof( argv[2] ), ap = atof( argv[3] ), focus = atof( argv[4] );
	const int blades = atoi( argv[5] );  const double rot = atof( argv[6] ) * M_PI / 180;
	TracedCameraSettings ts;  ts.fitTanX = tanX;  autoTracedLens( tanX, aspect, ap, ts );
	TracedLens T;  std::string err;
	if( !buildTracedLens( ts, focus, aspect, blades, rot, T, err ) ){ printf( "ERR %s\n", err.c_str() ); return 1; }
	const LensSystem& L = T.L;
	const double R = L.e[L.count-1].apRadius;
	std::mt19937_64 rng( 3 );  std::uniform_real_distribution<double> U( 0, 1 );
	long outside = 0, pass = 0;  double worst = 0;
	// conservativeness at random azimuths, film points inside the frame
	for( int i = 0; i < 4000000; i++ ){
		const double fx = ( 2*U(rng)-1 ) * L.filmHalfX, fy = ( 2*U(rng)-1 ) * L.filmHalfY;
		const double px = ( 2*U(rng)-1 ) * 1.5 * R, py = ( 2*U(rng)-1 ) * 1.5 * R, lam = 380 + 340 * U(rng);
		V3<double> o, d;
		if( !traceFromFilm<double>( L, v3<double>( fx, fy, 0 ), normalized( v3<double>( px, py, -(double)L.rearZ ) - v3<double>( fx, fy, 0 ) ), lam, o, d ) ) continue;
		pass++;
		if( pupilArea<double>( L, fx, fy, px, py ) > 0 ) continue;
		outside++;
		// how far outside, in units of the bin box's size
		const double r = sqrt( fx*fx + fy*fy );  int b = std::min( PUPIL_BINS-1, (int)( r / L.filmHalfDiag * PUPIL_BINS ) );
		const float* q = L.pupil[b];
		const double s = r ? fy / r : 0, c = r ? fx / r : 1, lx = c*px + s*py, ly = -s*px + c*py;
		const double ex = std::max( { q[0] - lx, lx - q[2], 0.0 } ) / ( q[2]-q[0] ), ey = std::max( { q[1] - ly, ly - q[3], 0.0 } ) / ( q[3]-q[1] );
		worst = std::max( worst, std::max( ex, ey ) );
	}
	printf( "%s blades %d: passing rays %ld, outside the bounds %ld (%.3g%%), worst %.3f of the box\n", ts.lens.c_str(), blades, pass, outside, 100.0*outside/pass, worst );
	// per bin: pass fraction inside its box (film point on +x), and the ellipse scale
	for( int b = 0; b < PUPIL_BINS; b += 8 ){
		const float* q = L.pupil[b];
		const double fx = L.filmHalfDiag * ( b + 0.5 ) / PUPIL_BINS;
		const double cx = 0.5*(q[0]+q[2]), cy = 0.5*(q[1]+q[3]), hx = 0.5*(q[2]-q[0]), hy = 0.5*(q[3]-q[1]);
		int n = 0, ok = 0;  double smax = 0;
		for( int i = 0; i < 40000; i++ ){
			const double u = U(rng), v = U(rng), px = q[0] + u*(q[2]-q[0]), py = q[1] + v*(q[3]-q[1]);
			V3<double> o, d;  n++;
			if( !traceFromFilm<double>( L, v3<double>( fx, 0, 0 ), normalized( v3<double>( px, py, -(double)L.rearZ ) - v3<double>( fx, 0, 0 ) ), 550.0, o, d ) ) continue;
			ok++;  smax = std::max( smax, sqrt( pow( (px-cx)/hx, 2 ) + pow( (py-cy)/hy, 2 ) ) );
		}
		printf( "bin %2d: pass %.3f  ellipse scale %.3f (ellipse/box area %.3f)\n", b, (double)ok/n, smax, M_PI*smax*smax/4 );
	}
}
