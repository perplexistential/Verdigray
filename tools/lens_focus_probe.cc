// mrt-113: where does the traced lens really focus? Builds the lens as mray does
// (autoTracedLens + buildTracedLens), traces a 256 x 256 exit-pupil grid from one film
// point into the scene (generateRay, as the camera does), and finds the depth along
// the view axis (scene units from the eye) where the bundle's RMS spread is least.
// With the best focus (buildTracedLens's leastRmsImage) that depth is the
// focus_distance; with the paraxial focus alone, wide14 x43 at f/2.8 sat 1.1 units near.
//   g++ -O2 -std=gnu++17 -Isrc tools/lens_focus_probe.cc -o /tmp/lfp -lpthread
//   /tmp/lfp tanHalfX aspect aperture focus [filmX]
//     tanHalfX = vwidth / (2 focal); filmX: film point as a fraction of the half width
//   env FRAC=f  only rays through the inner f of the entrance pupil (0.1: paraxial)
//   env LAM=nm  wavelength (default 587.6)
// Dave's eye: /tmp/lfp 0.888889 1.777778 0.11 10.3752; depth_of_field: 0.333333 1.333 0.22 18.604
#include "../src/traced_camera.cc"
#include <cstdio>
#include <cstdlib>
int main( int argc, char** argv ){
	if( argc < 5 ){ fprintf( stderr, "usage: %s tanHalfX aspect aperture focus [filmX]\n", argv[0] ); return 2; }
	const double tanX = atof( argv[1] ), aspect = atof( argv[2] ), ap = atof( argv[3] ), focus = atof( argv[4] );
	const double fx = argc > 5 ? atof( argv[5] ) : 0.0;
	const double frac = getenv( "FRAC" ) ? atof( getenv( "FRAC" ) ) : 2.0;
	const double lam = getenv( "LAM" ) ? atof( getenv( "LAM" ) ) : 587.6;
	TracedCameraSettings ts;
	ts.fitTanX = tanX;
	autoTracedLens( tanX, aspect, ap, ts );
	TracedLens T;
	std::string err;
	if( !buildTracedLens( ts, focus, aspect, 0, 0, T, err ) ){ printf( "ERR %s\n", err.c_str() ); return 1; }
	const LensSystem& L = T.L;
	printf( "lens %s x%g f %g mm f/%g pupil %g mm, best focus moved the film %g mm\n", ts.lens.c_str(), T.scale,
		T.focalLength, T.fNumber, T.pupilDiameter, T.focusShift );
	const double s = 1.0 / L.mmPerUnit;
	std::vector<D3> O, Dd;
	const int n = 256;
	for( int j = 0; j < n; j++ )
		for( int i = 0; i < n; i++ ){
			D3 o, d;
			double w;
			if( !generateRay<double>( L, fx * L.filmHalfX, 0.0, ( i + 0.5 ) / n, ( j + 0.5 ) / n, lam, o, d, w ) ) continue;
			o.z -= L.pupilZ;		// the eye at 0, forward -z
			const double t = -o.z / d.z, px = o.x + d.x * t, py = o.y + d.y * t;
			if( px * px + py * py > frac * frac * 0.25 * T.pupilDiameter * T.pupilDiameter ) continue;
			O.push_back( o * s );  Dd.push_back( d );
		}
	auto rmsAt = [&]( double depth, double& cx ){
		double sx = 0, sy = 0, sxx = 0, syy = 0;
		for( size_t k = 0; k < O.size(); k++ ){
			const double t = ( -depth - O[k].z ) / Dd[k].z, x = O[k].x + Dd[k].x * t, y = O[k].y + Dd[k].y * t;
			sx += x;  sy += y;  sxx += x * x;  syy += y * y;
		}
		const double m = (double)O.size();
		sx /= m;  sy /= m;  cx = sx;
		return sqrt( sxx / m - sx * sx + syy / m - sy * sy );
	};
	double best = 1e30, bestZ = 0, cx;
	for( double z = 0.1 * focus; z < 6.0 * focus; z *= 1.0001 ){
		const double r = rmsAt( z, cx );
		if( r < best ){ best = r;  bestZ = z; }
	}
	const double rF = rmsAt( focus, cx );
	printf( "rays %zu; least RMS at depth %.4f (rms %.5f units); at the focus %.4f rms %.5f\n", O.size(), bestZ, best, focus, rF );
	return 0;
}
