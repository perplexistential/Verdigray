// *****************************************************************************
//    file: traced_camera.cc
// purpose: The traced camera's host set-up (traced_camera.h): the built-in lens
//          prescriptions, focusing, the exit pupil bounds, the f-number, the
//          exposure normalisation, and the diffraction table.
//
// Focusing and the exit pupil follow pbrt-v4's RealisticCamera (src/pbrt/cameras.cpp:
// ComputeCardinalPoints, ComputeThickLensApproximation, FocusThickLens,
// BoundExitPupil; Apache 2.0, (c) Matt Pharr, Wenzel Jakob, Greg Humphreys).
// *****************************************************************************

#include "traced_camera.h"
#include "file_stamp.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

using namespace optics;
typedef V3<double> D3;

// ---------------------------------------------------------------------------
// The built-in prescriptions. Radii, spacings, n_d and clear apertures are the
// lens files of pbrt-v4-scenes (lenses/*.dat), which take them from Warren J.
// Smith, "Modern Lens Design" (MLD), scaled to the focal length in the name.
// MLD's tables give n_d only, so V_d (the Abbe number, for the dispersion) is:
//   dgauss50: from the patent itself, US 2,673,491 (Tronnier), its table of
//             n_d / V_d per lens, matched to MLD's n_d;
//   wide22, tele250: ASSUMED, MLD's source patents not to hand: each element a
//             common catalogue glass of that n_d, crown (high V) for the positive
//             elements and flint (low V) for the negative ones of each achromat.
// Columns: radius, thickness to the next, n_d, V_d, clear aperture DIAMETER (mm).
// ---------------------------------------------------------------------------
struct BuiltinLens { const char* name; const char* about; const char* table; };
static const BuiltinLens builtins[] = {
	{ "dgauss50", "double Gauss 50 mm f/2 (Tronnier, US 2,673,491; MLD p. 312)",
		"29.475 3.76 1.67 47.1 25.2\n"
		"84.83 0.12 1 0 25.2\n"
		"19.275 4.025 1.67 47.1 23\n"
		"40.77 3.275 1.699 30.1 23\n"
		"12.75 5.705 1 0 18\n"
		"0 4.5 0 0 17.1\n"
		"-14.495 1.18 1.603 38.4 17\n"
		"40.77 6.065 1.658 57.0 20\n"
		"-20.385 0.19 1 0 20\n"
		"437.065 3.22 1.717 48.1 20\n"
		"-39.73 0 1 0 20\n" },
	// V_d assumed: N-BAK2 59.7; N-LAF34 49.6 + a 1.617 flint 36.6; the 1.617
	//  menisci 36.6; N-LAK8 53.8 + N-SF6 25.4
	{ "wide22", "wide angle 22 mm, 38 degree half field (Nakamura; MLD p. 360)",
		"35.98738 1.21638 1.54 59.7 23.716\n"
		"11.69718 9.9957 1 0 17.996\n"
		"13.08714 5.12622 1.772 49.6 12.364\n"
		"-22.63294 1.76924 1.617 36.6 9.812\n"
		"71.05802 0.8184 1 0 9.152\n"
		"0 2.27766 0 0 8.756\n"
		"-9.58584 2.43254 1.617 36.6 8.184\n"
		"-11.28864 0.11506 1 0 9.152\n"
		"-166.7765 3.09606 1.713 53.8 10.648\n"
		"-7.5911 1.32682 1.805 25.4 11.44\n"
		"-16.7662 3.98068 1 0 12.276\n"
		"-7.70286 1.21638 1.617 36.6 13.42\n"
		"-11.97328 0 1 0 17.996\n" },
	// V_d assumed: crown 60 + flint 38 in front; flint 44 + N-SK14 60.6 behind
	{ "tele250", "telephoto 250 mm f/5.6 (Sigler super achromat; MLD p. 175)",
		"54.6275 12.52 1.529 60 47.5\n"
		"-86.365 3.755 1.599 38 44.5\n"
		"271.7625 2.8175 1 0 41.5\n"
		"0 67.4125 0 0 40.5\n"
		"-32.13 3.755 1.613 44 31.5\n"
		"49.5325 12.52 1.603 60.6 33.5\n"
		"-50.945 0 1 0 37\n" },
	// mrt-111: the rectilinear ultra-wide, auto-picked past wide22's 38 degree half
	//  field. Canon US 4,310,222 (Ikemori, 1982), the second embodiment (the
	//  patent's col. 10 table, read off the scan): f 14.2 mm, bf 36.3, f/2.8, 114
	//  degree field; R3 an even asphere (A 0, B 9.556e-6, C 2.591e-9, D -1.015e-11,
	//  E 2.128e-14), the R12/R13 plate the patent's filter. n_d and V_d are the
	//  patent's. Checked: a paraxial trace gives f 14.28, bf 36.30 and the patent's
	//  marginal-ray heights (h nu) to 0.001 at all 25 surfaces. NOT in the patent,
	//  from lentil's lens database (zpelgrims/lentil, "0005"; second-hand): the clear
	//  apertures, and the stop 1.0 mm behind R17 (the patent's D17 is 1.7); its
	//  diameter set here to f/2.8 paraxially. (Lentil drops the asphere and changes
	//  R3 to 40.28; this is the patent's 58.28 with the asphere.)
	{ "wide14", "rectilinear ultra-wide 14.2 mm f/2.8, 114 degree field (Canon, US 4,310,222)",
		"38.794 3.1 1.72 50.2 60\n"
		"24.997 12.41 1 0 46\n"
		"58.28 5.02 1.6031 60.7 44 0 9.556e-6 2.591e-9 -1.015e-11 2.128e-14\n"
		"46.009 0.15 1 0 44\n"
		"33.022 1.7 1.6968 55.5 36\n"
		"17.647 5.39 1 0 30\n"
		"32.787 1.3 1.7725 49.7 28\n"
		"17.218 6.32 1 0 28\n"
		"266.96 1.5 1.6968 55.5 21\n"
		"13.984 12.08 1.60342 38 21\n"
		"-43.016 2.2 1 0 21\n"
		"0 1.8 1.51633 64.1 13\n"
		"0 0.8 1 0 13\n"
		"74.564 7.84 1.51118 51 13\n"
		"-14.201 0.94 1 0 13\n"
		"-12.614 0.9 1.7725 49.7 13\n"
		"-26.958 1.0 1 0 13\n"
		"0 0.7 0 0 12.09\n"
		"129.909 2 1.64769 33.8 15\n"
		"12.278 6.9 1.69895 30.1 15\n"
		"50.377 0.83 1 0 15\n"
		"-80.749 0.8 1.84666 23.9 15\n"
		"28.151 4.4 1.48749 70.1 16\n"
		"-15.466 0.15 1 0 17\n"
		"493.467 2.85 1.7725 49.7 20\n"
		"-33.952 0 1 0 20\n" },
	// mrt-111: a true fisheye (barrel, not rectilinear), only by name: lens fisheye10.
	//  MLD p. 164 (Muller), pbrt-v4-scenes lenses/fisheye.10mm.dat (scaled 100 -> 10
	//  mm, read second-hand: MLD not to hand). V_d assumed, the catalogue glass of
	//  that n_d: N-SK16 60.3, N-SK18 55.4, N-SSK5 50.9 (1.658, the nearest), then
	//  the cemented N-BK7 64.2 + N-SF6 25.4, and N-SF5 32.2
	{ "fisheye10", "fisheye 10 mm f/4, 155.9 degree field (Muller; MLD p. 164)",
		"30.2249 0.8335 1.62 60.3 30.34\n"
		"11.3931 7.4136 1 0 20.68\n"
		"75.2019 1.0654 1.639 55.4 17.8\n"
		"8.3349 11.1549 1 0 13.42\n"
		"9.5882 2.0054 1.654 50.9 9.02\n"
		"43.8677 5.3895 1 0 8.14\n"
		"0 1.4163 0 0 6.08\n"
		"29.4541 2.1934 1.517 64.2 5.96\n"
		"-5.2265 0.9714 1.805 25.4 5.84\n"
		"-14.2884 0.0627 1 0 5.96\n"
		"-22.3726 0.94 1.673 32.2 5.96\n"
		"-15.0404 0 1 0 6.52\n" },
};

static bool parseLens( std::istream& in, LensSystem& L, std::string& err ){
	L.count = 0;
	std::string line;
	while( std::getline( in, line ) ){
		const size_t h = line.find( '#' );
		if( h != std::string::npos ) line.erase( h );
		std::istringstream ls( line );
		double r, t, nd, V, ap;
		if( !( ls >> r ) ) continue;
		if( !( ls >> t >> nd >> V >> ap ) ){ err = "lens: a line needs radius thickness n_d V_d aperture"; return false; }
		if( L.count >= MAX_ELEMENTS ){ err = "lens: more than 32 interfaces"; return false; }
		LensElement& e = L.e[L.count++];
		e.radius = (float)r;  e.thickness = (float)t;  e.nd = (float)nd;  e.abbe = (float)V;  e.apRadius = (float)( 0.5 * ap );
		if( nd == 0.0 && r != 0.0 ){ err = "lens: the stop (n_d 0) must have radius 0"; return false; }
		if( nd == 0.0 ) L.stopIndex = L.count - 1;
		// mrt-111: up to five more columns, an even asphere's A B C D E (mm^-1, mm^-3,
		//  ..., mm^-9: X = R(1 - sqrt(1 - H^2/R^2)) + A H^2 + B H^4 + ... + E H^10),
		//  stored dimensionless (camera_optics.h LensElement)
		double c, Rpow = r;
		for( int m = 0; m < 5; m++ ){
			e.asph[m] = 0.0f;
			if( ls >> c ){
				if( r == 0.0 ){ err = "lens: an asphere needs a base radius (not 0)"; return false; }
				e.asph[m] = (float)( c * Rpow );
			}
			Rpow *= r * r;
		}
		if( ls >> c ){ err = "lens: a line has at most radius thickness n_d V_d aperture A B C D E"; return false; }
	}
	if( L.count < 2 ){ err = "lens: no interfaces"; return false; }
	return true;
}

// lens-space trace from the scene side toward the film (pbrt-v4 TraceLensesFromScene),
//  at n_d; xStop: the ray's height where it crosses the stop; clip false: no clear
//  aperture stops it (mrt-109: the chief ray that sizes the film)
static bool traceFromScene( const LensSystem& L, D3 o, D3 d, D3& oOut, D3& dOut, double* xStop = nullptr,
		bool clip = true ){
	double z = -L.frontZ;
	for( int i = 0; i < L.count; i++ ){
		const LensElement& e = L.e[i];
		const bool stop = e.nd == 0.0f;
		double t;
		D3 n;
		if( stop || e.radius == 0.0f ){
			if( d.z == 0.0 ) return false;
			t = ( z - o.z ) / d.z;
			n = v3<double>( 0, 0, d.z < 0 ? 1 : -1 );
		}
		else if( !intersectElement<double>( e, z, o, d, t, n ) ) return false;
		const D3 p = o + d * t;
		if( clip && p.x * p.x + p.y * p.y > (double)e.apRadius * e.apRadius && !( stop && xStop ) ) return false;
		if( stop && xStop ) *xStop = p.x;
		o = p;
		if( !stop ){
			const double etaI = etaAfter<double>( L, i - 1, 0.0 ), etaT = etaAfter<double>( L, i, 0.0 );
			D3 w;
			if( !refract<double>( normalized( d * -1.0 ), n, etaT / etaI, w ) ) return false;
			d = w;
		}
		z += e.thickness;
	}
	oOut = o;  dOut = d;
	return true;
}

static void setZ( LensSystem& L ){
	L.rearZ = L.e[L.count - 1].thickness;
	double s = 0.0;
	for( int i = 0; i < L.count; i++ ) s += L.e[i].thickness;
	L.frontZ = (float)s;
}

// pbrt-v4 ComputeCardinalPoints / ComputeThickLensApproximation, in lens space:
//  pz, fz [0] the film side's principal plane and focal point, [1] the scene side's
static bool thickLens( const LensSystem& L, double x, double pz[2], double fz[2] ){
	D3 o, d;
	if( !traceFromScene( L, v3<double>( x, 0, -L.frontZ - 1.0 ), v3<double>( 0, 0, 1 ), o, d ) ) return false;
	double tf = -o.x / d.x, tp = ( x - o.x ) / d.x;
	fz[0] = o.z + d.z * tf;  pz[0] = o.z + d.z * tp;
	if( !traceFromFilm<double>( L, v3<double>( x, 0, -L.rearZ + 1.0 ), v3<double>( 0, 0, -1 ), 0.0, o, d ) ) return false;
	tf = -o.x / d.x;  tp = ( x - o.x ) / d.x;
	fz[1] = o.z + d.z * tf;  pz[1] = o.z + d.z * tp;
	return true;
}

// pbrt-v4 FocusThickLens: the rear element's distance from the film that focuses a
//  plane `dist` mm in front of the film
static bool focusThickLens( LensSystem& L, double dist, double x, double& rear ){
	double pz[2], fz[2];
	if( !thickLens( L, x, pz, fz ) ) return false;
	// (pbrt's pz, fz are lens-space z too: it negates camera space's)
	const double Pz0 = pz[0], Fz0 = fz[0], Pz1 = pz[1];
	const double f = Fz0 - Pz0, z = -dist;
	const double c = ( Pz1 - z - Pz0 ) * ( Pz1 - z - 4.0 * f - Pz0 );
	if( c <= 0.0 ) return false;
	const double delta = 0.5 * ( Pz1 - z + Pz0 - sqrt( c ) );
	rear = L.e[L.count - 1].thickness + delta;
	return true;
}

// mrt-113: the best focus. The paraxial focus (focusThickLens) is where the rays near
//  the axis meet; with spherical aberration the outer zones of the pupil meet nearer
//  the lens, and the least-RMS spot (the circle of least confusion the eye calls sharp)
//  sits between. wide14 scaled x43 at f/2.8 had its least-RMS object plane at 9.28
//  scene units when focused paraxially at 10.38. Returns the lens-space z (film at 0)
//  of the least-RMS image plane of the axial point zObj (-inf: at infinity), over a
//  meridional fan through the stop as it is set (L.stopRadius), each ray weighted by
//  its ring's area: the spot of a symmetric bundle is centred on the axis, so its
//  mean square radius at z is sum w (a + b z)^2 / sum w, least at -sum w a b / sum w b^2
static bool leastRmsImage( const LensSystem& L, double zObj, double zPupil, double rPupil, double& zBest ){
	const int N = 4000;
	const double z0 = -L.frontZ - 1.0;
	double sab = 0.0, sbb = 0.0;
	int got = 0;
	for( int i = 0; i < N; i++ ){
		const double h = 1.5 * rPupil * ( i + 0.5 ) / N;	// at the entrance pupil (it is aberrated: slack)
		D3 o, d;
		if( std::isinf( zObj ) ){ o = v3<double>( h, 0, z0 );  d = v3<double>( 0, 0, 1 ); }
		else{ o = v3<double>( 0, 0, zObj );  d = normalized( v3<double>( h, 0, zPupil - zObj ) ); }
		D3 oo, dd;
		double xs = 0.0;
		if( !traceFromScene( L, o, d, oo, dd, &xs ) || fabs( xs ) > L.stopRadius || dd.z <= 0.0 ) continue;
		const double b = dd.x / dd.z, a = oo.x - b * oo.z;
		sab += h * a * b;  sbb += h * b * b;  got++;
	}
	if( got < 16 || !( sbb > 0.0 ) ) return false;
	zBest = -sab / sbb;
	return true;
}

// the entrance pupil: lens-space z where the chief ray (through the stop's centre),
//  entering at a small angle, crosses the axis; and the pupil's magnification of the
//  stop (entrance pupil radius / stop radius), from a paraxial ray parallel to the axis
static bool entrancePupil( const LensSystem& L, double& zPupil, double& mag ){
	if( L.stopIndex < 0 ) return false;
	const double sStop = L.e[L.stopIndex].apRadius;
	// magnification: parallel ray at height h, its height at the stop
	{
		const double h = 1e-3 * sStop;
		D3 o, d;
		double xs = 0.0;
		if( !traceFromScene( L, v3<double>( h, 0, -L.frontZ - 1.0 ), v3<double>( 0, 0, 1 ), o, d, &xs ) || xs == 0.0 ) return false;
		mag = h / xs;
	}
	// chief ray: secant on the entry height h so its height at the stop is 0
	const double th = 0.01, sx = -sin( th ), cz = cos( th );
	const double z0 = -L.frontZ - 1.0;
	auto xAt = [&]( double h, double& xs ){
		D3 o, d;
		// unclipped (mrt-111): the fisheye's first guess misses its small rear group;
		//  the secant only needs the geometry, and a ray that gets through is unchanged
		return traceFromScene( L, v3<double>( h, 0, z0 ), v3<double>( sx, 0, cz ), o, d, &xs, false );
	};
	double h0 = 0.0, h1 = 0.1 * L.e[0].apRadius, x0, x1;
	if( !xAt( h0, x0 ) || !xAt( h1, x1 ) ) return false;
	for( int it = 0; it < 40 && fabs( x1 ) > 1e-12; it++ ){
		if( x1 == x0 ) break;
		const double h2 = h1 - x1 * ( h1 - h0 ) / ( x1 - x0 );
		h0 = h1;  x0 = x1;  h1 = h2;
		if( !xAt( h1, x1 ) ) return false;
	}
	// the entering ray x(t) = h1 + sx t crosses the axis at t = -h1 / sx
	zPupil = z0 + cz * ( -h1 / sx );
	return true;
}

// mrt-109: where the chief ray (through the stop's centre) entering at angle theta
//  from the axis lands on the film (lens-space z = 0), |x| in mm; the clear
//  apertures don't stop it (that is vignetting, not framing)
static bool chiefOnFilm( const LensSystem& L, double theta, double zPupil, double& xFilm ){
	const double sx = sin( theta ), cz = cos( theta );
	const double z0 = -L.frontZ - 1.0;
	auto xAt = [&]( double h, double& xs, D3& o, D3& d ){
		return traceFromScene( L, v3<double>( h, 0, z0 ), v3<double>( sx, 0, cz ), o, d, &xs, false );
	};
	// start from the paraxial guess: aimed at the entrance pupil
	double h0 = -( zPupil - z0 ) * sx / cz, h1 = h0 + 0.01 * L.e[0].apRadius, x0, x1;
	D3 o, d;
	if( !xAt( h0, x0, o, d ) || !xAt( h1, x1, o, d ) ) return false;
	for( int it = 0; it < 60 && fabs( x1 ) > 1e-10; it++ ){
		if( x1 == x0 ) break;
		const double h2 = h1 - x1 * ( h1 - h0 ) / ( x1 - x0 );
		h0 = h1;  x0 = x1;  h1 = h2;
		if( !xAt( h1, x1, o, d ) ) return false;
	}
	if( fabs( x1 ) > 1e-6 * L.e[L.stopIndex].apRadius || d.z <= 0.0 ) return false;
	xFilm = fabs( o.x + d.x * ( -o.z / d.z ) );
	return true;
}

// pbrt-v4 BoundExitPupil, for each film radius bin, on threads.
//  mrt-115: (1) bounded with the stop's circumscribed circle, not its polygon: the
//  bounds are found for film points on +x and turned to each film point's azimuth, but
//  a bladed stop does not turn with it, so polygon-traced bounds missed rays (dof's
//  hexagon: 0.0066% of the rays that get through, up to 1.2% of the box outside).
//  (2) an ellipse about the bounds' centre, axes in the bounds' proportion, scaled to
//  hold every ray that got through and grown as the bounds are: sampleExitPupil draws
//  from it where it is the smaller (a round pupil: pi / 4 of the bounds).
static void boundExitPupil( LensSystem& L ){
	double rearR = L.e[L.count - 1].apRadius;
	const int side = 256, N = side * side;
	const double lo = -1.5 * rearR, hi = 1.5 * rearR;
	const int blades = L.blades;
	L.blades = 0;		// (1): the circle of radius stopRadius holds the polygon at any turn
	auto bin = [&]( int b ){
		const double x0 = L.filmHalfDiag * b / PUPIL_BINS, x1 = L.filmHalfDiag * ( b + 1 ) / PUPIL_BINS;
		double bx0 = 1e30, by0 = 1e30, bx1 = -1e30, by1 = -1e30;
		for( int i = 0; i < N; i++ ){
			const double fx = x0 + ( x1 - x0 ) * ( i + 0.5 ) / N;
			// a jittered grid over the rear element's projected square
			const double u = ( ( i % side ) + 0.5 ) / side, v = ( ( i / side ) + 0.5 ) / side;
			const double px = lo + u * ( hi - lo ), py = lo + v * ( hi - lo );
			if( px >= bx0 && px <= bx1 && py >= by0 && py <= by1 ) continue;
			const D3 pf = v3<double>( fx, 0, 0 ), pr = v3<double>( px, py, -L.rearZ );
			D3 o, d;
			// all wavelengths: the bounds of the d line, F and C lines together
			bool ok = false;
			for( double lam : { 587.6, 486.1, 656.3, 400.0, 700.0 } )
				if( traceFromFilm<double>( L, pf, normalized( pr - pf ), lam, o, d ) ){ ok = true;  break; }
			if( !ok ) continue;
			bx0 = std::min( bx0, px );  by0 = std::min( by0, py );
			bx1 = std::max( bx1, px );  by1 = std::max( by1, py );
		}
		float* p = L.pupil[b];
		L.pupilEll[b][0] = L.pupilEll[b][1] = 0.0f;
		if( bx0 > bx1 ){ p[0] = p[1] = p[2] = p[3] = 0.0f;  return; }
		const double grow = 2.0 * ( hi - lo ) * sqrt( 2.0 ) / side;
		p[0] = (float)( bx0 - grow );  p[1] = (float)( by0 - grow );
		p[2] = (float)( bx1 + grow );  p[3] = (float)( by1 + grow );
		// (2): the same grid again, every point inside the bounds found (all the rays
		//  that got through are) and further from the centre than the scale so far
		//  (relative to the half widths) is traced. From 0.9: points inside that can't
		//  raise it, and if none outside gets through, 0.9 holds them all anyway.
		const double cx = 0.5 * ( bx0 + bx1 ), cy = 0.5 * ( by0 + by1 );
		const double hx = std::max( 0.5 * ( bx1 - bx0 ), 1e-9 ), hy = std::max( 0.5 * ( by1 - by0 ), 1e-9 );
		double s2 = 0.81;
		for( int i = 0; i < N; i++ ){
			const double u = ( ( i % side ) + 0.5 ) / side, v = ( ( i / side ) + 0.5 ) / side;
			const double px = lo + u * ( hi - lo ), py = lo + v * ( hi - lo );
			if( px < bx0 || px > bx1 || py < by0 || py > by1 ) continue;
			const double ex = ( px - cx ) / hx, ey = ( py - cy ) / hy, e2 = ex * ex + ey * ey;
			if( e2 <= s2 ) continue;
			const double fx = x0 + ( x1 - x0 ) * ( i + 0.5 ) / N;
			const D3 pf = v3<double>( fx, 0, 0 ), pr = v3<double>( px, py, -L.rearZ );
			D3 o, d;
			for( double lam : { 587.6, 486.1, 656.3, 400.0, 700.0 } )
				if( traceFromFilm<double>( L, pf, normalized( pr - pf ), lam, o, d ) ){ s2 = e2;  break; }
		}
		const double sc = sqrt( s2 );
		L.pupilEll[b][0] = (float)( sc * hx + grow );  L.pupilEll[b][1] = (float)( sc * hy + grow );
	};
	const int T = std::max( 1, std::min( (int)std::thread::hardware_concurrency(), 16 ) );
	std::vector<std::thread> th;
	for( int t = 0; t < T; t++ )
		th.emplace_back( [&, t]{ for( int b = t; b < PUPIL_BINS; b += T ) bin( b ); } );
	for( auto& t : th ) t.join();
	L.blades = blades;
}

void autoTracedLens( double tanHalfX, double aspect, double apertureUnits, TracedCameraSettings& s ){
	const double tanHalfDiag = tanHalfX * sqrt( 1.0 + 1.0 / ( aspect * aspect ) );
	const double fEq = 0.5 * 43.2666 / tanHalfDiag;		// mm, on 35 mm full frame
	// mrt-111: past wide22's design half field (38 degrees) its corners go dark;
	//  wide14 (rectilinear) covers 57 degrees
	if( tanHalfDiag > tan( 38.0 * M_PI / 180.0 ) ) s.lens = "wide14";
	else s.lens = fEq < 33.0 ? "wide22" : fEq < 112.0 ? "dgauss50" : "tele250";
	s.scaleToF = fEq;
	s.pupilMm = apertureUnits > 0.0 ? 2.0 * apertureUnits * s.mmPerUnit : 0.0;
	if( s.pupilMm <= 0.0 && s.fstop <= 0.0 ) s.fstop = 16.0;
}

void lookForLens( const std::string& lens ){
	if( lens.empty() ) return;
	for( const BuiltinLens& b : builtins ) if( lens == b.name ) return;
	if( !std::ifstream( lens ) ) filestamp::miss( lens, "lens: neither dgauss50, wide22, tele250, wide14, fisheye10 nor a readable file" );
}

bool buildTracedLens( const TracedCameraSettings& s, double focusDist,
		double aspect, int blades, double bladeRot, TracedLens& out, std::string& err ){
	LensSystem& L = out.L;
	L = defaultLensSystem();
	bool found = false;
	for( const BuiltinLens& b : builtins )
		if( s.lens == b.name ){
			std::istringstream in( b.table );
			if( !parseLens( in, L, err ) ) return false;
			found = true;
		}
	if( !found ){
		std::ifstream in( s.lens );
		if( !in ){ err = "lens: '" + s.lens + "' is neither dgauss50, wide22, tele250, wide14, fisheye10 nor a readable file"; return false; }
		if( !parseLens( in, L, err ) ) return false;
	}
	if( L.stopIndex < 0 ){ err = "lens: the prescription has no aperture stop (a line `0 t 0 0 diameter`)"; return false; }
	L.mmPerUnit = (float)s.mmPerUnit;
	L.blades = blades >= 3 ? blades : 0;
	L.bladeRot = (float)bladeRot;
	const double wideOpen = L.e[L.stopIndex].apRadius;
	L.stopRadius = (float)wideOpen;
	if( L.e[L.count - 1].thickness <= 0.0f ) L.e[L.count - 1].thickness = 50.0f;	// a start for focusing
	setZ( L );

	// mrt-109, the auto lens (autoTracedLens): the design scaled to the view's focal
	//  length, and further up if the thin lens's pupil is wider than it opens
	out.scale = 1.0;
	if( s.scaleToF > 0.0 ){
		double pz[2], fz[2], zp, mag;
		// (mrt-111: says which failed; the fisheye's pupil search once did, silently)
		if( !thickLens( L, 1e-3 * wideOpen, pz, fz ) ){ err = "lens: a paraxial ray does not get through";  return false; }
		if( !entrancePupil( L, zp, mag ) ){ err = "lens: no entrance pupil (the chief-ray search does not get through)";  return false; }
		const double f0 = fz[0] - pz[0], openN0 = f0 / ( 2.0 * wideOpen * mag );
		double k = s.scaleToF / f0;
		if( s.pupilMm > 0.0 ) k = std::max( k, s.pupilMm * openN0 / f0 );
		for( int i = 0; i < L.count; i++ ){
			LensElement& e = L.e[i];
			e.radius = (float)( e.radius * k );  e.thickness = (float)( e.thickness * k );
			e.apRadius = (float)( e.apRadius * k );
		}
		out.scale = k;
		setZ( L );
	}
	const double apStop = L.e[L.stopIndex].apRadius;	// wide open, after any scaling
	L.stopRadius = (float)apStop;

	// focal length (pbrt: f = fz[0] - pz[0]), and the film (lens_film, or 35 mm full
	//  frame's 43.27 mm diagonal at the view's aspect)
	double pz[2], fz[2];
	const double xPar = 1e-3 * apStop;
	if( !thickLens( L, xPar, pz, fz ) ){ err = "lens: a paraxial ray does not get through"; return false; }
	out.focalLength = fz[0] - pz[0];
	if( !( out.focalLength > 0.0 ) ){ err = "lens: no positive focal length"; return false; }
	double filmW;
	if( s.filmWidth > 0.0 ) filmW = s.filmWidth;
	else filmW = 43.2666 * aspect / sqrt( 1.0 + aspect * aspect );	// 35 mm full frame's diagonal
	L.filmHalfX = (float)( 0.5 * filmW );
	L.filmHalfY = (float)( 0.5 * filmW / aspect );
	L.filmHalfDiag = (float)sqrt( (double)L.filmHalfX * L.filmHalfX + (double)L.filmHalfY * L.filmHalfY );

	// focus: the distance is from the eye (the entrance pupil), pbrt's from the film;
	//  the pupil moves with the lens, so twice round
	const double focusMm = focusDist > 0.0 ? focusDist * s.mmPerUnit : 1e7;
	for( int pass = 0; pass < 3; pass++ ){
		double zp, mag;
		if( !entrancePupil( L, zp, mag ) ){ err = "lens: no chief ray through the stop"; return false; }
		double rear;
		if( !focusThickLens( L, focusMm - zp, xPar, rear ) || rear <= 0.0 ){
			err = "lens: cannot focus at " + std::to_string( focusMm ) + " mm (too close for this lens)";
			return false;
		}
		L.e[L.count - 1].thickness = (float)rear;
		setZ( L );
	}
	double zp, mag;
	if( !entrancePupil( L, zp, mag ) ){ err = "lens: no chief ray through the stop"; return false; }

	// the f-number: entrance pupil diameter = f / N (before the best focus, which
	//  depends on how far the stop is open)
	const double openN = out.focalLength / ( 2.0 * apStop * mag );
	if( s.pupilMm > 0.0 ){
		// mrt-109: the thin lens's pupil, kept exactly (the scale made it fit wide open;
		//  float rounding of the scaled prescription aside)
		const double N = out.focalLength / s.pupilMm;
		if( N > openN * 1.000001 ) L.stopRadius = (float)( out.focalLength / ( 2.0 * N * mag ) );
	}
	else if( s.fstop > 0.0 ){
		if( s.fstop < openN )
			std::cerr << "lens_fstop " << s.fstop << ": this lens opens to f/" << openN << " only" << std::endl;
		else L.stopRadius = (float)( out.focalLength / ( 2.0 * s.fstop * mag ) );
	}
	out.pupilDiameter = 2.0 * L.stopRadius * mag;
	out.fNumber = out.focalLength / out.pupilDiameter;

	// mrt-113: from the paraxial focus to the best focus (leastRmsImage): the film moves
	//  to the least-RMS image plane of the axial point at the focus distance, as a camera
	//  focusing on the image would; the pupil moves with the lens, so three times round
	{
		const double rear0 = L.e[L.count - 1].thickness;
		for( int pass = 0; pass < 3; pass++ ){
			double zb;
			const double zObj = focusDist > 0.0 ? zp - focusMm : -INFINITY;
			if( !leastRmsImage( L, zObj, zp, 0.5 * out.pupilDiameter, zb ) ) break;	// keep the paraxial focus
			const double rear = L.e[L.count - 1].thickness + zb;
			if( !( rear > 0.0 ) ) break;
			L.e[L.count - 1].thickness = (float)rear;
			setZ( L );
			if( !entrancePupil( L, zp, mag ) ){ err = "lens: no chief ray through the stop"; return false; }
		}
		out.focusShift = L.e[L.count - 1].thickness - rear0;
	}
	L.pupilZ = (float)zp;

	// mrt-109 (t-4258e5): no lens_film, the film's width is where the chief ray at the
	//  view's horizontal half-angle lands, so the frame is the view's
	if( s.filmWidth <= 0.0 && s.fitTanX > 0.0 ){
		double xf;
		if( !chiefOnFilm( L, atan( s.fitTanX ), zp, xf ) || !( xf > 0.0 ) ){
			err = "lens: no chief ray reaches the film at the view's field of " +
				std::to_string( 2.0 * atan( s.fitTanX ) * 180.0 / M_PI ) + " degrees";
			return false;
		}
		L.filmHalfX = (float)xf;
		L.filmHalfY = (float)( xf / aspect );
		L.filmHalfDiag = (float)sqrt( (double)L.filmHalfX * L.filmHalfX + (double)L.filmHalfY * L.filmHalfY );
	}
	// the field the film takes in, measured the same way (the chief ray at its edge)
	{
		double lo = 0.0, hi = 0.5 * M_PI * 0.999, xf;
		for( int it = 0; it < 60; it++ ){
			const double mid = 0.5 * ( lo + hi );
			if( chiefOnFilm( L, mid, zp, xf ) && xf < L.filmHalfX ) lo = mid;
			else hi = mid;
		}
		out.fovX = 2.0 * lo * 180.0 / M_PI;
	}

	boundExitPupil( L );

	// exposure: the film centre's mean weight comes to 1 (a pinhole's brightness)
	{
		L.weightNorm = 1.0f;
		const int side = 256;
		double sum = 0.0;
		for( int j = 0; j < side; j++ )
			for( int i = 0; i < side; i++ ){
				D3 o, d;
				double w;
				if( generateRay<double>( L, 0.0, 0.0, ( i + 0.5 ) / side, ( j + 0.5 ) / side, 587.6, o, d, w ) ) sum += w;
			}
		if( !( sum > 0.0 ) ){ err = "lens: no light reaches the film centre"; return false; }
		L.weightNorm = (float)( side * side / sum );
	}
	return true;
}

bool lampLensSetup( const LensSystem& L, double pixelMm2, double& radius, double& gain, double& dens, double& least ){
	const int rings = 24, side = 48;
	double r2 = 0.0;
	for( int b = 0; b <= rings; b++ )
		for( int i = 0; i < side * side; i++ )
			for( double lam : { 587.6, 400.0, 700.0 } ){
				D3 o, d;
				double w;
				if( !generateRay<double>( L, (double)L.filmHalfDiag * b / rings, 0.0, ( i % side + 0.5 ) / side, ( i / side + 0.5 ) / side, lam, o, d, w ) ) continue;
				if( !( d.z < -LAMP_LEAST ) ){ least = std::max( least, LAMP_LEAST );  continue; }		// (mrt-211)
				const D3 q = o + d * ( ( L.pupilZ - o.z ) / d.z );
				r2 = std::max( r2, q.x * q.x + q.y * q.y );
			}
	if( !( r2 > 0.0 ) ) return false;
	// a little over the grid's largest; a ray outside it stays the camera's (lamp.h seenFrom)
	radius = sqrt( r2 ) * ( 1.0 + 1.0 / side );
	double area;
	sampleExitPupil<double>( L, 0.0, 0.0, 0.5, 0.5, area );
	const double disc = M_PI * radius * radius / pixelMm2;
	gain = L.weightNorm * disc;
	dens = disc * L.rearZ * L.rearZ / area;		// 1 / ( area x rayJacobianExact )
	return true;
}

// ---------------------------------------------------------------------------
// The diffraction table. The far-field (Fraunhofer) pattern of an aperture A is
// |F{A}|^2 at spatial frequency (fx, fy) = angle / lambda (Goodman, Introduction to
// Fourier Optics, 3rd ed., section 4.3). With the aperture's diameter D spread over
// n / PAD cells of an n x n grid, cell k of the transform is the angle k lambda /
// (D PAD): PAD cells per lambda / D, whatever the wavelength, so one table serves
// every wavelength (the camera scales the draw by lambda / D).
// ---------------------------------------------------------------------------
static void fft1( std::complex<double>* a, int n, int stride ){
	for( int i = 1, j = 0; i < n; i++ ){
		int bit = n >> 1;
		for( ; j & bit; bit >>= 1 ) j ^= bit;
		j ^= bit;
		if( i < j ) std::swap( a[i * stride], a[j * stride] );
	}
	for( int len = 2; len <= n; len <<= 1 ){
		const double ang = -2.0 * M_PI / len;
		const std::complex<double> wl( cos( ang ), sin( ang ) );
		for( int i = 0; i < n; i += len ){
			std::complex<double> w( 1.0, 0.0 );
			for( int k = 0; k < len / 2; k++ ){
				const std::complex<double> u = a[( i + k ) * stride], v = a[( i + k + len / 2 ) * stride] * w;
				a[( i + k ) * stride] = u + v;
				a[( i + k + len / 2 ) * stride] = u - v;
				w *= wl;
			}
		}
	}
}

void buildPsfTable( int blades, double bladeRot, PsfTable& t ){
	// mrt-85: 2048 cells at 2 per lambda / D (the Nyquist rate of |FT|^2, whose band is
	//  twice the aperture's), so the table reaches +-512 lambda / D: the stars' streaks
	//  fall off as 1 / r^2 and are still there far out from a bright lamp
	const int n = 2048, PAD = 2, SS = 4;
	const double R = 0.5 * n / PAD;				// the aperture's radius in cells
	LensSystem shape = defaultLensSystem();						// insideStop's polygon test
	shape.stopRadius = (float)R;
	shape.blades = blades >= 3 ? blades : 0;
	shape.bladeRot = (float)bladeRot;
	std::vector<std::complex<double>> a( (size_t)n * n );
	for( int y = 0; y < n; y++ )
		for( int x = 0; x < n; x++ ){
			const double cx = x - 0.5 * n, cy = y - 0.5 * n;
			if( cx * cx + cy * cy > ( R + 2 ) * ( R + 2 ) ) continue;
			int in = 0;
			for( int j = 0; j < SS; j++ )
				for( int i = 0; i < SS; i++ )
					in += insideStop<double>( shape, cx + ( i + 0.5 ) / SS - 0.5, cy + ( j + 0.5 ) / SS - 0.5 );
			// x (-1)^(x+y) centres the transform at n / 2
			a[(size_t)y * n + x] = (double)in / ( SS * SS ) * ( ( x + y ) & 1 ? -1.0 : 1.0 );
		}
	{
		const int T = std::max( 1, std::min( (int)std::thread::hardware_concurrency(), 16 ) );
		auto pass = [&]( bool rows ){
			std::vector<std::thread> th;
			for( int k = 0; k < T; k++ )
				th.emplace_back( [&, k]{
					for( int i = k; i < n; i += T )
						rows ? fft1( &a[(size_t)i * n], n, 1 ) : fft1( &a[i], n, n );
				} );
			for( auto& x : th ) x.join();
		};
		pass( true );
		pass( false );
	}
	t.n = n;
	t.perUnit = (float)PAD;
	t.rowCdf.assign( n + 1, 0.0f );
	t.colCdf.assign( (size_t)n * ( n + 1 ), 0.0f );
	std::vector<double> rowSum( n, 0.0 );
	for( int y = 0; y < n; y++ ){
		double s = 0.0;
		float* c = &t.colCdf[(size_t)y * ( n + 1 )];
		std::vector<double> acc( n + 1, 0.0 );
		for( int x = 0; x < n; x++ ){
			s += std::norm( a[(size_t)y * n + x] );
			acc[x + 1] = s;
		}
		rowSum[y] = s;
		for( int x = 0; x <= n; x++ ) c[x] = s > 0.0 ? (float)( acc[x] / s ) : (float)x / n;
		c[n] = 1.0f;
	}
	double total = 0.0;
	std::vector<double> racc( n + 1, 0.0 );
	for( int y = 0; y < n; y++ ){ total += rowSum[y];  racc[y + 1] = total; }
	for( int y = 0; y <= n; y++ ) t.rowCdf[y] = (float)( racc[y] / total );
	t.rowCdf[n] = 1.0f;
}

// from the same float differences samplePsf draws with, so the averages are of that draw
void buildPsfSums( const PsfTable& t, std::vector<double>& sums ){
	const size_t n = t.n, m = n + 1;
	sums.assign( m * m, 0.0 );
	for( size_t y = 0; y < n; y++ ){
		const double row = (double)t.rowCdf[y + 1] - (double)t.rowCdf[y];
		const float* c = &t.colCdf[y * m];
		for( size_t x = 0; x <= n; x++ ) sums[( y + 1 ) * m + x] = sums[y * m + x] + row * ( (double)c[x] - (double)c[0] );
	}
}

// ---------------------------------------------------------------------------
// mrt-92: the glare table. The eye's PSF (Vos 1984; Spencer, Shirley, Zimmerman and
// Greenberg, "Physically-Based Glare Effects for Digital Images", SIGGRAPH 1995),
// photopic, per steradian with theta in degrees:
//   PSF = 0.384 f0 + 0.478 f1 + 0.138 f2,  f0 = 2.61e6 exp(-(theta/0.02)^2),
//   f1 = 20.91 / (theta + 0.02)^3,  f2 = 72.37 / (theta + 0.02)^2
// f0 is the core (0.02 degrees: under a pixel), f1 + f2 the wings. Each bin's mass is
// the wings integrated over its solid angle (2 pi sin theta dtheta, Simpson), the CDF
// their running sum, and the density the bin's share over its solid angle
// (4 pi (h1 - h0)), constant across the bin as glareScatter draws it.
// ---------------------------------------------------------------------------
void buildGlareTable( GlareTable& t ){
	const int n = 1024, SIMP = 16;
	const double deg = M_PI / 180.0, a = 0.02 * deg, thMax = 90.0 * deg;
	const double ds = log1p( thMax / a ) / n;
	auto wings = []( double thRad ){
		const double th = thRad * 180.0 / M_PI + 0.02;
		return 0.478 * 20.91 / ( th * th * th ) + 0.138 * 72.37 / ( th * th );
	};
	auto edge = [&]( int i ){ return i == n ? thMax : a * expm1( i * ds ); };
	std::vector<double> mass( n );
	double total = 0.0;
	for( int i = 0; i < n; i++ ){
		const double t0 = edge( i ), t1 = edge( i + 1 ), hstep = ( t1 - t0 ) / SIMP;
		double m = 0.0;
		for( int k = 0; k <= SIMP; k++ ){
			const double th = t0 + k * hstep;
			const double f = wings( th ) * 2.0 * M_PI * sin( th );
			m += f * ( k == 0 || k == SIMP ? 1.0 : ( k & 1 ) ? 4.0 : 2.0 );
		}
		mass[i] = m * hstep / 3.0;
		total += mass[i];
	}
	// the core's mass, for the wings' share of the whole PSF
	double core = 0.0;
	{
		const int N = 4096;
		const double t1 = 0.2 * deg, hstep = t1 / N;
		for( int k = 0; k <= N; k++ ){
			const double th = k * hstep, x = th / deg / 0.02;
			const double f = 2.61e6 * exp( -x * x ) * 2.0 * M_PI * sin( th );
			core += f * ( k == 0 || k == N ? 1.0 : ( k & 1 ) ? 4.0 : 2.0 );
		}
		core *= 0.384 * hstep / 3.0;
	}
	t.n = n;   t.a = (float)a;   t.ds = (float)ds;
	t.cdf.assign( n + 1, 0.0f );   t.h.assign( n + 1, 0.0f );   t.dens.assign( n, 0.0f );
	double acc = 0.0;
	for( int i = 0; i <= n; i++ ){
		const double s = sin( 0.5 * edge( i ) );
		t.h[i] = (float)( s * s );
		t.cdf[i] = (float)( acc / total );
		if( i < n ){
			const double s1 = sin( 0.5 * edge( i + 1 ) );
			t.dens[i] = (float)( mass[i] / total / ( 4.0 * M_PI * ( s1 * s1 - s * s ) ) );
			acc += mass[i];
		}
	}
	t.cdf[n] = 1.0f;
	t.wingMass = total / ( total + core );
}

void AimMap::start( void ){
	sum.clear();  own.clear();  rays = 0;
	cnt.assign( optics::aimLevelStart( optics::AIM_LEVELS + 1 ), 0.0 );
	sq = sqOwn = cnt;
}
void AimMap::add( const optics::AimHit* h, size_t n ){
	for( size_t k = 0; k < n; k++ ){
		if( h[k].cell < 0 || !std::isfinite( h[k].light ) || !std::isfinite( h[k].own ) ) continue;
		const size_t i = optics::aimLevelStart( optics::AIM_LEVELS ) + h[k].cell;
		cnt[i] += 1.0;  sq[i] += (double)h[k].light * h[k].light;  sqOwn[i] += (double)h[k].own * h[k].own;
		rays++;
	}
}
// S^2 of a cell, level by level from the top: the mean over the rays in the 3 x 3 cells about it and
//  AIM_PRIOR more that brought what the cell above it brings on average (a posterior mean). So a cell
//  few rays reached takes its surroundings' light, and one with many its own. A lacquer shows the lamp
//  in one sample of 25: a cell whose rays all missed it does not count as dark beside cells that found it
void AimMap::build( void ){
	const int L = optics::AIM_LEVELS, N = 1 << L, AIM_PRIOR = 8;
	auto up = [&]( auto& a ){
		for( int l = L - 1; l >= 0; l-- )
			for( int y = 0; y < 1 << l; y++ )
				for( int x = 0; x < 1 << l; x++ ){
					const size_t c = optics::aimLevelStart( l + 1 ) + ( (size_t)( 2 * y ) << ( l + 1 ) ) + 2 * x, d = (size_t)2 << l;
					a[optics::aimLevelStart( l ) + ( y << l ) + x] = a[c] + a[c + 1] + a[c + d] + a[c + d + 1];
				}
	};
	up( cnt );  up( sq );
	sum.assign( cnt.size(), 0.0f );
	own.assign( (size_t)N * N, 0.0f );
	std::vector<double> s2( 1, 0.0 ), above;		// one level's S^2
	for( int l = 0; l <= L; l++ ){
		const int n = 1 << l;
		above.swap( s2 );
		s2.assign( (size_t)n * n, 0.0 );
		for( int y = 0; y < n; y++ )
			for( int x = 0; x < n; x++ ){
				double c = 0.0, s = 0.0;
				for( int j = std::max( 0, y - 1 ); j <= std::min( n - 1, y + 1 ); j++ )
					for( int i = std::max( 0, x - 1 ); i <= std::min( n - 1, x + 1 ); i++ ){
						const size_t at = optics::aimLevelStart( l ) + ( j << l ) + i;
						c += cnt[at];  s += sq[at];
					}
				const size_t up1 = l > 0 ? ( (size_t)( y >> 1 ) << ( l - 1 ) ) + ( x >> 1 ) : 0;
				const double prior = l > 0 ? AIM_PRIOR : 0.0, all = std::max( c + prior, 1.0 );
				s2[( (size_t)y << l ) + x] = ( s + prior * above[up1] ) / all;
			}
	}
	for( size_t i = 0; i < s2.size(); i++ ) sum[optics::aimLevelStart( L ) + i] = (float)sqrt( s2[i] );
	// what a pixel's own rays bring: the darkest of the four 2 x 2 blocks its cell is in. One of them
	//  lies on the cell's side of an edge: a dark pixel beside a mirrored lamp must not count as
	//  bright, or it would send few rays far, each with a large weight
	for( int y = 0; y < N; y++ )
		for( int x = 0; x < N; x++ ){
			double least = -1.0;
			for( int b = 0; b < 4; b++ ){
				double c = 0.0, o = 0.0;
				for( int k = 0; k < 4; k++ ){
					const int i = x - ( b & 1 ) + ( k & 1 ), j = y - ( b >> 1 ) + ( k >> 1 );
					if( i < 0 || j < 0 || i >= N || j >= N ) continue;
					const size_t at = optics::aimLevelStart( L ) + ( (size_t)j << L ) + i;
					c += cnt[at];  o += sqOwn[at];
				}
				if( c > 0.0 && ( least < 0.0 || o / c < least ) ) least = o / c;
			}
			own[( (size_t)y << L ) + x] = (float)sqrt( std::max( least, 0.0 ) );
		}
	up( sum );
	cnt.clear();  sq.clear();  sqOwn.clear();
	cnt.shrink_to_fit();  sq.shrink_to_fit();  sqOwn.shrink_to_fit();
}
