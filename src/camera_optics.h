// *****************************************************************************
//    file: camera_optics.h
// purpose: The traced camera (mrt-76), the part both the CPU (doubles, mray.cc)
//          and the GPU (floats, gpu/programs.cu) run, so there is one copy:
//
//   - a ray from a film point traced through a real lens prescription, element
//     by element: Kolb, Mitchell and Hanrahan, "A Realistic Camera Model for
//     Computer Graphics" (SIGGRAPH 1995), as pbrt-v4 implements it
//     (src/pbrt/cameras.cpp, RealisticCamera: TraceLensesFromFilm,
//     IntersectSphericalElement, SampleExitPupil; Apache 2.0, (c) Pharr, Jakob
//     and Humphreys). Each glass's index is taken at the ray's own wavelength
//     (Cauchy through n_d and the Abbe number V_d, as spectrum.h cauchyIOR), so
//     colour fringes, longitudinal and lateral, come out of the refraction;
//     the aperture stop can be a polygon (`aperture_blades`);
//   - a point drawn from the aperture's diffraction pattern (a 2D table, built by
//     camera_optics.cc from the Fraunhofer PSF): the camera ray's bend.
//
// Lens space (pbrt's): the film at z = 0, the lens toward -z, the scene beyond.
// Units: millimetres. Host-only set-up (parsing, focusing, the exit pupil bounds,
// the PSF) is in camera_optics.cc.
// *****************************************************************************

#ifndef CAMERA_OPTICS_H
#define CAMERA_OPTICS_H

#if defined( __CUDACC__ )
#  define OPT_HD __host__ __device__ __forceinline__
#else
#  define OPT_HD inline
#  include <cmath>
#endif
#include "gpu/shared/lamp.h"		// share()

namespace optics {

enum { MAX_ELEMENTS = 32, PUPIL_BINS = 64 };

OPT_HD float  osqrt( float x ){ return sqrtf( x ); }
OPT_HD double osqrt( double x ){ return sqrt( x ); }
OPT_HD float  ofabs( float x ){ return fabsf( x ); }
OPT_HD double ofabs( double x ){ return fabs( x ); }
OPT_HD float  oatan2( float y, float x ){ return atan2f( y, x ); }
OPT_HD double oatan2( double y, double x ){ return atan2( y, x ); }
OPT_HD float  ocos( float x ){ return cosf( x ); }
OPT_HD double ocos( double x ){ return cos( x ); }
OPT_HD float  osin( float x ){ return sinf( x ); }
OPT_HD double osin( double x ){ return sin( x ); }
OPT_HD float  oasin( float x ){ return asinf( x ); }
OPT_HD double oasin( double x ){ return asin( x ); }
OPT_HD float  olog1p( float x ){ return log1pf( x ); }
OPT_HD double olog1p( double x ){ return log1p( x ); }
OPT_HD float  ofloor( float x ){ return floorf( x ); }
OPT_HD double ofloor( double x ){ return floor( x ); }

template<class T> struct V3 { T x, y, z; };
template<class T> OPT_HD V3<T> v3( T x, T y, T z ){ V3<T> r; r.x = x; r.y = y; r.z = z; return r; }
template<class T> OPT_HD V3<T> operator+( V3<T> a, V3<T> b ){ return v3<T>( a.x + b.x, a.y + b.y, a.z + b.z ); }
template<class T> OPT_HD V3<T> operator-( V3<T> a, V3<T> b ){ return v3<T>( a.x - b.x, a.y - b.y, a.z - b.z ); }
template<class T> OPT_HD V3<T> operator*( V3<T> a, T s ){ return v3<T>( a.x * s, a.y * s, a.z * s ); }
template<class T> OPT_HD T dot( V3<T> a, V3<T> b ){ return a.x * b.x + a.y * b.y + a.z * b.z; }
template<class T> OPT_HD V3<T> normalized( V3<T> a ){
	const T l = osqrt( dot( a, a ) );
	return l > T( 0 ) ? a * ( T( 1 ) / l ) : a;
}

// One interface of the prescription, front (scene side) first, as a pbrt lens file
//  lists them: radius of curvature (0: flat; the stop is flat), the axial distance to
//  the next interface toward the film, the glass behind it toward the film (n_d, V_d;
//  n_d 1: air, 0: this is the aperture stop) and the clear aperture's radius.
//  mrt-111: asph, an even asphere (all 0: spherical). Dimensionless, so scaling
//  the lens leaves them alone: the sag toward the film at height h is
//    radius (1 - sqrt(1 - u)) + radius sum_m asph[m-1] u^m,  u = h^2 / radius^2, m = 1..5,
//  i.e. the patents' X = R(1 - sqrt(1 - H^2/R^2)) + A H^2 + B H^4 + ... + E H^10 with
//  asph = A R, B R^3, C R^5, D R^7, E R^9 (traced_camera.cc parseLens converts).
struct LensElement {
	float radius, thickness, nd, abbe, apRadius;
	float asph[5];
};

// The whole traced camera, a plain struct (copied by value into the GPU's launch
//  parameters, which is __constant__: so no default member initializers here;
//  defaultLensSystem() below is the empty lens). Built by traced_camera.cc.
struct LensSystem {
	int   count;					// interfaces
	LensElement e[MAX_ELEMENTS];
	int   stopIndex;
	float stopRadius;				// the stop's (circum)radius in use: the f-number
	int   blades;					// >= 3: the stop is a regular polygon
	float bladeRot;					// radians
	float filmHalfDiag;				// mm
	float filmHalfX, filmHalfY;	// mm
	float pupil[PUPIL_BINS][4];			// exit pupil bounds on the rear element's plane, per film radius
	float pupilEll[PUPIL_BINS][2];		// mrt-115: semi-axes of an ellipse about the bounds' centre that holds the
										//  pupil too (0: none); drawn from when it is smaller than the bounds
	float rearZ;					// film to rear element (mm): e[count-1].thickness
	float frontZ;					// film to front element: the sum of thicknesses
	float pupilZ;					// lens-space z of the entrance pupil (the scene's eye)
	float weightNorm;				// 1 / the film centre's mean weight: the centre is as bright as a pinhole's
	float mmPerUnit;				// lens_units: millimetres per scene unit
};
// all zero but the stop (none), the weight's normalisation (1) and lens_units (1000)
inline LensSystem defaultLensSystem(){
	LensSystem L = LensSystem();		// value-initialised: zeros
	L.stopIndex = -1;  L.weightNorm = 1;  L.mmPerUnit = 1000;
	return L;
}

// spectrum.h cauchyIOR: n(lambda) through n_d with n_F - n_C = (n_d - 1) / V
template<class T> OPT_HD T cauchy( T nd, T V, T lambdaNm ){
	if( V <= T( 0 ) || lambdaNm <= T( 0 ) ) return nd;
	const T LD = T( 0.5875618 ), LF = T( 0.4861327 ), LC = T( 0.6562725 );
	const T l = lambdaNm * T( 1e-3 );
	const T B = ( nd - T( 1 ) ) / ( V * ( T( 1 ) / ( LF * LF ) - T( 1 ) / ( LC * LC ) ) );
	const T A = nd - B / ( LD * LD );
	return A + B / ( l * l );
}
// the medium after interface i toward the film (1: air or the stop's gap)
template<class T> OPT_HD T etaAfter( const LensSystem& L, int i, T lambda ){
	if( i < 0 ) return T( 1 );
	const LensElement& e = L.e[i];
	if( e.nd == 0.0f ) return T( 1 );
	return cauchy<T>( (T)e.nd, (T)e.abbe, lambda );
}

// pbrt-v4 IntersectSphericalElement
template<class T> OPT_HD bool intersectSphere( T radius, T zCenter, V3<T> o, V3<T> d, T& t, V3<T>& n ){
	const V3<T> oc = v3<T>( o.x, o.y, o.z - zCenter );
	const T A = dot( d, d ), B = T( 2 ) * dot( d, oc ), C = dot( oc, oc ) - radius * radius;
	const T disc = B * B - T( 4 ) * A * C;
	if( disc < T( 0 ) ) return false;
	const T root = osqrt( disc );
	const T q = B < T( 0 ) ? T( -0.5 ) * ( B - root ) : T( -0.5 ) * ( B + root );
	T t0 = q / A, t1 = C / q;
	if( t0 > t1 ){ const T s = t0; t0 = t1; t1 = s; }
	const bool closer = ( d.z > T( 0 ) ) != ( radius < T( 0 ) );
	t = closer ? t0 : t1;
	if( t < T( 0 ) ) return false;
	n = normalized( oc + d * t );
	if( dot( n, d ) > T( 0 ) ) n = n * T( -1 );		// faces the incoming ray
	return true;
}

// mrt-111: interface e with its vertex at zVertex. A spherical one is exactly
//  intersectSphere; an aspheric one starts from that (its base sphere) and Newton-
//  iterates along the ray onto the sag above, the normal from the sag's gradient.
template<class T> OPT_HD bool intersectElement( const LensElement& e, T zVertex, V3<T> o, V3<T> d, T& t, V3<T>& n ){
	const T R = (T)e.radius;
	if( !intersectSphere<T>( R, zVertex + R, o, d, t, n ) ) return false;
	if( e.asph[0] == 0.0f && e.asph[1] == 0.0f && e.asph[2] == 0.0f && e.asph[3] == 0.0f && e.asph[4] == 0.0f )
		return true;
	for( int k = 0; k < 8; k++ ){
		const V3<T> p = o + d * t;
		const T u = ( p.x * p.x + p.y * p.y ) / ( R * R );
		if( u >= T( 1 ) ) return false;
		const T sq = osqrt( T( 1 ) - u );
		T q = 0, dq = 0;			// Q(u) = asph[0] + asph[1] u + ... ; P = u Q
		for( int m = 4; m >= 0; m-- ){ dq = dq * u + q;  q = q * u + (T)e.asph[m]; }
		const T sag = R * ( T( 1 ) - sq ) + R * u * q;
		const T dSag = T( 0.5 ) / ( R * sq ) + ( q + u * dq ) / R;	// d sag / d h^2
		const T gx = T( -2 ) * p.x * dSag, gy = T( -2 ) * p.y * dSag;
		const T F = p.z - zVertex - sag, dF = d.z + gx * d.x + gy * d.y;
		if( dF == T( 0 ) ) return false;
		const T dt = F / dF;
		t -= dt;
		if( ofabs( dt ) <= T( 1e-7 ) * ( ofabs( t ) + ofabs( R ) ) ) break;
	}
	if( t < T( 0 ) ) return false;
	const V3<T> p = o + d * t;
	const T u = ( p.x * p.x + p.y * p.y ) / ( R * R );
	if( u >= T( 1 ) ) return false;
	T q = 0, dq = 0;
	for( int m = 4; m >= 0; m-- ){ dq = dq * u + q;  q = q * u + (T)e.asph[m]; }
	const T dSag = T( 0.5 ) / ( R * osqrt( T( 1 ) - u ) ) + ( q + u * dq ) / R;
	n = normalized( v3<T>( T( -2 ) * p.x * dSag, T( -2 ) * p.y * dSag, T( 1 ) ) );
	if( dot( n, d ) > T( 0 ) ) n = n * T( -1 );		// faces the incoming ray
	return true;
}

// pbrt-v4 Refract: wi points away from the surface, n on its side; eta = eta_t / eta_i
template<class T> OPT_HD bool refract( V3<T> wi, V3<T> n, T eta, V3<T>& wt ){
	T ci = dot( n, wi );
	if( ci < T( 0 ) ){ eta = T( 1 ) / eta;  ci = -ci;  n = n * T( -1 ); }
	const T s2i = ci * ci < T( 1 ) ? T( 1 ) - ci * ci : T( 0 );
	const T s2t = s2i / ( eta * eta );
	if( s2t >= T( 1 ) ) return false;
	const T ct = osqrt( T( 1 ) - s2t );
	wt = wi * ( T( -1 ) / eta ) + n * ( ci / eta - ct );
	return true;
}

// inside the stop: a circle of radius R, or a regular polygon with that circumradius
template<class T> OPT_HD bool insideStop( const LensSystem& L, T x, T y ){
	const T R = (T)L.stopRadius, r2 = x * x + y * y;
	if( r2 > R * R ) return false;
	if( L.blades < 3 ) return true;
	const T PI2 = T( 6.283185307179586 ), w = PI2 / (T)L.blades;
	T a = oatan2( y, x ) - (T)L.bladeRot;
	a = a - ofloor( a / w ) * w;					// within this blade's sector, [0, w)
	return osqrt( r2 ) * ocos( a - T( 0.5 ) * w ) <= R * ocos( T( 0.5 ) * w );
}

// pbrt-v4 TraceLensesFromFilm: o, d in lens space (from the film, d.z < 0), at the
//  wavelength lambda (nm; 0: n_d). Out: the ray leaving the front element.
//  clip false (mrt-85, the Jacobian below): the apertures and the stop are not tested.
template<class T> OPT_HD bool traceFromFilm( const LensSystem& L, V3<T> o, V3<T> d, T lambda, V3<T>& oOut, V3<T>& dOut,
		bool clip = true ){
	T z = 0;
	for( int i = L.count - 1; i >= 0; i-- ){
		const LensElement& e = L.e[i];
		z -= (T)e.thickness;
		T t;
		V3<T> n;
		const bool stop = e.nd == 0.0f;
		if( stop || e.radius == 0.0f ){
			if( d.z == T( 0 ) ) return false;
			t = ( z - o.z ) / d.z;
			if( t < T( 0 ) ) return false;
			n = v3<T>( 0, 0, d.z < T( 0 ) ? T( 1 ) : T( -1 ) );
		}
		else if( !intersectElement<T>( e, z, o, d, t, n ) ) return false;
		const V3<T> p = o + d * t;
		if( !clip ){}
		else if( stop ){
			if( !insideStop<T>( L, p.x, p.y ) ) return false;
		}
		else if( p.x * p.x + p.y * p.y > (T)e.apRadius * (T)e.apRadius ) return false;
		o = p;
		if( !stop ){
			const T etaI = etaAfter<T>( L, i, lambda ), etaT = etaAfter<T>( L, i - 1, lambda );
			V3<T> w;
			if( !refract<T>( normalized( d * T( -1 ) ), n, etaT / etaI, w ) ) return false;
			d = w;
		}
	}
	oOut = o;  dOut = normalized( d );
	return true;
}

// the unit square onto the unit disc, keeping strata compact (Shirley and Chiu 1997;
//  sampler.h concentricDisc)
template<class T> OPT_HD void concentric( T u, T v, T& x, T& y ){
	const T a = T( 2 ) * u - T( 1 ), b = T( 2 ) * v - T( 1 ), q = T( 0.78539816339744831 );
	if( a == T( 0 ) && b == T( 0 ) ){ x = y = T( 0 ); return; }
	T r, th;
	if( ofabs( a ) > ofabs( b ) ){ r = a;  th = q * ( b / a ); }
	else{ r = b;  th = T( 2 ) * q - q * ( a / b ); }
	x = r * ocos( th );  y = r * osin( th );
}

// the film radius bin of (fx, fy)
template<class T> OPT_HD int pupilBin( const LensSystem& L, T r ){
	int bin = (int)( r / (T)L.filmHalfDiag * (T)PUPIL_BINS );
	return bin > PUPIL_BINS - 1 ? PUPIL_BINS - 1 : bin;
}
// mrt-115: does bin b draw from its ellipse (smaller than its bounds)?
OPT_HD bool pupilUsesEllipse( const LensSystem& L, int b ){
	const float* q = L.pupil[b];
	const float ax = L.pupilEll[b][0], ay = L.pupilEll[b][1];
	return ax > 0.0f && ay > 0.0f && 3.14159265f * ax * ay < ( q[2] - q[0] ) * ( q[3] - q[1] );
}

// pbrt-v4 SampleExitPupil: a point on the rear element's plane for film point (fx, fy),
//  from (u, v); area: of the region it was drawn from. mrt-115: that is the bin's
//  ellipse when it is smaller than the bounds (a round pupil leaves the bounds' corners,
//  21% of them, empty; every sample that lands there is wasted), else the bounds.
template<class T> OPT_HD V3<T> sampleExitPupil( const LensSystem& L, T fx, T fy, T u, T v, T& area ){
	const T r = osqrt( fx * fx + fy * fy );
	const int bin = pupilBin<T>( L, r );
	const float* b = L.pupil[bin];
	T px, py;
	if( pupilUsesEllipse( L, bin ) ){
		const T ax = (T)L.pupilEll[bin][0], ay = (T)L.pupilEll[bin][1];
		T dx, dy;
		concentric<T>( u, v, dx, dy );
		area = T( 3.14159265358979324 ) * ax * ay;
		px = T( 0.5 ) * ( (T)b[0] + (T)b[2] ) + ax * dx;  py = T( 0.5 ) * ( (T)b[1] + (T)b[3] ) + ay * dy;
	}
	else{
		area = ( (T)b[2] - (T)b[0] ) * ( (T)b[3] - (T)b[1] );
		px = (T)b[0] + u * ( (T)b[2] - (T)b[0] );  py = (T)b[1] + v * ( (T)b[3] - (T)b[1] );
	}
	const T s = r != T( 0 ) ? fy / r : T( 0 ), c = r != T( 0 ) ? fx / r : T( 1 );
	return v3<T>( c * px - s * py, s * px + c * py, -(T)L.rearZ );
}

// A camera ray of the traced lens: film point (fx, fy) mm, exit pupil sample (u, v),
//  wavelength lambda. Out, in lens space: the ray leaving the front element, and its
//  weight (pbrt-v4 GenerateRay: cos^4 theta x bounds area / rearZ^2, times weightNorm
//  so that the film centre's mean weight is 1). false: the lens blocks it (vignetting).
template<class T> OPT_HD bool generateRay( const LensSystem& L, T fx, T fy, T u, T v, T lambda,
		V3<T>& o, V3<T>& d, T& weight ){
	T area;
	const V3<T> pRear = sampleExitPupil<T>( L, fx, fy, u, v, area );
	const V3<T> pFilm = v3<T>( fx, fy, 0 );
	const V3<T> dFilm = normalized( pRear - pFilm );
	if( !traceFromFilm<T>( L, pFilm, dFilm, lambda, o, d ) ) return false;
	const T c = -dFilm.z, c2 = c * c;
	weight = c2 * c2 * area / ( (T)L.rearZ * (T)L.rearZ ) * (T)L.weightNorm;
	return true;
}

// The diffraction table (camera_optics.cc diffractionTable): the aperture's Fraunhofer
//  PSF on an n x n grid, `perUnit` cells per lambda / D, as a 2D piecewise-constant
//  distribution: rowCdf (n + 1, over rows) and colCdf (n rows of n + 1).
template<class T> OPT_HD int upperBin( const float* cdf, int n, T u ){
	int lo = 0, hi = n;					// cdf[0] = 0 .. cdf[n] = 1: the bin whose [cdf[i], cdf[i+1]) holds u
	while( hi - lo > 1 ){
		const int mid = ( lo + hi ) >> 1;
		if( (T)cdf[mid] <= u ) lo = mid;
		else hi = mid;
	}
	return lo;
}
// an offset (sx, sy) in units of lambda / D drawn from the PSF by (u, v)
template<class T> OPT_HD void samplePsf( const float* rowCdf, const float* colCdf, int n, float perUnit, T u, T v, T& sx, T& sy ){
	const int r = upperBin<T>( rowCdf, n, u );
	const T rw = (T)rowCdf[r + 1] - (T)rowCdf[r];
	const T fr = rw > T( 0 ) ? ( u - (T)rowCdf[r] ) / rw : T( 0.5 );
	const float* cc = colCdf + (long)r * ( n + 1 );
	const int c = upperBin<T>( cc, n, v );
	const T cw = (T)cc[c + 1] - (T)cc[c];
	const T fc = cw > T( 0 ) ? ( v - (T)cc[c] ) / cw : T( 0.5 );
	sx = ( (T)c + fc - T( 0.5 ) * (T)n ) / (T)perUnit;
	sy = ( (T)r + fr - T( 0.5 ) * (T)n ) / (T)perUnit;
}

///////////// mrt-85: four wavelengths per camera ray ///////////////////////////////
//
// Hero-wavelength spectral sampling: Wilkie, Nawaz, Droske, Weidlich and Hanika,
// "Hero Wavelength Spectral Sampling" (EGSR 2014); pbrt-v4's SampledWavelengths
// (4 wavelengths, the others the hero's u rotated by 1/4, 2/4, 3/4). In pbrt-v4 the
// camera is the same at every wavelength, so all four ride one ray. Here the glass
// disperses and the diffraction pattern scales with lambda: each wavelength maps the
// same film and pupil sample to a different ray. So, as Wilkie et al. do for any
// wavelength-dependent sampling, the hero's ray is traced into the scene once and
// every wavelength's share of it is weighted by the balance heuristic over the four
// ways the ray could have been made (their eq. 9):
//
//     sum_j f(r, l_j) / sum_k p(r | l_k)
//
// p(r | l): the density of the ray r (where it crosses the front vertex plane and its
// direction's x, y) when the camera samples at l: the film point's density (the
// pixel's area, or the PSF around the pixel's point) x the exit pupil's
// (1 / its bounds' area) / |J|, J the Jacobian of (film point, rear-plane point) ->
// ray at l. f carries the same 1 / |J| on pbrt's film weight (cos^4 / rearZ^2). To
// find where wavelength l_k would have had to start for the same ray, the ray is
// traced back through the glass at l_k (pbrt-v4 TraceLensesFromScene); J was taken by
// central differences of the forward trace (rayJacobian, 8 traces a wavelength); since
// mrt-115 it is the exact closed form cos^4 / rearZ^2 (rayJacobianExact), so f is just
// the film density x weightNorm. Where l_k's start is outside the pixel
// (no diffraction) or the glass blocks it, that wavelength gives nothing and has no
// density: the estimate stays unbiased without splatting. A ray whose path in the
// scene then meets something that depends on the wavelength (a dispersive glass)
// keeps only the hero (pbrt-v4 TerminateSecondary): wHero.

// the aperture's PSF table (samplePsf), as the host and the GPU hold it
struct PsfView { const float* row; const float* col; int n; float perUnit; };

// the density samplePsf draws (sx, sy) with, per (lambda / D)^2; 0 off the table
template<class T> OPT_HD T psfDensity( const PsfView& P, T sx, T sy ){
	const T cx = sx * (T)P.perUnit + T( 0.5 ) * (T)P.n, cy = sy * (T)P.perUnit + T( 0.5 ) * (T)P.n;
	if( !( cx >= T( 0 ) && cx < (T)P.n && cy >= T( 0 ) && cy < (T)P.n ) ) return T( 0 );
	const int c = (int)cx, r = (int)cy;
	const float* cc = P.col + (long)r * ( P.n + 1 );
	return ( (T)P.row[r + 1] - (T)P.row[r] ) * ( (T)cc[c + 1] - (T)cc[c] ) * (T)P.perUnit * (T)P.perUnit;
}

// The card's older programs keep their text, and so their bytes, without these two (mrt-202: heroLens's `land`)
#if !defined( __CUDACC__ ) || defined( MRT_LAMP_LENS )
#define OPT_LENS_LAND 1
#endif
// (and those with one raygen, that of cameras without stars or glare, keep heroLens's old wSkip, which none of their cameras asks for: mrt-206)
#if !defined( __CUDACC__ ) || defined( MRT_CAMERA_LENS ) || !( defined( MRT_LAMP_ALL ) || defined( MRT_LAMP_LENS ) )
#define OPT_STAR_SHARES 1
#endif
#if !defined( __CUDACC__ ) || defined( MRT_CAMERA_AIM )
#define OPT_PIXEL_SHARES 1
// mrt-186: the same density averaged over the film points x0 of the pixel
//  (rect: x0, y0, x1, y1), the density of landing at (qx, qy) when x0 is drawn evenly in the
//  pixel: the pattern's mass in a box, over the pixel's area. s: film units per (lambda / D).
//  sat: the pattern summed over rows and columns (n + 1)^2, as samplePsf draws it (traced_camera.cc
//  buildPsfSums); doubles, since far out a box is a small difference of large sums.
//  core > 0: only the x0 within `core` lambda / D of q in x and in y (a square).
OPT_HD double psfSumAt( const double* sat, int n, double x, double y ){
	x = x < 0.0 ? 0.0 : x > n ? n : x;
	y = y < 0.0 ? 0.0 : y > n ? n : y;
	const int i = x < n ? (int)x : n - 1, j = y < n ? (int)y : n - 1;
	const double fx = x - i, fy = y - j;
	const double* a = sat + (long)j * ( n + 1 ) + i;
	const double* b = a + n + 1;
	return ( a[0] * ( 1.0 - fx ) + a[1] * fx ) * ( 1.0 - fy ) + ( b[0] * ( 1.0 - fx ) + b[1] * fx ) * fy;
}
template<class T> OPT_HD T psfPixelDensity( const PsfView& P, const double* sat, T s, const T* rect, T qx, T qy, T core = T( 0 ) ){
	const double c = (double)P.perUnit / (double)s, m = 0.5 * P.n;
	double x0 = ( (double)qx - (double)rect[2] ) * c + m, x1 = ( (double)qx - (double)rect[0] ) * c + m;
	double y0 = ( (double)qy - (double)rect[3] ) * c + m, y1 = ( (double)qy - (double)rect[1] ) * c + m;
	if( core > T( 0 ) ){
		const double h = (double)core * P.perUnit;
		if( x0 < m - h ) x0 = m - h;
		if( y0 < m - h ) y0 = m - h;
		if( x1 > m + h ) x1 = m + h;
		if( y1 > m + h ) y1 = m + h;
	}
	if( !( x1 > x0 && y1 > y0 ) ) return T( 0 );
	const double mass = psfSumAt( sat, P.n, x1, y1 ) - psfSumAt( sat, P.n, x0, y1 ) - psfSumAt( sat, P.n, x1, y0 ) + psfSumAt( sat, P.n, x0, y0 );
	return mass > 0.0 ? (T)( mass / ( ( (double)rect[2] - (double)rect[0] ) * ( (double)rect[3] - (double)rect[1] ) ) ) : T( 0 );
}
#endif

// pbrt-v4 TraceLensesFromScene at wavelength lambda: a ray in lens space from in
//  front of the lens (d toward the film) traced back through every interface. Out:
//  where it meets the film (z = 0) and where its last segment crosses the rear
//  element's plane (z = -rearZ, where sampleExitPupil draws)
template<class T> OPT_HD bool traceToFilm( const LensSystem& L, V3<T> o, V3<T> d, T lambda, V3<T>& pFilm, V3<T>& pRear ){
	T z = -(T)L.frontZ;
	for( int i = 0; i < L.count; i++ ){
		const LensElement& e = L.e[i];
		const bool stop = e.nd == 0.0f;
		T t;
		V3<T> n;
		if( stop || e.radius == 0.0f ){
			if( d.z == T( 0 ) ) return false;
			t = ( z - o.z ) / d.z;
			if( t < T( 0 ) ) return false;
			n = v3<T>( 0, 0, d.z < T( 0 ) ? T( 1 ) : T( -1 ) );
		}
		else if( !intersectElement<T>( e, z, o, d, t, n ) ) return false;
		const V3<T> p = o + d * t;
		if( stop ){
			if( !insideStop<T>( L, p.x, p.y ) ) return false;
		}
		else if( p.x * p.x + p.y * p.y > (T)e.apRadius * (T)e.apRadius ) return false;
		o = p;
		if( !stop ){
			const T etaI = etaAfter<T>( L, i - 1, lambda ), etaT = etaAfter<T>( L, i, lambda );
			V3<T> w;
			if( !refract<T>( normalized( d * T( -1 ) ), n, etaT / etaI, w ) ) return false;
			d = w;
		}
		z += (T)e.thickness;
	}
	if( !( d.z > T( 0 ) ) ) return false;
	pFilm = o + d * ( -o.z / d.z );
	pRear = o + d * ( ( -(T)L.rearZ - o.z ) / d.z );
	return true;
}

// the exit pupil bounds' area for film point (fx, fy) if the rear-plane point
//  (px, py) is inside them, else 0: 1 / the density sampleExitPupil draws it with
template<class T> OPT_HD T pupilArea( const LensSystem& L, T fx, T fy, T px, T py ){
	const T r = osqrt( fx * fx + fy * fy );
	const int bin = pupilBin<T>( L, r );
	const float* b = L.pupil[bin];
	const T s = r != T( 0 ) ? fy / r : T( 0 ), c = r != T( 0 ) ? fx / r : T( 1 );
	const T bx = c * px + s * py, by = -s * px + c * py;		// sampleExitPupil's rotation, undone
	if( pupilUsesEllipse( L, bin ) ){		// mrt-115: the ellipse sampleExitPupil draws from
		const T ax = (T)L.pupilEll[bin][0], ay = (T)L.pupilEll[bin][1];
		const T ex = ( bx - T( 0.5 ) * ( (T)b[0] + (T)b[2] ) ) / ax, ey = ( by - T( 0.5 ) * ( (T)b[1] + (T)b[3] ) ) / ay;
		if( ex * ex + ey * ey > T( 1 ) ) return T( 0 );
		return T( 3.14159265358979324 ) * ax * ay;
	}
	if( bx < (T)b[0] || bx > (T)b[2] || by < (T)b[1] || by > (T)b[3] ) return T( 0 );
	return ( (T)b[2] - (T)b[0] ) * ( (T)b[3] - (T)b[1] );
}

// pbrt's film weight without the bounds' area: cos^4 theta / rearZ^2, normalised
template<class T> OPT_HD T filmWeight( const LensSystem& L, T fx, T fy, T rx, T ry ){
	const V3<T> dF = normalized( v3<T>( rx - fx, ry - fy, -(T)L.rearZ ) );
	const T c2 = dF.z * dF.z;
	return c2 * c2 / ( (T)L.rearZ * (T)L.rearZ ) * (T)L.weightNorm;
}

// the ray from film point (fx, fy) through rear-plane point (rx, ry) at lambda, as four
//  numbers: where its line crosses the front vertex plane, and its direction's x, y.
//  The apertures are not tested: this is for the Jacobian, which the clipping isn't part of
template<class T> OPT_HD bool rayCoords( const LensSystem& L, const T* in, T lambda, T* y ){
	const V3<T> pf = v3<T>( in[0], in[1], 0 ), pr = v3<T>( in[2], in[3], -(T)L.rearZ );
	V3<T> o, d;
	if( !traceFromFilm<T>( L, pf, normalized( pr - pf ), lambda, o, d, false ) || d.z == T( 0 ) ) return false;
	const T t = ( -(T)L.frontZ - o.z ) / d.z;
	y[0] = o.x + d.x * t;  y[1] = o.y + d.y * t;  y[2] = d.x;  y[3] = d.y;
	return true;
}

// |det J| of (film point, rear-plane point) -> rayCoords at lambda, by central
//  differences; 0 if it can't be taken
template<class T> OPT_HD T rayJacobian( const LensSystem& L, T fx, T fy, T rx, T ry, T lambda ){
	const T h = sizeof( T ) == 4 ? T( 1e-2 ) : T( 1e-4 );		// mm
	T M[4][4];
	for( int c = 0; c < 4; c++ ){
		T a[4] = { fx, fy, rx, ry }, b[4] = { fx, fy, rx, ry }, ya[4], yb[4];
		a[c] += h;  b[c] -= h;
		if( !rayCoords<T>( L, a, lambda, ya ) || !rayCoords<T>( L, b, lambda, yb ) ) return T( 0 );
		for( int r = 0; r < 4; r++ ) M[r][c] = ( ya[r] - yb[r] ) / ( T( 2 ) * h );
	}
	T det = T( 1 );			// Gaussian elimination, partial pivoting (the sign is not needed)
	for( int k = 0; k < 4; k++ ){
		int p = k;
		for( int i = k + 1; i < 4; i++ ) if( ofabs( M[i][k] ) > ofabs( M[p][k] ) ) p = i;
		if( M[p][k] == T( 0 ) ) return T( 0 );
		if( p != k ) for( int j = 0; j < 4; j++ ){ const T s = M[p][j];  M[p][j] = M[k][j];  M[k][j] = s; }
		det *= M[k][k];
		for( int i = k + 1; i < 4; i++ ){
			const T f = M[i][k] / M[k][k];
			for( int j = k; j < 4; j++ ) M[i][j] -= f * M[k][j];
		}
	}
	return ofabs( det );
}

// mrt-115: the same |det J| exactly, with no tracing. The map from (film point,
//  rear-plane point) to the ray is two steps. (1) In the air between the film and the
//  rear plane, (film point, rear-plane point) -> (film point, the ray's direction
//  cosines dx, dy): |det| = cos^4 theta / rearZ^2 (d(dx, dy) = cos theta dOmega, and
//  dOmega = cos^3 theta dA / rearZ^2). (2) Through the glass, from (position, direction
//  cosines) on the film plane to the same on the front vertex plane, both in air: the
//  phase-space volume n^2 dA d(dx) d(dy) is conserved by refraction and by propagation
//  (etendue; Liouville's theorem for the optical Hamiltonian), so |det| = 1 at every
//  wavelength, with or without aspheres. So |det J| = cos^4 theta / rearZ^2, theta the
//  film-side ray's angle to the axis, which is filmWeight / weightNorm. Checked against
//  rayJacobian (double, central differences): within 2.4e-8 relative on dgauss50 and
//  wide14, 3000 rays each; rayJacobian in float was off by up to 12% (h = 1e-2 mm).
template<class T> OPT_HD T rayJacobianExact( const LensSystem& L, T fx, T fy, T rx, T ry ){
	const V3<T> dF = normalized( v3<T>( rx - fx, ry - fy, -(T)L.rearZ ) );
	const T c2 = dF.z * dF.z;
	return c2 * c2 / ( (T)L.rearZ * (T)L.rearZ );
}

enum { HERO_N = 4 };
// the stars' core radius, lambda / D: beyond it, camera next-event estimation (starNee)
//  takes the PSF's tail for directly seen emitters
enum { STAR_CORE = 3 };
// mrt-92: the veiling glare's lamp rays per camera sample: directions drawn from the
//  scatter PSF's wings about the unscattered ray, each looking for a lamp (mray.cc
//  glareDirect, programs.cu). The wings fall as 1/theta^2..3, so a pixel's glare comes
//  mostly from the lamp's nearest edge, which the lamps' own sampling rarely picks.
enum { GLARE_RAYS = 16 };

// The hero's wavelength u and the others: u + k / 4, wrapped (pbrt-v4 SampleVisible)
template<class T> OPT_HD T heroU( T u, int k ){
	T x = u + (T)k / (T)HERO_N;
	return x >= T( 1 ) ? x - T( 1 ) : x;
}

// The hero's u from a stratified point (u, v) when the path carries HERO_N lanes
//  (mrt-106). The lanes sit at u + k / HERO_N, so which wavelengths a sample sees
//  depends only on u mod 1 / HERO_N. The sampler's digital shift (sampler.h) gives a
//  pixel's 4 samples u's one per quarter with the same offset inside it, so all 4
//  saw the same 4 wavelengths: in rare light (sodium) a pixel's samples all hit or
//  all missed together, and the adaptive pilot read no variance. Here u stratifies
//  the offset (u / HERO_N) and v picks the hero's quarter. One point (u, v) is uniform
//  on the square, so the result is uniform on [0, 1): unbiased.
template<class T> OPT_HD T heroStratU( T u, T v ){
	int q = (int)( v * (T)HERO_N );
	if( q > HERO_N - 1 ) q = HERO_N - 1;
	const T x = ( u + (T)q ) / (T)HERO_N;
	return x < T( 1 ) ? x : T( 1 ) - T( 1 ) / T( 16777216 );		// float rounding
}

#ifdef OPT_STAR_SHARES
// what the camera ray's four wavelengths leave to starSkip (mrt-206): x, y the film point starNee starts
//  from; q the wavelength's film and rear-plane points; pc its density as a camera ray, per mm^2 of film and
//  of rear plane; w its RGB share of wMis in the PSF's tail (0: none)
template<class T> struct StarTail { T x, y, lambda[HERO_N], q[4 * HERO_N], pc[HERO_N], w[3 * HERO_N]; };
#endif

// One camera sample through the traced lens with four wavelengths (see above).
//  In: the pixel's film point (fx0, fy0) mm; rect: the pixel on the film (x0, y0,
//  x1, y1) mm, used without diffraction; psf: the diffraction table or null, kPsf
//  film mm per (lambda / D) per nm; lambda[4] (the hero first) and lbeta[4 x 3],
//  each wavelength's RGB weight / pdf; (u, v) the exit pupil sample, (su, sv) the PSF's.
//  Out: the hero's ray (lens space); weight: pbrt's G x area at the hero (a spectral
//  scene's single wavelength); wHero = weight x lbeta[0]; wMis the four wavelengths'
//  combined RGB weight. false: the glass blocks the hero's ray.
//  rhoCore > 0 (with psf; the stars, starNee below): `tail` gets each wavelength's part of wMis
//  whose PSF draw is in the tail (beyond rhoCore lambda / D), and what starSkip needs to share that
//  part of a directly seen emitter's light with starNee.
//  wLane (mrt-102, a spectral scene's path lanes): each wavelength's scalar share,
//  wMis = sum_k wLane[k] x lbeta[k]; the hero alone: wLane = { weight, 0, 0, 0 }.
//  sat (mrt-186; mray.cc psfSums): the wavelengths compared by the pattern averaged over
//  the pixel (psfPixelDensity) and not about the one point (fx0, fy0): the exact density of the
//  same draw, since that point is even in the pixel. About the point, the glass's spread of
//  colour, much wider than the pattern, leaves the hero alone. The tail then is an average too,
//  its core a square, and starNee draws from the exit pupil bounds of the pixel's middle.
//  land (mrt-202): each wavelength's film point (x, y), mm, where its wLane is over 0. With rect the whole
//  film, not one pixel, the caller adds each wavelength at the pixel it lands in (mray.cc lensWide).
//  often (mrt-202): how often each wavelength is the hero, over 1 / HERO_N (lamp_draw.h loneLane); null: all alike.
template<class T> OPT_HD bool heroLens( const LensSystem& L, const PsfView* psf, T kPsf, T fx0, T fy0, const T* rect,
		const T* lambda, const T* lbeta, T u, T v, T su, T sv, V3<T>& o, V3<T>& d, T& weight, T* wHero, T* wMis,
		T rhoCore = T( 0 ),
#ifdef OPT_STAR_SHARES
		StarTail<T>* tail = nullptr,
#else
		T* wSkip = nullptr,
#endif
		T* wLane = nullptr
#ifdef OPT_PIXEL_SHARES
		, const double* sat = nullptr
#endif
#ifdef OPT_LENS_LAND
		, T* land = nullptr
#endif
		, const T* often = nullptr ){
#ifdef OPT_STAR_SHARES
	if( tail ) for( int k = 0; k < 3 * HERO_N; k++ ) tail->w[k] = T( 0 );
#else
	if( wSkip ) wSkip[0] = wSkip[1] = wSkip[2] = T( 0 );
#endif
	if( wLane ) for( int k = 0; k < HERO_N; k++ ) wLane[k] = T( 0 );
	T sx = 0, sy = 0, fx = fx0, fy = fy0;
	if( psf ){
		samplePsf<T>( psf->row, psf->col, psf->n, psf->perUnit, su, sv, sx, sy );
		fx += sx * lambda[0] * kPsf;  fy += sy * lambda[0] * kPsf;
	}
	T area;
	const V3<T> pR = sampleExitPupil<T>( L, fx, fy, u, v, area );
	const V3<T> pF = v3<T>( fx, fy, 0 );
	if( !traceFromFilm<T>( L, pF, normalized( pR - pF ), lambda[0], o, d ) ) return false;
	weight = filmWeight<T>( L, fx, fy, pR.x, pR.y ) * area;
	for( int c = 0; c < 3; c++ ) wHero[c] = wMis[c] = weight * lbeta[c];
#ifdef OPT_STAR_SHARES
	T den = 0, num[3] = { 0, 0, 0 };
#else
	T den = 0, num[3] = { 0, 0, 0 }, skip[3] = { 0, 0, 0 };
#endif
	bool heroIn = false;		// the hero's own term counted (its Jacobian can fail near a rim)
#ifdef OPT_PIXEL_SHARES
	const bool box = psf && sat;
#endif
#ifdef OPT_STAR_SHARES
#ifndef OPT_PIXEL_SHARES
	const bool box = false;
#endif
	const bool tails = tail && psf && rhoCore > T( 0 );
	T heroTail = 0;				// the tail's share of the hero's density
	if( tails ){
		tail->x = box ? T( 0.5 ) * ( rect[0] + rect[2] ) : fx0;
		tail->y = box ? T( 0.5 ) * ( rect[1] + rect[3] ) : fy0;
	}
#endif
	for( int k = 0; k < HERO_N; k++ ){
		T q[4], F, A, sk2 = 0;
		if( k == 0 ){
			q[0] = fx;  q[1] = fy;  q[2] = pR.x;  q[3] = pR.y;  A = area;
#ifdef OPT_PIXEL_SHARES
			if( box ) F = psfPixelDensity<T>( *psf, sat, lambda[0] * kPsf, rect, fx, fy );
			else
#endif
			if( psf ){
				const T s = lambda[0] * kPsf;
				F = psfDensity<T>( *psf, sx, sy ) / ( s * s );
				sk2 = sx * sx + sy * sy;
			}
			else F = T( 1 );
		}
		else{
			V3<T> qF, qR;
			if( !traceToFilm<T>( L, o + d, d * T( -1 ), lambda[k], qF, qR ) ) continue;
			q[0] = qF.x;  q[1] = qF.y;  q[2] = qR.x;  q[3] = qR.y;
#ifdef OPT_PIXEL_SHARES
			if( box ) F = psfPixelDensity<T>( *psf, sat, lambda[k] * kPsf, rect, q[0], q[1] );
			else
#endif
			if( psf ){
				const T s = lambda[k] * kPsf, ax = ( q[0] - fx0 ) / s, ay = ( q[1] - fy0 ) / s;
				F = psfDensity<T>( *psf, ax, ay ) / ( s * s );
				sk2 = ax * ax + ay * ay;
			}
			else F = q[0] >= rect[0] && q[0] < rect[2] && q[1] >= rect[1] && q[1] < rect[3] ? T( 1 ) : T( 0 );
			if( !( F > T( 0 ) ) ) continue;
			A = pupilArea<T>( L, q[0], q[1], q[2], q[3] );
			if( !( A > T( 0 ) ) ) continue;
		}
		if( !( F > T( 0 ) ) ) continue;
#ifdef OPT_STAR_SHARES
		T part = 0;
		if( tails ){
#ifdef OPT_PIXEL_SHARES
			if( box ){
				part = T( 1 ) - psfPixelDensity<T>( *psf, sat, lambda[k] * kPsf, rect, q[0], q[1], rhoCore ) / F;
				if( part < T( 0 ) ) part = T( 0 );
			}
			else
#endif
			part = sk2 > rhoCore * rhoCore ? T( 1 ) : T( 0 );
			if( k == 0 ) heroTail = part;
			tail->lambda[k] = lambda[k];
			tail->pc[k] = F / A;
			for( int c = 0; c < 4; c++ ) tail->q[4 * k + c] = q[c];
		}
#endif
		// mrt-115: |J| in closed form (rayJacobianExact): exact, and no traces
		const T J = rayJacobianExact<T>( L, q[0], q[1], q[2], q[3] );
		if( !( J > T( 0 ) ) ) continue;
		den += often ? often[k] * F / ( A * J ) : F / ( A * J );
		if( k == 0 ) heroIn = true;
		const T g = F * (T)L.weightNorm;		// F x filmWeight / J: filmWeight is J x weightNorm
		if( wLane ) wLane[k] = g;
#ifdef OPT_LENS_LAND
		if( land ){ land[2 * k] = q[0];  land[2 * k + 1] = q[1]; }
#endif
		for( int c = 0; c < 3; c++ ) num[c] += g * lbeta[3 * k + c];
#ifdef OPT_STAR_SHARES
		if( tails ) for( int c = 0; c < 3; c++ ) tail->w[3 * k + c] = g * part * lbeta[3 * k + c];
#else
		if( wSkip && rhoCore > T( 0 ) && sk2 > rhoCore * rhoCore && pupilArea<T>( L, fx0, fy0, q[2], q[3] ) > T( 0 ) )
			for( int c = 0; c < 3; c++ ) skip[c] += g * lbeta[3 * k + c];
#endif
	}
	// without the hero's term the others alone would drop its share: the hero alone
	if( den > T( 0 ) && heroIn ){
		for( int c = 0; c < 3; c++ ){
			wMis[c] = num[c] / den;
#ifndef OPT_STAR_SHARES
			if( wSkip ) wSkip[c] = skip[c] / den;
#endif
		}
#ifdef OPT_STAR_SHARES
		if( tails ) for( int k = 0; k < 3 * HERO_N; k++ ) tail->w[k] /= den;
#endif
		if( wLane ) for( int k = 0; k < HERO_N; k++ ) wLane[k] /= den;
	}
	else if( wLane ){		// the hero alone: wLane[0] = weight, the others 0
		for( int k = 1; k < HERO_N; k++ ) wLane[k] = T( 0 );
		wLane[0] = often ? weight / often[0] : weight;
	}
#ifdef OPT_STAR_SHARES
	if( tails && !( den > T( 0 ) && heroIn ) ) for( int k = 0; k < 3 * HERO_N; k++ ) tail->w[k] = k < 3 ? heroTail * wHero[k] : T( 0 );
#else
	else if( wSkip && rhoCore > T( 0 ) && psf && sx * sx + sy * sy > rhoCore * rhoCore
			&& pupilArea<T>( L, fx0, fy0, pR.x, pR.y ) > T( 0 ) )
		for( int c = 0; c < 3; c++ ) wSkip[c] = wHero[c];
#endif
	return true;
}

// The thin lens (or pinhole) with diffraction: the lens is the same at every
//  wavelength, only the PSF's scale differs. The film offset (dx, dy) is drawn at
//  the hero's scale (kPsf: film units per (lambda / D) per nm); the weights are the
//  balance heuristic over the four scales. wHero = lbeta[0]; wLane (mrt-102) as heroLens's.
//  sat, rect, (x0, y0) (mrt-186): by the pattern averaged over the pixel rect, as heroLens;
//  (x0, y0) the point drawn in it.
template<class T> OPT_HD void heroPsf( const PsfView& P, T kPsf, const T* lambda, const T* lbeta, T su, T sv,
		T& dx, T& dy, T* wHero, T* wMis, T* wLane = nullptr
#ifdef OPT_PIXEL_SHARES
		, const double* sat = nullptr, const T* rect = nullptr, T x0 = T( 0 ), T y0 = T( 0 )
#endif
		, const T* often = nullptr ){
	T sx, sy;
	samplePsf<T>( P.row, P.col, P.n, P.perUnit, su, sv, sx, sy );
	dx = sx * lambda[0] * kPsf;  dy = sy * lambda[0] * kPsf;
	T den = 0, num[3] = { 0, 0, 0 };
	for( int k = 0; k < HERO_N; k++ ){
		const T s = lambda[k] * kPsf;
#ifdef OPT_PIXEL_SHARES
		const T F = sat ? psfPixelDensity<T>( P, sat, s, rect, x0 + dx, y0 + dy ) : psfDensity<T>( P, dx / s, dy / s ) / ( s * s );
#else
		const T F = psfDensity<T>( P, dx / s, dy / s ) / ( s * s );
#endif
		den += often ? often[k] * F : F;
		if( wLane ) wLane[k] = F;
		for( int c = 0; c < 3; c++ ) num[c] += F * lbeta[3 * k + c];
	}
	if( wLane ) for( int k = 0; k < HERO_N; k++ ) wLane[k] = den > T( 0 ) ? wLane[k] / den : T( k == 0 );		// (often as heroLens's)
	for( int c = 0; c < 3; c++ ){
		wHero[c] = lbeta[c];
		wMis[c] = den > T( 0 ) ? num[c] / den : lbeta[c];
	}
}

///////////// mrt-85: the stars, next-event estimation through the PSF ////////////////
//
// A lamp much smaller than a pixel is reached by a camera ray bent into the PSF's tail
// so rarely that the streaks around it never fill in (the chance per sample is the
// PSF's density there x the lamp's area: about 1e-5 for a street light 16 pixels out).
// So, as a path tracer samples its lights at each bounce (next-event estimation;
// Veach 1997 ch. 9), the camera samples the lamps too: a point y on an emitter, and
// the rear-plane point pr uniform in the pixel point's exit pupil bounds; then Newton
// finds the film point pf' whose ray through pr at lambda passes through y. The PSF
// offset is pf' - pf0, its density PSF(pf' - pf0) on the film. Over (film offset,
// rear-plane point) the draw's density is pdfA(y) x |d y / d pf'| / area(bounds(pf0)),
// |d y / d pf'| the Jacobian from the film to the plane tangent to the emitter at y.
// The camera ray takes the PSF's core and what is no lamp seen directly alone. In the tail
// (beyond rhoCore lambda / D) both find the lamp, and the balance heuristic (Veach ch. 9)
// shares the light, wavelength by wavelength (mrt-206): with pn the density above and
// pc = F / A that of a camera ray drawn at the wavelength (F the PSF's on the film, A the
// bounds' area at the film point), starNee's point has pn / ( pn + pc ) of it and the camera
// ray, where it meets the lamp itself, pc / ( pn + pc ) (starSkip takes the rest out). Until
// then starNee had all of the tail: next to a lamp that fills many pixels it draws a near point
// so rarely (pn far under pc) that one sample came to thousands of times the lamp's own light.

template<class T> struct LensFrame { V3<T> eye, U, V, W; T unitsPerMm, pupilZ; };

template<class T> OPT_HD void lensToWorld( const LensFrame<T>& F, V3<T> o, V3<T> d, V3<T>& ow, V3<T>& dw ){
	ow = F.eye + ( F.U * o.x + F.V * o.y + F.W * ( o.z - F.pupilZ ) ) * F.unitsPerMm;
	dw = F.U * d.x + F.V * d.y + F.W * d.z;
}

// where the ray from film point (fx, fy) through rear-plane point pr at lambda meets
//  the plane through y with normal ny, in that plane's basis (t1, t2)
template<class T> OPT_HD bool planeHit( const LensSystem& L, const LensFrame<T>& F, T fx, T fy, T rx, T ry, T lambda,
		V3<T> y, V3<T> ny, V3<T> t1, V3<T> t2, bool clip, T* res, V3<T>& ow, V3<T>& dw ){
	const V3<T> pf = v3<T>( fx, fy, 0 ), pr = v3<T>( rx, ry, -(T)L.rearZ );
	V3<T> o, d;
	if( !traceFromFilm<T>( L, pf, normalized( pr - pf ), lambda, o, d, clip ) ) return false;
	lensToWorld<T>( F, o, d, ow, dw );
	const T den = dot( dw, ny );
	if( ofabs( den ) < T( 1e-12 ) ) return false;
	const T t = dot( y - ow, ny ) / den;
	if( !( t > T( 0 ) ) ) return false;
	const V3<T> p = ow + dw * t - y;
	res[0] = dot( p, t1 );  res[1] = dot( p, t2 );
	return true;
}

// Newton for the film point (fx, fy) whose ray through (rx, ry) at lambda reaches y
//  (normal ny), from (fx0, fy0). Out: the film point, the world ray, and
//  |det d(y on the tangent plane) / d(film point)| (scene units^2 per mm^2).
template<class T> OPT_HD bool solveFilmFor( const LensSystem& L, const LensFrame<T>& F, V3<T> y, V3<T> ny,
		T rx, T ry, T lambda, T fx0, T fy0, T& fx, T& fy, V3<T>& ow, V3<T>& dw, T& jac ){
	// a basis of the plane tangent at y
	const V3<T> a = ofabs( ny.x ) < T( 0.9 ) ? v3<T>( 1, 0, 0 ) : v3<T>( 0, 1, 0 );
	const V3<T> t1 = normalized( a - ny * dot( a, ny ) );
	const V3<T> t2 = v3<T>( ny.y * t1.z - ny.z * t1.y, ny.z * t1.x - ny.x * t1.z, ny.x * t1.y - ny.y * t1.x );
	const T h = sizeof( T ) == 4 ? T( 1e-2 ) : T( 1e-4 );		// mm
	const T tol = sizeof( T ) == 4 ? T( 2e-5 ) : T( 1e-9 );		// x the distance
	fx = fx0;  fy = fy0;
	for( int it = 0; it < 16; it++ ){
		T r[2], ra[2], rb[2], rc[2], rd[2];
		V3<T> o2, d2;
		if( !planeHit<T>( L, F, fx, fy, rx, ry, lambda, y, ny, t1, t2, false, r, ow, dw ) ) return false;
		if( !planeHit<T>( L, F, fx + h, fy, rx, ry, lambda, y, ny, t1, t2, false, ra, o2, d2 )
				|| !planeHit<T>( L, F, fx - h, fy, rx, ry, lambda, y, ny, t1, t2, false, rb, o2, d2 )
				|| !planeHit<T>( L, F, fx, fy + h, rx, ry, lambda, y, ny, t1, t2, false, rc, o2, d2 )
				|| !planeHit<T>( L, F, fx, fy - h, rx, ry, lambda, y, ny, t1, t2, false, rd, o2, d2 ) ) return false;
		const T j00 = ( ra[0] - rb[0] ) / ( T( 2 ) * h ), j10 = ( ra[1] - rb[1] ) / ( T( 2 ) * h );
		const T j01 = ( rc[0] - rd[0] ) / ( T( 2 ) * h ), j11 = ( rc[1] - rd[1] ) / ( T( 2 ) * h );
		const T det = j00 * j11 - j01 * j10;
		if( !( ofabs( det ) > T( 0 ) ) ) return false;
		const V3<T> e = y - ow;
		const T dist = osqrt( dot( e, e ) );
		if( osqrt( r[0] * r[0] + r[1] * r[1] ) <= tol * dist ){
			jac = ofabs( det );
			return true;
		}
		fx -= ( j11 * r[0] - j01 * r[1] ) / det;
		fy -= ( -j10 * r[0] + j00 * r[1] ) / det;
	}
	return false;
}

#ifdef OPT_STAR_SHARES
// starNee's weight for wavelength lambda once solveFilmFor has found (fx, fy) from (fx0, fy0): the light
//  F filmWeight in the PSF's tail over pn + pc (above), 0 in the core. (rx, ry): the rear-plane point, drawn from
//  bounds of the area area0; pA: the point's density on the emitters; jac: solveFilmFor's.
//  sat, rect (mrt-186): F averaged over the pixel, (fx0, fy0) its middle, the core a square
template<class T> OPT_HD T starWeight( const LensSystem& L, const PsfView& P, T kPsf, T lambda, T rhoCore, T fx0, T fy0,
		T fx, T fy, T rx, T ry, T pA, T jac, T area0
#ifdef OPT_PIXEL_SHARES
		, const double* sat = nullptr, const T* rect = nullptr
#endif
		){
	const T s = lambda * kPsf;
	T F, tail;
#ifdef OPT_PIXEL_SHARES
	if( sat ){
		F = psfPixelDensity<T>( P, sat, s, rect, fx, fy );
		tail = F - psfPixelDensity<T>( P, sat, s, rect, fx, fy, rhoCore );
	}
	else
#endif
	{
		const T ax = ( fx - fx0 ) / s, ay = ( fy - fy0 ) / s;
		if( ax * ax + ay * ay <= rhoCore * rhoCore ) return T( 0 );
		F = tail = psfDensity<T>( P, ax, ay ) / ( s * s );
	}
	if( !( tail > T( 0 ) ) ) return T( 0 );
	const T A = pupilArea<T>( L, fx, fy, rx, ry );		// 0: no camera ray comes this way
	return tail * filmWeight<T>( L, fx, fy, rx, ry ) / ( pA * jac / area0 + ( A > T( 0 ) ? F / A : T( 0 ) ) ) / (T)HERO_N;
}

// The camera ray sees an emitter directly at y (normal ny; relative to F.eye's origin), which starNee draws with
//  density pA per area: the RGB share of its radiance that is starNee's, out of the ray's wMis. The density is worked out
//  as starNee would come to this point, by its own search from the same start: what that does not find is all the camera's.
template<class T> OPT_HD void starSkip( const LensSystem& L, const LensFrame<T>& F, const StarTail<T>& S, V3<T> y, V3<T> ny, T pA, T* wSkip ){
	wSkip[0] = wSkip[1] = wSkip[2] = T( 0 );
	if( !( pA > T( 0 ) ) ) return;
	for( int k = 0; k < HERO_N; k++ ){
		const T* w = S.w + 3 * k;
		if( w[0] == T( 0 ) && w[1] == T( 0 ) && w[2] == T( 0 ) ) continue;
		const T* q = S.q + 4 * k;
		const T area0 = pupilArea<T>( L, S.x, S.y, q[2], q[3] );
		if( !( area0 > T( 0 ) ) ) continue;
		T fx, fy, jac;
		V3<T> ow, dw;
		if( !solveFilmFor<T>( L, F, y, ny, q[2], q[3], S.lambda[k], S.x, S.y, fx, fy, ow, dw, jac ) ) continue;
		if( ofabs( fx - q[0] ) + ofabs( fy - q[1] ) > T( 1e-3 ) * (T)L.filmHalfDiag ) continue;		// another ray through the same point
		const T share = mrt::lamp::share( pA * jac / area0, S.pc[k] );
		for( int c = 0; c < 3; c++ ) wSkip[c] += w[c] * share;
	}
}
#endif

///////////// mrt-92: veiling glare, the scatter PSF on the camera ray /////////////////
//
// Bloom and veiling glare are light scattered in the optics (the eye's cornea, lens and
// retina; a camera lens's glass, coatings and dust): the image of a point is a sharp
// core plus wide wings. The default model is the eye's PSF of Vos (1984) as Spencer,
// Shirley, Zimmerman and Greenberg use it ("Physically-Based Glare Effects for Digital
// Images", SIGGRAPH 1995), photopic, theta in degrees, per steradian:
//
//     PSF = 0.384 f0 + 0.478 f1 + 0.138 f2
//     f0 = 2.61e6 exp( -(theta / 0.02)^2 ),  f1 = 20.91 / (theta + 0.02)^3,
//     f2 = 72.37 / (theta + 0.02)^2
//
// (constants as quoted in Yoshida et al., "Brightness of the glare illusion", APGV 2008,
// eq. 3-5). f0 is 0.02 degrees wide, under a pixel: the unscattered core. The wings
// f1 + f2 are the scattered share. With probability F (`bloom`) a camera sample is
// scattered: the camera ray, as it leaves the optics into the scene, turns by an angle
// drawn from the wings (a table, traced_camera.cc buildGlareTable) about a uniform
// azimuth. The PSF integrates to 1, so the glare only moves light. It is grey (the
// same at every wavelength), so the camera's wavelengths ride the ray as before.
//
// The table: bins uniform in s = ln(1 + theta / a), a = 0.02 degrees in radians, out to
// 90 degrees; uniform in solid angle inside a bin, so a bin's density per steradian is
// its mass over its solid angle (constant, finite at theta = 0). Edges are kept as
// h = sin^2(theta / 2): cos theta = 1 - 2h stays exact in floats for tiny angles.

struct GlareView { const float* cdf; const float* h; const float* dens; int n; float a, ds; };

// sin^2(theta / 2) of the angle between unit vectors w0 and w (|w - w0| / 2)^2
template<class T> OPT_HD T glareHav( V3<T> w0, V3<T> w ){
	const V3<T> e = w - w0;
	return T( 0.25 ) * dot( e, e );
}

// the wings' density per steradian at the angle whose sin^2(theta / 2) is hv; 0 beyond
template<class T> OPT_HD T glarePdf( const GlareView& G, T hv ){
	if( !( hv < (T)G.h[G.n] ) ) return T( 0 );
	// theta from hv, then its bin in s (the bin edges' h decides at the boundaries)
	const T th = T( 2 ) * oasin( osqrt( hv > T( 0 ) ? hv : T( 0 ) ) );
	int i = (int)( olog1p( th / (T)G.a ) / (T)G.ds );
	if( i < 0 ) i = 0;
	if( i > G.n - 1 ) i = G.n - 1;
	if( i > 0 && hv < (T)G.h[i] ) i--;
	else if( i < G.n - 1 && hv >= (T)G.h[i + 1] ) i++;
	return (T)G.dens[i];
}

// a unit vector w at an angle drawn from the wings about the unit w0 by (u, v);
//  pdf: its density per steradian
template<class T> OPT_HD V3<T> glareScatter( const GlareView& G, V3<T> w0, T u, T v, T& pdf ){
	const int i = upperBin<T>( G.cdf, G.n, u );
	const T cw = (T)G.cdf[i + 1] - (T)G.cdf[i];
	T t = cw > T( 0 ) ? ( u - (T)G.cdf[i] ) / cw : T( 0.5 );
	t = t < T( 0 ) ? T( 0 ) : t > T( 1 ) ? T( 1 ) : t;
	const T hv = (T)G.h[i] + t * ( (T)G.h[i + 1] - (T)G.h[i] );
	pdf = (T)G.dens[i];
	const T c = T( 1 ) - T( 2 ) * hv, s = T( 2 ) * osqrt( hv * ( T( 1 ) - hv ) );
	// a basis about w0 (Duff et al., "Building an Orthonormal Basis, Revisited", JCGT 2017)
	const T sg = w0.z >= T( 0 ) ? T( 1 ) : T( -1 );
	const T a = T( -1 ) / ( sg + w0.z ), b = w0.x * w0.y * a;
	const V3<T> t1 = v3<T>( T( 1 ) + sg * w0.x * w0.x * a, sg * b, -sg * w0.x );
	const V3<T> t2 = v3<T>( b, sg + w0.y * w0.y * a, -w0.y );
	const T ph = T( 6.283185307179586 ) * v;
	return normalized( w0 * c + ( t1 * ocos( ph ) + t2 * osin( ph ) ) * s );
}

// The same turn (w0 to w, Rodrigues) applied to another vector x: the camera ray's
//  differentials follow the scattered ray
template<class T> OPT_HD V3<T> glareTurn( V3<T> w0, V3<T> w, V3<T> x ){
	const V3<T> k = v3<T>( w0.y * w.z - w0.z * w.y, w0.z * w.x - w0.x * w.z, w0.x * w.y - w0.y * w.x );
	const T c = dot( w0, w ), s2 = dot( k, k );
	if( !( s2 > T( 0 ) ) ) return x;
	const V3<T> kx = v3<T>( k.y * x.z - k.z * x.y, k.z * x.x - k.x * x.z, k.x * x.y - k.y * x.x );
	// x c + (k x x) + k (k . x)(1 - c) / |k|^2, with |k| = sin
	return x * c + kx + k * ( dot( k, x ) * ( T( 1 ) - c ) / s2 );
}

}	// namespace optics

#endif
