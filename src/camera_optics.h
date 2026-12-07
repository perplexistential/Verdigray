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
struct LensElement {
	float radius, thickness, nd, abbe, apRadius;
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
		else if( !intersectSphere<T>( (T)e.radius, z + (T)e.radius, o, d, t, n ) ) return false;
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

// pbrt-v4 SampleExitPupil: a point on the rear element's plane for film point (fx, fy),
//  from (u, v); area: of the bounds it was drawn from
template<class T> OPT_HD V3<T> sampleExitPupil( const LensSystem& L, T fx, T fy, T u, T v, T& area ){
	const T r = osqrt( fx * fx + fy * fy );
	int bin = (int)( r / (T)L.filmHalfDiag * (T)PUPIL_BINS );
	if( bin > PUPIL_BINS - 1 ) bin = PUPIL_BINS - 1;
	const float* b = L.pupil[bin];
	area = ( (T)b[2] - (T)b[0] ) * ( (T)b[3] - (T)b[1] );
	const T px = (T)b[0] + u * ( (T)b[2] - (T)b[0] ), py = (T)b[1] + v * ( (T)b[3] - (T)b[1] );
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
// traced back through the glass at l_k (pbrt-v4 TraceLensesFromScene); J is taken by
// central differences of the forward trace. Where l_k's start is outside the pixel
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
		else if( !intersectSphere<T>( (T)e.radius, z + (T)e.radius, o, d, t, n ) ) return false;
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
	int bin = (int)( r / (T)L.filmHalfDiag * (T)PUPIL_BINS );
	if( bin > PUPIL_BINS - 1 ) bin = PUPIL_BINS - 1;
	const float* b = L.pupil[bin];
	const T s = r != T( 0 ) ? fy / r : T( 0 ), c = r != T( 0 ) ? fx / r : T( 1 );
	const T bx = c * px + s * py, by = -s * px + c * py;		// sampleExitPupil's rotation, undone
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

enum { HERO_N = 4 };
// the stars' core radius, lambda / D: beyond it, camera next-event estimation (starNee)
//  takes the PSF's tail for directly seen emitters
enum { STAR_CORE = 3 };

// The hero's wavelength u and the others: u + k / 4, wrapped (pbrt-v4 SampleVisible)
template<class T> OPT_HD T heroU( T u, int k ){
	T x = u + (T)k / (T)HERO_N;
	return x >= T( 1 ) ? x - T( 1 ) : x;
}

// One camera sample through the traced lens with four wavelengths (see above).
//  In: the pixel's film point (fx0, fy0) mm; rect: the pixel on the film (x0, y0,
//  x1, y1) mm, used without diffraction; psf: the diffraction table or null, kPsf
//  film mm per (lambda / D) per nm; lambda[4] (the hero first) and lbeta[4 x 3],
//  each wavelength's RGB weight / pdf; (u, v) the exit pupil sample, (su, sv) the PSF's.
//  Out: the hero's ray (lens space); weight: pbrt's G x area at the hero (a spectral
//  scene's single wavelength); wHero = weight x lbeta[0]; wMis the four wavelengths'
//  combined RGB weight. false: the glass blocks the hero's ray.
//  rhoCore > 0 (with psf; the stars, starNee below): wSkip is the share of wMis for the
//  radiance of an emitter the ray sees directly, from wavelengths whose PSF draw is in
//  the tail (beyond rhoCore lambda / D) with the rear-plane point inside the pixel point's
//  exit pupil bounds: starNee estimates that part, so the caller takes it out here.
template<class T> OPT_HD bool heroLens( const LensSystem& L, const PsfView* psf, T kPsf, T fx0, T fy0, const T* rect,
		const T* lambda, const T* lbeta, T u, T v, T su, T sv, V3<T>& o, V3<T>& d, T& weight, T* wHero, T* wMis,
		T rhoCore = T( 0 ), T* wSkip = nullptr ){
	if( wSkip ) wSkip[0] = wSkip[1] = wSkip[2] = T( 0 );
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
	T den = 0, num[3] = { 0, 0, 0 }, skip[3] = { 0, 0, 0 };
	bool heroIn = false;		// the hero's own term counted (its Jacobian can fail near a rim)
	for( int k = 0; k < HERO_N; k++ ){
		T q[4], F, A, sk2 = 0;
		if( k == 0 ){
			q[0] = fx;  q[1] = fy;  q[2] = pR.x;  q[3] = pR.y;  A = area;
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
		const T J = rayJacobian<T>( L, q[0], q[1], q[2], q[3], lambda[k] );
		if( !( J > T( 0 ) ) ) continue;
		den += F / ( A * J );
		if( k == 0 ) heroIn = true;
		const T g = F * filmWeight<T>( L, q[0], q[1], q[2], q[3] ) / J;
		for( int c = 0; c < 3; c++ ) num[c] += g * lbeta[3 * k + c];
		if( wSkip && rhoCore > T( 0 ) && sk2 > rhoCore * rhoCore && pupilArea<T>( L, fx0, fy0, q[2], q[3] ) > T( 0 ) )
			for( int c = 0; c < 3; c++ ) skip[c] += g * lbeta[3 * k + c];
	}
	// without the hero's term the others alone would drop its share: the hero alone
	if( den > T( 0 ) && heroIn )
		for( int c = 0; c < 3; c++ ){
			wMis[c] = num[c] / den;
			if( wSkip ) wSkip[c] = skip[c] / den;
		}
	else if( wSkip && rhoCore > T( 0 ) && psf && sx * sx + sy * sy > rhoCore * rhoCore
			&& pupilArea<T>( L, fx0, fy0, pR.x, pR.y ) > T( 0 ) )
		for( int c = 0; c < 3; c++ ) wSkip[c] = wHero[c];
	return true;
}

// The thin lens (or pinhole) with diffraction: the lens is the same at every
//  wavelength, only the PSF's scale differs. The film offset (dx, dy) is drawn at
//  the hero's scale (kPsf: film units per (lambda / D) per nm); the weights are the
//  balance heuristic over the four scales. wHero = lbeta[0].
template<class T> OPT_HD void heroPsf( const PsfView& P, T kPsf, const T* lambda, const T* lbeta, T su, T sv,
		T& dx, T& dy, T* wHero, T* wMis ){
	T sx, sy;
	samplePsf<T>( P.row, P.col, P.n, P.perUnit, su, sv, sx, sy );
	dx = sx * lambda[0] * kPsf;  dy = sy * lambda[0] * kPsf;
	T den = 0, num[3] = { 0, 0, 0 };
	for( int k = 0; k < HERO_N; k++ ){
		const T s = lambda[k] * kPsf;
		const T F = psfDensity<T>( P, dx / s, dy / s ) / ( s * s );
		den += F;
		for( int c = 0; c < 3; c++ ) num[c] += F * lbeta[3 * k + c];
	}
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
// The two techniques split the integral without overlap: starNee takes the tail of
// the PSF (beyond rhoCore lambda / D), for a lamp seen directly, with pr inside the
// pixel point's bounds; the camera ray (heroLens's wSkip) takes everything else.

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

// The PSF tail's weight for one wavelength once solveFilmFor has found (fx, fy):
//  PSF density on the film (per mm^2) if the offset from (fx0, fy0) is in the tail, else 0
template<class T> OPT_HD T psfTail( const PsfView& P, T kPsf, T lambda, T rhoCore, T fx0, T fy0, T fx, T fy ){
	const T s = lambda * kPsf, ax = ( fx - fx0 ) / s, ay = ( fy - fy0 ) / s;
	if( ax * ax + ay * ay <= rhoCore * rhoCore ) return T( 0 );
	return psfDensity<T>( P, ax, ay ) / ( s * s );
}

}	// namespace optics

#endif
