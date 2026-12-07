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
//  parameters). Built by camera_optics.cc.
struct LensSystem {
	int   count = 0;					// interfaces
	LensElement e[MAX_ELEMENTS];
	int   stopIndex = -1;
	float stopRadius = 0;				// the stop's (circum)radius in use: the f-number
	int   blades = 0;					// >= 3: the stop is a regular polygon
	float bladeRot = 0;					// radians
	float filmHalfDiag = 0;				// mm
	float filmHalfX = 0, filmHalfY = 0;	// mm
	float pupil[PUPIL_BINS][4];			// exit pupil bounds on the rear element's plane, per film radius
	float rearZ = 0;					// film to rear element (mm): e[count-1].thickness
	float frontZ = 0;					// film to front element: the sum of thicknesses
	float pupilZ = 0;					// lens-space z of the entrance pupil (the scene's eye)
	float weightNorm = 1;				// 1 / the film centre's mean weight: the centre is as bright as a pinhole's
	float mmPerUnit = 1000;				// lens_units: millimetres per scene unit
};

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
template<class T> OPT_HD bool traceFromFilm( const LensSystem& L, V3<T> o, V3<T> d, T lambda, V3<T>& oOut, V3<T>& dOut ){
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
		if( stop ){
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

}	// namespace optics

#endif
