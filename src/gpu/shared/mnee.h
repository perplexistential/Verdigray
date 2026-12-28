// *****************************************************************************
//    file: gpu/shared/mnee.h
// purpose: Manifold next-event estimation (Hanika, Droske & Fascione 2015,
//          "Manifold Next Event Estimation", EGSR), the solver shared by the CPU
//          path tracer (path.cc) and the OptiX programs (programs.cu): traced
//          caustics, `caustics traced` (the default; `caustics photons` is the
//          photon map instead).
//
// A diffuse point x0 sees a light point y through a chain of k <= 2 smooth
// specular vertices (glass refractions, or one mirror reflection). The chain is
// a root of the constraint "the generalized half vector at each vertex is along
// its normal" (Jakob & Marschner 2012, "Manifold Exploration"):
//   reflection  h = wi + wo,  refraction  h = eta_b wi + eta_a wo,
// wi / wo the unit directions to the previous / next vertex and eta_b / eta_a the
// index on their sides. C = h's tangential part (2 numbers per vertex). Newton
// steps move the vertices in their tangent planes, and each step is projected
// back onto the surfaces by casting rays along the chain from x0 (Hanika et al.
// sec. 4), halving the step until |C| drops. The Jacobians, A = dC/d(chain) and
// B = dC/dy, are central differences in double: the normal moves with the
// vertex by its curvature (a sphere dp / r, a mesh's interpolated corner
// normals), so no per-shape second derivatives are written out.
//
// The chain's measure: dw0/dA_y = |cos theta1| / |x1 - x0|^2 |det (A^-1 B)_11|,
// the solid angle at x0 per unit area at y (y moves in its own tangent plane, so
// the light's cosine is inside it). The caller weighs it with Fresnel, Beer, the
// light and the pdf it drew y with.
//
// Rough glass (`blur`, the GGX dielectric; mrt-108, glossy SMS after Zeltner,
// Georgiev & Jakob 2020, sec. 5.3): each rough vertex has a microfacet normal m
// drawn once per estimate from D(m) (m.n) (sampleRoughM; the same m in all of the
// estimate's trials), fixed in the vertex's frame (frameRough, one smooth function
// of the normal). Its constraint is h = m instead of h along n, so the solved chain
// is a specular chain about the tilted normals and the measure above holds
// unchanged. The BSDF path (VNDF m, Fresnel's pick, G2/G1) is in expectation
// D(m) (m.n) dm times W = (1 - F(wo.m)) G2 (wo.m) / ((wo.n) (m.n)) (Walter et al.
// 2007); the caller weighs a rough vertex with W in place of 1 - F (roughG is
// W / (1 - F)), and no D or Jacobian of m is left over.
//
// Doubles on both sides: the solve is a few 4x4 systems per light sample, small
// next to the rays it casts, and floats cannot difference C to 1e-6.
// *****************************************************************************

#ifndef MRT_GPU_MNEE_H
#define MRT_GPU_MNEE_H

#include <math.h>
#include "layered_walk.h"

#if defined( __CUDACC__ )
#  define MRT_MN __host__ __device__ __forceinline__
//  inlined too: the OptiX programs call them once each, from one continuation callable
//  (mnee.cuh __continuation_callable__mnee), where a noinline solver with its rays
//  made the JIT run for more than 15 minutes
#  define MRT_MN_CALL __host__ __device__ __forceinline__
#else
#  define MRT_MN inline
#  define MRT_MN_CALL inline
#endif

namespace mrt {
namespace mnee {

enum { MAXV = 2 };		// specular vertices in a chain

// solverTakes: the lamp's solid angle at the glass above which a bounce finds it at less
//  cost than the solver, and the most (radians) light turns in two refractions at n 1.5.
//  Measured (mrt-156), the solver's variance x time over the bounce's: Cornell box 12 at
//  0.049 sr, 3.7 at 0.012, 1.1 at 0.003; a ball over a floor 12 at 0.002
const float LAMP_SR = 0.003f, MAX_TURN = 1.68f;

struct D3 { double x, y, z; };
MRT_MN D3 d3( double x, double y, double z ){ D3 r; r.x = x; r.y = y; r.z = z; return r; }
MRT_MN D3 operator+( const D3& a, const D3& b ){ return d3( a.x + b.x, a.y + b.y, a.z + b.z ); }
MRT_MN D3 operator-( const D3& a, const D3& b ){ return d3( a.x - b.x, a.y - b.y, a.z - b.z ); }
MRT_MN D3 operator*( const D3& a, double s ){ return d3( a.x * s, a.y * s, a.z * s ); }
MRT_MN double dot( const D3& a, const D3& b ){ return a.x * b.x + a.y * b.y + a.z * b.z; }
MRT_MN D3 cross( const D3& a, const D3& b ){
	return d3( a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x );
}
MRT_MN double len( const D3& a ){ return sqrt( dot( a, a ) ); }
MRT_MN D3 unit( const D3& a ){ double l = len( a ); return l > 0.0 ? a * ( 1.0 / l ) : a; }

// the surface around a vertex, enough to move along it to first order
struct Shape {
	int kind = 0;		// 0: flat (n fixed), 1: sphere, 2: triangle with corner normals
	D3 c{ 0, 0, 0 };	// sphere: n = (p - c) / r
	double r = 0.0;
	D3 q0{ 0, 0, 0 }, e1{ 0, 0, 0 }, e2{ 0, 0, 0 };	// triangle: corner 0 and the edges to 1, 2
	D3 n0{ 0, 0, 0 }, n1{ 0, 0, 0 }, n2{ 0, 0, 0 };	// its corner normals
	double sgn = 1.0;	// the side the interpolated normal is turned to (as the hit turns it)
};

struct Vtx {
	D3 p, n;			// position, unit shading normal as the hit gives it
	Shape sh;
	double ior = 0.0;	// > 0: refracts (glass, liquid); 0: a mirror
	bool entering = true;	// refraction: the chain, followed from x0, goes into the medium here (by the true face, mrt-193)
	bool facing = true;		// mrt-193: and it comes in on n's side (they differ between a blended n and the true face)
	D3 s, t;			// tangent frame (the solver's)
	// mrt-108, rough glass: GGX alpha (> 0: rough) and the microfacet normal's
	//  components along s, t (it faces the incoming side: facing ? n : -n)
	double alpha = 0.0, ms = 0.0, mt = 0.0;
};

// mrt-193: the true face under the unit shading normal n at a vertex of shape sh, turned to n's
//  side (lamp::glassWay); false: n is it (flat, a sphere)
MRT_MN bool trueFace( const Shape& sh, const D3& n, D3& g ){
	if( sh.kind != 2 ) return false;
	g = cross( sh.e1, sh.e2 );
	const double l = len( g );
	if( !( l > 0.0 ) ) return false;
	g = g * ( dot( g, n ) < 0.0 ? -1.0 / l : 1.0 / l );
	return true;
}
// is n blended over the true face g? (bit for bit: a flat face's n is its g, mneeHitD)
MRT_MN bool blendedOver( const D3& n, const D3& g ){ return n.x != g.x || n.y != g.y || n.z != g.z; }
// which side of the vertex a direction w is on (< 0: going in): by the true face (or n)
MRT_MN double faceSide( const Shape& sh, const D3& n, const D3& w ){
	D3 g;
	return trueFace( sh, n, g ) ? dot( w, g ) : dot( w, n );
}

// dn for a move dp in the tangent plane at p
MRT_MN D3 normalMove( const Shape& sh, const D3& p, const D3& dp ){
	if( sh.kind == 1 )
		return dp * ( 1.0 / sh.r );
	if( sh.kind == 2 ){
		const double d11 = dot( sh.e1, sh.e1 ), d12 = dot( sh.e1, sh.e2 ), d22 = dot( sh.e2, sh.e2 );
		const double den = d11 * d22 - d12 * d12;
		if( !( fabs( den ) > 1e-300 ) ) return d3( 0, 0, 0 );
		// barycentric gradients: g1.e1 = 1, g1.e2 = 0; g2.e1 = 0, g2.e2 = 1
		const D3 g1 = ( sh.e1 * d22 - sh.e2 * d12 ) * ( 1.0 / den );
		const D3 g2 = ( sh.e2 * d11 - sh.e1 * d12 ) * ( 1.0 / den );
		const D3 w = p - sh.q0;
		const double w1 = dot( w, g1 ), w2 = dot( w, g2 ), w0 = 1.0 - w1 - w2;
		const D3 sn = sh.n0 * w0 + sh.n1 * w1 + sh.n2 * w2;
		const double l = len( sn );
		if( !( l > 1e-12 ) ) return d3( 0, 0, 0 );
		const D3 nn = sn * ( 1.0 / l );
		const D3 dsn = ( sh.n1 - sh.n0 ) * dot( g1, dp ) + ( sh.n2 - sh.n0 ) * dot( g2, dp );
		return ( dsn - nn * dot( nn, dsn ) ) * ( sh.sgn / l );
	}
	return d3( 0, 0, 0 );
}

MRT_MN void frameOf( const D3& n, D3& s, D3& t ){
	const D3 a = fabs( n.x ) > 0.9 ? d3( 0, 1, 0 ) : d3( 1, 0, 0 );
	s = unit( cross( a, n ) );
	t = cross( n, s );
}

// a rough vertex's frame: m is fixed in it, so the solve and the Jacobians (which
//  move the vertex) must see the same smooth function of n. One fixed axis, off
//  the coordinate planes: singular only at n = +-a
MRT_MN void frameRough( const D3& n, D3& s, D3& t ){
	const D3 a = d3( 0.3302842108, 0.5432510036, 0.7718747873 );
	s = unit( cross( a, n ) );
	t = cross( n, s );
}
MRT_MN void vtxFrame( Vtx& v ){
	if( v.alpha > 0.0 ) frameRough( v.n, v.s, v.t );
	else frameOf( v.n, v.s, v.t );
}

// m ~ D(m) (m.n) for GGX alpha (u in [0,1)): its components along s, t
MRT_MN void sampleRoughM( double alpha, double u, double v, double& ms, double& mt ){
	const double t2 = alpha * alpha * u / ( 1.0 - u );
	const double ct = 1.0 / sqrt( 1.0 + t2 ), st = sqrt( t2 ) * ct, ph = 6.283185307179586 * v;
#if defined( __CUDA_ARCH__ )
	// float sincosf on the device: libdevice's double sin/cos segfaults the driver's
	//  OptiX compiler (libnvidia-gpucomp, optixModuleCreate; mrt-100 166ef83, mrt-108)
	float sf, cf;
	sincosf( (float)ph, &sf, &cf );
	ms = st * (double)cf;
	mt = st * (double)sf;
#else
	ms = st * cos( ph );
	mt = st * sin( ph );
#endif
}

// a rough vertex's microfacet normal (world): on the incoming side
MRT_MN D3 roughM( const Vtx& v ){
	const D3 nn = v.facing ? v.n : v.n * -1.0;
	const double mz2 = 1.0 - v.ms * v.ms - v.mt * v.mt;
	return v.s * v.ms + v.t * v.mt + nn * sqrt( mz2 > 0.0 ? mz2 : 0.0 );
}

MRT_MN double roughLambda( double z, double alpha ){
	const double z2 = z * z;
	if( !( z2 > 0.0 ) ) return 1e30;
	const double a2t2 = alpha * alpha * ( z2 < 1.0 ? 1.0 - z2 : 0.0 ) / z2;
	return 0.5 * ( sqrt( 1.0 + a2t2 ) - 1.0 );
}

// a rough vertex's weight W / (1 - F(wo.m)) (see the top): G2 (wo.m) / ((wo.n) (m.n)),
//  wo / wi the unit directions to the previous / next vertex; 0 unless wo is above
//  m and the macro surface and wi below both (a refraction through m). facets: `--blur-facets on`, the masking of all the other
//  makers there (facets.h throughBoth, its 1 + Lo taken out again); off: Walter's, as before (it goes with the switch)
MRT_MN double roughG( const Vtx& v, const D3& wo, const D3& wi, bool facets ){
	const D3 nn = v.facing ? v.n : v.n * -1.0, m = roughM( v );
	const double om = dot( wo, m ), on = dot( wo, nn ), mnn = dot( m, nn );
	if( !( om > 0.0 && on > 0.0 && mnn > 0.0 && dot( wi, m ) < 0.0 && dot( wi, nn ) < 0.0 ) ) return 0.0;
	const double Lo = roughLambda( on, v.alpha ), Li = roughLambda( dot( wi, nn ), v.alpha );
	const double G2 = facets ? lw::throughBoth( Lo, Li ) / ( 1.0 + Lo ) : 1.0 / ( 1.0 + Lo + Li );
	return G2 * om / ( on * mnn );
}

// the constraint at one vertex (position p, normal n, frame s t) between a and b
MRT_MN bool halfC( const Vtx& v, const D3& p, const D3& n, const D3& s, const D3& t,
		const D3& a, const D3& b, double* c ){
	const D3 wi = unit( a - p ), wo = unit( b - p );
	D3 h;
	if( v.ior <= 0.0 )
		h = wi + wo;
	else{
		const double eb = v.entering ? 1.0 : v.ior, ea = v.entering ? v.ior : 1.0;
		h = wi * eb + wo * ea;
	}
	const double l = len( h );
	if( !( l > 1e-12 ) ) return false;
	h = h * ( 1.0 / l );
	if( v.alpha > 0.0 ){		// rough: h = m, m on the incoming side
		if( dot( h, n ) * ( v.facing ? 1.0 : -1.0 ) < 0.0 ) h = h * -1.0;
		c[0] = dot( h, s ) - v.ms;
		c[1] = dot( h, t ) - v.mt;
		return true;
	}
	c[0] = dot( h, s );
	c[1] = dot( h, t );
	return true;
}

// C for the whole chain; parameter j (< k: vertex j, == k: the light point y,
//  < 0: none) moved by (du, dv) in its tangent plane (y's: ys, yt)
MRT_MN bool evalC( const Vtx* v, int k, const D3& x0, const D3& y, int j, double du, double dv,
		const D3& ys, const D3& yt, double* C ){
	D3 P[MAXV + 2], N[MAXV], S[MAXV], T[MAXV];
	P[0] = x0;
	P[k + 1] = y;
	for( int i = 0; i < k; i++ ){ P[i + 1] = v[i].p;  N[i] = v[i].n;  S[i] = v[i].s;  T[i] = v[i].t; }
	if( j >= 0 && j < k ){
		const D3 dp = v[j].s * du + v[j].t * dv;
		P[j + 1] = P[j + 1] + dp;
		const D3 n2 = unit( v[j].n + normalMove( v[j].sh, v[j].p, dp ) );
		N[j] = n2;
		if( v[j].alpha > 0.0 )
			frameRough( n2, S[j], T[j] );
		else{
			const D3 s2 = unit( v[j].s - n2 * dot( n2, v[j].s ) );
			S[j] = s2;  T[j] = cross( n2, s2 );
		}
	}
	else if( j == k )
		P[k + 1] = y + ys * du + yt * dv;
	for( int i = 0; i < k; i++ )
		if( !halfC( v[i], P[i + 1], N[i], S[i], T[i], P[i], P[i + 2], C + 2 * i ) )
			return false;
	return true;
}

// A x = b for an n x n A (n <= 4), nrhs right-hand sides in b (row-major n x nrhs).
//  Partial pivoting; false when singular
MRT_MN bool linSolve( double* A, int n, double* b, int nrhs ){
	for( int c = 0; c < n; c++ ){
		int pr = c;
		for( int r = c + 1; r < n; r++ )
			if( fabs( A[r * n + c] ) > fabs( A[pr * n + c] ) ) pr = r;
		if( !( fabs( A[pr * n + c] ) > 1e-300 ) ) return false;
		if( pr != c ){
			for( int q = 0; q < n; q++ ){ double tmp = A[c * n + q];  A[c * n + q] = A[pr * n + q];  A[pr * n + q] = tmp; }
			for( int q = 0; q < nrhs; q++ ){ double tmp = b[c * nrhs + q];  b[c * nrhs + q] = b[pr * nrhs + q];  b[pr * nrhs + q] = tmp; }
		}
		for( int r = c + 1; r < n; r++ ){
			const double f = A[r * n + c] / A[c * n + c];
			for( int q = c; q < n; q++ ) A[r * n + q] -= f * A[c * n + q];
			for( int q = 0; q < nrhs; q++ ) b[r * nrhs + q] -= f * b[c * nrhs + q];
		}
	}
	for( int c = n - 1; c >= 0; c-- )
		for( int q = 0; q < nrhs; q++ ){
			double s = b[c * nrhs + q];
			for( int r = c + 1; r < n; r++ ) s -= A[c * n + r] * b[r * nrhs + q];
			b[c * nrhs + q] = s / A[c * n + c];
		}
	return true;
}

// dC/d(parameter j) by central differences, into column col of M (m columns)
MRT_MN bool diffColumn( const Vtx* v, int k, const D3& x0, const D3& y, int j, int axis, double eps,
		const D3& ys, const D3& yt, double* M, int m, int col ){
	double Cp[2 * MAXV], Cm[2 * MAXV];
	const double du = axis == 0 ? eps : 0.0, dv = axis == 1 ? eps : 0.0;
	if( !evalC( v, k, x0, y, j, du, dv, ys, yt, Cp ) ) return false;
	if( !evalC( v, k, x0, y, j, -du, -dv, ys, yt, Cm ) ) return false;
	for( int r = 0; r < 2 * k; r++ )
		M[r * m + col] = ( Cp[r] - Cm[r] ) / ( 2.0 * eps );
	return true;
}

MRT_MN bool jacobian( const Vtx* v, int k, const D3& x0, const D3& y, double eps, double* A ){
	const D3 z = d3( 0, 0, 0 );
	for( int c = 0; c < 2 * k; c++ )
		if( !diffColumn( v, k, x0, y, c / 2, c % 2, eps, z, z, A, 2 * k, c ) ) return false;
	return true;
}

MRT_MN double maxAbs( const double* C, int n ){
	double e = 0.0;
	for( int i = 0; i < n; i++ ) e = fabs( C[i] ) > e ? fabs( C[i] ) : e;
	return e;
}

// Newton from the seed chain v[0..k-1] (positions, normals and shapes from rays).
//  tr.project( i, o, target, v ) casts a ray from o toward target and, if the first
//  thing it meets is the surface vertex i must stay on, fills v.p, v.n, v.sh.
//  scale: the chain's size (the finite-difference step is 1e-6 of it)
template<class Tracer>
MRT_MN_CALL bool solve( Vtx* v, int k, const D3& x0, const D3& y, double scale, Tracer& tr,
		double tol = 1e-7, int maxIter = 24 ){
	const double eps = 1e-6 * scale;
	for( int i = 0; i < k; i++ ) vtxFrame( v[i] );
	const D3 z = d3( 0, 0, 0 );
	double C[2 * MAXV];
	if( !evalC( v, k, x0, y, -1, 0, 0, z, z, C ) ) return false;
	double err = maxAbs( C, 2 * k );
	for( int it = 0; it < maxIter; it++ ){
		if( err < tol ) return true;
		double A[4 * MAXV * MAXV], dx[2 * MAXV];
		if( !jacobian( v, k, x0, y, eps, A ) ) return false;
		for( int r = 0; r < 2 * k; r++ ) dx[r] = -C[r];
		if( !linSolve( A, 2 * k, dx, 1 ) ) return false;
		double beta = 1.0;
		for( ;; ){
			Vtx nv[MAXV];
			bool ok = true;
			D3 o = x0;
			for( int i = 0; i < k && ok; i++ ){
				nv[i] = v[i];
				const D3 target = v[i].p + v[i].s * ( beta * dx[2 * i] ) + v[i].t * ( beta * dx[2 * i + 1] );
				ok = tr.project( i, o, target, nv[i] );
				if( ok ){ vtxFrame( nv[i] );  o = nv[i].p; }
			}
			double C2[2 * MAXV];
			if( ok && evalC( nv, k, x0, y, -1, 0, 0, z, z, C2 ) && maxAbs( C2, 2 * k ) < err ){
				for( int i = 0; i < k; i++ ) v[i] = nv[i];
				for( int r = 0; r < 2 * k; r++ ) C[r] = C2[r];
				err = maxAbs( C, 2 * k );
				break;
			}
			beta *= 0.5;
			if( beta < 1.0 / 1024.0 ) return false;
		}
	}
	return err < tol;
}

// dw0/dA_y of a solved chain: y moves in the plane (ys, yt)
MRT_MN_CALL bool measure( const Vtx* v, int k, const D3& x0, const D3& y, const D3& ys, const D3& yt,
		double scale, double& dwdA ){
	const double eps = 1e-6 * scale;
	double A[4 * MAXV * MAXV], B[2 * MAXV * 2];
	if( !jacobian( v, k, x0, y, eps, A ) ) return false;
	if( !diffColumn( v, k, x0, y, k, 0, eps, ys, yt, B, 2, 0 ) ) return false;
	if( !diffColumn( v, k, x0, y, k, 1, eps, ys, yt, B, 2, 1 ) ) return false;
	if( !linSolve( A, 2 * k, B, 2 ) ) return false;		// B <- A^-1 B: dx_i / dy = -B
	const double det = B[0] * B[3] - B[1] * B[2];
	const D3 w = v[0].p - x0;
	const double d2 = dot( w, w );
	if( !( d2 > 0.0 ) ) return false;
	const double cos1 = fabs( dot( v[0].n, w ) ) / sqrt( d2 );
	dwdA = cos1 / d2 * fabs( det );
	return dwdA > 0.0 && dwdA < 1e300;
}

// mrt-156: does the solver look for chains from x0 (normal ns) to the light point y that
//  start on the glass object in the sphere (c, r), one of K? From geometry alone, and the
//  same question is asked twice: by the solver before it seeds, and when a bounce from x0
//  reaches y through that object. What one does not take the other keeps, so each chain is
//  counted once, provided the bounce can keep it: the callers (mneeTakes) give the solver
//  everything where no bounce follows. area: the lamp's; 0: no bounce gives this light
//  exactly (a point light; `geometry off`, a disc to a bounce and a sphere to the solver),
//  so only the test that loses nothing is made
template<class V>
MRT_MN bool solverTakes( const V& x0, const V& ns, const V& y, const V& c, float r, int K, float area ){
	const float ax = (float)( c.x - x0.x ), ay = (float)( c.y - x0.y ), az = (float)( c.z - x0.z );
	if( ax * (float)ns.x + ay * (float)ns.y + az * (float)ns.z < -r ) return false;		// all of it below x0's horizon
	if( !( area > 0.0f ) ) return true;
	const float bx = (float)( y.x - c.x ), by = (float)( y.y - c.y ), bz = (float)( y.z - c.z );
	const float a2 = ax * ax + ay * ay + az * az, b2 = bx * bx + by * by + bz * bz, r2 = r * r;
	// a lamp that is large from the glass: a bounce hits it often enough. The solver's
	//  variance grows with K (it picks one object), the bounce's with 1 / solid angle
	const float bm2 = b2 > r2 ? b2 : r2;
	if( area * (float)K > LAMP_SR * bm2 ) return false;
	if( a2 <= r2 || b2 <= r2 ) return true;
	// how far the light must turn at the object at least: the angle at c, less what the
	//  sphere's size gives. Two refractions at n 1.5 turn it by 96 degrees at most
	const float cosT = ( ax * bx + ay * by + az * bz ) / sqrtf( a2 * b2 );
	const float turn = acosf( cosT < -1.0f ? -1.0f : cosT > 1.0f ? 1.0f : cosT ) - asinf( r / sqrtf( a2 ) ) - asinf( r / sqrtf( b2 ) );
	return turn < MAX_TURN;
}

}	// namespace mnee
}	// namespace mrt

#endif
