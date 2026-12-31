// *****************************************************************************
//    file: gpu/shared/layered_walk.h
// purpose: Traced layered materials (mrt-97, traced audit #30): light refracts
//          into a clear coat (or a plastic's skin), bounces between the coat
//          and what is under it, and refracts out, estimated by a random walk
//          per evaluation. Shared by the CPU (path.cc, in doubles) and the GPU
//          (gpu/shared/bsdf.h, in floats): no CUDA headers, as sss_walk.h.
//
// The walk is pbrt-v4's LayeredBxDF (Pharr, Jakob & Humphreys, "Physically Based
// Rendering", 4th ed., section 14.3, layeredbxdf.h), which implements the
// position-free Monte Carlo of Guo, Hasan, Yan & Zhao, "Position-Free Monte Carlo
// Simulation for Arbitrary Layered BSDFs" (SIGGRAPH Asia 2018): f, Sample_f and
// PDF, one sample, at most MAX_DEPTH interface events, Russian roulette after 3, MIS
// (power heuristic) between the bottom's sampled direction and the exit through
// the top. The layer is clear: no medium, Tr = 1 (pbrt's CoatedDiffuse defaults to
// thickness 0.01, i.e. a little absorption; ours has none, so a white base under a
// coat reflects all the light).
// Deviations: MAX_DEPTH is 32, not 10 (see there); f's exit-through-the-top MIS
// weight uses the density of the inside direction given wi (see there), which
// makes f and Sample_f agree; PDF's single-reflection term is the pdf with which Sample_f
// actually reflects off the top (times the Fresnel pick), where pbrt-v4 uses the
// reflection-only pdf; PDF only feeds MIS weights either way.
//
// The top is pbrt-v4's rough DielectricBxDF (section 9.7.2): GGX (Walter et al.
// 2007) with visible-normal sampling (Heitz 2018), the generalized half vector for
// transmission, and the 1 / eta^2 radiance scaling in Radiance mode (f's exit
// sample uses Importance mode, as pbrt). Its Fresnel can be RGB: a thin film
// (thin_film.h) on the top interface gives R(cos) per channel; seen from inside,
// the film's R is read at the outside angle (a lossless film reflects alike from
// both sides). Reflect/transmit is picked by the mean.
//
// The bottom is a Lambertian (`plastic`, or a Phong colour under a clearcoat) or a
// GGX conductor with Schlick's F0 (a metal under a clearcoat).
//
// Coated, the material of one path vertex: a clearcoat of strength W covers W of
// the surface (W x the coated stack + (1 - W) x the uncoated base); the uncoated
// base is a Lambertian, the plastic stack (pbrt's CoatedDiffuse), or the bare GGX
// metal (microfacet.h, its film if any). A sheen (principled.h's Charlie lobe)
// sits on top, scaling what is under it by 1 - its albedo (KHR_materials_sheen):
// it has no interface to refract through.
//
// A matt body under a clear skin needs no walk (mrt-209): what it gives back is worked out, the walk's own mean without its noise (Through,
// below). The walk is for a metal under a coat, a film on the skin and a skin brushed in one direction.
//
// Random numbers inside a walk come from a PCG32 seeded by hashing the directions
// (and Sample_f's sample point), as pbrt-v4 seeds its RNG, so an image does not
// depend on thread scheduling.
// *****************************************************************************

#ifndef MRT_GPU_LAYERED_WALK_H
#define MRT_GPU_LAYERED_WALK_H

#include <math.h>
#include <stdint.h>

#if defined( __CUDACC__ )
#  define MRT_LW __host__ __device__ __forceinline__
#  define MRT_LW_CALL __host__ __device__ __noinline__
#else
#  define MRT_LW inline
#  define MRT_LW_CALL inline
#endif

namespace mrt {
namespace lw {

// pbrt-v4's CoatedDiffuse / CoatedConductor default is 10; at 10 a white Lambertian
// under a smooth 1.5 coat reflects 0.927 (the light trapped by total internal
// reflection is cut off), at 32 it reflects 0.9997 (host furnace test, mrt-97).
constexpr int MAX_DEPTH = 32;

template< class R > struct V3 { R x, y, z; };
template< class R > MRT_LW V3<R> v3( R x, R y, R z ){ V3<R> v; v.x = x; v.y = y; v.z = z; return v; }
template< class R > MRT_LW V3<R> v3s( R s ){ return v3( s, s, s ); }
template< class R > MRT_LW V3<R> operator+( V3<R> a, V3<R> b ){ return v3( a.x + b.x, a.y + b.y, a.z + b.z ); }
template< class R > MRT_LW V3<R> operator-( V3<R> a, V3<R> b ){ return v3( a.x - b.x, a.y - b.y, a.z - b.z ); }
template< class R > MRT_LW V3<R> operator-( V3<R> a ){ return v3( -a.x, -a.y, -a.z ); }
template< class R > MRT_LW V3<R> operator*( V3<R> a, R s ){ return v3( a.x * s, a.y * s, a.z * s ); }
template< class R > MRT_LW V3<R> mulv( V3<R> a, V3<R> b ){ return v3( a.x * b.x, a.y * b.y, a.z * b.z ); }
template< class R > MRT_LW R dotv( V3<R> a, V3<R> b ){ return a.x * b.x + a.y * b.y + a.z * b.z; }
template< class R > MRT_LW R maxc( V3<R> a ){ return a.x > a.y ? ( a.x > a.z ? a.x : a.z ) : ( a.y > a.z ? a.y : a.z ); }
template< class R > MRT_LW R meanc( V3<R> a ){ return ( a.x + a.y + a.z ) / R( 3 ); }
template< class R > MRT_LW bool zero( V3<R> a ){ return !( a.x > R( 0 ) || a.y > R( 0 ) || a.z > R( 0 ) ); }
template< class R > MRT_LW R absr( R x ){ return x < R( 0 ) ? -x : x; }
template< class R > MRT_LW R maxr( R a, R b ){ return a > b ? a : b; }
template< class R > MRT_LW R sqr( R x ){ return x * x; }
template< class R > MRT_LW V3<R> normalizev( V3<R> a ){
	const R l = sqrt( dotv( a, a ) );
	return l > R( 0 ) ? a * ( R( 1 ) / l ) : a;
}
template< class R > MRT_LW R pi(){ return R( 3.14159265358979323846 ); }
template< class R > MRT_LW R power( R a, R b ){ const R a2 = a * a, b2 = b * b; return a2 + b2 > R( 0 ) ? a2 / ( a2 + b2 ) : R( 0 ); }

//////////// a small deterministic RNG (PCG32, O'Neill 2014) ////////////
struct Rng {
	uint64_t s;
	MRT_LW uint32_t next( void ){
		const uint64_t old = s;
		s = old * 6364136223846793005ULL + 1442695040888963407ULL;
		const uint32_t xs = (uint32_t)( ( ( old >> 18u ) ^ old ) >> 27u );
		const uint32_t rot = (uint32_t)( old >> 59u );
		return ( xs >> rot ) | ( xs << ( ( 0u - rot ) & 31u ) );
	}
	template< class R > MRT_LW R uniform( void ){ return R( next() >> 8 ) * R( 1.0 / 16777216.0 ); }
};
MRT_LW uint64_t mix64( uint64_t z ){		// splitmix64's finaliser
	z = ( z ^ ( z >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
	z = ( z ^ ( z >> 27 ) ) * 0x94d049bb133111ebULL;
	return z ^ ( z >> 31 );
}
template< class R > MRT_LW uint64_t hashR( uint64_t h, R x ){
	return mix64( h ^ (uint64_t)(int64_t)( x * R( 1048576 ) ) );
}
template< class R > MRT_LW uint64_t hashV( uint64_t h, V3<R> v ){
	return hashR( hashR( hashR( h, v.x ), v.y ), v.z );
}

//////////// GGX in the local frame (microfacet.h), directions on either side ////////////
template< class R > MRT_LW R ggxD( V3<R> wm, R ax, R ay ){
	if( wm.z <= R( 0 ) ) return R( 0 );
	const R e = sqr( wm.x / ax ) + sqr( wm.y / ay ) + sqr( wm.z );
	return R( 1 ) / ( pi<R>() * ax * ay * e * e );
}
template< class R > MRT_LW R ggxLambda( V3<R> w, R ax, R ay ){
	const R z2 = sqr( w.z );
	if( z2 <= R( 0 ) ) return R( 1e30 );
	return R( 0.5 ) * ( sqrt( R( 1 ) + ( sqr( ax * w.x ) + sqr( ay * w.y ) ) / z2 ) - R( 1 ) );
}
template< class R > MRT_LW R ggxG1( V3<R> w, R ax, R ay ){ return R( 1 ) / ( R( 1 ) + ggxLambda( w, ax, ay ) ); }
template< class R > MRT_LW R ggxG2( V3<R> wo, V3<R> wi, R ax, R ay ){
	return R( 1 ) / ( R( 1 ) + ggxLambda( wo, ax, ay ) + ggxLambda( wi, ax, ay ) );
}
// the visible-normal density D_w(wm) = G1(w) / |w.z| D(wm) |w.wm| (pbrt-v4 eq. 9.23)
template< class R > MRT_LW R ggxDw( V3<R> w, V3<R> wm, R ax, R ay ){
	const R c = absr( w.z );
	if( c <= R( 0 ) ) return R( 0 );
	return ggxG1( w, ax, ay ) / c * ggxD( wm, ax, ay ) * absr( dotv( w, wm ) );
}
template< class R > MRT_LW V3<R> schlickV( V3<R> f0, R c ){
	R m = R( 1 ) - c;
	m = m < R( 0 ) ? R( 0 ) : m;
	m = m * m * m * m * m;
	return v3( f0.x + ( R( 1 ) - f0.x ) * m, f0.y + ( R( 1 ) - f0.y ) * m, f0.z + ( R( 1 ) - f0.z ) * m );
}
// cosine-weighted direction (Malley, the concentric disc)
template< class R > MRT_LW V3<R> cosineDir( R u, R v ){
	const R sx = R( 2 ) * u - R( 1 ), sy = R( 2 ) * v - R( 1 );
	R x = R( 0 ), y = R( 0 );
	if( sx != R( 0 ) || sy != R( 0 ) ){
		R r, th;
		if( absr( sx ) > absr( sy ) ){ r = sx; th = ( pi<R>() / R( 4 ) ) * ( sy / sx ); }
		else{ r = sy; th = pi<R>() / R( 2 ) - ( pi<R>() / R( 4 ) ) * ( sx / sy ); }
		x = r * cos( th );  y = r * sin( th );
	}
	return v3( x, y, sqrt( maxr( R( 0 ), R( 1 ) - x * x - y * y ) ) );
}

// pbrt-v4 FrDielectric: unpolarised Fresnel reflectance, cosI signed (< 0: from inside)
template< class R > MRT_LW R frDielectric( R cosI, R eta ){
	cosI = cosI < R( -1 ) ? R( -1 ) : ( cosI > R( 1 ) ? R( 1 ) : cosI );
	if( cosI < R( 0 ) ){ eta = R( 1 ) / eta;  cosI = -cosI; }
	const R sin2T = ( R( 1 ) - cosI * cosI ) / ( eta * eta );
	if( sin2T >= R( 1 ) ) return R( 1 );
	const R cosT = sqrt( maxr( R( 0 ), R( 1 ) - sin2T ) );
	const R rPa = ( eta * cosI - cosT ) / ( eta * cosI + cosT );
	const R rPe = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
	return ( rPa * rPa + rPe * rPe ) / R( 2 );
}

} // namespace lw
} // namespace mrt
#include "facets.h"
namespace mrt {
namespace lw {

// a metal's Fresnel as facets.h takes it: Schlick's, or a film's
template< class R > struct SchlickTint {
	typedef V3<R> C;
	V3<R> f0;
	MRT_LW C one( void ) const { return v3s( R( 1 ) ); }
	MRT_LW void take( C& b, R c ) const { b = mulv( b, schlickV( f0, c ) ); }
	MRT_LW void add( C& sum, const C& b, R k ) const { sum = sum + b * k; }
};
template< class R, class Film > struct MetalTint {
	typedef V3<R> C;
	V3<R> f0;
	const Film* film;
	MRT_LW C one( void ) const { return v3s( R( 1 ) ); }
	MRT_LW void take( C& b, R c ) const { b = mulv( b, film ? film->rgb( minv( R( 1 ), c ) ) : schlickV( f0, c ) ); }
	MRT_LW void add( C& sum, const C& b, R k ) const { sum = sum + b * k; }
};

// what a direction sample returned: w = f |cos wi| / the density it was drawn with; pdf: the one for weights
template< class R > struct BSample {
	V3<R> w, wi;
	R pdf;
	bool ok, reflect;
	int facets;		// the skin's: how many it met
};
template< class R > MRT_LW BSample<R> noSample( void ){
	BSample<R> b;
	b.w = v3s( R( 0 ) );  b.wi = v3s( R( 0 ) );  b.pdf = R( 0 );  b.ok = false;  b.reflect = false;  b.facets = 0;
	return b;
}

enum { ALL = 3, REFL = 1, TRANS = 2 };

//////////// the top: a rough dielectric, one facet's as pbrt-v4's DielectricBxDF, and all that follow (facets.h, mrt-209) ////////////
// Film: a class with `V3<R> rgb( R cosOutside ) const`, the film's reflectance
template< class R, class Film > struct Dielectric {
	R eta, ax, ay;
	const Film* film;		// NULL: the plain dielectric Fresnel

	// Fresnel per channel for wo.wm = cosI (signed)
	MRT_LW V3<R> fresnel( R cosI ) const {
		if( !film ) return v3s( frDielectric( cosI, eta ) );
		if( cosI >= R( 0 ) ){
			if( eta < R( 1 ) && R( 1 ) - cosI * cosI >= eta * eta ) return v3s( R( 1 ) );		// (glass seen from inside, RoughGlass: total reflection)
			return film->rgb( cosI > R( 1 ) ? R( 1 ) : cosI );
		}
		const R sin2O = ( R( 1 ) - cosI * cosI ) * eta * eta;		// out into the air
		if( sin2O >= R( 1 ) ) return v3s( R( 1 ) );
		return film->rgb( sqrt( R( 1 ) - sin2O ) );
	}
	// f(wo, wi) |cos wi| of one facet, and of two and more (one random walk)
	MRT_LW V3<R> evalOne( V3<R> wo, V3<R> wi, bool radiance ) const {
		if( wo.z == R( 0 ) || wi.z == R( 0 ) ) return v3s( R( 0 ) );
		const V3<R> f = skinOne( wo, wi, ax, ay, *this );
		return radiance && wo.z * wi.z < R( 0 ) ? f * scaled( wo ) : f;
	}
	MRT_LW V3<R> evalMore( V3<R> wo, V3<R> wi, bool radiance, Rng& rng ) const {
		if( wo.z == R( 0 ) || wi.z == R( 0 ) || !facetsGoOn( ax, ay ) ) return v3s( R( 0 ) );
		const V3<R> f = skinEnds( wo, wi, ax, ay, *this, rng );
		return radiance && wo.z * wi.z < R( 0 ) ? f * scaled( wo ) : f;
	}
	MRT_LW V3<R> evalCos( V3<R> wo, V3<R> wi, bool radiance, Rng& rng ) const { return evalOne( wo, wi, radiance ) + evalMore( wo, wi, radiance, rng ); }
	// radiance over the index's square, for light that goes through
	MRT_LW R scaled( V3<R> wo ) const { return wo.z > R( 0 ) ? R( 1 ) / sqr( eta ) : sqr( eta ); }
	// the chances of the two ways where the reflectance is Rm. least (mrt-212; 0: none): the reflection is taken at least so often,
	//  where both ways are open. pbrt-v4 follows a coat by its Fresnel, one path in 25, and what it finds then counts 25 times
	MRT_LW static void chances( R Rm, int flags, R least, R& pr, R& pt ){
		pr = Rm;
		pt = R( 1 ) - Rm;
		if( flags == REFL ){ pr = R( 1 );  pt = R( 0 ); }
		else if( flags == TRANS ){ pr = R( 0 );  pt = R( 1 ); }
		else if( pr < least && pt > R( 0 ) ){ pr = least;  pt = R( 1 ) - least; }
	}
	// the ways open at the first facet, for a sample that is wanted on one side (flags). On a smooth skin the other way is left
	//  out; on a rough one it can still end on the wanted side, by a later facet. Drawn seldom there it weighs much, once from
	//  each end: MEASURED, dots of 50 x the mean at a quarter of its chance, 9 x at its full chance (the old code: 16 x)
	MRT_LW int atFirst( int flags ) const { return facetsGoOn( ax, ay ) ? int( ALL ) : flags; }
	// the densities of a sample through the skin ( flags TRANS ): with one facet, exact; with more, about
	MRT_LW R throughOnePdf( V3<R> wo, V3<R> wi ) const {
		const int so = wo.z < R( 0 ), si = wi.z < R( 0 );
		if( so == si || wo.z == R( 0 ) || wi.z == R( 0 ) ) return R( 0 );
		const V3<R> v = ownFrame( wo, so ), out = ownFrame( wi, si );
		const Turn<R> t = skinTurn( v, so, out, si, eta, ax, ay );
		if( !( t.g > R( 0 ) ) ) return R( 0 );
		R pr, pt;
		chances( meanc( fresnel( signedCos( so, t.c ) ) ), atFirst( TRANS ), R( 0 ), pr, pt );
		return t.g * pt * throughBoth( lambdaV( v, ax, ay ), lambdaV( out, ax, ay ) );
	}
	//  (about: even over the side it ends on. MEASURED at index 1.5: of the light that meets more facets, .8 to .99 ends under the
	//  skin, the denser side, from wherever it came, but from outside at alphas under .1, where it is little)
	MRT_LW R morePdf( V3<R> wo, V3<R> wi ) const {
		return facetsGoOn( ax, ay ) ? restOf( wo, ax, ay ) * ( ( wi.z < R( 0 ) ) == ( eta >= R( 1 ) ) ? R( 0.9 ) : R( 0.1 ) ) * absr( wi.z ) / pi<R>() : R( 0 );
	}
	MRT_LW R pdf( V3<R> wo, V3<R> wi, int flags, R least = R( 0 ) ) const {
		if( wo.z == R( 0 ) || wi.z == R( 0 ) ) return R( 0 );
		const int so = wo.z < R( 0 ), si = wi.z < R( 0 );
		if( !( flags & ( so == si ? REFL : TRANS ) ) ) return R( 0 );
		const V3<R> v = ownFrame( wo, so ), out = ownFrame( wi, si );
		const Turn<R> t = skinTurn( v, so, out, si, eta, ax, ay );
		R p = R( 0 ), pr, pt;
		if( t.g > R( 0 ) ){
			const R Lo = lambdaV( v, ax, ay );
			chances( meanc( fresnel( signedCos( so, t.c ) ) ), atFirst( flags ), least, pr, pt );
			p = t.g * ( so == si ? pr : pt ) * ( R( 1 ) + Lo ) / ( R( 1 ) + Lo + lambdaV( out, ax, ay ) );
		}
		return p + morePdf( wo, wi );
	}
	// the first facet by uc, u1, u2, the others by rng. Not ok: total loss, or out on a side that flags leaves out. No pdf: ask pdf()
	MRT_LW BSample<R> sample( V3<R> wo, R uc, R u1, R u2, Rng& rng, bool radiance, int flags, R least = R( 0 ) ) const {
		BSample<R> b = noSample<R>();
		if( wo.z == R( 0 ) ) return b;
		const int so = wo.z < R( 0 );
		const V3<R> v = ownFrame( wo, so );
		const R tau = way01<R>( rng ) / ( R( 1 ) + lambdaV( v, ax, ay ) );
		const V3<R> m = facetSeen( v, ax, ay, u1, u2 );
		const R c = dotv( v, m );
		if( !( c > R( 0 ) ) ) return b;
		const V3<R> F = fresnel( signedCos( so, c ) );
		R pr, pt;
		chances( meanc( F ), atFirst( flags ), least, pr, pt );
		const bool th = uc >= pr;
		V3<R> w;
		if( !skinWay( v, m, c, so, th, eta, w ) ) return b;		// total internal reflection
		b = onward( so, th, w, tau, ( th ? v3s( R( 1 ) ) - F : F ) * ( R( 1 ) / ( th ? pt : pr ) ), rng );
		if( !b.ok || !( flags & ( b.reflect ? REFL : TRANS ) ) ) return noSample<R>();
		if( radiance && !b.reflect ) b.w = b.w * scaled( wo );
		b.ok = !zero( b.w );
		return b;
	}
	// from the first facet, met on side so at the depth tau, until it leaves: it went mirrored or through (th), along w (in the frame of the
	//  side it is on then), with beta of its light. b.w: what the later facets left of that. Not ok: it never left
	MRT_LW BSample<R> onward( int so, bool th, V3<R> w, R tau, V3<R> beta, Rng& rng ) const {
		BSample<R> b = noSample<R>();
		int side = so;
		for( int k = 1; ; k++ ){
			if( th ){ side = 1 - side;  tau = turned( tau ); }
			if( !goOn( w, ax, ay, tau, rng ) ){
				if( !( w.z > R( 0 ) ) ) return b;
				b.wi = ownFrame( w, side );
				b.reflect = side == so;
				b.facets = k;
				b.w = beta;
				b.ok = !zero( b.w );
				return b;
			}
			if( k == MAX_FACETS || !facetsGoOn( ax, ay ) ) return b;
			const V3<R> v = -w;
			const R uc = rng.template uniform<R>(), u1 = rng.template uniform<R>(), u2 = rng.template uniform<R>();
			const V3<R> m = facetSeen( v, ax, ay, u1, u2 );
			const R c = dotv( v, m );
			if( !( c > R( 0 ) ) ) return b;
			const V3<R> F = fresnel( signedCos( side, c ) );
			const R pr = meanc( F );
			th = uc >= pr;
			if( !skinWay( v, m, c, side, th, eta, w ) ) return b;
			beta = mulv( beta, th ? v3s( R( 1 ) ) - F : F ) * ( R( 1 ) / ( th ? R( 1 ) - pr : pr ) );
		}
	}
};

//////////// the bottom: Lambertian or a GGX conductor (Schlick F0), opaque ////////////
template< class R > struct Bottom {
	bool conductor;
	V3<R> kd, f0;
	R ax, ay;
	// both directions above (the layer's inside looks down on it from z > 0)
	MRT_LW V3<R> evalCos( V3<R> wo, V3<R> wi, Rng& rng ) const {
		if( wo.z <= R( 0 ) || wi.z <= R( 0 ) ) return v3s( R( 0 ) );
		if( !conductor ) return kd * ( wi.z / pi<R>() );
		SchlickTint<R> T;
		T.f0 = f0;
		return metalCos( wo, wi, ax, ay, T, rng );
	}
	MRT_LW R pdf( V3<R> wo, V3<R> wi ) const {
		if( wo.z <= R( 0 ) || wi.z <= R( 0 ) ) return R( 0 );
		return conductor ? metalPdf( wo, wi, ax, ay ) : wi.z / pi<R>();
	}
	MRT_LW BSample<R> sample( V3<R> wo, R u1, R u2 ) const {
		BSample<R> b = noSample<R>();
		if( wo.z <= R( 0 ) ) return b;
		if( !conductor ){
			b.wi = cosineDir( u1, u2 );
			if( b.wi.z <= R( 0 ) ) return b;
			b.pdf = b.wi.z / pi<R>();
			b.w = kd;
		}
		else{
			SchlickTint<R> T;
			T.f0 = f0;
			R c;  int n;
			b.w = T.one();
			if( !metalWalk( wo, ax, ay, u1, u2, T, b.wi, b.w, c, n ) ) return b;
			b.pdf = pdf( wo, b.wi );
		}
		b.reflect = true;
		b.ok = b.pdf > R( 0 ) && !zero( b.w );
		return b;
	}
};

//////////// a matt body under a clear skin, worked out (mrt-209) ////////////
// Light that leaves a matt body is even, whatever way it came, so nothing under the skin has to be walked: of the light from wi the skin lets
//  t( wi ) in, a body k gives back k, a share `out` of that gets out and the rest comes down on the body again, and by reciprocity it leaves toward
//  wo as t( wo ). The walk's mean is thus, with tm the mean of t over even light and out = tm / index^2 (a lossless skin lets light through alike both ways),
//      f cos = t( wo ) t( wi ) cos / ( pi tm ) * K,   K = k out / ( 1 - k ( 1 - out ) )
//  K is the colour that is SEEN: in even light the surface looks F + ( 1 - F ) K from every side, as Blender's Principled does. `seen_color` gives K itself.
// t is the skin's own walk again (facets.h, every facet), kept in a table by roughness and angle: one for an index, made when the scene is read.
//  Its columns go by the root of the cosine, from 0 to 1, for a smooth skin's t falls to 0 along the surface; its rows by alpha's logarithm, from
//  SMOOTH, .001, to 1. MEASURED against 1.5 million walks a point, indices 1.16, 1.5 and 2.2, on the table's points and between them, cosines .0003
//  to .97: t is off by .006 at most, by .003 over an alpha of .1, .001 for cosines over .3. An alpha under .001 takes the first row: .01
enum { THROUGH_N = 32, THROUGH_ROWS = 16 };
inline double throughAlpha( int row ){ return pow( 10.0, 3.0 * row / ( THROUGH_ROWS - 1 ) - 3.0 ); }
template< class R > struct Through {
	const R* a, * b;		// the rows under and over the roughness
	R s, mean;				// the upper one's share; tm
	// T: the first row, `row` numbers apart; M: the rows' means, `step` apart
	MRT_LW void init( const R* T, const R* M, int row, int step, R alpha ){
		const R x = ( R( 1 ) + R( log10( minv( maxr( alpha, SMOOTH<R>() ), R( 1 ) ) ) ) / R( 3 ) ) * R( THROUGH_ROWS - 1 );
		int j = (int)x;
		j = j > THROUGH_ROWS - 2 ? THROUGH_ROWS - 2 : j;
		s = x - R( j );
		a = T + j * row;  b = a + row;
		mean = M[j * step] * ( R( 1 ) - s ) + M[( j + 1 ) * step] * s;
	}
	MRT_LW R at( R mu ) const {
		const R x = sqrt( minv( mu, R( 1 ) ) ) * R( THROUGH_N - 1 );
		int i = (int)x;
		i = i > THROUGH_N - 2 ? THROUGH_N - 2 : i;
		const R u = x - R( i ), l = R( 1 ) - u;
		return ( a[i] * l + a[i + 1] * u ) * ( R( 1 ) - s ) + ( b[i] * l + b[i + 1] * u ) * s;
	}
	MRT_LW R out( R eta ) const { return mean / sqr( eta ); }
};
// K of a body k, and back
template< class R > MRT_LW R seenOf( R k, R out ){ return k * out / ( R( 1 ) - k * ( R( 1 ) - out ) ); }
template< class R > MRT_LW V3<R> seenOf( V3<R> k, R out ){ return v3( seenOf( k.x, out ), seenOf( k.y, out ), seenOf( k.z, out ) ); }
template< class R > MRT_LW R bodyOf( R K, R out ){ return K / ( out + K * ( R( 1 ) - out ) ); }
template< class R > MRT_LW V3<R> bodyOf( V3<R> K, R out ){ return v3( bodyOf( K.x, out ), bodyOf( K.y, out ), bodyOf( K.z, out ) ); }

#if !defined( __CUDACC__ )
// a row of the table and its mean, the host's alone. From mu both of Fresnel's ways are followed at every facet as far as they leave the surface, and
//  one goes on: the chance to leave is added up, not drawn. TRIES first facets, spread evenly (Hammersley's points)
struct NoFilmHere { V3<double> rgb( double ) const { return v3s( 0.0 ); } };
inline double tabulateThrough( double eta, double alpha, double* t ){
	enum { TRIES = 1024 };
	Dielectric<double, NoFilmHere> top;
	top.eta = eta;  top.ax = top.ay = alpha;  top.film = nullptr;
	Rng g;
	g.s = 0x7468726f756768ULL;
	for( int i = 0; i < THROUGH_N; i++ ){
		const double x = i / ( THROUGH_N - 1.0 ), mu = std::max( 1e-6, x * x );
		double back = 0.0;
		for( int n = 0; n < TRIES; n++ ){
			double u1 = ( n + 0.5 ) / TRIES, u2 = 0.0, beta = 1.0;
			for( int b = n, f = TRIES / 2; b; b >>= 1, f >>= 1 ) u2 += double( b & 1 ) * f / TRIES;
			V3<double> v = v3( sqrt( 1.0 - mu * mu ), 0.0, mu );
			int side = 0;
			double tau = way01<double>( g ) / ( 1.0 + lambdaV( v, alpha, alpha ) );
			for( int k = 0; k < MAX_FACETS && beta > 1e-9; k++ ){
				const V3<double> m = facetSeen( v, alpha, alpha, u1, u2 );
				const double c = dotv( v, m ), F = top.fresnel( signedCos( side, c ) ).x;
				if( !( c > 0.0 ) ) break;
				// [0]: mirrored, [1]: through; hit: the chance of another facet, at the depth d
				V3<double> w[2];
				double hit[2] = { 0.0, 0.0 }, d[2] = { tau, turned( tau ) };
				for( int q = 0; q < 2; q++ ){
					if( !skinWay( v, m, c, side, q == 1, eta, w[q] ) ) continue;		// (total reflection: F is 1)
					hit[q] = toFacet( w[q], alpha, alpha, d[q], g );
					if( ( q ? 1 - side : side ) == 0 ) back += beta * ( q ? 1.0 - F : F ) * ( 1.0 - hit[q] );
				}
				const int q = g.uniform<double>() >= F;
				beta *= hit[q];
				if( q ) side = 1 - side;
				v = -w[q];
				tau = d[q];
				u1 = g.uniform<double>();
				u2 = g.uniform<double>();
			}
		}
		t[i] = 1.0 - back / TRIES;
	}
	// 2 mu t dmu over the straight lines between, x the root of mu: 4 x^3 t dx
	double sum = 0.0;
	for( int i = 0; i < THROUGH_N - 1; i++ ){
		const double x0 = i / ( THROUGH_N - 1.0 ), x1 = ( i + 1 ) / ( THROUGH_N - 1.0 ), xm = 0.5 * ( x0 + x1 ), r = 0.5 * ( x1 - x0 ) * sqrt( 0.6 );
		auto f = [&]( double x ){ const double u = ( x - x0 ) / ( x1 - x0 );  return 4.0 * x * x * x * ( t[i] * ( 1.0 - u ) + t[i + 1] * u ); };
		sum += ( x1 - x0 ) * ( 5.0 * f( xm - r ) + 8.0 * f( xm ) + 5.0 * f( xm + r ) ) / 18.0;		// (Gauss, 3 points: exact for x^4)
	}
	return sum;
}
#endif

//////////// the stack: pbrt-v4 LayeredBxDF, top over bottom, wo and wi above ////////////
template< class R, class Film > struct Stack {
	Dielectric<R, Film> top;
	Bottom<R> bottom;
	R least;		// how often the way in meets the top's own reflection, at least (Dielectric::chances)
	bool even;		// a matt body, the skin without a film and alike all round: worked out (above), not walked
	Through<R> through;
	V3<R> seen;		// its K
	MRT_LW V3<R> bodyCos( V3<R> wo, V3<R> wi ) const {
		return seen * ( through.at( wo.z ) * through.at( wi.z ) * wi.z / ( pi<R>() * through.mean ) ); }

	// f(wo, wi) cos(theta_i): pbrt-v4 LayeredBxDF::f, one sample
	MRT_LW_CALL V3<R> evalCos( V3<R> wo, V3<R> wi ) const {
		if( wo.z <= R( 0 ) || wi.z <= R( 0 ) ) return v3s( R( 0 ) );
		Rng rng;
		rng.s = hashV( hashV( 0x6c61796572ULL, wo ), wi );
		V3<R> f = top.evalCos( wo, wi, true, rng );
		if( even ) return f + bodyCos( wo, wi );
		R uc = rng.uniform<R>(), u1 = rng.uniform<R>(), u2 = rng.uniform<R>();
		const BSample<R> wos = top.sample( wo, uc, u1, u2, rng, true, TRANS );
		if( !wos.ok || wos.wi.z == R( 0 ) ) return f;
		uc = rng.uniform<R>();  u1 = rng.uniform<R>();  u2 = rng.uniform<R>();
		const BSample<R> wis = top.sample( wi, uc, u1, u2, rng, false, TRANS );
		const bool in = wis.ok && wis.wi.z < R( 0 );
		const R pIn = !in ? R( 0 ) : wis.facets > 1 ? top.morePdf( wi, wis.wi ) : top.throughOnePdf( wi, wis.wi );
		V3<R> beta = wos.w;
		bool atTop = true;
		V3<R> w = wos.wi;
		for( int depth = 0; depth < MAX_DEPTH; depth++ ){
			if( depth > 3 && maxc( beta ) < R( 0.25 ) ){
				const R q = maxr( R( 0 ), R( 1 ) - maxc( beta ) );
				if( rng.uniform<R>() < q ) break;
				beta = beta * ( R( 1 ) / ( R( 1 ) - q ) );
			}
			atTop = !atTop;
			uc = rng.uniform<R>();  u1 = rng.uniform<R>();  u2 = rng.uniform<R>();
			if( atTop ){
				// off the top from inside, back down
				const BSample<R> bs = top.sample( -w, uc, u1, u2, rng, true, REFL );
				if( !bs.ok || bs.wi.z == R( 0 ) ) break;
				beta = mulv( beta, bs.w );
				w = bs.wi;
			}
			else{
				// at the bottom: out through the top toward wi along wis (MIS) ...
				if( in ){
					const V3<R> fb = bottom.evalCos( -w, -wis.wi, rng );
					if( !zero( fb ) ){
						const R wt = wis.facets > 1 && !bottom.conductor ? R( 1 ) : power( pIn, bottom.pdf( -w, -wis.wi ) );
						f = f + mulv( mulv( beta, fb ), wis.w ) * ( wt * wi.z / -wis.wi.z );
					}
				}
				// ... and a sampled bounce, which also may leave toward wi (MIS)
				const BSample<R> bs = bottom.sample( -w, u1, u2 );
				if( !bs.ok || bs.wi.z == R( 0 ) ) break;
				beta = mulv( beta, bs.w );
				w = bs.wi;
				// MIS against wis by the density with which sampling the top from wi gives this inside
				//  direction (pbrt-v4 uses top.pdf( -w, wi ), the density of wi from inside: weights then
				//  do not sum to 1 and f read 3-6% above Sample_f). Each number of facets by its own (mrt-209):
				//  one facet's density is exact; two and more over a matt body come from wis alone, which
				//  draws them as they are: their value is a random walk's with narrow peaks, a dot now and then
				const V3<R> one = top.evalOne( -w, wi, true );
				if( !zero( one ) ) f = f + mulv( beta, one ) * power( bs.pdf, top.throughOnePdf( wi, -w ) );
				if( bottom.conductor ){
					const V3<R> more = top.evalMore( -w, wi, true, rng );
					if( !zero( more ) ) f = f + mulv( beta, more ) * power( bs.pdf, top.morePdf( wi, -w ) );
				}
			}
		}
		return f;
	}

	// pbrt-v4 LayeredBxDF::PDF (see the top for the one deviation)
	MRT_LW_CALL R pdf( V3<R> wo, V3<R> wi ) const {
		if( wo.z <= R( 0 ) || wi.z <= R( 0 ) ) return R( 0 );
		R sum = top.pdf( wo, wi, ALL, least );
		R in = R( 1 );		// what goes under the top is so much rarer by `least`
		if( least > R( 0 ) ){
			const R Rm = meanc( top.fresnel( wo.z ) );
			if( Rm < least ) in = ( R( 1 ) - least ) / ( R( 1 ) - Rm );
		}
		if( even ) return sum + in * through.at( wo.z ) * wi.z / pi<R>();
		Rng rng;
		rng.s = hashV( hashV( 0x706466ULL, wi ), wo );
		R uc = rng.uniform<R>(), u1 = rng.uniform<R>(), u2 = rng.uniform<R>();
		const BSample<R> wos = top.sample( wo, uc, u1, u2, rng, true, TRANS );
		uc = rng.uniform<R>();  u1 = rng.uniform<R>();  u2 = rng.uniform<R>();
		const BSample<R> wis = top.sample( wi, uc, u1, u2, rng, false, TRANS );
		if( wos.ok && wis.ok ){
			u1 = rng.uniform<R>();  u2 = rng.uniform<R>();
			const BSample<R> rs = bottom.sample( -wos.wi, u1, u2 );
			if( rs.ok ){
				const R rPdf = bottom.pdf( -wos.wi, -wis.wi );
				sum += in * power( top.pdf( wi, wis.wi, TRANS ), rPdf ) * rPdf;
				const R tPdf = top.pdf( -rs.wi, wi, ALL );
				sum += in * power( rs.pdf, tPdf ) * tPdf;
			}
		}
		return R( 0.1 ) / ( R( 4 ) * pi<R>() ) + R( 0.9 ) * sum;
	}

	// pbrt-v4 LayeredBxDF::Sample_f: a direction wi and its weight f cos / pdf
	//  (the walk's own pdf, proportional: MIS takes pdf() instead)
	MRT_LW_CALL bool sample( V3<R> wo, R uc, R u1, R u2, V3<R>& wi, V3<R>& weight ) const {
		if( wo.z <= R( 0 ) ) return false;
		Rng rng;
		rng.s = hashR( hashR( hashR( hashV( 0x73616d70ULL, wo ), uc ), u1 ), u2 );
		BSample<R> bs = top.sample( wo, uc, u1, u2, rng, true, ALL, least );
		if( !bs.ok || bs.wi.z == R( 0 ) ) return false;
		wi = bs.wi;
		weight = bs.w;
		if( bs.reflect ) return true;
		if( even ){
			u1 = rng.uniform<R>();  u2 = rng.uniform<R>();
			wi = cosineDir( u1, u2 );
			weight = mulv( weight, seen ) * ( sqr( top.eta ) * through.at( wi.z ) / through.mean );		// (radiance: without the index's square)
			return wi.z > R( 0 );
		}
		// f and pdf are carried as their ratio (near-specular events have both at ~ 1 / alpha^2, and
		//  32 of them overflow a float)
		bool atTop = true;
		for( int depth = 0; depth < MAX_DEPTH; depth++ ){
			const R rrBeta = maxc( weight );
			if( depth > 3 && rrBeta < R( 0.25 ) ){
				const R q = maxr( R( 0 ), R( 1 ) - rrBeta );
				if( rng.uniform<R>() < q ) return false;
				weight = weight * ( R( 1 ) / ( R( 1 ) - q ) );
			}
			if( wi.z == R( 0 ) ) return false;
			atTop = !atTop;
			uc = rng.uniform<R>();  u1 = rng.uniform<R>();  u2 = rng.uniform<R>();
			bs = atTop ? top.sample( -wi, uc, u1, u2, rng, true, ALL ) : bottom.sample( -wi, u1, u2 );
			if( !bs.ok || bs.wi.z == R( 0 ) ) return false;
			weight = mulv( weight, bs.w );
			wi = bs.wi;
			if( !bs.reflect ) return wi.z > R( 0 );		// out through the top
		}
		return false;
	}
};

//////////// the sheen (principled.h's Charlie lobe) ////////////
template< class R > MRT_LW R sheenCos( V3<R> wo, V3<R> wi, R a ){
	if( wi.z <= R( 0 ) || wo.z <= R( 0 ) ) return R( 0 );
	V3<R> h = wo + wi;
	const R len = sqrt( dotv( h, h ) );
	if( len <= R( 1e-12 ) ) return R( 0 );
	const R cosH = h.z / len, inv = R( 1 ) / a, sin2 = maxr( R( 0 ), R( 1 ) - cosH * cosH );
	const R D = ( R( 2 ) + inv ) * pow( sin2, R( 0.5 ) * inv ) / ( R( 2 ) * pi<R>() );
	const R V = R( 1 ) / ( R( 4 ) * maxr( R( 1e-6 ), wi.z + wo.z - wi.z * wo.z ) );
	return D * V * wi.z;
}

//////////// one vertex's traced layered material ////////////
enum { BASE_LAMBERT = 0, BASE_METAL = 1, BASE_PLASTIC = 2 };

template< class R, class Film > struct Coated {
	V3<R> wo;
	R W;							// clearcoat strength: the share of the surface it covers
	Stack<R, Film> coat;			// the clearcoat over the base (W > 0)
	int base;						// BASE_*: the uncoated part
	Stack<R, Film> plastic;		// BASE_PLASTIC: plastic_ior over the Lambertian
	V3<R> kd, f0;					// BASE_LAMBERT's albedo; BASE_METAL's F0
	R ax, ay;						// BASE_METAL's alpha
	const Film* metalFilm;			// BASE_METAL under a thin film, or NULL
	R sheen, sheenA, Es;			// the sheen: strength, alpha, its albedo from wo (x sheen x max Csheen)
	V3<R> csheen;
	R pSheen, pCoat, pBase;
	R ownSheen;						// pSheen by the material's plain colour, for the weights (surface.h weighIn)

	// the sheen's pick, by the light it brings against what is under it (`body`: about what that reflects of the light, 0..1).
	//  By its albedo alone a dark cloth's rare sheen ray weighed ( 1 / body ) times as much as the others: bright dots
	MRT_LW static R sheenPick( R Es, R body ){
		if( !( Es > R( 0 ) ) ) return R( 0 );
		const R p = Es / ( Es + ( R( 1 ) - Es ) * ( body < R( 1 ) ? body : R( 1 ) ) );
		return p < R( 0.9 ) ? p : R( 0.9 ); }
	// about what the parts under the sheen reflect toward wo: the body's colour and a clear skin's Fresnel (Schlick 1994, F0 .04); a metal: all
	MRT_LW R underSheen( R kdMean ) const {
		if( base == BASE_METAL ) return R( 1 );
		const R skin = base == BASE_PLASTIC ? R( 1 ) : W;
		return kdMean + ( skin > R( 0 ) ? skin * ( R( 0.04 ) + R( 0.96 ) * pow( maxr( R( 0 ), R( 1 ) - wo.z ), R( 5 ) ) ) : R( 0 ) );
	}

	// probabilities of the three parts: the sheen by its light, then by area. kdMean: of the body's colour
	MRT_LW void finish( R kdMean ){
		pSheen = ownSheen = sheen > R( 0 ) ? sheenPick( Es, underSheen( kdMean ) ) : R( 0 );
		pCoat = ( R( 1 ) - pSheen ) * W;
		pBase = ( R( 1 ) - pSheen ) * ( R( 1 ) - W );
	}

	MRT_LW V3<R> baseEvalCos( V3<R> wi ) const {
		if( base == BASE_PLASTIC ) return plastic.evalCos( wo, wi );
		if( wi.z <= R( 0 ) ) return v3s( R( 0 ) );
		if( base == BASE_LAMBERT ) return kd * ( wi.z / pi<R>() );
		MetalTint<R, Film> T;
		T.f0 = f0;  T.film = metalFilm;
		return metalCos( wo, wi, ax, ay, T );
	}
	MRT_LW R basePdf( V3<R> wi ) const {
		if( base == BASE_PLASTIC ) return plastic.pdf( wo, wi );
		if( wi.z <= R( 0 ) ) return R( 0 );
		if( base == BASE_LAMBERT ) return wi.z / pi<R>();
		return metalPdf( wo, wi, ax, ay );
	}

	MRT_LW V3<R> evalCos( V3<R> wi ) const {
		if( wi.z <= R( 0 ) || wo.z <= R( 0 ) ) return v3s( R( 0 ) );
		V3<R> f = v3s( R( 0 ) );
		if( W > R( 0 ) ) f = coat.evalCos( wo, wi ) * W;
		if( W < R( 1 ) ) f = f + baseEvalCos( wi ) * ( R( 1 ) - W );
		if( sheen > R( 0 ) )
			f = f * ( R( 1 ) - Es ) + csheen * ( sheen * sheenCos( wo, wi, sheenA ) );
		return f;
	}
	MRT_LW R pdf( V3<R> wi ) const { return pdfBy( wi, pSheen, pCoat, pBase ); }
	// ... with the picks by the plain colour
	MRT_LW R ownPdf( V3<R> wi ) const {
		return pdfBy( wi, ownSheen, ( R( 1 ) - ownSheen ) * W, ( R( 1 ) - ownSheen ) * ( R( 1 ) - W ) ); }
	MRT_LW R pdfBy( V3<R> wi, R sheens, R coats, R bases ) const {
		if( wi.z <= R( 0 ) ) return R( 0 );
		R p = sheens * wi.z / pi<R>();
		if( coats > R( 0 ) ) p += coats * coat.pdf( wo, wi );
		if( bases > R( 0 ) ) p += bases * basePdf( wi );
		return p;
	}
	// one part picked by c, then its direction; weight = that part's f cos / (its pdf x its pick)
	MRT_LW bool sample( R u, R v, R c, V3<R>& wi, V3<R>& weight ) const {
		if( c < pSheen ){
			wi = cosineDir( u, v );
			if( wi.z <= R( 0 ) ) return false;
			weight = csheen * ( sheen * sheenCos( wo, wi, sheenA ) / ( pSheen * wi.z / pi<R>() ) );
			return !zero( weight );
		}
		const R keep = sheen > R( 0 ) ? R( 1 ) - Es : R( 1 );
		if( c < pSheen + pCoat ){
			const R uc = ( c - pSheen ) / pCoat;
			if( !coat.sample( wo, uc < R( 0.99999994 ) ? uc : R( 0.99999994 ), u, v, wi, weight ) ) return false;
			weight = weight * ( keep * W / pCoat );
			return !zero( weight );
		}
		if( !( pBase > R( 0 ) ) ) return false;
		const R share = keep * ( R( 1 ) - W ) / pBase;
		if( base == BASE_PLASTIC ){
			R uc = ( c - pSheen - pCoat ) / pBase;
			uc = uc < R( 0 ) ? R( 0 ) : ( uc < R( 0.99999994 ) ? uc : R( 0.99999994 ) );
			if( !plastic.sample( wo, uc, u, v, wi, weight ) ) return false;
			weight = weight * share;
			return !zero( weight );
		}
		if( base == BASE_LAMBERT ){
			wi = cosineDir( u, v );
			if( wi.z <= R( 0 ) ) return false;
			weight = kd * share;
			return !zero( weight );
		}
		MetalTint<R, Film> T;
		T.f0 = f0;  T.film = metalFilm;
		R first;  int n;
		weight = v3s( share );
		if( !metalWalk( wo, ax, ay, u, v, T, wi, weight, first, n ) ) return false;
		return !zero( weight );
	}
};

} // namespace lw
} // namespace mrt

#endif
