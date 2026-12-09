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
// coat reflects all the light, see the furnace numbers in docs/traced-audit.md).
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
// Heitz 2018 listing 1 for w on either side (pbrt-v4 Sample_wm: the upper hemisphere's)
template< class R > MRT_LW V3<R> ggxSampleWm( V3<R> w, R ax, R ay, R u1, R u2 ){
	if( w.z < R( 0 ) ) w = -w;
	V3<R> vh = normalizev( v3( ax * w.x, ay * w.y, w.z ) );
	const R lensq = sqr( vh.x ) + sqr( vh.y );
	const V3<R> t1 = lensq > R( 0 ) ? v3( -vh.y, vh.x, R( 0 ) ) * ( R( 1 ) / sqrt( lensq ) ) : v3( R( 1 ), R( 0 ), R( 0 ) );
	const V3<R> t2 = v3( vh.y * t1.z - vh.z * t1.y, vh.z * t1.x - vh.x * t1.z, vh.x * t1.y - vh.y * t1.x );
	const R r = sqrt( u1 ), phi = R( 2 ) * pi<R>() * u2;
	const R p1 = r * cos( phi );
	R p2 = r * sin( phi );
	const R s = R( 0.5 ) * ( R( 1 ) + vh.z );
	p2 = ( R( 1 ) - s ) * sqrt( maxr( R( 0 ), R( 1 ) - p1 * p1 ) ) + s * p2;
	const V3<R> nh = t1 * p1 + t2 * p2 + vh * sqrt( maxr( R( 0 ), R( 1 ) - p1 * p1 - p2 * p2 ) );
	return normalizev( v3( ax * nh.x, ay * nh.y, maxr( R( 1e-6 ), nh.z ) ) );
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

// what a direction sample returned
template< class R > struct BSample {
	V3<R> f, wi;
	R pdf;
	bool ok, reflect;
};
template< class R > MRT_LW BSample<R> noSample( void ){
	BSample<R> b;
	b.f = v3s( R( 0 ) );  b.wi = v3s( R( 0 ) );  b.pdf = R( 0 );  b.ok = false;  b.reflect = false;
	return b;
}

enum { ALL = 3, REFL = 1, TRANS = 2 };

//////////// the top: pbrt-v4's rough DielectricBxDF ////////////
// Film: a class with `V3<R> rgb( R cosOutside ) const`, the film's reflectance
template< class R, class Film > struct Dielectric {
	R eta, ax, ay;
	const Film* film;		// NULL: the plain dielectric Fresnel

	// Fresnel per channel for wo.wm = cosI (signed)
	MRT_LW V3<R> fresnel( R cosI ) const {
		if( !film ) return v3s( frDielectric( cosI, eta ) );
		if( cosI >= R( 0 ) ) return film->rgb( cosI > R( 1 ) ? R( 1 ) : cosI );
		const R sin2O = ( R( 1 ) - cosI * cosI ) * eta * eta;		// out into the air
		if( sin2O >= R( 1 ) ) return v3s( R( 1 ) );
		return film->rgb( sqrt( R( 1 ) - sin2O ) );
	}
	// the generalized half vector; false for a back-facing microfacet
	MRT_LW bool half( V3<R> wo, V3<R> wi, V3<R>& wm, R& etap, bool& reflect ) const {
		const R co = wo.z, ci = wi.z;
		reflect = ci * co > R( 0 );
		etap = R( 1 );
		if( !reflect ) etap = co > R( 0 ) ? eta : R( 1 ) / eta;
		wm = wi * etap + wo;
		if( ci == R( 0 ) || co == R( 0 ) || dotv( wm, wm ) == R( 0 ) ) return false;
		wm = normalizev( wm );
		if( wm.z < R( 0 ) ) wm = -wm;
		return !( dotv( wm, wi ) * ci < R( 0 ) || dotv( wm, wo ) * co < R( 0 ) );
	}
	MRT_LW V3<R> f( V3<R> wo, V3<R> wi, bool radiance ) const {
		V3<R> wm;  R etap;  bool reflect;
		if( !half( wo, wi, wm, etap, reflect ) ) return v3s( R( 0 ) );
		const V3<R> F = fresnel( dotv( wo, wm ) );
		const R dg = ggxD( wm, ax, ay ) * ggxG2( wo, wi, ax, ay );
		if( reflect )
			return F * ( dg / absr( R( 4 ) * wi.z * wo.z ) );
		const R denom = sqr( dotv( wi, wm ) + dotv( wo, wm ) / etap ) * wi.z * wo.z;
		R ft = dg * absr( dotv( wi, wm ) * dotv( wo, wm ) / denom );
		if( radiance ) ft /= sqr( etap );
		return ( v3s( R( 1 ) ) - F ) * ft;
	}
	MRT_LW R pdf( V3<R> wo, V3<R> wi, int flags ) const {
		V3<R> wm;  R etap;  bool reflect;
		if( !half( wo, wi, wm, etap, reflect ) ) return R( 0 );
		const R Rm = meanc( fresnel( dotv( wo, wm ) ) );
		const R pr = ( flags & REFL ) ? Rm : R( 0 ), pt = ( flags & TRANS ) ? R( 1 ) - Rm : R( 0 );
		if( pr + pt <= R( 0 ) ) return R( 0 );
		if( reflect )
			return ggxDw( wo, wm, ax, ay ) / ( R( 4 ) * absr( dotv( wo, wm ) ) ) * pr / ( pr + pt );
		const R denom = sqr( dotv( wi, wm ) + dotv( wo, wm ) / etap );
		return ggxDw( wo, wm, ax, ay ) * absr( dotv( wi, wm ) ) / denom * pt / ( pr + pt );
	}
	MRT_LW BSample<R> sample( V3<R> wo, R uc, R u1, R u2, bool radiance, int flags ) const {
		BSample<R> b = noSample<R>();
		if( wo.z == R( 0 ) ) return b;
		const V3<R> wm = ggxSampleWm( wo, ax, ay, u1, u2 );
		const R cosOm = dotv( wo, wm );
		const V3<R> F = fresnel( cosOm );
		const R Rm = meanc( F );
		const R pr = ( flags & REFL ) ? Rm : R( 0 ), pt = ( flags & TRANS ) ? R( 1 ) - Rm : R( 0 );
		if( pr + pt <= R( 0 ) ) return b;
		if( uc < pr / ( pr + pt ) ){
			const V3<R> wi = wm * ( R( 2 ) * cosOm ) - wo;
			if( wi.z * wo.z <= R( 0 ) ) return b;
			b.wi = wi;
			b.pdf = ggxDw( wo, wm, ax, ay ) / ( R( 4 ) * absr( cosOm ) ) * pr / ( pr + pt );
			b.f = F * ( ggxD( wm, ax, ay ) * ggxG2( wo, wi, ax, ay ) / absr( R( 4 ) * wi.z * wo.z ) );
			b.reflect = true;
		}
		else{
			// pbrt-v4 Refract about wm
			R e = eta, ci = cosOm;
			V3<R> n = wm;
			if( ci < R( 0 ) ){ e = R( 1 ) / e;  ci = -ci;  n = -n; }
			const R sin2T = maxr( R( 0 ), R( 1 ) - ci * ci ) / ( e * e );
			if( sin2T >= R( 1 ) ) return b;		// total internal reflection
			const R ct = sqrt( R( 1 ) - sin2T );
			const V3<R> wi = -wo * ( R( 1 ) / e ) + n * ( ci / e - ct );
			if( wi.z * wo.z >= R( 0 ) ) return b;
			const R etap = e;
			const R denom = sqr( dotv( wi, wm ) + cosOm / etap );
			b.wi = wi;
			b.pdf = ggxDw( wo, wm, ax, ay ) * absr( dotv( wi, wm ) ) / denom * pt / ( pr + pt );
			R ft = ggxD( wm, ax, ay ) * ggxG2( wo, wi, ax, ay )
				* absr( dotv( wi, wm ) * cosOm / ( wi.z * wo.z * denom ) );
			if( radiance ) ft /= sqr( etap );
			b.f = ( v3s( R( 1 ) ) - F ) * ft;
			b.reflect = false;
		}
		b.ok = b.pdf > R( 0 ) && !zero( b.f );
		return b;
	}
};

//////////// the bottom: Lambertian or a GGX conductor (Schlick F0), opaque ////////////
template< class R > struct Bottom {
	bool conductor;
	V3<R> kd, f0;
	R ax, ay;
	// both directions above (the layer's inside looks down on it from z > 0)
	MRT_LW V3<R> f( V3<R> wo, V3<R> wi ) const {
		if( wo.z <= R( 0 ) || wi.z <= R( 0 ) ) return v3s( R( 0 ) );
		if( !conductor ) return kd * ( R( 1 ) / pi<R>() );
		V3<R> wm = wo + wi;
		if( dotv( wm, wm ) <= R( 0 ) ) return v3s( R( 0 ) );
		wm = normalizev( wm );
		return schlickV( f0, dotv( wo, wm ) )
			* ( ggxD( wm, ax, ay ) * ggxG2( wo, wi, ax, ay ) / ( R( 4 ) * wo.z * wi.z ) );
	}
	MRT_LW R pdf( V3<R> wo, V3<R> wi ) const {
		if( wo.z <= R( 0 ) || wi.z <= R( 0 ) ) return R( 0 );
		if( !conductor ) return wi.z / pi<R>();
		V3<R> wm = wo + wi;
		if( dotv( wm, wm ) <= R( 0 ) ) return R( 0 );
		wm = normalizev( wm );
		return ggxDw( wo, wm, ax, ay ) / ( R( 4 ) * absr( dotv( wo, wm ) ) );
	}
	MRT_LW BSample<R> sample( V3<R> wo, R u1, R u2 ) const {
		BSample<R> b = noSample<R>();
		if( wo.z <= R( 0 ) ) return b;
		if( !conductor ){
			b.wi = cosineDir( u1, u2 );
			if( b.wi.z <= R( 0 ) ) return b;
			b.pdf = b.wi.z / pi<R>();
			b.f = kd * ( R( 1 ) / pi<R>() );
		}
		else{
			const V3<R> wm = ggxSampleWm( wo, ax, ay, u1, u2 );
			b.wi = wm * ( R( 2 ) * dotv( wo, wm ) ) - wo;
			if( b.wi.z <= R( 0 ) ) return b;
			b.pdf = pdf( wo, b.wi );
			b.f = f( wo, b.wi );
		}
		b.reflect = true;
		b.ok = b.pdf > R( 0 ) && !zero( b.f );
		return b;
	}
};

//////////// the stack: pbrt-v4 LayeredBxDF, top over bottom, wo and wi above ////////////
template< class R, class Film > struct Stack {
	Dielectric<R, Film> top;
	Bottom<R> bottom;

	// f(wo, wi) cos(theta_i): pbrt-v4 LayeredBxDF::f, one sample
	MRT_LW_CALL V3<R> evalCos( V3<R> wo, V3<R> wi ) const {
		if( wo.z <= R( 0 ) || wi.z <= R( 0 ) ) return v3s( R( 0 ) );
		V3<R> f = top.f( wo, wi, true );
		Rng rng;
		rng.s = hashV( hashV( 0x6c61796572ULL, wo ), wi );
		const BSample<R> wos = top.sample( wo, rng.uniform<R>(), rng.uniform<R>(), rng.uniform<R>(), true, TRANS );
		if( !wos.ok || wos.wi.z == R( 0 ) ) return f * wi.z;
		const BSample<R> wis = top.sample( wi, rng.uniform<R>(), rng.uniform<R>(), rng.uniform<R>(), false, TRANS );
		if( !wis.ok || wis.wi.z == R( 0 ) ) return f * wi.z;
		V3<R> beta = wos.f * ( absr( wos.wi.z ) / wos.pdf );
		bool atTop = true;
		V3<R> w = wos.wi;
		for( int depth = 0; depth < MAX_DEPTH; depth++ ){
			if( depth > 3 && maxc( beta ) < R( 0.25 ) ){
				const R q = maxr( R( 0 ), R( 1 ) - maxc( beta ) );
				if( rng.uniform<R>() < q ) break;
				beta = beta * ( R( 1 ) / ( R( 1 ) - q ) );
			}
			atTop = !atTop;
			if( atTop ){
				// off the top from inside, back down
				const BSample<R> bs = top.sample( -w, rng.uniform<R>(), rng.uniform<R>(), rng.uniform<R>(), true, REFL );
				if( !bs.ok || bs.wi.z == R( 0 ) ) break;
				beta = mulv( beta, bs.f ) * ( absr( bs.wi.z ) / bs.pdf );
				w = bs.wi;
			}
			else{
				// at the bottom: out through the top toward wi along wis (MIS) ...
				const V3<R> fb = bottom.f( -w, -wis.wi );
				if( !zero( fb ) ){
					const R wt = power( wis.pdf, bottom.pdf( -w, -wis.wi ) );
					f = f + mulv( mulv( beta, fb ), wis.f ) * ( absr( wis.wi.z ) * wt / wis.pdf );
				}
				// ... and a sampled bounce, which also may leave toward wi (MIS)
				const BSample<R> bs = bottom.sample( -w, rng.uniform<R>(), rng.uniform<R>() );
				if( !bs.ok || bs.wi.z == R( 0 ) ) break;
				beta = mulv( beta, bs.f ) * ( absr( bs.wi.z ) / bs.pdf );
				w = bs.wi;
				const V3<R> fe = top.f( -w, wi, true );
				if( !zero( fe ) ){
					// MIS against the wis strategy: the density with which sampling the top
					//  from wi gives this inside direction, top.pdf( wi, -w ) (pbrt-v4 uses
					//  top.pdf( -w, wi ), the density of wi from inside: weights then do not
					//  sum to 1 and f read 3-6% above Sample_f; with this they agree to 0.5%)
					const R wt = power( bs.pdf, top.pdf( wi, -w, TRANS ) );
					f = f + mulv( beta, fe ) * wt;
				}
			}
		}
		return f * wi.z;
	}

	// pbrt-v4 LayeredBxDF::PDF (see the top for the one deviation)
	MRT_LW_CALL R pdf( V3<R> wo, V3<R> wi ) const {
		if( wo.z <= R( 0 ) || wi.z <= R( 0 ) ) return R( 0 );
		R sum = top.pdf( wo, wi, ALL );
		Rng rng;
		rng.s = hashV( hashV( 0x706466ULL, wi ), wo );
		const BSample<R> wos = top.sample( wo, rng.uniform<R>(), rng.uniform<R>(), rng.uniform<R>(), true, TRANS );
		const BSample<R> wis = top.sample( wi, rng.uniform<R>(), rng.uniform<R>(), rng.uniform<R>(), false, TRANS );
		if( wos.ok && wis.ok ){
			const BSample<R> rs = bottom.sample( -wos.wi, rng.uniform<R>(), rng.uniform<R>() );
			if( rs.ok ){
				const R rPdf = bottom.pdf( -wos.wi, -wis.wi );
				sum += power( wis.pdf, rPdf ) * rPdf;
				const R tPdf = top.pdf( -rs.wi, wi, ALL );
				sum += power( rs.pdf, tPdf ) * tPdf;
			}
		}
		return R( 0.1 ) / ( R( 4 ) * pi<R>() ) + R( 0.9 ) * sum;
	}

	// pbrt-v4 LayeredBxDF::Sample_f: a direction wi and its weight f cos / pdf
	//  (the walk's own pdf, proportional: MIS takes pdf() instead)
	MRT_LW_CALL bool sample( V3<R> wo, R uc, R u1, R u2, V3<R>& wi, V3<R>& weight ) const {
		if( wo.z <= R( 0 ) ) return false;
		BSample<R> bs = top.sample( wo, uc, u1, u2, true, ALL );
		if( !bs.ok || bs.wi.z == R( 0 ) ) return false;
		if( bs.reflect ){
			wi = bs.wi;
			weight = bs.f * ( absr( bs.wi.z ) / bs.pdf );
			return true;
		}
		// pbrt-v4 carries f and pdf apart; their ratio beta = f / pdf is carried here
		//  instead (the same numbers in exact arithmetic): near-specular events have f
		//  and pdf ~ 1 / alpha^2 each, and 32 of them overflow a float
		V3<R> w = bs.wi;
		V3<R> beta = bs.f * ( absr( bs.wi.z ) / bs.pdf );
		bool atTop = true;
		Rng rng;
		rng.s = hashR( hashR( hashR( hashV( 0x73616d70ULL, wo ), uc ), u1 ), u2 );
		for( int depth = 0; depth < MAX_DEPTH; depth++ ){
			const R rrBeta = maxc( beta );
			if( depth > 3 && rrBeta < R( 0.25 ) ){
				const R q = maxr( R( 0 ), R( 1 ) - rrBeta );
				if( rng.uniform<R>() < q ) return false;
				beta = beta * ( R( 1 ) / ( R( 1 ) - q ) );
			}
			if( w.z == R( 0 ) ) return false;
			atTop = !atTop;
			if( atTop )
				bs = top.sample( -w, rng.uniform<R>(), rng.uniform<R>(), rng.uniform<R>(), true, ALL );
			else
				bs = bottom.sample( -w, rng.uniform<R>(), rng.uniform<R>() );
			if( !bs.ok || bs.wi.z == R( 0 ) ) return false;
			beta = mulv( beta, bs.f ) * ( absr( bs.wi.z ) / bs.pdf );
			w = bs.wi;
			if( !bs.reflect ){
				// out through the top
				if( w.z <= R( 0 ) ) return false;
				wi = w;
				weight = beta;
				return true;
			}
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

	// probabilities of the three parts: the sheen by its albedo, then by area
	MRT_LW void finish( void ){
		pSheen = sheen > R( 0 ) ? Es : R( 0 );
		pCoat = ( R( 1 ) - pSheen ) * W;
		pBase = ( R( 1 ) - pSheen ) * ( R( 1 ) - W );
	}

	MRT_LW V3<R> baseEvalCos( V3<R> wi ) const {
		if( base == BASE_PLASTIC ) return plastic.evalCos( wo, wi );
		if( wi.z <= R( 0 ) ) return v3s( R( 0 ) );
		if( base == BASE_LAMBERT ) return kd * ( wi.z / pi<R>() );
		V3<R> wm = wo + wi;
		if( dotv( wm, wm ) <= R( 0 ) ) return v3s( R( 0 ) );
		wm = normalizev( wm );
		const R c = dotv( wo, wm );
		const V3<R> F = metalFilm ? metalFilm->rgb( c ) : schlickV( f0, c );
		return F * ( ggxD( wm, ax, ay ) * ggxG2( wo, wi, ax, ay ) / ( R( 4 ) * wo.z ) );
	}
	MRT_LW R basePdf( V3<R> wi ) const {
		if( base == BASE_PLASTIC ) return plastic.pdf( wo, wi );
		if( wi.z <= R( 0 ) ) return R( 0 );
		if( base == BASE_LAMBERT ) return wi.z / pi<R>();
		V3<R> wm = wo + wi;
		if( dotv( wm, wm ) <= R( 0 ) ) return R( 0 );
		wm = normalizev( wm );
		return ggxDw( wo, wm, ax, ay ) / ( R( 4 ) * absr( dotv( wo, wm ) ) );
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
	MRT_LW R pdf( V3<R> wi ) const {
		if( wi.z <= R( 0 ) ) return R( 0 );
		R p = pSheen * wi.z / pi<R>();
		if( pCoat > R( 0 ) ) p += pCoat * coat.pdf( wo, wi );
		if( pBase > R( 0 ) ) p += pBase * basePdf( wi );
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
		const V3<R> wm = ggxSampleWm( wo, ax, ay, u, v );
		wi = wm * ( R( 2 ) * dotv( wo, wm ) ) - wo;
		if( wi.z <= R( 0 ) ) return false;
		const R c2 = dotv( wo, wm );
		const V3<R> F = metalFilm ? metalFilm->rgb( c2 ) : schlickV( f0, c2 );
		weight = F * ( share * ggxG2( wo, wi, ax, ay ) / ggxG1( wo, ax, ay ) );
		return !zero( weight );
	}
};

} // namespace lw
} // namespace mrt

#endif
