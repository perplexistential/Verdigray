// *****************************************************************************
//    file: gpu/shared/glass.h
// purpose: Glass on the GPU (feature group A): path.cc's dielectric branch, its
//          Fresnel, and dispersion (spectrum.h): Cauchy's n(lambda) from refract_index
//          and the Abbe number, and the hero wavelength drawn from spectrum.h's 1 nm
//          table (built by the CPU code, copied to the device by gpu_host.cc).
//          programs.cu's tracePath and photon tracing both use it.
// *****************************************************************************

#ifndef MRT_GPU_GLASS_H
#define MRT_GPU_GLASS_H

#include "hd.h"
#include "ggx.h"
#include "lamp.h"

namespace mrt {

enum { LAMBDA_BINS = 470 };		// spectrum.h BINS: 1 nm from 360 nm
constexpr float LAMBDA_MIN_NM = 360.0f;

// path.cc fresnelDielectric
MRT_HD float fresnelDielectric( float cosI, float cosT, float eta ){
	const float rs = ( eta * cosI - cosT ) / ( eta * cosI + cosT );
	const float rp = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
	return 0.5f * ( rs * rs + rp * rp );
}

// spectrum.h cauchyIOR: n(lambda) through n_d with n_F - n_C = (n_d - 1) / V
MRT_HD float cauchyIOR( float nd, float V, float lambdaNm ){
	if( V <= 0.0f ) return nd;
	const float LD = 0.5875618f, LF = 0.4861327f, LC = 0.6562725f;
	const float l = lambdaNm * 1e-3f;
	const float B = ( nd - 1.0f ) / ( V * ( 1.0f / ( LF * LF ) - 1.0f / ( LC * LC ) ) );
	const float A = nd - B / ( LD * LD );
	return A + B / ( l * l );
}

// spectrum.h sampleWavelength: lambda (nm) from u, and the throughput's factor
//  weight / pdf (R + G + B = 3). w: BINS x 3, cdf: BINS + 1 (spectrum::Table)
MRT_HD float sampleWavelength( const float* w, const float* cdf, float u, float3& factor ){
	u = clampf( u, 0.0f, 0.99999994f );
	int lo = 0, hi = LAMBDA_BINS + 1;		// std::upper_bound: the first cdf > u
	while( lo < hi ){
		const int mid = ( lo + hi ) >> 1;
		if( cdf[mid] <= u ) lo = mid + 1; else hi = mid;
	}
	int i = lo - 1;
	i = i < 0 ? 0 : i > LAMBDA_BINS - 1 ? LAMBDA_BINS - 1 : i;
	while( i < LAMBDA_BINS - 1 && cdf[i + 1] <= cdf[i] ) i++;		// skip empty bins
	const float span = cdf[i + 1] - cdf[i];
	const float frac = span > 0.0f ? ( u - cdf[i] ) / span : 0.5f;
	const float r = w[3 * i], g = w[3 * i + 1], b = w[3 * i + 2], s = r + g + b;
	factor = s > 0.0f ? f3( r, g, b ) * ( 3.0f / s ) : f3( 1 );
	return LAMBDA_MIN_NM + i + frac;
}

// Beer's law over a length t inside (refract_extinct is per unit length)
MRT_HD float3 beer( float3 ext, float t ){
	return f3( expf( -ext.x * t ), expf( -ext.y * t ), expf( -ext.z * t ) );
}

// mrt-193: is the shading normal n blended (or bumped) over the true face g? (bit for bit:
//  decodeHit gives a flat face's n as its g)
MRT_HD bool blendedOver( float3 n, float3 g ){
	return n.x != g.x || n.y != g.y || n.z != g.z;
}

// One glass interface (path.cc, photon.cc): d the incoming direction, n the surface
//  normal (outward), g the true face's (mrt-193: the side goes by g, the way by n turned
//  to the ray, and a way to the wrong side of g is lost: lamp::glassWay), ior already
//  at the path's wavelength. c picks reflection by
//  Fresnel; u, v jitter the refracted ray by `blur` (the 2007 cone, `gloss_cone on`).
//  Returns false if the new direction is degenerate. wi is not normalised (blur), as
//  on the CPU. Kept literally as before mrt-95 so smooth glass and the cone compile
//  to the same float code (byte-identical images); rough glass is glassFirstFacet.
//  mrt-202: by: the F it picked by, for who needs the chance of the way it took
MRT_HD bool glassScatter( float3 d, float3 n, float3 g, float ior, float blur, float u, float v, float c,
		float3& wi, bool& reflected, float* by = nullptr ){
	const bool entering = dot( d, g ) < 0.0f;
	const float eta = entering ? 1.0f / ior : ior;
	const float3 nn = dot( d, n ) < 0.0f ? n : -n;		// faces the incoming ray
	const float cosI = fminf_( 1.0f, -dot( d, nn ) );
	const float sin2T = eta * eta * fmaxf_( 0.0f, 1.0f - cosI * cosI );
	float F = 1.0f, cosT = 0.0f;
	if( sin2T < 1.0f ){
		cosT = sqrtf( 1.0f - sin2T );
		F = fresnelDielectric( cosI, cosT, eta );
	}
	if( by ) *by = F;
	reflected = c < F;
	if( reflected )
		wi = d + nn * ( 2.0f * cosI );
	else{
		wi = d * eta + nn * ( eta * cosI - cosT );
		if( blur > 0.0f ){
			float3 a, b;
			wi = normalize( wi );
			frameAround( wi, a, b );
			wi = wi + a * ( blur * ( u - 0.5f ) ) + b * ( blur * ( v - 0.5f ) );
		}
	}
	if( blendedOver( n, g ) && !lamp::glassWay( reflected, dot( d, g ), dot( wi, g ) ) ) return false;
	return length( wi ) > 1e-10f;
}

// The same interface as a rough GGX dielectric (mrt-95; ggx.h), blur > 0 without
//  `gloss_cone on`: u, v pick a visible normal, Fresnel at that normal picks R or T.
//  That is the first facet: from there on it is surface.h RoughGlass::onward's, and the
//  true face g is asked where the ray leaves (programs.cu frostOn). False: the microfacet faces away.
MRT_HD bool glassFirstFacet( float3 d, float3 n, float3 g, float ior, float blur, float u, float v, float c,
		float3& wi, bool& reflected ){
	const bool entering = dot( d, g ) < 0.0f;
	const float eta = entering ? 1.0f / ior : ior;
	const float3 nn = dot( d, n ) < 0.0f ? n : -n;		// faces the incoming ray
	const float ra = ggx::blurAlpha( blur, ior );
	const float3 nm = ggx::sampleRoughNormal( d, nn, ra, u, v );
	const float cosI = fminf_( 1.0f, -dot( d, nm ) );
	if( cosI <= 0.0f ) return false;		// a back-facing microfacet
	const float sin2T = eta * eta * fmaxf_( 0.0f, 1.0f - cosI * cosI );
	float F = 1.0f, cosT = 0.0f;
	if( sin2T < 1.0f ){
		cosT = sqrtf( 1.0f - sin2T );
		F = fresnelDielectric( cosI, cosT, eta );
	}
	reflected = c < F;
	if( reflected )
		wi = d + nm * ( 2.0f * cosI );
	else
		wi = d * eta + nm * ( eta * cosI - cosT );
	return length( wi ) > 1e-10f;
}

// where a ray along d meets such glass, on its face or on the microfacet that u, v pick (rough): the cosine there, the index on the ray's side
//  over the other's (the side by the true face g, as glassScatter), the refraction's sine squared. False: total reflection, or a microfacet that faces away
MRT_HD bool glassMeets( float3 d, float3 n, float3 g, float ior, bool rough, float blur, float u, float v, float& cosI, float& eta, float& sin2T ){
	eta = dot( d, g ) < 0.0f ? 1.0f / ior : ior;
	const float3 nn = dot( d, n ) < 0.0f ? n : -n;
	const float3 nm = rough ? ggx::sampleRoughNormal( d, nn, ggx::blurAlpha( blur, ior ), u, v ) : nn;
	cosI = fminf_( 1.0f, -dot( d, nm ) );
	sin2T = eta * eta * fmaxf_( 0.0f, 1.0f - cosI * cosI );
	return cosI > 0.0f && sin2T < 1.0f;
}

#ifdef MRT_GLASS_SPLIT
// the reflectance either of them picks by, for a path that follows both ways
//  (glass_split.h): then c = -1 asks them for the reflection, 2 for the refraction. 1:
//  total reflection, or a rough glass's microfacet that faces away. rough: glassFirstFacet's
MRT_HD float glassReflectance( float3 d, float3 n, float3 g, float ior, bool rough, float blur, float u, float v ){
	float cosI, eta, sin2T;
	return glassMeets( d, n, g, ior, rough, blur, u, v, cosI, eta, sin2T ) ? fresnelDielectric( cosI, sqrtf( 1.0f - sin2T ), eta ) : 1.0f;
}
#endif

} // namespace mrt

#endif
