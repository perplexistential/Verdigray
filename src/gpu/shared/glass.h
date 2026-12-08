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

// One glass interface (path.cc, photon.cc): d the incoming direction, n the surface
//  normal (outward), ior already at the path's wavelength. c picks reflection by
//  Fresnel. blur > 0: a rough GGX dielectric (mrt-95; ggx.h), u, v its visible
//  normal, Fresnel at that normal, and weight its G2/G1; with cone (`gloss_cone on`)
//  u, v jitter the refracted ray instead and weight is 1. Returns false if the new
//  direction is degenerate or lost. wi is not normalised (blur), as on the CPU.
MRT_HD bool glassScatter( float3 d, float3 n, float ior, float blur, bool cone, float u, float v, float c,
		float3& wi, bool& reflected, float& weight ){
	const bool entering = dot( d, n ) < 0.0f;
	const float eta = entering ? 1.0f / ior : ior;
	const float3 nn = entering ? n : -n;		// faces the incoming ray
	const bool rough = blur > 0.0f && !cone;
	const float ra = rough ? ggx::blurAlpha( blur, ior ) : 0.0f;
	const float3 nm = rough ? ggx::sampleRoughNormal( d, nn, ra, u, v ) : nn;
	const float cosI = fminf_( 1.0f, -dot( d, nm ) );
	weight = 1.0f;
	if( rough && cosI <= 0.0f ) return false;		// a back-facing microfacet
	const float sin2T = eta * eta * fmaxf_( 0.0f, 1.0f - cosI * cosI );
	float F = 1.0f, cosT = 0.0f;
	if( sin2T < 1.0f ){
		cosT = sqrtf( 1.0f - sin2T );
		F = fresnelDielectric( cosI, cosT, eta );
	}
	reflected = c < F;
	if( reflected )
		wi = d + nm * ( 2.0f * cosI );
	else{
		wi = d * eta + nm * ( eta * cosI - cosT );
		if( blur > 0.0f && cone ){
			float3 a, b;
			wi = normalize( wi );
			frameAround( wi, a, b );
			wi = wi + a * ( blur * ( u - 0.5f ) ) + b * ( blur * ( v - 0.5f ) );
		}
	}
	if( rough ){
		weight = ggx::roughWeight( d, wi, nn, ra, !reflected );
		if( weight <= 0.0f ) return false;		// scattered to the wrong side: lost
	}
	return length( wi ) > 1e-10f;
}

} // namespace mrt

#endif
