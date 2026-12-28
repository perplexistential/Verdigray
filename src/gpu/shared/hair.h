// *****************************************************************************
//    file: gpu/shared/hair.h
// purpose: The hair fibre BSDF on the GPU: hair_bsdf.h (Chiang, Bitterli, Tappan
//          and Burley 2016, as pbrt-v4's HairBxDF) ported to floats, line for line.
//          pbrt-v4 runs this same model in float; the only change from the CPU
//          code is the precision. Also the round B-spline curve maths that
//          hair.cc's strands need on the device (centre, tangent).
//
// The local frame is hair_bsdf.h's: x along the fibre, y and z across it,
// sin theta = w.x, phi = atan2( w.z, w.y ); h in [-1, 1] where the ray struck
// across the fibre's width. evalCos() returns f |cos theta_i|, as the CPU's.
// *****************************************************************************

#ifndef MRT_GPU_HAIR_H
#define MRT_GPU_HAIR_H

#include "hd.h"

namespace mrt {
namespace hair {

enum { P_MAX = 3 };

MRT_HD float sqr( float x ){ return x * x; }
MRT_HD float safeSqrt( float x ){ return sqrtf( fmaxf_( 0.0f, x ) ); }
MRT_HD float safeASin( float x ){ return asinf( clampf( x, -1.0f, 1.0f ) ); }

MRT_HD float I0( float x ){
	// mrt-207: as many terms as it takes (pbrt stops at 10: 2% low at x = 12)
	float val = 1, term = 1;
	const float q = 0.25f * x * x;
	for( int i = 1; i < 30 && term > 1e-8f * val; ++i ){
		term *= q / (float)( i * i );
		val += term;
	}
	return val;
}
MRT_HD float logI0( float x ){
	// mrt-207: the whole 1 / (8x), and the next term (hair_bsdf.h)
	if( x > 12 )
		return x + 0.5f * ( -logf( 2 * PI ) + logf( 1 / x ) ) + 1 / ( 8 * x ) + 1 / ( 16 * x * x );
	return logf( I0( x ) );
}
MRT_HD float logistic( float x, float s ){
	x = fabsf( x );
	return expf( -x / s ) / ( s * sqr( 1 + expf( -x / s ) ) );
}
MRT_HD float logisticCDF( float x, float s ){ return 1 / ( 1 + expf( -x / s ) ); }
MRT_HD float trimmedLogistic( float x, float s, float a, float b ){
	return logistic( x, s ) / ( logisticCDF( b, s ) - logisticCDF( a, s ) );
}
MRT_HD float sampleTrimmedLogistic( float u, float s, float a, float b ){
	const float pa = logisticCDF( a, s ), pb = logisticCDF( b, s );
	u = clampf( pa + u * ( pb - pa ), 1e-7f, 1.0f - 1e-7f );
	const float x = -s * logf( 1 / u - 1 );
	return clampf( x, a, b );
}
// unpolarised Fresnel reflectance of a dielectric (pbrt FrDielectric)
MRT_HD float frDielectric( float cosI, float eta ){
	cosI = clampf( cosI, -1.0f, 1.0f );
	if( cosI < 0 ){ eta = 1 / eta;  cosI = -cosI; }
	const float sin2T = ( 1 - cosI * cosI ) / ( eta * eta );
	if( sin2T >= 1 ) return 1;
	const float cosT = safeSqrt( 1 - sin2T );
	const float rpa = ( eta * cosI - cosT ) / ( eta * cosI + cosT ),
	            rpe = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
	return ( rpa * rpa + rpe * rpe ) / 2;
}
MRT_HD float Mp( float cosTi, float cosTo, float sinTi, float sinTo, float v ){
	const float a = cosTi * cosTo / v, b = sinTi * sinTo / v;
	return v <= .1f ? expf( logI0( a ) - b - 1 / v + 0.6931f + logf( 1 / ( 2 * v ) ) )
	                : ( expf( -b ) * I0( a ) ) / ( sinhf( 1 / v ) * 2 * v );
}
MRT_HD float Phi( int p, float gammaO, float gammaT ){ return 2 * p * gammaT - 2 * gammaO + p * PI; }
MRT_HD float Np( float phi, int p, float s, float gammaO, float gammaT ){
	float dphi = phi - Phi( p, gammaO, gammaT );
	while( dphi > PI ) dphi -= 2 * PI;
	while( dphi < -PI ) dphi += 2 * PI;
	return trimmedLogistic( dphi, s, -PI, PI );
}
// finite (not NaN, not infinite); a compare, so fast math keeps it
MRT_HD bool finitef( float x ){ return fabsf( x ) <= 3.4e38f; }
MRT_HD float3 expNeg( float3 s, float len ){ return f3( expf( -s.x * len ), expf( -s.y * len ), expf( -s.z * len ) ); }

// hair_bsdf.h's BSDF. sigmaA (per unit fibre radius), eta, betaM, betaN and
//  alpha (degrees) come from hair_params (the host converts colour / melanin)
struct Bsdf {
	float h, eta, gammaO, s;
	float3 sigmaA;
	float v[P_MAX + 1];
	float sin2kAlpha[P_MAX], cos2kAlpha[P_MAX];

	MRT_HD void init( float h_, float3 sigmaA_, float eta_, float betaM, float betaN, float alphaDeg ){
		h = clampf( h_, -1.0f, 1.0f );
		eta = eta_;
		sigmaA = sigmaA_;
		const float bm = clampf( betaM, 0, 1 ), bn = clampf( betaN, 0, 1 );
		v[0] = sqr( 0.726f * bm + 0.812f * sqr( bm ) + 3.7f * powf( bm, 20 ) );
		v[1] = .25f * v[0];
		v[2] = 4 * v[0];
		v[3] = v[2];
		for( int p = 0; p <= P_MAX; p++ ) v[p] = fmaxf_( v[p], 1e-4f );
		s = 0.626657069f * ( 0.265f * bn + 1.194f * sqr( bn ) + 5.372f * powf( bn, 22 ) );
		s = fmaxf_( s, 1e-3f );
		sin2kAlpha[0] = sinf( alphaDeg * PI / 180.0f );
		cos2kAlpha[0] = safeSqrt( 1 - sqr( sin2kAlpha[0] ) );
		for( int i = 1; i < P_MAX; ++i ){
			sin2kAlpha[i] = 2 * cos2kAlpha[i-1] * sin2kAlpha[i-1];
			cos2kAlpha[i] = sqr( cos2kAlpha[i-1] ) - sqr( sin2kAlpha[i-1] );
		}
		gammaO = safeASin( h );
	}

	// the cuticle scales tilt each lobe's cone (pbrt: R by -2a, TT by a, TRT by 4a)
	MRT_HD void tilt( int p, float sinTo, float cosTo, float& sinTpo, float& cosTpo ) const {
		if( p == 0 ){
			sinTpo = sinTo * cos2kAlpha[1] - cosTo * sin2kAlpha[1];
			cosTpo = cosTo * cos2kAlpha[1] + sinTo * sin2kAlpha[1];
		}
		else if( p == 1 ){
			sinTpo = sinTo * cos2kAlpha[0] + cosTo * sin2kAlpha[0];
			cosTpo = cosTo * cos2kAlpha[0] - sinTo * sin2kAlpha[0];
		}
		else if( p == 2 ){
			sinTpo = sinTo * cos2kAlpha[2] + cosTo * sin2kAlpha[2];
			cosTpo = cosTo * cos2kAlpha[2] - sinTo * sin2kAlpha[2];
		}
		else{ sinTpo = sinTo;  cosTpo = cosTo; }
		cosTpo = fabsf( cosTpo );
	}
	// one pass through the fibre's inside
	MRT_HD float3 transmittance( float sinTo, float cosTo, float cosTt, float& gammaT ) const {
		const float etap = safeSqrt( eta * eta - sqr( sinTo ) ) / fmaxf_( cosTo, 1e-12f );
		const float sinGt = h / etap, cosGt = safeSqrt( 1 - sqr( sinGt ) );
		gammaT = safeASin( sinGt );
		const float len = 2 * cosGt / fmaxf_( cosTt, 1e-12f );
		return expNeg( sigmaA, len );
	}
	MRT_HD void Ap( float cosTo, float3 T, float3 ap[P_MAX + 1] ) const {
		const float cosGo = safeSqrt( 1 - sqr( h ) );
		const float f = frDielectric( cosTo * cosGo, eta );
		ap[0] = f3( f );
		ap[1] = T * sqr( 1 - f );
		for( int p = 2; p < P_MAX; ++p )
			ap[p] = mul( ap[p-1], T ) * f;
		float3 rest;
		float d;
		d = 1 - T.x * f;  rest.x = d > 0 ? ap[P_MAX-1].x * f * T.x / d : 0.0f;
		d = 1 - T.y * f;  rest.y = d > 0 ? ap[P_MAX-1].y * f * T.y / d : 0.0f;
		d = 1 - T.z * f;  rest.z = d > 0 ? ap[P_MAX-1].z * f * T.z / d : 0.0f;
		ap[P_MAX] = rest;
	}
	MRT_HD void ApPDF( float cosTo, float apPdf[P_MAX + 1] ) const {
		const float sinTo = safeSqrt( 1 - sqr( cosTo ) );
		const float sinTt = sinTo / eta, cosTt = safeSqrt( 1 - sqr( sinTt ) );
		float gammaT;
		const float3 T = transmittance( sinTo, cosTo, cosTt, gammaT );
		float3 ap[P_MAX + 1];
		Ap( cosTo, T, ap );
		float sum = 0;
		for( int i = 0; i <= P_MAX; ++i ) sum += mean3( ap[i] );
		for( int i = 0; i <= P_MAX; ++i ) apPdf[i] = sum > 0 ? mean3( ap[i] ) / sum : ( i == 0 ? 1.0f : 0.0f );
	}

	// f(wo, wi) |cos theta_i|
	MRT_HD float3 evalCos( float3 wo, float3 wi ) const {
		const float sinTo = wo.x, cosTo = safeSqrt( 1 - sqr( sinTo ) );
		const float phiO = atan2f( wo.z, wo.y );
		const float sinTi = wi.x, cosTi = safeSqrt( 1 - sqr( sinTi ) );
		const float phiI = atan2f( wi.z, wi.y );
		const float sinTt = sinTo / eta, cosTt = safeSqrt( 1 - sqr( sinTt ) );
		float gammaT;
		const float3 T = transmittance( sinTo, cosTo, cosTt, gammaT );
		const float phi = phiI - phiO;
		float3 ap[P_MAX + 1];
		Ap( cosTo, T, ap );
		float3 fsum = f3( 0 );
		for( int p = 0; p < P_MAX; ++p ){
			float sinTpo, cosTpo;
			tilt( p, sinTo, cosTo, sinTpo, cosTpo );
			fsum += ap[p] * ( Mp( cosTi, cosTpo, sinTi, sinTpo, v[p] ) * Np( phi, p, s, gammaO, gammaT ) );
		}
		fsum += ap[P_MAX] * ( Mp( cosTi, cosTo, sinTi, sinTo, v[P_MAX] ) / ( 2 * PI ) );
		if( !finitef( fsum.x ) || !finitef( fsum.y ) || !finitef( fsum.z ) ) return f3( 0 );
		return fsum;
	}
	MRT_HD float pdf( float3 wo, float3 wi ) const {
		const float sinTo = wo.x, cosTo = safeSqrt( 1 - sqr( sinTo ) );
		const float phiO = atan2f( wo.z, wo.y );
		const float sinTi = wi.x, cosTi = safeSqrt( 1 - sqr( sinTi ) );
		const float phiI = atan2f( wi.z, wi.y );
		const float etap = safeSqrt( eta * eta - sqr( sinTo ) ) / fmaxf_( cosTo, 1e-12f );
		const float gammaT = safeASin( h / etap );
		float apPdf[P_MAX + 1];
		ApPDF( cosTo, apPdf );
		const float phi = phiI - phiO;
		float pd = 0;
		for( int p = 0; p < P_MAX; ++p ){
			float sinTpo, cosTpo;
			tilt( p, sinTo, cosTo, sinTpo, cosTpo );
			pd += Mp( cosTi, cosTpo, sinTi, sinTpo, v[p] ) * apPdf[p] * Np( phi, p, s, gammaO, gammaT );
		}
		pd += Mp( cosTi, cosTo, sinTi, sinTo, v[P_MAX] ) * apPdf[P_MAX] / ( 2 * PI );
		return finitef( pd ) ? pd : 0.0f;
	}
	// wi for wo (u0 picks the lobe, then is reused for N_p, as in pbrt)
	MRT_HD bool sample( float3 wo, float u0, float u1, float u2, float3& wi ) const {
		const float sinTo = wo.x, cosTo = safeSqrt( 1 - sqr( sinTo ) );
		const float phiO = atan2f( wo.z, wo.y );
		float apPdf[P_MAX + 1];
		ApPDF( cosTo, apPdf );
		int p = 0;
		float uc = u0;
		for( ; p < P_MAX; ++p ){
			if( uc < apPdf[p] ) break;
			uc -= apPdf[p];
		}
		uc = fminf_( 1.0f - 1e-7f, apPdf[p] > 0 ? uc / apPdf[p] : 0.5f );
		uc = fmaxf_( 0.0f, uc );
		float sinTpo, cosTpo;
		tilt( p, sinTo, cosTo, sinTpo, cosTpo );
		const float cosTheta = 1 + v[p] * logf( fmaxf_( u1, 1e-5f ) + ( 1 - u1 ) * expf( -2 / v[p] ) );
		const float sinTheta = safeSqrt( 1 - sqr( cosTheta ) );
		const float cosPhi = cosf( 2 * PI * u2 );
		const float sinTi = clampf( -cosTheta * sinTpo + sinTheta * cosPhi * cosTpo, -1.0f, 1.0f );
		const float cosTi = safeSqrt( 1 - sqr( sinTi ) );
		const float etap = safeSqrt( eta * eta - sqr( sinTo ) ) / fmaxf_( cosTo, 1e-12f );
		const float gammaT = safeASin( h / etap );
		const float dphi = p < P_MAX ? Phi( p, gammaO, gammaT ) + sampleTrimmedLogistic( uc, s, -PI, PI )
		                             : 2 * PI * uc;
		const float phiI = phiO + dphi;
		wi = f3( sinTi, cosTi * cosf( phiI ), cosTi * sinf( phiI ) );
		return finitef( wi.x ) && finitef( wi.y ) && finitef( wi.z );
	}
};

// hair_bsdf.h's sigmaA() from a colour (pbrt SigmaAFromReflectance, Chiang eq. 9): the
//  absorption a `curves` file's colour stands for at a point of the strand (hair.h)
MRT_HD float3 sigmaFromColor( float3 c, float betaN ){
	const float bn = clampf( betaN, 0, 1 );
	const float k = 5.969f - 0.215f * bn + 2.532f * bn * bn - 10.73f * bn * bn * bn
		+ 5.574f * bn * bn * bn * bn + 0.245f * bn * bn * bn * bn * bn;
	const float lx = logf( clampf( c.x, 1e-4f, 1.0f ) ) / k, ly = logf( clampf( c.y, 1e-4f, 1.0f ) ) / k,
	            lz = logf( clampf( c.z, 1e-4f, 1.0f ) ) / k;
	return f3( lx * lx, ly * ly, lz * lz );
}

// a round uniform cubic B-spline segment (hair.cc's Embree curves, OptiX's
//  ROUND_CUBIC_BSPLINE): its centre and its tangent (derivative) at u in [0, 1]
MRT_HD float3 bsplineCentre( float4 p0, float4 p1, float4 p2, float4 p3, float u ){
	const float t = 1 - u;
	const float b0 = t * t * t / 6, b1 = ( 3 * u * u * u - 6 * u * u + 4 ) / 6,
	            b2 = ( -3 * u * u * u + 3 * u * u + 3 * u + 1 ) / 6, b3 = u * u * u / 6;
	return f3( b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
	           b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
	           b0 * p0.z + b1 * p1.z + b2 * p2.z + b3 * p3.z );
}
// hair.cc intersect's tangent (the same weights)
MRT_HD float3 bsplineTangent( float4 p0, float4 p1, float4 p2, float4 p3, float u ){
	const float w0 = -3 * ( 1 - u ) * ( 1 - u ), w1 = 9 * u * u - 12 * u,
	            w2 = -9 * u * u + 6 * u + 3, w3 = 3 * u * u;
	return f3( w0 * p0.x + w1 * p1.x + w2 * p2.x + w3 * p3.x,
	           w0 * p0.y + w1 * p1.y + w2 * p2.y + w3 * p3.y,
	           w0 * p0.z + w1 * p1.z + w2 * p2.z + w3 * p3.z ) * ( 1.0f / 6.0f );
}

// the radius at u (the same weights as the centre: Embree and OptiX interpolate it so)
MRT_HD float bsplineRadius( float4 p0, float4 p1, float4 p2, float4 p3, float u ){
	const float t = 1 - u;
	return ( t * t * t * p0.w + ( 3 * u * u * u - 6 * u * u + 4 ) * p1.w
	       + ( -3 * u * u * u + 3 * u * u + 3 * u + 1 ) * p2.w + u * u * u * p3.w ) / 6;
}
// and its derivative
MRT_HD float bsplineRadiusSlope( float4 p0, float4 p1, float4 p2, float4 p3, float u ){
	const float t = 1 - u;
	return ( -t * t * p0.w + ( 3 * u * u - 4 * u ) * p1.w + ( -3 * u * u + 2 * u + 1 ) * p2.w + u * u * p3.w ) / 2;
}
// the centre's second derivative at u
MRT_HD float3 bsplineCurvature( float4 p0, float4 p1, float4 p2, float4 p3, float u ){
	const float w0 = 1 - u, w1 = 3 * u - 2, w2 = 1 - 3 * u, w3 = u;
	return f3( w0 * p0.x + w1 * p1.x + w2 * p2.x + w3 * p3.x,
	           w0 * p0.y + w1 * p1.y + w2 * p2.y + w3 * p3.y,
	           w0 * p0.z + w1 * p1.z + w2 * p2.z + w3 * p3.z );
}
// how far x is outside the segment's tube (negative: inside), u the nearest point of
//  the centre line (u in [0,1]: the ends are round, as the swept spheres are).
//  The nearest point: the best of 9 samples, then Newton on (c(u) - x).c'(u) = 0
MRT_HD float tubeDistance( const float4* P, float3 x, float& u ){
	float best = 1e30f;
	u = 0.0f;
	for( int k = 0; k <= 8; k++ ){
		const float uk = k * 0.125f;
		const float3 c = bsplineCentre( P[0], P[1], P[2], P[3], uk );
		const float dd = dot( c - x, c - x );
		if( dd < best ){ best = dd;  u = uk; }
	}
	for( int it = 0; it < 4; it++ ){
		const float3 c = bsplineCentre( P[0], P[1], P[2], P[3], u ) - x;
		const float3 d1 = bsplineTangent( P[0], P[1], P[2], P[3], u );
		const float3 d2 = bsplineCurvature( P[0], P[1], P[2], P[3], u );
		const float f = dot( c, d1 ), df = dot( d1, d1 ) + dot( c, d2 );
		if( !( df > 0.0f ) ) break;
		u = fminf( 1.0f, fmaxf( 0.0f, u - f / df ) );
	}
	return length( bsplineCentre( P[0], P[1], P[2], P[3], u ) - x ) - bsplineRadius( P[0], P[1], P[2], P[3], u );
}

} // namespace hair
} // namespace mrt

#endif
