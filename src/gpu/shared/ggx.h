// *****************************************************************************
//    file: gpu/shared/ggx.h
// purpose: microfacet.h's GGX in floats (local frame, z = normal), and the rough
//          mirror / rough dielectric of `gloss` and `blur` (mrt-95). bsdf.h (metal,
//          layered, the Phong mirror lobe) and glass.h (glassFirstFacet) share it.
// *****************************************************************************

#ifndef MRT_GPU_GGX_H
#define MRT_GPU_GGX_H

#include "hd.h"

namespace mrt {

//////////// GGX (microfacet.h): local frame, z = normal ////////////
namespace ggx {

MRT_HD float sqr( float x ){ return x * x; }

MRT_HD float D( float3 wm, float ax, float ay ){
	if( wm.z <= 0.0f ) return 0.0f;
	float e = sqr( wm.x / ax ) + sqr( wm.y / ay ) + sqr( wm.z );
	return 1.0f / ( PI * ax * ay * e * e );
}
MRT_HD float Lambda( float3 w, float ax, float ay ){
	float z2 = sqr( w.z );
	if( z2 <= 0.0f ) return 1e30f;
	float a2t2 = ( sqr( ax * w.x ) + sqr( ay * w.y ) ) / z2;
	return 0.5f * ( sqrtf( 1.0f + a2t2 ) - 1.0f );
}
MRT_HD float G1( float3 w, float ax, float ay ){ return 1.0f / ( 1.0f + Lambda( w, ax, ay ) ); }
MRT_HD float G2( float3 wo, float3 wi, float ax, float ay ){
	return 1.0f / ( 1.0f + Lambda( wo, ax, ay ) + Lambda( wi, ax, ay ) );
}
MRT_HD float3 schlick( float3 f0, float c ){
	float m = powf( fmaxf_( 0.0f, 1.0f - c ), 5.0f );
	return f3( f0.x + ( 1.0f - f0.x ) * m, f0.y + ( 1.0f - f0.y ) * m, f0.z + ( 1.0f - f0.z ) * m );
}
MRT_HD float schlick1( float f0, float c ){
	float m = powf( fmaxf_( 0.0f, 1.0f - c ), 5.0f );
	return f0 + ( 1.0f - f0 ) * m;
}
// Heitz 2018, listing 1
MRT_HD float3 sampleVNDF( float3 wo, float ax, float ay, float u1, float u2 ){
	float3 vh = normalize( f3( ax * wo.x, ay * wo.y, wo.z ) );
	float lensq = sqr( vh.x ) + sqr( vh.y );
	float3 t1 = lensq > 0.0f ? f3( -vh.y, vh.x, 0.0f ) / sqrtf( lensq ) : f3( 1, 0, 0 );
	float3 t2 = cross( vh, t1 );
	float r = sqrtf( u1 ), phi = 2.0f * PI * u2;
	float p1 = r * cosf( phi ), p2 = r * sinf( phi );
	float s = 0.5f * ( 1.0f + vh.z );
	p2 = ( 1.0f - s ) * sqrtf( fmaxf_( 0.0f, 1.0f - p1 * p1 ) ) + s * p2;
	float3 nh = t1 * p1 + t2 * p2 + vh * sqrtf( fmaxf_( 0.0f, 1.0f - p1 * p1 - p2 * p2 ) );
	return normalize( f3( ax * nh.x, ay * nh.y, fmaxf_( 1e-6f, nh.z ) ) );
}
MRT_HD float pdfVNDF( float3 wo, float3 wi, float ax, float ay ){
	float3 wm = wo + wi;
	float len = length( wm );
	if( len <= 1e-12f || wi.z <= 0.0f ) return 0.0f;
	wm = wm / len;
	return G1( wo, ax, ay ) * D( wm, ax, ay ) / ( 4.0f * wo.z );
}
// GGX without its Fresnel (microfacet.h evalCosNoF): D G2 / (4 cos_o), and cos(wo, wm)
//  for a Fresnel the caller supplies (a thin film's)
MRT_HD float evalCosNoF( float3 wo, float3 wi, float ax, float ay, float& cosH ){
	cosH = 0.0f;
	if( wi.z <= 0.0f || wo.z <= 0.0f ) return 0.0f;
	float3 wm = wo + wi;
	float len = length( wm );
	if( len <= 1e-12f ) return 0.0f;
	wm = wm / len;
	cosH = dot( wo, wm );
	return D( wm, ax, ay ) * G2( wo, wi, ax, ay ) / ( 4.0f * wo.z );
}
MRT_HD float3 evalCos( float3 f0, float3 wo, float3 wi, float ax, float ay ){
	if( wi.z <= 0.0f || wo.z <= 0.0f ) return f3( 0 );
	float3 wm = wo + wi;
	float len = length( wm );
	if( len <= 1e-12f ) return f3( 0 );
	wm = wm / len;
	float k = D( wm, ax, ay ) * G2( wo, wi, ax, ay ) / ( 4.0f * wo.z );
	return schlick( f0, dot( wo, wm ) ) * k;
}


/////////// mrt-95: `gloss` and `blur` as rough microfacet surfaces ///////////
// microfacet.h's ggx::glossAlpha ... roughWeight, in floats (the derivation and the
//  citations are there): a visible normal about nf (the normal facing the incoming d),
//  the ray reflected or refracted about it, weighted G2/G1. `gloss_cone on`
//  (LaunchParams::glossCone) keeps the 2007 cone in their place.

MRT_HD float glossAlpha( float g ){
	return fminf_( 1.0f, tanf( 0.5f * atanf( 0.365f * g ) ) );
}
MRT_HD float blurAlpha( float b, float ior ){
	const float k = 1.0f - 1.0f / fmaxf_( ior, 1.0001f );
	const float th = atanf( 0.365f * b ) / k;
	if( th >= 1.0f ) return 1.0f;
	return fminf_( 1.0f, tanf( th ) );
}

// the local frame about nf (microfacet.h RoughFrame)
struct RoughFrame {
	float3 x, y, z;
	MRT_HD explicit RoughFrame( float3 nf ) : z( nf ){
		const float3 ref = fabsf( nf.x ) < 0.9f ? f3( 1, 0, 0 ) : f3( 0, 1, 0 );
		x = normalize( cross( ref, nf ) );
		y = cross( nf, x );
	}
	MRT_HD float3 toLocal( float3 v ) const { return f3( dot( v, x ), dot( v, y ), dot( v, z ) ); }
	MRT_HD float3 toWorld( float3 v ) const { return x * v.x + y * v.y + z * v.z; }
};

// a visible microfacet normal (world) for the unit d at the unit nf facing it
MRT_HD float3 sampleRoughNormal( float3 d, float3 nf, float alpha, float u1, float u2 ){
	const RoughFrame fr( nf );
	float3 wo = fr.toLocal( -d );
	wo.z = fmaxf_( wo.z, 1e-6f );
	wo = normalize( wo );
	return fr.toWorld( sampleVNDF( wo, alpha, alpha, u1, u2 ) );
}

// the ray's weight G2(wo, wi) / G1(wo) about nf; 0 if wi is on the wrong side
MRT_HD float roughWeight( float3 d, float3 wi, float3 nf, float alpha, bool transmitted ){
	const RoughFrame fr( nf );
	float3 wo = fr.toLocal( -d );
	wo.z = fmaxf_( wo.z, 1e-6f );
	wo = normalize( wo );
	float3 w = fr.toLocal( wi );
	const float len = length( w );
	if( len <= 0.0f ) return 0.0f;
	w = w / len;
	if( transmitted ? w.z >= 0.0f : w.z <= 0.0f ) return 0.0f;
	return G2( wo, w, alpha, alpha ) / G1( wo, alpha, alpha );
}
// mrt-207 (microfacet.h): where a path goes on from rough glass, ( the camera's density toward the light over its cosine ) over
//  ( a lamp path's toward the camera over its own ), but for the index's square
MRT_HD float roughWay( float3 eye, float3 light, float3 nf, float alpha ){
	const RoughFrame fr( nf );
	return G1( normalize( fr.toLocal( eye ) ), alpha, alpha ) / G1( normalize( fr.toLocal( light ) ), alpha, alpha );
}

} // namespace ggx

} // namespace mrt

#endif
