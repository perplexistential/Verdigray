// *****************************************************************************
//    file: gpu/shared/bsdf.h
// purpose: The GPU's materials, and its ONE material-dispatch point: Bsdf.
//          path.cc's evalF / pdfB / highlight lambdas and its bounce branch,
//          with microfacet.h (GGX) and principled.h (Layered) ported to floats.
//
// Bsdf is built once per path vertex (programs.cu) and answers four questions:
//   evalF(wi)       BSDF x cos(theta_i) toward wi (the light samples)
//   pdf(wi)         the solid-angle pdf the bounce would pick wi with (MIS)
//   highlight(wi)   the Phong highlight, a direct-light-only term (Phong only)
//   sample(...)     the bounce: a direction, the throughput factor, its pdf
// A new material (feature groups, gpu/README.md): a MatKind, its parameters in
// types.h's GpuMaterial, and a case in each of the four, here and nowhere else.
// *****************************************************************************

#ifndef MRT_GPU_BSDF_H
#define MRT_GPU_BSDF_H

#include "hd.h"
#include "sampling.h"
#include "types.h"
#include "hair.h"
#include "thin_film.h"
#include "ggx.h"
#include "layered_walk.h"

namespace mrt {

// microfacet.h metalTangent: along the brushing, around brush_center, or any
MRT_HD float3 metalTangent( const GpuMaterial& m, float3 p, float3 n ){
	float3 t = f3( 0 );
	if( m.hasBrushCenter )   t = cross( n, p - m.brushCenter );
	else if( m.hasTangent )  t = m.tangent - n * dot( n, m.tangent );
	if( length( t ) < 1e-6f )
		t = cross( fabsf( n.x ) < 0.9f ? f3( 1, 0, 0 ) : f3( 0, 1, 0 ), n );
	return normalize( t );
}

//////////// principled.h: the layers, and a thin film on the top interface ////////////
namespace principled {

MRT_HD float charlieD( float cosH, float a ){
	float inv = 1.0f / a, sin2 = fmaxf_( 0.0f, 1.0f - cosH * cosH );
	return ( 2.0f + inv ) * powf( sin2, 0.5f * inv ) / ( 2.0f * PI );
}
MRT_HD float sheenV( float ci, float co ){ return 1.0f / ( 4.0f * fmaxf_( 1e-6f, ci + co - ci * co ) ); }
MRT_HD float sheenCos( float3 wo, float3 wi, float a ){
	if( wi.z <= 0.0f || wo.z <= 0.0f ) return 0.0f;
	float3 h = wo + wi;
	float len = length( h );
	if( len <= 1e-12f ) return 0.0f;
	return charlieD( h.z / len, a ) * sheenV( wi.z, wo.z ) * wi.z;
}
MRT_HD float sheenAlbedo( const GpuMaterial& m, float co ){
	if( m.sheen <= 0.0f ) return 0.0f;
	float x = clampf( co, 0, 1 ) * SHEEN_E_N - 0.5f;
	int i = (int)floorf( x );
	i = i < 0 ? 0 : i > SHEEN_E_N - 2 ? SHEEN_E_N - 2 : i;
	float t = clampf( x - i, 0, 1 );
	return m.sheenE[i] * ( 1.0f - t ) + m.sheenE[i + 1] * t;
}

struct Layered {
	bool metal, plastic;
	float3 f0;  float ax, ay;  float3 kd;
	float coat, coatA, sheen, sheenA;
	float3 csheen, wo;
	float above, pSpec, pDiff, pCoat, pSheen;
	// thin film (thin_film.h): on the coat, or (no coat) on the metal/plastic base
	thinfilm::Film fl;
	bool filmCoat, filmBase;
	float3 aboveV;			// filmCoat: `above` per channel

	//  ax_, ay_: the base's alphas here (Bsdf::init: the material's, or the maps')
	MRT_HD void init( const GpuMaterial& L, bool isMetal, float3 metalF0, float3 albedo, float3 woL,
			const thinfilm::Film* film, float ax_, float ay_ ){
		metal = isMetal;  plastic = !isMetal && L.plastic;
		filmCoat = filmBase = false;
		aboveV = f3( 0 );
		if( film ){
			fl = *film;
			filmCoat = L.coat > 0.0f;
			filmBase = !filmCoat && ( metal || plastic );
		}
		ax = ax_;  ay = ay_;
		coat = L.coat;  coatA = L.coatAlpha;  sheen = L.sheen;  sheenA = L.sheenAlpha;
		wo = woL;
		float r = ( L.ior - 1.0f ) / ( L.ior + 1.0f ), F0p = r * r;
		f0 = metal ? metalF0 : f3( F0p );
		kd = metal ? f3( 0 ) : albedo;
		float lum = 0.3f * albedo.x + 0.6f * albedo.y + 0.1f * albedo.z;
		float3 tint = lum > 0.0f ? albedo / lum : f3( 1 );
		csheen = f3( 1 ) * ( 1.0f - L.sheenTint ) + tint * L.sheenTint;
		csheen = f3( fmaxf_( 0, csheen.x ), fmaxf_( 0, csheen.y ), fmaxf_( 0, csheen.z ) );
		const float co = wo.z;
		float Fc = coat * ggx::schlick1( 0.04f, co );
		float3 FcV = f3( 0 );
		if( filmCoat ){
			FcV = fl.R( co ) * coat;
			Fc = mean3( FcV );
		}
		float Es = sheen > 0.0f ? sheen * fminf_( 1.0f, max3( csheen ) ) * sheenAlbedo( L, co ) : 0.0f;
		above = ( 1.0f - Fc ) * ( 1.0f - Es );
		if( filmCoat )
			aboveV = ( f3( 1 ) - FcV ) * ( 1.0f - Es );
		const float Ffilm = filmBase ? mean3( fl.R( co ) ) : 0.0f;
		float wCoat = Fc, wSheen = ( 1.0f - Fc ) * Es, wSpec, wDiff;
		float mkd = mean3( kd );
		if( metal ){
			wSpec = above * ( filmBase ? Ffilm : mean3( ggx::schlick( f0, co ) ) );
			wDiff = 0.0f;
		}
		else if( plastic ){
			float F = filmBase ? Ffilm : ggx::schlick1( F0p, co );
			wSpec = above * F;
			wDiff = above * mkd * ( 1.0f - F );
		}
		else{
			wSpec = 0.0f;
			wDiff = above * mkd;
		}
		float sum = wCoat + wSheen + wSpec + wDiff;
		if( sum <= 0.0f ){ pSpec = pDiff = pCoat = pSheen = 0.0f; return; }
		if( wCoat > 0.0f ) wCoat = fmaxf_( wCoat, 0.15f * sum );
		if( wSpec > 0.0f ) wSpec = fmaxf_( wSpec, 0.15f * sum );
		sum = wCoat + wSheen + wSpec + wDiff;
		pCoat = wCoat / sum;  pSheen = wSheen / sum;  pSpec = wSpec / sum;  pDiff = wDiff / sum;
	}
	MRT_HD bool valid( void ) const { return pCoat + pSheen + pSpec + pDiff > 0.0f; }

	MRT_HD float3 evalCos( float3 wi ) const {
		if( wi.z <= 0.0f || wo.z <= 0.0f ) return f3( 0 );
		float3 base = f3( 0 );
		if( filmBase ){
			float cosH;
			const float k = ggx::evalCosNoF( wo, wi, ax, ay, cosH );
			if( k > 0.0f ) base = fl.R( cosH ) * k;
		}
		else if( metal || plastic )
			base = ggx::evalCos( f0, wo, wi, ax, ay );
		if( plastic ){
			float a = 1.0f - powf( 1.0f - 0.5f * wi.z, 5.0f ), b = 1.0f - powf( 1.0f - 0.5f * wo.z, 5.0f );
			base += kd * ( 28.0f / ( 23.0f * PI ) * ( 1.0f - f0.x ) * a * b * wi.z );
		}
		else if( !metal )
			base += kd * ( wi.z * INV_PI );
		float3 f = filmCoat ? mul( base, aboveV ) : base * above;
		if( sheen > 0.0f )
			f += csheen * ( sheen * ( 1.0f - ( filmCoat ? mean3( fl.R( wo.z ) ) * coat
			                                          : coat * ggx::schlick1( 0.04f, wo.z ) ) ) * sheenCos( wo, wi, sheenA ) );
		if( filmCoat ){
			float cosH;
			const float k = ggx::evalCosNoF( wo, wi, coatA, coatA, cosH );
			if( k > 0.0f ) f += fl.R( cosH ) * ( k * coat );
		}
		else if( coat > 0.0f )
			f += ggx::evalCos( f3( 0.04f ), wo, wi, coatA, coatA ) * coat;
		return f;
	}
	MRT_HD float pdf( float3 wi ) const {
		if( wi.z <= 0.0f ) return 0.0f;
		float p = ( pDiff + pSheen ) * wi.z * INV_PI;
		if( pSpec > 0.0f ) p += pSpec * ggx::pdfVNDF( wo, wi, ax, ay );
		if( pCoat > 0.0f ) p += pCoat * ggx::pdfVNDF( wo, wi, coatA, coatA );
		return p;
	}
	MRT_HD bool sample( float u, float v, float c, float3& wi ) const {
		if( c < pSpec || c < pSpec + pCoat ){
			float a = c < pSpec ? ax : coatA, b = c < pSpec ? ay : coatA;
			float3 wm = ggx::sampleVNDF( wo, a, b, u, v );
			wi = wm * ( 2.0f * dot( wo, wm ) ) - wo;
			return wi.z > 0.0f;
		}
		float x, y;
		concentricDisc( u, v, x, y );
		wi = f3( x, y, sqrtf( fmaxf_( 0.0f, 1.0f - x * x - y * y ) ) );
		return wi.z > 0.0f;
	}
};

} // namespace principled

// a thin film (thin_film.h) as layered_walk.h reads it
struct LwFilm {
	const thinfilm::Film* f;
	MRT_HD lw::V3<float> rgb( float c ) const { const float3 r = f->R( c ); return lw::v3( r.x, r.y, r.z ); }
};
MRT_HD lw::V3<float> toLw( float3 v ){ return lw::v3( v.x, v.y, v.z ); }
MRT_HD float3 fromLw( lw::V3<float> v ){ return f3( v.x, v.y, v.z ); }

// skin.h's mapped(): a metal's or a plastic's two alphas where the maps speak: roughness_map's
//  value (mapRough >= 0) becomes their geometric mean, their ratio kept; then the bump's lost
//  slopes (bumpVar, per axis) widen each (Hery, Kass, Ling 2014 Eq. 3)
MRT_HD void mappedAlpha( float& ax, float& ay, float mapRough, float bumpVar ){
	if( mapRough >= 0.0f ){
		const float a = fmaxf_( 1e-3f, mapRough * mapRough ), g = sqrtf( ax * ay );
		if( g > 0.0f ){ ax = ax / g * a;  ay = ay / g * a; }
		else ax = ay = a;
		ax = clampf( ax, 1e-3f, 1.0f );
		ay = clampf( ay, 1e-3f, 1.0f );
	}
	if( bumpVar > 0.0f ){
		ax = fminf_( 1.0f, sqrtf( ax * ax + 2.0f * bumpVar ) );
		ay = fminf_( 1.0f, sqrtf( ay * ay + 2.0f * bumpVar ) );
	}
}

// skin::Lobes (skin.h): f cos of the two lobes' mix, the density a direction is drawn with,
//  a direction. Each its own function, not inlined: Bsdf's evalF / pdf / sample are inlined at
//  every use in tracePath, and what is new there is paid once per copy by OptiX's first
//  compile (topics/verdigray-light-method, the trap)
MRT_HD_CALL float3 lobesEval( float f0, float3 woL, float3 wiL, float a1, float a2, float w1 ){
	float3 f = ggx::evalCos( f3( f0 ), woL, wiL, a1, a1 ) * w1;
	if( w1 < 1.0f ) f = f + ggx::evalCos( f3( f0 ), woL, wiL, a2, a2 ) * ( 1.0f - w1 );
	return f;
}
MRT_HD_CALL float lobesPdf( float3 woL, float3 wiL, float a1, float a2, float w1 ){
	float p = w1 * ggx::pdfVNDF( woL, wiL, a1, a1 );
	if( w1 < 1.0f ) p += ( 1.0f - w1 ) * ggx::pdfVNDF( woL, wiL, a2, a2 );
	return p;
}
MRT_HD_CALL float3 lobesSample( float3 woL, float a1, float a2, float w1, float u, float v ){
	float a = a1;
	if( w1 < 1.0f ){
		if( u < w1 ) u = u / w1;
		else{ u = ( u - w1 ) / ( 1.0f - w1 );  a = a2; }
	}
	const float3 wm = ggx::sampleVNDF( woL, a, a, fminf_( u, 0.999999f ), v );
	return wm * ( 2.0f * dot( woL, wm ) ) - woL;
}
// skin::Lobes::E: the mix's directional albedo from its table T (rows of LOBE_ROW by
//  roughness), at the cosine's place (i, t) in a row
MRT_HD_CALL float lobesE( const float* T, int j1, float t1, int j2, float t2, float w1, int i, float t ){
	const float* r1 = T + j1 * LOBE_ROW;
	const float e1 = ( r1[i] * ( 1.0f - t ) + r1[i + 1] * t ) * ( 1.0f - t1 )
		+ ( r1[LOBE_ROW + i] * ( 1.0f - t ) + r1[LOBE_ROW + i + 1] * t ) * t1;
	if( w1 >= 1.0f ) return e1;
	const float* r2 = T + j2 * LOBE_ROW;
	const float e2 = ( r2[i] * ( 1.0f - t ) + r2[i + 1] * t ) * ( 1.0f - t2 )
		+ ( r2[LOBE_ROW + i] * ( 1.0f - t ) + r2[LOBE_ROW + i + 1] * t ) * t2;
	return w1 * e1 + ( 1.0f - w1 ) * e2;
}
// skin.h, f cos toward wiL: fuzz + (1 - Es) (the lobes + what goes under). under: the
//  diffuse's part, already with its share and coupling (0 for the bounce's own weight)
MRT_HD_CALL float3 skinF( float3 under, float3 kS, float f0, float3 woL, float3 wiL, float a1, float a2, float w1,
		float shW, float shK, float shA, float3 cSheen ){
	float3 f = under + mul( kS, lobesEval( f0, woL, wiL, a1, a2, w1 ) );
	if( shW > 0.0f ) f = f * shK + cSheen * ( shW * principled::sheenCos( woL, wiL, shA ) );
	return f;
}
// the bounce's pick among the fuzz (cosine, with pSh) and the lobes: the direction and the
//  pick's density; false: scattered below the surface, lost
MRT_HD_CALL bool skinPick( float3 woL, float a1, float a2, float w1, float pSh, float u, float v, float3& wiL, float& pl ){
	if( pSh > 0.0f && u < pSh ){
		float x, y;
		concentricDisc( u / pSh, v, x, y );
		wiL = f3( x, y, sqrtf( fmaxf_( 0.0f, 1.0f - x * x - y * y ) ) );
	}
	else
		wiL = lobesSample( woL, a1, a2, w1, pSh > 0.0f ? ( u - pSh ) / ( 1.0f - pSh ) : u, v );
	if( wiL.z <= 0.0f ) return false;
	pl = pSh * wiL.z * INV_PI + ( 1.0f - pSh ) * lobesPdf( woL, wiL, a1, a2, w1 );
	return pl > 0.0f;
}

// traced layers (mrt-97, path.cc's tlay): the coat and the plastic's skin are dielectric
//  interfaces the light refracts through (layered_walk.h); film: NULL or the film here
//  ax, ay: the base's alphas here (Bsdf::init: the material's, or the maps')
MRT_HD void initTracedLayers( lw::Coated<float, LwFilm>& t, const GpuMaterial& L, bool isMetal,
		float3 f0, float3 albedo, float3 woL, const LwFilm* film, float ax, float ay ){
	const bool plastic = !isMetal && L.plastic, coat = L.coat > 0.0f;
	t.wo = toLw( woL );
	t.W = L.coat;
	t.coat.top.eta = 1.5f;  t.coat.top.ax = t.coat.top.ay = L.coatAlpha;  t.coat.top.film = coat ? film : nullptr;
	t.coat.bottom.conductor = isMetal;  t.coat.bottom.kd = toLw( albedo );  t.coat.bottom.f0 = toLw( f0 );
	t.coat.bottom.ax = ax;  t.coat.bottom.ay = ay;
	t.base = isMetal ? lw::BASE_METAL : plastic ? lw::BASE_PLASTIC : lw::BASE_LAMBERT;
	t.plastic.top.eta = L.ior;  t.plastic.top.ax = ax;  t.plastic.top.ay = ay;  t.plastic.top.film = coat ? nullptr : film;
	t.plastic.bottom.conductor = false;  t.plastic.bottom.kd = toLw( albedo );  t.plastic.bottom.f0 = toLw( f0 );
	t.plastic.bottom.ax = ax;  t.plastic.bottom.ay = ay;
	t.kd = toLw( albedo );  t.f0 = toLw( f0 );
	t.ax = ax;  t.ay = ay;
	t.metalFilm = coat ? nullptr : film;
	// the sheen as principled::Layered has it (Burley 2012 tint, KHR albedo scaling)
	const float lum = 0.3f * albedo.x + 0.6f * albedo.y + 0.1f * albedo.z;
	const float3 tint = lum > 0.0f ? albedo / lum : f3( 1 );
	float3 cs = f3( 1 ) * ( 1.0f - L.sheenTint ) + tint * L.sheenTint;
	cs = f3( fmaxf_( 0, cs.x ), fmaxf_( 0, cs.y ), fmaxf_( 0, cs.z ) );
	t.sheen = L.sheen;  t.sheenA = L.sheenAlpha;  t.csheen = toLw( cs );
	t.Es = L.sheen > 0.0f ? L.sheen * fminf_( 1.0f, max3( cs ) ) * principled::sheenAlbedo( L, woL.z ) : 0.0f;
	t.finish();
}

// what the bounce did (path.cc's branch at "the bounce")
struct BounceSample {
	float3 wi;
	float3 weight;			// the throughput's factor: f cos / pdf (and lobe-pick shares)
	float  pdf;				// solid-angle pdf for MIS; 0 for a delta lobe, and a mirror without light samples (mirrorF)
	bool   specular;		// a mirror: the next light hit is MIS-weighted only if pdf > 0
	bool   countsBounce;	// counts toward max_bounces (diffuse, glossy, blurred mirror)
	bool   ok;				// false: the path ends here
	bool   diffuse;			// the (Phong) diffuse lobe: a fluorescent dye's bounce overrides it
	float  dScale;			// the diffuse's coupling to the GGX lobe over its pick (1 without)
	// mrt-102: the bare metal's Fresnel angle and G2 / G1, so another wavelength's F0 can
	//  weight the same bounce (weight = schlick( f0, cosH ) x gRatio); set by MAT_METAL only
	float  cosH, gRatio;
};

// The material at one path vertex: the one dispatch point
struct Bsdf {
	int    kind;
	float3 ns, wo;			// shading normal on the side wo is on; toward the viewer
	float3 tX, tY, woL;		// metal / layered frame
	float3 kd, R, f0;
	float  pMirror, aD, ks, phongExp, gloss, ax, ay;
	bool glossCone;			// `gloss_cone on`: gloss jitters the mirror in the 2007 cone
	bool hasFilm;			// MAT_METAL under a thin film: its Fresnel is the film's
	bool traced;			// MAT_LAYERED: the traced layers (tl), not `layers weighted` (lay)
	// mrt-97: a Phong highlight as a GGX lobe kS GGX(F0 0.04), the diffuse coupled to it
	//  (Kelemen & Szirmay-Kalos 2001; path.cc, microfacet.h); ks is then 0 (no 2007 highlight)
	bool ggxSpec;
	float ksG, sA, Eo, cplN, pS;	// ks, alpha, ks E(wo), 1 / (1 - ks Eavg), the lobe's pick
	float3 kS;
	const float* specE;		// GpuMaterial::specE
	// mrt-194 (skin.h, path.cc's `gen`): the highlight by the lobes' table: two GGX lobes
	//  of one F0 (lw1 of the first; 1: one lobe), and skin's fuzz: its strength, alpha,
	//  colour, albedo at wo, what it leaves (1 - Es) and its pick within the lobe's
	bool gen;
	const float* lobeT;
	float la1, la2, lw1, lf0, lt1, lt2;
	int lj1, lj2;
	float shW, shA, shEs, shK, pSh;
	float3 cSheen;
	LwFilm lwFilm;			// tl's view of the film (bs is built in place and not copied)
	// one material's state at a time (kind says which), so the megakernel keeps one
	union {
		principled::Layered lay;	// MAT_LAYERED, `layers weighted`
		lw::Coated<float, LwFilm> tl;	// MAT_LAYERED, traced
		hair::Bsdf hb;				// MAT_HAIR
		thinfilm::Film film;		// MAT_METAL with hasFilm
	};
	float3 hX, hY, hZ, hwo;	// the fibre's frame (x along it, z = wo across it)
	float clF;				// MAT_CLOTH (cloth.h): the share that goes through

	MRT_HD float3 toLocal( float3 v ) const { return f3( dot( v, tX ), dot( v, tY ), dot( v, ns ) ); }
	MRT_HD float specAlbedo( float mu ) const {
		float x = clampf( mu, 0, 1 ) * SPEC_E_N - 0.5f;
		int i = (int)floorf( x );
		i = i < 0 ? 0 : i > SPEC_E_N - 2 ? SPEC_E_N - 2 : i;
		const float t = clampf( x - i, 0, 1 );
		if( gen ) return lobesE( lobeT, lj1, lt1, lj2, lt2, lw1, i, t );		// skin::Lobes::E
		return specE[i] * ( 1.0f - t ) + specE[i + 1] * t;
	}
	// skin::Lobes (skin.h): the mean albedo, f cos, the density, a direction
	MRT_HD float lobeEavg() const {
		const float* r1 = lobeT + lj1 * LOBE_ROW;
		const float e1 = r1[SPEC_E_N] * ( 1.0f - lt1 ) + r1[LOBE_ROW + SPEC_E_N] * lt1;
		if( lw1 >= 1.0f ) return e1;
		const float* r2 = lobeT + lj2 * LOBE_ROW;
		return lw1 * e1 + ( 1.0f - lw1 ) * ( r2[SPEC_E_N] * ( 1.0f - lt2 ) + r2[LOBE_ROW + SPEC_E_N] * lt2 );
	}
	MRT_HD static void lobePlace( float alpha, int& j, float& t ){
		const float x = sqrtf( clampf( alpha, 0.0f, 1.0f ) ) * ( LOBE_NR - 1 );
		j = (int)x;
		j = j < 0 ? 0 : j > LOBE_NR - 2 ? LOBE_NR - 2 : j;
		t = clampf( x - j, 0.0f, 1.0f );
	}
	MRT_HD float lobePdf( float3 wiL ) const { return lobesPdf( woL, wiL, la1, la2, lw1 ); }
	// the diffuse's share toward wi: (1 - ks E(wo)) (1 - ks E(wi)) / (1 - ks Eavg)
	MRT_HD float coupling( float3 wi ) const {
		return ( 1.0f - Eo ) * ( 1.0f - ksG * specAlbedo( dot( ns, wi ) ) ) * cplN;
	}
	// the GGX lobe's pick by albedo (again after a dye changes aD)
	MRT_HD void setSpecPick(){
		const float wS = mean3( kS ) * specAlbedo( woL.z ), wD = aD * ( 1.0f - Eo );
		pS = wD <= 0.0f ? 1.0f : clampf( wS / ( wS + wD ), 0.15f, 0.85f );
		if( shW > 0.0f ){		// skin's fuzz is picked with the lobes (path.cc)
			const float wF = shEs, wSk = shK * wS, wDk = shK * wD;
			pS = wDk <= 0.0f ? 1.0f : clampf( ( wSk + wF ) / ( wSk + wF + wDk ), 0.15f, 0.85f );
			pSh = wF > 0.0f ? clampf( wF / ( wF + wSk ), 0.1f, 0.9f ) : 0.0f;
		}
	}
	// c (the lobe choice) picks the GGX lobe
	MRT_HD bool specPicked( float c ) const {
		return ggxSpec && c >= pMirror && ( c - pMirror ) / ( 1.0f - pMirror ) < pS;
	}
#ifdef MRT_GLOSS_LIGHTS
	// mrt-184, `gloss_light_samples` (path.cc roughMirror, the weights are there): the alpha of a
	//  rough mirror that takes light samples too; 0: none. Set by tracePath after init
	float mirrorA;
	MRT_HD void setMirrorLights( bool on ){
		mirrorA = on && pMirror > 0.0f && !glossCone && gloss > 0.0f && dot( ns, wo ) > 0.0f ? ggx::glossAlpha( gloss ) : 0.0f;
		if( !( mirrorA > 1e-3f ) ) mirrorA = 0.0f;		// glossAlpha's floor: a mirror to the eye
	}
	// the mirror's f cos / R toward wi; pm: its bounce's density
	MRT_HD float mirrorF( float3 wi, float& pm ) const {
		pm = 0.0f;
		if( mirrorA <= 0.0f || dot( wi, ns ) <= 0.0f ) return 0.0f;
		const ggx::RoughFrame fr( ns );
		float3 woM = fr.toLocal( wo );
		woM.z = fmaxf_( woM.z, 1e-6f );
		const float p1 = ggx::pdfVNDF( normalize( woM ), fr.toLocal( wi ), mirrorA, mirrorA );
		pm = pMirror * p1;
		return p1 * ggx::roughWeight( -wo, wi, ns, mirrorA, false );
	}
#endif
	MRT_HD float3 toHair( float3 v ) const { return f3( dot( v, hX ), dot( v, hY ), dot( v, hZ ) ); }

	// a hair fibre (path.cc's onHair): tangent T along the strand, n the tube's normal
	//  sigmaA: the material's (m.hairSigmaA), or a `curves` file's colour there (hair.h)
	MRT_HD void initHair( const GpuMaterial& m, float3 T, float3 n, float3 wo_, float3 sigmaA ){
		kind = MAT_HAIR;  wo = wo_;  ns = n;
		hasFilm = false;  ggxSpec = false;
		gen = false;  shW = 0.0f;  shK = 1.0f;  pSh = 0.0f;
		ks = 0.0f;  pMirror = 0.0f;  aD = 0.0f;
		hX = length( T ) > 0.0f ? T : cross( n, wo );
		hX = normalize( hX );
		hZ = wo - hX * dot( wo, hX );
		if( length( hZ ) < 1e-6f ){ float3 a, b;  frameAround( hX, a, b );  hZ = a; }
		hZ = normalize( hZ );
		hY = cross( hZ, hX );
		const float3 nPerp = n - hX * dot( n, hX );
		const float lp = length( nPerp );
		const float h = lp > 0.0f ? dot( nPerp, hY ) / lp : 0.0f;
		hb.init( h, sigmaA, m.hairEta, m.hairBetaM, m.hairBetaN, m.hairAlpha );
		hwo = toHair( wo );
	}

	// a thin sheet of cloth (cloth.h; path.cc's cb): two Lambertian lobes, one toward each side,
	//  (1 - F) and F of the colour kd; f cos / kd toward wi:
	MRT_HD float clothCos( float3 wi ) const {
		const float c = dot( ns, wi );
		return ( c > 0.0f ? ( 1.0f - clF ) * c : -clF * c ) * INV_PI;
	}
	MRT_HD void initCloth( float3 albedo, float3 ns_, float3 wo_, float through ){
		kind = MAT_CLOTH;  ns = ns_;  wo = wo_;  clF = through;
		glossCone = false;  hasFilm = false;  ggxSpec = false;  traced = false;
		gen = false;  shW = 0.0f;  shK = 1.0f;  pSh = 0.0f;
		f0 = f3( 0 );  ax = ay = 0.0f;
		R = f3( 0 );  kd = albedo;
		aD = 0.0f;  pMirror = 0.0f;		// (as hair: no caustic map, no chains, no guide here)
		ks = 0.0f;  phongExp = 0.0f;  gloss = 0.0f;
	}

	// where a subsurface random walk leaves (path.cc's walkExit): a white Lambertian
	//  boundary, no mirror and no highlight (the walk's throughput holds the colour)
	MRT_HD void initWalkExit( float3 ns_, float3 wo_ ){
		kind = MAT_PHONG;  ns = ns_;  wo = wo_;
		glossCone = false;  hasFilm = false;  ggxSpec = false;
		gen = false;  shW = 0.0f;  shK = 1.0f;  pSh = 0.0f;
		f0 = f3( 0 );  ax = ay = 0.0f;
		R = f3( 0 );  kd = f3( 1 );
		aD = 1.0f;  pMirror = 0.0f;
		ks = 0.0f;  phongExp = 0.0f;  gloss = 0.0f;
	}

	// m: the material; albedo and f0Lin: its colour and F0, already decoded; p: the hit
	// film: the thin film here (path.cc builds it for metal and layered materials), or NULL
	// cone: LaunchParams::glossCone; weighted: LaunchParams::layersWeighted; phongHl:
	//  LaunchParams::shadingPhong
	MRT_HD void init( const GpuMaterial& m, float3 albedo, float3 f0Lin, float3 p, float3 ns_, float3 wo_,
			const thinfilm::Film* film_ = nullptr, bool cone = false, bool weighted = false, bool phongHl = false,
			const float* lobeTables = nullptr, float mapRough = -1.0f, float mapSpec = 1.0f, float bumpVar = 0.0f ){
		kind = m.kind;  ns = ns_;  wo = wo_;
		gen = kind == MAT_PHONG && lobeTables && m.lobeTable >= 0 && !phongHl;
		shW = 0.0f;  shK = 1.0f;  pSh = 0.0f;
		glossCone = cone;
		traced = false;
		hasFilm = film_ != nullptr && kind == MAT_METAL;
		if( hasFilm ) film = *film_;
		f0 = f0Lin;  ax = m.ax;  ay = m.ay;
		// path.cc (skin::mapped): a metal's or the layers' base roughness here, by the maps
		if( kind != MAT_PHONG ) mappedAlpha( ax, ay, mapRough, bumpVar );
		R = kind == MAT_PHONG ? clamp01( m.reflect ) : f3( 0 );
		kd = mul( albedo, f3( 1.0f - R.x, 1.0f - R.y, 1.0f - R.z ) );
		const float aR = mean3( R );
		aD = mean3( kd );
		pMirror = aR <= 0.0f ? 0.0f : aD <= 0.0f ? 1.0f : clampf( aR / ( aR + aD ), 0.05f, 0.95f );
		ks = kind == MAT_PHONG ? m.ks * mapSpec : 0.0f;
		ggxSpec = ( ks > 0.0f || gen ) && !phongHl;
		if( ggxSpec ){
			ksG = fminf_( 1.0f, ks );
			ks = 0.0f;
			sA = m.specAlpha;
			specE = m.specE;
			kS = ( f3( 1 ) - R ) * ksG;
			frameAround( ns, tX, tY );
			woL = toLocal( wo );
			if( woL.z < 1e-4f ){ woL.z = 1e-4f;  woL = normalize( woL ); }
			if( gen ){
				// path.cc: the lobes here, by the maps (roughness_map, bump_roughness)
				float a1 = mapRough >= 0.0f ? fmaxf_( 1e-3f, mapRough * mapRough ) : m.specAlpha;
				float a2 = m.skin ? a1 * m.skinA2 : a1;
				if( bumpVar > 0.0f ){
					a1 = fminf_( 1.0f, sqrtf( a1 * a1 + 2.0f * bumpVar ) );
					a2 = fminf_( 1.0f, sqrtf( a2 * a2 + 2.0f * bumpVar ) );
				}
				lobeT = lobeTables + (size_t)m.lobeTable * LOBE_NR * LOBE_ROW;
				lf0 = m.lobeF0;
				la1 = clampf( a1, 1e-3f, 1.0f );  la2 = clampf( a2, 1e-3f, 1.0f );
				lw1 = m.skin ? m.skinW1 : 1.0f;
				lobePlace( la1, lj1, lt1 );
				lobePlace( la2, lj2, lt2 );
			}
			Eo = ksG * specAlbedo( woL.z );
			cplN = 1.0f / ( 1.0f - ksG * ( gen ? lobeEavg() : m.specEavg ) );
			if( gen && m.skin && m.sheen > 0.0f ){
				// the fuzz: white to the skin colour's hue (Burley 2012, as principled.h)
				shW = m.sheen;  shA = m.sheenAlpha;
				const float lum = 0.3f * albedo.x + 0.6f * albedo.y + 0.1f * albedo.z;
				const float3 tint = lum > 0.0f ? albedo / lum : f3( 1 );
				cSheen = f3( 1.0f - m.sheenTint ) + tint * m.sheenTint;
				cSheen = f3( fmaxf_( 0.0f, cSheen.x ), fmaxf_( 0.0f, cSheen.y ), fmaxf_( 0.0f, cSheen.z ) );
				shEs = shW * fminf_( 1.0f, max3( cSheen ) ) * principled::sheenAlbedo( m, woL.z );
				shK = 1.0f - shEs;
			}
			setSpecPick();
		}
		phongExp = m.phongExp;
		gloss = m.gloss;
		if( kind == MAT_METAL || kind == MAT_LAYERED ){
			tX = metalTangent( m, p, ns );
			tY = cross( ns, tX );
			woL = toLocal( wo );
			if( woL.z < 1e-4f ){ woL.z = 1e-4f;  woL = normalize( woL ); }
		}
		if( kind == MAT_LAYERED && weighted )
			lay.init( m, m.metal != 0, f0, albedo, woL, film_, ax, ay );
		else if( kind == MAT_LAYERED ){
			traced = true;
			lwFilm.f = film_;
			initTracedLayers( tl, m, m.metal != 0, f0, albedo, woL, film_ ? &lwFilm : nullptr, ax, ay );
		}
	}

	// BSDF x cos toward wi; diffuseShare: 1 - the subsurface share (always 1 on the GPU so far)
	MRT_HD float3 evalF( float3 wi, float diffuseShare = 1.0f ) const {
		switch( kind ){
		case MAT_HAIR:    return hb.evalCos( hwo, toHair( wi ) );
		case MAT_CLOTH:   return kd * clothCos( wi );
		case MAT_LAYERED: return traced ? fromLw( tl.evalCos( toLw( toLocal( wi ) ) ) ) : lay.evalCos( toLocal( wi ) );
		case MAT_METAL:{
			if( hasFilm ){
				float cosH;
				const float k = ggx::evalCosNoF( woL, toLocal( wi ), ax, ay, cosH );
				return k > 0.0f ? film.R( cosH ) * k : f3( 0 );
			}
			return ggx::evalCos( f0, woL, toLocal( wi ), ax, ay );
		}
		default:{
			float c = dot( ns, wi );
			if( gen ){
				// skin.h: fuzz + (1 - Es) (the lobes + what goes under)
				if( !( c > 0.0f ) ) return f3( 0 );
				return skinF( kd * ( diffuseShare * c * INV_PI * coupling( wi ) ), kS, lf0, woL, toLocal( wi ),
				              la1, la2, lw1, shW, shK, shA, cSheen );
			}
			if( ggxSpec )
				return c > 0.0f ? kd * ( diffuseShare * c * INV_PI * coupling( wi ) )
					+ mul( kS, ggx::evalCos( f3( 0.04f ), woL, toLocal( wi ), sA, sA ) ) : f3( 0 );
			return c > 0.0f ? kd * ( diffuseShare * c * INV_PI ) : f3( 0 );
		}
		}
	}
	MRT_HD float pdf( float3 wi ) const {
		switch( kind ){
		case MAT_HAIR:    return hb.pdf( hwo, toHair( wi ) );
		case MAT_CLOTH:   return clothCos( wi );		// the side's pick x cos / pi
		case MAT_LAYERED: return traced ? tl.pdf( toLw( toLocal( wi ) ) ) : lay.pdf( toLocal( wi ) );
		case MAT_METAL:   return ggx::pdfVNDF( woL, toLocal( wi ), ax, ay );
		default:{
			float c = dot( ns, wi );
			if( gen ){
				if( !( c > 0.0f ) ) return 0.0f;
				return ( 1.0f - pMirror ) * ( ( 1.0f - pS ) * c * INV_PI
					+ pS * ( pSh * c * INV_PI + ( 1.0f - pSh ) * lobePdf( toLocal( wi ) ) ) );
			}
			if( ggxSpec )
				return c > 0.0f ? ( 1.0f - pMirror ) * ( ( 1.0f - pS ) * c * INV_PI
					+ pS * ggx::pdfVNDF( woL, toLocal( wi ), sA, sA ) ) : 0.0f;
			return c > 0.0f ? ( 1.0f - pMirror ) * c * INV_PI : 0.0f;
		}
		}
	}
	// the Phong highlight (Phong materials only), as Whitted draws it
	MRT_HD float highlight( float3 wi ) const {
		if( ks <= 0.0f ) return 0.0f;
		float c = dot( ns, wi );
		if( c <= 0.0f ) return 0.0f;
		float3 r = ns * ( 2.0f * c ) - wi;
		// pow( x, 0 ) is 1 on the CPU; __powf (fast math) gives NaN for 0^0
		return phongExp == 0.0f ? ks : ks * powf( fmaxf_( 0.0f, dot( wo, r ) ), phongExp );
	}

	// the bounce from direction d (= -wo); u, v the BSDF point, c the lobe choice
	MRT_HD BounceSample sample( float3 d, float u, float v, float c ) const {
		BounceSample b;
		b.ok = false;  b.specular = false;  b.countsBounce = true;  b.pdf = 0.0f;
		b.diffuse = false;  b.dScale = 1.0f;  b.cosH = 0.0f;  b.gRatio = 0.0f;
		b.weight = f3( 0 );  b.wi = f3( 0 );
		if( kind == MAT_HAIR ){
			// a lobe (R, TT, TRT or the rest) picked by c, then its cone and azimuth
			float3 wiL;
			if( !hb.sample( hwo, c, u, v, wiL ) ) return b;
			const float pdf = hb.pdf( hwo, wiL );
			if( !( pdf > 0.0f ) ) return b;
			b.weight = hb.evalCos( hwo, wiL ) / pdf;
			b.wi = hX * wiL.x + hY * wiL.y + hZ * wiL.z;
			b.pdf = pdf;  b.ok = true;
			return b;
		}
		if( kind == MAT_CLOTH ){
			// the side by F, then cosine-weighted about that side's normal: f cos / pdf = the
			//  colour (pbrt-v4 DiffuseTransmissionBxDF::Sample_f); `diffuse`: each lane's own kd
			float x, y;
			concentricDisc( u, v, x, y );
			const float z = sqrtf( fmaxf_( 0.0f, 1.0f - x * x - y * y ) );
			float3 a, bb;
			frameAround( ns, a, bb );
			b.wi = a * x + bb * y + ns * ( c < clF ? -z : z );
			b.pdf = clothCos( b.wi );
			if( !( b.pdf > 0.0f ) ) return b;
			b.weight = kd;
			b.diffuse = true;  b.ok = true;
			return b;
		}
		if( kind == MAT_LAYERED && traced ){
			// a part (sheen, coated, uncoated), then its direction by the walk (pbrt-v4
			//  LayeredBxDF::Sample_f): the weight is f cos / pdf of that walk; MIS takes
			//  the stochastic PDF
			lw::V3<float> wiL, w;
			if( !tl.sample( u, v, c, wiL, w ) ) return b;
			const float pdf = tl.pdf( wiL );
			if( !( pdf > 0.0f ) ) return b;
			b.weight = fromLw( w );
			b.wi = tX * wiL.x + tY * wiL.y + ns * wiL.z;
			b.pdf = pdf;  b.ok = true;
			return b;
		}
		if( kind == MAT_LAYERED ){
			float3 wiL;
			if( !lay.valid() || !lay.sample( u, v, c, wiL ) ) return b;
			float pdf = lay.pdf( wiL );
			if( !( pdf > 0.0f ) ) return b;
			b.weight = lay.evalCos( wiL ) / pdf;
			b.wi = tX * wiL.x + tY * wiL.y + ns * wiL.z;
			b.pdf = pdf;  b.ok = true;
			return b;
		}
		if( kind == MAT_METAL ){
			float3 wm = ggx::sampleVNDF( woL, ax, ay, u, v );
			float3 wiL = wm * ( 2.0f * dot( woL, wm ) ) - woL;
			if( wiL.z <= 0.0f ) return b;
			b.weight = ( hasFilm ? film.R( dot( woL, wm ) ) : ggx::schlick( f0, dot( woL, wm ) ) )
				* ( ggx::G2( woL, wiL, ax, ay ) / ggx::G1( woL, ax, ay ) );
			b.cosH = dot( woL, wm );
			b.gRatio = ggx::G2( woL, wiL, ax, ay ) / ggx::G1( woL, ax, ay );
			b.wi = tX * wiL.x + tY * wiL.y + ns * wiL.z;
			b.pdf = ggx::pdfVNDF( woL, wiL, ax, ay );
			b.ok = true;
			return b;
		}
		if( c < pMirror ){
			// mirror, roughened by gloss as in Whitted: a rough GGX mirror (mrt-95,
			//  ggx.h), or the 2007 cone with `gloss_cone on`; a delta lobe for MIS, but with mirrorF's pdf
			float3 wi = d - ns * ( 2.0f * dot( d, ns ) );
			b.countsBounce = false;
			float roughW = 1.0f;
			if( gloss > 0.0f && !glossCone ){
				const float a = ggx::glossAlpha( gloss );
				const float3 wm = ggx::sampleRoughNormal( d, ns, a, u, v );
				wi = d - wm * ( 2.0f * dot( d, wm ) );
				roughW = ggx::roughWeight( d, wi, ns, a, false );
				if( roughW <= 0.0f ) return b;		// scattered below the surface: lost
				b.countsBounce = true;
			}
			else if( gloss > 0.0f ){
				float3 a, bb;
				frameAround( wi, a, bb );
				wi = normalize( wi + a * ( gloss * ( u - 0.5f ) ) + bb * ( gloss * ( v - 0.5f ) ) );
				b.countsBounce = true;
			}
			if( dot( wi, ns ) <= 0.0f ) return b;
			b.wi = wi;
#ifdef MRT_GLOSS_LIGHTS
			mirrorF( wi, b.pdf );		// 0 without light samples
#endif
			b.weight = R / pMirror;
			if( roughW != 1.0f ) b.weight = b.weight * roughW;
			b.specular = true;
			b.ok = true;
			return b;
		}
		if( gen && specPicked( c ) ){
			// mrt-194 (skin.h, path.cc): the lobes and the fuzz, one picked, weighted by all
			//  of them over the density of the pick
			float3 wiL;
			float pl;
			if( !skinPick( woL, la1, la2, lw1, pSh, u, v, wiL, pl ) ) return b;		// below the surface: lost
			const float3 f = skinF( f3( 0 ), kS, lf0, woL, wiL, la1, la2, lw1, shW, shK, shA, cSheen );
			b.weight = f * ( 1.0f / ( pl * pS * ( 1.0f - pMirror ) ) );
			b.wi = tX * wiL.x + tY * wiL.y + ns * wiL.z;
			// pdf( b.wi ) written out (its cosine is wiL.z, its lobes' density is in pl): a call
			//  here would put one more copy of the whole pdf() into every copy of the bounce
			b.pdf = ( 1.0f - pMirror ) * ( ( 1.0f - pS ) * wiL.z * INV_PI + pS * pl );
			b.ok = true;
			return b;
		}
		if( specPicked( c ) ){
			// the GGX lobe (mrt-97): weight kS F G2/G1 over its pick; MIS takes the whole pdf
			const float3 wm = ggx::sampleVNDF( woL, sA, sA, u, v );
			const float3 wiL = wm * ( 2.0f * dot( woL, wm ) ) - woL;
			if( wiL.z <= 0.0f ) return b;		// scattered below the surface: lost
			b.weight = mul( kS, ggx::schlick( f3( 0.04f ), dot( woL, wm ) ) )
				* ( ggx::G2( woL, wiL, sA, sA ) / ggx::G1( woL, sA, sA ) / ( pS * ( 1.0f - pMirror ) ) );
			b.wi = tX * wiL.x + tY * wiL.y + ns * wiL.z;
			b.pdf = pdf( b.wi );
			b.ok = true;
			return b;
		}
		// cosine-weighted diffuse: f cos / pdf = albedo
		if( aD <= 0.0f ) return b;
		float x, y;
		concentricDisc( u, v, x, y );
		float z = sqrtf( fmaxf_( 0.0f, 1.0f - x * x - y * y ) );
		float3 a, bb;
		frameAround( ns, a, bb );
		b.wi = a * x + bb * y + ns * z;
		b.weight = kd / ( 1.0f - pMirror );
		b.pdf = ( 1.0f - pMirror ) * z * INV_PI;
		if( ggxSpec ){		// the coupled diffuse over its pick
			b.dScale = coupling( b.wi ) * shK / ( 1.0f - pS );
			b.weight = b.weight * b.dScale;
			b.pdf = pdf( b.wi );
		}
		b.diffuse = true;
		b.ok = true;
		return b;
	}
};

} // namespace mrt

#endif
