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

} // namespace ggx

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

	MRT_HD void init( const GpuMaterial& L, bool isMetal, float3 metalF0, float3 albedo, float3 woL,
			const thinfilm::Film* film = nullptr ){
		metal = isMetal;  plastic = !isMetal && L.plastic;
		filmCoat = filmBase = false;
		aboveV = f3( 0 );
		if( film ){
			fl = *film;
			filmCoat = L.coat > 0.0f;
			filmBase = !filmCoat && ( metal || plastic );
		}
		ax = L.ax;  ay = L.ay;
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

// what the bounce did (path.cc's branch at "the bounce")
struct BounceSample {
	float3 wi;
	float3 weight;			// the throughput's factor: f cos / pdf (and lobe-pick shares)
	float  pdf;				// solid-angle pdf for MIS; 0 for a delta lobe
	bool   specular;		// a mirror: the next light hit is not MIS-weighted
	bool   countsBounce;	// counts toward max_bounces (diffuse, glossy, blurred mirror)
	bool   ok;				// false: the path ends here
};

// The material at one path vertex: the one dispatch point
struct Bsdf {
	int    kind;
	float3 ns, wo;			// shading normal on the side wo is on; toward the viewer
	float3 tX, tY, woL;		// metal / layered frame
	float3 kd, R, f0;
	float  pMirror, aD, ks, phongExp, gloss, ax, ay;
	bool hasFilm;			// MAT_METAL under a thin film: its Fresnel is the film's
	// one material's state at a time (kind says which), so the megakernel keeps one
	union {
		principled::Layered lay;	// MAT_LAYERED
		hair::Bsdf hb;				// MAT_HAIR
		thinfilm::Film film;		// MAT_METAL with hasFilm
	};
	float3 hX, hY, hZ, hwo;	// the fibre's frame (x along it, z = wo across it)

	MRT_HD float3 toLocal( float3 v ) const { return f3( dot( v, tX ), dot( v, tY ), dot( v, ns ) ); }
	MRT_HD float3 toHair( float3 v ) const { return f3( dot( v, hX ), dot( v, hY ), dot( v, hZ ) ); }

	// a hair fibre (path.cc's onHair): tangent T along the strand, n the tube's normal
	MRT_HD void initHair( const GpuMaterial& m, float3 T, float3 n, float3 wo_ ){
		kind = MAT_HAIR;  wo = wo_;  ns = n;
		hasFilm = false;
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
		hb.init( h, m.hairSigmaA, m.hairEta, m.hairBetaM, m.hairBetaN, m.hairAlpha );
		hwo = toHair( wo );
	}

	// m: the material; albedo and f0Lin: its colour and F0, already decoded; p: the hit
	// film: the thin film here (path.cc builds it for metal and layered materials), or NULL
	MRT_HD void init( const GpuMaterial& m, float3 albedo, float3 f0Lin, float3 p, float3 ns_, float3 wo_,
			const thinfilm::Film* film_ = nullptr ){
		kind = m.kind;  ns = ns_;  wo = wo_;
		hasFilm = film_ != nullptr && kind == MAT_METAL;
		if( hasFilm ) film = *film_;
		f0 = f0Lin;  ax = m.ax;  ay = m.ay;
		R = kind == MAT_PHONG ? clamp01( m.reflect ) : f3( 0 );
		kd = mul( albedo, f3( 1.0f - R.x, 1.0f - R.y, 1.0f - R.z ) );
		const float aR = mean3( R );
		aD = mean3( kd );
		pMirror = aR <= 0.0f ? 0.0f : aD <= 0.0f ? 1.0f : clampf( aR / ( aR + aD ), 0.05f, 0.95f );
		ks = kind == MAT_PHONG ? m.ks : 0.0f;
		phongExp = m.phongExp;
		gloss = m.gloss;
		if( kind == MAT_METAL || kind == MAT_LAYERED ){
			tX = metalTangent( m, p, ns );
			tY = cross( ns, tX );
			woL = toLocal( wo );
			if( woL.z < 1e-4f ){ woL.z = 1e-4f;  woL = normalize( woL ); }
		}
		if( kind == MAT_LAYERED )
			lay.init( m, m.metal != 0, f0, albedo, woL, film_ );
	}

	// BSDF x cos toward wi; diffuseShare: 1 - the subsurface share (always 1 on the GPU so far)
	MRT_HD float3 evalF( float3 wi, float diffuseShare = 1.0f ) const {
		switch( kind ){
		case MAT_HAIR:    return hb.evalCos( hwo, toHair( wi ) );
		case MAT_LAYERED: return lay.evalCos( toLocal( wi ) );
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
			return c > 0.0f ? kd * ( diffuseShare * c * INV_PI ) : f3( 0 );
		}
		}
	}
	MRT_HD float pdf( float3 wi ) const {
		switch( kind ){
		case MAT_HAIR:    return hb.pdf( hwo, toHair( wi ) );
		case MAT_LAYERED: return lay.pdf( toLocal( wi ) );
		case MAT_METAL:   return ggx::pdfVNDF( woL, toLocal( wi ), ax, ay );
		default:{
			float c = dot( ns, wi );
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
			b.wi = tX * wiL.x + tY * wiL.y + ns * wiL.z;
			b.pdf = ggx::pdfVNDF( woL, wiL, ax, ay );
			b.ok = true;
			return b;
		}
		if( c < pMirror ){
			// mirror, blurred by gloss as in Whitted; a delta lobe for MIS either way
			float3 wi = d - ns * ( 2.0f * dot( d, ns ) );
			b.countsBounce = false;
			if( gloss > 0.0f ){
				float3 a, bb;
				frameAround( wi, a, bb );
				wi = normalize( wi + a * ( gloss * ( u - 0.5f ) ) + bb * ( gloss * ( v - 0.5f ) ) );
				b.countsBounce = true;
			}
			if( dot( wi, ns ) <= 0.0f ) return b;
			b.wi = wi;
			b.weight = R / pMirror;
			b.specular = true;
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
		b.ok = true;
		return b;
	}
};

} // namespace mrt

#endif
