// *****************************************************************************
//    file: gpu/shared/bsdf.h
// purpose: The GPU's materials, and its ONE material-dispatch point: Bsdf.
//          What a surface does with light is gpu/shared/surface.h's, one copy for
//          both tracers (mrt-207); here are what the card's materials say to it (surfLook),
//          hair, `layers weighted`, the 2007 highlight and the mirror share.
//
// Bsdf is built once per path vertex (programs.cu) and answers four questions:
//   evalF(wi)       BSDF x cos(theta_i) toward wi (the light samples)
//   pdf(wi)         the solid-angle pdf the bounce would pick wi with (MIS)
//   highlight(wi)   the Phong highlight, a direct-light-only term (Phong only)
//   sample(...)     the bounce: a direction, the throughput factor, its pdf
// A new material (feature groups, gpu/README.md): a MatKind, its parameters in
// types.h's GpuMaterial, a Kind of surface.h, and the two surfLook that fill in
// its Look (surface_look.h for the CPU, below for the card).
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
#include "surface.h"
#include "spectral_gpu.h"		// a film's colour in the bands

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

// skin_lamp.h fuzzColour: the sheen's colour over an RGB albedo, white to the albedo's hue (Burley 2012). Its largest
//  number is for the sheen's albedo and the picks, a lane's own colour comes after (specFuzz)
MRT_HD float3 fuzzColour( float3 albedo, float tint ){
	const float lum = 0.3f * albedo.x + 0.6f * albedo.y + 0.1f * albedo.z;
	const float3 hue = lum > 0.0f ? albedo / lum : f3( 1 );
	const float3 c = f3( 1.0f - tint ) + hue * tint;
	return f3( fmaxf_( 0.0f, c.x ), fmaxf_( 0.0f, c.y ), fmaxf_( 0.0f, c.z ) );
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

	//  ax_, ay_: the base's alphas here (Bsdf::init: the material's, or the maps'); fuzz: fuzzColour
	MRT_HD void init( const GpuMaterial& L, bool isMetal, float3 metalF0, float3 albedo, float3 fuzz, float fuzzTop, float3 woL,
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
		csheen = fuzz;
		const float co = wo.z;
		float Fc = coat * ggx::schlick1( 0.04f, co );
		float3 FcV = f3( 0 );
		if( filmCoat ){
			FcV = fl.R( co ) * coat;
			Fc = mean3( FcV );
		}
		float Es = sheen > 0.0f ? sheen * fminf_( 1.0f, fuzzTop ) * sheenAlbedo( L, co ) : 0.0f;		// (fuzzTop: the largest of its RGB, for all lanes)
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
	const float* bands = nullptr;		// GpuSpectral::Minv: its colour in the bands' shares (surface_look.h)
	MRT_HD lw::V3<float> rgb( float c ) const {
		float3 r = f->R( c );
		if( bands ) r = specShares( bands, r );
		return lw::v3( r.x, r.y, r.z );
	}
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

//////////// gpu/shared/surface.h in floats: what every surface but hair and `layers weighted` does with light ////////////
typedef surf::Surface<float, 3, LwFilm> Surf;
typedef surf::RoughMirror<float> SurfMirror;
typedef surf::RoughGlass<float, LwFilm> SurfGlass;
typedef Surf::CC                        SurfColours;	// (one lane's)
typedef surf::Look<float>               SurfLook;
typedef surf::Side<float>               SurfSide;
typedef surf::Means<float>              SurfMeans;

MRT_HD Surf::C toCols( float3 c ){ Surf::C r;  r.c[0] = c.x;  r.c[1] = c.y;  r.c[2] = c.z;  return r; }
MRT_HD float3 fromCols( const Surf::C& c ){ return f3( c.c[0], c.c[1], c.c[2] ); }

// surface_look.h, of the card's materials. What the maps say: mapRough (under 0: none), mapSpec, bumpVar (hit.h);
//  phongHl: LaunchParams::shadingPhong; tables: LaunchParams::lobeTables
MRT_HD_CALL void surfLook( SurfLook& k, const GpuMaterial& m, bool phongHl, const float* tables, float mapRough, float mapSpec, float bumpVar ){
	k.kind = surf::MATT;
	k.ks = k.alpha = k.Eavg = k.a1 = k.a2 = k.w1 = k.lobeF0 = 0.0f;
	k.E = k.T = k.Tavg = k.sheenE = k.coatT = k.coatM = k.plasticT = k.plasticM = nullptr;
	k.row = k.step = k.brush = 0;
	k.sheen = k.sheenA = k.ax = k.ay = k.ior = k.coat = k.coatA = k.farShare = 0.0f;
	k.brushV = lw::v3s( 0.0f );
	k.conductor = k.plastic = k.seen = k.worked = false;
	k.wide = ( m.cures & LOOK_WIDE ) != 0;
	if( m.kind == MAT_CLOTH ){ k.kind = surf::SHEET;  k.farShare = m.clothF;  return; }
	if( m.sheen > 0.0f && ( m.kind == MAT_LAYERED || ( m.kind == MAT_PHONG && m.skin ) ) ){
		k.sheen = m.sheen;  k.sheenA = m.sheenAlpha;  k.sheenE = m.sheenE; }
	if( m.kind == MAT_METAL || m.kind == MAT_LAYERED ){
		k.kind = m.kind == MAT_METAL ? surf::METAL : surf::LAYERS;
		k.ax = m.ax;  k.ay = m.ay;
		mappedAlpha( k.ax, k.ay, mapRough, bumpVar );
		k.brush = m.hasBrushCenter ? 2 : m.hasTangent ? 1 : 0;
		k.brushV = toLw( m.hasBrushCenter ? m.brushCenter : m.tangent );
		k.conductor = m.metal != 0;
		k.plastic = m.plastic != 0;
		k.seen = m.seen != 0;
		k.worked = ( m.cures & CURE_MATT ) != 0;
		k.ior = m.ior;
		k.coat = m.coat;  k.coatA = m.coatAlpha;
		k.row = k.step = LOBE_ROW;
		if( m.coatThrough >= 0 ){ k.coatT = tables + (size_t)m.coatThrough * LOBE_NR * LOBE_ROW;  k.coatM = k.coatT + SPEC_E_N; }
		if( m.plasticThrough >= 0 ){ k.plasticT = tables + (size_t)m.plasticThrough * LOBE_NR * LOBE_ROW;  k.plasticM = k.plasticT + SPEC_E_N; }
		return;
	}
	const float ks = m.kind == MAT_PHONG ? m.ks * mapSpec : 0.0f;
	const bool gen = m.kind == MAT_PHONG && tables && m.lobeTable >= 0;		// (skin.h: by the lobes' table)
	if( phongHl || !( ks > 0.0f || gen ) ) return;
	k.ks = fminf_( 1.0f, ks );
	if( !gen ){
		k.kind = surf::GLOSS;
		k.alpha = m.specAlpha;
		k.E = m.specE;
		k.Eavg = m.specEavg;
		return;
	}
	k.kind = surf::LOBES;
	float a1 = mapRough >= 0.0f ? fmaxf_( 1e-3f, mapRough * mapRough ) : m.specAlpha, a2 = m.skin ? a1 * m.skinA2 : a1;
	if( bumpVar > 0.0f ){
		a1 = fminf_( 1.0f, sqrtf( a1 * a1 + 2.0f * bumpVar ) );
		a2 = fminf_( 1.0f, sqrtf( a2 * a2 + 2.0f * bumpVar ) );
	}
	k.a1 = clampf( a1, 1e-3f, 1.0f );  k.a2 = clampf( a2, 1e-3f, 1.0f );
	k.w1 = m.skin ? m.skinW1 : 1.0f;
	k.lobeF0 = m.lobeF0;
	k.T = tables + (size_t)m.lobeTable * LOBE_NR * LOBE_ROW;  k.row = LOBE_ROW;
	k.Tavg = k.T + SPEC_E_N;  k.step = LOBE_ROW;
}
static_assert( (int)surf::E_N == (int)SPEC_E_N && (int)surf::E_N == (int)SHEEN_E_N && (int)surf::LOBE_ROWS == (int)LOBE_NR, "surface.h's tables" );

// the fuzz's colour in RGB, of the RGB albedo (its lanes: specFuzz of it)
MRT_HD float3 surfFuzz( const GpuMaterial& m, const SurfLook& k, float3 albedoRGB ){
	return k.sheen > 0.0f ? principled::fuzzColour( albedoRGB, m.sheenTint ) : f3( 0 ); }
// one lane's colours, where the mirror share leaves `left`: kd = albedo x left, each made at its wavelength
MRT_HD void surfColours( SurfColours& c, const SurfLook& k, float3 kd, float3 left, float3 f0, float3 fuzz, const LwFilm* film ){
	c.kd = toCols( kd );
	c.ks = toCols( left * k.ks );
	c.f0 = toCols( f0 );
	c.fuzz = toCols( fuzz );
	c.mirror = toCols( f3( 1 ) - left );
	c.film = film;
}
MRT_HD SurfMeans surfMeans( float kd, float ks, float fuzz ){ SurfMeans a;  a.kd = kd;  a.ks = ks;  a.fuzz = fuzz;  return a; }
// ... of the material's own colour, not its texture's, whose filter the camera's and the lamps' paths do not share: what the
//  weights read (Surface::weighIn). base: decoded
MRT_HD bool surfTextured( const GpuMaterial& m ){ return m.tex.legacy >= 0 || m.tex.colorMap >= 0 || m.tex.proc >= 0; }
MRT_HD SurfMeans surfPlain( const GpuMaterial& m, const SurfLook& k, float3 left, float3 base ){
	return surfMeans( mean3( k.kind == surf::LAYERS ? base : mul( base, left ) ), mean3( left ) * k.ks, max3( surfFuzz( m, k, base ) ) ); }		// (no mirror share beside layers)
MRT_HD SurfSide surfSide( float3 p, float3 wo, float3 n, float3 bare, float3 face, bool relief, bool solid, bool light ){
	SurfSide s;
	s.p = toLw( p );  s.wo = toLw( wo );  s.n = toLw( n );  s.bare = toLw( bare );  s.face = toLw( face );
	s.relief = relief;  s.solid = solid;  s.light = light;
	return s;
}

// The questions, each its own function, not inlined: tracePath asks them at many places, and what is inlined there is paid
//  once per copy by OptiX's first compile (topics/verdigray-light-method, the trap)
MRT_HD_CALL void surfInit( Surf& x, const SurfLook& k, const SurfSide& s, float mirror, const SurfMeans& a, const SurfColours& c ){ x.init( k, s, mirror, a, c ); }
MRT_HD_CALL float3 surfF( const Surf& x, float3 wi, const SurfColours& c, float share ){ return fromCols( x.f( toLw( wi ), c, share ) ); }
MRT_HD_CALL float surfPdf( const Surf& x, float3 wi ){ return x.pdf( toLw( wi ) ); }
MRT_HD_CALL float surfDens( const Surf& x, float3 wi ){ return x.dens( toLw( wi ) ); }
MRT_HD_CALL int surfNarrow( const Surf& x, float3 wi ){ return x.narrow( toLw( wi ) ); }		// mrt-212
MRT_HD_CALL bool surfFog( const Surf& x, float3 wi ){ return x.fogTakes( toLw( wi ) ); }			// (surface.h FOGGY)
MRT_HD_CALL bool surfSample( const Surf& x, float u, float v, float c, Surf::Sampled& o ){ return x.sample( u, v, c, o ); }
MRT_HD_CALL bool surfPasses( const Surf& x, float3 wi, Surf::Pass& o ){ return x.passes( toLw( wi ), o ); }		// (the lamp images' points)
MRT_HD_CALL bool surfPassDraw( const Surf& x, float u, float v, float c, Surf::Sampled& o, Surf::Pass& to ){ return x.passDraw( u, v, c, o, to ); }
// ... and of a rough mirror share
MRT_HD_CALL void glossInit( SurfMirror& x, const GpuMaterial& m, float3 n, float3 to, float alpha ){ x.init( toLw( n ), toLw( to ), alpha, ( m.cures & CURE_GLOSS ) != 0 ); }
MRT_HD_CALL float glossF( const SurfMirror& x, float3 wi, float& p ){ return x.f( toLw( wi ), p ); }
MRT_HD_CALL float glossDens( const SurfMirror& x, float3 wi ){ return x.dens( toLw( wi ) ); }
MRT_HD_CALL int glossNarrow( const SurfMirror& x, float3 wi ){ return x.narrow( toLw( wi ) ); }		// mrt-212
MRT_HD_CALL bool glossFog( const SurfMirror& x, float3 wi ){ return x.fogTakes( toLw( wi ) ); }
MRT_HD_CALL float glossWay( const SurfMirror& x, float3 wi ){ return x.way( toLw( wi ) ); }
MRT_HD_CALL float glossSample( const SurfMirror& x, float u, float v, float3& wi ){
	lw::V3<float> o = lw::v3s( 0.0f );
	const float w = x.sample( u, v, o );
	wi = fromLw( o );
	return w;
}

// what the bounce did (path.cc's branch at "the bounce")
struct BounceSample {
	float3 wi;
	float  pdf;				// solid-angle pdf for MIS; 0 for a delta lobe, and a mirror without light samples (mirrorF)
	bool   specular;		// a mirror: the next light hit is MIS-weighted only if pdf > 0
	bool   countsBounce;	// counts toward max_bounces (diffuse, glossy, blurred mirror)
	bool   ok;				// false: the path ends here
	bool   diffuse;			// the body: a fluorescent dye's bounce takes `scale` and its own colour
	float  scale;			// of the lane's colour (Bsdf::weight)
	float3 own;				// hair's and `layers weighted`'s whole weight, the same for every lane
	Surf::Sampled s;
};

// The material at one path vertex: the one dispatch point
struct Bsdf {
	int    kind;
	float3 ns, wo;			// shading normal on the side wo is on; toward the viewer
	SurfLook look;
	Surf   sf;				// (its frame serves `layers weighted`, its `through` hair)
	SurfColours col;		// lane 0's
	float3 Rp;				// the mirror share as the material has it, RGB: for the picks (col.mirror: at the lane's wavelength)
	float  pMirror, aD, gloss;
	bool glossCone;			// `gloss_cone on`: gloss jitters the mirror in the 2007 cone
	SurfMirror glossy;		// the mirror share made rough by gloss, where glossA, its alpha, is over 0
	float glossA;
	bool weighted;			// `layers weighted`
	float  ks, phongExp;	// the 2007 highlight (`shading phong`), 0: none
	union {
		principled::Layered lay;	// `layers weighted`
		hair::Bsdf hb;				// MAT_HAIR
	};
	float3 hX, hY, hZ, hwo;	// the fibre's frame (x along it, z = wo across it)

	// First what the material and the maps say here; the lanes' colours are made of that, and then init().
	//  walkExit: where a subsurface random walk leaves (path.cc): a white Lambertian boundary, no mirror and no
	//  highlight (the walk's throughput holds the colour)
	MRT_HD void begin( const GpuMaterial& m, bool walkExit, bool cone, bool weightedLayers, bool phongHl, const float* tables,
			float mapRough, float mapSpec, float bumpVar ){
		kind = walkExit ? (int)MAT_PHONG : m.kind;
		surfLook( look, m, phongHl, tables, mapRough, mapSpec, bumpVar );
		weighted = !walkExit && kind == MAT_LAYERED && weightedLayers;
		if( walkExit ){ look.kind = surf::MATT;  look.sheen = 0.0f; }
		if( weighted ) look.kind = surf::METAL;
		glossCone = cone;
		Rp = kind == MAT_PHONG && !walkExit ? clamp01( m.reflect ) : f3( 0 );
		gloss = walkExit ? 0.0f : m.gloss;
		ks = phongHl && kind == MAT_PHONG && !walkExit ? m.ks * mapSpec : 0.0f;
		phongExp = m.phongExp;
	}
	// col: set. aD_: the body's mean over the lanes, a dye's light in it: the picks'. fuzzTop: the largest of its RGB
	//  mirrorMost: the most the mirror share is picked with (path.cc ptsBody)
	MRT_HD void init( const GpuMaterial& m, const SurfSide& side, float aD_, float fuzzTop, float mirrorMost = 1.0f ){
		ns = fromLw( side.n );  wo = fromLw( side.wo );
		aD = aD_;
		const float aR = mean3( Rp );
		pMirror = fminf_( mirrorMost, aR <= 0.0f ? 0.0f : aD <= 0.0f ? 1.0f : clampf( aR / ( aR + aD ), 0.05f, 0.95f ) );
		surfInit( sf, look, side, pMirror, surfMeans( aD, mean3( f3( 1 ) - Rp ) * look.ks, fuzzTop ), col );
		glossA = pMirror > 0.0f && !glossCone && gloss > 0.0f ? ggx::glossAlpha( gloss ) : 0.0f;
		if( glossA > 0.0f ) glossInit( glossy, m, ns, wo, glossA );
		if( weighted )
			lay.init( m, m.metal != 0, fromCols( col.f0 ), fromCols( col.kd ), fromCols( col.fuzz ), fuzzTop, fromLw( sf.woL ), col.film ? col.film->f : nullptr, look.ax, look.ay );
	}
	// ... and the weights that lamp paths share are asked for (Surface::dens)
	MRT_HD void weighIn( const GpuMaterial& m, float3 plain ){
		sf.weighIn( surfPlain( m, look, f3( 1 ) - Rp, plain ), surfTextured( m ) ); }

#ifdef MRT_GLOSS_LIGHTS
	// mrt-184, `gloss_light_samples` (path.cc roughMirror, the weights are there): the alpha of a
	//  rough mirror that takes light samples too; 0: none. Set by tracePath after init
	//  bareA: the same of a lamp without a size, which it takes where the path ends (last) too, as a metal does (mrt-206)
	float mirrorA, bareA;
	MRT_HD void setMirrorLights( bool on, bool last ){
		bareA = on && dot( ns, wo ) > 0.0f ? glossA : 0.0f;
		mirrorA = last ? 0.0f : bareA;
	}
	// the mirror's f cos / R toward wi; pm: its bounce's density
	MRT_HD float mirrorF( float3 wi, float& pm ) const {
		pm = 0.0f;
		if( mirrorA <= 0.0f || dot( wi, ns ) <= 0.0f ) return 0.0f;
		float p1;
		const float f1 = glossF( glossy, wi, p1 );
		pm = pMirror * p1;
		return f1 * sf.through( toLw( wi ) );
	}
	MRT_HD float mirrorBare( float3 wi ) const {
		if( bareA <= 0.0f || dot( wi, ns ) <= 0.0f ) return 0.0f;
		float p1;
		const float f1 = glossF( glossy, wi, p1 );
		return f1 * sf.through( toLw( wi ) );
	}
#endif
	MRT_HD float3 toHair( float3 v ) const { return f3( dot( v, hX ), dot( v, hY ), dot( v, hZ ) ); }

	// a hair fibre (path.cc's onHair), after init: tangent T along the strand, n the tube's normal
	//  sigmaA: the material's (m.hairSigmaA), or a `curves` file's colour there (hair.h)
	MRT_HD void initHair( const GpuMaterial& m, float3 T, float3 n, float3 sigmaA ){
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

	// BSDF x cos toward wi in one lane's colours, what the true face and relief take of it (Surface::through) off.
	//  share: 1 - the subsurface share
	MRT_HD float3 evalF( float3 wi, float share, const SurfColours& c ) const {
		if( kind == MAT_HAIR ) return hb.evalCos( hwo, toHair( wi ) ) * sf.through( toLw( wi ) );
		if( weighted ) return lay.evalCos( fromLw( sf.toLocal( toLw( wi ) ) ) ) * sf.through( toLw( wi ) );
		return surfF( sf, wi, c, share );
	}
	MRT_HD float pdf( float3 wi ) const {
		if( kind == MAT_HAIR ) return hb.pdf( hwo, toHair( wi ) );
		if( weighted ) return lay.pdf( fromLw( sf.toLocal( toLw( wi ) ) ) );
		return surfPdf( sf, wi );
	}
	// a dye's light, over its colour (the subsurface share left out)
	MRT_HD float dyeCos( float3 wi ) const { return sf.dyed( toLw( wi ), 1.0f ) * sf.through( toLw( wi ) ); }
	// the Phong highlight (Phong materials only), as Whitted draws it
	MRT_HD float highlight( float3 wi ) const {
		if( ks <= 0.0f ) return 0.0f;
		float c = dot( ns, wi );
		if( c <= 0.0f || sf.through( toLw( wi ) ) <= 0.0f ) return 0.0f;
		float3 r = ns * ( 2.0f * c ) - wi;
		// pow( x, 0 ) is 1 on the CPU; __powf (fast math) gives NaN for 0^0
		return phongExp == 0.0f ? ks : ks * powf( fmaxf_( 0.0f, dot( wo, r ) ), phongExp );
	}

	// c, the lobe choice, among all that is not the mirror share. (c >= pMirror)
	MRT_HD float unmirrored( float c ) const { return ( c - pMirror ) / ( 1.0f - pMirror ); }
	// the bounce from direction d (= -wo); u, v the BSDF point, c the lobe choice
	MRT_HD BounceSample sample( float3 d, float u, float v, float c ) const {
		BounceSample b;
		b.ok = false;  b.specular = false;  b.countsBounce = true;  b.pdf = 0.0f;
		b.diffuse = false;  b.scale = 1.0f;
		b.own = f3( 0 );  b.wi = f3( 0 );
		if( kind == MAT_HAIR ){
			// a lobe (R, TT, TRT or the rest) picked by c, then its cone and azimuth
			float3 wiL;
			if( !hb.sample( hwo, c, u, v, wiL ) ) return b;
			const float pdf = hb.pdf( hwo, wiL );
			if( !( pdf > 0.0f ) ) return b;
			b.own = hb.evalCos( hwo, wiL ) / pdf;
			b.wi = hX * wiL.x + hY * wiL.y + hZ * wiL.z;
			b.pdf = pdf;  b.ok = true;
			return b;
		}
		if( weighted ){
			float3 wiL;
			if( !lay.valid() || !lay.sample( u, v, c, wiL ) ) return b;
			float pdf = lay.pdf( wiL );
			if( !( pdf > 0.0f ) ) return b;
			b.own = lay.evalCos( wiL ) / pdf;
			b.wi = fromLw( sf.toWorld( toLw( wiL ) ) );
			b.pdf = pdf;  b.ok = true;
			return b;
		}
		if( c < pMirror ){
			// mirror, roughened by gloss as in Whitted: a rough GGX mirror (mrt-95,
			//  ggx.h), or the 2007 cone with `gloss_cone on`; a delta lobe for MIS, but with mirrorF's pdf
			float3 wi = d - ns * ( 2.0f * dot( d, ns ) );
			b.countsBounce = false;
			float roughW = 1.0f;
			if( glossA > 0.0f ){
				roughW = glossSample( glossy, u, v, wi );
				if( !( roughW > 0.0f ) ) return b;		// it never left the facets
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
			b.scale = roughW / pMirror;
			b.specular = true;
			b.ok = true;
			return b;
		}
		if( !surfSample( sf, u, v, unmirrored( c ), b.s ) ) return b;
		b.wi = fromLw( b.s.wi );
		b.pdf = b.s.pdf;
		b.diffuse = b.s.body;
		b.scale = b.s.scale;
		b.ok = true;
		return b;
	}
	// the throughput's factor of that bounce in one lane's colours: f cos / pdf
	MRT_HD float3 weight( const BounceSample& b, const SurfColours& c ) const {
		if( b.specular ) return fromCols( c.mirror ) * b.scale;
		if( kind == MAT_HAIR || weighted ) return b.own;
		return fromCols( sf.tint( b.s, c ) ) * b.scale;
	}
};

} // namespace mrt

#endif
