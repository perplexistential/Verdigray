// surface_look.h (mrt-207): a material and the maps' word at a point as gpu/shared/surface.h reads them, for the
// camera's paths (path.cc) and the lamps' (lamp_paths.cc). What a surface does is in surface.h; here is no maths of it

#ifndef SURFACE_LOOK_H
#define SURFACE_LOOK_H

#include <optional>
#include "material.h"
#include "principled.h"
#include "skin_lamp.h"
#include "spectral.h"
#include "surface.h"
#include "thin_film.h"
#include "tonemap.h"
#include "gpu/shared/surface.h"

// a thin film (thin_film.h) as layered_walk.h and surface.h read it
struct LwFilm {
	const thinfilm::Film* f;
	bool bands = false;		// spectral::bandShares of its colour in the place of RGB (rough glass, a spectral scene)
	mrt::lw::V3<double> rgb( double c ) const {
		gmVector3 r = f->R( c );
		if( bands ) r = spectral::bandShares( r );
		return mrt::lw::v3( r[0], r[1], r[2] );
	}
};
// the film at point p of surface s: light arriving in index n1, over a base of
//  index n3 + i k3 (per channel), its thickness varied by thin_film_noise
inline thinfilm::Film filmAt( surface_t* s, material* m, const gmVector3& p, double time,
		double n1, const gmVector3& n3, const gmVector3& k3 ){
	const thin_film_params* tf = m->getThinFilm();
	thinfilm::Film f;
	f.n1 = n1;  f.nf = tf->ior;  f.n3 = n3;  f.k3 = k3;
	f.d = tf->noiseAmount > 0.0 ? tf->thicknessAt( s->objectPoint( p, time ) ) : tf->thickness;
	return f;
}
// ... on solid glass of index ior, for light that comes to it from its outside or its inside; none: no film on it. bands: LwFilm's
struct GlassFilm {
	std::optional<thinfilm::Film> film;
	LwFilm look;
	GlassFilm( surface_t* s, material* m, const gmVector3& p, double time, double ior, bool outside, bool bands ) : look{ nullptr, bands } {
		if( !m->hasThinFilm() ) return;
		const double n3 = outside ? ior : 1.0;
		film = filmAt( s, m, p, time, outside ? 1.0 : ior, gmVector3( n3, n3, n3 ), gmVector3( 0, 0, 0 ) );
		look.f = &*film;
	}
	GlassFilm( const GlassFilm& ) = delete;		// (look points into it)
	const LwFilm* get( void ) const { return look.f ? &look : nullptr; }
};
// ... over a metal or on the layers' top interface, or none: seen from the air. f0: the metal's, of the lane that asks
inline std::optional<thinfilm::Film> surfFilm( surface_t* s, material* m, const gmVector3& p, double time, const gmVector3& f0 ){
	if( !m->hasThinFilm() || !( m->isMetal() || m->isLayered() ) ) return std::nullopt;
	const layer_params* lp = m->getLayers();
	gmVector3 n3( 1.5, 1.5, 1.5 ), k3( 0, 0, 0 );		// the clearcoat's index
	if( !( m->isLayered() && lp->coat > 0.0 ) ){
		if( m->isMetal() ) thinfilm::metalIndex( f0, n3, k3 );
		else n3 = gmVector3( lp->ior, lp->ior, lp->ior );	// the plastic
	}
	return filmAt( s, m, p, time, 1.0, n3, k3 );
}
inline mrt::lw::V3<double> toLw( const gmVector3& v ){ return mrt::lw::v3( v[0], v[1], v[2] ); }
inline gmVector3 fromLw( const mrt::lw::V3<double>& v ){ return gmVector3( v.x, v.y, v.z ); }

typedef mrt::surf::Surface<double, 3, LwFilm> Surf;
struct SurfMirror : mrt::surf::RoughMirror<double> {		// (a plain name again when `--gloss-facets` goes)
	void init( const mrt::lw::V3<double>& n, const mrt::lw::V3<double>& to, double alpha ){ mrt::surf::RoughMirror<double>::init( n, to, alpha, material::glossFacets ); }
};
typedef mrt::surf::RoughGlass<double, LwFilm> SurfGlass;
typedef mrt::surf::Look<double> SurfLook;
typedef mrt::surf::Side<double> SurfSide;
typedef mrt::surf::Means<double> SurfMeans;
typedef Surf::CC SurfColours;

inline Surf::C toCols( const gmVector3& c ){ Surf::C r;  for( int i = 0; i < 3; i++ ) r.c[i] = c[i];  return r; }
inline gmVector3 fromCols( const Surf::C& c ){ return gmVector3( c.c[0], c.c[1], c.c[2] ); }

// mapRough, mapSpec, bumpVar: hit.h's (what roughness_map, specular_map and bump_roughness say there)
extern bool lampLanes;		// (lamp_paths.h)
inline SurfLook surfLook( material* m, bool shadingPhong, double mapRough = -1.0, double mapSpec = 1.0, double bumpVar = 0.0 ){
	SurfLook k = {};
	if( m->isCloth() ){ k.kind = mrt::surf::SHEET;  k.farShare = m->getCloth()->through;  return k; }		// (whatever else it is told to be)
	const layer_params& L = *m->getLayers();
	const bool sheen = L.sheen > 0.0 && ( m->isLayered() || m->isSkin() );
	k.sheen = sheen ? L.sheen : 0.0;
	k.sheenA = L.sheenAlpha;
	k.sheenE = sheen && !L.sheenE.empty() ? L.sheenE.data() : nullptr;
	if( m->isMetal() || m->isLayered() ){
		const metal_params* mp = m->getMetal();
		k.kind = m->isLayered() ? mrt::surf::LAYERS : mrt::surf::METAL;
		k.ax = mp->ax;  k.ay = mp->ay;
		if( mapRough >= 0.0 || bumpVar > 0.0 ) skin::mapped( k.ax, k.ay, mapRough, bumpVar );
		k.brush = mp->hasBrushCenter ? 2 : mp->hasTangent ? 1 : 0;
		k.brushV = toLw( mp->hasBrushCenter ? mp->brushCenter : mp->tangent );
		k.conductor = m->isMetal();
		k.plastic = L.plastic;
		k.seen = L.seen;
		k.worked = material::mattWorked;
		k.ior = L.ior;
		k.coat = L.coat;  k.coatA = L.coatAlpha;
		const skin::Table* tc = m->getCoatThrough(), * tp = m->getPlasticThrough();
		if( tc ){ k.coatT = tc->E[0];  k.coatM = tc->Eavg; }
		if( tp ){ k.plasticT = tp->E[0];  k.plasticM = tp->Eavg; }
		k.row = ggx::SPEC_E_N;  k.step = 1;
		return k;
	}
	const double ks = m->getSpecularStrength() * mapSpec;
	if( shadingPhong || !( ks > 0.0 || m->hasLobes() ) ){ k.kind = mrt::surf::MATT;  return k; }
	k.ks = std::min( 1.0, ks );
	k.wide = lampLanes && m->getFluorescence();
	if( !m->hasLobes() ){
		k.kind = mrt::surf::GLOSS;
		k.alpha = m->getSpecAlpha();
		k.E = m->getSpecE();
		k.Eavg = m->getSpecEavg();
		return k;
	}
	k.kind = mrt::surf::LOBES;
	skin::Lobes l;
	skin::lobesAt( m, mapRough, bumpVar, l );
	k.a1 = l.a1;  k.a2 = l.a2;  k.w1 = l.w1;  k.lobeF0 = l.f0;
	k.T = l.T->E[0];  k.row = ggx::SPEC_E_N;
	k.Tavg = l.T->Eavg;  k.step = 1;
	return k;
}
static_assert( (int)mrt::surf::E_N == (int)ggx::SPEC_E_N && (int)mrt::surf::E_N == (int)layer_params::SHEEN_E_N && (int)mrt::surf::LOBE_ROWS == (int)skin::Table::NR && (int)mrt::lw::THROUGH_N == (int)ggx::SPEC_E_N && (int)mrt::lw::THROUGH_ROWS == (int)skin::Table::NR, "surface.h's tables" );

// a surface without a word: hair, a walk's exit (their callers' own, or matt)
inline SurfLook surfMatt( void ){ SurfLook k = {};  k.kind = mrt::surf::MATT;  return k; }

// the fuzz's colour c (skin::fuzzColour, of the RGB albedo) at a wavelength; 0: none, an RGB scene. Made from the RGB as any
//  colour is, over its largest number m, as c goes over 1 and reflectance() does not; a lane's own albedo is one number, whose
//  hue is white. A grey c is itself at every wavelength (reflectance()'s bands add up to nearly 1, not to 1)
inline gmVector3 fuzzAt( const gmVector3& c, double lambda ){
	if( !( lambda > 0.0 ) || ( c[0] == c[1] && c[1] == c[2] ) ) return c;
	const double m = std::max( c[0], std::max( c[1], c[2] ) );
	return spectral::reflectance( c / m, lambda ) * m;
}
// the colours where the mirror share leaves `left`; a lane's own, each made at its wavelength (kd, f0 are; lambda: for the fuzz).
//  albedoRGB: the body's, never a lane's
inline SurfColours surfColours( material* m, const SurfLook& k, const gmVector3& albedoRGB, const gmVector3& kd, const gmVector3& left, const gmVector3& f0,
		const LwFilm* film = nullptr, double lambda = 0.0 ){
	SurfColours c;
	c.kd = toCols( kd );
	c.ks = toCols( left * k.ks );
	c.f0 = toCols( f0 );
	c.fuzz = toCols( k.sheen > 0.0 ? fuzzAt( skin::fuzzColour( albedoRGB, m->getLayers()->sheenTint ), lambda ) : gmVector3() );
	c.mirror = toCols( gmVector3( 1.0 - left[0], 1.0 - left[1], 1.0 - left[2] ) );
	c.film = film && film->f ? film : nullptr;
	return c;
}
inline double surfMean( const Surf::C& c ){ return ( c.c[0] + c.c[1] + c.c[2] ) / 3.0; }
inline double surfTop( const Surf::C& c ){ return std::max( c.c[0], std::max( c.c[1], c.c[2] ) ); }

// ... of the material's own colour, not its texture's, whose filter the two sides do not share: what the weights read
//  (Surface::weighIn)
inline bool surfTextured( material* m ){ return m->isTextureMapped() || m->hasProcTexture() || m->getColorMap(); }
inline SurfMeans surfPlain( material* m, const SurfLook& k, const gmVector3& left, bool linear ){
	const gmVector3 base = linear ? tonemap::srgbDecode( m->getColor() ) : m->getColor();
	SurfMeans a;
	a.kd = k.kind == mrt::surf::LAYERS ? ( base[0] + base[1] + base[2] ) / 3.0 : ( base[0] * left[0] + base[1] * left[1] + base[2] * left[2] ) / 3.0;		// (no mirror share beside layers)
	a.ks = ( left[0] + left[1] + left[2] ) / 3.0 * k.ks;
	a.fuzz = k.sheen > 0.0 ? surfTop( toCols( skin::fuzzColour( base, m->getLayers()->sheenTint ) ) ) : 0.0;
	return a;
}

#endif // SURFACE_LOOK_H
