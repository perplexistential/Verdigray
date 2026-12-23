// skin.h (mrt-194): the film's skin, and a highlight whose roughness changes
// over the surface (roughness_map, bump_roughness).
//
// Skin is a material of the plain (Phong-class) kind with `skin` in its block:
//
//   under the surface   the subsurface random walk (`subsurface S radius r g b`,
//                       Chiang 2016 / Christensen-Burley as path.cc has it), or the
//                       diffuse where S < 1
//   the highlight       TWO GGX lobes of one Fresnel, mixed: w1 of the first, 1 - w1
//                       of the second (a linear mix of two lobes is how the measured
//                       fits are given: Graham et al. 2013, "Measurement-Based
//                       Synthesis of Facial Microgeometry", Table 2; Jimenez / von
//                       der Pahlen's 85 % + 15 %). Schlick Fresnel from the index.
//                       What the highlight reflects is taken from what goes under:
//                       (1 - ks E(wo)) (1 - ks E(wi)) / (1 - ks Eavg) (Kelemen &
//                       Szirmay-Kalos 2001; d'Eon & Luebke, GPU Gems 3 ch. 14.5.2:
//                       "the energy available for subsurface scattering is exactly
//                       all energy not reflected directly by the specular BRDF"),
//                       E the mix's directional albedo
//   the fuzz            the sheen of principled.h on top (`sheen`, `sheen_tint`,
//                       `sheen_roughness`: Charlie D, Estevez & Kulla 2017; Neubelt
//                       & Pettineo's visibility): f = fuzz + (1 - Es(wo)) (the rest),
//                       Es the fuzz's directional albedo
//
// Scene words, in begin_material:
//   skin                      this material is skin (not for metal, plastic,
//                             clearcoat, glass, reflect, hair: those words are
//                             ignored with a message)
//   skin_ior N                the index the highlight's Fresnel comes from
//                             (default 1.4: GPU Gems 3 after Donner & Jensen 2006;
//                             F0 = 0.028. Published values go from 1.3 to 1.4)
//   skin_lobes R1 R2 W1       the two lobes' roughness (alpha = R^2, as `roughness`)
//                             and the first one's share. Default 0.5 0.354 0.85:
//                             alpha 0.25 and 0.125, 85 % : 15 %, Graham et al.'s
//                             forehead (their Beckmann m used as the GGX alpha: no
//                             source gives a conversion; a limit, not a fit)
//   specular K                scales the whole highlight (default 1)
//   sheen ... / subsurface ... / texture_map ... as elsewhere
//
// Limits (docs/traced-audit.md): the boundary is not refractive (the walk enters
// and leaves through a diffuse interface, as Chiang 2016 has it); the fuzz takes
// its share by its albedo at wo alone (not reciprocal, as the sheen of
// principled.h); lamp paths join at skin on the CPU (skin_lamp.h), not yet on the card,
// and not where maps change its highlight (material.h cameraOnly); Whitted draws it
// with the first lobe alone.
//
// roughness_map / specular_map / bump_roughness: material.h.

#ifndef SKIN_H
#define SKIN_H

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include "microfacet.h"

struct skin_params {
	bool on = false;
	double ior = 1.4;
	double a1 = 0.25, a2 = 0.125, w1 = 0.85;		// the lobes' GGX alphas, the first one's share

	bool read( const std::string& cmd, std::istream& ins ){
		if( cmd == "skin" ) on = true;
		else if( cmd == "skin_ior" ){
			ins >> ior;
			if( !ins || !( ior > 1.0 ) || ior > 3.0 ){
				std::cerr << "material: skin_ior needs an index above 1 (at most 3); 1.4 is used" << std::endl;
				ior = 1.4;
			}
		}
		else if( cmd == "skin_lobes" ){
			double r1 = 0, r2 = 0, w = 0;
			ins >> r1 >> r2 >> w;
			if( !ins || r1 < 0 || r2 < 0 || r1 > 1 || r2 > 1 || w < 0 || w > 1 )
				std::cerr << "material: skin_lobes needs R1 R2 W1, each 0..1; the default is kept" << std::endl;
			else{ a1 = metal_params::toAlpha( r1 );  a2 = metal_params::toAlpha( r2 );  w1 = w; }
		}
		else return false;
		return true;
	}
	double f0( void ) const { const double r = ( ior - 1.0 ) / ( ior + 1.0 );  return r * r; }
};

namespace skin {

// E(mu) and Eavg of GGX with one Schlick F0 at NR roughnesses r_j = j / (NR - 1)
//  (alpha = r^2, at least 0.001): between them linear in r. E and Eavg are taken
//  with the same weights, so the pair stays consistent (2 int E mu dmu = Eavg)
struct Table {
	enum { NR = 16 };
	double E[NR][ggx::SPEC_E_N], Eavg[NR];
	void fill( double f0 ){
		for( int j = 0; j < NR; j++ ){
			const double r = j / ( NR - 1.0 );
			ggx::tabulateAlbedo( f0, std::max( 1e-3, r * r ), E[j], Eavg[j] );
		}
	}
};

// the highlight at one point: two GGX lobes of one F0 (w1 of the first), or one
//  (w1 = 1). wo, wi local, z the normal
struct Lobes {
	const Table* T = nullptr;
	double a1 = 1, a2 = 1, w1 = 1, f0 = 0.04;
	int j1 = 0, j2 = 0;
	double t1 = 0, t2 = 0;

	static void place( double alpha, int& j, double& t ){
		const double x = std::sqrt( std::min( 1.0, std::max( 0.0, alpha ) ) ) * ( Table::NR - 1 );
		j = std::max( 0, std::min( Table::NR - 2, (int)x ) );
		t = std::min( 1.0, std::max( 0.0, x - j ) );
	}
	void init( const Table* table, double F0, double alpha1, double alpha2, double share1 ){
		T = table;  f0 = F0;
		a1 = std::min( 1.0, std::max( 1e-3, alpha1 ) );
		a2 = std::min( 1.0, std::max( 1e-3, alpha2 ) );
		w1 = share1;
		place( a1, j1, t1 );
		place( a2, j2, t2 );
	}
	// the mix's directional albedo at cos mu, and its mean
	double E( double mu ) const {
		const double e1 = ggx::albedoAt( T->E[j1], mu ) * ( 1.0 - t1 ) + ggx::albedoAt( T->E[j1 + 1], mu ) * t1;
		if( w1 >= 1.0 ) return e1;
		const double e2 = ggx::albedoAt( T->E[j2], mu ) * ( 1.0 - t2 ) + ggx::albedoAt( T->E[j2 + 1], mu ) * t2;
		return w1 * e1 + ( 1.0 - w1 ) * e2;
	}
	double Eavg( void ) const {
		const double e1 = T->Eavg[j1] * ( 1.0 - t1 ) + T->Eavg[j1 + 1] * t1;
		if( w1 >= 1.0 ) return e1;
		return w1 * e1 + ( 1.0 - w1 ) * ( T->Eavg[j2] * ( 1.0 - t2 ) + T->Eavg[j2 + 1] * t2 );
	}
	// f cos(theta_i) of the mix (no ks)
	gmVector3 evalCos( const gmVector3& wo, const gmVector3& wi ) const {
		const gmVector3 F( f0, f0, f0 );
		gmVector3 f = ggx::evalCos( F, wo, wi, a1, a1 ) * w1;
		if( w1 < 1.0 ) f = f + ggx::evalCos( F, wo, wi, a2, a2 ) * ( 1.0 - w1 );
		return f;
	}
	// the density sample() draws wi with
	double pdf( const gmVector3& wo, const gmVector3& wi ) const {
		double p = w1 * ggx::pdfVNDF( wo, wi, a1, a1 );
		if( w1 < 1.0 ) p += ( 1.0 - w1 ) * ggx::pdfVNDF( wo, wi, a2, a2 );
		return p;
	}
	// a direction off one lobe's visible normals (Heitz 2018), the lobe picked by its share
	gmVector3 sample( const gmVector3& wo, double u, double v ) const {
		double a = a1;
		if( w1 < 1.0 ){
			if( u < w1 ) u = u / w1;
			else{ u = ( u - w1 ) / ( 1.0 - w1 );  a = a2; }
		}
		const gmVector3 wm = ggx::sampleVNDF( wo, a, a, std::min( u, 0.99999999 ), v );
		return wm * ( 2.0 * dot( wo, wm ) ) - wo;
	}
};

// Bump turned into roughness (Hery, Kass, Ling, "Geometry into Shading", Pixar TM
//  14-04, Eq. 3; LEAN, Olano & Baker 2010): the bump's slopes that the pixel's
//  footprint averaged away, variance s2 per axis, widen the lobe:
//  m_eff^2 = m^2 + 2 s2 (Beckmann's m; used for the GGX alpha as the 2017 course
//  notes do, "works pretty well with GGX": no GGX-specific form is published)
inline double widened( double alpha, double slopeVar ){
	return std::min( 1.0, std::sqrt( alpha * alpha + 2.0 * std::max( 0.0, slopeVar ) ) );
}

// A metal's or a plastic's two alphas where the maps speak (material.h): roughness_map's
//  value (mapRough >= 0) becomes their geometric mean, their ratio kept (a `roughness_uv`
//  pair stays as anisotropic as it was); then the bump's lost slopes widen each
inline void mapped( double& ax, double& ay, double mapRough, double slopeVar ){
	if( mapRough >= 0.0 ){
		const double a = std::max( 1e-3, mapRough * mapRough ), g = std::sqrt( ax * ay );
		if( g > 0.0 ){ ax = ax / g * a;  ay = ay / g * a; }
		else ax = ay = a;
		ax = std::min( 1.0, std::max( 1e-3, ax ) );
		ay = std::min( 1.0, std::max( 1e-3, ay ) );
	}
	if( slopeVar > 0.0 ){ ax = widened( ax, slopeVar );  ay = widened( ay, slopeVar ); }
}

} // namespace skin

#endif // SKIN_H
