// *****************************************************************************
//    file: principled.h
// purpose: Principled-style material layers for `integrator path`: a dielectric
//          "soft plastic" base, a clearcoat over any base (metal included) and a
//          sheen for cloth and velvet. Built on the GGX code of microfacet.h.
//
// The stack, from the top (Burley, "Physically Based Shading at Disney",
// SIGGRAPH 2012 course notes; Burley, "Extending the Disney BRDF to a BSDF with
// Integrated Subsurface Scattering", SIGGRAPH 2015 course notes; Blender Cycles'
// Principled BSDF v2, intern/cycles/kernel/closure/bsdf_principled* and
// svm_closure.h, which layers coat > sheen > base by albedo scaling):
//
//   clearcoat  W * GGX(F0 = 0.04, i.e. IOR 1.5, white), isotropic, alpha from
//              clearcoat_roughness^2. What it reflects is taken from everything
//              under it: they are scaled by 1 - W * F_schlick(0.04, n.wo), as
//              Cycles does (its coat attenuates the closures below by 1 - albedo).
//   sheen      W * Csheen * f_charlie: the "Charlie" sheen of Estevez & Kulla,
//              "Production Friendly Microfacet Sheen BRDF" (SIGGRAPH 2017 course,
//              Physically Based Shading in Theory and Practice), the inverted
//              Gaussian-like D = (2 + 1/a) sin(theta_h)^(1/a) / 2pi, with the
//              cheap visibility V = 1 / (4 (cos_i + cos_o - cos_i cos_o)) of
//              Neubelt & Pettineo (SIGGRAPH 2013) as Filament and glTF
//              KHR_materials_sheen use it. Csheen = mix(white, the base colour's
//              hue, sheen_tint) as Burley 2012. The layers under the sheen are
//              scaled by 1 - W max(Csheen) E(n.wo), E the sheen's directional
//              albedo, tabulated per material (KHR_materials_sheen's albedo
//              scaling; the table is ours, by quadrature).
//   base       metal: the GGX conductor of microfacet.h (F0 colour, anisotropy).
//              plastic: GGX with F0 = ((ior-1)/(ior+1))^2 over a Lambert-like
//              diffuse, the two coupled as Ashikhmin & Shirley, "An Anisotropic
//              Phong BRDF Model" (JGT 2000), eq. 5 (pbrt-v3 section 8.5,
//              FresnelBlend): the diffuse is
//                (28 / 23 pi) Rd (1 - F0) (1 - (1 - cos_i/2)^5) (1 - (1 - cos_o/2)^5)
//              so the diffuse fades where the Fresnel reflection grows, reciprocal
//              and energy-conserving (a cheap stand-in for Kulla-Conty).
//              Otherwise (a Phong material with a coat or sheen): Lambertian Rd/pi.
//
// Thin film (thin_film.h, `thin_film D N`): on the clearcoat if there is one, else on the metal or plastic base's
// specular.
//
// The coat and the plastic interface are rough dielectrics the light refracts through and bounces under (Guo et al.
// 2018; pbrt-v4 LayeredBxDF), evaluated by the stochastic walk in gpu/shared/layered_walk.h, CPU and GPU.
//
// Not done: multiple-scattering energy compensation of rough GGX (Kulla-Conty;
// a very rough plastic or coat reads slightly dark), coat absorption/tint
// (a medium in the layer), metallic flakes. Whitted (Scene::calcPointColor)
// ignores these lobes.
//
// Scene keywords inside begin_material (layer_params::read):
//   plastic                 dielectric base: `color`/texture is the diffuse, under a
//                           GGX specular of `roughness` (the metal keyword's)
//   plastic_ior N           its index of refraction (default 1.5 -> F0 = 0.04)
//   seen_color              `color` and `texture_map` are the colour seen THROUGH the clear skin
//                           (plastic, clearcoat), as in Blender's Principled. Without it they are
//                           the matt body's under the skin, which traps light: a dark one looks
//                           less than half as bright, white stays white. (layered_walk.h underSkin;
//                           nothing on a metal)
//   clearcoat W             0..1 coat strength (default 0 = none)
//   clearcoat_roughness R   0..1 (default 0.03)
//   sheen W                 0..1 sheen strength (default 0 = none)
//   sheen_tint T            0..1, white (0) to the base colour's hue (1); default 0.5
//   sheen_roughness R       0..1 (default 0.5; low = a tight grazing rim, as satin)
// *****************************************************************************

#ifndef PRINCIPLED_H
#define PRINCIPLED_H

#include <cmath>
#include <string>
#include <vector>
#include <iostream>
#include <algorithm>
#include <gmVec3.h>
#include "microfacet.h"
#include "thin_film.h"

namespace principled {

inline double clamp01( double x ){ return std::min( 1.0, std::max( 0.0, x ) ); }

// Charlie sheen D and the Neubelt-Pettineo visibility (see the top)
inline double charlieD( double cosH, double a ){
	double inv = 1.0 / a, sin2 = std::max( 0.0, 1.0 - cosH * cosH );
	return ( 2.0 + inv ) * std::pow( sin2, 0.5 * inv ) / ( 2.0 * M_PI );
}
inline double sheenV( double ci, double co ){
	return 1.0 / ( 4.0 * std::max( 1e-6, ci + co - ci * co ) );
}
// the sheen's f cos for a white Csheen; wo, wi local (z = normal), both above
inline double sheenCos( const gmVector3& wo, const gmVector3& wi, double a ){
	if( wi[2] <= 0.0 || wo[2] <= 0.0 ) return 0.0;
	gmVector3 h = wo + wi;
	double len = h.length();
	if( len <= 1e-12 ) return 0.0;
	return charlieD( h[2] / len, a ) * sheenV( wi[2], wo[2] ) * wi[2];
}

} // namespace principled

// The layers of a material. read() takes one keyword (already read into cmd) and
// its arguments; it returns false for words it does not know. finish() after the
// material is read.
struct layer_params {
	bool plastic = false, seen = false;
	double ior = 1.5;
	double coat = 0.0, coatAlpha = 0.03 * 0.03;
	double sheen = 0.0, sheenTint = 0.5, sheenAlpha = 0.5;
	static const int SHEEN_E_N = 32;
	std::vector<double> sheenE;		// directional albedo of the sheen, by cos_o

	bool on( void ) const { return plastic || coat > 0.0 || sheen > 0.0; }
	double plasticF0( void ) const { double r = ( ior - 1.0 ) / ( ior + 1.0 ); return r * r; }

	static double readUnit( std::istream& ins, const char* what, double fallback ){
		double x = fallback;
		ins >> x;
		if( ins.fail() ){
			std::cerr << "material: '" << what << "' needs a number 0..1; using " << fallback << std::endl;
			if( !ins.eof() ) ins.clear();
			x = fallback;
		}
		return principled::clamp01( x );
	}

	bool read( const std::string& cmd, std::istream& ins ){
		if( cmd == "plastic" )
			plastic = true;
		else if( cmd == "seen_color" )
			seen = true;
		else if( cmd == "plastic_ior" ){
			ins >> ior;
			if( ins.fail() || ior < 1.0 ){
				std::cerr << "material: 'plastic_ior N' needs N >= 1; using 1.5" << std::endl;
				if( ins.fail() && !ins.eof() ) ins.clear();
				ior = 1.5;
			}
		}
		else if( cmd == "clearcoat" )
			coat = readUnit( ins, "clearcoat", 1.0 );
		else if( cmd == "clearcoat_roughness" )
			coatAlpha = metal_params::toAlpha( readUnit( ins, "clearcoat_roughness", 0.03 ) );
		else if( cmd == "sheen" )
			sheen = readUnit( ins, "sheen", 1.0 );
		else if( cmd == "sheen_tint" )
			sheenTint = readUnit( ins, "sheen_tint", 0.5 );
		else if( cmd == "sheen_roughness" )
			sheenAlpha = std::max( 0.05, readUnit( ins, "sheen_roughness", 0.5 ) );
		else
			return false;
		return true;
	}

	// tabulate the sheen's directional albedo E(cos_o) (midpoint quadrature)
	void finish( void ){
		sheenE.clear();
		if( sheen <= 0.0 ) return;
		const int NT = 48, NP = 48;
		for( int k = 0; k < SHEEN_E_N; k++ ){
			double co = ( k + 0.5 ) / SHEEN_E_N;
			gmVector3 wo( std::sqrt( 1.0 - co * co ), 0.0, co );
			double sum = 0.0;
			for( int i = 0; i < NT; i++ ){
				double ci = ( i + 0.5 ) / NT, si = std::sqrt( 1.0 - ci * ci );	// d(omega) = d(cos) d(phi)
				for( int j = 0; j < NP; j++ ){
					double phi = 2.0 * M_PI * ( j + 0.5 ) / NP;
					gmVector3 wi( si * std::cos( phi ), si * std::sin( phi ), ci );
					sum += principled::sheenCos( wo, wi, sheenAlpha );
				}
			}
			sheenE.push_back( std::min( 1.0, sum * ( 2.0 * M_PI ) / ( NT * NP ) ) );
		}
	}
	double sheenAlbedo( double co ) const {
		if( sheenE.empty() ) return 0.0;
		double x = principled::clamp01( co ) * SHEEN_E_N - 0.5;
		int i = std::max( 0, std::min( SHEEN_E_N - 2, (int)std::floor( x ) ) );
		double t = principled::clamp01( x - i );
		return sheenE[i] * ( 1.0 - t ) + sheenE[i + 1] * t;
	}
};

#endif
