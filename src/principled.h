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
// Sampling: one lobe is picked by its estimated albedo from wo (spec and coat get
// at least 15% each), then its direction: VNDF for the GGX lobes (Heitz 2018),
// cosine-weighted for the diffuse and the sheen. The weight is the whole f cos
// over the mixture pdf (one-sample MIS over lobes, as pbrt-v3's BSDF::Sample_f).
//
// Thin film (thin_film.h, `thin_film D N`): on the clearcoat if there is one (its
// Fresnel becomes the film's, over the coat's index 1.5; what the coat lets
// through, 1 - W F_film, is then per channel, so the base takes the complementary
// tint), else on the metal or plastic base's specular. Lobe picking uses the
// film's mean reflectance.
//
// Traced layers (mrt-97, the default; `layers weighted` keeps the sum above):
// the coat and the plastic interface are rough dielectrics the light refracts
// through and bounces under (Guo et al. 2018; pbrt-v4 LayeredBxDF), evaluated by
// the stochastic walk in gpu/shared/layered_walk.h, CPU and GPU. The weighted sum
// is what `layers weighted` renders.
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
//                           nothing on a metal; `layers weighted` shows the seen colour anyway)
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

// Schlick for a scalar F0
inline double schlick1( double f0, double c ){
	double m = std::pow( std::max( 0.0, 1.0 - c ), 5.0 );
	return f0 + ( 1.0 - f0 ) * m;
}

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

namespace principled {

// The layered BSDF at one shading point, in the local frame (z = the normal on
// wo's side, x = the metal's tangent). Built once per vertex.
struct Layered {
	// base
	bool metal, plastic;
	gmVector3 f0;			// metal F0 (linear), or the plastic's grey F0
	double ax, ay;			// base GGX alpha
	gmVector3 kd;			// diffuse albedo (0 for a metal)
	// layers
	double coat, coatA;
	double sheen, sheenA;
	gmVector3 csheen;
	gmVector3 wo;
	double above;			// what reaches the base: (1 - coat F)(1 - sheen E)
	double pSpec, pDiff, pCoat, pSheen;
	// thin film (thin_film.h): on the coat, or (no coat) on the metal/plastic base
	thinfilm::Film fl;
	bool filmCoat = false, filmBase = false;
	gmVector3 aboveV;		// filmCoat: `above` per channel

	// film: the thin film at this point (its base index set for the layer it is
	//  on: coat 1.5, plastic_ior, or the metal's), or NULL
	// fuzz: the sheen's colour, white to the base colour's hue (Burley 2012; surface_look.h: a lane's in a spectral scene);
	//  fuzzTop: the largest of its RGB, for the sheen's albedo
	Layered( const layer_params& L, bool isMetal, const gmVector3& metalF0, double ax_, double ay_,
			const gmVector3& albedo, const gmVector3& fuzz, double fuzzTop, const gmVector3& woL, const thinfilm::Film* film = nullptr )
		: metal( isMetal ), plastic( !isMetal && L.plastic ), ax( ax_ ), ay( ay_ ),
		  coat( L.coat ), coatA( L.coatAlpha ), sheen( L.sheen ), sheenA( L.sheenAlpha ), csheen( fuzz ), wo( woL ){
		if( film ){
			fl = *film;
			filmCoat = coat > 0.0;
			filmBase = !filmCoat && ( metal || plastic );
		}
		double F0p = L.plasticF0();
		f0 = metal ? metalF0 : gmVector3( F0p, F0p, F0p );
		kd = metal ? gmVector3() : albedo;
		const double co = wo[2];
		double Fc = coat * schlick1( 0.04, co );
		gmVector3 FcV;
		if( filmCoat ){
			FcV = fl.R( co ) * coat;
			Fc = thinfilm::Film::mean( FcV );
		}
		double Es = sheen > 0.0 ? sheen * std::min( 1.0, fuzzTop )
			* L.sheenAlbedo( co ) : 0.0;
		above = ( 1.0 - Fc ) * ( 1.0 - Es );
		if( filmCoat )
			aboveV = ( gmVector3( 1, 1, 1 ) - FcV ) * ( 1.0 - Es );
		const double Ffilm = filmBase ? thinfilm::Film::mean( fl.R( co ) ) : 0.0;
		// lobe weights: their albedos seen from wo
		double wCoat = Fc, wSheen = ( 1.0 - Fc ) * Es, wSpec, wDiff;
		double mkd = ( kd[0] + kd[1] + kd[2] ) / 3.0;
		if( metal ){
			gmVector3 F = ggx::schlick( f0, co );
			wSpec = above * ( filmBase ? Ffilm : ( F[0] + F[1] + F[2] ) / 3.0 );
			wDiff = 0.0;
		}
		else if( plastic ){
			double F = filmBase ? Ffilm : schlick1( F0p, co );
			wSpec = above * F;
			wDiff = above * mkd * ( 1.0 - F );
		}
		else{
			wSpec = 0.0;
			wDiff = above * mkd;
		}
		double sum = wCoat + wSheen + wSpec + wDiff;
		if( sum <= 0.0 ){ pSpec = pDiff = pCoat = pSheen = 0.0; return; }
		// the narrow lobes get at least 15% each, so highlights are found by the bounce too
		if( wCoat > 0.0 ) wCoat = std::max( wCoat, 0.15 * sum );
		if( wSpec > 0.0 ) wSpec = std::max( wSpec, 0.15 * sum );
		sum = wCoat + wSheen + wSpec + wDiff;
		pCoat = wCoat / sum;  pSheen = wSheen / sum;  pSpec = wSpec / sum;  pDiff = wDiff / sum;
	}

	bool valid( void ) const { return pCoat + pSheen + pSpec + pDiff > 0.0; }

	// f(wo, wi) cos(theta_i)
	gmVector3 evalCos( const gmVector3& wi ) const {
		if( wi[2] <= 0.0 || wo[2] <= 0.0 ) return gmVector3();
		gmVector3 base;
		if( filmBase ){
			double cosH;
			const double k = ggx::evalCosNoF( wo, wi, ax, ay, cosH );
			if( k > 0.0 ) base = fl.R( cosH ) * k;
		}
		else if( metal || plastic )
			base = ggx::evalCos( f0, wo, wi, ax, ay );
		if( plastic ){
			double a = 1.0 - std::pow( 1.0 - 0.5 * wi[2], 5.0 ), b = 1.0 - std::pow( 1.0 - 0.5 * wo[2], 5.0 );
			base += kd * ( 28.0 / ( 23.0 * M_PI ) * ( 1.0 - f0[0] ) * a * b * wi[2] );
		}
		else if( !metal )
			base += kd * ( wi[2] / M_PI );
		gmVector3 f = filmCoat ? gmVector3( base[0] * aboveV[0], base[1] * aboveV[1], base[2] * aboveV[2] )
		                       : base * above;
		if( sheen > 0.0 )
			f += csheen * ( sheen * ( 1.0 - ( filmCoat ? thinfilm::Film::mean( fl.R( wo[2] ) ) * coat
			                                          : coat * schlick1( 0.04, wo[2] ) ) ) * sheenCos( wo, wi, sheenA ) );
		if( filmCoat ){
			double cosH;
			const double k = ggx::evalCosNoF( wo, wi, coatA, coatA, cosH );
			if( k > 0.0 ) f += fl.R( cosH ) * ( k * coat );
		}
		else if( coat > 0.0 )
			f += ggx::evalCos( gmVector3( 0.04, 0.04, 0.04 ), wo, wi, coatA, coatA ) * coat;
		return f;
	}

	// the mixture pdf (solid angle) of sample()
	double pdf( const gmVector3& wi ) const {
		if( wi[2] <= 0.0 ) return 0.0;
		double p = ( pDiff + pSheen ) * wi[2] / M_PI;
		if( pSpec > 0.0 ) p += pSpec * ggx::pdfVNDF( wo, wi, ax, ay );
		if( pCoat > 0.0 ) p += pCoat * ggx::pdfVNDF( wo, wi, coatA, coatA );
		return p;
	}

	// a direction wi (local) for u, v, c in [0,1); false if it went below
	bool sample( double u, double v, double c, gmVector3& wi ) const {
		if( c < pSpec || c < pSpec + pCoat ){
			double a = c < pSpec ? ax : coatA, b = c < pSpec ? ay : coatA;
			gmVector3 wm = ggx::sampleVNDF( wo, a, b, u, v );
			wi = wm * ( 2.0 * dot( wo, wm ) ) - wo;
			return wi[2] > 0.0;
		}
		// cosine-weighted (diffuse, sheen): Malley's method on the concentric disc
		double x, y;
		{
			double sx = 2.0 * u - 1.0, sy = 2.0 * v - 1.0, r, th;
			if( sx == 0.0 && sy == 0.0 ){ x = y = 0.0; }
			else{
				if( std::fabs( sx ) > std::fabs( sy ) ){ r = sx; th = ( M_PI / 4.0 ) * ( sy / sx ); }
				else{ r = sy; th = M_PI / 2.0 - ( M_PI / 4.0 ) * ( sx / sy ); }
				x = r * std::cos( th );  y = r * std::sin( th );
			}
		}
		wi = gmVector3( x, y, std::sqrt( std::max( 0.0, 1.0 - x * x - y * y ) ) );
		return wi[2] > 0.0;
	}
};

} // namespace principled

#endif
