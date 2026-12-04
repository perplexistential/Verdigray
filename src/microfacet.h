// *****************************************************************************
//    file: microfacet.h
// purpose: Physically based metal: the GGX / Trowbridge-Reitz microfacet BRDF.
//
//   f(wo,wi) = F(wo.wm) D(wm) G2(wo,wi) / ( 4 cos(theta_o) cos(theta_i) )
//
//   D   anisotropic GGX (Trowbridge & Reitz 1975; Walter et al., "Microfacet
//       Models for Refraction through Rough Surfaces", EGSR 2007, eq. 33;
//       anisotropic form as in pbrt-v4 section 9.6.1)
//   G2  height-correlated Smith masking-shadowing 1/(1+L(wo)+L(wi)) (Heitz,
//       "Understanding the Masking-Shadowing Function in Microfacet-Based
//       BRDFs", JCGT 3(2) 2014)
//   F   Schlick's approximation from the normal-incidence colour F0
//   wm  is sampled from the distribution of VISIBLE normals (Heitz, "Sampling
//       the GGX Distribution of Visible Normals", JCGT 7(4) 2018), so a ray
//       weight is just F * G2/G1(wo) (pbrt-v4 section 9.6.4)
//
// All vectors here are in the local shading frame: x = tangent (the
// roughness_u direction), y = bitangent, z = normal. Shading: Scene::calcMetalColor
// (metal.cc). roughness -> alpha = roughness^2 (Burley, "Physically-Based
// Shading at Disney", SIGGRAPH 2012), so roughness reads perceptually linear.
//
// Scene keywords inside begin_material (see metal_params::read):
//   metal copper|gold|silver|aluminium|aluminum|iron   or   metal R G B (F0)
//   roughness r           isotropic, 0 = mirror .. 1 = very rough
//   roughness_uv u v      anisotropic: u along the tangent, v across it
//   tangent x y z         world direction of the brushing (projected on the surface)
//   brush_center x y z    circular brushing around this point (a spun disc)
//   metal_samples N       reflection rays per shading point (default 8)
// *****************************************************************************

#ifndef MICROFACET_H
#define MICROFACET_H

#include <cmath>
#include <cstdlib>
#include <string>
#include <iostream>
#include <algorithm>
#include <gmVec3.h>

namespace ggx {

inline double sqr( double x ){ return x * x; }

// D(wm): anisotropic GGX normal distribution, wm a unit vector, wm.z > 0
inline double D( const gmVector3& wm, double ax, double ay ){
	if( wm[2] <= 0.0 ) return 0.0;
	double e = sqr( wm[0] / ax ) + sqr( wm[1] / ay ) + sqr( wm[2] );
	return 1.0 / ( M_PI * ax * ay * e * e );
}

// Smith Lambda(w) for GGX
inline double Lambda( const gmVector3& w, double ax, double ay ){
	double z2 = sqr( w[2] );
	if( z2 <= 0.0 ) return 1e30;
	double a2t2 = ( sqr( ax * w[0] ) + sqr( ay * w[1] ) ) / z2;
	return 0.5 * ( std::sqrt( 1.0 + a2t2 ) - 1.0 );
}

inline double G1( const gmVector3& w, double ax, double ay ){
	return 1.0 / ( 1.0 + Lambda( w, ax, ay ) );
}

// height-correlated masking-shadowing
inline double G2( const gmVector3& wo, const gmVector3& wi, double ax, double ay ){
	return 1.0 / ( 1.0 + Lambda( wo, ax, ay ) + Lambda( wi, ax, ay ) );
}

// Schlick: F0 + (1-F0)(1-cos)^5, per channel
inline gmVector3 schlick( const gmVector3& f0, double cosTheta ){
	double m = std::pow( std::max( 0.0, 1.0 - cosTheta ), 5.0 );
	return gmVector3( f0[0] + ( 1.0 - f0[0] ) * m,
	                  f0[1] + ( 1.0 - f0[1] ) * m,
	                  f0[2] + ( 1.0 - f0[2] ) * m );
}

// Heitz 2018, listing 1: a visible normal for view wo (wo.z > 0), u1,u2 in [0,1)
inline gmVector3 sampleVNDF( const gmVector3& wo, double ax, double ay,
		double u1, double u2 ){
	gmVector3 vh( ax * wo[0], ay * wo[1], wo[2] );
	vh.normalize();
	double lensq = sqr( vh[0] ) + sqr( vh[1] );
	gmVector3 t1 = lensq > 0.0 ? gmVector3( -vh[1], vh[0], 0.0 ) / std::sqrt( lensq )
	                           : gmVector3( 1.0, 0.0, 0.0 );
	gmVector3 t2 = cross( vh, t1 );
	double r = std::sqrt( u1 ), phi = 2.0 * M_PI * u2;
	double p1 = r * std::cos( phi ), p2 = r * std::sin( phi );
	double s = 0.5 * ( 1.0 + vh[2] );
	p2 = ( 1.0 - s ) * std::sqrt( std::max( 0.0, 1.0 - p1 * p1 ) ) + s * p2;
	gmVector3 nh = t1 * p1 + t2 * p2
		+ vh * std::sqrt( std::max( 0.0, 1.0 - p1 * p1 - p2 * p2 ) );
	gmVector3 ne( ax * nh[0], ay * nh[1], std::max( 1e-9, nh[2] ) );
	ne.normalize();
	return ne;
}

// solid-angle pdf of wi = reflect(wo, wm) under VNDF sampling:
//  G1(wo) D(wm) / ( 4 wo.z )
inline double pdfVNDF( const gmVector3& wo, const gmVector3& wi, double ax, double ay ){
	gmVector3 wm = wo + wi;
	double len = wm.length();
	if( len <= 1e-12 || wi[2] <= 0.0 ) return 0.0;
	wm = wm / len;
	return G1( wo, ax, ay ) * D( wm, ax, ay ) / ( 4.0 * wo[2] );
}

// the BRDF times cos(theta_i), the quantity every estimator needs
inline gmVector3 evalCos( const gmVector3& f0, const gmVector3& wo,
		const gmVector3& wi, double ax, double ay ){
	if( wi[2] <= 0.0 || wo[2] <= 0.0 ) return gmVector3();
	gmVector3 wm = wo + wi;
	double len = wm.length();
	if( len <= 1e-12 ) return gmVector3();
	wm = wm / len;
	double k = D( wm, ax, ay ) * G2( wo, wi, ax, ay ) / ( 4.0 * wo[2] );
	return schlick( f0, dot( wo, wm ) ) * k;
}

// evalCos without its Fresnel: D G2 / (4 cos_o), and wo.wm for another Fresnel
//  (the thin film of thin_film.h), so the caller multiplies by F(cosH)
inline double evalCosNoF( const gmVector3& wo, const gmVector3& wi, double ax, double ay, double& cosH ){
	cosH = 0.0;
	if( wi[2] <= 0.0 || wo[2] <= 0.0 ) return 0.0;
	gmVector3 wm = wo + wi;
	double len = wm.length();
	if( len <= 1e-12 ) return 0.0;
	wm = wm / len;
	cosH = dot( wo, wm );
	return D( wm, ax, ay ) * G2( wo, wi, ax, ay ) / ( 4.0 * wo[2] );
}

} // namespace ggx

// The metal part of a material. read() takes one keyword (already read into
// cmd) and its arguments; it returns false for words it does not know.
struct metal_params {
	bool on = false;
	gmVector3 f0;
	double ax = 0.09, ay = 0.09;		// alpha along tangent / bitangent
	bool hasTangent = false;
	gmVector3 tangent;
	bool hasBrushCenter = false;
	gmVector3 brushCenter;
	int samples = 8;

	// F0 at normal incidence. Hoffman, "Background: Physics and Math of
	// Shading", SIGGRAPH 2012 PBS course notes, Table 1 (from Real-Time
	// Rendering 3rd ed.), the sRGB column: mray shades in display values
	// with no gamma step, so the sRGB value is the colour that shows up.
	// (Linear column: Cu .95 .64 .54, Au 1 .71 .29, Ag .95 .93 .88,
	//  Al .91 .92 .92, Fe .56 .57 .58.)
	static bool preset( const std::string& name, gmVector3& out ){
		if( name == "copper" )   { out = gmVector3( 0.98, 0.82, 0.76 ); return true; }
		if( name == "gold" )     { out = gmVector3( 1.00, 0.86, 0.57 ); return true; }
		if( name == "silver" )   { out = gmVector3( 0.98, 0.97, 0.95 ); return true; }
		if( name == "aluminium" || name == "aluminum" )
		                         { out = gmVector3( 0.96, 0.96, 0.97 ); return true; }
		if( name == "iron" )     { out = gmVector3( 0.77, 0.78, 0.78 ); return true; }
		return false;
	}

	static double toAlpha( double roughness ){
		roughness = std::min( 1.0, std::max( 0.0, roughness ) );
		return std::max( 1e-3, roughness * roughness );
	}

	bool read( const std::string& cmd, std::istream& ins ){
		if( cmd == "metal" ){
			std::string word;
			ins >> word;
			if( !preset( word, f0 ) ){
				char* end = NULL;
				double r = std::strtod( word.c_str(), &end );
				double g = 0.0, b = 0.0;
				bool number = end != word.c_str();	// a misspelt name: don't eat the next words
				if( number ) ins >> g >> b;
				if( !number || ins.fail() ){
					std::cerr << "material: 'metal' needs copper|gold|silver|aluminium|iron"
						" or an F0 colour R G B; using copper" << std::endl;
					if( ins.fail() && !ins.eof() ) ins.clear();
					preset( "copper", f0 );
				}
				else
					f0 = gmVector3( r, g, b );
				f0.clamp( 0.0, 1.0 );
			}
			on = true;
		}
		else if( cmd == "roughness" ){
			double r = 0.3;
			ins >> r;
			ax = ay = toAlpha( r );
		}
		else if( cmd == "roughness_uv" ){
			double u = 0.3, v = 0.3;
			ins >> u >> v;
			ax = toAlpha( u );
			ay = toAlpha( v );
		}
		else if( cmd == "tangent" ){
			ins >> tangent;
			hasTangent = tangent.length() > 1e-9;
		}
		else if( cmd == "brush_center" ){
			ins >> brushCenter;
			hasBrushCenter = true;
		}
		else if( cmd == "metal_samples" ){
			ins >> samples;
			samples = std::max( 1, std::min( samples, 256 ) );
		}
		else
			return false;
		return true;
	}
};

// The metal's shading-frame tangent at p (unit normal n): along the brushing
// (roughness_u), around brush_center for spun circles, or any perpendicular.
inline gmVector3 metalTangent( const metal_params& m, const gmVector3& p, const gmVector3& n ){
	gmVector3 t;
	if( m.hasBrushCenter )
		t = cross( n, p - m.brushCenter );	// circles around the centre
	else if( m.hasTangent )
		t = m.tangent - n * dot( n, m.tangent );
	if( t.length() < 1e-9 )
		t = cross( std::fabs( n[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), n );
	t.normalize();
	return t;
}

#endif
