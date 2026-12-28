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

/////////// mrt-97: the Phong highlight as a GGX lobe (traced audit #3) ///////////
//
// A Phong material's `specular ks` / `phong n` highlight is, by default, an
// isotropic GGX lobe of a dielectric interface (F0 0.04, IOR 1.5: a varnish or
// plastic skin) on top of the diffuse, sampled and lit like any other lobe
// (`shading phong` keeps the 2007 direct-light highlight). Its width: the
// Blinn-Phong exponent n_b and a microfacet alpha agree when alpha = sqrt(2 /
// (n_b + 2)) (Walter et al. 2007, section 5.2, the Phong <-> Beckmann
// equivalence, which holds as well for GGX near the peak), and a reflection-
// vector Phong exponent n is a half-vector one of about 4n (the angle to the
// mirror direction is twice the half-vector's: cos(2t)^n ~ cos(t)^4n; Fisher &
// Woo, Graphics Gems IV, 1994): alpha = sqrt(2 / (4n + 2)) = 1 / sqrt(2n + 1).
// The diffuse underneath is coupled to it as Kelemen & Szirmay-Kalos 2001
// ("A Microfacet Based Coupled Specular-Matte BRDF Model with Importance
// Sampling", Eurographics short papers), eq. 9: fd = kd/pi (1 - ks E(wo))
// (1 - ks E(wi)) / (1 - ks Eavg), E the lobe's directional albedo and Eavg =
// 2 int E(mu) mu dmu, so a white diffuse plus the lobe reflects all the light.
enum { SPEC_E_N = 32 };
inline double phongAlpha( int n ){
	return std::min( 1.0, std::max( 1e-3, 1.0 / std::sqrt( 2.0 * std::max( 0, n ) + 1.0 ) ) );
}
// E(mu) at mu = (k + 1/2) / SPEC_E_N of GGX with Schlick F0 f0 (no ks), by the
//  visible normals on a stratified 64 x 64 grid (the weight F G2/G1 averages to
//  E), and Eavg; deterministic
inline void tabulateAlbedo( double f0, double alpha, double* E, double& Eavg ){
	const int NS = 64;
	Eavg = 0.0;
	for( int k = 0; k < SPEC_E_N; k++ ){
		const double mu = ( k + 0.5 ) / SPEC_E_N;
		const gmVector3 wo( std::sqrt( 1.0 - mu * mu ), 0.0, mu );
		double sum = 0.0;
		for( int i = 0; i < NS; i++ )
			for( int j = 0; j < NS; j++ ){
				const gmVector3 wm = sampleVNDF( wo, alpha, alpha, ( i + 0.5 ) / NS, ( j + 0.5 ) / NS );
				const double c = dot( wo, wm );
				const gmVector3 wi = wm * ( 2.0 * c ) - wo;
				if( wi[2] <= 0.0 ) continue;
				const double m = std::pow( std::max( 0.0, 1.0 - c ), 5.0 );
				sum += ( f0 + ( 1.0 - f0 ) * m ) * G2( wo, wi, alpha, alpha ) / G1( wo, alpha, alpha );
			}
		E[k] = std::min( 1.0, sum / ( NS * NS ) );
		Eavg += 2.0 * E[k] * mu / SPEC_E_N;
	}
}
// E at cos mu, linear between the table's points
inline double albedoAt( const double* E, double mu ){
	double x = std::min( 1.0, std::max( 0.0, mu ) ) * SPEC_E_N - 0.5;
	int i = std::max( 0, std::min( SPEC_E_N - 2, (int)std::floor( x ) ) );
	double t = std::min( 1.0, std::max( 0.0, x - i ) );
	return E[i] * ( 1.0 - t ) + E[i + 1] * t;
}

/////////// mrt-95: `gloss` and `blur` as rough microfacet surfaces ///////////
//
// The 2007 knobs `gloss` (a Phong mirror's reflection) and `blur` (a dielectric's
// refraction) once jittered the mirror / refracted ray in a square cone
// (`gloss_cone on` still does). By default they are now an isotropic GGX surface:
// a visible normal wm is sampled about the normal facing the incoming ray (Heitz
// 2018), the ray reflects or refracts about wm, and its weight is G2/G1 (Walter et
// al. 2007, "Microfacet Models for Refraction through Rough Surfaces"; pbrt-v4
// section 9.6.4 and DielectricBxDF's rough branch, section 9.7; Mitsuba 3
// roughdielectric). Glass picks reflection or refraction by the Fresnel at wm, so
// that factor is the choice and the weight stays G2/G1. No 1/eta^2 radiance
// scaling: smooth glass has none here either.
//
// The knob -> alpha maps keep a scene's look: alpha is chosen so the median
// deflection of the ray matches the cone's. The cone offsets the ray by g (x - 1/2,
// y - 1/2), (x, y) uniform in the quarter disc, whose median length is 0.365 g, a
// deflection of atan(0.365 g). A GGX mirror deflects by twice the microfacet's
// tilt, whose median tangent under the visible normals at normal incidence is
// alpha: so alpha = tan(atan(0.365 g) / 2). Refraction into glass of index n at
// normal incidence bends the tilt theta_m by (1 - 1/n) theta_m (small angles), so
// blur's alpha = tan(atan(0.365 b) / (1 - 1/n)).

// Under SMOOTH a surface is perfectly smooth, as in pbrt-v4 (util/scattering.h EffectivelySmooth, there 1e-3), and
//  material::read says so once for everyone: gloss or blur is then 0. In floats the lobe holds down to there: against
//  doubles, on the card at alpha 1e-4, reflection and density are off by 0.001% on average and 1.6% rms, which grows
//  as 1 / alpha, both by the same factor; the mask term is exact.
const double SMOOTH = 1e-4;

inline double glossAlpha( double g ){
	return std::min( 1.0, std::tan( 0.5 * std::atan( 0.365 * g ) ) );
}
inline double blurAlpha( double b, double ior ){
	const double k = 1.0 - 1.0 / std::max( ior, 1.0001 );
	const double th = std::atan( 0.365 * b ) / k;
	if( th >= 1.0 ) return 1.0;		// atan(alpha) past ~57 degrees: as rough as it goes
	return std::min( 1.0, std::tan( th ) );
}

// the local frame about nf: x, y any orthonormal pair (isotropic), z = nf
struct RoughFrame {
	gmVector3 x, y, z;
	explicit RoughFrame( const gmVector3& nf ) : z( nf ){
		gmVector3 ref = std::fabs( nf[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 );
		x = cross( ref, nf );
		x.normalize();
		y = cross( nf, x );
	}
	gmVector3 toLocal( const gmVector3& v ) const { return gmVector3( dot( v, x ), dot( v, y ), dot( v, z ) ); }
	gmVector3 toWorld( const gmVector3& v ) const { return x * v[0] + y * v[1] + z * v[2]; }
};

// a visible microfacet normal (world) for the incoming unit direction d at the unit
//  normal nf that faces it (dot(d, nf) < 0); u1, u2 in [0,1)
inline gmVector3 sampleRoughNormal( const gmVector3& d, const gmVector3& nf, double alpha,
		double u1, double u2 ){
	const RoughFrame fr( nf );
	gmVector3 wo = fr.toLocal( -d );
	wo[2] = std::max( wo[2], 1e-6 );		// grazing past a shading normal: just above
	wo.normalize();
	return fr.toWorld( sampleVNDF( wo, alpha, alpha, u1, u2 ) );
}

// the ray's weight G2(wo, wi) / G1(wo) about nf (wi on either side: reflected or
//  refracted); 0 if wi is on the wrong side (`transmitted` says which is right)
inline double roughWeight( const gmVector3& d, const gmVector3& wi, const gmVector3& nf,
		double alpha, bool transmitted ){
	const RoughFrame fr( nf );
	gmVector3 wo = fr.toLocal( -d );
	wo[2] = std::max( wo[2], 1e-6 );
	wo.normalize();
	gmVector3 w = fr.toLocal( wi );
	const double len = w.length();
	if( len <= 0.0 ) return 0.0;
	w = w / len;
	if( transmitted ? w[2] >= 0.0 : w[2] <= 0.0 ) return 0.0;
	return G2( wo, w, alpha, alpha ) / G1( wo, alpha, alpha );
}

// mrt-207: where a path goes on from rough glass, either way: ( the camera's density toward the light over its cosine ) over ( a
//  lamp path's toward the camera over its own ), but for the index's square. Normals, half vector and Fresnel's pick are the same
//  both ways, only the masking differs. eye, light: from the surface, on either side of nf
inline double roughWay( const gmVector3& eye, const gmVector3& light, const gmVector3& nf, double alpha ){
	const RoughFrame fr( nf );
	auto seen = [&]( gmVector3 w ){ w = fr.toLocal( w );  w.normalize();  return G1( w, alpha, alpha ); };
	return seen( eye ) / seen( light );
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
