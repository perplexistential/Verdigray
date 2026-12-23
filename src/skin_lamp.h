// skin_lamp.h (mrt-194; part 6 of the light method's build order): skin in the lamp paths.
//
// Skin (skin.h) is a mixture, as a grape with a mirror share is: two highlight lobes and the
// fuzz over a diffuse part or a subsurface walk. Each lobe joins and merges as the plain
// highlight does (mrt-169: the whole f, the camera's bounce density in the weight), the walk
// under it takes lamp paths as wax does (mrt-173). Georgiev, "Implementing Vertex Connection
// and Merging" (2012), 5.4, as quoted in topics/verdigray-light-method-build: a mixture's vertex
// "is still stored and used for connection and merging", the component's chance in the weights.
//
// A weight must be ONE function of the path for every maker of it (gpu/shared/lamp.h), so the
// numbers the weights hold are made here, once, for path.cc (the camera's side) and
// lamp_paths.cc (the lamp's side):
//   the camera's bounce at a skin point seen from wo has the density, over cos / pi,
//     ( 1 - pS ) + pS ( pSh + ( 1 - pSh ) pi D(wi) / cos )
//   (path.cc pdfB: pS the pick of lobes and fuzz against the diffuse, pSh the fuzz's pick
//   within it, drawn by the cosine; D the two lobes' mixed density of visible normals). That is
//   lamp::glossySeen with the pick  pS ( 1 - pSh )  and D: Picks::lobe below. The walk under
//   the highlight is picked with ( 1 - pS ) x its strength: Picks::all in lamp::walkSeen.
//   Both picks are taken from the material's OWN colour, not its texture's, as specPick's are:
//   the texture's filter differs between the two sides.
//
// What is NOT here (material.h cameraOnly): a highlight that the maps change over the surface
// (roughness_map, specular_map, bump_roughness). Its lobes depend on the footprint of the
// camera's pixel, which a lamp path does not have at a vertex further along; those surfaces
// stay the camera's alone. A surface that moves in the shutter takes no lamp path either
// (lampFace), skin or not. The card's lamp paths do not know skin yet (cameraOnlyCard).

#ifndef SKIN_LAMP_H
#define SKIN_LAMP_H

#include "material.h"
#include "principled.h"
#include "gpu/shared/lamp.h"

namespace skin {

inline double mean3_( const gmVector3& c ){ return ( c[0] + c[1] + c[2] ) / 3.0; }
inline gmVector3 less_( const gmVector3& R ){ return gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ); }
inline gmVector3 mul_( const gmVector3& a, const gmVector3& b ){ return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] ); }

// the highlight's lobes at a point of m (m->hasLobes()): skin's two, or one. mapRough, bumpVar:
//  what the maps say there (hit.h; -1 and 0: no maps)
inline void lobesAt( material* m, double mapRough, double bumpVar, Lobes& lobes ){
	const skin_params* sk = m->isSkin() ? m->getSkin() : nullptr;
	double a1 = mapRough >= 0.0 ? metal_params::toAlpha( mapRough ) : m->getSpecAlpha();
	double a2 = sk ? a1 * sk->a2 / sk->a1 : a1;
	if( bumpVar > 0.0 ){ a1 = widened( a1, bumpVar );  a2 = widened( a2, bumpVar ); }
	lobes.init( m->getLobeTable(), m->lobeF0(), a1, a2, sk ? sk->w1 : 1.0 );
}

// the fuzz's colour over an albedo: white to the albedo's hue (Burley 2012, as principled.h)
inline gmVector3 fuzzColour( const gmVector3& al, double tint ){
	const double lum = 0.3 * al[0] + 0.6 * al[1] + 0.1 * al[2];
	const gmVector3 hue = lum > 0.0 ? al / lum : gmVector3( 1, 1, 1 );
	gmVector3 c = gmVector3( 1, 1, 1 ) * ( 1.0 - tint ) + hue * tint;
	for( int k = 0; k < 3; k++ ) c[k] = std::max( 0.0, c[k] );
	return c;
}
// the fuzz's albedo at cosine mu over albedo al (path.cc shEs; 0: this material has no fuzz)
inline double fuzzAlbedo( material* m, const gmVector3& al, double mu, gmVector3* colour = nullptr ){
	const layer_params* L = m->getLayers();
	if( !m->isSkin() || !( L->sheen > 0.0 ) ) return 0.0;
	const gmVector3 c = fuzzColour( al, L->sheenTint );
	if( colour ) *colour = c;
	return L->sheen * std::min( 1.0, std::max( c[0], std::max( c[1], c[2] ) ) ) * L->sheenAlbedo( mu );
}

// path.cc's picks at a point seen at cosine mu, from the colours given. all: of the lobes and
//  the fuzz together, against the diffuse (path.cc pS); lobe: of a lobe's own direction,
//  all x ( 1 - the fuzz's pick ) (pS ( 1 - pSh )). kS: the highlight's strength x ( 1 - R ),
//  its mean; kd: the diffuse's albedo x ( 1 - R ), its mean; shEs: fuzzAlbedo
struct Picks { double all = 0.0, lobe = 0.0; };
inline Picks picks( const Lobes& lobes, double kS, double ksG, double kd, double shEs, double mu ){
	const double E = lobes.E( mu ), shK = 1.0 - shEs;
	const double wF = shEs, wS = shK * kS * E, wD = shK * kd * ( 1.0 - ksG * E );
	Picks p;
	p.all = wD <= 0.0 ? 1.0 : std::min( 0.85, std::max( 0.15, ( wS + wF ) / ( wS + wF + wD ) ) );
	const double pSh = wF > 0.0 ? std::min( 0.9, std::max( 0.1, wF / ( wF + wS ) ) ) : 0.0;
	p.lobe = p.all * ( 1.0 - pSh );
	return p;
}
// the same for the material's own colour `base` (linear), no maps: what every weight takes
inline Picks lampPicks( material* m, const Lobes& lobes, const gmVector3& R, const gmVector3& base, double mu ){
	const double ksG = std::min( 1.0, m->getSpecularStrength() );
	return picks( lobes, mean3_( less_( R ) ) * ksG, ksG, mean3_( mul_( base, less_( R ) ) ), fuzzAlbedo( m, base, mu ), mu );
}

// lamp_paths.cc glossyF for a material with lobes: its f cos toward wi, seen from wo (unit
//  vectors; ns the shading normal on their side), as tracePath's evalF has it (`gen`): the
//  fuzz + ( 1 - Es(wo) ) ( the coupled diffuse, a walk's share left out, + the lobes ).
//  kd: the albedo as the camera sees it x ( 1 - R ); base: the material's own colour.
//  dens: lamp::glossySeen's factor over Pc
inline gmVector3 lampF( material* m, const gmVector3& kd, const gmVector3& R, const gmVector3& base, const gmVector3& ns,
		const gmVector3& wo, const gmVector3& wi, double& dens ){
	dens = 0.0;
	const double ci = dot( ns, wi );
	if( !( ci > 0.0 ) ) return gmVector3();
	Lobes lobes;
	lobesAt( m, -1.0, 0.0, lobes );
	const double ksG = std::min( 1.0, m->getSpecularStrength() );
	const gmVector3 kS = less_( R ) * ksG;
	gmVector3 tX = cross( fabs( ns[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), ns );
	tX.normalize();
	const gmVector3 tY = cross( ns, tX );
	gmVector3 woL( dot( wo, tX ), dot( wo, tY ), dot( wo, ns ) );
	if( woL[2] < 1e-4 ){ woL[2] = 1e-4;  woL.normalize(); }
	const gmVector3 wiL( dot( wi, tX ), dot( wi, tY ), ci );
	const double Eo = ksG * lobes.E( woL[2] );
	const double coupling = ( 1.0 - Eo ) * ( 1.0 - ksG * lobes.E( ci ) ) / ( 1.0 - ksG * lobes.Eavg() );
	const double dShare = 1.0 - ( m->hasSubsurface() ? m->getSubsurfaceStrength() : 0.0 );
	gmVector3 f = kd * ( dShare * ci / M_PI * coupling ) + mul_( kS, lobes.evalCos( woL, wiL ) );
	gmVector3 cF;
	const double shEs = fuzzAlbedo( m, kd, woL[2], &cF );		// (kd: skin has no mirror share, R is 0)
	const layer_params* L = m->getLayers();
	if( m->isSkin() && L->sheen > 0.0 )
		f = f * ( 1.0 - shEs ) + cF * ( L->sheen * principled::sheenCos( woL, wiL, L->sheenAlpha ) );
	dens = mrt::lamp::glossySeen( 1.0, lampPicks( m, lobes, R, base, woL[2] ).lobe, ci, lobes.pdf( woL, wiL ) );
	return f;
}

// lamp_paths.cc lampCoat for a material with lobes: what the walk under the highlight loses
//  where the camera's path goes in at cosine mu, 1 - ( 1 - ks E ) ( 1 - Es ), as tracePath's
//  ( 1 - Eo ) shK. pAll: the camera's pick there of all that is not the diffuse or the walk.
//  (The fuzz over `base`: a walk shared with the lamp paths has no texture, lampWax)
//  fuzz false: the lobes alone, ks E. For a lamp path's own picks where the LIGHT comes in at mu:
//  the fuzz's ( 1 - Es ) belongs to the camera's side alone and is no factor of what the path
//  carries on from there; with it a full fuzz at a grazing light made the walk's pick 0, and the
//  walk's light there was lost (the review of 516c239)
inline double lampOver( material* m, const gmVector3& R, const gmVector3& base, double mu, double& pAll, bool fuzz = true ){
	Lobes lobes;
	lobesAt( m, -1.0, 0.0, lobes );
	const double ksG = std::min( 1.0, m->getSpecularStrength() );
	pAll = lampPicks( m, lobes, R, base, mu ).all;
	return 1.0 - ( 1.0 - ksG * lobes.E( mu ) ) * ( 1.0 - ( fuzz ? fuzzAlbedo( m, base, mu ) : 0.0 ) );
}

} // namespace skin

#endif // SKIN_LAMP_H
