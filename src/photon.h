// *****************************************************************************
//    file: photon.h
// purpose: The caustic photon map for `integrator path` (`caustic_photons N`):
//          photons stored where light lands on a diffuse surface after passing
//          through glass, liquid or a mirror (L S+ D paths), a kd-tree over
//          them, and the k-nearest-neighbour irradiance estimate with a cone
//          filter. The photons are traced in Scene::buildCausticMap (photon.cc).
//
// After Henrik Wann Jensen, "Global Illumination using Photon Maps" (EGWR 1996)
// and "Realistic Image Synthesis Using Photon Mapping" (A K Peters, 2001):
// ch. 5 (photon tracing, projection maps), ch. 6 (the balanced kd-tree and the
// nearest-neighbour search), ch. 7.2 (the radiance estimate and the cone filter,
// eq. 7.4 - 7.6). pbrt-v3 section 16.2 describes the same estimate.
// *****************************************************************************

#ifndef PHOTON_H
#define PHOTON_H

#include <vector>
#include <gm.h>
#include "material.h"

// A surface photons are aimed at and pass on through: glass or liquid, or a
// mirror (a Phong surface with mean reflectivity >= 0.5 and no gloss), and one
// the path tracer shades itself (not hatching, stippling, edges, tone shading or
// unshaded: Whitted takes those). Only chains of these count as caustic paths, on
// both sides: photons stop at any other specular surface, and tracePath adds the
// light it reaches through any other one as before.
inline bool isCausticCaster( material* m ){
	if( m->isMovingMesh() )
		return false;
	if( m->hasHatches() || m->hasStipple() || m->hasNprEdges() || m->hasToneShadingOn() )
		return false;
	if( !( m->isMetal() || m->hasShadingOn() ) )
		return false;
	if( m->isDielectric() && m->getRefractIndex() > 0.0 )
		return true;
	if( !m->isMetal() && m->isReflective() && m->getGloss() <= 0.0 ){
		gmVector3 R = m->getReflect();
		return ( R[0] + R[1] + R[2] ) / 3.0 >= 0.5;
	}
	return false;
}

// `caustics traced` (MNEE, path.cc and gpu/shared/mnee.h): the casters a
// manifold chain may pass through, on both sides as above. Glass or liquid whose
// normal is the geometry's (no thin film, thin-walled sheet, normal map or bump); a
// dispersive one is solved at one wavelength, a rough one (`blur`, the GGX
// dielectric; not the `gloss_cone on` jitter) about a sampled microfacet normal
// (mrt-108), or a caustic mirror with no bump. A thin-walled sheet is a mirror
// vertex with the sheet's reflectance (Scene::shellReflectance; mrt-108): its
// transmission is straight on, the shadow rays' (shadowThrough), so only its
// reflection makes a caustic. Light reached through any other specular surface is
// the BSDF path's, as before. glossCone: settings.glossCone.
inline bool reliefFree( material* m ){
	return !m->getNormalMap() && !( m->hasProcTexture() && m->getProcTexture()->getBump() != 0.0 );
}
inline bool mneeGlass( material* m, bool glossCone ){
	return isCausticCaster( m ) && m->isDielectric() && m->getRefractIndex() > 0.0
		&& !m->isThinWalled() && !m->hasThinFilm() && ( m->getBlur() <= 0.0 || !glossCone ) && reliefFree( m );
}
inline bool mneeMirror( material* m ){
	return isCausticCaster( m ) && ( !( m->isDielectric() && m->getRefractIndex() > 0.0 ) || m->isThinWalled() )
		&& reliefFree( m );
}
// mrt-108: a caster `caustics traced` has no manifold chain for yet. Its caustics
//  come from the photon map instead (Scene::causticFallback): photons are stored only
//  if their chain met such a caster, and the BSDF path drops only the light it reaches
//  through such a chain, so the map and the manifold chains share nothing. A
//  thin-walled sheet is not one: its transmission is straight on (the shadow rays let
//  it through, shadowThrough), and photons would refract through it as solid glass.
inline bool smsCaster( material* m, bool glossCone ){
	return mneeGlass( m, glossCone ) || mneeMirror( m );
}
inline bool photonFallbackCaster( material* m, bool glossCone ){
	return isCausticCaster( m ) && !smsCaster( m, glossCone ) && !m->isThinWalled();
}

struct Photon {
	float pos[3];		// where it landed
	float power[3];		// flux it carries (mray's light units: see photon.cc)
	float dir[3];		// the direction it travelled in (unit)
	int   axis;			// kd-tree split axis at this node
};

class CausticMap{
	public:
		// k: photons per estimate; rMax: the largest search radius
		CausticMap( int k, double rMax ) : k( k ), rMax( rMax ) {}

		std::vector<Photon> photons;

		// balance the photons into a kd-tree (median splits, in place)
		void build( void );

		// irradiance at p on a surface whose normal ns faces the viewer: the k
		//  nearest photons within rMax that arrived on ns's side, cone filtered
		//  (Jensen 2001, eq. 7.6, filter constant 1). Multiply by albedo / pi.
		gmVector3 irradiance( const gmVector3& p, const gmVector3& ns, const gmVector3& face ) const;		// face: the true one, on ns's side of things (ns where it is the same)

		int k;
		double rMax;

	private:
		void buildRange( int lo, int hi );
		void knn( int lo, int hi, const float q[3], struct KnnHeap& heap ) const;
};

#endif
