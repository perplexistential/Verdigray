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
// numbers the weights hold are made once, in gpu/shared/surface.h (LOBES), for path.cc (the
// camera's side) and lamp_paths.cc (the lamp's side):
//   the camera's bounce at a skin point seen from wo has the density, over cos / pi,
//     ( 1 - pS ) + pS ( pSh + ( 1 - pSh ) pi D(wi) / cos )
//   (Surface::pdf: pS the pick of lobes and fuzz against the diffuse, pSh the fuzz's pick
//   within it, drawn by the cosine; D the two lobes' mixed density of visible normals). That is
//   lamp::glossySeen with the pick  pS ( 1 - pSh )  and D: Surface::pOwn. The walk under
//   the highlight is picked with ( 1 - pS ) x its strength: Surface::pOwnAll in lamp::walkSeen.
//   Both picks are taken from the material's OWN colour, not its texture's:
//   the texture's filter differs between the two sides.
//   For a lamp path's own picks, where the LIGHT comes in, the fuzz is left out: its ( 1 - Es ) belongs to
//   the camera's side alone and is no factor of what the path carries on from there; with it a full fuzz at a
//   grazing light would make the walk's pick 0, and the walk's light there would be lost
//
// A highlight that the maps change over the surface (roughness_map, specular_map, bump_roughness) depends on the
// footprint of the camera's pixel. A lamp path reads them so where it is joined to the camera, and with no footprint
// at a vertex further along, as a camera path has none there either (lamp_paths.cc lookAt, mrt-207; on the card
// programs.cu lampLookIn and __raygen__lamps). Skin that moves in the shutter takes lamp paths as skin at rest does,
// where it is at the path's time (lampFace). The card's lamp paths do the same (gpu/shared/surface.h, both).

#ifndef SKIN_LAMP_H
#define SKIN_LAMP_H

#include "material.h"
#include "principled.h"

namespace skin {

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
} // namespace skin

#endif // SKIN_LAMP_H
