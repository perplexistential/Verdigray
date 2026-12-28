// *************************************************************************
//    file: texfilter.h
// purpose: texture filtering: the footprint a pixel covers at a hit, from ray
//          differentials, so image textures (image_texture::filter), solid
//          textures (procedural_texture's *Filtered) and normal maps / bump are
//          filtered over it instead of point sampled. mray --gpu does the same
//          (gpu/shared/texture.h).
//
//   texture_filter on|off     scene or frame setting (default on);
//   --texture-filter on|off   the command line (wins). Off is the renderer as it
//                             was before: every lookup a point sample, byte for byte.
//
// The method is pbrt-v4's (Pharr, Jakob & Humphreys, "Physically Based
// Rendering", 4th ed., ch. 10; github.com/mmp/pbrt-v4):
//  - Camera rays carry the rays max(1/8, 1/n) pixel over in x and y (n x n
//    samples per pixel: pbrt's 1/sqrt(spp)). The thin lens keeps the lens point
//    and aims them at the neighbouring pixels' focus-plane points (mray.cc).
//  - At a hit, the two offset rays meet the tangent plane at p + dp/dx and
//    p + dp/dy (SurfaceInteraction::ComputeDifferentials). On a triangle, UV is
//    affine, so du/dx = grad(u) . dp/dx (what pbrt's least squares gives there).
//  - Perfect mirror and glass bounces carry the differentials (Igehy, "Tracing
//    Ray Differentials", SIGGRAPH 1999; pbrt-v4 SurfaceInteraction::SpawnRay),
//    with the normal's change dn/dx: exact on spheres, from the corner normals
//    on smooth meshes, 0 on flat faces. Here the offset ray's new direction is
//    found by running the bounce's own reflect / refract on the offset ray with
//    the normal n + dn/dx (Igehy to first order; an offset ray that is totally
//    internally reflected drops them). Any other bounce drops them, and the
//    lookups after it are point samples, as before (pbrt-v4 guesses a footprint
//    from the camera there instead; not done, so indirect light looks the same).
// *************************************************************************

#ifndef TEXFILTER_H
#define TEXFILTER_H

#include <algorithm>
#include <cmath>
#include <gmVec3.h>
#include "ray.h"
#include "hit.h"

namespace texfilter {

// texture_filter on (the default) / off; set once per frame by mray.cc
extern bool enabled;

struct Footprint {
	bool valid = false;
	gmVector3 dpdx, dpdy;		// world-space change of the hit point per (scaled) pixel
};

// the plane the offset rays are intersected with: the triangle's face, the
//  sphere's tangent plane, else the hit's normal
gmVector3 planeNormal( hit_t& hit, const gmVector3& p );

// where the offset rays of d meet the plane through p with normal n
Footprint footprint( const RayDiff& d, const gmVector3& p, const gmVector3& n );
inline Footprint footprint( const RayDiff& d, hit_t& hit, const gmVector3& p ){
	if( !enabled || !d.valid ) return Footprint();
	return footprint( d, p, planeNormal( hit, p ) );
}

// du/dx, dv/dx, du/dy, dv/dy of the hit triangle's UVs (before uv_scale); false
//  if the hit has no triangle with UVs
bool uvDerivs( hit_t& hit, const Footprint& fp, double& dudx, double& dvdx, double& dudy, double& dvdy );

// the change of the normal the hit reports (before relief), per pixel: a sphere's
//  (p - c) / r, a smooth triangle's interpolated corner normals; 0 if flat
void normalDerivs( hit_t& hit, const gmVector3& p, const Footprint& fp, gmVector3& dndx, gmVector3& dndy );

// The differentials of a mirror / glass bounce at p (footprint fp) whose normal
//  is N (its change dNdx, dNdy, oriented as N): newDir( d, n, out ) is the
//  bounce's own direction rule for an incoming unit direction d and unit normal n,
//  false if there is no such direction (total internal reflection).
template<class NewDir>
RayDiff transfer( const RayDiff& in, const gmVector3& p, const Footprint& fp, const gmVector3& N,
		const gmVector3& dNdx, const gmVector3& dNdy, NewDir newDir ){
	RayDiff out;
	if( !in.valid || !fp.valid ) return out;
	auto one = [&]( const gmVector3& dIn, const gmVector3& dN, gmVector3& dOut ) -> bool {
		gmVector3 d = dIn, n = N + dN;
		const double dl = d.length(), nl = n.length();
		if( !( dl > 0 ) || !( nl > 0 ) ) return false;
		d = d / dl;  n = n / nl;
		return newDir( d, n, dOut );
	};
	if( !one( in.dx, dNdx, out.dx ) || !one( in.dy, dNdy, out.dy ) ) return RayDiff();
	out.ox = p + fp.dpdx;
	out.oy = p + fp.dpdy;
	// pbrt-v4: squash troublesome differentials
	if( out.dx.lengthSquared() > 1e16 || out.dy.lengthSquared() > 1e16
			|| out.ox.lengthSquared() > 1e16 || out.oy.lengthSquared() > 1e16 )
		return RayDiff();
	out.valid = true;
	return out;
}

// the same, all of it from the ray's differentials `in` at the hit; dN oriented as N by sgn
template<class NewDir>
RayDiff bounced( const RayDiff& in, hit_t& hit, const gmVector3& p, const gmVector3& N, double sgn, NewDir newDir ){
	if( !in.valid ) return RayDiff();
	const Footprint fp = footprint( in, hit, p );
	gmVector3 dndx, dndy;
	normalDerivs( hit, p, fp, dndx, dndy );
	return transfer( in, p, fp, N, dndx * sgn, dndy * sgn, newDir );
}
// ... whose rules are these: off a mirror share, off glass, into or out of glass (eta: the index before over the one after)
struct OffMirror { bool operator()( const gmVector3& d, const gmVector3& n, gmVector3& out ) const { out = d - n * ( 2.0 * dot( d, n ) );  return true; } };
struct OffGlass { bool operator()( const gmVector3& d, const gmVector3& n, gmVector3& out ) const { out = d + n * ( 2.0 * std::min( 1.0, -dot( d, n ) ) );  return true; } };
struct IntoGlass {
	double eta;
	bool operator()( const gmVector3& d, const gmVector3& n, gmVector3& out ) const {
		const double ci = std::min( 1.0, -dot( d, n ) );
		const double s2 = eta * eta * std::max( 0.0, 1.0 - ci * ci );
		if( s2 >= 1.0 ) return false;
		out = d * eta + n * ( eta * ci - sqrt( 1.0 - s2 ) );
		return true;
	}
};

// the object-space footprint (objectPoint(p + dp) - objectPoint(p)) of a solid texture
template<class ToObject>
void objectFootprint( const Footprint& fp, const gmVector3& p, ToObject toObject, gmVector3& ox, gmVector3& oy ){
	const gmVector3 o = toObject( p );
	ox = toObject( p + fp.dpdx ) - o;
	oy = toObject( p + fp.dpdy ) - o;
}

} // namespace texfilter

#endif
