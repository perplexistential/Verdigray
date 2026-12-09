// *************************************************************************
//    file: displace.h
// purpose: relief made geometry (mrt-98). A surface whose material has a
//          procedural texture with `bump` (procedural_texture.h) is replaced at
//          load by a displaced copy: triangles finer than its pattern, each
//          vertex moved along the surface normal by the height field the bump
//          only faked. Silhouettes, shadows and inter-reflection then show the
//          relief. The copy is a plain polygon of triangles, so the CPU
//          accelerators (accel.h) and mray --gpu (gpu/gpu_host.cc) both just see
//          triangles: one code path for both.
//
// Height: H(p) = displace_scale x (bump / scale) x (value(p) - 0.5), p in the
//  object's own frame. bumpNormal tilts n by bump x grad(value) / scale, which
//  is grad H, so the displaced surface has the normals the bump drew.
//
// Dicing (REYES "dice then displace", Cook, Carpenter & Catmull 1987, "The Reyes
//  image rendering architecture"; as Blender Cycles' true displacement, done once
//  at load): every edge longer than the target L is split at its midpoint, the
//  midpoint shared by both triangles, until none is; a triangle with 1, 2 or 3
//  split edges becomes 2, 3 or 4. Edges are split, not triangles, so the
//  refinement never leaves a T-junction (no cracks). L is the pattern's finest
//  feature / 4 (procedural_texture::reliefEdge, or `displace_edge`), widened so a
//  surface stays near a million triangles (a sphere diced 8 times: 1.3M, ~0.9 GB
//  with the accelerator). Not done: per-frame or screen-space
//  (adaptive) dicing, and direct ray-displacement intersection (Smits, Shirley &
//  Stark 2000, "Direct ray tracing of displacement mapped triangles").
//
// The direction each point moves (it must be the same for every triangle at that
//  point, or the surface tears):
//  - a sphere: diced from an icosahedron, new points put back on the sphere, moved
//    along the radius (all bumped surfaces in scenes/ are spheres: that is why
//    they are diced, not left bump-only);
//  - a smooth mesh (corner normals): the area-weighted normal of the file vertex,
//    blended along split edges;
//  - flat faces (begin_poly, smooth 0 meshes): inside a face its normal; on an
//    edge or corner shared with other faces, the mean of those faces' normals
//    (each point keeps the set of original faces it lies on), so a box's edges
//    stay shut.
// Shading normals are then the area-weighted normals of the displaced triangles
//  (per original face for flat faces, so a box keeps its hard edges).
//
// Kept bump-only (with a warning): moving surfaces (time_xform, motion_*), 2007
//  texture maps (`texture`), UV maps (texture_map / normal_map: the copy has no
//  UVs), 2007 edge lines, and faces that are not planar and convex. normal_map
//  holds normals, not heights, so it is never displaced. `relief bump` (a frame
//  or scene setting) keeps every bump as the 2007 shading-only tilt.
//
// The colour pattern is evaluated where the displaced surface is hit, so it
//  shifts by up to the relief's height from where the bump-only surface showed it.
// *************************************************************************

#ifndef DISPLACE_H
#define DISPLACE_H

#include <string>
#include <vector>
#include "surfaces.h"

class displacedSurface : public polygon{
	public:
		// the displaced copy of s (sphere, polygon or mesh), or NULL with the reason
		//  in why (s then keeps its bump). maxTris: the triangle budget.
		static displacedSurface* make( surface_t* s, std::string& why, size_t maxTris = 1000000 );

		// relief check (mray --relief-check): for a source that was flat (all its
		//  faces in one plane), the base triangles and the plane's normal
		bool isFlatSource( void ) const { return flatSource; }
		const std::vector<gmVector3>& baseTriangles( void ) const { return baseTris; }
		gmVector3 baseNormal( void ) const { return baseN; }
		// H at a base (undisplaced) world point
		//  (the source's pattern: the copy's own bump is cleared)
		double heightAt( const gmVector3& p ){ return relief.reliefHeight( objectPoint( p, 0.0 ) ); }
		double amplitude( void ) const { return relief.reliefAmplitude(); }
		double edgeLength( void ) const { return edge; }

	private:
		std::vector<gmVector3> cornerNormals;	// 3 per face; the planes point into it
		std::vector<gmVector3> baseTris;		// flat sources only (above)
		gmVector3 baseN;
		procedural_texture relief;				// the source's pattern, bump and all
		bool flatSource = false;
		double edge = 0;
};

#endif
