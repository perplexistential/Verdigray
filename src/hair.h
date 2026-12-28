// *************************************************************************
//    file: hair.h
// purpose: begin_hair ... end_hair: hair and fur as Embree round B-spline
//          curves (RTC_GEOMETRY_TYPE_ROUND_BSPLINE_CURVE), grown on a sphere,
//          a rectangle, or the surface listed just before the block. Shaded
//          in path mode by the Chiang 2016 hair BSDF (hair_bsdf.h); the
//          Whitted integrator draws the strands as plain Phong tubes in the
//          material's `color` (no hair model there).
//
//  The whole block is ONE prim to the scene's accelerator (brute, bvh or
//  embree all just call intersect()): inside, the strands are their own
//  Embree scene, queried in float. So hair needs Embree at build time;
//  without it the block is read and skipped with a warning.
//
//  Grown on (one of):
//    on_sphere CX CY CZ R        uniformly over a sphere
//    on_rect PX PY PZ  EX EY EZ  FX FY FZ
//                                over the parallelogram P + a E + b F;
//                                strands grow along E x F
//    on_previous                 over the faces of the poly / mesh (area
//                                weighted) or the sphere listed just before
//                                (other begin_hair blocks in between do not count)
//  Strands:
//    count N            strands (default 1000)
//    length L           root to tip, scene units (default 0.2)
//    length_jitter J    each strand's length times 1 +- J (default 0.2)
//    root_width W       diameter at the root (default 0.004)
//    tip_width W        diameter at the tip (default 0.0005)
//    direction X Y Z    grow this way instead of along the surface normal
//    spread S           tilt the start direction randomly by up to S
//                       (0..1, as a share of a right angle; default 0.1)
//    curl R             a helix of radius R around the strand (default 0)
//    curl_turns T       turns of the helix root to tip (default 2)
//    clump C            pull tips together into clumps, 0..1 (default 0)
//    clump_size K       about K strands to a clump (default 30)
//    gravity G          bend down (-Y) by about G radians over the strand
//    segments S         control points per strand (default 8)
//    seed N             random seed (default 1)
//    begin_material ... end_material   (hair_bsdf.h for its keywords)
//
//  Strands given one by one (mrt-194; groomed hair, brows, lashes, fuzz, fibres):
//    curves FILE        in place of on_* and the strand words above: every strand
//                       as its own points, each with a radius and, if the file has
//                       them, a colour (which then replaces the material's
//                       hair_color at that point; 0..1, as hair_color). The curve
//                       passes THROUGH the points: they are turned into the control
//                       points of the uniform cubic B-spline that interpolates them
//                       with zero curvature at both ends (the natural cubic spline;
//                       de Boor, "A Practical Guide to Splines", ch. IV), so the
//                       same round B-spline curves are traced as for grown strands.
//                       Radii and colours are the spline's control values at the
//                       points (so they vary smoothly; a strand of 2 points is a
//                       straight cone). File formats at the end of this comment.
//    motion_curves FILE repeatable: the same strands (same counts) at the next
//                       shutter key, as begin_mesh's motion_file (mesh.h): `curves`
//                       is the shape at the shutter's opening, K - 1 motion_curves
//                       the shapes at 1/(K-1) ... 1. Up to 128.
//  Strands that follow a mesh (mrt-194):
//    bind_previous      each strand is tied at its root to the triangle of the
//                       begin_mesh listed just before, and moves rigidly with it:
//                       with that mesh's shutter keys (motion_file, time_xform,
//                       motion_transform) the strands get the same keys and blur
//                       with it; with rest_file they also follow it from frame to
//                       frame. Works for `curves` (the root is tied to the nearest
//                       point of the mesh) and for strands grown with on_previous.
//    rest_file FILE.obj the same mesh (same `v` lines in the same order; only the
//                       positions differ) in the pose the strands were made in;
//                       implies bind_previous. Strands grown with on_previous are
//                       then grown on THIS shape, so a fuzz is the same fuzz in
//                       every frame. Without it the pose is the mesh's own at the
//                       shutter's opening. Read as written: use it with meshes
//                       that have no scale / rotate / translate / displace (as
//                       tools/blender/export_verdigray.py writes them).
//  The tie: a root at barycentric (b0 b1 b2) on a triangle has the frame
//    origin  b0 P0 + b1 P1 + b2 P2
//    normal  the area-weighted vertex normals, blended by b and normalised
//    x       P1 - P0 made orthogonal to the normal;  y = normal x X
//  taken once on the rest shape and once per shutter key on the mesh as it is;
//  every point of the strand keeps its coordinates in that frame. So a strand
//  turns and travels with its patch of skin and keeps its length and shape (no
//  dynamics: it does not swing or collide). This is the usual surface
//  attachment of groomed curves (e.g. Blender's Deform Curves on Surface node,
//  which also moves each curve rigidly by its root's surface frame).
//
//  Motion blur: with K keys the Embree curves have K time steps (Embree blends
//  the control points linearly between steps) and a ray meets them at its
//  sample's shutter time, as it meets a moving mesh (mesh.h).
//
//  Self-hits: Embree's round curves report the far wall of a tube too, so a
//  ray leaving a hair would hit the strand it left. The BSDF already
//  accounts for the light's whole passage through the fibre, so path.cc
//  marks the strand segment it scattered from (hairSkip), and that segment
//  and its two neighbours are ignored by the rays that leave it.
//
//  `curves` files. Text:
//      curves 1 [color]          the header; `color`: 7 numbers a point
//      strand N                  then N lines:
//      X Y Z RADIUS [R G B]
//  ('#' starts a comment line.) Binary, little endian (for millions of points;
//  numpy: header.tobytes() + counts.tobytes() + points.tobytes()):
//      "VCRV"  uint32 version (1)  uint32 strands  uint32 points
//      uint32 floats per point (4, or 7 with colours)
//      uint32 points of each strand
//      float32 points, as the text's lines
//  A strand needs at least 2 points (others are dropped); RADIUS in scene units.
// *************************************************************************

#ifndef HAIR_H
#define HAIR_H

#include <vector>
#include "surface.h"

class hairSurface : public surface_t{
	public:
		hairSurface();
		~hairSurface();
		const char* name(){ return "hair"; }
		const char* begin_tag(){ return "begin_hair"; }
		const char* end_tag(){ return "end_hair"; }

		// previous: the surface listed before this block (on_previous)
		void read( std::istream& ins, surface_t* previous );
		void read( std::istream& ins ){ read( ins, NULL ); }

		// hit: t, the round tube's normal (on an end's disc too: out from the middle line, as OptiX's), the tangent along the strand
		//  (setTangent), face index = the segment (prim) id, UV u = root (0)
		//  to tip (1)
		surface_t* intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time );
		gmVector3 getNormal( gmVector3 ){ return gmVector3( 0, 1, 0 ); }

		int numStrands( void ) const { return nStrands; }
		const double* boundsLo( void ) const { return lo; }
		const double* boundsHi( void ) const { return hi; }
		// shutter keys (numVertexKeys() > 1): the box of the strands at key k
		void keyBounds( int k, double* klo, double* khi ) const;
		// the colour a `curves` file gives at this hit (false: the file has none,
		//  the material's hair_color holds)
		bool colorAt( hit_t& hit, gmVector3& c ) const;
		// this point of the strand as seen along unit wo (its material's, with that colour if it has one)
		hairbsdf::At at( hit_t& hit, const gmVector3& wo );
		// a ray along unit d that struck a strand from outside: where it leaves it again (gpu/shared/strand.h leaves), t further
		//  on. False: not found there. out: as that point's hit, but its T counts from the crossing before
		bool leaves( hit_t& hit, const gmVector3& p, const gmVector3& d, double time, hit_t& out ) const;
		// the true face at a hit: the tube's normal, on an end's disc (material::hairTips; the hit's V is 1 there) along the strand
		static gmVector3 face( hit_t& hit );

		// the curves as built, read-only (mray --gpu copies them; gpu/gpu_host.cc):
		//  control points x y z radius (B-spline, phantom ends included), and per
		//  segment its first control point and its strand. NULL without Embree.
		//  curvePoints( k ): the control points at shutter key k (numVertexKeys() of
		//  them when the strands move, else key 0 only); curveColors: r g b per control
		//  point, empty without file colours
		const std::vector<float>* curvePoints( void ) const;
		const std::vector<float>* curvePoints( int k ) const;
		const std::vector<float>* curveColors( void ) const;
		const std::vector<unsigned>* curveSegments( void ) const;
		const std::vector<int>* curveSegmentStrands( void ) const;

	private:
		struct Impl;
		Impl* impl = NULL;
		int nStrands = 0;
		double lo[3], hi[3];
};

// The strand segment the path is scattering from (path.cc sets it after each
//  hit; NULL surface = none). Rays traced on this thread skip it.
namespace hairSkip {
	void set( const surface_t* s, int prim );
	inline void clear( void ){ set( NULL, -1 ); }
}

#endif
