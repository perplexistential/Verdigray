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
//  Self-hits: Embree's round curves report the far wall of a tube too, so a
//  ray leaving a hair would hit the strand it left. The BSDF already
//  accounts for the light's whole passage through the fibre, so path.cc
//  marks the strand segment it scattered from (hairSkip), and that segment
//  and its two neighbours are ignored by the rays that leave it.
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

		// hit: t, the round tube's normal, the tangent along the strand
		//  (setTangent), face index = the segment (prim) id, UV u = root (0)
		//  to tip (1)
		surface_t* intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time );
		gmVector3 getNormal( gmVector3 ){ return gmVector3( 0, 1, 0 ); }

		int numStrands( void ) const { return nStrands; }
		const double* boundsLo( void ) const { return lo; }
		const double* boundsHi( void ) const { return hi; }

		// the curves as built, read-only (mray --gpu copies them; gpu/gpu_host.cc):
		//  control points x y z radius (B-spline, phantom ends included), and per
		//  segment its first control point and its strand. NULL without Embree.
		const std::vector<float>* curvePoints( void ) const;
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
