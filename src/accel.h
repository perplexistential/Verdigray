// *************************************************************************
//    file: accel.h
// purpose: One ray-query interface over the scene's spheres and polygons,
//          with three backends behind it:
//            brute  - the original loop over every object (for comparison)
//            bvh    - our own SAH bounding volume hierarchy (accel_bvh.cc)
//            embree - Intel Embree 4 (accel_embree.cc; optional at build time)
//
// The bvh and embree backends must give the same answer as the brute loop,
// which tests the objects in scene-file order, shrinking t1 at each hit:
//  - closest(): the nearest hit in [t0, t1]. hit gets t, normal and, for
//    polygons, the face index (texture mapping reads it); ray.get_p() is left
//    at the hit point (shading reads it). Returns the surface hit, or NULL.
//  - Ties (exactly equal t, e.g. duplicated faces): a face only replaces a
//    hit if strictly nearer, a sphere also at equal t. So the winner is the
//    last sphere in file order if a sphere is among them, else the first face
//    in (object, face) order. See tieBreakWins().
//    But a face of clear glass (or of a thin-walled sheet) gives way to an
//    opaque face in the same place, whichever is listed first: a glass
//    standing exactly on a table. The same place: closer along the ray than
//    1e-10, which the next ray skips; taken the other way round it would start
//    past the table. See considerPrim(), SAME_PLACE. On the card: gpu/tie_faces.h
//  - Edge lines: a polygon with edges owns an "edge shell"
//    (polygon::getEdgePoly(), its faces pushed out by the edge width). The
//    brute loop returns the shell surface (it carries the edge colour) when
//    the polygon's own faces were not hit nearer than the best hit of the
//    objects listed BEFORE it. PrimAccel::closest() reproduces exactly that.
//  - occluded(): any hit in [t0, t1], shells included (shadow rays).
//  - Moving objects (surface.h): positions are linear in time between equally
//    spaced keys over [0,1], so bounds are the union of the keys' bounds
//    (bvh), or the keys' own bounds as Embree time steps (embree).
// *************************************************************************

#ifndef ACCEL_H
#define ACCEL_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "surfaces.h"
#include "gpu/shared/near_set.h"

class Accel{
	public:
		virtual ~Accel(){}
		virtual const char* name( void ) const = 0;

		// nearest hit in [t0,t1]; fills hit and ray's p. NULL on a miss.
		virtual surface_t* closest( ray_t& ray, double t0, double t1,
				hit_t& hit, double time ) = 0;

		// true if anything (edge shells included) is hit in [t0,t1]
		virtual bool occluded( ray_t& ray, double t0, double t1, double time ) = 0;

		// nearest hit in [t0,t1] on surface 'only' alone (no edge shells); fills
		//  hit and ray's p. NULL on a miss. The subsurface random walk's boundary
		//  query, as Cycles' local intersection: other surfaces inside the medium,
		//  and faces coincident with the walk's own, never hide its own faces
		virtual surface_t* closestOn( surface_t* only, ray_t& ray, double t0, double t1,
				hit_t& hit, double time ) = 0;
};

struct FaceList;

// Builds the named backend ("brute", "bvh", "embree") over the surfaces, whose faces are given.
// Returns NULL if the name is unknown or the backend is not available.
Accel* makeAccel( const std::string& kind, std::list<surface_t*>& surfaces, const FaceList& faces );

// "embree" when built with Embree, else "bvh"
const char* defaultAccelName( void );

// "brute|bvh|embree" (or without embree)
const char* availableAccelNames( void );


////////////////////////////////////////////////////////////////////////
// Shared by the bvh and embree backends.

// One intersectable piece: a sphere, or one face of a polygon (or of a
// polygon's edge shell).
struct AccelPrim{
	surface_t* surf;	// the sphere, or the polygon / edge shell owning the face
	surface_t* owner;	// the scene object: the sphere, the polygon, or a shell's parent
	int face;			// face index into surf's faces; -1 for a sphere
	int object;			// owner's position in the scene file
	int order;			// position in (object, face) order
	bool clear = false;	// a polygon's face that lets light through: glass, a thin-walled sheet
	double lo[3], hi[3];	// bounds over the whole shutter interval [0,1]
	std::vector<double> keyBox;	// moving prims: lo[3], hi[3] at each time key
};

// Two faces nearer than this along a ray are in one place: every ray that
// leaves a surface starts to look this far from it (path.cc, scene.cc).
const double SAME_PLACE = 1e-10;

// Does the surface let light through (the card's glass.on, MAT_SHEET)?
inline bool isClear( surface_t* s ){
	material* m = s->getMaterial();
	return m->isDielectric() && m->getRefractIndex() > 0.0;
}

// Splits the scene into prims: main (spheres + polygon faces) and shell
// (edge-shell faces). Bounds are computed and padded.
void gatherAccelPrims( std::list<surface_t*>& surfaces,
		std::vector<AccelPrim>& mainPrims, std::vector<AccelPrim>& shellPrims );

struct FaceList;
// The near set of a scene (gpu/shared/near_set.h), a Thing for each object by AccelPrim::object: the card's rule, from the same numbers
mrt::nearset::Set nearSetOf( const FaceList& faces );

// All of that for a whole scene, made once a picture (Scene::faces) for everyone who asks: the
// tree over it, and all who want a box, a count or a look at each face (mrt-212).
struct FaceList{
	std::vector<AccelPrim> prims, shells;
	std::unordered_map<surface_t*, std::pair<size_t, size_t> > of;	// a surface's prims: from, to
	double lo[3], hi[3];		// around all prims (lo > hi: there are none)
	explicit FaceList( std::list<surface_t*>& surfaces );
};

// Exact (double precision) intersection of one prim, using the same code as
// the brute loop. Returns the surface hit or NULL.
inline surface_t* intersectPrim( const AccelPrim& p, ray_t& ray, double t0,
		double t1, hit_t& hit, double time )
{
	if( p.face < 0 )
		return p.surf->intersect( ray, t0, t1, hit, time );
	return ((polygon*)p.surf)->intersectFace( p.face, ray, t0, t1, hit, time )
		? p.surf : NULL;
}

// Equal-t rule of the brute loop: does 'cand' take a hit at exactly the
// same t from 'best'? (faces need strictly nearer, spheres accept equal)
inline bool tieBreakWins( const AccelPrim& cand, const AccelPrim& best ){
	bool candSphere = cand.face < 0, bestSphere = best.face < 0;
	if( candSphere != bestSphere )
		return candSphere;
	return candSphere ? cand.order > best.order : cand.order < best.order;
}

// Which prims a query may hit.
struct PrimFilter{
	static const int MAX_EXCLUDE = 8;
	const surface_t* exclude[MAX_EXCLUDE];	// skip prims of these owners
	int numExclude = 0;
	const surface_t* only = NULL;			// only prims of this owner
	int beforeObject = -1;					// only objects listed before this (-1: all)

	bool passes( const AccelPrim& p ) const {
		if( only && p.owner != only ) return false;
		if( beforeObject >= 0 && p.object >= beforeObject ) return false;
		for( int i=0; i < numExclude; i++ )
			if( p.owner == exclude[i] ) return false;
		return true;
	}
};

// The best hit found by a query.
struct PrimHit{
	const AccelPrim* prim = NULL;
	surface_t* surf = NULL;
	hit_t hit;
	double t( void ){ return hit.getT(); }
	// how far the face p may be to be taken in its place (none yet: t1)
	double limitFor( const AccelPrim& p, double t1 );
};

inline double PrimHit::limitFor( const AccelPrim& p, double t1 ){
	if( !prim )
		return t1;
	if( p.face >= 0 && prim->face >= 0 && p.clear != prim->clear )
		return p.clear ? t() - SAME_PLACE : std::min( t1, t() + SAME_PLACE );
	// let a hit at exactly the best t through, for the tie rule
	return nextafter( t(), std::numeric_limits<double>::infinity() );
}

// Tries one prim against the best hit so far: exact intersection, the
// filter, and the tie rule. Updates 'best' and returns true if it wins.
// (With occludedOnly, returns true on any hit and leaves 'best' alone.)
bool considerPrim( const AccelPrim& p, ray_t& ray, double t0, double t1,
		double time, const PrimFilter& f, PrimHit& best, bool occludedOnly );

// The part of closest()/occluded() shared by bvh and embree: combines
// nearest-hit queries over the main and shell prim sets into the brute
// loop's answer. Backends only implement query() and any().
class PrimAccel : public Accel{
	public:
		enum Set { MAIN = 0, SHELL = 1 };

		surface_t* closest( ray_t& ray, double t0, double t1, hit_t& hit, double time );
		bool occluded( ray_t& ray, double t0, double t1, double time );
		surface_t* closestOn( surface_t* only, ray_t& ray, double t0, double t1,
				hit_t& hit, double time );

		// mrt-223 (gpu/shared/near_set.h): a tree in floats starts a ray that comes to fine things from far off again at their
		//  box's edge, as the card does; the exact test keeps the whole ray. No boxes: every ray goes whole
		mrt::nearset::Set nearSet;

	protected:
		// nearest prim of 'set' passing f in [t0,t1] (tie rule applied)
		virtual bool query( Set set, ray_t& ray, double t0, double t1, double time,
				const PrimFilter& f, PrimHit& out ) = 0;
		// any prim of 'set' in [t0,t1]
		virtual bool any( Set set, ray_t& ray, double t0, double t1, double time ) = 0;

		bool hasShells = false;
};

#endif
