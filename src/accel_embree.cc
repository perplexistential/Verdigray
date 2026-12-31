// *************************************************************************
//    file: accel_embree.cc
// purpose: The Embree 4 backend (built only when the Makefile finds Embree).
//
//  Two Embree scenes: "main" (spheres + polygon faces) and "shell" (the edge
//  shells of polygons with edge lines); PrimAccel (accel.cc) combines them.
//  Each scene holds these geometries:
//    - a triangle mesh: every face that is static, planar and convex,
//      fan-triangulated and enlarged a little (primID -> face through
//      Geom::triPrim);
//    - a user geometry: static spheres, and faces that are not planar or
//      not convex, intersected by the original double precision code
//      (intersectPrim);
//    - for moving objects, a motion-blurred user geometry per key count, with
//      that many Embree time steps (the bounds callback gives each step's
//      box; Embree interpolates them at the ray's time);
//    - for moving mesh triangles (mesh.h: vertex keys or a rigid motion),
//      Embree motion-blurred triangles, one per key count: each time step's
//      vertex buffer holds the corners at that key, enlarged as the static
//      ones (movingTriangleKeys), so a candidate is found at the ray's time.
//      The scene files contain odd faces:
//      `poly 4 3 2 1  # the bottom` parses the comment words as vertex 0.
//
//  Embree only finds candidates. Every candidate, triangle or user prim, is
//  decided by considerPrim(): the original double precision face/sphere
//  test, the query's filter and the brute loop's tie rule, and the answer is
//  that exact hit. Embree works in float, so the triangles are enlarged a
//  little: no face hit the double test would find is lost at an edge, and
//  the double test rejects what the enlargement adds. It also rejects float
//  self-hits (secondary rays start at t0 = 1e-10 from their surface).
// *************************************************************************

#ifdef MRAY_HAVE_EMBREE

#include "accel.h"
#include "functions.h"
#include <embree4/rtcore.h>
#include <cmath>
#include <limits>
#include <map>
#include <memory>

using namespace std;

namespace {

// one Embree geometry and the prims behind its primIDs
struct Geom{
	bool user;					// user geometry, else triangles
	vector<AccelPrim> prims;	// user: primID indexes this
	vector<unsigned> triPrim;	// triangles: primID -> index into prims
};

// per-query data handed to the callbacks (Embree passes &base back)
struct QueryCtx{
	RTCRayQueryContext base;	// must be first
	ray_t* ray;					// the double precision ray
	double t0, t1, time;
	double gone = 0.0;			// how far along that ray Embree's starts (mrt-223, near_set.h)
	const PrimFilter* filter;
	PrimHit* best;				// closest-hit queries: the exact best so far
	bool occludedOnly;
	bool visitAll;				// tie pass: consider every candidate, accept none
};

const unsigned INVALID = RTC_INVALID_GEOMETRY_ID;

inline const AccelPrim& primOf( const Geom* g, unsigned primID ){
	return g->user ? g->prims[primID] : g->prims[ g->triPrim[primID] ];
}

inline bool consider( const QueryCtx* q, const AccelPrim& p ){
	return considerPrim( p, *q->ray, q->t0, q->t1, q->time, *q->filter,
			*q->best, q->occludedOnly );
}

////////////////////////////////////////////////////////////////////////
// callbacks

// triangles: Embree's float candidate stands only if the exact test agrees
void triFilter( const RTCFilterFunctionNArguments* args ){
	const QueryCtx* q = (const QueryCtx*)args->context;
	const Geom* g = (const Geom*)args->geometryUserPtr;
	for( unsigned i=0; i < args->N; i++ ){
		if( args->valid[i] != -1 )
			continue;
		if( !consider( q, primOf( g, RTCHitN_primID( args->hit, args->N, i ) ) )
				|| q->visitAll )
			args->valid[i] = 0;
	}
}

void userBounds( const RTCBoundsFunctionArguments* args ){
	const AccelPrim& p = ((const Geom*)args->geometryUserPtr)->prims[args->primID];
	const double *lo = p.lo, *hi = p.hi;
	if( !p.keyBox.empty() ){		// moving: the box at this time step
		lo = &p.keyBox[ 6 * args->timeStep ];
		hi = lo + 3;
	}
	RTCBounds* b = args->bounds_o;
	// round outwards when narrowing to float
	b->lower_x = nextafterf( (float)lo[0], -INFINITY );
	b->lower_y = nextafterf( (float)lo[1], -INFINITY );
	b->lower_z = nextafterf( (float)lo[2], -INFINITY );
	b->upper_x = nextafterf( (float)hi[0],  INFINITY );
	b->upper_y = nextafterf( (float)hi[1],  INFINITY );
	b->upper_z = nextafterf( (float)hi[2],  INFINITY );
}

void userIntersect( const RTCIntersectFunctionNArguments* args ){
	if( args->N != 1 || !args->valid[0] )
		return;
	const QueryCtx* q = (const QueryCtx*)args->context;
	const AccelPrim& p = ((const Geom*)args->geometryUserPtr)->prims[args->primID];
	if( !consider( q, p ) )
		return;
	// report it to Embree so it culls farther boxes; round tfar up so an
	// equal-t candidate (tie rule) still reaches the filter
	RTCRayHit* rh = (RTCRayHit*)args->rayhit;
	rh->ray.tfar = min( nextafterf( (float)( q->best->t() - q->gone ), INFINITY ), rh->ray.tfar );
	gmVector3 n = q->best->hit.getNormal();
	rh->hit.Ng_x = n[0];
	rh->hit.Ng_y = n[1];
	rh->hit.Ng_z = n[2];
	rh->hit.u = rh->hit.v = 0;
	rh->hit.primID = args->primID;
	rh->hit.geomID = args->geomID;
	rh->hit.instID[0] = INVALID;
}

void userOccluded( const RTCOccludedFunctionNArguments* args ){
	if( args->N != 1 || !args->valid[0] )
		return;
	const QueryCtx* q = (const QueryCtx*)args->context;
	const AccelPrim& p = ((const Geom*)args->geometryUserPtr)->prims[args->primID];
	if( consider( q, p ) && !q->visitAll )
		((RTCRay*)args->ray)->tfar = -INFINITY;	// Embree's "occluded" mark
}

void deviceError( void*, RTCError code, const char* str ){
	cerr << "embree error " << (int)code << ": " << ( str ? str : "" ) << endl;
}

////////////////////////////////////////////////////////////////////////
// which faces can be Embree triangles

// The face's vertices (consecutive repeats removed, enlarged slightly), if
// the face is a static, planar, convex, simply wound polygon, so a fan of
// triangles covers everything plane::intersect()'s even-odd test can hit.
// Else empty.
vector<gmVector3> triangulableFace( const AccelPrim& p ){
	vector<gmVector3> out;
	polygon* poly = (polygon*)p.surf;
	if( poly->movesWithTime() )
		return out;
	plane* face = poly->getFacePtr( p.face );
	gmVector3 n = face->getNormal();
	if( !std::isfinite(n[0]) || !std::isfinite(n[1]) || !std::isfinite(n[2]) )
		return out;

	vector<gmVector3> v;
	for( gmVector4* vp : *face->getVertices() ){
		gmVector3 q = FourToThree( vp );
		if( v.empty() || !( q == v.back() ) )
			v.push_back( q );
	}
	while( v.size() > 1 && v.front() == v.back() )
		v.pop_back();
	if( v.size() < 3 )
		return out;

	// planar: every vertex on the plane through v[0]
	double scale = 0;
	for( auto& q : v )
		for( int a=0; a < 3; a++ )
			scale = max( scale, fabs(q[a]) );
	for( auto& q : v )
		if( fabs( dot( q - v[0], n ) ) > 1e-9 * ( 1.0 + scale ) )
			return out;

	// convex and wound once: every turn the same way, turns sum to one loop
	double turn = 0;
	int sign = 0;
	for( size_t i=0; i < v.size(); i++ ){
		gmVector3 e0 = v[(i+1) % v.size()] - v[i],
				  e1 = v[(i+2) % v.size()] - v[(i+1) % v.size()];
		double c = dot( cross( e0, e1 ), n ),
			   d = dot( e0, e1 );
		if( fabs(c) > 1e-12 * ( e0.length() * e1.length() ) ){
			int s = c > 0 ? 1 : -1;
			if( sign && s != sign )
				return out;
			sign = s;
		}
		turn += atan2( c, d );
	}
	if( fabs( fabs(turn) - 2*M_PI ) > 1e-6 )
		return out;

	// enlarge: push each vertex away from the centroid, well past float
	// round-off at this scale (the exact test trims it back)
	gmVector3 c;
	for( auto& q : v )
		c += q;
	c /= (double)v.size();
	double pad = 1e-5 * ( 1.0 + scale );
	for( auto& q : v ){
		gmVector3 d = q - c;
		double len = d.length();
		if( len > 0 )
			q += d * ( pad / len );
	}
	return v;
}

// A moving mesh triangle (begin_mesh with time_xform, motion_* or motion_file keys):
//  its corners at each of the prim's time keys, each key enlarged as
//  triangulableFace() does, for Embree's motion-blurred triangles (it blends the keys
//  linearly at the ray's time, as polygon::faceAtTime does). Else empty.
vector<gmVector3> movingTriangleKeys( const AccelPrim& p ){
	vector<gmVector3> out;
	if( p.face < 0 || p.keyBox.empty() ) return out;
	polygon* poly = (polygon*)p.surf;
	if( !poly->isMesh() || poly->getFacePtr( p.face )->getNumVertices() != 3 ) return out;
	const int keys = (int)( p.keyBox.size() / 6 );
	for( int k = 0; k < keys; k++ ){
		gmVector3 v[3];
		for( int i = 0; i < 3; i++ )
			v[i] = poly->numVertexKeys() > 1 ? poly->keyCorner( p.face, i, k )
				: poly->getFacePtr( p.face )->cornerAt( i, poly->timeKey( k ) );
		double scale = 0;
		for( auto& q : v )
			for( int a=0; a < 3; a++ )
				scale = max( scale, fabs(q[a]) );
		const gmVector3 c = ( v[0] + v[1] + v[2] ) / 3.0;
		const double pad = 1e-5 * ( 1.0 + scale );
		for( auto& q : v ){
			gmVector3 d = q - c;
			double len = d.length();
			if( len > 0 ) q += d * ( pad / len );
			out.push_back( q );
		}
	}
	return out;
}

////////////////////////////////////////////////////////////////////////
class EmbreeAccel : public PrimAccel{
	public:
		EmbreeAccel( const FaceList& faces ){
			device = rtcNewDevice( NULL );
			if( !device ){
				cerr << "embree: rtcNewDevice failed (error " << (int)rtcGetDeviceError(NULL) << ")" << endl;
				return;		// ok() is false; the factory gives up
			}
			rtcSetDeviceErrorFunction( device, deviceError, NULL );

			mainScene = buildScene( faces.prims, mainGeoms );
			shellScene = buildScene( faces.shells, shellGeoms );
			hasShells = !faces.shells.empty();
			nearSet = nearSetOf( faces );
			if( nearSet.off ) cerr << "embree: warning: near set: " << nearSet.off << ": every ray goes whole" << endl;
			else if( !nearSet.boxes.empty() ) cerr << "embree: near set: " << nearSet.fine << " fine object(s), all in " << nearSet.boxes.size() << " box(es), " << nearSet.held << " object(s) in them; a ray from over " << nearSet.far << " off starts anew at a box's edge" << endl;
		}

		~EmbreeAccel(){
			if( mainScene ) rtcReleaseScene( mainScene );
			if( shellScene ) rtcReleaseScene( shellScene );
			if( device ) rtcReleaseDevice( device );
		}

		bool ok( void ) const { return device && mainScene && shellScene; }
		const char* name( void ) const { return "embree"; }

		size_t counts[3] = { 0, 0, 0 };	// triangles, faces as triangles, user prims

	private:
		RTCDevice device = NULL;
		RTCScene mainScene = NULL, shellScene = NULL;
		vector< unique_ptr<Geom> > mainGeoms, shellGeoms;	// by geomID

		RTCScene buildScene( const vector<AccelPrim>& prims, vector< unique_ptr<Geom> >& geoms ){
			RTCScene scene = rtcNewScene( device );
			rtcSetSceneFlags( scene, RTC_SCENE_FLAG_ROBUST );
			rtcSetSceneBuildQuality( scene, RTC_BUILD_QUALITY_HIGH );

			unique_ptr<Geom> tris( new Geom ), users( new Geom );
			tris->user = false;
			users->user = true;
			map<size_t, unique_ptr<Geom>> moving;	// by key count
			// moving mesh triangles by key count: the geometry, its vertices (key-major
			//  per triangle: key k's corners at [9 * (tri * keys + k)]) and nothing else
			map<size_t, pair<unique_ptr<Geom>, vector<float>>> movingTris;
			vector<float> verts;
			vector<unsigned> index;
			for( const AccelPrim& p : prims ){
				vector<gmVector3> v;
				if( !p.keyBox.empty() && !( v = movingTriangleKeys( p ) ).empty() ){
					auto& mt = movingTris[ p.keyBox.size() / 6 ];
					if( !mt.first ){ mt.first.reset( new Geom );  mt.first->user = false; }
					mt.first->triPrim.push_back( (unsigned)mt.first->prims.size() );
					mt.first->prims.push_back( p );
					for( auto& q : v )
						for( int a=0; a < 3; a++ )
							mt.second.push_back( (float)q[a] );
					continue;
				}
				if( !p.keyBox.empty() ){
					unique_ptr<Geom>& g = moving[ p.keyBox.size() / 6 ];
					if( !g ){ g.reset( new Geom );  g->user = true; }
					g->prims.push_back( p );
					continue;
				}
				if( p.face >= 0 )
					v = triangulableFace( p );
				if( v.empty() ){
					users->prims.push_back( p );
					continue;
				}
				unsigned base = verts.size() / 3, pi = tris->prims.size();
				tris->prims.push_back( p );
				for( auto& q : v )
					for( int a=0; a < 3; a++ )
						verts.push_back( (float)q[a] );
				for( unsigned k=1; k+1 < v.size(); k++ ){	// fan from v[0]
					index.push_back( base );
					index.push_back( base + k );
					index.push_back( base + k + 1 );
					tris->triPrim.push_back( pi );
				}
			}
			counts[0] += tris->triPrim.size();
			counts[1] += tris->prims.size();
			counts[2] += users->prims.size();
			for( auto& m : moving )
				counts[2] += m.second->prims.size();
			for( auto& m : movingTris ){
				counts[0] += m.second.first->prims.size();
				counts[1] += m.second.first->prims.size();
			}

			if( !tris->triPrim.empty() ){
				RTCGeometry g = rtcNewGeometry( device, RTC_GEOMETRY_TYPE_TRIANGLE );
				float* vb = (float*)rtcSetNewGeometryBuffer( g, RTC_BUFFER_TYPE_VERTEX, 0,
						RTC_FORMAT_FLOAT3, 3*sizeof(float), verts.size()/3 );
				copy( verts.begin(), verts.end(), vb );
				unsigned* ib = (unsigned*)rtcSetNewGeometryBuffer( g, RTC_BUFFER_TYPE_INDEX, 0,
						RTC_FORMAT_UINT3, 3*sizeof(unsigned), index.size()/3 );
				copy( index.begin(), index.end(), ib );
				rtcSetGeometryUserData( g, tris.get() );
				rtcSetGeometryIntersectFilterFunction( g, triFilter );
				rtcSetGeometryOccludedFilterFunction( g, triFilter );
				attach( scene, g, tris, geoms );
			}
			if( !users->prims.empty() )
				attachUser( scene, users, 1, geoms );
			for( auto& m : moving )
				attachUser( scene, m.second, m.first, geoms );
			for( auto& m : movingTris ){
				const unsigned keys = (unsigned)m.first, n = (unsigned)m.second.first->prims.size();
				const vector<float>& src = m.second.second;
				RTCGeometry g = rtcNewGeometry( device, RTC_GEOMETRY_TYPE_TRIANGLE );
				rtcSetGeometryTimeStepCount( g, keys );
				for( unsigned k = 0; k < keys; k++ ){
					float* vb = (float*)rtcSetNewGeometryBuffer( g, RTC_BUFFER_TYPE_VERTEX, k,
							RTC_FORMAT_FLOAT3, 3*sizeof(float), 3 * n );
					for( unsigned t = 0; t < n; t++ )
						copy( &src[ 9 * ( (size_t)t * keys + k ) ], &src[ 9 * ( (size_t)t * keys + k ) ] + 9, vb + 9 * (size_t)t );
				}
				unsigned* ib = (unsigned*)rtcSetNewGeometryBuffer( g, RTC_BUFFER_TYPE_INDEX, 0,
						RTC_FORMAT_UINT3, 3*sizeof(unsigned), n );
				for( unsigned i = 0; i < 3 * n; i++ ) ib[i] = i;
				rtcSetGeometryUserData( g, m.second.first.get() );
				rtcSetGeometryIntersectFilterFunction( g, triFilter );
				rtcSetGeometryOccludedFilterFunction( g, triFilter );
				attach( scene, g, m.second.first, geoms );
			}
			rtcCommitScene( scene );
			return scene;
		}

		// a user geometry; timeSteps > 1: motion blurred over the ray time [0,1]
		void attachUser( RTCScene scene, unique_ptr<Geom>& geom, unsigned timeSteps,
				vector< unique_ptr<Geom> >& geoms )
		{
			RTCGeometry g = rtcNewGeometry( device, RTC_GEOMETRY_TYPE_USER );
			rtcSetGeometryUserPrimitiveCount( g, geom->prims.size() );
			if( timeSteps > 1 )
				rtcSetGeometryTimeStepCount( g, timeSteps );
			rtcSetGeometryUserData( g, geom.get() );
			rtcSetGeometryBoundsFunction( g, userBounds, geom.get() );
			rtcSetGeometryIntersectFunction( g, userIntersect );
			rtcSetGeometryOccludedFunction( g, userOccluded );
			attach( scene, g, geom, geoms );
		}

		void attach( RTCScene scene, RTCGeometry g, unique_ptr<Geom>& geom,
				vector< unique_ptr<Geom> >& geoms )
		{
			rtcCommitGeometry( g );
			unsigned id = rtcAttachGeometry( scene, g );
			rtcReleaseGeometry( g );
			if( geoms.size() <= id )
				geoms.resize( id + 1 );
			geoms[id] = std::move( geom );
		}

		static void setupRay( RTCRay& r, ray_t& ray, double t0, double t1, double time, double gone = 0.0 ){
			gmVector3 o = ray.get_origin(), d = ray.get_dir_norm();
			if( gone > 0.0 ){ o += d * gone;  t0 = max( 0.0, t0 - gone );  t1 -= gone; }
			r.org_x = o[0]; r.org_y = o[1]; r.org_z = o[2];
			r.dir_x = d[0]; r.dir_y = d[1]; r.dir_z = d[2];
			r.tnear = (float)t0;
			r.tfar = nextafterf( (float)t1, INFINITY );	// the exact test bounds it
			r.time = (float)time;
			r.mask = 0xFFFFFFFF;
			r.id = 0;
			r.flags = 0;
		}

		// a ray's pieces (gpu/shared/near_set.h); from, to: along the whole ray, end to end. Embree looks a little past both, for
		//  its own t is rounded, and more so on a surface seen edge on: the exact test (q.t0, q.t1) keeps each hit to its piece
		struct Pieces {
			double lookFrom( void ) const { return p.gone > 0.0 ? max( t0, from - s.back ) : from; }
			double lookTo( void ) const { return s.boxes.empty() ? to : to + s.back; }
			const mrt::nearset::Set& s;
			mrt::nearset::Piece<double> p;
			double o[3], d[3], t0, t1, from, to;
			Pieces( const mrt::nearset::Set& set, ray_t& ray, double a, double b ) : s( set ), t0( a ), t1( b ), from( a ), to( b ){
				p.gone = 0.0;  p.last = true;
				if( s.boxes.empty() ) return;
				t1 = min( t1, 1e30 );  to = t1;		// (near_set.h's "none": a ray without an end would never come to its last piece)
				const gmVector3 at = ray.get_origin(), along = ray.get_dir_norm();
				for( int k = 0; k < 3; k++ ){ o[k] = at[k];  d[k] = along[k]; }
				mrt::nearset::first( p, s.boxes.data(), (int)s.boxes.size(), s.far, o, d, t0, t1 );
				if( !p.last ) to = p.next;
			}
			bool more( void ){
				if( p.last ) return false;
				from = max( t0, p.gone + p.next );
				mrt::nearset::step( p, s.back );
				double at[3];
				for( int k = 0; k < 3; k++ ) at[k] = o[k] + d[k] * p.gone;
				mrt::nearset::aim( p, s.boxes.data(), (int)s.boxes.size(), s.far, at, d, t0, t1 );
				to = p.last ? t1 : p.gone + p.next;
				return true;
			}
		};

	protected:
		bool query( Set set, ray_t& ray, double t0, double t1, double time,
				const PrimFilter& which, PrimHit& out )
		{
			QueryCtx q;
			rtcInitRayQueryContext( &q.base );
			q.ray = &ray;
			q.t0 = t0;
			q.t1 = t1;
			q.time = time;
			q.filter = &which;
			q.best = &out;
			q.occludedOnly = false;
			q.visitAll = false;

			RTCIntersectArguments args;
			rtcInitIntersectArguments( &args );
			args.context = &q.base;
			RTCScene scene = set == MAIN ? mainScene : shellScene;
			// mrt-223: the ray, or its pieces one after the other. (All is asked in each: what the near set has is not on
			//  the way to a box, and the exact test takes a hit in the piece it lies in alone)
			Pieces f( nearSet, ray, t0, t1 );
			for( ;; ){
				RTCRayHit rh;
				q.t0 = f.from;  q.t1 = f.to;  q.gone = f.p.gone;
				setupRay( rh.ray, ray, f.lookFrom(), f.lookTo(), time, q.gone );
				rh.hit.geomID = INVALID;
				rh.hit.instID[0] = INVALID;
				rtcIntersect1( scene, &rh, &args );
				if( out.prim || !f.more() ) break;
			}
			if( !out.prim )
				return false;
			q.t0 = t0;  q.t1 = t1;

			// Tie pass. Embree culls by its float t, so a face at exactly the
			// same double t (a duplicated face, wound from another vertex) or
			// a hair nearer may never reach the filter. Visit every candidate
			// in a thin band around the hit; considerPrim() keeps the exact
			// nearest, ties broken as the brute loop does.
			gmVector3 o = ray.get_origin() + ray.get_dir_norm() * q.gone;
			double bt = out.t(),
				   band = 1e-5 * ( 1.0 + bt - q.gone + max( fabs(o[0]), max( fabs(o[1]), fabs(o[2]) ) ) );
			RTCRay r;
			setupRay( r, ray, max( t0, bt - band ), bt + band, time, q.gone );
			q.visitAll = true;
			RTCOccludedArguments oargs;
			rtcInitOccludedArguments( &oargs );
			oargs.context = &q.base;
			rtcOccluded1( scene, &r, &oargs );

			// the answer is the exact hit the callbacks kept, not Embree's float one
			return true;
		}

		bool any( Set set, ray_t& ray, double t0, double t1, double time ){
			PrimFilter all;
			PrimHit unused;
			QueryCtx q;
			rtcInitRayQueryContext( &q.base );
			q.ray = &ray;
			q.t0 = t0;
			q.t1 = t1;
			q.time = time;
			q.filter = &all;
			q.best = &unused;
			q.occludedOnly = true;
			q.visitAll = false;

			RTCOccludedArguments args;
			rtcInitOccludedArguments( &args );
			args.context = &q.base;
			Pieces f( nearSet, ray, t0, t1 );
			do{
				RTCRay r;
				q.t0 = f.from;  q.t1 = f.to;  q.gone = f.p.gone;
				setupRay( r, ray, f.lookFrom(), f.lookTo(), time, q.gone );
				rtcOccluded1( set == MAIN ? mainScene : shellScene, &r, &args );
				if( r.tfar == -INFINITY ) return true;
			}while( f.more() );
			return false;
		}
};

}	// namespace

Accel* makeEmbreeAccel( const FaceList& faces ){
	EmbreeAccel* a = new EmbreeAccel( faces );
	if( !a->ok() ){
		delete a;
		return NULL;
	}
	cerr << "embree: " << a->counts[1] << " faces as " << a->counts[0] << " triangles, "
		<< a->counts[2] << " user prims (spheres, moving or non-convex faces)" << endl;
	return a;
}

#endif	// MRAY_HAVE_EMBREE
