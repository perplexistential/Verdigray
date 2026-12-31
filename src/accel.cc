// *************************************************************************
//    file: accel.cc
// purpose: The accelerator factory, the brute-force backend (the original
//          loop), and the prim gathering/bounds shared by bvh and embree.
// *************************************************************************

#include "accel.h"
#include "functions.h"
#include "hair.h"
#include <cmath>
#include <limits>

using namespace std;

Accel* makeBvhAccel( const FaceList& faces );		// accel_bvh.cc
#ifdef MRAY_HAVE_EMBREE
Accel* makeEmbreeAccel( const FaceList& faces );	// accel_embree.cc
#endif

////////////////////////////////////////////////////////////////////////
// brute: every object, every ray. This is the loop Scene used to run.
class BruteAccel : public Accel{
	public:
		BruteAccel( std::list<surface_t*>& s ) : surfaces(s) {}
		const char* name( void ) const { return "brute"; }

		surface_t* closest( ray_t& ray, double t0, double t1, hit_t& hit, double time ){
			surface_t* nearest = NULL;
			const double end = t1;
			bool faces = false, clear = false;	// what `nearest` is: a polygon, one of glass
			for( surface_t* s : surfaces ){
				const bool f = dynamic_cast<polygon*>( s ) != NULL, c = f && isClear( s );
				double limit = t1;
				if( nearest && f && faces && c != clear )	// (SAME_PLACE)
					limit = c ? t1 - SAME_PLACE : std::min( end, t1 + SAME_PLACE );
				surface_t* hitObject = s->intersect(ray, t0, limit, hit, time);
				if( hitObject != NULL ){
					t1 = hit.getT();
					nearest = hitObject;
					faces = f;
					clear = c;
				}
			}
			// intersect() sets p on every hit; leave it at the nearest one
			if( nearest )
				ray.set_p( hit.getT() );
			return nearest;
		}

		bool occluded( ray_t& ray, double t0, double t1, double time ){
			hit_t hit;
			for( surface_t* s : surfaces )
				if( s->intersect(ray, t0, t1, hit, time) )
					return true;
			return false;
		}

		surface_t* closestOn( surface_t* only, ray_t& ray, double t0, double t1,
				hit_t& hit, double time ){
			surface_t* s = only->intersect( ray, t0, t1, hit, time );
			if( s )
				ray.set_p( hit.getT() );
			return s;
		}

	private:
		std::list<surface_t*>& surfaces;
};
////////////////////////////////////////////////////////////////////////

const char* defaultAccelName( void ){
#ifdef MRAY_HAVE_EMBREE
	return "embree";
#else
	return "bvh";
#endif
}

const char* availableAccelNames( void ){
#ifdef MRAY_HAVE_EMBREE
	return "brute|bvh|embree";
#else
	return "brute|bvh (built without Embree)";
#endif
}

Accel* makeAccel( const std::string& kind, std::list<surface_t*>& surfaces, const FaceList& faces ){
	if( kind == "brute" )
		return new BruteAccel( surfaces );
	if( kind == "bvh" )
		return makeBvhAccel( faces );
#ifdef MRAY_HAVE_EMBREE
	if( kind == "embree" )
		return makeEmbreeAccel( faces );
#endif
	return NULL;
}


mrt::nearset::Set nearSetOf( const FaceList& faces ){
	using mrt::nearset::Thing;
	std::vector<Thing> things;
	for( const AccelPrim& p : faces.prims ){
		if( (int)things.size() <= p.object ) things.resize( p.object + 1 );
		things[p.object].grow( p.lo[0], p.lo[1], p.lo[2] );
		things[p.object].grow( p.hi[0], p.hi[1], p.hi[2] );
	}
	const double reach = mrt::nearset::reachOf( things ), under = mrt::nearset::smallUnder( reach );
	for( const AccelPrim& p : faces.prims ){
		if( p.face >= 0 ){		// its longest side, where the shutter opens
			const double* lo = p.keyBox.empty() ? p.lo : p.keyBox.data(), * hi = p.keyBox.empty() ? p.hi : lo + 3;
			things[p.object].smallOne( max( hi[0] - lo[0], max( hi[1] - lo[1], hi[2] - lo[2] ) ), under );
		}
		else if( const hairSurface* h = dynamic_cast<const hairSurface*>( p.surf ) ){
			float wide = 0.0f;
			if( const std::vector<float>* c = h->curvePoints() ) for( size_t i = 3; i < c->size(); i += 4 ) wide = max( wide, (*c)[i] );
			things[p.object].strands( wide );
		}
	}
	for( Thing& t : things ) t.meshDone();
	return mrt::nearset::make( things, reach );
}


////////////////////////////////////////////////////////////////////////
// prims and bounds

static void growBox( AccelPrim& p, const gmVector3& v ){
	for( int a=0; a < 3; a++ ){
		if( v[a] < p.lo[a] ) p.lo[a] = v[a];
		if( v[a] > p.hi[a] ) p.hi[a] = v[a];
	}
}

static void initBox( AccelPrim& p ){
	for( int a=0; a < 3; a++ ){
		p.lo[a] =  numeric_limits<double>::infinity();
		p.hi[a] = -numeric_limits<double>::infinity();
	}
}

// pad so flat (axis-aligned) faces and round-off never fall outside the box
static void padBox( AccelPrim& p ){
	for( int a=0; a < 3; a++ ){
		double pad = 1e-9 + 1e-7 * max( fabs(p.lo[a]), fabs(p.hi[a]) );
		p.lo[a] -= pad;
		p.hi[a] += pad;
	}
}

// a moving prim's box at one key: padded and kept for Embree, and added to the union
static void addKeyBox( AccelPrim& p, AccelPrim& k ){
	for( int a=0; a < 3; a++ ){
		p.lo[a] = min( p.lo[a], k.lo[a] );
		p.hi[a] = max( p.hi[a], k.hi[a] );
	}
	padBox( k );
	p.keyBox.insert( p.keyBox.end(), k.lo, k.lo + 3 );
	p.keyBox.insert( p.keyBox.end(), k.hi, k.hi + 3 );
}

static void sphereBounds( sphere* s, AccelPrim& p ){
	initBox( p );
	p.keyBox.clear();
	const int keys = s->numTimeKeys();
	for( int k=0; k < keys; k++ ){
		gmVector3 c = s->getCenter();
		double r = s->getRadius();
		if( k > 0 ){
			gmMatrix4 M = s->timeKey( k );
			gmVector4 c4 = M * ThreeToFour( &c );
			c = FourToThree( &c4 );
			r = M[0][0] * r;	// intersect() scales the radius by [0][0]
		}
		r = fabs( r );
		AccelPrim box;
		initBox( box );
		growBox( box, c - gmVector3(r, r, r) );
		growBox( box, c + gmVector3(r, r, r) );
		if( keys > 1 )
			addKeyBox( p, box );
		else
			for( int a=0; a < 3; a++ ){ p.lo[a] = box.lo[a];  p.hi[a] = box.hi[a]; }
	}
	padBox( p );
}

// The face's vertices, plus each vertex dropped onto the face's plane along
// the axis plane::intersect() flattens away. For a non-planar face the hit
// point lies on that plane, which can leave the box of the vertices alone.
static void faceBounds( polygon* poly, int f, AccelPrim& p ){
	initBox( p );
	p.keyBox.clear();
	plane* face = poly->getFacePtr( f );

	// a mesh's vertex keys (motion_file): its triangle at each key; the points between
	//  keys move in straight lines, so they stay in the blend of two keys' boxes
	if( poly->numVertexKeys() > 1 && face->getNumVertices() == 3 ){
		for( int k = 0; k < poly->numVertexKeys(); k++ ){
			AccelPrim box;
			initBox( box );
			for( int i = 0; i < 3; i++ ) growBox( box, poly->keyCorner( f, i, k ) );
			addKeyBox( p, box );
		}
		padBox( p );
		return;
	}

	const int keys = poly->numTimeKeys();
	for( int k=0; k < keys; k++ ){
		gmMatrix4 M = poly->timeKey( k );
		gmVector3 n = ( k > 0 && poly->turnsNormals() ) ? face->normalAt( M ) : face->getNormal();
		int w;
		if( fabs(n[2]) > fabs(n[0]) && fabs(n[2]) > fabs(n[1]) ) w = 2;
		else if( fabs(n[1]) > fabs(n[0]) ) w = 1;
		else w = 0;
		int u = (w == 0) ? 1 : 0,
			v = (w == 2) ? 1 : 2;

		AccelPrim box;
		initBox( box );
		vertexPtrList* verts = face->getVertices();
		gmVector4 p04 = M * (*(*verts)[0]);
		gmVector3 p0 = FourToThree( &p04 );
		for( gmVector4* vp : *verts ){
			gmVector4 v4 = M * (*vp);
			gmVector3 q = FourToThree( &v4 );
			growBox( box, q );
			if( fabs(n[w]) > 0 && std::isfinite(n[w]) ){
				q[w] = p0[w] - ( n[u]*(q[u]-p0[u]) + n[v]*(q[v]-p0[v]) ) / n[w];
				if( std::isfinite(q[w]) )
					growBox( box, q );
			}
		}
		if( keys > 1 )
			addKeyBox( p, box );
		else
			for( int a=0; a < 3; a++ ){ p.lo[a] = box.lo[a];  p.hi[a] = box.hi[a]; }
	}
	padBox( p );
}

FaceList::FaceList( std::list<surface_t*>& surfaces ){
	gatherAccelPrims( surfaces, prims, shells );
	for( int a = 0; a < 3; a++ ){ lo[a] = std::numeric_limits<double>::infinity();  hi[a] = -lo[a]; }
	surface_t* last = NULL;
	std::pair<size_t, size_t>* its = NULL;
	for( size_t i = 0; i < prims.size(); i++ ){
		const AccelPrim& p = prims[i];
		for( int a = 0; a < 3; a++ ){ lo[a] = std::min( lo[a], p.lo[a] );  hi[a] = std::max( hi[a], p.hi[a] ); }
		if( p.owner != last ){ last = p.owner;  its = &of[last];  its->first = i; }
		its->second = i + 1;
	}
}

void gatherAccelPrims( std::list<surface_t*>& surfaces,
		std::vector<AccelPrim>& mainPrims, std::vector<AccelPrim>& shellPrims )
{
	int object = 0, order = 0, shellOrder = 0;
	for( surface_t* s : surfaces ){
		AccelPrim p;
		p.object = object++;
		if( sphere* sp = dynamic_cast<sphere*>( s ) ){
			p.surf = sp;
			p.owner = sp;
			p.face = -1;
			p.order = order++;
			sphereBounds( sp, p );
			mainPrims.push_back( p );
			continue;
		}
		if( hairSurface* hs = dynamic_cast<hairSurface*>( s ) ){
			// a whole hair block is one prim: it queries its own curves (hair.h)
			p.surf = hs;
			p.owner = hs;
			p.face = -1;
			p.order = order++;
			p.keyBox.clear();
			if( hs->numVertexKeys() > 1 ){
				// moving strands (hair.h): the block's box at each shutter key
				initBox( p );
				for( int k = 0; k < hs->numVertexKeys(); k++ ){
					AccelPrim box;
					hs->keyBounds( k, box.lo, box.hi );
					addKeyBox( p, box );
				}
			}
			else
				for( int a=0; a < 3; a++ ){ p.lo[a] = hs->boundsLo()[a];  p.hi[a] = hs->boundsHi()[a]; }
			padBox( p );
			mainPrims.push_back( p );
			continue;
		}
		polygon* poly = dynamic_cast<polygon*>( s );
		if( !poly )
			continue;
		const bool clear = isClear( poly );
		for( int f=0; f < poly->getNumFaces(); f++ ){
			p.surf = poly;
			p.owner = poly;
			p.face = f;
			p.clear = clear;
			p.order = order++;
			faceBounds( poly, f, p );
			mainPrims.push_back( p );
		}
		// the edge shell is only consulted when the polygon has edges
		polygon* shell = poly->getEdgePoly();
		if( shell && poly->getMaterial()->hasEdges() ){
			for( int f=0; f < shell->getNumFaces(); f++ ){
				p.surf = shell;
				p.owner = poly;
				p.face = f;
				p.clear = false;
				p.order = shellOrder++;
				faceBounds( shell, f, p );
				shellPrims.push_back( p );
			}
		}
	}
}


////////////////////////////////////////////////////////////////////////
// the brute loop's answer from nearest-hit queries (bvh, embree)

bool considerPrim( const AccelPrim& p, ray_t& ray, double t0, double t1,
		double time, const PrimFilter& f, PrimHit& best, bool occludedOnly )
{
	if( !f.passes( p ) )
		return false;
	double limit = best.limitFor( p, t1 );
	hit_t h;
	surface_t* s = intersectPrim( p, ray, t0, limit, h, time );
	if( !s )
		return false;
	if( occludedOnly )
		return true;
	if( best.prim && p.clear == best.prim->clear ){
		double t = h.getT(), bt = best.t();
		if( t > bt || ( t == bt && !tieBreakWins( p, *best.prim ) ) )
			return false;
	}
	best.prim = &p;
	best.surf = s;
	best.hit = h;
	return true;
}

surface_t* PrimAccel::closest( ray_t& ray, double t0, double t1, hit_t& hit, double time ){
	PrimFilter all;
	PrimHit best;
	query( MAIN, ray, t0, t1, time, all, best );

	if( hasShells ){
		// Edge shells in front of the nearest hit, nearest first. The
		// nearest hit's own shell never counts (its faces were hit).
		double tm = best.prim ? best.t() : t1;
		PrimFilter shells;
		if( best.prim )
			shells.exclude[shells.numExclude++] = best.prim->owner;
		while( shells.numExclude < PrimFilter::MAX_EXCLUDE ){
			PrimHit s;
			if( !query( SHELL, ray, t0, tm, time, shells, s ) )
				break;
			const AccelPrim& sp = *s.prim;

			// The brute loop reaches the shell of polygon A only if A's own
			// faces were not hit nearer than the best hit of the objects
			// listed before A (bA), and then takes it only if it is nearer
			// than bA.
			PrimFilter onlyA;
			onlyA.only = sp.owner;
			PrimHit a;
			bool counts = true;
			if( query( MAIN, ray, t0, t1, time, onlyA, a ) ){
				PrimFilter before;
				before.beforeObject = sp.object;
				PrimHit e;
				double bA = query( MAIN, ray, t0, t1, time, before, e ) ? e.t() : t1;
				counts = !( a.t() < bA ) && s.t() < bA;
			}
			if( counts ){
				best = s;
				break;
			}
			shells.exclude[shells.numExclude++] = sp.owner;
		}
	}

	if( !best.prim )
		return NULL;
	hit = best.hit;
	ray.set_p( hit.getT() );
	return best.surf;
}

surface_t* PrimAccel::closestOn( surface_t* only, ray_t& ray, double t0, double t1,
		hit_t& hit, double time ){
	PrimFilter f;
	f.only = only;
	PrimHit best;
	if( !query( MAIN, ray, t0, t1, time, f, best ) )
		return NULL;
	hit = best.hit;
	ray.set_p( hit.getT() );
	return best.surf;
}

bool PrimAccel::occluded( ray_t& ray, double t0, double t1, double time ){
	return any( MAIN, ray, t0, t1, time ) || ( hasShells && any( SHELL, ray, t0, t1, time ) );
}
