// *************************************************************************
//    file: displace.cc
// purpose: relief made geometry (mrt-98): displacedSurface::make. The method,
//          its sources and its limits are in displace.h.
// *************************************************************************

#include "displace.h"
#include "functions.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <tuple>
#include <unordered_map>

using namespace std;

namespace {

// the unit vector along v, or fallback when v is ~0 (gmVector3::normalize asserts)
gmVector3 unit( const gmVector3& v, const gmVector3& fallback ){
	double l = v.length();
	return l > 1e-300 ? v * ( 1.0 / l ) : fallback;
}

// a triangle's normal in the polygon convention, (p2 - p1) x (p0 - p1); |n| = 2 x area
gmVector3 triCross( const gmVector3& p0, const gmVector3& p1, const gmVector3& p2 ){
	return cross( p2 - p1, p0 - p1 );
}

struct Tri { int v[3]; int face; };

enum Mode { SPHERE, SMOOTH, FLAT };

uint64_t edgeKey( int a, int b ){
	if( a > b ) std::swap( a, b );
	return ( uint64_t( uint32_t( a ) ) << 32 ) | uint32_t( b );
}

}	// namespace

displacedSurface* displacedSurface::make( surface_t* s, std::string& why, size_t maxTris ){
	auto t0 = chrono::steady_clock::now();
	material* m = s->getMaterial();
	procedural_texture* pt = m->getProcTexture();
	const bool isSphere = !strcmp( s->name(), "sphere" );
	const bool isPoly = !strcmp( s->name(), "polygon" );

	// what stays bump-only (displace.h)
	if( !isSphere && !isPoly ){			why = string( "a '" ) + s->name() + "' is not diced (spheres, polys and meshes are)";  return NULL; }
	if( pt->getBump() == 0.0 ){			why = "no bump";  return NULL; }
	if( s->movesWithTime() ){			why = "it moves (time_xform / motion_*): the copy would not";  return NULL; }
	if( m->isTextureMapped() ){			why = "a 2007 `texture` map (the copy has no texture coordinates)";  return NULL; }
	if( m->usesUVs() ){					why = "texture_map / normal_map (the copy has no UVs)";  return NULL; }
	if( m->hasEdges() ){				why = "2007 edge lines (edge_color / edge_width with edge_style 2007)";  return NULL; }
	if( !( pt->reliefAmplitude() > 0.0 ) ){	why = "displace_scale 0";  return NULL; }

	vector<gmVector3> pos;			// the dicing's points (undisplaced)
	vector<Tri> tris;
	vector<gmVector3> faceN;		// the source's face normals (FLAT)
	Mode mode = SPHERE;
	gmVector3 center;
	double radius = 0;
	bool flat = false;				// all faces in one plane (the relief check)
	vector<gmVector3> baseT;
	gmVector3 baseNormal;

	if( isSphere ){
		sphere* sp = (sphere*)s;
		center = sp->getCenter();
		radius = sp->getRadius();
		if( !( radius > 0 ) ){ why = "radius 0";  return NULL; }
		// the icosahedron (its 12 corners on the sphere), wound outward
		const double g = ( 1.0 + sqrt( 5.0 ) ) / 2.0;
		const double c[12][3] = { {-1,g,0},{1,g,0},{-1,-g,0},{1,-g,0},{0,-1,g},{0,1,g},
								  {0,-1,-g},{0,1,-g},{g,0,-1},{g,0,1},{-g,0,-1},{-g,0,1} };
		const int f[20][3] = { {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},{1,5,9},{5,11,4},
							   {11,10,2},{10,7,6},{7,1,8},{3,9,4},{3,4,2},{3,2,6},{3,6,8},
							   {3,8,9},{4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1} };
		for( int i = 0; i < 12; i++ )
			pos.push_back( center + unit( gmVector3( c[i][0], c[i][1], c[i][2] ), gmVector3( 0, 0, 1 ) ) * radius );
		for( int i = 0; i < 20; i++ ){
			Tri t = { { f[i][0], f[i][1], f[i][2] }, 0 };
			const gmVector3 mid = ( pos[t.v[0]] + pos[t.v[1]] + pos[t.v[2]] ) * ( 1.0 / 3.0 );
			if( dot( triCross( pos[t.v[0]], pos[t.v[1]], pos[t.v[2]] ), mid - center ) < 0 )
				std::swap( t.v[1], t.v[2] );
			tris.push_back( t );
		}
	}
	else{
		polygon* poly = (polygon*)s;
		const int nf = poly->getNumFaces();
		if( nf < 1 ){ why = "no faces";  return NULL; }
		mode = poly->getFacePtr( 0 )->getCornerNormals() ? SMOOTH : FLAT;
		// points welded by their exact position, so faces that repeat a corner
		//  rather than share its index still share it here (no cracks)
		map<tuple<double,double,double>, int> weld;
		auto pointId = [&]( const gmVector3& p ){
			auto key = make_tuple( p[0], p[1], p[2] );
			auto it = weld.find( key );
			if( it != weld.end() ) return it->second;
			int id = (int)pos.size();
			pos.push_back( p );
			weld.emplace( key, id );
			return id;
		};
		for( int fi = 0; fi < nf; fi++ ){
			plane* face = poly->getFacePtr( fi );
			const int nv = face->getNumVertices();
			if( nv < 3 ) continue;
			vector<gmVector3> p( nv );
			double size = 0;
			for( int k = 0; k < nv; k++ ) p[k] = face->corner( k );
			for( int k = 0; k < nv; k++ ) size = std::max( size, ( p[k] - p[0] ).length() );
			const gmVector3 fn = face->getNormal();
			faceN.push_back( fn );
			// planar and convex: every corner on the plane, every fan triangle
			//  turning the face's way (a fan over anything else would fold)
			for( int k = 0; k < nv; k++ )
				if( fabs( dot( p[k] - p[0], fn ) ) > 1e-6 * size ){
					why = "face " + to_string( fi ) + " is not planar";  return NULL;
				}
			for( int k = 1; k + 1 < nv; k++ ){
				gmVector3 n = triCross( p[0], p[k], p[k+1] );
				if( n.length() <= 1e-12 * size * size ) continue;	// a corner on a straight side
				if( dot( n, fn ) <= 0 ){ why = "face " + to_string( fi ) + " is not convex";  return NULL; }
				Tri t = { { pointId( p[0] ), pointId( p[k] ), pointId( p[k+1] ) }, (int)faceN.size() - 1 };
				tris.push_back( t );
			}
		}
		if( tris.empty() ){ why = "no faces with area";  return NULL; }
		// flat source: one plane (the relief check)
		if( mode == FLAT ){
			flat = true;
			const gmVector3 n0 = faceN[0];
			const gmVector3 p0 = pos[tris[0].v[0]];
			double size = 0;
			for( const gmVector3& p : pos ) size = std::max( size, ( p - p0 ).length() );
			for( const gmVector3& n : faceN ) if( dot( n, n0 ) < 1 - 1e-9 ) flat = false;
			for( const gmVector3& p : pos ) if( fabs( dot( p - p0, n0 ) ) > 1e-6 * size ) flat = false;
			if( flat ){
				baseNormal = n0;
				for( const Tri& t : tris ) for( int k = 0; k < 3; k++ ) baseT.push_back( pos[t.v[k]] );
			}
		}
	}

	// how each point moves: SMOOTH a normal per point, FLAT the source faces it lies on
	vector<gmVector3> vn;
	vector<vector<int>> onFaces;
	if( mode == SMOOTH ){
		vn.assign( pos.size(), gmVector3( 0, 0, 0 ) );
		for( const Tri& t : tris ){
			gmVector3 n = triCross( pos[t.v[0]], pos[t.v[1]], pos[t.v[2]] );
			for( int k = 0; k < 3; k++ ) vn[t.v[k]] += n;
		}
	}
	else if( mode == FLAT ){
		onFaces.resize( pos.size() );
		for( const Tri& t : tris )
			for( int k = 0; k < 3; k++ ){
				vector<int>& S = onFaces[t.v[k]];
				if( std::find( S.begin(), S.end(), t.face ) == S.end() ) S.push_back( t.face );
			}
		for( auto& S : onFaces ) std::sort( S.begin(), S.end() );
	}

	// the target edge: the pattern's finest feature / 4, widened to the budget
	double area = 0;
	if( isSphere ) area = 4.0 * M_PI * radius * radius;
	else for( const Tri& t : tris ) area += 0.5 * triCross( pos[t.v[0]], pos[t.v[1]], pos[t.v[2]] ).length();
	double L = pt->reliefEdge();
	const double budgetL = sqrt( area / ( 0.21 * double( maxTris ) ) );	// a diced triangle: ~0.21 L^2
	bool widened = false;
	if( !pt->reliefEdgeGiven() && budgetL > L ){ L = budgetL;  widened = true; }
	if( !( L > 0 ) || !std::isfinite( L ) ){ why = "no edge length";  return NULL; }

	// dice: split every edge longer than L at its (shared) midpoint, pass by pass
	const size_t nBase = tris.size();
	const size_t hardCap = std::max( maxTris, (size_t)1 ) * 8;
	int passes = 0;
	for( ; passes < 60; passes++ ){
		unordered_map<uint64_t, int> mid;
		for( const Tri& t : tris )
			for( int k = 0; k < 3; k++ ){
				int a = t.v[k], b = t.v[( k + 1 ) % 3];
				if( ( pos[a] - pos[b] ).length() <= L ) continue;
				uint64_t key = edgeKey( a, b );
				if( mid.count( key ) ) continue;
				gmVector3 p = ( pos[a] + pos[b] ) * 0.5;
				if( isSphere ) p = center + unit( p - center, gmVector3( 0, 0, 1 ) ) * radius;
				int id = (int)pos.size();
				pos.push_back( p );
				if( mode == SMOOTH ) vn.push_back( unit( unit( vn[a], vn[b] ) + unit( vn[b], vn[a] ), gmVector3( 0, 0, 0 ) ) );
				else if( mode == FLAT ){
					vector<int> S;
					std::set_intersection( onFaces[a].begin(), onFaces[a].end(),
										   onFaces[b].begin(), onFaces[b].end(), back_inserter( S ) );
					if( S.empty() ) S.push_back( t.face );		// (an edge's two ends share its face)
					onFaces.push_back( S );
				}
				mid.emplace( key, id );
			}
		if( mid.empty() ) break;
		if( tris.size() > hardCap ){
			cerr << "relief: " << s->name() << ": stopped dicing at " << tris.size() << " triangles (edge "
				 << L << " not reached)" << endl;
			break;
		}
		vector<Tri> next;
		next.reserve( tris.size() * 4 );
		for( const Tri& t : tris ){
			int ms[3], n = 0;
			for( int k = 0; k < 3; k++ ){
				auto it = mid.find( edgeKey( t.v[k], t.v[( k + 1 ) % 3] ) );
				ms[k] = it == mid.end() ? -1 : it->second;
				n += ms[k] >= 0;
			}
			auto push = [&]( int a, int b, int c ){ Tri u = { { a, b, c }, t.face };  next.push_back( u ); };
			const int* v = t.v;
			if( n == 0 ) next.push_back( t );
			else if( n == 3 ){
				push( v[0], ms[0], ms[2] );  push( ms[0], v[1], ms[1] );
				push( ms[2], ms[1], v[2] );  push( ms[0], ms[1], ms[2] );
			}
			else if( n == 1 ){
				int k = ms[0] >= 0 ? 0 : ms[1] >= 0 ? 1 : 2;
				int a = v[k], b = v[( k + 1 ) % 3], c = v[( k + 2 ) % 3];
				push( a, ms[k], c );  push( ms[k], b, c );
			}
			else{
				// edge k = (a, b) kept; (b, c) split at ma, (c, a) at mb; the corner at c
				//  is cut off and the quad a b ma mb split along its shorter diagonal
				int k = ms[0] < 0 ? 0 : ms[1] < 0 ? 1 : 2;
				int a = v[k], b = v[( k + 1 ) % 3], c = v[( k + 2 ) % 3];
				int ma = ms[( k + 1 ) % 3], mb = ms[( k + 2 ) % 3];
				push( mb, ma, c );
				if( ( pos[a] - pos[ma] ).length() <= ( pos[b] - pos[mb] ).length() ){
					push( a, b, ma );  push( a, ma, mb );
				}
				else{
					push( a, b, mb );  push( b, ma, mb );
				}
			}
		}
		tris.swap( next );
	}

	// displace: each point along its direction by the height there
	vector<gmVector3> P( pos.size() );
	for( size_t i = 0; i < pos.size(); i++ ){
		gmVector3 dir;
		if( mode == SPHERE ) dir = unit( pos[i] - center, gmVector3( 0, 0, 1 ) );
		else if( mode == SMOOTH ) dir = unit( vn[i], gmVector3( 0, 0, 0 ) );
		else{
			gmVector3 sum( 0, 0, 0 );
			for( int f : onFaces[i] ) sum += faceN[f];
			dir = unit( sum, faceN[onFaces[i].empty() ? 0 : onFaces[i][0]] );
		}
		P[i] = pos[i] + dir * pt->reliefHeight( s->objectPoint( pos[i], 0.0 ) );
	}

	// the copy: a polygon of triangles, as mesh.cc builds one
	displacedSurface* d = new displacedSurface();
	d->mat = *m;
	d->relief = *pt;
	d->mat.getProcTexture()->clearBump();
	d->objectFrame = s->getObjectFrame();
	d->timeTransform = gmMatrix4::identity();
	d->transformMatrix = gmMatrix4::identity();
	d->edgePoly = NULL;
	d->changesWithTime = false;
	d->deforming = isPoly && ( (polygon*)s )->isDeforming();
	d->flatSource = flat;
	d->baseTris = baseT;
	d->baseN = baseNormal;
	d->edge = L;

	// shading normals: area weighted over the displaced triangles, per point
	//  (sphere, smooth) or per point and source face (flat: hard edges stay hard)
	vector<gmVector3> pn;
	unordered_map<uint64_t, gmVector3> pfn;
	const uint64_t nFaces = std::max<size_t>( faceN.size(), 1 );
	if( mode != FLAT ) pn.assign( P.size(), gmVector3( 0, 0, 0 ) );
	for( const Tri& t : tris ){
		gmVector3 n = triCross( P[t.v[0]], P[t.v[1]], P[t.v[2]] );
		for( int k = 0; k < 3; k++ ){
			if( mode != FLAT ) pn[t.v[k]] += n;
			else pfn[uint64_t( t.v[k] ) * nFaces + t.face] += n;
		}
	}

	d->vertices.reserve( P.size() );
	for( const gmVector3& p : P ) d->vertices.push_back( new gmVector4( p[0], p[1], p[2], 1.0 ) );
	d->polyList.reserve( tris.size() );
	d->cornerNormals.reserve( tris.size() * 3 );	// planes point into it: no reallocation
	size_t degenerate = 0;
	for( const Tri& t : tris ){
		gmVector3 n = triCross( P[t.v[0]], P[t.v[1]], P[t.v[2]] );
		double len = n.length();
		if( !( len > 1e-300 ) ){ degenerate++;  continue; }
		n = n * ( 1.0 / len );
		plane face;
		for( int k = 0; k < 3; k++ ){
			face.addVertex( d->vertices[t.v[k]] );
			face.addIndex( t.v[k] );
		}
		face.setNormal( n );
		size_t base = d->cornerNormals.size();
		for( int k = 0; k < 3; k++ ){
			gmVector3 c = mode != FLAT ? pn[t.v[k]] : pfn[uint64_t( t.v[k] ) * nFaces + t.face];
			d->cornerNormals.push_back( unit( c, n ) );
		}
		face.setCornerNormals( &d->cornerNormals[base] );
		d->polyList.push_back( face );
	}

	double secs = chrono::duration<double>( chrono::steady_clock::now() - t0 ).count();
	cerr << "relief: " << ( isSphere ? "sphere" : mode == SMOOTH ? "smooth mesh" : "polygon" )
		 << " displaced: " << d->polyList.size() << " triangles (from " << nBase << ", " << passes << " passes";
	if( degenerate ) cerr << ", " << degenerate << " degenerate dropped";
	cerr << "), edge " << L << ( pt->reliefEdgeGiven() ? " (displace_edge)" : widened ? " (widened to the budget)" : "" )
		 << ", height +-" << 0.5 * pt->reliefAmplitude() << ", in " << secs << " s" << endl;
	return d;
}
