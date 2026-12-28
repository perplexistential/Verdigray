// *************************************************************************
//    file: mesh.cc
// purpose: begin_mesh parsing and OBJ import; see mesh.h
// *************************************************************************

#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <sys/stat.h>
#include "mesh.h"
#include "clock_log.h"
#include "file_stamp.h"
#include "input_line.h"
#include "parallel.h"
#include "raw_mesh.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wtype-limits"
#define TINYOBJLOADER_IMPLEMENTATION
#include "../third_party/tinyobjloader/tiny_obj_loader.h"
#pragma GCC diagnostic pop

using namespace std;

// `displace`: the mesh as triangles over (vertex, texcoord) pairs, split
//  `levels` times (each triangle into 4 at its edge midpoints), every vertex
//  moved along the area-weighted normal of its file vertex by
//  (height - 0.5) * amount (file units). Written into out_at / out_shapes in
//  tinyobj's form (one shape, no file normals: they are recomputed).
//  False (and nothing written) if the mesh has no texture coordinates.
static bool displaceMesh( const tinyobj::attrib_t& at, const vector<tinyobj::shape_t>& shapes,
		const image_texture& hmap, double amount, int levels, double su, double sv,
		tinyobj::attrib_t& out_at, vector<tinyobj::shape_t>& out_shapes ){
	if( at.texcoords.empty() ) return false;
	const size_t nV = at.vertices.size() / 3;
	auto P = [&]( int i ){ return gmVector3( at.vertices[3*i], at.vertices[3*i+1], at.vertices[3*i+2] ); };
	// area-weighted normals per file vertex (shared across UV seams, so a seam stays closed)
	vector<gmVector3> vn( nV, gmVector3( 0, 0, 0 ) );
	for( const auto& sh : shapes )
		for( size_t i = 0; i + 2 < sh.mesh.indices.size(); i += 3 ){
			int a = sh.mesh.indices[i].vertex_index, b = sh.mesh.indices[i+1].vertex_index,
				c = sh.mesh.indices[i+2].vertex_index;
			gmVector3 n = cross( P(b) - P(a), P(c) - P(a) );
			vn[a] += n; vn[b] += n; vn[c] += n;
		}
	struct V{ gmVector3 p, n; double u, v; };
	vector<V> vs;
	vector<int> tris;
	map<pair<int,int>, int> corner;		// (vertex, texcoord) -> vs index
	for( const auto& sh : shapes )
		for( size_t i = 0; i + 2 < sh.mesh.indices.size(); i += 3 ){
			int id[3];
			bool ok = true;
			for( int k = 0; k < 3; k++ ){
				const tinyobj::index_t& ix = sh.mesh.indices[i+k];
				if( ix.texcoord_index < 0 ){ ok = false; break; }
				auto key = make_pair( ix.vertex_index, ix.texcoord_index );
				auto it = corner.find( key );
				if( it == corner.end() ){
					gmVector3 n = vn[ix.vertex_index];
					double l = n.length();
					vs.push_back( { P( ix.vertex_index ), l > 0 ? n * ( 1.0 / l ) : n,
						at.texcoords[2*ix.texcoord_index], at.texcoords[2*ix.texcoord_index+1] } );
					it = corner.emplace( key, (int)vs.size() - 1 ).first;
				}
				id[k] = it->second;
			}
			if( ok ) tris.insert( tris.end(), id, id + 3 );
		}
	if( tris.empty() ) return false;
	for( int l = 0; l < levels; l++ ){
		map<pair<int,int>, int> mid;
		auto midpoint = [&]( int a, int b ){
			auto key = make_pair( min( a, b ), max( a, b ) );
			auto it = mid.find( key );
			if( it != mid.end() ) return it->second;
			V m{ 0.5 * ( vs[a].p + vs[b].p ), vs[a].n + vs[b].n, 0.5 * ( vs[a].u + vs[b].u ), 0.5 * ( vs[a].v + vs[b].v ) };
			double nl = m.n.length();
			if( nl > 0 ) m.n = m.n * ( 1.0 / nl );
			vs.push_back( m );
			mid.emplace( key, (int)vs.size() - 1 );
			return (int)vs.size() - 1;
		};
		vector<int> next;
		next.reserve( tris.size() * 4 );
		for( size_t i = 0; i < tris.size(); i += 3 ){
			int a = tris[i], b = tris[i+1], c = tris[i+2];
			int ab = midpoint( a, b ), bc = midpoint( b, c ), ca = midpoint( c, a );
			int t[12] = { a, ab, ca,  ab, b, bc,  ca, bc, c,  ab, bc, ca };
			next.insert( next.end(), t, t + 12 );
		}
		tris.swap( next );
	}
	out_at = tinyobj::attrib_t();
	out_at.vertices.reserve( vs.size() * 3 );
	out_at.texcoords.reserve( vs.size() * 2 );
	for( const V& x : vs ){
		gmVector3 p = x.p + x.n * ( amount * ( hmap.height( x.u * su, x.v * sv ) - 0.5 ) );
		for( int k = 0; k < 3; k++ ) out_at.vertices.push_back( (tinyobj::real_t)p[k] );
		out_at.texcoords.push_back( (tinyobj::real_t)x.u );
		out_at.texcoords.push_back( (tinyobj::real_t)x.v );
	}
	out_shapes.assign( 1, tinyobj::shape_t() );
	out_shapes[0].name = "displaced";
	out_shapes[0].mesh.indices.reserve( tris.size() );
	for( int t : tris ){
		tinyobj::index_t ix;
		ix.vertex_index = t;
		ix.normal_index = -1;
		ix.texcoord_index = t;
		out_shapes[0].mesh.indices.push_back( ix );
	}
	return true;
}

bool meshSurface::cacheFiles = false;

// an OBJ file as tinyobjloader parsed it; with meshSurface::cacheFiles kept by path while
//  the file is unchanged on disk (file_stamp.h)
//  or, from a raw points file (raw_mesh.h), the same thing with the shape's one list of faces
struct ObjFile {
	tinyobj::attrib_t attrib;
	shared_ptr<const vector<tinyobj::shape_t>> shapes;
	bool raw = false;		// (without its `shape` a block may not have it)
	string warning;
	filestamp::Stamp stamp;
	mutable unsigned long long frame = 0;	// the last frame that read it
};
static map<string, shared_ptr<const ObjFile>> objFiles;
// a raw shape file: kept while a scene names it, by `deforming` meshes too, whose points alone are read again
struct ShapeFile {
	rawmesh::Shape raw;			// (the corners' lists are given to `faces`)
	shared_ptr<const vector<tinyobj::shape_t>> faces;
	filestamp::Stamp stamp;
	mutable unsigned long long frame = 0;
};
static map<string, shared_ptr<const ShapeFile>> shapeFiles;
static unsigned long long objFrame = 0;

// a frame has been read: files it did not use are let go (a per-frame file that was not
//  marked `deforming` is then kept one frame, not the whole movie)
void meshSurface::endFrame( void ){
	for( auto it = objFiles.begin(); it != objFiles.end(); )
		it = it->second->frame == objFrame ? std::next( it ) : objFiles.erase( it );
	for( auto it = shapeFiles.begin(); it != shapeFiles.end(); )
		it = it->second->frame == objFrame ? std::next( it ) : shapeFiles.erase( it );
	objFrame++;
}

void meshSurface::uses( const string& path ){
	const auto o = objFiles.find( path );
	if( o != objFiles.end() ) o->second->frame = objFrame;
	const auto s = shapeFiles.find( path );
	if( s != shapeFiles.end() ) s->second->frame = objFrame;
}

static shared_ptr<const ShapeFile> readShape( const string& path ){
	const filestamp::Stamp stamp = filestamp::of( path );
	auto it = shapeFiles.find( path );
	if( it != shapeFiles.end() && stamp.exists() && it->second->stamp == stamp ){
		it->second->frame = objFrame;
		return it->second;
	}
	clocklog::In timed( clocklog::filesRead );
	auto f = make_shared<ShapeFile>();
	const string why = rawmesh::read( path, f->raw );
	if( !why.empty() ){
		filestamp::miss( path, why );
		return nullptr;
	}
	auto faces = make_shared<vector<tinyobj::shape_t>>( 1 );
	vector<tinyobj::index_t>& ix = ( *faces )[0].mesh.indices;
	ix.resize( f->raw.v.size() );
	for( size_t i = 0; i < ix.size(); i++ ){
		ix[i].vertex_index = f->raw.v[i];
		ix[i].texcoord_index = f->raw.t.empty() ? -1 : f->raw.t[i];
		ix[i].normal_index = f->raw.n.empty() ? -1 : f->raw.n[i];
	}
	for( vector<int32_t>* v : { &f->raw.v, &f->raw.t, &f->raw.n } ) vector<int32_t>().swap( *v );
	f->faces = faces;
	f->stamp = stamp;
	f->frame = objFrame;
	if( meshSurface::cacheFiles && stamp.exists() ) shapeFiles[path] = f;
	return f;
}

// the one reader: an OBJ text file, or, with a `shape`, the raw points that go with it. Nothing stands in for a file
//  that is not what the block says: filestamp::miss, and nothing is rendered
static shared_ptr<const ObjFile> readObj( const string& path, const string& shapePath, bool keep, bool& cached ){
	auto& files = objFiles;
	cached = false;
	const filestamp::Stamp stamp = filestamp::of( path );
	const bool known = stamp.exists();
	shared_ptr<const ShapeFile> shape;
	if( !shapePath.empty() && !( shape = readShape( shapePath ) ) ) return nullptr;
	if( keep && known ){
		auto it = files.find( path );
		if( it != files.end() && it->second->stamp == stamp && ( shape ? it->second->shapes == shape->faces : !it->second->raw ) ){
			cached = true;
			it->second->frame = objFrame;
			return it->second;
		}
	}
	if( shape ){
		clocklog::In timed( clocklog::filesRead );
		rawmesh::Points p;
		const string why = rawmesh::read( path, shape->raw, shapePath, p );
		if( !why.empty() ){
			filestamp::miss( path, why );
			return nullptr;
		}
		auto f = make_shared<ObjFile>();
		f->attrib.vertices.swap( p.pos );
		f->attrib.normals.swap( p.nrm );
		f->attrib.texcoords = shape->raw.uv;
		f->shapes = shape->faces;
		f->raw = true;
		f->stamp = stamp;
		f->frame = objFrame;
		if( keep && known ) files[path] = f;
		else files.erase( path );
		return f;
	}
	if( rawmesh::isRaw( path ) ){
		filestamp::miss( path, "mesh: raw points or a raw shape; the block needs both: `shape` SHAPE and `file` POINTS" );
		return nullptr;
	}
	clocklog::In timed( clocklog::filesRead );
	tinyobj::ObjReaderConfig cfg;
	cfg.triangulate = true;
	cfg.vertex_color = false;
	tinyobj::ObjReader reader;
	if( !reader.ParseFromFile( path, cfg ) ){
		filestamp::miss( path, "mesh: " + reader.Error() );
		return nullptr;
	}
	auto f = make_shared<ObjFile>();
	f->attrib = std::move( const_cast<tinyobj::attrib_t&>( reader.GetAttrib() ) );		// the reader is ours, and done
	f->shapes = make_shared<const vector<tinyobj::shape_t>>( std::move( const_cast<vector<tinyobj::shape_t>&>( reader.GetShapes() ) ) );
	f->warning = reader.Warning();
	f->stamp = stamp;
	f->frame = objFrame;
	if( keep && known ) files[path] = f;
	else files.erase( path );
	return f;
}

// mray --pack-mesh SHAPE IN.obj POINTS [IN.obj POINTS ..]: text files of one mesh, as this program reads them, into the raw
//  ones (raw_mesh.h), so that the same scene with either draws the same. The shape is the first file's; one that has
//  other faces or texture coordinates is an error, and nothing is left for the scene to find
int packMesh( const string& shapePath, const vector<string>& files ){
	rawmesh::Shape shape;
	vector<string> made;
	auto fail = [&]( const string& path, const string& why ){
		cerr << "--pack-mesh: " << path << ": " << why << endl;
		for( const string& m : made ) remove( m.c_str() );
		return 1;
	};
	if( files.empty() || files.size() % 2 ){ cerr << "--pack-mesh SHAPE IN.obj POINTS [IN.obj POINTS ..]" << endl;  return 1; }
	for( size_t k = 0; k < files.size(); k += 2 ){
		bool cached = false;
		shared_ptr<const ObjFile> obj = readObj( files[k], "", false, cached );
		if( !obj ) return fail( files[k], filestamp::unread.empty() ? "cannot be read" : filestamp::unread.back().why );
		if( !obj->warning.empty() ) cerr << "mesh '" << files[k] << "': " << obj->warning;
		rawmesh::Shape s;
		s.vertices = obj->attrib.vertices.size() / 3;  s.normals = obj->attrib.normals.size() / 3;
		s.uv = obj->attrib.texcoords;
		for( const tinyobj::shape_t& sh : *obj->shapes )
			for( const tinyobj::index_t& ix : sh.mesh.indices ){
				s.v.push_back( ix.vertex_index );
				if( !s.uv.empty() ) s.t.push_back( ix.texcoord_index );
				if( s.normals ) s.n.push_back( ix.normal_index );
			}
		s.id = rawmesh::idOf( s );
		if( k == 0 ){
			made.push_back( shapePath );
			const string why = rawmesh::write( shapePath, s );
			if( !why.empty() ) return fail( shapePath, why );
			shape = std::move( s );
		}
		else if( !( s.id == shape.id ) ) return fail( files[k], "has other faces, texture coordinates or numbers of points than " + files[0] );
		rawmesh::Points p;
		p.pos = obj->attrib.vertices;  p.nrm = obj->attrib.normals;
		made.push_back( files[k+1] );
		const string why = rawmesh::write( files[k+1], shape, p );
		if( !why.empty() ) return fail( files[k+1], why );
	}
	cerr << "--pack-mesh: " << shapePath << ": " << shape.v.size() / 3 << " triangles, " << files.size() / 2 << " points file(s)" << endl;
	return 0;
}

// a triangle's texture edges and their determinant; false if it has no texture coordinates, or no area in them
static bool uvEdges( const tinyobj::index_t* ix, const vector<tinyobj::real_t>& uv, double& du1, double& dv1, double& du2, double& dv2, double& r ){
	for( int k = 0; k < 3; k++ ) if( ix[k].texcoord_index < 0 ) return false;
	const auto *t0 = &uv[2*ix[0].texcoord_index], *t1 = &uv[2*ix[1].texcoord_index], *t2 = &uv[2*ix[2].texcoord_index];
	du1 = t1[0] - t0[0];  dv1 = t1[1] - t0[1];  du2 = t2[0] - t0[0];  dv2 = t2[1] - t0[1];
	r = du1 * dv2 - du2 * dv1;
	return fabs( r ) > 1e-20;
}

// all that a mesh's faces alone decide, whatever its points are (mrt-195): kept with the mesh from frame to frame
//  while its raw `shape` is the same one
struct MeshTopology {
	shared_ptr<const vector<tinyobj::shape_t>> faces;	// whose it is
	size_t tris = 0;
	vector<tinyobj::index_t> row;		// the corners of all shapes in a row, if there are several
	vector<size_t> fanAt;				// a vertex's first entry in fan (computed normals)
	vector<int> fan;					// the triangles round each vertex
	vector<int> groupOf;				// tangents: a corner's (vertex, texcoord) pair, by number
	vector<size_t> groupAt;				// a pair's first entry in groupTri
	vector<int> groupTri;				// the triangles that add to it, in their order (one with two such corners: twice)
	vector<char> area;					// which triangles had an area when the faces were laid out
	vector<int> faceTri;				// a face's triangle
	vector<long> tangentAt;				// a face's place in cornerTangents, or -1

	size_t groups( void ) const { return groupAt.empty() ? 0 : groupAt.size() - 1; }
	const tinyobj::index_t* index( const vector<tinyobj::shape_t>& shapes ) const { return shapes.size() == 1 ? shapes[0].mesh.indices.data() : row.data(); }
	void flatten( const vector<tinyobj::shape_t>& shapes ){
		if( tris ) return;
		if( shapes.size() != 1 ) for( const auto& sh : shapes ) row.insert( row.end(), sh.mesh.indices.begin(), sh.mesh.indices.end() );
		tris = ( shapes.size() == 1 ? shapes[0].mesh.indices.size() : row.size() ) / 3;
		start = index( shapes );
	}
	void buildFans( size_t nV ){
		if( !fan.empty() ) return;
		fanAt.assign( nV + 1, 0 );
		for( size_t i = 0; i < 3 * tris; i++ ) fanAt[start[i].vertex_index + 1]++;
		for( size_t v = 0; v < nV; v++ ) fanAt[v+1] += fanAt[v];
		fan.resize( 3 * tris );
		vector<size_t> next( fanAt.begin(), fanAt.end() - 1 );
		for( size_t i = 0; i < 3 * tris; i++ ) fan[next[start[i].vertex_index]++] = (int)( i / 3 );
	}
	void buildTangents( const vector<tinyobj::real_t>& uv ){
		if( !groupOf.empty() ) return;
		groupOf.assign( 3 * tris, -1 );
		unordered_map<long long, int> number;
		vector<size_t> many;
		for( size_t t = 0; t < tris; t++ ){
			double a, b, c, d, r;
			if( !uvEdges( start + 3 * t, uv, a, b, c, d, r ) ) continue;
			for( size_t i = 3 * t; i < 3 * t + 3; i++ ){
				const auto it = number.emplace( (long long)start[i].vertex_index * 4294967296LL + start[i].texcoord_index, (int)many.size() ).first;
				if( it->second == (int)many.size() ) many.push_back( 0 );
				groupOf[i] = it->second;
				many[it->second]++;
			}
		}
		groupAt.assign( many.size() + 1, 0 );
		for( size_t g = 0; g < many.size(); g++ ) groupAt[g+1] = groupAt[g] + many[g];
		groupTri.resize( groupAt.back() );
		vector<size_t> next( groupAt.begin(), groupAt.end() - 1 );
		for( size_t i = 0; i < 3 * tris; i++ ) if( groupOf[i] >= 0 ) groupTri[next[groupOf[i]]++] = (int)( i / 3 );
	}
	private:
		const tinyobj::index_t* start = nullptr;	// index()
};

void meshSurface::clearFaces( void ){
	polyList.clear();
	for( gmVector4* v : vertices ) delete v;
	vertices.clear();
	cornerNormals.clear();
	cornerUVs.clear();
	cornerTangents.clear();
}

void meshSurface::read( std::istream& ins ){
	// an object may be read again (mray --sequence): its faces are then filled anew where the block has the same raw
	//  shape, and made anew where not. Else nothing of what it was stays: `had` is given up on every way out
	const shared_ptr<MeshTopology> had = std::move( topology );
	topology = nullptr;
	struct Leave { meshSurface* m;  bool made = false;  ~Leave(){ if( !made ) m->clearFaces(); } } leave{ this };
	string cmd, path, shapePath;
	string dispPath;
	vector<string> keyFiles;		// motion_file: the shape at shutter keys 1..
	vector<gmMatrix4> keyMats;		// motion_transform: time matrices at keys 1..
	bool seen_end_tag = false, seen_mat = false, recenter = false, smooth = true;
	double crease = 30.0;		// degrees (mrt-202)
	double scale = 1, dispAmount = 0;
	int subdivide = 6;
	gmVector3 rot( 0, 0, 0 ), trans( 0, 0, 0 );

	mat = material();
	timeTransform = gmMatrix4::identity();
	transformMatrix = gmMatrix4::identity();
	edgePoly = NULL;
	deforming = false;
	changesWithTime = false;
	motion.clear();
	motionTurns = false;
	vertexKeys = 0;
	keyStride = normalStride = 0;
	normalBase = NULL;
	mesh = true;

	while( !ins.eof() && !seen_end_tag ){
		ins >> cmd;
		if( cmd == "#" )
			ins.ignore( numeric_limits<int>::max(), '\n' );
		else if( cmd == end_tag() )
			seen_end_tag = true;
		else if( cmd == "file" ){
			ins >> path;
			if( path.size() >= 2 && path.front() == '"' && path.back() == '"' )
				path = path.substr( 1, path.size() - 2 );
		}
		else if( cmd == "shape" ){
			ins >> shapePath;
			if( shapePath.size() >= 2 && shapePath.front() == '"' && shapePath.back() == '"' )
				shapePath = shapePath.substr( 1, shapePath.size() - 2 );
		}
		else if( cmd == "scale" )     ins >> scale;
		else if( cmd == "rotate" )    ins >> rot[0] >> rot[1] >> rot[2];
		else if( cmd == "translate" ) ins >> trans[0] >> trans[1] >> trans[2];
		else if( cmd == "recenter" )  recenter = true;
		else if( cmd == "deforming" ) deforming = true;
		else if( cmd == "motion_file" ){
			string k;
			ins >> k;
			if( k.size() >= 2 && k.front() == '"' && k.back() == '"' )
				k = k.substr( 1, k.size() - 2 );
			if( !k.empty() ) keyFiles.push_back( k );
		}
		else if( cmd == "time_xform" ){
			ins >> timeTransform;
			changesWithTime = true;
		}
		else if( cmd == "motion_transform" ){
			gmMatrix4 M;
			ins >> M;
			if( ins ) keyMats.push_back( M );
		}
		else if( cmd == "smooth" ){ int s; ins >> s; smooth = ( s != 0 ); }
		else if( cmd == "crease" ) ins >> crease;
		else if( cmd == "displace" ){
			ins >> dispPath >> dispAmount;
			if( dispPath.size() >= 2 && dispPath.front() == '"' && dispPath.back() == '"' )
				dispPath = dispPath.substr( 1, dispPath.size() - 2 );
		}
		else if( cmd == "subdivide" ){
			ins >> subdivide;
			if( subdivide < 0 || subdivide > 10 ){
				cerr << "begin_mesh: subdivide must be 0..10 (each level is 4x the triangles); using 6" << endl;
				subdivide = 6;
			}
		}
		else if( cmd == "begin_material" ){
			mat.read( ins );
			seen_mat = true;
		}
		recoverBadNumber( ins, "begin_mesh", cmd );
	}
	if( !seen_end_tag || path.empty() || !seen_mat ){
		cerr << "Error reading begin_mesh: missing" << ( seen_end_tag ? "" : " end_mesh" )
			 << ( path.empty() ? " file" : "" ) << ( seen_mat ? "" : " begin_material" )
			 << "; the mesh is dropped" << endl;
		return;
	}
	if( mat.hasEdges() )
		cerr << "warning: begin_mesh does not support edge lines; ignored" << endl;
	const size_t MAX_KEYS = 128;	// Embree takes at most 129 time steps (surface_t::setMotion)
	if( keyFiles.size() > MAX_KEYS ){
		cerr << "begin_mesh: more than " << MAX_KEYS << " motion_file keys: the rest are ignored" << endl;
		keyFiles.resize( MAX_KEYS );
	}
	if( !keyFiles.empty() && ( changesWithTime || !keyMats.empty() ) ){
		cerr << "begin_mesh: motion_file given: time_xform / motion_transform ignored" << endl;
		changesWithTime = false;
		keyMats.clear();
	}

	auto t0 = chrono::steady_clock::now();
	clocklog::In timedAll( clocklog::meshesMade );

	bool cached = false;
	shared_ptr<const ObjFile> obj = readObj( path, shapePath, cacheFiles && !deforming, cached );
	if( !obj )
		return;
	if( !obj->warning.empty() && !cached )
		cerr << "mesh '" << path << "': " << obj->warning;
	// `displace`: a finer, moved copy of the mesh stands in for the file's
	tinyobj::attrib_t dispAt;
	vector<tinyobj::shape_t> dispShapes;
	bool displaced = false;
	if( !dispPath.empty() ){
		auto dmap = image_texture::load( dispPath );
		if( !dmap )
			cerr << "begin_mesh: displace map not read; the mesh is not displaced" << endl;
		else if( !( displaced = displaceMesh( obj->attrib, *obj->shapes, *dmap,
				dispAmount / scale, subdivide, mat.getUScale(), mat.getVScale(), dispAt, dispShapes ) ) )
			cerr << "begin_mesh: displace needs texture coordinates (OBJ vt); the mesh is not displaced" << endl;
		if( displaced && !smooth )
			cerr << "begin_mesh: displace with smooth 0: the relief is shaded as flat facets" << endl;
	}
	const tinyobj::attrib_t& at = displaced ? dispAt : obj->attrib;
	const vector<tinyobj::shape_t>& shapes = displaced ? dispShapes : *obj->shapes;
	const size_t nV = at.vertices.size() / 3;

	// motion_file: the same mesh (vertex count and faces) at the later shutter keys,
	//  displaced as key 0 is; any key that does not match drops them all
	//  Faces are matched by count, the corners by key 0's vertex indices: tinyobjloader splits a
	//  quad on its shorter diagonal, so a key's own split may differ (then its normals are
	//  computed, as its normal indices follow its own split; displaced, it is dropped: the
	//  subdivision's new vertices follow the split)
	struct Key { shared_ptr<const ObjFile> obj; tinyobj::attrib_t dispAt; vector<tinyobj::shape_t> dispShapes;
		bool sameCorners = true; };
	vector<Key> keys( keyFiles.size() );
	auto keyAttrib = [&]( const Key& k ) -> const tinyobj::attrib_t& { return displaced ? k.dispAt : k.obj->attrib; };
	auto keyShapes = [&]( const Key& k ) -> const vector<tinyobj::shape_t>& { return displaced ? k.dispShapes : *k.obj->shapes; };
	for( size_t k = 0; k < keyFiles.size(); k++ ){
		bool kc = false;
		keys[k].obj = readObj( keyFiles[k], shapePath, cacheFiles && !deforming, kc );
		string why;
		if( !keys[k].obj ) why = "not read";
		else if( displaced ){
			auto dmap = image_texture::load( dispPath );
			if( !dmap || !displaceMesh( keys[k].obj->attrib, *keys[k].obj->shapes, *dmap, dispAmount / scale, subdivide,
					mat.getUScale(), mat.getVScale(), keys[k].dispAt, keys[k].dispShapes ) )
				why = "not displaced";
		}
		if( why.empty() ){
			const tinyobj::attrib_t& ka = keyAttrib( keys[k] );
			const vector<tinyobj::shape_t>& ks = keyShapes( keys[k] );
			bool same = ka.vertices.size() == at.vertices.size() && ks.size() == shapes.size();
			for( size_t i = 0; same && i < ks.size(); i++ ){
				same = ks[i].mesh.indices.size() == shapes[i].mesh.indices.size();
				for( size_t j = 0; &ks != &shapes && same && keys[k].sameCorners && j < ks[i].mesh.indices.size(); j++ )
					keys[k].sameCorners = ks[i].mesh.indices[j].vertex_index == shapes[i].mesh.indices[j].vertex_index;
			}
			if( !same ) why = "has other vertices or faces than the file";
			else if( !keys[k].sameCorners && displaced )
				why = "splits its quads on other diagonals than the file (displaced: its subdivision differs)";
		}
		if( !why.empty() ){
			cerr << "begin_mesh: motion_file '" << keyFiles[k] << "' " << why
				 << "; the mesh is not motion blurred" << endl;
			keys.clear();
			break;
		}
	}

	// world-space positions: scale, rotate x then y then z, (recenter), translate
	double rx = rot[0] * M_PI / 180, ry = rot[1] * M_PI / 180, rz = rot[2] * M_PI / 180;
	const double crx = cos( rx ), srx = sin( rx ), cry = cos( ry ), sry = sin( ry ), crz = cos( rz ), srz = sin( rz );
	auto xform = [&]( double x, double y, double z ){
		x *= scale; y *= scale; z *= scale;
		double y1 = y*crx - z*srx, z1 = y*srx + z*crx; y = y1; z = z1;
		double x2 = x*cry + z*sry, z2 = -x*sry + z*cry; x = x2; z = z2;
		double x3 = x*crz - y*srz, y3 = x*srz + y*crz; x = x3; y = y3;
		return gmVector3( x, y, z );
	};
	if( nV == 0 ){
		cerr << "Error: mesh '" << path << "' has no vertices; the mesh is dropped" << endl;
		return;
	}
	vector<gmVector3> pos( nV );
	gmVector3 lo( 1e300, 1e300, 1e300 ), hi( -1e300, -1e300, -1e300 );
	{
		vector<gmVector3> los( parallel::parts( nV ), lo ), his( los.size(), hi );
		parallel::loop( nV, [&]( size_t from, size_t to, int part ){
			for( size_t i = from; i < to; i++ ){
				pos[i] = xform( at.vertices[3*i], at.vertices[3*i+1], at.vertices[3*i+2] );
				for( int a = 0; a < 3; a++ ){
					los[part][a] = min( los[part][a], pos[i][a] );
					his[part][a] = max( his[part][a], pos[i][a] );
				}
			}
		} );
		for( size_t p = 0; p < los.size(); p++ ) for( int a = 0; a < 3; a++ ){ lo[a] = min( lo[a], los[p][a] );  hi[a] = max( hi[a], his[p][a] ); }
	}
	gmVector3 shift = trans - ( recenter ? 0.5 * ( lo + hi ) : gmVector3( 0, 0, 0 ) );
	parallel::loop( nV, [&]( size_t from, size_t to, int ){ for( size_t i = from; i < to; i++ ) pos[i] += shift; } );
	lo += shift;
	hi += shift;
	// the keys placed as key 0 is (its recenter shift, so they move relative to it)
	const size_t K = keys.empty() ? 0 : keys.size() + 1;
	vector< vector<gmVector3> > kpos( K );
	for( size_t k = 1; k < K; k++ ){
		const tinyobj::attrib_t& ka = keyAttrib( keys[k-1] );
		kpos[k].resize( nV );
		parallel::loop( nV, [&]( size_t from, size_t to, int ){
			for( size_t i = from; i < to; i++ ) kpos[k][i] = xform( ka.vertices[3*i], ka.vertices[3*i+1], ka.vertices[3*i+2] ) + shift;
		} );
	}

	// object frame (stippling): world -> the file's orientation, in world
	//  units (rotation and shift undone, scale kept): row i = the rotated
	//  axis e_i, so objectFrame * p = R^T (p - shift)
	{
		gmVector3 axis[3] = { xform( 1, 0, 0 ), xform( 0, 1, 0 ), xform( 0, 0, 1 ) };
		objectFrame = gmMatrix4::identity();
		for( int i = 0; i < 3; i++ ){
			gmVector3 a = axis[i] * ( 1.0 / scale );
			for( int j = 0; j < 3; j++ ) objectFrame[i][j] = a[j];
			objectFrame[i][3] = -dot( a, shift );
		}
	}

	// the file's normals take the same rotation (no scale), else compute them
	//  per vertex, area weighted
	const bool fileNormals = smooth && !at.normals.empty();
	const bool ownNormals = smooth && !fileNormals;
	// the keys' corner normals as key 0's: the key file's own normals, else computed
	//  from its positions (also when the file has none: then all keys compute them)
	vector<char> keyOwn( K, 0 );
	bool fans = ownNormals;
	if( smooth )
		for( size_t k = 1; k < K; k++ ){
			if( fileNormals && !keyAttrib( keys[k-1] ).normals.empty() && keys[k-1].sameCorners ) continue;
			keyOwn[k] = 1;
			fans = true;
		}
	// UVs only when the material uses them; tangents only for a normal map
	const bool wantUV = mat.usesUVs() && !at.texcoords.empty();
	const bool wantTangents = wantUV && mat.getNormalMap();
	if( mat.usesUVs() && at.texcoords.empty() )
		cerr << "begin_mesh: '" << path << "' has no texture coordinates (vt); texture_map / normal_map unused" << endl;

	// what hangs on the faces alone (MeshTopology): of a raw `shape` the last frame's, if this object had it
	const shared_ptr<const vector<tinyobj::shape_t>> faceList = displaced ? nullptr : obj->shapes;
	shared_ptr<MeshTopology> topo = had && had->faces && had->faces == faceList ? had : nullptr;
	const bool sameFaces = topo != nullptr;
	if( !topo ) topo = make_shared<MeshTopology>();
	topo->faces = faceList;
	topo->flatten( shapes );
	if( fans ) topo->buildFans( nV );
	if( wantTangents ) topo->buildTangents( at.texcoords );
	const MeshTopology& M = *topo;
	const tinyobj::index_t* const ix0 = M.index( shapes );
	const size_t nTris = M.tris;
	// a key file with corners of its own order: its normal numbers follow it
	vector<vector<tinyobj::index_t>> keyIndex( K );
	for( size_t k = 1; k < K; k++ )
		if( keys[k-1].sameCorners && &keyShapes( keys[k-1] ) != &shapes )
			for( const auto& sh : keyShapes( keys[k-1] ) ) keyIndex[k].insert( keyIndex[k].end(), sh.mesh.indices.begin(), sh.mesh.indices.end() );

	// mrt-202: a corner's normal is the mean of the faces round its vertex that turn from the corner's own by no more
	//  than `crease` degrees; past it the edge is sharp. Averaged over a sharp edge (a tube's side and its cap) the
	//  normals leaned far from both faces, and grazing light left the metal many times stronger than it came. Not for a
	//  displaced mesh: its small steep faces are one relief. The keys of a moving mesh are creased as key 0 is
	vector<gmVector3> triN;		// unit, key 0
	const double creaseCos = displaced || crease >= 180.0 ? -2.0 : cos( ( crease + 0.01 ) * M_PI / 180.0 );		// (a 12-sided tube turns by 30 itself)
	auto vertexOf = [&]( size_t t, int k ){ return ix0[3*t+k].vertex_index; };
	if( fans ){
		triN.resize( nTris );
		parallel::loop( nTris, [&]( size_t from, size_t to, int ){
			for( size_t t = from; t < to; t++ ){
				gmVector3 n = cross( pos[vertexOf( t, 1 )] - pos[vertexOf( t, 0 )], pos[vertexOf( t, 2 )] - pos[vertexOf( t, 0 )] );
				const double l = n.length();
				triN[t] = l > 1e-300 ? n * ( 1.0 / l ) : gmVector3( 0, 0, 0 );
			}
		} );
	}
	// the sum at corner k of triangle t (its index in all shapes), from the positions q; not normalised
	auto meanNormal = [&]( const vector<gmVector3>& q, size_t t, int k ){
		gmVector3 sum( 0, 0, 0 );
		const int v = vertexOf( t, k );
		const bool flat = triN[t].length() < 0.5;		// (no area: no side of its own)
		for( size_t i = M.fanAt[v]; i < M.fanAt[v+1]; i++ ){
			const int f = M.fan[i];
			if( !flat && dot( triN[t], triN[f] ) < creaseCos ) continue;
			sum += cross( q[vertexOf( f, 1 )] - q[vertexOf( f, 0 )], q[vertexOf( f, 2 )] - q[vertexOf( f, 0 )] );	// length = 2 * area
		}
		return sum;
	};
	auto fileNormal = [&]( int ni ){
		gmVector3 n = xform( at.normals[3*ni], at.normals[3*ni+1], at.normals[3*ni+2] );
		double len = n.length();
		return len > 0 ? n * ( 1.0 / len ) : n;		// xform scaled it; renormalise
	};
	auto keyCornerNormal = [&]( size_t k, size_t t, int corner, const gmVector3& n ){
		const tinyobj::attrib_t& ka = keyAttrib( keys[k-1] );
		const tinyobj::index_t& ix = ( keyIndex[k].empty() ? ix0 : keyIndex[k].data() )[3*t+corner];
		gmVector3 c;
		if( !keyOwn[k] && ix.normal_index >= 0 && 3 * (size_t)ix.normal_index + 2 < ka.normals.size() ){
			c = xform( ka.normals[3*ix.normal_index], ka.normals[3*ix.normal_index+1], ka.normals[3*ix.normal_index+2] );
			double cl = c.length();
			c = cl > 0 ? c * ( 1.0 / cl ) : n;
		}
		else if( keyOwn[k] ){
			c = meanNormal( kpos[k], t, corner );
			double cl = c.length();
			c = cl > 0 ? c * ( 1.0 / cl ) : n;
		}
		else
			c = n;
		return c;
	};

	// the face's dP/du and dP/dv from its UVs (Lengyel, "Computing tangent space
	//  basis vectors for an arbitrary mesh", 2001); false if the UVs are degenerate
	auto faceTangent = [&]( const tinyobj::index_t* ix, gmVector3& T, gmVector3& B ){
		double du1, dv1, du2, dv2, r;
		if( !uvEdges( ix, at.texcoords, du1, dv1, du2, dv2, r ) ) return false;
		gmVector3 e1 = pos[ix[1].vertex_index] - pos[ix[0].vertex_index],
				  e2 = pos[ix[2].vertex_index] - pos[ix[0].vertex_index];
		T = ( e1 * dv2 - e2 * dv1 ) * ( 1.0 / r );
		B = ( e2 * du1 - e1 * du2 ) * ( 1.0 / r );
		return true;
	};
	// tangents summed per (vertex, texcoord), so faces sharing a corner agree
	vector<gmVector3> groupT;
	if( wantTangents ){
		groupT.resize( M.groups() );
		parallel::loop( M.groups(), [&]( size_t from, size_t to, int ){
			for( size_t g = from; g < to; g++ ){
				gmVector3 sum( 0, 0, 0 ), T, B;
				for( size_t i = M.groupAt[g]; i < M.groupAt[g+1]; i++ )
					if( faceTangent( ix0 + 3 * (size_t)M.groupTri[i], T, B ) ) sum += T;
				groupT[g] = sum;
			}
		} );
	}

	// the triangles with an area, and their normals; the same convention as begin_poly: (p2-p1) x (p0-p1)
	vector<gmVector3> faceN( nTris );
	vector<char> area( nTris );
	parallel::loop( nTris, [&]( size_t from, size_t to, int ){
		for( size_t t = from; t < to; t++ ){
			const gmVector3 &p0 = pos[vertexOf( t, 0 )], &p1 = pos[vertexOf( t, 1 )], &p2 = pos[vertexOf( t, 2 )];
			gmVector3 n = cross( p2 - p1, p0 - p1 );
			double len = n.length();
			area[t] = len > 1e-300;
			if( area[t] ) faceN[t] = n * ( 1.0 / len );		// (operator/ asserts on tiny divisors)
		}
	} );

	// laid out once: the faces, and the places of their numbers. A later frame of the same faces only fills them again
	const bool refill = sameFaces && M.area == area && polyList.size() && vertices.size() == nV && layout.keys == (int)K
		&& layout.smooth == smooth && layout.uv == wantUV && layout.tangents == wantTangents;
	if( !refill ){
		clearFaces();
		layout.keys = (int)K;  layout.smooth = smooth;  layout.uv = wantUV;  layout.tangents = wantTangents;
		topo->area = area;
		topo->faceTri.clear();
		for( size_t t = 0; t < nTris; t++ ) if( area[t] ) topo->faceTri.push_back( (int)t );
		const size_t F = topo->faceTri.size();
		vertices.reserve( nV );
		for( size_t i = 0; i < nV; i++ ) vertices.push_back( new gmVector4( 0, 0, 0, 1.0 ) );
		cornerNormals.resize( smooth ? F * 3 : 0 );
		topo->tangentAt.assign( F, -1 );
		vector<size_t> uvFace;
		size_t tans = 0;
		for( size_t f = 0; wantUV && f < F; f++ ){
			const tinyobj::index_t* ix = ix0 + 3 * (size_t)M.faceTri[f];
			if( ix[0].texcoord_index < 0 || ix[1].texcoord_index < 0 || ix[2].texcoord_index < 0 ) continue;
			uvFace.push_back( f );
			double du1, dv1, du2, dv2, r;
			if( wantTangents && uvEdges( ix, at.texcoords, du1, dv1, du2, dv2, r ) ) topo->tangentAt[f] = (long)( 3 * tans++ );
		}
		cornerUVs.resize( uvFace.size() * 6 );
		cornerTangents.resize( tans * 3 );
		polyList.resize( F );
		for( size_t f = 0; f < F; f++ ){
			const tinyobj::index_t* ix = ix0 + 3 * (size_t)M.faceTri[f];
			for( int k = 0; k < 3; k++ ){
				polyList[f].addVertex( vertices[ix[k].vertex_index] );
				polyList[f].addIndex( ix[k].vertex_index );
			}
			if( smooth ) polyList[f].setCornerNormals( &cornerNormals[3 * f] );
		}
		for( size_t u = 0; u < uvFace.size(); u++ ){
			const tinyobj::index_t* ix = ix0 + 3 * (size_t)M.faceTri[uvFace[u]];
			for( int k = 0; k < 3; k++ ){
				cornerUVs[6 * u + 2 * k] = at.texcoords[2*ix[k].texcoord_index];
				cornerUVs[6 * u + 2 * k + 1] = at.texcoords[2*ix[k].texcoord_index+1];
			}
			polyList[uvFace[u]].setCornerUVs( &cornerUVs[6 * u] );
		}
	}
	const size_t F = polyList.size(), degenerate = nTris - F;
	if( K > 1 ){
		vertexKeys = (int)K;
		keyStride = nV;
		keyPos.resize( K * nV );
		if( smooth ){
			normalStride = cornerNormals.size();
			normalBase = cornerNormals.data();
			keyNormals.resize( K * normalStride );
		}
	}
	parallel::loop( nV, [&]( size_t from, size_t to, int ){
		for( size_t i = from; i < to; i++ ){
			*vertices[i] = gmVector4( pos[i][0], pos[i][1], pos[i][2], 1.0 );
			for( size_t k = 0; K > 1 && k < K; k++ ) keyPos[k * nV + i] = k ? kpos[k][i] : pos[i];
		}
	} );
	const double leanCos = cos( 30.0 * M_PI / 180.0 );
	vector<size_t> leans( parallel::parts( F ), 0 );
	parallel::loop( F, [&]( size_t from, size_t to, int part ){
		for( size_t f = from; f < to; f++ ){
			const size_t t = M.faceTri[f];
			const tinyobj::index_t* ix = ix0 + 3 * t;
			const gmVector3 n = faceN[t];
			plane& face = polyList[f];
			face.setNormal( n );
			if( smooth ){
				bool lean = false;
				for( int k = 0; k < 3; k++ ){
					gmVector3 c;
					if( fileNormals && ix[k].normal_index >= 0 )
						c = fileNormal( ix[k].normal_index );
					else if( ownNormals ){
						c = meanNormal( pos, t, k );
						double cl = c.length();
						c = cl > 0 ? c * ( 1.0 / cl ) : n;
					}
					else
						c = n;
					cornerNormals[3 * f + k] = c;
					if( fabs( dot( c, n ) ) < leanCos ) lean = true;
				}
				if( lean ) leans[part]++;
				for( size_t k = 1; k < K; k++ ){
					const gmVector3* q = kpos[k].data();
					gmVector3 nk = cross( q[ix[2].vertex_index] - q[ix[1].vertex_index], q[ix[0].vertex_index] - q[ix[1].vertex_index] );
					double nl = nk.length();
					nk = nl > 1e-300 ? nk * ( 1.0 / nl ) : n;
					for( int c = 0; c < 3; c++ ) keyNormals[k * normalStride + 3 * f + c] = keyCornerNormal( k, t, c, nk );
				}
				for( int c = 0; K > 1 && c < 3; c++ ) keyNormals[3 * f + c] = cornerNormals[3 * f + c];
			}
			gmVector3 T, B;
			if( wantTangents && M.tangentAt[f] >= 0 && faceTangent( ix, T, B ) ){
				gmVector3* out = &cornerTangents[M.tangentAt[f]];
				double sign = dot( cross( n, T ), B ) < 0.0 ? -1.0 : 1.0;
				for( int k = 0; k < 3; k++ ){
					gmVector3 c = smooth ? cornerNormals[3 * f + k] : n;
					gmVector3 v = groupT[M.groupOf[3 * t + k]];
					v = v - c * dot( v, c );		// Gram-Schmidt against the corner normal
					double tl = v.length();
					if( !( tl > 1e-20 ) ){ v = T - n * dot( T, n ); tl = v.length(); }
					out[k] = tl > 1e-20 ? v * ( 1.0 / tl ) : v;
				}
				face.setCornerTangents( out, sign );
			}
		}
	} );
	size_t leaning = 0;
	for( size_t l : leans ) leaning += l;
	topology = faceList && !shapePath.empty() ? topo : nullptr;		// (text files have new faces each time they are read)
	// time_xform / motion_transform: time matrices over the placed mesh (a mesh has no
	//  `transform`: motion_transform M is the matrix that moves it at that key). Its face
	//  and corner normals turn with it either way (plane::intersectAt)
	leave.made = true;
	if( K < 2 ) keyPos.clear();
	if( K < 2 || !smooth ) keyNormals.clear();
	setMotion( keyMats );
	if( changesWithTime ) motionTurns = true;
	if( movesWithTime() ) mat.setMovingMesh( true );

	double secs = chrono::duration<double>( chrono::steady_clock::now() - t0 ).count();
	cerr << "mesh '" << path << "': " << polyList.size() << " triangles";
	if( deforming ) cerr << " (deforming)";
	if( vertexKeys > 1 ) cerr << " (" << vertexKeys << " shutter keys)";
	else if( changesWithTime ) cerr << " (moving: " << numTimeKeys() << " shutter keys)";
	if( cached ) cerr << " (file parsed before)";
	if( refill ) cerr << " (its faces kept)";
	if( degenerate ) cerr << " (" << degenerate << " degenerate dropped)";
	if( displaced ) cerr << ", displaced (subdivide " << subdivide << ", amount " << dispAmount << ")";
	if( wantUV ) cerr << ", UVs" << ( wantTangents ? " + tangents" : "" );
	cerr << ", " << nV << " vertices, " << ( smooth ? ( fileNormals ? "file normals" : "computed normals" ) : "flat" )
		 << "; world bbox (" << lo[0] << " " << lo[1] << " " << lo[2] << ") to ("
		 << hi[0] << " " << hi[1] << " " << hi[2] << "); loaded in " << secs << " s" << endl;
	if( leaning && fileNormals )
		cerr << "warning: mesh '" << path << "': " << leaning << " of " << polyList.size() << " faces have a normal in the file that leans over 30 degrees"
			" from the face: averaged over a sharp edge? Light that grazes such a face comes out too strong" << endl;
}
