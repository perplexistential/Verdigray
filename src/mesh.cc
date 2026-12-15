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
#include "input_line.h"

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
//  the file's size and modification time stay the same (mesh.h)
struct ObjFile {
	tinyobj::attrib_t attrib;
	vector<tinyobj::shape_t> shapes;
	string warning;
	long long size = -1, mtime = -1;
	mutable unsigned long long frame = 0;	// the last frame that read it
};
static map<string, shared_ptr<const ObjFile>> objFiles;
static unsigned long long objFrame = 0;

// a frame has been read: files it did not use are let go (a per-frame file that was not
//  marked `deforming` is then kept one frame, not the whole movie)
void meshSurface::endFrame( void ){
	for( auto it = objFiles.begin(); it != objFiles.end(); )
		it = it->second->frame == objFrame ? std::next( it ) : objFiles.erase( it );
	objFrame++;
}

static shared_ptr<const ObjFile> readObj( const string& path, bool keep, bool& cached ){
	auto& files = objFiles;
	cached = false;
	struct stat st;
	const bool known = stat( path.c_str(), &st ) == 0;
	const long long size = known ? (long long)st.st_size : -1;
	const long long mtime = known ? (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec : -1;
	if( keep && known ){
		auto it = files.find( path );
		if( it != files.end() && it->second->size == size && it->second->mtime == mtime ){
			cached = true;
			it->second->frame = objFrame;
			return it->second;
		}
	}
	tinyobj::ObjReaderConfig cfg;
	cfg.triangulate = true;
	cfg.vertex_color = false;
	tinyobj::ObjReader reader;
	if( !reader.ParseFromFile( path, cfg ) ){
		cerr << "Error reading mesh '" << path << "': " << reader.Error() << "; the mesh is dropped" << endl;
		return nullptr;
	}
	auto f = make_shared<ObjFile>();
	f->attrib = std::move( const_cast<tinyobj::attrib_t&>( reader.GetAttrib() ) );		// the reader is ours, and done
	f->shapes = std::move( const_cast<vector<tinyobj::shape_t>&>( reader.GetShapes() ) );
	f->warning = reader.Warning();
	f->size = size;
	f->mtime = mtime;
	f->frame = objFrame;
	if( keep && known ) files[path] = f;
	else files.erase( path );
	return f;
}

void meshSurface::read( std::istream& ins ){
	string cmd, path;
	string dispPath;
	vector<string> keyFiles;		// motion_file: the shape at shutter keys 1..
	vector<gmMatrix4> keyMats;		// motion_transform: time matrices at keys 1..
	bool seen_end_tag = false, seen_mat = false, recenter = false, smooth = true;
	double scale = 1, dispAmount = 0;
	int subdivide = 6;
	gmVector3 rot( 0, 0, 0 ), trans( 0, 0, 0 );

	mat = material();
	timeTransform = gmMatrix4::identity();
	transformMatrix = gmMatrix4::identity();
	edgePoly = NULL;
	changesWithTime = false;
	motion.clear();
	motionTurns = false;
	vertexKeys = 0;
	keyPos.clear();
	keyNormals.clear();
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

	bool cached = false;
	shared_ptr<const ObjFile> obj = readObj( path, cacheFiles && !deforming, cached );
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
		else if( !( displaced = displaceMesh( obj->attrib, obj->shapes, *dmap,
				dispAmount / scale, subdivide, mat.getUScale(), mat.getVScale(), dispAt, dispShapes ) ) )
			cerr << "begin_mesh: displace needs texture coordinates (OBJ vt); the mesh is not displaced" << endl;
		if( displaced && !smooth )
			cerr << "begin_mesh: displace with smooth 0: the relief is shaded as flat facets" << endl;
	}
	const tinyobj::attrib_t& at = displaced ? dispAt : obj->attrib;
	const vector<tinyobj::shape_t>& shapes = displaced ? dispShapes : obj->shapes;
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
	auto keyShapes = [&]( const Key& k ) -> const vector<tinyobj::shape_t>& { return displaced ? k.dispShapes : k.obj->shapes; };
	for( size_t k = 0; k < keyFiles.size(); k++ ){
		bool kc = false;
		keys[k].obj = readObj( keyFiles[k], cacheFiles && !deforming, kc );
		string why;
		if( !keys[k].obj ) why = "not read";
		else if( displaced ){
			auto dmap = image_texture::load( dispPath );
			if( !dmap || !displaceMesh( keys[k].obj->attrib, keys[k].obj->shapes, *dmap, dispAmount / scale, subdivide,
					mat.getUScale(), mat.getVScale(), keys[k].dispAt, keys[k].dispShapes ) )
				why = "not displaced";
		}
		if( why.empty() ){
			const tinyobj::attrib_t& ka = keyAttrib( keys[k] );
			const vector<tinyobj::shape_t>& ks = keyShapes( keys[k] );
			bool same = ka.vertices.size() == at.vertices.size() && ks.size() == shapes.size();
			for( size_t i = 0; same && i < ks.size(); i++ ){
				same = ks[i].mesh.indices.size() == shapes[i].mesh.indices.size();
				for( size_t j = 0; same && keys[k].sameCorners && j < ks[i].mesh.indices.size(); j++ )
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
	auto xform = [&]( double x, double y, double z ){
		x *= scale; y *= scale; z *= scale;
		double y1 = y*cos(rx) - z*sin(rx), z1 = y*sin(rx) + z*cos(rx); y = y1; z = z1;
		double x2 = x*cos(ry) + z*sin(ry), z2 = -x*sin(ry) + z*cos(ry); x = x2; z = z2;
		double x3 = x*cos(rz) - y*sin(rz), y3 = x*sin(rz) + y*cos(rz); x = x3; y = y3;
		return gmVector3( x, y, z );
	};
	vector<gmVector3> pos( nV );
	gmVector3 lo( 1e300, 1e300, 1e300 ), hi( -1e300, -1e300, -1e300 );
	for( size_t i = 0; i < nV; i++ ){
		pos[i] = xform( at.vertices[3*i], at.vertices[3*i+1], at.vertices[3*i+2] );
		for( int a = 0; a < 3; a++ ){
			lo[a] = min( lo[a], pos[i][a] );
			hi[a] = max( hi[a], pos[i][a] );
		}
	}
	if( nV == 0 ){
		cerr << "Error: mesh '" << path << "' has no vertices; the mesh is dropped" << endl;
		return;
	}
	gmVector3 shift = trans - ( recenter ? 0.5 * ( lo + hi ) : gmVector3( 0, 0, 0 ) );
	for( size_t i = 0; i < nV; i++ ) pos[i] += shift;
	lo += shift;
	hi += shift;
	// the keys placed as key 0 is (its recenter shift, so they move relative to it)
	const size_t K = keys.empty() ? 0 : keys.size() + 1;
	vector< vector<gmVector3> > kpos( K );
	for( size_t k = 1; k < K; k++ ){
		const tinyobj::attrib_t& ka = keyAttrib( keys[k-1] );
		kpos[k].resize( nV );
		for( size_t i = 0; i < nV; i++ )
			kpos[k][i] = xform( ka.vertices[3*i], ka.vertices[3*i+1], ka.vertices[3*i+2] ) + shift;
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
	bool fileNormals = smooth && !at.normals.empty();
	vector<gmVector3> vn;
	if( smooth && !fileNormals ){
		vn.assign( nV, gmVector3( 0, 0, 0 ) );
		for( const auto& sh : shapes )
			for( size_t i = 0; i + 2 < sh.mesh.indices.size(); i += 3 ){
				int a = sh.mesh.indices[i].vertex_index, b = sh.mesh.indices[i+1].vertex_index,
					c = sh.mesh.indices[i+2].vertex_index;
				gmVector3 n = cross( pos[b] - pos[a], pos[c] - pos[a] );	// length = 2 * area
				vn[a] += n; vn[b] += n; vn[c] += n;
			}
	}
	auto fileNormal = [&]( int ni ){
		gmVector3 n = xform( at.normals[3*ni], at.normals[3*ni+1], at.normals[3*ni+2] );
		double len = n.length();
		return len > 0 ? n * ( 1.0 / len ) : n;		// xform scaled it; renormalise
	};
	// the keys' corner normals as key 0's: the key file's own normals, else computed
	//  from its positions (also when the file has none: then all keys compute them)
	vector< vector<gmVector3> > kvn( K );
	if( smooth )
		for( size_t k = 1; k < K; k++ ){
			if( fileNormals && !keyAttrib( keys[k-1] ).normals.empty() && keys[k-1].sameCorners ) continue;
			kvn[k].assign( nV, gmVector3( 0, 0, 0 ) );
			for( const auto& sh : shapes )
				for( size_t i = 0; i + 2 < sh.mesh.indices.size(); i += 3 ){
					int a = sh.mesh.indices[i].vertex_index, b = sh.mesh.indices[i+1].vertex_index,
						c = sh.mesh.indices[i+2].vertex_index;
					gmVector3 n = cross( kpos[k][b] - kpos[k][a], kpos[k][c] - kpos[k][a] );
					kvn[k][a] += n; kvn[k][b] += n; kvn[k][c] += n;
				}
		}
	vector< vector<gmVector3> > kcn( K );		// corner normals per key (key 0: cornerNormals)
	auto keyCornerNormal = [&]( size_t k, size_t shape, size_t corner, const gmVector3& n ){
		const tinyobj::attrib_t& ka = keyAttrib( keys[k-1] );
		const tinyobj::index_t& ix = ( keys[k-1].sameCorners ? keyShapes( keys[k-1] ) : shapes )[shape].mesh.indices[corner];
		gmVector3 c;
		if( kvn[k].empty() && ix.normal_index >= 0 && 3 * (size_t)ix.normal_index + 2 < ka.normals.size() ){
			c = xform( ka.normals[3*ix.normal_index], ka.normals[3*ix.normal_index+1], ka.normals[3*ix.normal_index+2] );
			double cl = c.length();
			c = cl > 0 ? c * ( 1.0 / cl ) : n;
		}
		else if( !kvn[k].empty() ){
			c = kvn[k][ix.vertex_index];
			double cl = c.length();
			c = cl > 0 ? c * ( 1.0 / cl ) : n;
		}
		else
			c = n;
		return c;
	};

	size_t nTris = 0;
	for( const auto& sh : shapes ) nTris += sh.mesh.indices.size() / 3;
	cornerNormals.reserve( smooth ? nTris * 3 : 0 );	// planes point into it: no reallocation

	// UVs only when the material uses them; tangents only for a normal map
	const bool wantUV = mat.usesUVs() && !at.texcoords.empty();
	const bool wantTangents = wantUV && mat.getNormalMap();
	if( mat.usesUVs() && at.texcoords.empty() )
		cerr << "begin_mesh: '" << path << "' has no texture coordinates (vt); texture_map / normal_map unused" << endl;
	cornerUVs.reserve( wantUV ? nTris * 6 : 0 );
	cornerTangents.reserve( wantTangents ? nTris * 3 : 0 );
	// the face's dP/du and dP/dv from its UVs (Lengyel, "Computing tangent space
	//  basis vectors for an arbitrary mesh", 2001); false if the UVs are degenerate
	auto faceTangent = [&]( const tinyobj::index_t* ix, gmVector3& T, gmVector3& B ){
		for( int k = 0; k < 3; k++ ) if( ix[k].texcoord_index < 0 ) return false;
		gmVector3 e1 = pos[ix[1].vertex_index] - pos[ix[0].vertex_index],
				  e2 = pos[ix[2].vertex_index] - pos[ix[0].vertex_index];
		const auto* t0 = &at.texcoords[2*ix[0].texcoord_index];
		const auto* t1 = &at.texcoords[2*ix[1].texcoord_index];
		const auto* t2 = &at.texcoords[2*ix[2].texcoord_index];
		double du1 = t1[0] - t0[0], dv1 = t1[1] - t0[1], du2 = t2[0] - t0[0], dv2 = t2[1] - t0[1];
		double r = du1 * dv2 - du2 * dv1;
		if( !( fabs( r ) > 1e-20 ) ) return false;
		T = ( e1 * dv2 - e2 * dv1 ) * ( 1.0 / r );
		B = ( e2 * du1 - e1 * du2 ) * ( 1.0 / r );
		return true;
	};
	// tangents summed per (vertex, texcoord), so faces sharing a corner agree
	unordered_map<long long, gmVector3> vt;
	auto tkey = [&]( const tinyobj::index_t& ix ){ return (long long)ix.vertex_index * 4294967296LL + ix.texcoord_index; };
	if( wantTangents )
		for( const auto& sh : shapes )
			for( size_t i = 0; i + 2 < sh.mesh.indices.size(); i += 3 ){
				gmVector3 T, B;
				if( !faceTangent( &sh.mesh.indices[i], T, B ) ) continue;
				for( int k = 0; k < 3; k++ ) vt[tkey( sh.mesh.indices[i+k] )] += T;
			}
	polyList.reserve( nTris );
	vertices.reserve( nV );
	for( size_t i = 0; i < nV; i++ )
		vertices.push_back( new gmVector4( pos[i][0], pos[i][1], pos[i][2], 1.0 ) );

	size_t degenerate = 0;
	for( size_t si = 0; si < shapes.size(); si++ ){
		const auto& sh = shapes[si];
		for( size_t i = 0; i + 2 < sh.mesh.indices.size(); i += 3 ){
			const tinyobj::index_t* ix = &sh.mesh.indices[i];
			gmVector3 p0 = pos[ix[0].vertex_index], p1 = pos[ix[1].vertex_index], p2 = pos[ix[2].vertex_index];
			// the same normal convention as begin_poly: (p2-p1) x (p0-p1)
			gmVector3 n = cross( p2 - p1, p0 - p1 );
			double len = n.length();
			if( !( len > 1e-300 ) ){ degenerate++; continue; }
			n = n * ( 1.0 / len );		// (operator/ asserts on tiny divisors)

			plane face;
			for( int k = 0; k < 3; k++ ){
				face.addVertex( vertices[ix[k].vertex_index] );
				face.addIndex( ix[k].vertex_index );
			}
			face.setNormal( n );
			if( smooth ){
				size_t base = cornerNormals.size();
				for( int k = 0; k < 3; k++ ){
					gmVector3 c;
					if( fileNormals && ix[k].normal_index >= 0 )
						c = fileNormal( ix[k].normal_index );
					else if( !vn.empty() ){
						c = vn[ix[k].vertex_index];
						double cl = c.length();
						c = cl > 0 ? c * ( 1.0 / cl ) : n;
					}
					else
						c = n;
					cornerNormals.push_back( c );
				}
				face.setCornerNormals( &cornerNormals[base] );
				for( size_t k = 1; k < K; k++ ){
					const gmVector3* q = kpos[k].data();
					gmVector3 nk = cross( q[ix[2].vertex_index] - q[ix[1].vertex_index], q[ix[0].vertex_index] - q[ix[1].vertex_index] );
					double nl = nk.length();
					nk = nl > 1e-300 ? nk * ( 1.0 / nl ) : n;
					for( int c = 0; c < 3; c++ ) kcn[k].push_back( keyCornerNormal( k, si, i + c, nk ) );
				}
			}
			if( wantUV && ix[0].texcoord_index >= 0 && ix[1].texcoord_index >= 0 && ix[2].texcoord_index >= 0 ){
				size_t ub = cornerUVs.size();
				for( int k = 0; k < 3; k++ ){
					cornerUVs.push_back( at.texcoords[2*ix[k].texcoord_index] );
					cornerUVs.push_back( at.texcoords[2*ix[k].texcoord_index+1] );
				}
				face.setCornerUVs( &cornerUVs[ub] );
				gmVector3 T, B;
				if( wantTangents && faceTangent( ix, T, B ) ){
					size_t tb = cornerTangents.size();
					double sign = dot( cross( n, T ), B ) < 0.0 ? -1.0 : 1.0;
					for( int k = 0; k < 3; k++ ){
						gmVector3 c = smooth ? cornerNormals[cornerNormals.size() - 3 + k] : n;
						gmVector3 t = vt[tkey( ix[k] )];
						t = t - c * dot( t, c );		// Gram-Schmidt against the corner normal
						double tl = t.length();
						if( !( tl > 1e-20 ) ){ t = T - n * dot( T, n ); tl = t.length(); }
						cornerTangents.push_back( tl > 1e-20 ? t * ( 1.0 / tl ) : t );
					}
					face.setCornerTangents( &cornerTangents[tb], sign );
				}
			}
			polyList.push_back( face );
		}
	}

	if( K > 1 ){
		vertexKeys = (int)K;
		keyStride = nV;
		keyPos.reserve( K * nV );
		keyPos.insert( keyPos.end(), pos.begin(), pos.end() );
		for( size_t k = 1; k < K; k++ ) keyPos.insert( keyPos.end(), kpos[k].begin(), kpos[k].end() );
		if( smooth ){
			normalStride = cornerNormals.size();
			normalBase = cornerNormals.data();
			keyNormals.reserve( K * normalStride );
			keyNormals.insert( keyNormals.end(), cornerNormals.begin(), cornerNormals.end() );
			for( size_t k = 1; k < K; k++ ) keyNormals.insert( keyNormals.end(), kcn[k].begin(), kcn[k].end() );
		}
	}
	// time_xform / motion_transform: time matrices over the placed mesh (a mesh has no
	//  `transform`: motion_transform M is the matrix that moves it at that key). Its face
	//  and corner normals turn with it either way (plane::intersectAt)
	setMotion( keyMats );
	if( changesWithTime ) motionTurns = true;
	if( movesWithTime() ) mat.setMovingMesh( true );

	double secs = chrono::duration<double>( chrono::steady_clock::now() - t0 ).count();
	cerr << "mesh '" << path << "': " << polyList.size() << " triangles";
	if( deforming ) cerr << " (deforming)";
	if( vertexKeys > 1 ) cerr << " (" << vertexKeys << " shutter keys)";
	else if( changesWithTime ) cerr << " (moving: " << numTimeKeys() << " shutter keys)";
	if( cached ) cerr << " (file parsed before)";
	if( degenerate ) cerr << " (" << degenerate << " degenerate dropped)";
	if( displaced ) cerr << ", displaced (subdivide " << subdivide << ", amount " << dispAmount << ")";
	if( wantUV ) cerr << ", UVs" << ( wantTangents ? " + tangents" : "" );
	cerr << ", " << nV << " vertices, " << ( smooth ? ( fileNormals ? "file normals" : "computed normals" ) : "flat" )
		 << "; world bbox (" << lo[0] << " " << lo[1] << " " << lo[2] << ") to ("
		 << hi[0] << " " << hi[1] << " " << hi[2] << "); loaded in " << secs << " s" << endl;
}
