// *************************************************************************
//    file: mesh.cc
// purpose: begin_mesh parsing and OBJ import; see mesh.h
// *************************************************************************

#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <string>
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

void meshSurface::read( std::istream& ins ){
	string cmd, path;
	bool seen_end_tag = false, seen_mat = false, recenter = false, smooth = true;
	double scale = 1;
	gmVector3 rot( 0, 0, 0 ), trans( 0, 0, 0 );

	mat = material();
	timeTransform = gmMatrix4::identity();
	transformMatrix = gmMatrix4::identity();
	edgePoly = NULL;
	changesWithTime = false;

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
		else if( cmd == "smooth" ){ int s; ins >> s; smooth = ( s != 0 ); }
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

	auto t0 = chrono::steady_clock::now();

	tinyobj::ObjReaderConfig cfg;
	cfg.triangulate = true;
	cfg.vertex_color = false;
	tinyobj::ObjReader reader;
	if( !reader.ParseFromFile( path, cfg ) ){
		cerr << "Error reading mesh '" << path << "': " << reader.Error() << "; the mesh is dropped" << endl;
		return;
	}
	if( !reader.Warning().empty() )
		cerr << "mesh '" << path << "': " << reader.Warning();
	const tinyobj::attrib_t& at = reader.GetAttrib();
	const size_t nV = at.vertices.size() / 3;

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
		for( const auto& sh : reader.GetShapes() )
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

	size_t nTris = 0;
	for( const auto& sh : reader.GetShapes() ) nTris += sh.mesh.indices.size() / 3;
	cornerNormals.reserve( smooth ? nTris * 3 : 0 );	// planes point into it: no reallocation
	polyList.reserve( nTris );
	vertices.reserve( nV );
	for( size_t i = 0; i < nV; i++ )
		vertices.push_back( new gmVector4( pos[i][0], pos[i][1], pos[i][2], 1.0 ) );

	size_t degenerate = 0;
	for( const auto& sh : reader.GetShapes() ){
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
			}
			polyList.push_back( face );
		}
	}

	double secs = chrono::duration<double>( chrono::steady_clock::now() - t0 ).count();
	cerr << "mesh '" << path << "': " << polyList.size() << " triangles";
	if( degenerate ) cerr << " (" << degenerate << " degenerate dropped)";
	cerr << ", " << nV << " vertices, " << ( smooth ? ( fileNormals ? "file normals" : "computed normals" ) : "flat" )
		 << "; world bbox (" << lo[0] << " " << lo[1] << " " << lo[2] << ") to ("
		 << hi[0] << " " << hi[1] << " " << hi[2] << "); loaded in " << secs << " s" << endl;
}
