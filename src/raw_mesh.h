// *************************************************************************
//    file: raw_mesh.h
// purpose: a mesh as raw numbers in two files (mrt-195): its SHAPE, which stays for a
//          whole shot (triangles, texture coordinates, which corners share a normal),
//          and its POINTS, one file per shutter key (positions and normals). A bending
//          mesh of a film is then not read as text again for every frame. mesh.h has
//          the scene words, tools/blender/raw_mesh.py writes the same files.
//
//  Both begin with 64 bytes, all numbers little endian:
//    shape   "VGSHAPE\n"  u32 0x01020304  u32 version  u64 vertices, texcoords, normals, triangles  u64 id[2]
//            then f32 u v per texcoord;  i32 x 3 per triangle: its vertices;  the same: its texcoords,
//            if there are any;  the same: its normals, if there are any  (from 0; -1: none)
//    points  "VGPOINTS"   u32 0x01020304  u32 version  u64 vertices, normals  u64 shape id[2]  u64 sum[2]
//            then f32 x y z per vertex, f32 x y z per normal
//  id and sum: sumOf() below over the counts and all that follows the head. The points name the
//  shape they were made with by its id, so files that do not belong together, a cut file, a
//  changed byte, another version or byte order are errors, each with its reason: read() never
//  makes do. mesh.cc hands the reason to filestamp::miss, and nothing is rendered.
// *************************************************************************

#ifndef RAW_MESH_H
#define RAW_MESH_H

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace rawmesh {

constexpr uint32_t ORDER = 0x01020304u, VERSION = 1u;
constexpr char SHAPE[9] = "VGSHAPE\n", POINTS[9] = "VGPOINTS";
constexpr uint64_t MOST = 1ull << 30;		// of anything in one mesh

struct Id {
	uint64_t a = 0, b = 0;
	bool operator==( const Id& o ) const { return a == o.a && b == o.b; }
};
// 32-bit words w0, w1, ..: a = the sum of all, b = the sum of (i + 1) wi, mod 2^64. b also sees words that changed places
struct Sum {
	Id id;
	uint64_t at = 0;
	void add( const void* p, size_t bytes ){
		const unsigned char* c = (const unsigned char*)p;
		for( size_t i = 0; i + 4 <= bytes; i += 4 ){
			uint32_t w;
			memcpy( &w, c + i, 4 );
			id.a += w;
			id.b += ++at * w;
		}
	}
};

struct Shape {
	uint64_t vertices = 0, normals = 0;		// how many the points files must have
	std::vector<float> uv;					// 2 per texcoord
	std::vector<int32_t> v, t, n;			// 3 per triangle; t, n empty without texcoords, normals
	Id id;
};
struct Points {
	std::vector<float> pos, nrm;			// 3 per vertex, per normal
};

struct ShapeHead { char magic[8];  uint32_t order, version;  uint64_t vertices, texcoords, normals, triangles;  Id id; };
struct PointsHead { char magic[8];  uint32_t order, version;  uint64_t vertices, normals;  Id shape, sum; };
static_assert( sizeof( ShapeHead ) == 64 && sizeof( PointsHead ) == 64, "the heads are 64 bytes" );

template<class T> inline void add( Sum& s, const std::vector<T>& v ){ s.add( v.data(), v.size() * sizeof( T ) ); }
inline Id idOf( const Shape& s ){
	Sum sum;
	const uint64_t c[4] = { s.vertices, s.uv.size() / 2, s.normals, s.v.size() / 3 };
	sum.add( c, sizeof c );
	add( sum, s.uv );  add( sum, s.v );  add( sum, s.t );  add( sum, s.n );
	return sum.id;
}
inline Id sumOf( const Points& p ){
	Sum sum;
	const uint64_t c[2] = { p.pos.size() / 3, p.nrm.size() / 3 };
	sum.add( c, sizeof c );
	add( sum, p.pos );  add( sum, p.nrm );
	return sum.id;
}

// is the file one of these two kinds? (magic only)
inline bool isRaw( const std::string& path ){
	char m[8] = {};
	FILE* f = fopen( path.c_str(), "rb" );
	if( !f ) return false;
	const bool got = fread( m, 8, 1, f ) == 1;
	fclose( f );
	return got && ( !memcmp( m, SHAPE, 8 ) || !memcmp( m, POINTS, 8 ) );
}

struct File {
	FILE* f;
	File( const std::string& path, const char* how ) : f( fopen( path.c_str(), how ) ) {}
	~File(){ if( f ) fclose( f ); }
	File( const File& ) = delete;
	File& operator=( const File& ) = delete;
	template<class T> bool get( std::vector<T>& v, uint64_t n ){ v.resize( n );  return !n || fread( v.data(), sizeof( T ), n, f ) == n; }
	template<class T> bool put( const std::vector<T>& v ){ return v.empty() || fwrite( v.data(), sizeof( T ), v.size(), f ) == v.size(); }
	long long length( void ){ const long at = ftell( f );  fseek( f, 0, SEEK_END );  const long long n = ftell( f );  fseek( f, at, SEEK_SET );  return n; }
};

// the head's first 16 bytes; "" if they are right
inline std::string wrongHead( const char* magic, uint32_t order, uint32_t version, const char* want, const char* kind ){
	if( memcmp( magic, want, 8 ) != 0 )
		return std::string( "not a raw " ) + kind + " file" + ( !memcmp( magic, SHAPE, 8 ) ? " (it is a raw shape file)" : !memcmp( magic, POINTS, 8 ) ? " (it is a raw points file)" : "" );
	if( order != ORDER ) return "written with another byte order";
	if( version != VERSION ) return "raw mesh version " + std::to_string( version ) + ", this program reads version " + std::to_string( VERSION );
	return "";
}

// a number that is none (a cloth or an armature that blew up): said, with its place; "" if all are numbers
inline std::string notNumbers( const std::vector<float>& v, size_t each, const char* what ){
	for( size_t i = 0; i < v.size(); i++ )
		if( !std::isfinite( v[i] ) ) return std::string( what ) + " " + std::to_string( i / each ) + " (from 0) is not a number (inf or nan)";
	return "";
}

// both: "" and the content, or why not
inline std::string read( const std::string& path, Shape& s ){
	File f( path, "rb" );
	if( !f.f ) return std::string( "raw shape: " ) + strerror( errno );
	ShapeHead h;
	if( fread( &h, sizeof h, 1, f.f ) != 1 ) return "raw shape: shorter than its head";
	const std::string wrong = wrongHead( h.magic, h.order, h.version, SHAPE, "shape" );
	if( !wrong.empty() ) return wrong;
	if( h.vertices > MOST || h.texcoords > MOST || h.normals > MOST || h.triangles > MOST ) return "raw shape: its head's counts cannot be";
	const long long want = 64 + 8 * h.texcoords + 12 * h.triangles * ( 1 + ( h.texcoords > 0 ) + ( h.normals > 0 ) ), has = f.length();
	if( has != want ) return "raw shape: " + std::to_string( has ) + " bytes, its head says " + std::to_string( want );
	s = Shape();
	s.vertices = h.vertices;  s.normals = h.normals;  s.id = h.id;
	if( !f.get( s.uv, 2 * h.texcoords ) || !f.get( s.v, 3 * h.triangles ) || !f.get( s.t, h.texcoords ? 3 * h.triangles : 0 ) || !f.get( s.n, h.normals ? 3 * h.triangles : 0 ) )
		return "raw shape: cannot be read to its end";
	if( !( idOf( s ) == h.id ) ) return "raw shape: its content is not what its head says (damaged)";
	auto inside = []( const std::vector<int32_t>& v, int32_t least, uint64_t n ){ for( int32_t i : v ) if( i < least || ( i >= 0 && (uint64_t)i >= n ) ) return false;  return true; };
	if( !inside( s.v, 0, h.vertices ) || !inside( s.t, -1, h.texcoords ) || !inside( s.n, -1, h.normals ) ) return "raw shape: a triangle names a corner that is not there";
	if( !h.vertices || !h.triangles ) return "raw shape: empty";
	const std::string bad = notNumbers( s.uv, 2, "raw shape: texture coordinate" );
	return bad;
}
inline std::string read( const std::string& path, const Shape& shape, const std::string& shapePath, Points& p ){
	File f( path, "rb" );
	if( !f.f ) return std::string( "raw points: " ) + strerror( errno );
	PointsHead h;
	if( fread( &h, sizeof h, 1, f.f ) != 1 ) return "raw points: shorter than their head";
	const std::string wrong = wrongHead( h.magic, h.order, h.version, POINTS, "points" );
	if( !wrong.empty() ) return wrong;
	if( h.vertices != shape.vertices || h.normals != shape.normals )
		return "raw points: " + std::to_string( h.vertices ) + " vertices and " + std::to_string( h.normals ) + " normals, the shape " + shapePath + " has "
			+ std::to_string( shape.vertices ) + " and " + std::to_string( shape.normals );
	if( !( h.shape == shape.id ) ) return "raw points: made with another shape than " + shapePath;
	const long long want = 64 + 12 * ( h.vertices + h.normals ), has = f.length();
	if( has != want ) return "raw points: " + std::to_string( has ) + " bytes, their head says " + std::to_string( want );
	if( !f.get( p.pos, 3 * h.vertices ) || !f.get( p.nrm, 3 * h.normals ) ) return "raw points: cannot be read to their end";
	if( !( sumOf( p ) == h.sum ) ) return "raw points: their content is not what their head says (damaged)";
	const std::string bad = notNumbers( p.pos, 3, "raw points: vertex" );
	return bad.empty() ? notNumbers( p.nrm, 3, "raw points: normal" ) : bad;
}

inline std::string closed( File& f, bool good ){
	good = good && fflush( f.f ) == 0;
	if( fclose( f.f ) != 0 ) good = false;
	f.f = nullptr;
	return good ? "" : std::string( "cannot be written: " ) + strerror( errno );
}
inline std::string write( const std::string& path, Shape& s ){		// (sets its id)
	File f( path, "wb" );
	if( !f.f ) return strerror( errno );
	s.id = idOf( s );
	ShapeHead h = { {}, ORDER, VERSION, s.vertices, s.uv.size() / 2, s.normals, s.v.size() / 3, s.id };
	memcpy( h.magic, SHAPE, 8 );
	return closed( f, fwrite( &h, sizeof h, 1, f.f ) == 1 && f.put( s.uv ) && f.put( s.v ) && f.put( s.t ) && f.put( s.n ) );
}
inline std::string write( const std::string& path, const Shape& s, const Points& p ){
	File f( path, "wb" );
	if( !f.f ) return strerror( errno );
	PointsHead h = { {}, ORDER, VERSION, p.pos.size() / 3, p.nrm.size() / 3, s.id, sumOf( p ) };
	memcpy( h.magic, POINTS, 8 );
	return closed( f, fwrite( &h, sizeof h, 1, f.f ) == 1 && f.put( p.pos ) && f.put( p.nrm ) );
}

}

#endif
