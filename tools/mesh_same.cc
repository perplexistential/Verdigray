// *************************************************************************
//    file: mesh_same.cc
// purpose: no picture: reads the begin_mesh blocks of two scenes as mray does and
//          compares, bit for bit, all that the renderers take from them: corners,
//          vertex numbers, face and corner normals, texture coordinates, tangents
//          and shutter keys (mrt-195: a mesh as text against the same one raw).
//          mesh_same A.ray B.ray [TIMES]: the last lines are the differences and the
//          best seconds of TIMES readings of each (as a --sequence would, files kept).
//          mesh_same --sums A.ray: a checksum of each mesh's numbers, to compare two builds.
//          mesh_same --again A.ray B.ray ..: the meshes of A read into the objects that held B's (and
//          so on, back to A), as a --sequence does, against A's read fresh.
//          mesh_same --pool A.ray B.ray ..: each scene's surfaces of every kind, taken from the scene
//          before it where that has them (surface_pool.h) and displaced by relief, against the scene read fresh.
//          run:COMMAND between them changes a file, say.
//          Exit 0: the same; 1: not; 2: a scene names a file that cannot be read.
//   build: make tools/mesh_same
// *************************************************************************
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include "../src/file_stamp.h"
#include "../src/image_texture.h"
#include "../src/hair.h"
#include "../src/mesh.h"
#if __has_include( "../src/parallel.h" )
#include "../src/parallel.h"
#endif
#include "../src/scene.h"
#include "../src/scene_text.h"
#include "../src/surface_pool.h"

typedef std::vector<std::unique_ptr<meshSurface>> Meshes;

static Meshes readAll( const char* path, Meshes used = Meshes() ){		// used: objects to read into again
	size_t at = 0;
	std::ifstream in( path );
	if( !in ){ std::cerr << path << ": cannot be read" << std::endl;  exit( 2 ); }
	Meshes out;
	filestamp::seen.clear();
	for( std::string w; in >> w; ){
		if( w == "#" ) in.ignore( std::numeric_limits<int>::max(), '\n' );
		else if( w == "begin_mesh" ){
			if( at < used.size() ) out.push_back( std::move( used[at++] ) );
			else out.emplace_back( new meshSurface() );
			out.back()->read( in );
		}
	}
	meshSurface::endFrame();
	image_texture::endFrame();
	for( const auto& u : filestamp::unread ) std::cerr << "cannot be read: " << u.path << ": " << u.why << std::endl;
	if( !filestamp::unread.empty() ) exit( 2 );
	return out;
}

struct Numbers {
	std::vector<double> d;
	void add( const gmVector3& v ){ for( int k = 0; k < 3; k++ ) d.push_back( v[k] ); }
};
static Numbers numbersOf( meshSurface& m, int f ){
	Numbers o;
	plane* p = m.getFacePtr( f );
	o.add( p->getNormal() );
	for( int k = 0; k < p->getNumVertices(); k++ ){ const gmVector4 v = p->getVertex( k );  for( int c = 0; c < 4; c++ ) o.d.push_back( v[c] ); }
	if( const gmVector3* n = p->getCornerNormals() ) for( int k = 0; k < 3; k++ ) o.add( n[k] );
	o.d.push_back( -1.5 );
	if( const double* u = p->getCornerUVs() ) o.d.insert( o.d.end(), u, u + 6 );
	o.d.push_back( -2.5 );
	if( const gmVector3* t = p->getCornerTangents() ){ for( int k = 0; k < 3; k++ ) o.add( t[k] );  o.d.push_back( p->getTangentSign() ); }
	for( int key = 0; key < m.numVertexKeys(); key++ ) for( int k = 0; k < 3; k++ ){
		o.add( m.keyCorner( f, k, key ) );
		if( p->getCornerNormals() ) o.add( m.keyCornerNormal( f, k, key ) );
	}
	return o;
}

// every number of a surface that the picture is made of, and what its material says first
struct Sum {
	uint64_t h = 14695981039346656037ULL;
	size_t n = 0;
	void add( double v ){ uint64_t w;  memcpy( &w, &v, 8 );  h = ( h ^ w ) * 1099511628211ULL;  h ^= h >> 29;  n++; }
	template<class It> void add( It a, It b ){ for( ; a != b; ++a ) add( (double)*a ); }
	void add( std::initializer_list<double> l ){ add( l.begin(), l.end() ); }
	bool operator==( const Sum& o ) const { return h == o.h && n == o.n; }
};
static Sum allOf( surface_t* s ){
	Sum d;
	const std::string kind = s->name();
	d.add( kind.begin(), kind.end() );
	material* m = s->getMaterial();
	for( const gmVector3& c : { m->getColor(), m->getReflect(), m->getAmbient() } ) d.add( { c[0], c[1], c[2] } );
	d.add( { m->usesUVs() ? 1.0 : 0.0, m->getNormalMap() ? 1.0 : 0.0, m->getColorMap() ? 1.0 : 0.0, m->getNormalStrength(), m->getProcTexture()->getBump() } );
	if( kind == "sphere" ){
		const gmVector3 c = ( (sphere*)s )->getCenter();
		d.add( { c[0], c[1], c[2], ( (sphere*)s )->getRadius() } );
	}
	else if( kind == "polygon" ){
		polygon* p = (polygon*)s;
		for( int f = 0; f < p->getNumFaces(); f++ ){ const Numbers n = numbersOf( *(meshSurface*)p, f );  d.add( n.d.begin(), n.d.end() ); }
	}
	else if( kind == "hair" ){
		hairSurface* h = (hairSurface*)s;
		for( int k = 0; k < std::max( 1, h->numVertexKeys() ); k++ )
			if( const auto* c = h->curvePoints( k ) ) d.add( c->begin(), c->end() );
		if( h->curveSegments() ) d.add( h->curveSegments()->begin(), h->curveSegments()->end() );
	}
	for( int k = 0; k < s->numTimeKeys(); k++ ){ const gmMatrix4 T = s->timeKey( k );  for( int r = 0; r < 4; r++ ) for( int c = 0; c < 4; c++ ) d.add( T[r][c] ); }
	return d;
}
static int pooled( int argc, char* argv[] ){
	SurfacePool pool;
	int bad = 0;
	for( int k = 2; k < argc; k++ ){
		if( !strncmp( argv[k], "run:", 4 ) ){ if( system( argv[k] + 4 ) ) return 2;  continue; }		// something that happens between two pictures
		std::ifstream in( argv[k] );
		const std::string text( ( std::istreambuf_iterator<char>( in ) ), std::istreambuf_iterator<char>() );
		std::string a, b;
		std::vector<std::string> blocks;
		if( !splitSceneText( text, a, b, &blocks ) ){ std::cerr << argv[k] << ": a block has no end" << std::endl;  return 2; }
		std::vector<Sum> got[2];
		for( int way = 0; way < 2; way++ ){
			filestamp::seen.clear();
			Scene& sc = *new Scene();
			if( way == 0 ){ pool.begin( blocks );  sc.pool = &pool; }
			std::istringstream is( text );
			sc.read( is );
			if( way == 0 && !pool.end() ){ std::cerr << argv[k] << ": the pool lost its place" << std::endl;  return 2; }
			for( const auto& u : filestamp::unread ){ std::cerr << "cannot be read: " << u.path << ": " << u.why << std::endl;  return 2; }
			sc.applyRelief();
			for( surface_t* s : *sc.getSurfaceList() ) got[way].push_back( allOf( s ) );
			if( way == 0 ){ meshSurface::endFrame();  image_texture::endFrame(); }
			else{ sc.freeContents();  delete &sc; }		// (the other's surfaces stay the pool's)
		}
		size_t wrong = got[0].size() != got[1].size(), numbers = 0;
		for( size_t i = 0; !wrong && i < got[0].size(); i++ ){
			numbers += got[0][i].n;
			if( !( got[0][i] == got[1][i] ) ){ wrong++;  std::cout << argv[k] << ": surface " << i << " differs" << std::endl; }
		}
		std::cout << argv[k] << ": " << got[0].size() << " surfaces, " << pool.kept() << " kept, " << pool.refilled() << " read again into the old one, "
			<< numbers << " numbers: " << ( wrong ? "NOT the same" : "the same as read fresh" ) << std::endl;
		bad += wrong != 0;
	}
	pool.free();
	return bad ? 1 : 0;
}

int main( int argc, char* argv[] ){
#ifdef PARALLEL_H
	if( const char* e = getenv( "MESH_THREADS" ) ) parallel::threads = atoi( e );
#endif
	if( argc == 3 && !strcmp( argv[1], "--sums" ) ){
		meshSurface::cacheFiles = filestamp::on = true;
		Meshes m = readAll( argv[2] );
		for( size_t i = 0; i < m.size(); i++ ){
			uint64_t h = 14695981039346656037ULL;
			for( int f = 0; f < m[i]->getNumFaces(); f++ )
				for( double d : numbersOf( *m[i], f ).d ){ uint64_t w;  memcpy( &w, &d, 8 );  h = ( h ^ w ) * 1099511628211ULL;  h ^= h >> 29; }
			printf( "mesh %zu: %d faces, %d keys, %016llx\n", i, m[i]->getNumFaces(), m[i]->numVertexKeys(), (unsigned long long)h );
		}
		return 0;
	}
	if( argc > 2 && !strcmp( argv[1], "--pool" ) ){ meshSurface::cacheFiles = filestamp::on = true;  return pooled( argc, argv ); }
	const bool again = argc > 3 && !strcmp( argv[1], "--again" );
	if( argc < 3 ){ std::cerr << "mesh_same A.ray B.ray [TIMES]" << std::endl;  return 2; }
	const int times = !again && argc > 3 ? std::max( 1, atoi( argv[3] ) ) : 1;
	meshSurface::cacheFiles = filestamp::on = true;
	Meshes m[2];
	double first[2] = {}, best[2] = { 1e30, 1e30 };
	if( again ){
		m[0] = readAll( argv[2] );
		for( int k = 2; k < argc; k++ ) m[1] = readAll( argv[k], std::move( m[1] ) );
		m[1] = readAll( argv[2], std::move( m[1] ) );
	}
	for( int s = 0; s < 2 && !again; s++ )
		for( int t = 0; t < times; t++ ){
			m[s].clear();
			const auto from = std::chrono::steady_clock::now();
			m[s] = readAll( argv[1 + s] );
			const double secs = std::chrono::duration<double>( std::chrono::steady_clock::now() - from ).count();
			if( t == 0 ) first[s] = secs;
			best[s] = std::min( best[s], secs );
		}
	size_t faces = 0, numbers = 0, differ = 0;
	if( m[0].size() != m[1].size() ){ std::cout << "DIFFER: " << m[0].size() << " meshes against " << m[1].size() << std::endl;  return 1; }
	for( size_t i = 0; i < m[0].size(); i++ ){
		meshSurface &a = *m[0][i], &b = *m[1][i];
		if( a.getNumFaces() != b.getNumFaces() || a.numVertexKeys() != b.numVertexKeys() || a.isDeforming() != b.isDeforming() ){
			std::cout << "mesh " << i << ": other faces, keys or `deforming`" << std::endl;
			differ++;
			continue;
		}
		size_t here = 0;
		for( int f = 0; f < a.getNumFaces(); f++ ){
			const Numbers x = numbersOf( a, f ), y = numbersOf( b, f );
			faces++;  numbers += x.d.size();
			if( x.d.size() != y.d.size() || memcmp( x.d.data(), y.d.data(), x.d.size() * sizeof( double ) ) ) here++;
		}
		if( here ) std::cout << "mesh " << i << ": " << here << " of " << a.getNumFaces() << " faces differ" << std::endl;
		differ += here;
	}
	std::cout << ( differ ? "DIFFER: " : "the same: " ) << m[0].size() << " meshes, " << faces << " faces, " << numbers << " numbers, " << differ << " differences" << std::endl;
	if( !again ) std::cout << "seconds, first and best of " << times << ": " << argv[1] << " " << first[0] << ", " << best[0] << "; " << argv[2] << " " << first[1] << ", " << best[1] << std::endl;
	return differ ? 1 : 0;
}
