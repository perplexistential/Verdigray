// stl2obj: weld a binary STL, decimate it with meshoptimizer, write an OBJ.
//   stl2obj in.stl out.obj [target_triangles]       (default target 250000)
// Used by models/fetch-models.sh; built with third_party/meshoptimizer (MIT).
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include "meshoptimizer.h"

int main( int argc, char** argv ){
	if( argc < 3 ){
		fprintf( stderr, "usage: stl2obj in.stl out.obj [target_triangles]\n" );
		return 2;
	}
	size_t target = argc > 3 ? (size_t)atol( argv[3] ) : 250000;

	FILE* f = fopen( argv[1], "rb" );
	if( !f ){ perror( argv[1] ); return 1; }
	char hdr[80];
	uint32_t n = 0;
	if( fread( hdr, 1, 80, f ) != 80 || fread( &n, 4, 1, f ) != 1 ){
		fprintf( stderr, "%s: short read (binary STL expected)\n", argv[1] );
		return 1;
	}
	// STL triangle: normal(3f) v0(3f) v1(3f) v2(3f) attr(u16) = 50 bytes
	std::vector<float> soup( (size_t)n * 9 );
	for( uint32_t i = 0; i < n; i++ ){
		unsigned char rec[50];
		if( fread( rec, 1, 50, f ) != 50 ){
			fprintf( stderr, "%s: truncated at triangle %u of %u\n", argv[1], i, n );
			return 1;
		}
		memcpy( &soup[(size_t)i * 9], rec + 12, 36 );
	}
	fclose( f );

	// weld identical vertices
	size_t nIdx = (size_t)n * 3;
	std::vector<unsigned> remap( nIdx );
	size_t nVert = meshopt_generateVertexRemap( remap.data(), NULL, nIdx, soup.data(), nIdx, 12 );
	std::vector<unsigned> idx( nIdx );
	std::vector<float> pos( nVert * 3 );
	meshopt_remapIndexBuffer( idx.data(), NULL, nIdx, remap.data() );
	meshopt_remapVertexBuffer( pos.data(), soup.data(), nIdx, 12, remap.data() );
	fprintf( stderr, "stl2obj: %u triangles, %zu welded vertices\n", n, nVert );

	// decimate (quadric edge collapse)
	std::vector<unsigned> out( idx.size() );
	float err = 0;
	size_t outIdx = idx.size();
	if( idx.size() / 3 > target )
		outIdx = meshopt_simplify( out.data(), idx.data(), idx.size(), pos.data(), nVert, 12,
				target * 3, 1e-1f, 0, &err );
	else
		out = idx;
	out.resize( outIdx );
	fprintf( stderr, "stl2obj: decimated to %zu triangles (relative error %g)\n", outIdx / 3, err );

	// drop unused vertices
	std::vector<int> newId( nVert, -1 );
	std::vector<unsigned> used;
	for( unsigned i : out ) if( newId[i] < 0 ){ newId[i] = (int)used.size(); used.push_back( i ); }

	FILE* o = fopen( argv[2], "w" );
	if( !o ){ perror( argv[2] ); return 1; }
	fprintf( o, "# %s: welded + decimated to %zu triangles by tools/stl2obj\n", argv[1], outIdx / 3 );
	for( unsigned v : used )
		fprintf( o, "v %.6g %.6g %.6g\n", pos[v*3], pos[v*3+1], pos[v*3+2] );
	for( size_t i = 0; i < outIdx; i += 3 )
		fprintf( o, "f %d %d %d\n", newId[out[i]] + 1, newId[out[i+1]] + 1, newId[out[i+2]] + 1 );
	fclose( o );
	return 0;
}
