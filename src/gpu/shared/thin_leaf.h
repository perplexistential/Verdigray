// *****************************************************************************
//    file: gpu/shared/thin_leaf.h
// purpose: A small bright light seen by way of thin sheets and films (mrt-202, lamp_thin.h): the names of the
//          ways and the marks, one copy for the CPU (lamp_thin.cc, path.cc) and the GPU (mesh_join.cuh, programs.cu)
// *****************************************************************************

#ifndef MRT_GPU_THIN_LEAF_H
#define MRT_GPU_THIN_LEAF_H

#include <stdint.h>

#if defined( __CUDACC__ )
#  define MRT_TL __host__ __device__ __forceinline__
#else
#  define MRT_TL inline
#endif

namespace mrt {
namespace thin {

// A way's name: 1, then a bit a surface, in order: 1 mirrored, 0 passed. In the two bits at the top: THIN, one of
//  the surfaces was a sheet or had a film; BENT, at one the way was mirrored or refracted. From one film point a name is
//  one way alone. 0: a way that has none (another surface, or more than STEPS of them)
typedef uint64_t Code;

// what the card's camera found by such a way behind a lens or with motion (lamp_thin.h Table::views): its share needs the marks of that
//  view, which the CPU makes (Scene::lampThinFinds). from, dir: the camera's ray; (x, y): its film point; e: the light at weight 1;
//  n pixels take it, times `by` each (a traced lens's wavelengths); deep: not at the first point (clamp_indirect)
struct Find { float from[3], dir[3], e[3], by[4][3], time;  double x, y;  Code code;  unsigned pixel[4];  int n, deep; };
const Code START = 1, THIN = (Code)1 << 63, BENT = (Code)1 << 62, PLAIN = BENT - 1;
enum { STEPS = 61 };
MRT_TL Code step( Code c, bool mirrored, bool sheet, bool film ){
	if( !c || ( ( c & PLAIN ) >> ( STEPS - 1 ) ) ) return 0;
	return ( c & ( THIN | BENT ) ) | ( c & PLAIN ) << 1 | ( mirrored ? 1 : 0 ) | ( sheet || film ? THIN : 0 ) | ( mirrored || !sheet ? BENT : 0 );
}
// is it a way that the points follow? (Straight through sheets a light is as large as without them)
MRT_TL bool sought( Code c ){ return ( c & THIN ) && ( c & BENT ); }

// a mark: a square of a pixel, from (x, y) in it, for one way: P: its points' density, k: of a camera sample's branches how
//  many keep to the way, both per pixel of film
struct Leaf { Code code;  float x, y, size, P, k;  int pixel; };

// the points' part of the light that one way brings to film point (u, v) of a pixel whose marks are l[0..n), ordered by code:
//  P / ( N k + P ), N: camera samples a pixel. sum: P, of all the marks there for this way; 0: none, the light is the camera's.
//  The camera and the points both read their weights here, from the same numbers, so that the two add to 1 whatever P and k are
MRT_TL float share( const Leaf* l, int n, Code code, float u, float v, float N, float& sum ){
	int lo = 0, hi = n;
	while( lo < hi ){
		const int mid = ( lo + hi ) / 2;
		if( l[mid].code < code ) lo = mid + 1;  else hi = mid;
	}
	float k = 0.0f;
	sum = 0.0f;
	for( ; lo < n && l[lo].code == code; lo++ ){
		const Leaf& m = l[lo];
		if( !( u >= m.x && u < m.x + m.size && v >= m.y && v < m.y + m.size ) ) continue;
		sum += m.P;
		if( m.k > k ) k = m.k;
	}
	return sum > 0.0f ? sum / ( N * k + sum ) : 0.0f;
}

}	// namespace thin
}	// namespace mrt

#endif
