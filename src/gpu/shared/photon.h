// *****************************************************************************
//    file: gpu/shared/photon.h
// purpose: The caustic photon map on the GPU (feature group A): photon.h's
//          irradiance estimate, the k nearest photons in Jensen's balanced kd-tree
//          (built on the host by CausticMap::build, the CPU's own code), cone
//          filtered (Jensen 2001, eq. 7.6). The photons themselves are traced on the
//          GPU by programs.cu's __raygen__photons, a port of Scene::tracePhoton.
//
// The tree is implicit: a range [lo, hi) has its node at mid = (lo + hi) / 2,
// split on that photon's axis, with [lo, mid) and [mid + 1, hi) below it. The
// CPU's recursion becomes a small explicit stack here; a far side is entered only
// if the split plane is nearer than the k-th photon so far, as on the CPU.
// *****************************************************************************

#ifndef MRT_GPU_PHOTON_H
#define MRT_GPU_PHOTON_H

#include "hd.h"
#include "types.h"

namespace mrt {

enum { PHOTON_K_MAX = 256, PHOTON_STACK = 64 };

// the k nearest so far: a max-heap on squared distance (photon.cc KnnHeap)
struct PhotonHeap {
	float d2[PHOTON_K_MAX];
	int   idx[PHOTON_K_MAX];
	int   n, k;
	float maxD2;
	MRT_HD void siftUp( int i ){
		while( i > 0 ){
			const int p = ( i - 1 ) >> 1;
			if( d2[p] >= d2[i] ) break;
			float t = d2[p];  d2[p] = d2[i];  d2[i] = t;
			int j = idx[p];  idx[p] = idx[i];  idx[i] = j;
			i = p;
		}
	}
	MRT_HD void siftDown( int i ){
		for( ;; ){
			const int l = 2 * i + 1, r = l + 1;
			int m = i;
			if( l < n && d2[l] > d2[m] ) m = l;
			if( r < n && d2[r] > d2[m] ) m = r;
			if( m == i ) break;
			float t = d2[m];  d2[m] = d2[i];  d2[i] = t;
			int j = idx[m];  idx[m] = idx[i];  idx[i] = j;
			i = m;
		}
	}
	MRT_HD void add( float d, int i ){
		if( n < k ){
			d2[n] = d;  idx[n] = i;
			siftUp( n++ );
			if( n == k ) maxD2 = d2[0];
		}
		else if( d < d2[0] ){
			d2[0] = d;  idx[0] = i;
			siftDown( 0 );
			maxD2 = d2[0];
		}
	}
};

// CausticMap::irradiance at p, on the side ns and the true face look to (multiply by albedo / pi)
MRT_HD float3 causticIrradiance( const GpuPhotonMap& M, float3 p, float3 ns, float3 face ){
	if( M.n <= 0 ) return f3( 0 );
	PhotonHeap heap;
	heap.n = 0;
	heap.k = M.k < PHOTON_K_MAX ? M.k : PHOTON_K_MAX;
	heap.maxD2 = M.rMax * M.rMax;
	const float q[3] = { p.x, p.y, p.z };

	// ranges still to visit, each with the squared distance to the plane that cut
	//  it off (0 for a near side: always visited)
	int sLo[PHOTON_STACK], sHi[PHOTON_STACK];
	float sD2[PHOTON_STACK];
	int top = 0;
	sLo[0] = 0;  sHi[0] = M.n;  sD2[0] = 0.0f;  top = 1;
	while( top > 0 ){
		top--;
		const int lo = sLo[top], hi = sHi[top];
		if( hi - lo <= 0 || sD2[top] >= heap.maxD2 ) continue;
		const int mid = ( lo + hi ) >> 1;
		const GpuPhoton& ph = M.photons[mid];
		const float dx = q[0] - ph.pos[0], dy = q[1] - ph.pos[1], dz = q[2] - ph.pos[2];
		const float d2 = dx * dx + dy * dy + dz * dz;
		if( d2 < heap.maxD2 ) heap.add( d2, mid );
		if( hi - lo > 1 && top + 2 <= PHOTON_STACK ){
			const float d = q[ph.axis] - ph.pos[ph.axis];
			// far side first on the stack, so the near side is searched first
			if( d < 0.0f ){
				sLo[top] = mid + 1;  sHi[top] = hi;   sD2[top] = d * d;  top++;
				sLo[top] = lo;       sHi[top] = mid;  sD2[top] = 0.0f;   top++;
			}
			else{
				sLo[top] = lo;       sHi[top] = mid;  sD2[top] = d * d;  top++;
				sLo[top] = mid + 1;  sHi[top] = hi;   sD2[top] = 0.0f;   top++;
			}
		}
	}
	if( heap.n == 0 ) return f3( 0 );
	const float r2 = heap.n == heap.k ? heap.d2[0] : M.rMax * M.rMax;
	if( r2 <= 0.0f ) return f3( 0 );
	const float r = sqrtf( r2 );
	float3 sum = f3( 0 );
	for( int i = 0; i < heap.n; i++ ){
		const GpuPhoton& ph = M.photons[heap.idx[i]];
		if( ph.dir[0] * ns.x + ph.dir[1] * ns.y + ph.dir[2] * ns.z >= 0.0f
				|| ph.dir[0] * face.x + ph.dir[1] * face.y + ph.dir[2] * face.z >= 0.0f ) continue;
		const float w = 1.0f - sqrtf( heap.d2[i] ) / r;
		sum += f3( ph.power[0], ph.power[1], ph.power[2] ) * w;
	}
	return sum / ( ( 1.0f / 3.0f ) * PI * r2 );
}

} // namespace mrt

#endif
