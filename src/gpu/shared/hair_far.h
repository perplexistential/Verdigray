// *****************************************************************************
//    file: gpu/shared/hair_far.h
// purpose: From where a ray that comes to hair from far off is asked for strands (mrt-206); plain numbers,
//          for the CPU (hair.cc hairSurface::intersect), and near_set.h, which does it for the whole scene.
//
// A float's step 50 km along a ray is 4 mm, a strand is 0.1 mm wide. MEASURED (OptiX 9.1, RTX 4070): a scene 50 km in radius
// with 419 blocks of hair did not end one pass of lamp paths in 60 s; next to no hair, or the far land drawn in to 3 km: 4
// passes in 3.7 s and 0.9 s. So such a ray looks for strands from the edge of the hair's box on: the same ray by a finer step.
// All other surfaces are asked by the whole ray, as ever. One box that is itself kilometres wide is not helped by this.
// *****************************************************************************

#ifndef MRT_GPU_HAIR_FAR_H
#define MRT_GPU_HAIR_FAR_H

#ifdef __CUDACC__
#  define MRT_HF __host__ __device__ __forceinline__
#else
#  define MRT_HF inline
#endif

namespace mrt {

// The distance from which this is done: where two of a float's steps are wider than the thinnest strand's radius r (the card:
//  the least of the hair surfaces' widest radii; the CPU, which asks each surface by itself: its own widest). 0: no strand to see. A nearer ray is asked once, for everything
MRT_HF float hairFarFrom( float r ){ return r > 0.0f ? r * 4194304.0f : 1e30f; }		// 2^22

// The rim round the box lo .. hi, on whose edge a ray from o starts again: many of a float's steps at the numbers' size, for
//  that start is rounded
template<class R>
MRT_HF R hairRim( const R* lo, const R* hi, const R* o ){
	R a = R( 0 ), b = R( 0 );
	for( int i = 0; i < 3; i++ ){
		const R x = o[i] < R( 0 ) ? -o[i] : o[i], y = lo[i] < R( 0 ) ? -lo[i] : lo[i], z = hi[i] < R( 0 ) ? -hi[i] : hi[i];
		if( x > a ) a = x;
		if( y > b ) b = y;
		if( z > b ) b = z;
	}
	return ( a + b ) / R( 524288 );		// 2^-19
}

// How far along d the ray from o enters the box grown by g; -1: it does not, or starts in it. The box itself is at least g farther
template<class R>
MRT_HF R boxEntry( const R* lo, const R* hi, R g, const R* o, const R* d ){
	R in = R( -1 ), out = R( 1e30 );
	for( int i = 0; i < 3; i++ ){
		const R a = lo[i] - g - o[i], b = hi[i] + g - o[i];
		if( d[i] < R( 1e-30 ) && d[i] > R( -1e-30 ) ){		// along the faces: between them or not
			if( a > R( 0 ) || b < R( 0 ) ) return R( -1 );
			continue;
		}
		const R s = a / d[i], t = b / d[i], n = s < t ? s : t, f = s < t ? t : s;
		if( n > in ) in = n;
		if( f < out ) out = f;
	}
	return in <= out ? in : R( -1 );
}

}	// namespace mrt
#endif
