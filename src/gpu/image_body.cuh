// image_body.cuh: the lamp images' ways past a body, on the camera's side (path.cc: ptsWay, ptsOwn). Where such a way goes on from a metal, a
//  coat, a plastic's top or a highlight by a narrow lobe (surface.h passes), the points (mesh_join.cuh), the camera's bounce and its light
//  samples share what is met so in a marked cell, by one S = n ( k + e ) + P share( T ), and nobody else brings it: not the lamp paths'
//  joins, not the merge's looks, not the manifold chains. Included by programs.cu before mnee.cuh
#ifdef MRT_MESH_JOIN
// lampimage::share
static __forceinline__ __device__ float imageShare( float T ){ return T < IMAGE_FAINT ? T / IMAGE_FAINT : 1.0f; }
#endif
// MRT_IMAGE_PLAIN: the camera keeps the plain colour of the points' way beside its throughput (path.cc eyeT): with bodies, and in a spectral
//  scene (mrt-202), whose throughput is its wavelengths'
#if defined( MRT_MESH_JOIN ) && defined( MRT_LAMP_ALL )
#define MRT_IMAGE_PLAIN 1
// the light T of a way, without its wavelength's colour weight, that the share k goes by, and p (Scene::glassWays litK, litP); lam: that
//  wavelength (0: none)
static __forceinline__ __device__ float imageTopK( float lam, float3 T ){ return max3( lam > 0.0f ? mul( T, wavelengthColour( lam ) ) : T ); }
static __forceinline__ __device__ float imageTopP( float lam, float3 T ){
	if( !( lam > 0.0f ) ) return max3( T );
	const float3 c = wavelengthColour( lam );
	return comp( T, split::strongest( c.x, c.y, c.z ) );
}
#endif
#if defined( MRT_IMAGE_PLAIN ) && !defined( MRT_LAMP_SPECTRAL )
#define MRT_IMAGE_BODIES 1
// the share of the maker with the density own in S
static __forceinline__ __device__ float ptsShare( float k, float e, float kept, float P, float own ){
	const float n = params.lampSeen.n;
	return n * own / ( n * ( k + e ) + P * imageShare( kept ) );
}
// a camera path at such a body in a marked cell; go: the points' way may go on from here
struct PtsFrom {
	bool go;
	float3 d, g;			// the way here, the true face
	float pick, pm;			// the chance of the mirror share, the camera's and the points' (GpuLampSurf)
	float3 T;				// the light that the way lets through up to here
	float k, kept, P, lam;	// kept: ... as the points were kept by it last; P: a pixel's points, in its cell; lam: imageTopP's
	int depth, len, bounces;
};
struct PtsWay { float3 T;  float k, kept, e; };
static __device__ __noinline__ bool ptsTo( const Surf& x, const PtsFrom& f, float3 wi, Surf::Pass& to ){
	return f.go && dot( f.d, f.g ) * dot( wi, f.g ) < 0.0f && surfPasses( x, wi, to ); }
// on from here along wi, as mesh_join.cuh's imageBodyOn: the same numbers
static __device__ __noinline__ bool ptsWay( const Surf& x, const PtsFrom& f, float3 wi, PtsWay& o ){
	Surf::Pass to;
	if( !ptsTo( x, f, wi, to ) ) return false;
	const float keeps = 1.0f - f.pm, chance = ( 1.0f - f.pick ) * to.k / keeps;
	o.T = f.T * to.W;
	o.kept = fminf_( f.kept, imageTopP( f.lam, o.T ) );
	o.k = chance > 0.0f ? split::alongMirror( f.k, chance, imageTopK( f.lam, o.T ) / ( f.k * chance ), f.depth, false ) : 0.0f;
	o.e = f.k / ( keeps * to.q );
	return o.k > 0.0f;
}
// is the way from here along wi, by len surfaces more that need so many bounces (GpuMergeHit::pts), one of the points'?
static __device__ __noinline__ bool ptsOwn( const Surf& x, const PtsFrom& f, float3 wi, int len, int rough ){
	Surf::Pass to;
	return f.bounces + rough < min( params.maxBounces, (int)IMAGE_LOBES ) && f.len + 1 + len <= IMAGE_FAR && f.depth + 1 + len < params.maxVertices && ptsTo( x, f, wi, to );
}
#endif
