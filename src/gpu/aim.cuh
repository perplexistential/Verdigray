// mrt-179, lamp aim (path.cc, lamp_paths.h): the tree of where the lamp paths' light comes from by way of
//  glass and mirrors (guiding.h's SDTree, the CPU's), and the rays a bounce aimed by it goes on as.
//  Only in the MRT_LAMP_ALL IRs. In floats: a direction drawn is weighed by aimPdf of itself, so what
//  rounding puts in the next cell of the tree is weighed as that cell's.

// SDTree::leafAt: the root of the tree of directions at p; -1: no light learnt there
static __forceinline__ __device__ int aimRoot( float3 p ){
	const GpuAim& A = params.aim;
	float c[3] = { clampf( ( p.x - A.lo.x ) / A.ext.x, 0.0f, 1.0f ), clampf( ( p.y - A.lo.y ) / A.ext.y, 0.0f, 1.0f ),
		clampf( ( p.z - A.lo.z ) / A.ext.z, 0.0f, 1.0f ) };
	int n = 0;
	while( A.places[n].leaf < 0 ){
		const GpuAimPlace& q = A.places[n];
		float& x = c[q.axis];
		const int up = x >= 0.5f;
		x = 2.0f * x - up;
		n = q.child[up];
	}
	return A.roots[A.places[n].leaf];
}

static __device__ __noinline__ float3 aimSample( int n, float u, float v ){
	float ox = 0.0f, oy = 0.0f, size = 1.0f;
	for( ;; ){
		const GpuAimNode& q = params.aim.nodes[n];
		const float tot = q.sum[0] + q.sum[1] + q.sum[2] + q.sum[3];
		if( !( tot > 0.0f ) ) break;
		const float pL = ( q.sum[0] + q.sum[2] ) / tot;
		const int xh = !( u < pL );
		u = xh ? ( u - pL ) / ( 1.0f - pL ) : u / pL;
		const float a = q.sum[xh], pB = a / ( a + q.sum[xh + 2] );
		const int yh = !( v < pB );
		v = yh ? ( v - pB ) / ( 1.0f - pB ) : v / pB;
		u = clampf( u, 0.0f, 1.0f );  v = clampf( v, 0.0f, 1.0f );
		size *= 0.5f;
		ox += xh * size;  oy += yh * size;
		n = q.child[xh | yh << 1];
		if( n < 0 ) break;
	}
	const float z = clampf( 2.0f * ( ox + u * size ) - 1.0f, -1.0f, 1.0f ), r = sqrtf( fmaxf_( 0.0f, 1.0f - z * z ) ), ph = 2.0f * PI * ( oy + v * size );
	return f3( r * cosf( ph ), r * sinf( ph ), z );
}

static __device__ __noinline__ float aimPdf( int n, float3 w ){
	float x = clampf( 0.5f * ( w.z + 1.0f ), 0.0f, 1.0f ), y = atan2f( w.y, w.x ) / ( 2.0f * PI ), p = 1.0f;
	if( y < 0.0f ) y += 1.0f;
	y = clampf( y, 0.0f, 1.0f );
	for( ;; ){
		const GpuAimNode& q = params.aim.nodes[n];
		const float tot = q.sum[0] + q.sum[1] + q.sum[2] + q.sum[3];
		if( !( tot > 0.0f ) ) break;
		const int xh = x >= 0.5f, yh = y >= 0.5f, i = xh | yh << 1;
		if( !( q.sum[i] > 0.0f ) ) return 0.0f;
		p *= 4.0f * q.sum[i] / tot;
		x = 2.0f * x - xh;  y = 2.0f * y - yh;
		n = q.child[i];
		if( n < 0 ) break;
	}
	return p / ( 4.0f * PI );
}

// the density of a bounce toward wi at a vertex aimed by tree aim (-1: not aimed): path.cc pdfMix
static __forceinline__ __device__ float aimMix( const Bsdf& bs, int aim, float3 wi ){
	const float b = bs.pdf( wi );
	return aim < 0 ? b : ( 1.0f - AIM_ALPHA ) * b + AIM_ALPHA * ( 1.0f - bs.pMirror ) * aimPdf( aim, wi );
}
