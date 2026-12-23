// mesh_join.cuh: lamps seen through glass alone on the GPU (mrt-182; src/lamp_image.h, lamp_image.cc). Compiled
//  only into the IRs with MRT_MESH_JOIN (Makefile), and included by programs.cu after mnee.cuh, whose double
//  hit (mneeHitD) it uses. (mrt-193: the join of lamp paths through glass meshes that gave the file its name,
//  mrt-174, is gone: merging brings that light.)

//////////// mrt-182: lamps seen through glass alone (src/lamp_image.h, lamp_image.cc) ////////////
// A point goes through the glass in doubles, a camera path in floats, and the light let through and
//  the branches kept (T, k) with it: the two agree to a float's rounding

static __forceinline__ __device__ void imageCount( int what, float light = -1.0f ){
	atomicAdd( params.lampSeen.counts + what, light < 0.0f ? 1ull : (unsigned long long)( fminf_( light, 1e12f ) * 1024.0f + 0.5f ) );
}

// lampimage::share
static __forceinline__ __device__ float imageShare( float T ){ return T < IMAGE_FAINT ? T / IMAGE_FAINT : 1.0f; }

// Scene::lampImageWeight
//  mirror: by a sharp mirror share on the way (mrt-193: counted apart)
static __device__ __noinline__ float imageWeight( float3 camD, float k, float T, float brings, bool mirror ){
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	const mn::D3 d = mnD( camD );
	const double t = C.wr / mn::dot( d, mnD( C.W ) );
	const double x = ( mn::dot( d, mnD( C.U ) ) * t - C.llu ) / C.ru, y = ( mn::dot( d, mnD( C.Vv ) ) * t - C.llv ) / C.rv;
	if( !( t > 0.0 && x >= 0.0 && y >= 0.0 && x < C.w && y < C.h ) || !params.lampSeen.open[(int)x + (int)y * C.w] ){
		imageCount( IMAGE_MISSED, brings );
		imageCount( IMAGE_MISSES );
		if( brings > params.lampSeen.n * params.lampSeen.limit ) imageCount( IMAGE_STRONG );
		return 1.0f;
	}
	imageCount( mirror ? IMAGE_BY_CAMERA_M : IMAGE_BY_CAMERA, brings );
	imageCount( mirror ? IMAGE_FINDS_M : IMAGE_FINDS );
	const float cam = params.lampSeen.n * k;
	// mrt-193: against the points of the cell the sample fell into
	const GpuImages& G = params.lampSeen;
	const bool mark = G.marks[(size_t)( x * G.cells ) + (size_t)( y * G.cells ) * ( (size_t)C.w * G.cells )] != 0;
	const float w = cam / ( cam + (float)( ( mark ? G.full : G.few ) * G.cells * G.cells ) * imageShare( T ) );
	imageCount( IMAGE_CAM_WEIGHED, brings * w * 1024.0f );		// (the report's: what is in the picture)
	return w;
}

// a branch of a point's way through the glass, and all a lane keeps between launches
struct ImageAt { mn::D3 from, d;  float3 gn, T;  float k, p;  int len;  bool glass, mirror; };		// glass, mirror: it has met one (mrt-193)
struct ImageLane {
	Rng    rng;
	double u0, v0;
	float3 sum;
	float  time;
	int    job, point, waiting;		// job: its number + 1, 0: none
	int    end;						// mrt-193: the job's points are point .. end - 1 of its cell's (marking: of its pixel's)
	float  own;						//  its cell's points as a pixel's (lamp_image.h: P)
	unsigned markAt;				//  marking: the cell of the point on its way, in GpuImages::marks
	bool   going;					// `at` has a ray to trace
	ImageAt at, wait[IMAGE_WAITING];
};
static_assert( sizeof( ImageLane ) <= IMAGE_LANE_BYTES, "gpu_host.cc sizes GpuImages::lanes by it" );

// one ray of a lane's walk, and the ways on from where it lands: Scene::glassWays
static __forceinline__ __device__ void imageRay( ImageLane& L ){
	ImageAt& a = L.at;
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	L.going = false;
	const float3 dir = mnF( a.d ), o = a.len ? leave( mnF( a.from ), a.gn, dir ) : C.eye;
	const Hit h = traceClosest( o, dir, 0.0f, INF, -1, L.time );
	float t = h.kind == HIT_MISS ? INF : h.t, tl;
	bool front = false;
	const int hl = params.numTraced > 0 ? nearestTracedLight( params, o, dir, 0.0f, t, tl, front ) : -1;
	if( hl >= 0 ) t = tl;
	for( int k = 0; a.len && k < params.numLights; k++ ){
		const GpuLight& Lt = params.lights[k];
		if( !Lt.traced && lightHitBy( Lt, o, dir, tl ) && tl < t && lightEmitsToward( Lt, o ) ) return;
	}
	if( hl >= 0 ){
		if( !front || !a.len ) return;
		if( params.lampSeen.marking ){		// mrt-193: a marking point's find is its cell's mark, and no light (many lanes may write the same 1)
			if( max3( a.T ) > 0.0f ) params.lampSeen.marks[L.markAt] = 1;
			return;
		}
		const GpuLight& Lt = params.lights[hl];
		const float3 E = mul( Lt.color * ( PI / lightSolidAngle( Lt, C.eye ) ), a.T );
		const float own = L.own * imageShare( max3( a.T ) );
		L.sum = L.sum + E / ( params.lampSeen.n * a.k + own );
		imageCount( a.mirror ? IMAGE_BY_POINTS_M : IMAGE_BY_POINTS, mean3( E ) / own * 1024.0f );
		imageCount( IMAGE_POINTS_WEIGHED, mean3( E ) / ( params.lampSeen.n * a.k + own ) * 1024.0f );
		imageCount( a.mirror ? IMAGE_HITS_M : IMAGE_HITS );
		return;
	}
	const int s = h.kind == HIT_TRIANGLE || h.kind == HIT_SPHERE ? hitSurface( h ) : -1;
	mn::D3 p, nn, g;
	mn::Shape sh;
	// mrt-193 (Scene::glassWays): on by a sharp mirror share, one way: R and the chance of the share from the material's
	//  own colour, as the camera's bounce has them (bsdf.h init: pMirror), the reflection off the normal turned to the ray
	if( s >= 0 && params.lampSeen.mirror && ( params.lamp.surf[s].bits & LAMP_IMAGE_MIRROR ) ){
		if( a.len >= IMAGE_FAR || params.maxBounces <= 0 || !mneeHitD( h, a.from, a.d, p, nn, g, sh ) ) return;
		if( mn::dot( nn, a.d ) > 0.0 ) nn = nn * -1.0;
		const GpuMaterial& m = params.materials[s];
		const float3 R = clamp01( m.reflect );
		const float aR = mean3( R ), aD = mean3( mul( toLinear( m.color ), f3( 1 ) - R ) );
		const float pick = aR <= 0.0f ? 0.0f : aD <= 0.0f ? 1.0f : clampf( aR / ( aR + aD ), 0.05f, 0.95f );
		const float3 T = mul( a.T, R );
		const float p2 = imageShare( max3( T ) );
		// (the camera's throughput after the share, T R / ( k pick ), is what its end rule reads; split: it has met glass)
		const float k = split::alongMirror( a.k, pick, max3( T ) / ( a.k * pick ), a.len, a.glass );
		const mn::D3 wi = a.d - nn * ( 2.0 * mn::dot( a.d, nn ) );
		const double l = mn::len( wi );
		if( !( L.rng.uniform() < p2 / a.p ) || !( k > 0.0f ) || !( l > 1e-10 ) || !( mn::dot( wi, nn ) > 0.0 ) ) return;
		a.from = p;  a.d = wi * ( 1.0 / l );  a.gn = mnF( g );  a.T = T;  a.k = k;  a.p = p2;  a.len++;  a.mirror = true;
		L.going = true;
		return;
	}
	if( s < 0 || !( params.lamp.surf[s].bits & LAMP_GLASS ) || a.len >= IMAGE_FAR || !mneeHitD( h, a.from, a.d, p, nn, g, sh ) ) return;
	const GpuMaterial& m = params.materials[s];
	// mrt-193: the side by the true face, the way by the normal turned to the ray (lamp::glassWay; lamp_image.cc)
	const bool entering = mn::dot( a.d, g ) < 0.0, blended = mn::blendedOver( nn, g );
	if( mn::dot( a.d, nn ) >= 0.0 ) nn = nn * -1.0;
	if( !entering )
		a.T = mul( a.T, beer( m.glass.ext, (float)mn::len( p - a.from ) ) );
	const double ior = m.glass.ior, eta = entering ? 1.0 / ior : ior;
	const double ci = fmin( 1.0, -mn::dot( a.d, nn ) ), s2 = eta * eta * fmax( 0.0, 1.0 - ci * ci );
	double F = 1.0, ct = 0.0;
	if( s2 < 1.0 ){
		ct = sqrt( 1.0 - s2 );
		const double rs = ( eta * ci - ct ) / ( eta * ci + ct ), rp = ( ci - eta * ct ) / ( ci + eta * ct );
		F = 0.5 * ( rs * rs + rp * rp );
	}
	const float w = max3( a.T ) / a.k, u = L.rng.uniform();
	const ImageAt was = a;
	for( int q = 1; q >= 0; q-- ){		// 0: the weaker way, followed now; 1: the other, which waits
		const bool reflected = ( q == 0 ) == ( F <= 0.5 );
		const float share = (float)( reflected ? F : 1.0 - F );
		const float3 T = was.T * share;
		const float p2 = imageShare( max3( T ) );
		if( !( q ? 1.0f - u < p2 / was.p : u < p2 / was.p ) ) continue;
		const mn::D3 wi = reflected ? was.d + nn * ( 2.0 * ci ) : was.d * eta + nn * ( eta * ci - ct );
		const double l = mn::len( wi );
		const float k = split::along( was.k, share, w, was.len );
		if( !( l > 1e-10 ) || !( k > 0.0f ) || ( q && L.waiting >= IMAGE_WAITING ) ) continue;
		if( blended && !lamp::glassWay( reflected, mn::dot( was.d, g ), mn::dot( wi, g ) ) ) continue;
		ImageAt& to = q ? L.wait[L.waiting++] : a;
		to.from = p;  to.d = wi * ( 1.0 / l );  to.gn = mnF( g );  to.T = T;  to.k = k;  to.p = p2;  to.len = was.len + 1;
		to.glass = true;  to.mirror = was.mirror;
		if( !q ) L.going = true;
	}
}

// a lane's share of a launch (SBT callable 3)
extern "C" __device__ void __continuation_callable__image( ImageLane* lane ){
	const GpuImages& G = params.lampSeen;
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	ImageLane L = *lane;
	int rays = 0;
	while( rays < G.rays ){
		if( !L.job ){
			const unsigned j = atomicAdd( G.state, 1u );
			if( j >= G.jobs ) break;
			L.job = (int)j + 1;
			L.sum = f3( 0 );
			L.waiting = 0;  L.going = false;
			const int pixel = G.pixels[j / G.jobsEach], r = (int)( j % G.jobsEach );
			// mrt-193: the marking points have random numbers of their own, as Scene::markLampImages'
			const unsigned long long stream = params.seed ^ ( G.marking ? 0xB7E151628AED2A6BULL : 0x5D8E3A1B7C4F2069ULL );
			int count = G.markEach, cell = 0;
			L.point = r * IMAGE_JOB;
			L.own = 0.0f;  L.markAt = 0;
			if( !G.marking ){
				cell = r / G.parts;
				const size_t at = (size_t)( pixel % C.w * G.cells + cell % G.cells ) + (size_t)( pixel / C.w * G.cells + cell / G.cells ) * ( (size_t)C.w * G.cells );
				count = G.marks[at] ? G.full : G.few;
				L.point = r % G.parts * IMAGE_JOB;
				L.own = (float)( count * G.cells * G.cells );
			}
			L.end = L.point + IMAGE_JOB < count ? L.point + IMAGE_JOB : count;
			// (one shift for all the points of a cell; of a pixel: the marking ones, and with 1 cell, where it is the shift of before the cells)
			L.rng.seed( stream, (unsigned long long)pixel + ( (unsigned long long)cell << 32 ), 2 );
			L.u0 = L.rng.uniformD();  L.v0 = L.rng.uniformD();
			L.rng.seed( stream, (unsigned long long)j, 3 );
		}
		const int j = L.job - 1;
		if( !L.going && L.waiting ){ L.at = L.wait[--L.waiting];  L.going = true; }
		if( !L.going ){
			if( L.point >= L.end ){ if( !G.marking ) G.out[j] = L.sum;  L.job = 0;  continue; }
			const int pixel = G.pixels[j / G.jobsEach], px = pixel % C.w, py = pixel / C.w;
			double u = L.u0 + L.point * 0.7548776662466927, v = L.v0 + L.point * 0.5698402909980532;		// the R2 sequence
			if( G.marking ){		// mrt-193: over its pixel
				u -= floor( u );  v -= floor( v );
				L.markAt = (unsigned)( px * G.cells + (int)( u * G.cells ) ) + (unsigned)( py * G.cells + (int)( v * G.cells ) ) * (unsigned)( C.w * G.cells );
				u += px;  v += py;
			}
			else{		// over its cell (with 1 cell: px + u - floor( u ), the film point of before the cells to the bit)
				const int cell = j % G.jobsEach / G.parts;
				u = ( px * G.cells + cell % G.cells + u - floor( u ) ) / G.cells;
				v = ( py * G.cells + cell / G.cells + v - floor( v ) ) / G.cells;
			}
			L.point++;
			L.time = L.rng.uniform();
			ImageAt& a = L.at;
			a.from = mnD( C.eye );
			a.d = mnD( C.U ) * ( C.llu + u * C.ru ) + mnD( C.Vv ) * ( C.llv + v * C.rv ) + mnD( C.W ) * (double)C.wr;
			a.d = a.d * ( 1.0 / mn::len( a.d ) );
			a.gn = f3( 0 );  a.T = f3( 1 );  a.k = a.p = 1.0f;  a.len = 0;  a.glass = a.mirror = false;
		}
		imageRay( L );
		rays++;
	}
	if( L.job ) atomicAdd( G.state + 1, 1u );
	atomicAdd( G.counts + IMAGE_RAYS, (unsigned long long)rays );
	*lane = L;
}
static __forceinline__ __device__ void imageLane(){
	optixContinuationCall<void, ImageLane*>( 3, (ImageLane*)( params.lampSeen.lanes + (size_t)optixGetLaunchIndex().x * IMAGE_LANE_BYTES ) );
}
