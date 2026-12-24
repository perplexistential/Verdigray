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
// mrt-199: what a lane works with, ray by ray: a copy of it is kept in registers through a launch (ImageLane::h). The branches
//  that wait are read and written in the lanes' buffer itself: indexed by a count, they would put the whole copy in the
//  thread's local memory, so that every ray read and wrote its state through the caches
struct ImageHot {
	Rng    rng;
	double u0, v0;
	float  time;
	int    job, point, waiting;		// job: its number + 1, 0: none
	int    end;						// mrt-193: the job's points are point .. end - 1 of its cell's (marking: of its pixel's)
	float  own;						//  its cell's points as a pixel's (lamp_image.h: P)
	unsigned markAt;				//  marking: the cell of the point on its way, in GpuImages::marks
	bool   going;					// `at` has a ray to trace
	int    pointRays;				// mrt-199 (GpuImages::clocks): the rays of the point on its way
	unsigned round;					// mrt-199 (GpuImages::order): the jobs it has taken
	unsigned jobRays;				// mrt-199 (GpuImages::jobRays): its job's rays so far (in the padding before `at`: the size is the same)
	ImageAt at;
};
struct ImageLane {
	ImageHot h;
	ImageAt  wait[IMAGE_WAITING];
};
static_assert( sizeof( ImageLane ) <= IMAGE_LANE_BYTES, "gpu_host.cc sizes GpuImages::lanes by it" );

// one ray of a lane's walk, and the ways on from where it lands: Scene::glassWays
//  mrt-199: tTrace, tLights: clock64() after the trace and after the lamps' tests (GpuImages::clocks); active: the warp's lanes after the trace
//  wait: the lane's waiting branches, in the lanes' buffer (ImageHot)
// mrt-199: a film point's own random numbers: xoshiro256**'s state filled by SplitMix64 (sampling.h splitmix64), chained over all
//  that makes the point unique, each mixed in before the next: the render's seed (a frame of a --sequence has its own), the phase
//  (counting or marking), its pixel, its cell and its number in the cell. prng.di.unimi.it: "We suggest to use SplitMix to
//  initialize the state of a generator starting from a 64-bit seed"; splitmix64.c: "an excellent choice to fill the state of other
//  generators starting from a seed". No point's numbers depend on another's, so the jobs may cut the points anywhere
enum { IMAGE_SHIFT = -1 };		// (the cell's shift's "point number": 0xFFFFFFFF, above any point's)
static __forceinline__ __device__ void imagePointSeed( Rng& r, unsigned long long phase, int pixel, int cell, int point ){
	uint64_t x = params.seed;
	x = splitmix64( x ) ^ phase;
	x = splitmix64( x ) ^ (uint64_t)(unsigned)pixel;
	x = splitmix64( x ) ^ (uint64_t)(unsigned)cell;
	x = splitmix64( x ) ^ (uint64_t)(unsigned)point;
	for( int i = 0; i < 4; i++ ) r.s[i] = splitmix64( x );
}
// mrt-199: a share of light in fixed point, 2^-32 units (GpuImages::pixelSum): whole numbers add up the same in any order
static __forceinline__ __device__ unsigned long long imageFixed( float v ){
	return !( v > 0.0f ) ? 0ull : v >= 2147483648.0f ? 0x7FFFFFFFFFFFFFFFull : (unsigned long long)llrint( (double)v * 4294967296.0 );
}
static __forceinline__ __device__ void imageRay( ImageHot& L, ImageAt* wait, long long& tTrace, long long& tLights, unsigned& active ){
	ImageAt& a = L.at;
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	L.going = false;
	const float3 dir = mnF( a.d ), o = a.len ? leave( mnF( a.from ), a.gn, dir ) : C.eye;
	const Hit h = traceClosest( o, dir, 0.0f, INF, -1, L.time );
	tTrace = tLights = clock64();
	active = __popc( __activemask() );
	float t = h.kind == HIT_MISS ? INF : h.t, tl;
	bool front = false;
	const int hl = params.numTraced <= 0 ? -1 : nearestTracedLight( params, o, dir, 0.0f, t, tl, front );
	if( hl >= 0 ) t = tl;
	for( int k = 0; a.len && k < params.numLights; k++ ){
		const GpuLight& Lt = params.lights[k];
		if( !Lt.traced && lightHitBy( Lt, o, dir, tl ) && tl < t && lightEmitsToward( Lt, o ) ) return;
	}
	tLights = clock64();
	if( hl >= 0 ){
		if( !front || !a.len ) return;
		if( params.lampSeen.marking ){		// mrt-193: a marking point's find is its cell's mark, and no light (many lanes may write the same 1)
			if( max3( a.T ) > 0.0f ) params.lampSeen.marks[L.markAt] = 1;
			return;
		}
		const GpuLight& Lt = params.lights[hl];
		const float3 E = mul( Lt.color * ( PI / lightSolidAngle( Lt, C.eye ) ), a.T );
		const float own = L.own * imageShare( max3( a.T ) );
		const float3 add = E / ( params.lampSeen.n * a.k + own );
		unsigned long long* ps = params.lampSeen.pixelSum + 3 * (size_t)( ( L.job - 1 ) / params.lampSeen.jobsEach );		// (mrt-199: by pixel, whole numbers)
		atomicAdd( ps, imageFixed( add.x ) );  atomicAdd( ps + 1, imageFixed( add.y ) );  atomicAdd( ps + 2, imageFixed( add.z ) );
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
		ImageAt to;
		to.from = p;  to.d = wi * ( 1.0 / l );  to.gn = mnF( g );  to.T = T;  to.k = k;  to.p = p2;  to.len = was.len + 1;
		to.glass = true;  to.mirror = was.mirror;
		if( q ) wait[L.waiting++] = to;
		else{ a = to;  L.going = true; }
	}
}

// a lane's share of a launch, run by the points' own ray generation program (__raygen__images; mrt-199)
static __forceinline__ __device__ void imageRun( ImageLane* lane ){
	const GpuImages& G = params.lampSeen;
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	ImageHot L = lane->h;
	int rays = 0;
	// mrt-199 (GpuImages::clocks, measuring only): this lane's counts
	unsigned long long* clk = G.clocks ? G.clocks + (size_t)( ( (char*)lane - G.lanes ) / IMAGE_LANE_BYTES ) * IMAGE_CLOCKS : nullptr;
	const long long cAll = clock64();
	unsigned long long cTrace = 0, cLights = 0, cShade = 0, nActive = 0, nActiveT = 0, nPoints = 0;
	// mrt-199 (GpuImages::smLanes, measuring only): this lane counted on its SM while it runs, and the SM's most at once
	unsigned sm = 0;
	if( G.smLanes ){
		asm volatile( "mov.u32 %0, %%smid;" : "=r"( sm ) );
		sm &= 127;
		atomicMax( G.smLanes + 2 * sm + 1, atomicAdd( G.smLanes + 2 * sm, 1u ) + 1u );
	}
	auto pointEnds = [&](){
		if( !clk ) return;
		int b = 0;
		while( b < 15 && ( L.pointRays >> ( b + 1 ) ) ) b++;
		clk[IMAGE_CLK_HIST + b]++;
		nPoints++;
		L.pointRays = 0;
	};
	while( rays < G.rays ){
		if( clk ) nActive += __popc( __activemask() );
		if( !L.job ){
			unsigned j;
			// mrt-199 (review): once the list is dealt a lane stops before it counts, so that tail launches do not walk the 32-bit
			//  counter round to the first jobs again (it passes the end by at most the lanes that raced for the last job)
			if( !G.rounds && *(volatile unsigned*)G.state >= ( G.order ? G.orderCount : G.jobs ) ) break;
			if( G.order && !G.rounds ){		// mrt-199: the next of the list
				const unsigned k = atomicAdd( G.state, 1u );
				if( k >= G.orderCount ) break;
				j = G.order[k];
			}
			else if( G.order ){		// mrt-199: dealt in rounds, so that a warp's lanes take neighbouring jobs of the list together
				const unsigned k = L.round * optixGetLaunchDimensions().x + optixGetLaunchIndex().x;
				if( k >= G.orderCount ) break;
				L.round++;
				j = G.order[k];
				atomicAdd( G.state, 1u );		// (jobs dealt, for the host)
			}
			else{
				j = atomicAdd( G.state, 1u );
				if( j >= G.jobs ) break;
			}
			L.job = (int)j + 1;
			L.jobRays = 0;
			L.waiting = 0;  L.going = false;
			const int pixel = G.pixels[j / G.jobsEach], r = (int)( j % G.jobsEach );
			int count = G.markEach, cell = 0;
			L.point = r * G.jobPoints;
			L.own = 0.0f;  L.markAt = 0;
			if( !G.marking ){
				cell = r / G.parts;
				const size_t at = (size_t)( pixel % C.w * G.cells + cell % G.cells ) + (size_t)( pixel / C.w * G.cells + cell / G.cells ) * ( (size_t)C.w * G.cells );
				count = G.marks[at] ? G.full : G.few;
				L.point = r % G.parts * G.jobPoints;
				L.own = (float)( count * G.cells * G.cells );
			}
			L.end = L.point + G.jobPoints < count ? L.point + G.jobPoints : count;
			// (one shift for all the points of a cell; of a pixel: the marking ones. mrt-199: by the points' chain (imagePointSeed), with a
			//  number no point has; the marking points have numbers of their own, as Scene::markLampImages', by their phase)
			imagePointSeed( L.rng, G.marking ? 2 : 1, pixel, cell, IMAGE_SHIFT );
			L.u0 = L.rng.uniformD();  L.v0 = L.rng.uniformD();
		}
		const int j = L.job - 1;
		if( !L.going && L.waiting ){ L.at = lane->wait[--L.waiting];  L.going = true; }
		if( !L.going ){
			if( L.pointRays ) pointEnds();
			if( L.point >= L.end ){ if( G.jobRays ) G.jobRays[j] = L.jobRays;  L.job = 0;  continue; }
			const int pixel = G.pixels[j / G.jobsEach], px = pixel % C.w, py = pixel / C.w;
			double u = L.u0 + L.point * 0.7548776662466927, v = L.v0 + L.point * 0.5698402909980532;		// the R2 sequence
			if( G.marking ){		// mrt-193: over its pixel
				u -= floor( u );  v -= floor( v );
				L.markAt = (unsigned)( px * G.cells + (int)( u * G.cells ) ) + (unsigned)( py * G.cells + (int)( v * G.cells ) ) * (unsigned)( C.w * G.cells );
				u += px;  v += py;
			}
			else{		// over its cell (with 1 cell: px + u - floor( u ), the film point of before the cells; u, v the point's own numbers since mrt-199)
				const int cell = j % G.jobsEach / G.parts;
				u = ( px * G.cells + cell % G.cells + u - floor( u ) ) / G.cells;
				v = ( py * G.cells + cell / G.cells + v - floor( v ) ) / G.cells;
			}
			imagePointSeed( L.rng, G.marking ? 2 : 1, pixel, G.marking ? 0 : j % G.jobsEach / G.parts, L.point );
			L.point++;
			L.time = L.rng.uniform();
			ImageAt& a = L.at;
			a.from = mnD( C.eye );
			a.d = mnD( C.U ) * ( C.llu + u * C.ru ) + mnD( C.Vv ) * ( C.llv + v * C.rv ) + mnD( C.W ) * (double)C.wr;
			a.d = a.d * ( 1.0 / mn::len( a.d ) );
			a.gn = f3( 0 );  a.T = f3( 1 );  a.k = a.p = 1.0f;  a.len = 0;  a.glass = a.mirror = false;
		}
		long long tTrace = 0, tLights = 0;
		unsigned active = 0;
		const long long c0 = clk ? clock64() : 0;
		imageRay( L, lane->wait, tTrace, tLights, active );
		if( clk ){
			const long long c1 = clock64();
			cTrace += tTrace - c0;  cLights += tLights - tTrace;  cShade += c1 - tLights;
			nActiveT += active;
			L.pointRays++;
		}
		L.jobRays++;
		rays++;
	}
	if( clk ){
		clk[IMAGE_CLK_ALL] += clock64() - cAll;
		clk[IMAGE_CLK_TRACE] += cTrace;  clk[IMAGE_CLK_LIGHTS] += cLights;  clk[IMAGE_CLK_SHADE] += cShade;
		clk[IMAGE_CLK_RAYS] += rays;  clk[IMAGE_CLK_ACTIVE] += nActive;  clk[IMAGE_CLK_ACTIVE_TRACE] += nActiveT;
		clk[IMAGE_CLK_CALLS]++;  clk[IMAGE_CLK_POINTS] += nPoints;
	}
	if( L.job ) atomicAdd( G.state + 1, 1u );
	atomicAdd( G.counts + IMAGE_RAYS, (unsigned long long)rays );
	if( G.smLanes ) atomicSub( G.smLanes + 2 * sm, 1u );
	lane->h = L;
}
static __forceinline__ __device__ ImageLane* imageLaneAt(){ return (ImageLane*)( params.lampSeen.lanes + (size_t)optixGetLaunchIndex().x * IMAGE_LANE_BYTES ); }
// mrt-199: the points' launches by a ray generation program of their own. OptiX 9.1 guide, 15.2: continuation callables
//  "need to be executed by the scheduler to support recursive rays with optixTrace. This support of recursion may result in
//  additional overhead"; a ray generation program traces with no callable between
extern "C" __global__ void __raygen__images(){
	imageRun( imageLaneAt() );
}
