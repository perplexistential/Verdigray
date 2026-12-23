// mrt-174: lamp paths joined to the camera through glass meshes, on the GPU: mesh_join.cc's
//  meshSolve, meshFind and meshSeen (src/mesh_join.h says what they do and why it adds up).
//  Compiled only into the IRs with MRT_MESH_JOIN (Makefile), and included by programs.cu after
//  mnee.cuh, whose double hit (mneeHitD) it uses.
//
//  The table of starts is the CPU's (gpu_host.cc). One continuation callable (SBT callable 3)
//  solves one start: the lamp paths' raygen calls it for each start its lookup picks, tracePath
//  for the one start of its own cell and chain. In doubles, as the CPU: Newton stops at 1e-5 of a
//  pixel, and the area of the landing is a small difference of large numbers.
//  Differences from the CPU, none of which moves the mean:
//  - tracePath asks at the matt point, not when it meets the lamp;
//  - a chain is named by the surfaces' numbers, not their addresses;
//  - "the same film point" is wider (JOIN_SAME): the camera's path is traced in floats.

// pixels between the film point a camera path left from and the one the lookup finds for its
//  landing point; and the same as a distance on the surface, where a pixel covers next to none of it
#define JOIN_SAME 0.05f
#define JOIN_SAME_AT 4e-6f
// how far a lamp path's float point may lie off the surface it is on, over its size (meshjoin::OFF)
#define JOIN_OFF 1e-4

// what a start is asked. film: 1: only an answer at film point (fx, fy) counts
struct JoinIn { float3 D;  int surf, start, film;  float time, fx, fy; };
// the chain found: its film point, the light it lets through, the way from D to its last surface;
//  the camera paths that keep to it, expected; the area of D's surface one pixel of film covers
struct JoinOut { float3 T, back;  float fx, fy, keep, area; };

// e = a u + b v in the plane of u and v (least squares); false: they are parallel
static __forceinline__ __device__ bool joinInPlane( const mn::D3& u, const mn::D3& v, const mn::D3& e, double& a, double& b ){
	const double uu = mn::dot( u, u ), uv = mn::dot( u, v ), vv = mn::dot( v, v ), det = uu * vv - uv * uv;
	if( !( det > 1e-24 * uu * vv ) ) return false;
	const double eu = mn::dot( e, u ), ev = mn::dot( e, v );
	a = ( vv * eu - uv * ev ) / det;
	b = ( uu * ev - uv * eu ) / det;
	return true;
}

// Table::about: may start w's cell hold a film point that lands on D? (a, b): that point by w's
//  derivatives, pixels from w's own
static __forceinline__ __device__ bool joinAsk( const GpuJoinStart& w, const mn::D3& D, double& a, double& b ){
	const mn::D3 u = mnD( w.dp0 ), v = mnD( w.dp1 ), p = mnD( w.p );
	const double cell = params.join.cell;
	if( !( joinInPlane( u, v, D - p, a, b ) && fabs( a - w.offx ) <= cell && fabs( b - w.offy ) <= cell ) ) return false;
	// in its own box (mesh_join.cc neighbourhood), whatever box of the tree led here
	const mn::D3 e = D - ( p + u * (double)w.offx + v * (double)w.offy );
	const double off = 1e-4 * fmax( 1.0, fmax( fabs( p.x ), fmax( fabs( p.y ), fabs( p.z ) ) ) );
	return fabs( e.x ) <= cell * ( fabs( u.x ) + fabs( v.x ) ) * 1.05 + off && fabs( e.y ) <= cell * ( fabs( u.y ) + fabs( v.y ) ) * 1.05 + off
		&& fabs( e.z ) <= cell * ( fabs( u.z ) + fabs( v.z ) ) * 1.05 + off;
}

// the same for the walk: a start turned down here costs no call of the solver, which asks again
//  for the camera's side
static __forceinline__ __device__ bool joinAbout( const GpuJoinStart& w, float3 D ){
	// in floats first, a little wider: it turns most of them down (a cell too narrow to tell goes on)
	const float3 u = w.dp0, v = w.dp1, e = D - w.p;
	const float uu = dot( u, u ), uv = dot( u, v ), vv = dot( v, v ), det = uu * vv - uv * uv;
	if( det > 1e-3f * uu * vv ){
		const float eu = dot( e, u ), ev = dot( e, v ), c = params.join.cell * 1.02f;
		if( !( fabsf( ( vv * eu - uv * ev ) / det - w.offx ) <= c && fabsf( ( uu * ev - uv * eu ) / det - w.offy ) <= c ) ) return false;
	}
	double a, b;
	return joinAsk( w, mnD( D ), a, b );
}

// Scene::meshSolve, with Scene::meshChain in it (one place in the program that traces a ray)
extern "C" __device__ int __continuation_callable__join( const JoinIn* in, JoinOut* out ){
	const GpuJoinStart& w = params.join.starts[in->start];
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	if( w.surf != in->surf ) return 0;
	const mn::D3 D = mnD( in->D ), U = mnD( C.U ), V = mnD( C.Vv ), W = mnD( C.W );
	const double cell = params.join.cell, mx = (double)w.fx + w.offx, my = (double)w.fy + w.offy;		// its cell's middle
	double gx = w.fx, gy = w.fy, sx, sy, err = mn::len( D - mnD( w.p ) );
	if( !joinAsk( w, D, sx, sy ) ) return 0;
	for( int traced = 0; traced < 12; traced++ ){
		const double x = gx + sx, y = gy + sy;
		const double far = ( traced == 11 ? 0.5 : 3.0 ) * cell;		// an answer lies in the cell, so the last step has to
		if( !( fabs( x - mx ) <= far && fabs( y - my ) <= far ) ) return 0;

		// the camera's ray at film point (x, y) through w's chain, with its derivatives by x and y
		const mn::D3 fu = U * (double)C.ru, fv = V * (double)C.rv;
		mn::D3 d = U * ( C.llu + x * C.ru ) + V * ( C.llv + y * C.rv ) + W * (double)C.wr;
		const double l = mn::len( d );
		d = d * ( 1.0 / l );
		mn::D3 dd0 = ( fu - d * mn::dot( d, fu ) ) * ( 1.0 / l ), dd1 = ( fv - d * mn::dot( d, fv ) ) * ( 1.0 / l );
		mn::D3 from = mnD( C.eye ), df0 = mn::d3( 0, 0, 0 ), df1 = df0, p = from, gn = d;
		double keep = 1.0, scale = 1.0;
		float3 T = f3( 1 );
		unsigned long long key = 0;
		bool on = false;		// it went that way, and landed on D's surface
		for( int i = 0; i <= w.len; i++ ){
			const float3 dir = mnF( d ), o = i ? leave( mnF( from ), mnF( gn ), dir ) : C.eye;
			const Hit h = traceClosest( o, dir, 0.0f, INF, -1, in->time );
			if( h.kind != HIT_TRIANGLE && h.kind != HIT_SPHERE ) break;
			float tl;
			bool front;
			if( params.numTraced > 0 && nearestTracedLight( params, o, dir, 0.0f, h.t, tl, front ) >= 0 ) break;
			bool lit = false;
			for( int k = 0; i && k < params.numLights; k++ ){
				const GpuLight& Lt = params.lights[k];
				if( !Lt.traced && lightHitBy( Lt, o, dir, tl ) && tl < h.t && lightEmitsToward( Lt, o ) ) lit = true;
			}
			if( lit ) break;
			const int s = hitSurface( h );
			const int bits = params.lamp.surf[s].bits;
			mn::D3 n, g;
			mn::Shape sh;
			if( !mneeHitD( h, from, d, p, n, g, sh ) ) break;
			const double cf = mn::dot( d, g ), t = mn::len( p - from );
			if( !( fabs( cf ) > 1e-9 ) ) break;
			mn::D3 dp0 = df0 + dd0 * t, dp1 = df1 + dd1 * t;
			dp0 = dp0 - d * ( mn::dot( dp0, g ) / cf );
			dp1 = dp1 - d * ( mn::dot( dp1, g ) / cf );
			df0 = dp0;  df1 = dp1;
			if( i == w.len ){ on = s == w.surf && key == w.key;  break; }
			if( !( bits & LAMP_GLASS ) ) break;

			const mn::D3 dn0 = mn::normalMove( sh, p, dp0 ), dn1 = mn::normalMove( sh, p, dp1 );
			const GpuMaterial& m = params.materials[s];
			// mrt-193: the side by the true face, the way by n turned to the ray (lamp::glassWay; mesh_join.cc)
			const bool entering = mn::dot( d, g ) < 0.0, reflected = w.bits >> i & 1;
			if( !entering ) T = mul( T, beer( m.glass.ext, (float)t ) );
			const double ior = m.glass.ior, eta = entering ? 1.0 / ior : ior, sgn = mn::dot( d, n ) < 0.0 ? 1.0 : -1.0;
			const mn::D3 nn = n * sgn;
			const double ci = fmin( 1.0, -mn::dot( d, nn ) ), s2 = eta * eta * fmax( 0.0, 1.0 - ci * ci );
			double F = 1.0, ct = 0.0;
			if( s2 < 1.0 ){
				ct = sqrt( 1.0 - s2 );
				const double rs = ( eta * ci - ct ) / ( eta * ci + ct ), rp = ( ci - eta * ct ) / ( ci + eta * ct );
				F = 0.5 * ( rs * rs + rp * rp );
			}
			const double share = reflected ? F : 1.0 - F;
			if( !( share > 0.0 ) || ( !reflected && !( ct > 0.0 ) ) ) break;
			T = T * (float)share;
			const double k = fmin( 1.0, scale * (double)max3( T ) / 0.01 );		// glass_split.h: a weak branch goes on at the floor
			if( !( k > 0.0 ) ) break;
			keep *= k;
			scale /= k;
			key = joinKey( key, s, reflected );
			const mn::D3 da0 = dn0 * sgn, da1 = dn1 * sgn;
			const double dc0 = -( mn::dot( dd0, nn ) + mn::dot( d, da0 ) ), dc1 = -( mn::dot( dd1, nn ) + mn::dot( d, da1 ) );
			mn::D3 wi, dw0, dw1;
			if( reflected ){
				wi = d + nn * ( 2.0 * ci );
				dw0 = dd0 + ( nn * dc0 + da0 * ci ) * 2.0;
				dw1 = dd1 + ( nn * dc1 + da1 * ci ) * 2.0;
			}
			else{
				const double q = eta * ci - ct, qc = eta - eta * eta * ci / ct;
				wi = d * eta + nn * q;
				dw0 = dd0 * eta + nn * ( qc * dc0 ) + da0 * q;
				dw1 = dd1 * eta + nn * ( qc * dc1 ) + da1 * q;
			}
			const double wl = mn::len( wi );
			if( !( wl > 1e-10 ) ) break;
			if( mn::blendedOver( n, g ) && !lamp::glassWay( reflected, mn::dot( d, g ), mn::dot( wi, g ) ) ) break;
			d = wi * ( 1.0 / wl );
			dd0 = ( dw0 - d * mn::dot( d, dw0 ) ) * ( 1.0 / wl );
			dd1 = ( dw1 - d * mn::dot( d, dw1 ) ) * ( 1.0 / wl );
			from = p;
			gn = g;
		}

		double a = 0.0, b = 0.0, e = 0.0;
		if( on ) on = joinInPlane( df0, df1, D - p, a, b );
		if( on ) e = mn::len( D - p );
		if( on && fabs( a ) < 1e-5 && fabs( b ) < 1e-5 ){		// meshjoin::SOLVED
			// e: how far D is off the surface the chain lands on, which is mostly the rounding of D
			//  itself (on the card up to 1e-5 of its size); on the film the answer is exact
			if( !( e < JOIN_OFF * ( 1.0 + mn::len( D ) ) && fabs( x - mx ) <= 0.5 * cell && fabs( y - my ) <= 0.5 * cell ) ) return 0;
			if( in->film ){
				const float ex = (float)( x - in->fx ), ey = (float)( y - in->fy );
				if( !( fabsf( ex ) < JOIN_SAME && fabsf( ey ) < JOIN_SAME )
					&& !( mn::len( df0 * ex + df1 * ey ) < JOIN_SAME_AT * ( 1.0 + mn::len( D ) ) ) ) return 0;
			}
			const double area = mn::len( mn::cross( df0, df1 ) );
			if( !( area > 0.0 ) ) return 0;
			out->T = T;
			out->back = mnF( d * -1.0 );
			out->fx = (float)x;  out->fy = (float)y;
			out->keep = (float)keep;  out->area = (float)area;
			return 1;
		}
		if( !on || !( e < err ) ){		// too far: half of it
			sx *= 0.5;  sy *= 0.5;
			continue;
		}
		gx = x;  gy = y;  sx = a;  sy = b;  err = e;
	}
	return 0;
}

static __forceinline__ __device__ int joinSolve( const JoinIn& in, JoinOut& out ){
	return optixContinuationCall<int, const JoinIn*, JoinOut*>( 3, &in, &out );
}

// what is counted for the report (gpu_host.cc): light in 1/1024ths
static __forceinline__ __device__ void joinCount( int what, float light = -1.0f ){
	if( !params.join.counts ) return;		// (mrt-193: merged pictures have no join through glass to report)
	atomicAdd( params.join.counts + what, light < 0.0f ? 1ull : (unsigned long long)( fminf_( light, 1e12f ) * 1024.0f + 0.5f ) );
}

// Scene::meshSeen: the density, for lamp::ratio's `seen`, of the camera path that left along
//  camD and met D on surf by way of chain (key, len); 0: a lamp path does not find it
static __device__ __noinline__ float joinSeen( float3 D, int surf, float3 camD, unsigned long long key, int len, float time ){
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	const float t = C.wr / dot( camD, C.W );
	if( !( t > 0.0f ) ) return 0.0f;
	JoinIn in;
	in.fx = ( dot( camD, C.U ) * t - C.llu ) / C.ru;
	in.fy = ( dot( camD, C.Vv ) * t - C.llv ) / C.rv;
	const int i = (int)floorf( in.fx / params.join.cell ), j = (int)floorf( in.fy / params.join.cell );
	if( i < 0 || j < 0 || i >= params.join.nx || j >= params.join.ny ) return 0.0f;
	const int* first = params.join.first + ( (size_t)j * params.join.nx + i );
	joinCount( JOIN_ASKED );
	bool had = false;
	for( int k = first[0]; k < first[1]; k++ ){
		// (mesh_join_fill has several of a chain: the first that finds the path has it, programs.cu joinStep)
		const GpuJoinStart& w = params.join.starts[k];
		if( w.key != key || w.len != len ) continue;
		had = true;
		if( w.surf != surf || !joinAbout( w, D ) ) continue;
		in.D = D;  in.surf = surf;  in.start = k;  in.film = 1;  in.time = time;
		JoinOut f;
		if( !joinSolve( in, f ) ) continue;
		joinCount( JOIN_FOUND );
		return f.keep / ( f.area * w.often );
	}
	if( !had ) joinCount( JOIN_NO_START );
	return 0.0f;
}

// Scene::meshFind: goes over the starts that may land on D, each with its own chance
struct JoinWalk {
	enum { DEEP = 48 };
	int stack[DEEP], n = 0, at = 0, end = 0;		// nodes to open; the open leaf's starts left
	float leaf = 1.0f;							// the open leaf's `often`
	__device__ __forceinline__ void enter( float3 D, int i, float from, Rng& rng ){
		const GpuJoinNode& q = params.join.nodes[i];
		if( !( D.x >= q.lo.x && D.x <= q.hi.x && D.y >= q.lo.y && D.y <= q.hi.y && D.z >= q.lo.z && D.z <= q.hi.z ) ) return;
		if( ( q.often >= from || rng.uniform() * from < q.often ) && n < DEEP ) stack[n++] = i;
	}
	// the next start picked, or -1
	__device__ __forceinline__ int next( float3 D, int surf, Rng& rng ){
		for( ;; ){
			while( at < end ){
				const int k = params.join.order[at++];
				const GpuJoinStart& w = params.join.starts[k];
				if( w.surf == surf && ( w.often >= leaf || rng.uniform() * leaf < w.often ) && joinAbout( w, D ) ) return k;
			}
			if( n == 0 ) return -1;
			const GpuJoinNode& q = params.join.nodes[stack[--n]];
			if( q.count ){ at = q.left;  end = q.left + q.count;  leaf = q.often; }
			else{ enter( D, q.left, q.often, rng );  enter( D, q.left + 1, q.often, rng ); }
		}
	}
};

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
	float3 sum;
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

// mrt-199: the hint the points' threads are put in order by (OptiX 9.1 guide 8: optixReorder, from a ray generation program
//  only): bit 7 a hit, bit 6 a surface the way goes on at (glass, or a sharp mirror share the points take), bits 5-0 the
//  primitive's number / 256 (the lathe meshes are numbered ring by ring, so near numbers lie near). A hint and no more
static __device__ __noinline__ unsigned imageHint(){
	if( !optixHitObjectIsHit() ) return 0u;
	const OptixPrimitiveType pt = optixGetPrimitiveType( optixHitObjectGetHitKind() );
	if( pt != OPTIX_PRIMITIVE_TYPE_TRIANGLE && pt != OPTIX_PRIMITIVE_TYPE_CUSTOM ) return 1u << 7;		// (a strand)
	const unsigned prim = optixHitObjectGetPrimitiveIndex() + (unsigned)params.instBase[optixHitObjectGetInstanceId()];
	const unsigned bits = params.lamp.surf[pt == OPTIX_PRIMITIVE_TYPE_TRIANGLE ? params.triangles[prim].surface : params.spheres[prim].surface].bits;		// (custom: a sphere, as in reorderHint)
	return 1u << 7 | ( bits & ( LAMP_GLASS | LAMP_IMAGE_MIRROR ) ? 1u << 6 : 0u ) | ( prim >> 8 & 63u );
}
// traceClosest, with the threads put in order between the hit and its program (only from __raygen__images): the same ray,
//  payloads and Hit as traceMask's. Not where traceClosest has steps of its own (strands, edge shells)
template<bool SORT> static __forceinline__ __device__ Hit imageTrace( float3 o, float3 d, float time ){
	if constexpr( !SORT ) return traceClosest( o, d, 0.0f, INF, -1, time );		// (the callable: never optixReorder)
	else{
	if( !params.lampSeen.reorder || params.curveInside || params.hasShells ) return traceClosest( o, d, 0.0f, INF, -1, time );		// (strands, edge shells: as before)
	unsigned p0 = 0, p1 = (unsigned)-1, p2 = HIT_MISS, p3 = 0, p4 = 0;
	optixTraverse( params.handle, o, d, 0.0f, INF, time, OptixVisibilityMask( 1 ), OPTIX_RAY_FLAG_NONE, 0, 1, 0, p0, p1, p2, p3, p4 );
	optixReorder( imageHint(), 8 );
	optixInvoke( p0, p1, p2, p3, p4 );
	Hit h;
	h.time = time;
	h.t = __uint_as_float( p0 );  h.prim = p1;  h.kind = p2;
	h.b1 = __uint_as_float( p3 );  h.b2 = __uint_as_float( p4 );
	return h;
	}
}

// mrt-199: lights.h's nearestTracedLight with lightIntersect inlined, for the points alone (GpuImages::inlineLights): there it
//  is one called copy (MRT_HD_CALL), so each lamp's test is a call, around which the lane's live registers are kept and
//  read back. The same arithmetic, line for line (what is changed there is to be changed here); the same bytes is checked
//  by the picture's md5, as inlining may join a multiply and an add another way
static __forceinline__ __device__ bool imageLightIntersect( const GpuLight& L, float3 o, float3 d, float t0, float t1, float& t, bool& front ){
	if( !L.traced ) return false;
	if( L.shape == LIGHT_RECT ){
		const float denom = dot( d, L.normal );
		if( fabsf( denom ) < 1e-6f ) return false;		// in the panel's plane (scene.cc)
		t = dot( L.position - o, L.normal ) / denom;
		if( !( t > t0 && t < t1 ) ) return false;
		const float3 q = o + d * t - L.position;
		if( fabsf( dot( q, L.rectU ) ) > 0.5f * L.width || fabsf( dot( q, L.rectV ) ) > 0.5f * L.height )
			return false;
		front = denom < 0.0f;
		return true;
	}
	const float3 oc = o - L.position;
	const float b = dot( oc, d ), c = dot( oc, oc ) - L.radius * L.radius;
	const float3 perp = oc - d * b;
	const float disc = L.radius * L.radius - dot( perp, perp );
	if( disc < 0.0f ) return false;
	const float sq = sqrtf( disc );
	const float q = b > 0.0f ? -( b + sq ) : -( b - sq );
	float tn = q, tf = c / q;
	if( q == 0.0f ){ tn = -sq;  tf = sq; }
	if( tn > tf ){ const float x = tn;  tn = tf;  tf = x; }
	if( tn > t0 && tn < t1 ) t = tn;
	else if( tf > t0 && tf < t1 ) t = tf;
	else return false;
	front = c > 0.0f;
	return true;
}
static __forceinline__ __device__ int imageNearestLight( float3 o, float3 d, float t0, float t1, float& t, bool& front ){
	int hit = -1;
	for( int i = 0; i < params.numLights; i++ ){
		float tl;
		bool fl;
		if( imageLightIntersect( params.lights[i], o, d, t0, t1, tl, fl ) ){ t1 = tl;  t = tl;  front = fl;  hit = i; }
	}
	return hit;
}

// one ray of a lane's walk, and the ways on from where it lands: Scene::glassWays
//  mrt-199: tTrace, tLights: clock64() after the trace and after the lamps' tests (GpuImages::clocks); active: the warp's lanes after the trace
//  wait: the lane's waiting branches, in the lanes' buffer (ImageHot)
// mrt-199: a film point's own random numbers: xoshiro256**'s state filled by SplitMix64 (sampling.h splitmix64), chained over all
//  that makes the point unique, each mixed in before the next: the render's seed (a frame of a --sequence has its own), the phase
//  (counting, marking, a probe), its pixel, its cell and its number in the cell. prng.di.unimi.it: "We suggest to use SplitMix to
//  initialize the state of a generator starting from a 64-bit seed"; splitmix64.c: "an excellent choice to fill the state of other
//  generators starting from a seed". No point's numbers depend on another's, so the jobs may cut the points anywhere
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
template<bool SORT> static __forceinline__ __device__ void imageRay( ImageHot& L, ImageAt* wait, long long& tTrace, long long& tLights, unsigned& active ){
	ImageAt& a = L.at;
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	L.going = false;
	const float3 dir = mnF( a.d ), o = a.len ? leave( mnF( a.from ), a.gn, dir ) : C.eye;
	const Hit h = imageTrace<SORT>( o, dir, L.time );
	tTrace = tLights = clock64();
	active = __popc( __activemask() );
	float t = h.kind == HIT_MISS ? INF : h.t, tl;
	bool front = false;
	const int hl = params.numTraced <= 0 ? -1 : params.lampSeen.inlineLights ? imageNearestLight( o, dir, 0.0f, t, tl, front )
		: nearestTracedLight( params, o, dir, 0.0f, t, tl, front );
	if( hl >= 0 ) t = tl;
	for( int k = 0; a.len && k < params.numLights; k++ ){
		const GpuLight& Lt = params.lights[k];
		if( !Lt.traced && lightHitBy( Lt, o, dir, tl ) && tl < t && lightEmitsToward( Lt, o ) ) return;
	}
	tLights = clock64();
	if( hl >= 0 ){
		if( !front || !a.len ) return;
		if( params.lampSeen.marking ){		// mrt-193: a marking point's find is its cell's mark, and no light (many lanes may write the same 1)
			if( max3( a.T ) > 0.0f && !params.lampSeen.probe ) params.lampSeen.marks[L.markAt] = 1;		// (mrt-199: a probe's points mark nothing)
			return;
		}
		const GpuLight& Lt = params.lights[hl];
		const float3 E = mul( Lt.color * ( PI / lightSolidAngle( Lt, C.eye ) ), a.T );
		const float own = L.own * imageShare( max3( a.T ) );
		const float3 add = E / ( params.lampSeen.n * a.k + own );
		if( unsigned long long* ps = params.lampSeen.pixelSum ){		// (mrt-199: by pixel, whole numbers)
			ps += 3 * (size_t)( ( L.job - 1 ) / params.lampSeen.jobsEach );
			atomicAdd( ps, imageFixed( add.x ) );  atomicAdd( ps + 1, imageFixed( add.y ) );  atomicAdd( ps + 2, imageFixed( add.z ) );
		}
		else L.sum = L.sum + add;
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

// a lane's share of a launch: run by the points' own ray generation program (__raygen__images), or with MRT_IMAGE_CC=1
//  as SBT callable 4, as before mrt-199 (gpu_host.cc launchImages)
//  mrt-199, DIRECT (GpuImages::direct, MRT_IMAGE_DIRECT=1, to time it): the lane's state worked on where it lies, in the lanes'
//  buffer, not in a copy held in registers. The copy is live across each trace, so it is kept and read back there (the
//  points' raygen's continuation stack: 352 B a thread, MEASURED, o/comp.g4.log); in place, only the lane's address is.
//  The same arithmetic, the same order: the same picture
template<bool SORT, bool DIRECT = false> static __forceinline__ __device__ void imageRun( ImageLane* lane ){
	const GpuImages& G = params.lampSeen;
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	ImageHot copy;
	if constexpr( !DIRECT ) copy = lane->h;
	ImageHot& L = DIRECT ? lane->h : copy;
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
			L.sum = f3( 0 );
			L.waiting = 0;  L.going = false;
			const int pixel = G.pixels[j / G.jobsEach], r = (int)( j % G.jobsEach );
			// mrt-193: the marking points have random numbers of their own, as Scene::markLampImages'
			//  mrt-199: and a probe's points (GpuImages::probe) their own again: the marking points' are as they were
			const unsigned long long stream = params.seed ^ ( G.probe ? 0x2545F4914F6CDD1DULL : G.marking ? 0xB7E151628AED2A6BULL : 0x5D8E3A1B7C4F2069ULL );
			int count = G.probe ? G.probe : G.markEach, cell = 0;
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
			// (one shift for all the points of a cell; of a pixel: the marking ones, and with 1 cell, where it is the shift of before the cells)
			L.rng.seed( stream, (unsigned long long)pixel + ( (unsigned long long)cell << 32 ), 2 );
			L.u0 = L.rng.uniformD();  L.v0 = L.rng.uniformD();
			if( !G.pointSeed ) L.rng.seed( stream, (unsigned long long)j, 3 );		// (mrt-199: else each point's own, below)
		}
		const int j = L.job - 1;
		if( !L.going && L.waiting ){ L.at = lane->wait[--L.waiting];  L.going = true; }
		if( !L.going ){
			if( L.pointRays ) pointEnds();
			if( L.point >= L.end ){ if( !G.marking && G.out ) G.out[j] = L.sum;  if( G.jobRays ) G.jobRays[j] = L.jobRays;  L.job = 0;  continue; }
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
			if( G.pointSeed ) imagePointSeed( L.rng, G.probe ? 3 : G.marking ? 2 : 1, pixel, G.marking ? 0 : j % G.jobsEach / G.parts, L.point );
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
		imageRay<SORT>( L, lane->wait, tTrace, tLights, active );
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
	if constexpr( !DIRECT ) lane->h = L;
}
static __forceinline__ __device__ ImageLane* imageLaneAt(){ return (ImageLane*)( params.lampSeen.lanes + (size_t)optixGetLaunchIndex().x * IMAGE_LANE_BYTES ); }
extern "C" __device__ void __continuation_callable__image( ImageLane* lane ){ imageRun<false>( lane ); }
static __forceinline__ __device__ void imageLane(){ optixContinuationCall<void, ImageLane*>( 4, imageLaneAt() ); }
// mrt-199: the points' launches by a ray generation program of their own. OptiX 9.1 guide, 15.2: continuation callables
//  "need to be executed by the scheduler to support recursive rays with optixTrace. This support of recursion may result in
//  additional overhead"; a ray generation program traces with no callable between
extern "C" __global__ void __raygen__images(){
	if( params.lampSeen.direct ) imageRun<true, true>( imageLaneAt() );
	else imageRun<true>( imageLaneAt() );
}
