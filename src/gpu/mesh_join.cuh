// mrt-174: lamp paths joined to the camera through glass meshes, on the GPU: mesh_join.cc's
//  meshSolve, meshFind and meshSeen (src/mesh_join.h says what they do and why it adds up).
//  Compiled only into the IRs with MRT_MESH_JOIN (Makefile), and included by programs.cu after
//  mnee.cuh, whose double hit (mneeHitD) it uses.
//
//  The table of starts is the CPU's (gpu_host.cc). One continuation callable (SBT callable 2)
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

// what the camera's ray at film point (x, y) comes to by way of a chain (its bits and length):
//  the first surface after it, where it lands, and how that point moves with the film point
struct JoinWent { float3 T;  double keep;  unsigned long long key;  mn::D3 p, d, df0, df1;  int surf, light; };

// Scene::meshChain; toLamp: what it meets after the chain has to be a traced light's front (q.light),
//  else it has to be a surface
static __forceinline__ __device__ bool joinGo( double x, double y, unsigned chain, int len, bool toLamp, float time, JoinWent& q ){
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	const mn::D3 U = mnD( C.U ), V = mnD( C.Vv ), W = mnD( C.W );
	const mn::D3 fu = U * (double)C.ru, fv = V * (double)C.rv;
	mn::D3 d = U * ( C.llu + x * C.ru ) + V * ( C.llv + y * C.rv ) + W * (double)C.wr;
	const double l = mn::len( d );
	d = d * ( 1.0 / l );
	mn::D3 dd0 = ( fu - d * mn::dot( d, fu ) ) * ( 1.0 / l ), dd1 = ( fv - d * mn::dot( d, fv ) ) * ( 1.0 / l );
	mn::D3 from = mnD( C.eye ), df0 = mn::d3( 0, 0, 0 ), df1 = df0, p = from, gn = d;
	double scale = 1.0;
	q.keep = 1.0;  q.T = f3( 1 );  q.key = 0;  q.light = -1;
	for( int i = 0; i <= len; i++ ){
		const float3 dir = mnF( d ), o = i ? leave( mnF( from ), mnF( gn ), dir ) : C.eye;
		const Hit h = traceClosest( o, dir, 0.0f, INF, -1, time );
		const float ht = h.kind == HIT_MISS ? INF : h.t;
		float tl;
		bool front = false;
		const int hl = params.numTraced > 0 ? nearestTracedLight( params, o, dir, 0.0f, ht, tl, front ) : -1;
		if( hl >= 0 && !( toLamp && i == len && front ) ) return false;
		const float tLamp = tl;
		bool lit = false;
		for( int k = 0; i && k < params.numLights; k++ ){
			const GpuLight& Lt = params.lights[k];
			if( !Lt.traced && lightHitBy( Lt, o, dir, tl ) && tl < ( hl >= 0 ? tLamp : ht ) && lightEmitsToward( Lt, o ) ) lit = true;
		}
		if( lit ) return false;
		if( toLamp && i == len ){ q.light = hl;  return hl >= 0; }
		if( h.kind != HIT_TRIANGLE && h.kind != HIT_SPHERE ) return false;
		const int s = hitSurface( h );
		const int bits = params.lamp.surf[s].bits;
		mn::D3 n, g;
		mn::Shape sh;
		if( !mneeHitD( h, from, d, p, n, g, sh ) ) return false;
		const double cf = mn::dot( d, g ), t = mn::len( p - from );
		if( !( fabs( cf ) > 1e-9 ) ) return false;
		mn::D3 dp0 = df0 + dd0 * t, dp1 = df1 + dd1 * t;
		dp0 = dp0 - d * ( mn::dot( dp0, g ) / cf );
		dp1 = dp1 - d * ( mn::dot( dp1, g ) / cf );
		df0 = dp0;  df1 = dp1;
		if( i == len ){ q.surf = s;  q.p = p;  q.d = d;  q.df0 = df0;  q.df1 = df1;  return true; }
		if( !( bits & LAMP_GLASS ) ) return false;

		const mn::D3 dn0 = mn::normalMove( sh, p, dp0 ), dn1 = mn::normalMove( sh, p, dp1 );
		const GpuMaterial& m = params.materials[s];
		const bool entering = mn::dot( d, n ) < 0.0, reflected = chain >> i & 1;
		if( !entering ) q.T = mul( q.T, beer( m.glass.ext, (float)t ) );
		const double ior = m.glass.ior, eta = entering ? 1.0 / ior : ior, sgn = entering ? 1.0 : -1.0;
		const mn::D3 nn = n * sgn;
		const double ci = fmin( 1.0, -mn::dot( d, nn ) ), s2 = eta * eta * fmax( 0.0, 1.0 - ci * ci );
		double F = 1.0, ct = 0.0;
		if( s2 < 1.0 ){
			ct = sqrt( 1.0 - s2 );
			const double rs = ( eta * ci - ct ) / ( eta * ci + ct ), rp = ( ci - eta * ct ) / ( ci + eta * ct );
			F = 0.5 * ( rs * rs + rp * rp );
		}
		const double share = reflected ? F : 1.0 - F;
		if( !( share > 0.0 ) || ( !reflected && !( ct > 0.0 ) ) ) return false;
		q.T = q.T * (float)share;
		const double k = fmin( 1.0, scale * (double)max3( q.T ) / 0.01 );		// glass_split.h: a weak branch goes on at the floor
		if( !( k > 0.0 ) ) return false;
		q.keep *= k;
		scale /= k;
		q.key = joinKey( q.key, s, reflected );
		const mn::D3 da0 = dn0 * sgn, da1 = dn1 * sgn;
		const double dc0 = -( mn::dot( dd0, nn ) + mn::dot( d, da0 ) ), dc1 = -( mn::dot( dd1, nn ) + mn::dot( d, da1 ) );
		mn::D3 wi, dw0, dw1;
		if( reflected ){
			wi = d + nn * ( 2.0 * ci );
			dw0 = dd0 + ( nn * dc0 + da0 * ci ) * 2.0;
			dw1 = dd1 + ( nn * dc1 + da1 * ci ) * 2.0;
		}
		else{
			const double qn = eta * ci - ct, qc = eta - eta * eta * ci / ct;
			wi = d * eta + nn * qn;
			dw0 = dd0 * eta + nn * ( qc * dc0 ) + da0 * qn;
			dw1 = dd1 * eta + nn * ( qc * dc1 ) + da1 * qn;
		}
		const double wl = mn::len( wi );
		if( !( wl > 1e-10 ) ) return false;
		d = wi * ( 1.0 / wl );
		dd0 = ( dw0 - d * mn::dot( d, dw0 ) ) * ( 1.0 / wl );
		dd1 = ( dw1 - d * mn::dot( d, dw1 ) ) * ( 1.0 / wl );
		from = p;
		gn = g;
	}
	return false;
}

// Scene::meshSolve, with Scene::meshChain in it (one place in the program that traces a ray)
extern "C" __device__ int __continuation_callable__join( const JoinIn* in, JoinOut* out ){
	const GpuJoinStart& w = params.join.starts[in->start];
	if( w.surf != in->surf ) return 0;
	const mn::D3 D = mnD( in->D );
	const double cell = params.join.cell, mx = (double)w.fx + w.offx, my = (double)w.fy + w.offy;		// its cell's middle
	double gx = w.fx, gy = w.fy, sx, sy, err = mn::len( D - mnD( w.p ) );
	if( !joinAsk( w, D, sx, sy ) ) return 0;
	for( int traced = 0; traced < 12; traced++ ){
		const double x = gx + sx, y = gy + sy;
		const double far = ( traced == 11 ? 0.5 : 3.0 ) * cell;		// an answer lies in the cell, so the last step has to
		if( !( fabs( x - mx ) <= far && fabs( y - my ) <= far ) ) return 0;

		JoinWent q;
		bool on = joinGo( x, y, w.bits, w.len, false, in->time, q ) && q.surf == w.surf && q.key == w.key;		// it went that way, and landed on D's surface
		const mn::D3 p = q.p, df0 = q.df0, df1 = q.df1;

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
			out->T = q.T;
			out->back = mnF( q.d * -1.0 );
			out->fx = (float)x;  out->fy = (float)y;
			out->keep = (float)q.keep;  out->area = (float)area;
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
	return optixContinuationCall<int, const JoinIn*, JoinOut*>( 2, &in, &out );
}

// what is counted for the report (gpu_host.cc): light in 1/1024ths
static __forceinline__ __device__ void joinCount( int what, float light = -1.0f ){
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
		// (mesh_join_fill has several of a chain: the first that finds the path has it, joinOwns)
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

// Scene::meshOwns: does no earlier start of its cell find the path that start `start` found (f)?
static __device__ __noinline__ bool joinOwns( const JoinIn& asked, const JoinOut& f ){
	const GpuJoinStart& own = params.join.starts[asked.start];
	const int i = (int)floorf( ( own.fx + own.offx ) / params.join.cell ), j = (int)floorf( ( own.fy + own.offy ) / params.join.cell );
	if( i < 0 || j < 0 || i >= params.join.nx || j >= params.join.ny ) return true;
	JoinIn in = asked;
	in.film = 1;  in.fx = f.fx;  in.fy = f.fy;
	for( int k = params.join.first[(size_t)j * params.join.nx + i]; k < asked.start; k++ ){
		const GpuJoinStart& w = params.join.starts[k];
		if( w.key != own.key || w.len != own.len || w.surf != own.surf || !joinAbout( w, in.D ) ) continue;
		in.start = k;
		JoinOut g;
		if( joinSolve( in, g ) ) return false;
	}
	return true;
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

//////////// mrt-182: the lamps' images in glass (src/lamp_image.h, lamp_image.cc) ////////////
// The boxes are the CPU's (gpu_host.cc). A film point's chain is followed in doubles by one callable
//  (SBT callable 3), for the boxes' points and for the camera's finds. A find's film point is the one
//  its ray gives in floats, some 1e-4 of a pixel off; inside a box that point counts only if
//  the walk in doubles reaches the lamp from there too, as for the box's own points

struct ImageIn { double x, y;  unsigned bits;  int len;  float time; };
struct ImageOut { float3 T;  float keep;  unsigned long long key;  int light; };
extern "C" __device__ int __continuation_callable__image( const ImageIn* in, ImageOut* out ){
	JoinWent q;
	if( !joinGo( in->x, in->y, in->bits, in->len, true, in->time, q ) ) return 0;
	out->T = q.T;  out->keep = (float)q.keep;  out->key = q.key;  out->light = q.light;
	return 1;
}
static __forceinline__ __device__ int imageGo( const ImageIn& in, ImageOut& out ){
	return optixContinuationCall<int, const ImageIn*, ImageOut*>( 3, &in, &out );
}
static __forceinline__ __device__ void imageCount( int what, float light = -1.0f ){
	atomicAdd( params.lampSeen.counts + what, light < 0.0f ? 1ull : (unsigned long long)( fminf_( light, 1e12f ) * 1024.0f + 0.5f ) );
}
static __forceinline__ __device__ double imageDensityOf( const GpuImageBox& b ){
	return b.count / ( 4.0 * fabs( b.e[0] * b.e[3] - b.e[1] * b.e[2] ) );
}

// Scene::lampImageDensity
static __forceinline__ __device__ double imageDensity( int pixel, unsigned long long key, int len, int light, double x, double y, unsigned& bits, bool& whole ){
	double sum = 0.0;
	whole = false;
	for( int i = params.lampSeen.first[pixel]; i < params.lampSeen.first[pixel + 1]; i++ ){
		const GpuImageBox& b = params.lampSeen.boxes[i];
		if( b.key != key || b.len != len || b.light != light ) continue;
		bits = b.bits;
		if( !b.count ){ whole = true;  continue; }
		const double det = b.e[0] * b.e[3] - b.e[1] * b.e[2], dx = x - b.c[0], dy = y - b.c[1];
		if( fabs( dx * b.e[3] - dy * b.e[2] ) <= fabs( det ) && fabs( dy * b.e[0] - dx * b.e[1] ) <= fabs( det ) ) sum += imageDensityOf( b );
	}
	return sum;
}

// Scene::lampImageWeight
static __device__ __noinline__ float imageWeight( int light, float3 camD, unsigned long long key, int len, float time, float brings ){
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	const mn::D3 d = mnD( camD );
	const double t = C.wr / mn::dot( d, mnD( C.W ) );
	if( !( t > 0.0 ) ) return 1.0f;
	ImageIn in;
	in.x = ( mn::dot( d, mnD( C.U ) ) * t - C.llu ) / C.ru;
	in.y = ( mn::dot( d, mnD( C.Vv ) ) * t - C.llv ) / C.rv;
	if( !( in.x >= 0.0 && in.y >= 0.0 && in.x < C.w && in.y < C.h ) ) return 1.0f;
	bool whole;
	const double boxes = imageDensity( (int)in.x + (int)in.y * C.w, key, len, light, in.x, in.y, in.bits, whole );
	if( !( boxes > 0.0 ) ){
		imageCount( whole ? IMAGE_WHOLE : IMAGE_MISSED, brings );
		if( !whole ) imageCount( IMAGE_MISSES );
		return 1.0f;
	}
	in.len = len;  in.time = time;
	ImageOut q;
	if( !imageGo( in, q ) || q.light != light || q.key != key ){
		imageCount( IMAGE_OFF, brings );
		return 0.0f;
	}
	imageCount( IMAGE_BY_CAMERA, brings );
	imageCount( IMAGE_FINDS );
	const double cam = (double)params.lampSeen.n * q.keep;
	return (float)( cam / ( cam + boxes ) );
}

// Scene::lampImagePixel, a stretch of one box's points: params.lampSeen.work[launch index x]
static __device__ __noinline__ void imageBox(){
	const int2 job = params.lampSeen.work[optixGetLaunchIndex().x];
	const int i = job.x;
	const GpuImageBox& b = params.lampSeen.boxes[i];
	const lamp::Cam<float3, float>& C = params.lamp.cam;
	const GpuLight& Lt = params.lights[b.light];
	Rng rng;
	rng.seed( params.seed ^ 0x5D8E3A1B7C4F2069ULL, (unsigned long long)i, 2 );
	const double u0 = rng.uniformD(), v0 = rng.uniformD();
	rng.seed( params.seed ^ 0x5D8E3A1B7C4F2069ULL, (unsigned long long)i, 3 + job.y );		// (the shutter's times)
	double sum[3] = { 0.0, 0.0, 0.0 };
	for( int k = job.y; k < b.count && k < job.y + IMAGE_POINTS; k++ ){
		double u = u0 + k * 0.7548776662466927, v = v0 + k * 0.5698402909980532;		// the R2 sequence
		u = 2.0 * ( u - floor( u ) ) - 1.0;
		v = 2.0 * ( v - floor( v ) ) - 1.0;
		ImageIn in;
		in.x = b.c[0] + u * b.e[0] + v * b.e[2];
		in.y = b.c[1] + u * b.e[1] + v * b.e[3];
		in.bits = b.bits;  in.len = b.len;  in.time = rng.uniform();
		if( !( in.x >= 0.0 && in.y >= 0.0 && in.x < C.w && in.y < C.h ) || (int)in.x + (int)in.y * C.w != b.pixel ) continue;
		ImageOut q;
		if( !imageGo( in, q ) || q.light != b.light || q.key != b.key ) continue;
		unsigned bits;
		bool whole;
		const double boxes = imageDensity( b.pixel, b.key, b.len, b.light, in.x, in.y, bits, whole );
		if( !( boxes > 0.0 ) ) continue;
		const float3 light = mul( Lt.color * ( PI / lightSolidAngle( Lt, C.eye ) ), q.T );
		const double w = 1.0 / ( (double)params.lampSeen.n * q.keep + boxes );
		sum[0] += light.x * w;  sum[1] += light.y * w;  sum[2] += light.z * w;
		imageCount( IMAGE_BY_BOXES, (float)( mean3( light ) / boxes ) * 1024.0f );
		imageCount( IMAGE_HITS );
	}
	params.lampSeen.out[optixGetLaunchIndex().x] = f3( (float)sum[0], (float)sum[1], (float)sum[2] );
}
