// mrt-100: traced caustics on the GPU, path.cc Scene::mneeDirect's twin (see the
//  comment block above it for the method: specular manifold sampling, Zeltner,
//  Georgiev & Jakob 2020, on the manifold Newton solver of shared/mnee.h).
//  Included by programs.cu before tracePath (it uses traceClosest, visible, leave).
//
//  One continuation callable (optixContinuationCall, SBT callable 0), one light per
//  call: it finds the chains and returns each one's direction at x0 and its weight
//  without the BSDF, which tracePath evaluates. Compiled once, outside the four
//  raygens' inlined tracePath copies, and with every ray and solve at one call site
//  (one loop: the first chain, then the SMS trials): inlined into tracePath, or a
//  noinline function with the solver's rays at several sites, the OptiX JIT ran for
//  more than 15 minutes at 7-9 GB (topics/optix-jit-double-trig-and-bloat).
//
//  The float rays only find which primitive a chain vertex lands on; the vertex
//  itself is re-intersected in double (mneeHitD), as Newton's |C| < 1e-7 needs.
//  Differences from the CPU, none of which moves the mean:
//  - a CPU quad is one mirror prim, here two triangles (the pick's K differs);
//  - the cone frame of a glass seed (mn::frameOf here, frameAround there);
//  - the glass objects are in surface order here, scene-file order there.
//  Motion blur: moving glass and mirrors, spheres and triangles, are solved where they are at the sample's time (mrt-122
//  mirrors, mrt-125 glass; the CPU does so too); a glass object's seeds go to its bounds over all its shutter keys
//  (gpu_host.cc, as the CPU's AccelPrim bounds). A mesh whose shape is keyed is no caster, on either.

namespace mn = mrt::mnee;

static __forceinline__ __device__ mn::D3 mnD( float3 v ){ return mn::d3( v.x, v.y, v.z ); }
static __forceinline__ __device__ float3 mnF( const mn::D3& v ){ return f3( (float)v.x, (float)v.y, (float)v.z ); }

#define MN_PI_D 3.14159265358979323846
static __forceinline__ __device__ Hit mneeTrace( float3 o, float3 d, float time ){
	return traceClosest( o, d, 0.0f, INF, -1, time );
}
static __forceinline__ __device__ bool mneeVisible( float3 o, float3 d, float tmax, float time ){
	float3 trs = f3( 1 );
	return visible( o, d, tmax, -1, trs, time ) && trs.x == 1.0f && trs.y == 1.0f && trs.z == 1.0f;
}

enum { SMS_MAX_TRIALS_GPU = 256 };		// path.cc SMS_MAX_TRIALS

// mrt-122: surface surf's motion at time (decodeHit's: matrixAtTime when time > 0) in M.
//  false: it is where it was at t = 0
static __forceinline__ __device__ bool mneeMotion( int surf, float time, float M[12] ){
	const int mo = params.materials[surf].motion;
	if( mo < 0 || !( time > 0.0f ) ) return false;
	motionAt( mo, time, M );
	return true;
}
// a mirror sphere's centre and radius at time (sphere::intersect's radiusAtT); a mirror
//  triangle's corners and geometric normal (decodeHit's: GpuMotion::turns). The moved corners are float, as OptiX traces them; every double step of
//  a chain takes them from here, so the solver sees one surface
static __device__ void mneeSphereAt( const GpuSphere& S, float time, mn::D3& c, double& r ){
	float M[12];
	if( mneeMotion( S.surface, time, M ) ){ c = mnD( xformPoint( M, S.center ) );  r = (double)( M[0] * S.radius ); }
	else{ c = mnD( S.center );  r = S.radius; }
}
static __device__ void mneeTriAt( const GpuTriangle& T, float time, mn::D3& v0, mn::D3& v1, mn::D3& v2, mn::D3& n ){
	float M[12];
	if( mneeMotion( T.surface, time, M ) ){
		v0 = mnD( xformPoint( M, T.v0 ) );  v1 = mnD( xformPoint( M, T.v1 ) );  v2 = mnD( xformPoint( M, T.v2 ) );
		n = mnD( params.motions[params.materials[T.surface].motion].turns ? normalize( cofactorTimes( M, T.n ) ) : T.n );
	}
	else{ v0 = mnD( T.v0 );  v1 = mnD( T.v1 );  v2 = mnD( T.v2 );  n = mnD( T.n ); }
}

// the hit h of the ray o + t d (d unit), again in double: position, shading and
//  geometric normal, the solver's Shape, where the prim is at h.time, as decodeHit has it. false: not a sphere or scene triangle.
//  mrt-206: FOLLOW: a mesh whose shape is keyed too (the lamp images' points, mesh_join.cuh, which refract by n and gn and need no Shape of it)
template<bool FOLLOW = false> static __device__ bool mneeHitD( const Hit& h, const mn::D3& o, const mn::D3& d,
		mn::D3& p, mn::D3& n, mn::D3& gn, mn::Shape& sh ){
	sh = mn::Shape();
	if( h.kind == HIT_SPHERE ){
		const GpuSphere& S = params.spheres[h.prim];
		mn::D3 c;
		double r;
		mneeSphereAt( S, h.time, c, r );
		const mn::D3 oc = o - c;
		const double b = mn::dot( oc, d ), disc = b * b - ( mn::dot( oc, oc ) - r * r );
		if( !( disc >= 0.0 ) ) return false;
		const double s = sqrt( disc ), t0 = -b - s, t1 = -b + s;
		const double t = fabs( t0 - (double)h.t ) <= fabs( t1 - (double)h.t ) ? t0 : t1;
		if( !( t > 0.0 ) ) return false;
		p = o + d * t;
		n = gn = mn::unit( p - c );
		if( r > 0.0 ){ sh.kind = 1;  sh.c = c;  sh.r = r; }		// (mirrored or turned past 90 degrees by its motion: no shape, as path.cc)
		return true;
	}
	if( h.kind != HIT_TRIANGLE || (int)h.prim >= params.shellBase ) return false;
	const GpuTriangle& T = params.triangles[h.prim];
	mn::D3 q0, q1, q2, tn;
#ifdef MRT_MESH_KEYS
	const int dk = keyedOf( h );
	if( dk >= 0 && !FOLLOW ) return false;	// a keyed mesh is no caster (material::isMovingMesh)
	float3 kg = f3( 0 ), kn = f3( 0 );
	if( dk >= 0 ){
		float3 pk[3];
		keyedNormals( h, dk, kg, kn, pk );
		q0 = mnD( pk[0] );  q1 = mnD( pk[1] );  q2 = mnD( pk[2] );  tn = mnD( kg );
	}
	else
#endif
	mneeTriAt( T, h.time, q0, q1, q2, tn );
	const mn::D3 e1 = q1 - q0, e2 = q2 - q0;
	const mn::D3 fn = mn::cross( e1, e2 );
	const double den = mn::dot( fn, d );
	if( !( fabs( den ) > 0.0 ) ) return false;
	const double t = mn::dot( q0 - o, fn ) / den;
	if( !( t > 0.0 ) ) return false;
	p = o + d * t;
	gn = mn::unit( tn );
	n = gn;
#ifdef MRT_MESH_KEYS
	if( dk >= 0 ){		// (a flat face's n is its gn, bit for bit: mn::blendedOver)
		if( kn.x != kg.x || kn.y != kg.y || kn.z != kg.z ) n = mn::unit( mnD( kn ) );
		return true;
	}
#endif
	if( T.smooth ){		// decodeHit's interpolated normal, on the face's side
		const double d11 = mn::dot( e1, e1 ), d12 = mn::dot( e1, e2 ), d22 = mn::dot( e2, e2 );
		const double dd = d11 * d22 - d12 * d12;
		if( !( fabs( dd ) > 1e-300 ) ) return true;
		const mn::D3 w = p - q0;
		const double w1 = mn::dot( w, e1 ), w2 = mn::dot( w, e2 );
		const double b1 = ( d22 * w1 - d12 * w2 ) / dd, b2 = ( d11 * w2 - d12 * w1 ) / dd;
		float3 c0 = T.n0, c1 = T.n1, c2 = T.n2;		// the corners' normals, turned with a mover's faces (polygon::faceAtTime)
		float M[12];
		if( mneeMotion( T.surface, h.time, M ) ){ c0 = cofactorTimes( M, c0 );  c1 = cofactorTimes( M, c1 );  c2 = cofactorTimes( M, c2 ); }
		const mn::D3 sn = mnD( c0 ) * ( 1.0 - b1 - b2 ) + mnD( c1 ) * b1 + mnD( c2 ) * b2;
		const double l = mn::len( sn );
		if( l > 1e-12 ){
			const double sg = mn::dot( sn, gn ) < 0.0 ? -1.0 : 1.0;
			n = sn * ( sg / l );
			sh.kind = 2;  sh.q0 = q0;  sh.e1 = e1;  sh.e2 = e2;
			sh.n0 = mnD( c0 );  sh.n1 = mnD( c1 );  sh.n2 = mnD( c2 );  sh.sgn = sg;
		}
	}
	return true;
}

// the ray o + t d (d unit) on one mirror prim only (path.cc intersectPrim), in double,
//  where the prim is at time (mrt-122)
static __device__ bool mneePrimT( const GpuMneeMirror& P, const mn::D3& o, const mn::D3& d, float time, double& t ){
	if( P.kind == HIT_SPHERE ){
		mn::D3 c;
		double r;
		mneeSphereAt( params.spheres[P.prim], time, c, r );
		const mn::D3 oc = o - c;
		const double b = mn::dot( oc, d ), disc = b * b - ( mn::dot( oc, oc ) - r * r );
		if( !( disc >= 0.0 ) ) return false;
		const double s = sqrt( disc );
		t = -b - s > 1e-9 ? -b - s : -b + s;
		return t > 1e-9;
	}
	mn::D3 q0, q1, q2, tn;		// Moller-Trumbore
	mneeTriAt( params.triangles[P.prim], time, q0, q1, q2, tn );
	const mn::D3 e1 = q1 - q0, e2 = q2 - q0;
	const mn::D3 pv = mn::cross( d, e2 );
	const double det = mn::dot( e1, pv );
	if( !( fabs( det ) > 1e-300 ) ) return false;
	const mn::D3 tv = o - q0;
	const double u = mn::dot( tv, pv ) / det;
	if( u < 0.0 || u > 1.0 ) return false;
	const mn::D3 qv = mn::cross( tv, e1 );
	const double v = mn::dot( d, qv ) / det;
	if( v < 0.0 || u + v > 1.0 ) return false;
	t = mn::dot( e2, qv ) / det;
	return t > 1e-9;
}

// the solver's ray casts (path.cc's Tracer): vertex i stays on its glass (same
//  material, same side; id >= 0) or on its mirror prim (id < 0: kind, prim)
struct MneeTracer {
	float time;
	mn::D3 gn0;				// x0's true normal (the first ray leaves along it)
	float off0, off[mn::MAXV];		// Shade::off, at x0 and at the chain's points
	int id[mn::MAXV];
	unsigned kind[mn::MAXV], prim[mn::MAXV];
	int surf[mn::MAXV];
	mn::D3 gn[mn::MAXV];
	__device__ bool project( int i, const mn::D3& o, const mn::D3& target, mn::Vtx& vx ){
		mn::D3 d = target - o;
		const double l = mn::len( d );
		// mrt-119: path.cc Tracer::project's guard (libgm's zero, 1e-10): a target that
		//  close to o is no direction, a degenerate chain (a point on a moving mirror's own
		//  face, as seeded at its base-pose centroid before mrt-122)
		if( !( l >= 1e-10 ) ) return false;
		d = d * ( 1.0 / l );
		const float3 df = mnF( d );
		const Hit h = mneeTrace( leave( mnF( o ), mnF( i ? gn[i - 1] : gn0 ), df, i ? off[i - 1] : off0 ), df, time );
		if( h.kind != HIT_TRIANGLE && h.kind != HIT_SPHERE ) return false;
		const int s = hitSurface( h );
		if( id[i] < 0 ){
			if( h.kind != kind[i] || h.prim != prim[i] ) return false;
		}
		else if( !params.materials[s].mneeGlass || params.materials[s].mneeId != id[i] )
			return false;
		mn::D3 p, n, g;
		mn::Shape sh;
		if( !mneeHitD( h, o, d, p, n, g, sh ) ) return false;
		if( id[i] >= 0 && ( mn::faceSide( sh, n, d ) < 0.0 ) != vx.entering ) return false;		// mrt-193: by the true face
		vx.p = p;  vx.n = n;  vx.sh = sh;
		surf[i] = s;  gn[i] = g;  off[i] = onFace( h, mnF( p ), mnF( g ) ).off;
		return true;
	}
};

// a direction from p into the sphere (c, r), uniform over its cone; from inside it,
//  uniform over all directions (path.cc smsConeDir)
static __device__ mn::D3 mneeConeDir( const mn::D3& p, const mn::D3& c, double r, double a, double b ){
	mn::D3 w = c - p;
	const double dl = mn::len( w );
	double cosMax = -1.0;
	if( dl > r ) cosMax = sqrt( fmax( 0.0, 1.0 - ( r / dl ) * ( r / dl ) ) );
	w = dl > 0.0 ? w * ( 1.0 / dl ) : mn::d3( 0, 0, 1 );
	const double ct = 1.0 - a * ( 1.0 - cosMax ), st = sqrt( fmax( 0.0, 1.0 - ct * ct ) ), ph = 2.0 * MN_PI_D * b;
	mn::D3 e1, e2;
	mn::frameOf( w, e1, e2 );
	// float sin/cos: the OptiX JIT segfaulted on libdevice's double __nv_sin/__nv_cos here.
	//  It is only the seed's direction (the trials draw from the same law): no bias
	float sf, cf;
	sincosf( (float)ph, &sf, &cf );
	return e1 * ( st * (double)cf ) + e2 * ( st * (double)sf ) + w * ct;
}

static __device__ bool mneeSame( const mn::Vtx* a, int ka, const mn::Vtx* b, int kb, double tol ){
	if( ka != kb ) return false;
	for( int i = 0; i < ka; i++ )
		if( mn::len( a[i].p - b[i].p ) > tol ) return false;
	return true;
}


// a solved chain's weight, without the BSDF and the seed's 1/p (path.cc contrib):
//  Pi(1 - F or R) Beer Le dw0/dA_y / p(y); wi its direction at x0. 0: no light
static __forceinline__ __device__ float3 mneeContrib( const GpuLight& Lt, int li, float lambda, const GpuSpectral& S,
		const mn::D3& x0, const mn::D3& y, const mn::D3& ny, bool area, double lightArea, double scale,
		const mn::Vtx* vx, int k, const MneeTracer& t, const float3& lamFac, float3& wi, GlassIn inside ){
	const float3 zero = f3( 0 );
	const mn::D3 xk = vx[k - 1].p;
	mn::D3 toY = y - xk;
	const double dY = mn::len( toY );
	if( !( dY > 1e-9 ) ) return zero;
	toY = toY * ( 1.0 / dY );
	mn::D3 ys, yt;
	if( area ){
		if( !( mn::dot( ny, xk - y ) > 0.0 ) || !lightEmitsToward( Lt, mnF( xk ) ) ) return zero;
		mn::frameOf( ny, ys, yt );
	}
	else
		mn::frameOf( toY * -1.0, ys, yt );
	// a spot: an area light's from y, the point it leaves (t-f04f26); a point light's from its centre
	const float sp = !Lt.spot ? 1.0f : area ? lightSpotToward( Lt, mnF( xk - y ) ) : lightSpot( Lt, mnF( xk ) );
	if( sp <= 0.0f ) return zero;

	// each vertex: the right sides, Fresnel or the mirror's R, Beer inside
	float3 T = f3( 1 );
	bool disp = false;		// mrt-108: through dispersive glass, solved at MneeIn::lamS
	for( int i = 0; i < k; i++ ){
		const mn::D3 a = i == 0 ? x0 : vx[i - 1].p, q = vx[i].p;
		const mn::D3 b = i + 1 < k ? vx[i + 1].p : y;
		mn::D3 din = q - a, dout = b - q;
		const double lin = mn::len( din ), lout = mn::len( dout );
		if( !( lin > 0.0 && lout > 0.0 ) ) return zero;
		din = din * ( 1.0 / lin );  dout = dout * ( 1.0 / lout );
		const double ci = mn::dot( din, vx[i].n ), co = mn::dot( dout, vx[i].n );
		const GpuMaterial& m = params.materials[t.surf[i]];
		if( inside && ( vx[i].ior <= 0.0 || vx[i].entering ) ) T = mul( T, beerOver( beerTop( inside ), (float)lin, lambda ) );		// mrt-203 (path.cc)
		if( vx[i].ior <= 0.0 ){
			if( !( ci * co < 0.0 ) ) return zero;		// a reflection stays on its side
			// mrt-193, mrt-202: by its true face too, a sheet's and an opaque mirror's (path.cc)
			if( !( mn::faceSide( vx[i].sh, vx[i].n, din ) * mn::faceSide( vx[i].sh, vx[i].n, dout ) < 0.0 ) ) return zero;
			// a sheet (mrt-108): its reflectance at this angle (Scene::shellReflectance)
			const float3 R = m.kind == MAT_SHEET ? shellReflectance( m, mnF( q ), t.time, (float)fmin( 1.0, fabs( ci ) ) ) : clamp01( m.reflect );
			T = mul( T, S.on && lambda > 0.0f ? f3( specReflectance( S, clamp01( R ), lambda ) ) : R );
			continue;
		}
		// mrt-193: through the true face too, going in as the chain says (lamp::glassWay; path.cc)
		const double gi = mn::faceSide( vx[i].sh, vx[i].n, din ), go = mn::faceSide( vx[i].sh, vx[i].n, dout );
		if( !( ci * co > 0.0 ) || !( gi * go > 0.0 ) || ( gi < 0.0 ) != vx[i].entering ) return zero;
		if( vx[i].alpha > 0.0 && ( ci < 0.0 ) != vx[i].facing ) return zero;		// rough: m on the side it was solved on
		if( m.glass.abbe > 0.0f ) disp = true;
		const double eta = vx[i].entering ? 1.0 / vx[i].ior : vx[i].ior;
		double cosI = fmin( 1.0, fabs( ci ) ), gw = 1.0;
		if( vx[i].alpha > 0.0 ){		// rough: Fresnel about m, and W / (1 - F) (mnee.h)
			gw = mn::roughG( vx[i], din * -1.0, dout, ( m.cures & CURE_BLUR ) != 0 );
			if( !( gw > 0.0 ) ) return zero;
			cosI = fmin( 1.0, -mn::dot( din, mn::roughM( vx[i] ) ) );
		}
		const double sin2T = eta * eta * fmax( 0.0, 1.0 - cosI * cosI );
		if( sin2T >= 1.0 ) return zero;		// total internal reflection
		T = T * ( ( 1.0f - fresnelDielectric( (float)cosI, (float)sqrt( 1.0 - sin2T ), (float)eta ) ) * (float)gw );
		if( !vx[i].entering ) T = mul( T, beerOver( t.surf[i], (float)lin, lambda ) );		// over the segment inside
		inside = beerThrough( inside, t.surf[i], vx[i].entering );
	}
	if( inside ) T = mul( T, beerOver( beerTop( inside ), (float)dY, lambda ) );		// (the lamp is in there too)
	// the last segment, to the light (a traced light holding y lets it through);
	//  a thin sheet in the way blocks it, as the CPU's occluded() does
	const float3 dyf = mnF( toY );
	if( !mneeVisible( leave( mnF( xk ), mnF( t.gn[k - 1] ), dyf, t.off[k - 1] ), dyf, (float)dY * ( 1.0f - 1e-4f ), t.time ) )
		return zero;
	double dwdA;
	if( !mn::measure( vx, k, x0, y, ys, yt, scale, dwdA ) ) return zero;
	wi = mnF( mn::unit( vx[0].p - x0 ) );
	const float3 C = lightAt( S, Lt, li, lambda, lambda ) * sp;
	// area: Le / p_A(y) = Le A; a point light: its intensity (path.cc)
	const double g = area ? MN_PI_D / (double)lightSolidAngle( Lt, mnF( xk ) ) * lightArea : MN_PI_D * (double)lightStrength( Lt );
	float3 c = mul( T, C ) * (float)( g * dwdA );
	if( disp ) c = mul( c, lamFac );
	return isfinite( c.x + c.y + c.z ) ? c : zero;
}

// mrt-156: path.cc MneeFrom and mneeTakes: glass object j's chains from there to y on the
//  light are the solver's; else the bounce's
struct MneeFrom { float3 p, ns; bool all; int rdepth; };
static __forceinline__ __device__ bool mneeTakes( const GpuLight& Lt, const MneeFrom& from, float3 y, int j ){
	const GpuMneeGlass& G = params.mneeGlass[j];
	if( from.all ) return true;
	return mn::solverTakes( from.p, from.ns, y, G.c, G.r, params.numMneeGlass, Lt.traced ? lightSampleArea( Lt ) : 0.0f );
}

#ifdef MRT_LAMP_ALL
// path.cc mirrorSides: a smooth-normal mirror's true face on the bounce's side both ways, as tracePath
//  asks (lampG); wi: the way there from x0, y: on the light
static __device__ bool mneeMirrorSides( const MneeTracer& t, const mn::Vtx& v, float3 wi, const mn::D3& y ){
	mn::D3 n = v.n, G = n;
	if( t.kind[0] == HIT_TRIANGLE ){ mn::D3 a, b, c;  mneeTriAt( params.triangles[t.prim[0]], t.time, a, b, c, G ); }
	const mn::D3 w = mnD( wi );
	if( mn::dot( n, w ) > 0.0 ) n = n * -1.0;
	if( mn::dot( G, n ) < 0.0 ) G = G * -1.0;
	return mn::dot( G, w ) < 0.0 && mn::dot( G, y - v.p ) > 0.0;
}
#endif

// the callable's arguments: the diffuse vertex x0 (true normal gn), one light,
//  the path's decisions for it (tracePath draws them, PSLOT_MNEE*)
struct MneeIn {
	float3 p, gn;		// gn: the true face
	float off;			// Shade::off
	int li;
	float lambda, time;
	// mrt-108: the wavelength dispersive glass is solved at: lambda, or (an RGB path,
	//  P.mneeDisp) one picked (PSLOT_MNEE_D) whose RGB weight / pdf is lamFac
	float lamS;
	float3 lamFac;
	GlassIn inside;		// mrt-203: the glasses p stands in
	// mrt-108, rough glass (P.mneeRough): chain vertex i's microfacet normal draw
	//  (PSLOT_MNEE_E/F), the same in all of the estimate's trials
	float ur[mn::MAXV][2];
	float u, v;		// the light point
	float um, ug;	// mirror pick, glass-object pick
	float ua, ub;	// the first seed's direction
	int glass;		// mrt-156: the solver takes the picked glass object (mneeTakes)
	float3 lampG;	// mrt-160 (path.cc MneeFrom::lampG): chains the lamp paths share are not its; zero: none
	int lampK;		// and of them those of at most this many glass vertices
	bool wide;		// may the chain keep a flat mirror's light here (MneeOut::flat)?
#ifdef MRT_LAMP_ALL
	bool lampMirror;	// mrt-180 (MneeFrom::lampMirror): chains off a sharp mirror too
#endif
};
// KEPT: by such a mirror. LEFT: where the surface is not wide for this way, it is the bounce's and the lamp paths'. BLOCKED: another lamp stands in it
enum { MNEE_KEPT = 1, MNEE_LEFT = 2, MNEE_BLOCKED = 4 };
// what it found: up to one chain per kind (glass, mirror), each as its direction at x0
//  and f Pi(1 - F or R) Beer Le dw0/dA_y / p(y) / p(seed) without the f
struct MneeOut {
	int n;
	int flat[2];	// MNEE_*: by a flat mirror whose light the chain keeps, which is the caller's to ask (path.cc `kept`, `mine`); 0: another
	float3 wi[2], w[2];
	int own[2];		// image_body.cuh: over 0: every surface of it is one the lamp images' points go by: twice their number, and 1 more for a mirror
};

// another lamp in the way p, q, y stops a bounce and a lamp path (path.cc contrib)
//  gn, off: at p. The way starts clear of the surface, as the bounce's: a lamp may lie in its plane
static __device__ __noinline__ bool mneeLampBetween( float3 p, float3 gn, float off, float3 q, float3 y, int li, bool area ){
	const float far1 = length( q - p ), far2 = length( y - q );
	const float3 w = ( q - p ) / far1, v = ( y - q ) / far2;
	float tl;
	bool front;
	if( params.numTraced > 0 && nearestTracedLight( params, leave( p, gn, w, off ), w, 0.0f, far1, tl, front ) >= 0 ) return true;
	if( area ) for( int i = 0; i < params.numStops; i++ ){
		const GpuLight& Lt = params.lights[i];
		if( Lt.traced ) continue;
		if( lightHitBy( Lt, p, w, tl ) && tl < far1 && lightEmitsToward( Lt, p ) ) return true;
		if( i != li && lightHitBy( Lt, q, v, tl ) && tl < far2 && lightEmitsToward( Lt, q ) ) return true;
	}
	return false;
}

// the mirror that a chain from p (true normal gn) to y is seeded on, -1: none can be; K: 1 / the pick's chance (path.cc mneeDirect). A flat one by the
//  light that the lamp's image in it would bring, none where the image is not in it; the others blindly, half of the picks if there are both
static __device__ __noinline__ int mneePickMirror( float3 p, float3 gn, float3 y, float um, float& K ){
	const int nFlat = params.numMneeFlats, nRest = params.numMneeMirrors - nFlat;
	const bool blind = nRest > 0 && um < 0.5f;
	float r = nRest <= 0 ? um : blind ? 2.0f * um : 2.0f * um - 1.0f, all = 0.0f, mine = 0.0f;
	int pick = -1;
	for( int i = 0; i < nFlat && !( blind && all > 0.0f ); i++ ){
		const GpuMneeFlat& f = params.mneeFlats[i];
		const float hp = dot( p - f.a, f.n ), hy = dot( y - f.a, f.n );
		if( !( hp * hy > 0.0f ) ) continue;
		const float3 e = y - f.n * ( 2.0f * hy ) - p, at = p + e * ( hp / ( hp + hy ) );
		const float3 c[3] = { f.a, f.b, f.c };
		bool in = true;
		int side = 0;
		const float off = 4e-6f * ( fabsf( at.x ) + fabsf( at.y ) + fabsf( at.z ) + length( e ) );		// (a float's error there)
		for( int k = 0; k < 3 && in; k++ ){		// (a hair wide: the solver says what is on it)
			const float3 edge = c[( k + 1 ) % 3] - c[k];
			const float t = dot( cross( edge, at - c[k] ), f.n ), l = length( edge );
			if( fabsf( t ) <= l * ( 1e-5f * l + off ) ) continue;
			if( side && ( t > 0.0f ) != ( side > 0 ) ) in = false;
			side = t > 0.0f ? 1 : -1;
		}
		const float d2 = dot( e, e );
		if( !( in && d2 > 0.0f ) ) continue;
		const float w = f.R * fmaxf_( 0.05f, fabsf( dot( gn, e ) ) / sqrtf( d2 ) ) / d2;
		if( !( w > 0.0f ) ) continue;
		all += w;
		const float q = w / all;		// (one number for all of them: what is left of it is even again)
		if( r < q ){ pick = i;  mine = w;  r = r / q; }
		else r = ( r - q ) / ( 1.0f - q );
		r = fminf_( r, 0.99999994f );
	}
	if( nRest > 0 && ( blind || !( all > 0.0f ) ) ){
		K = all > 0.0f ? 2.0f * nRest : (float)nRest;
		return nFlat + min( nRest - 1, (int)( ( all > 0.0f ? r : um ) * nRest ) );
	}
	if( pick < 0 ) return -1;
	K = ( nRest > 0 ? 2.0f : 1.0f ) * all / mine;
	return pick;
}

// the light li at x0 through glass and caustic mirrors (path.cc Scene::mneeDirect, one
//  light). rng: the sample's stream, for the SMS trials
extern "C" __device__ void __continuation_callable__mnee( const MneeIn* in, Rng* rng, MneeOut* out ){
	out->n = 0;
	const GpuSpectral& S = params.spectral;
	const GpuLight& Lt = params.lights[in->li];
	const float lambda = in->lambda;
	const mn::D3 x0 = mnD( in->p );

	MneeTracer tr0;
	tr0.time = in->time;
	tr0.gn0 = mnD( in->gn );  tr0.off0 = in->off;
	for( int i = 0; i < mn::MAXV; i++ ){ tr0.id[i] = -1;  tr0.kind[i] = tr0.prim[i] = 0;  tr0.surf[i] = -1;  tr0.gn[i] = tr0.gn0;  tr0.off[i] = in->off; }

	// the light point and its pdf (area) or, a point light, its position
	const bool area = lightIsArea( Lt );
	mn::D3 y, ny = mn::d3( 0, 0, 1 );
	double lightArea = 0.0;
	if( area ){
		float3 nf;
		float af;
		y = mnD( lightSurfacePoint( Lt, in->u, in->v, nf, af ) );
		ny = mnD( nf );
		lightArea = af;
		// a sphere: all of it (mrt-108; path.cc): the chain's last vertex sees y, not x0
	}
	else
		y = mnD( Lt.position );
	const double scale = mn::len( y - x0 );
	if( !( scale > 1e-9 ) ) return;
	const double same = 1e-5 * scale;

	// pass 0: glass, one object j picked (x K), one random seed into it.
	//  pass 1: mirrors, one prim P picked (x K: mneePickMirror). Interpolated normals: maybe several
	//  chains, SMS as glass with the seeds on P. A flat triangle or a sphere: one chain,
	//  seeded at it (p = 1)
	for( int pass = 0; pass < 2; pass++ ){
		const int count = pass ? params.numMneeMirrors : params.numMneeGlass;
		if( count <= 0 || ( !pass && !in->glass ) ) continue;
		float K = (float)count;
		const int pick = pass ? mneePickMirror( in->p, in->gn, mnF( y ), in->um, K ) : min( count - 1, (int)( in->ug * count ) );
		if( pick < 0 ) continue;
		const GpuMneeGlass* G = pass ? nullptr : &params.mneeGlass[pick];
		const GpuMneeMirror* P = pass ? &params.mneeMirrors[pick] : nullptr;
		const bool exact = pass && !( P->kind == HIT_TRIANGLE && params.triangles[P->prim].smooth );

		mn::Vtx vx[mn::MAXV];		// the first chain
		int k = 0, own[mn::MAXV], flat = 0;		// (own: its surfaces)
		bool sides = false;
		float3 w = f3( 0 ), wi = f3( 0 );
		bool have = false;
		int L = 0;		// SMS: the trials until a fresh seed finds chain vx again (E = 1/p)
		for( ;; ){
			if( have ){
				if( L >= SMS_MAX_TRIALS_GPU ) break;
				L++;
			}
			// a chain: a seed, then Newton
			mn::Vtx wx[mn::MAXV];
			int kk = 0;
			MneeTracer t = tr0;
			const double a = have ? rng->uniform() : in->ua, b = have ? rng->uniform() : in->ub;
			bool ok = true;
			if( !pass ){
				// a direction (a, b) into object j's bounding sphere, Snell on through up
				//  to MAXV covered crossings (the first on object j)
				mn::D3 o = x0, d = mneeConeDir( x0, mnD( G->c ), G->r, a, b ), og = t.gn0;
				float oOff = t.off0;
				while( ok && kk < mn::MAXV ){
					const float3 df = mnF( d );
					const Hit h = mneeTrace( leave( mnF( o ), mnF( og ), df, oOff ), df, t.time );
					if( h.kind != HIT_TRIANGLE && h.kind != HIT_SPHERE ) break;
					const int s = hitSurface( h );
					const GpuMaterial& m = params.materials[s];
					if( !m.mneeGlass ) break;
					mn::D3 q, n, g;
					mn::Shape sh;
					if( ( !kk && s != G->surf ) || !mneeHitD( h, o, d, q, n, g, sh ) ){ ok = false;  break; }
					const bool ent = mn::faceSide( sh, n, d ) < 0.0;		// mrt-193: by the true face (path.cc seedGlass)
					wx[kk].p = q;  wx[kk].n = n;  wx[kk].sh = sh;
					wx[kk].ior = m.glass.abbe > 0.0f ? cauchyIOR( m.glass.ior, m.glass.abbe, in->lamS ) : m.glass.ior;
					wx[kk].entering = ent;
					wx[kk].facing = mn::dot( d, n ) < 0.0;
					// rough (mneeGlass: `blur` without the cone): tracePath's alpha, its m drawn
					wx[kk].alpha = m.glass.blur > 0.0f ? (double)ggx::blurAlpha( m.glass.blur, (float)wx[kk].ior ) : 0.0;
					wx[kk].ms = wx[kk].mt = 0.0;
					if( wx[kk].alpha > 0.0 ) mn::sampleRoughM( wx[kk].alpha, in->ur[kk][0], in->ur[kk][1], wx[kk].ms, wx[kk].mt );
					t.id[kk] = m.mneeId;  t.surf[kk] = s;  t.gn[kk] = g;
					oOff = t.off[kk] = onFace( h, mnF( q ), mnF( g ) ).off;
					kk++;
					const mn::D3 nn = mn::dot( d, n ) < 0.0 ? n : n * -1.0;		// faces the ray
					const double eta = ent ? 1.0 / wx[kk - 1].ior : wx[kk - 1].ior;
					o = q;  og = g;
					// rough: on about the vertex's m (path.cc seedGlass), else about nn
					if( wx[kk - 1].alpha > 0.0 ){
						mn::vtxFrame( wx[kk - 1] );
						const mn::D3 mm = mn::roughM( wx[kk - 1] );
						const double cm = -mn::dot( d, mm ), s2m = eta * eta * fmax( 0.0, 1.0 - cm * cm );
						if( cm > 0.0 && s2m < 1.0 ){
							const mn::D3 dm = mn::unit( d * eta + mm * ( eta * cm - sqrt( 1.0 - s2m ) ) );
							if( mn::dot( dm, nn ) < 0.0 ){ d = dm;  continue; }
						}
					}
					const double ci = -mn::dot( d, nn ), s2 = eta * eta * fmax( 0.0, 1.0 - ci * ci );
					if( s2 >= 1.0 ){ ok = false;  break; }
					d = mn::unit( d * eta + nn * ( eta * ci - sqrt( 1.0 - s2 ) ) );
				}
				ok = ok && kk > 0;
			}
			else{
				// a mirror seed on P, at the point the ray toward target meets it
				kk = 1;
				mn::D3 target;
				if( !exact ){		// a direction (a, b) into P's bounds' sphere
					const mn::D3 lo = mnD( P->lo ), hi = mnD( P->hi );
					const mn::D3 d = mneeConeDir( x0, ( lo + hi ) * 0.5, mn::len( hi - lo ) * 0.5, a, b );
					double tt;
					ok = mneePrimT( *P, x0, d, t.time, tt );
					target = x0 + d * tt;
				}
				else{
					// the triangle's centroid is on it, the sphere's centre behind it: where
					//  they are at the sample's time (mrt-122, path.cc)
					mn::D3 c, tn;
					double sr = 0.0;
					if( P->kind == HIT_TRIANGLE ){
						mn::D3 q1, q2;
						mneeTriAt( params.triangles[P->prim], t.time, c, q1, q2, tn );
						c = ( c + q1 + q2 ) * ( 1.0 / 3.0 );
					}
					else
						mneeSphereAt( params.spheres[P->prim], t.time, c, sr );
					mn::D3 d = c - x0;
					double tt;
					ok = mn::len( d ) > 1e-9;
					if( ok ){ d = mn::unit( d );  ok = mneePrimT( *P, x0, d, t.time, tt ); }
					if( ok ){
						const mn::D3 q = x0 + d * tt;
						target = q;
						if( P->kind == HIT_SPHERE ){
							const mn::D3 sc = c;
							const mn::D3 h = mn::unit( x0 - sc ) + mn::unit( y - sc );
							if( mn::len( h ) > 1e-9 ) target = sc + mn::unit( h ) * sr;
						}
						else{
							const mn::D3 n = mn::unit( tn );
							const mn::D3 yr = y - n * ( 2.0 * mn::dot( y - q, n ) );	// y mirrored in the face's plane
							const mn::D3 e = yr - x0;
							const double den = mn::dot( e, n );
							if( fabs( den ) > 1e-12 ){
								const double s = mn::dot( q - x0, n ) / den;
								if( s > 0.0 && s < 1.0 ) target = x0 + e * s;
							}
						}
					}
				}
				if( ok ){
					t.id[0] = -1;  t.kind[0] = P->kind;  t.prim[0] = P->prim;
					wx[0].ior = 0.0;
					wx[0].entering = true;
					ok = t.project( 0, x0, target, wx[0] );
				}
			}
			ok = ok && mn::solve( wx, kk, x0, y, scale, t );

			if( have ){		// a trial
				if( ok && mneeSame( vx, k, wx, kk, same ) ) break;
				continue;
			}
			// the first chain (glass: it must start on object j, as the trials' seeds do)
			if( !ok || ( !pass && t.surf[0] != G->surf ) ) break;
			w = mneeContrib( Lt, in->li, lambda, S, x0, y, ny, area, lightArea, scale, wx, kk, t, in->lamFac, wi, in->inside );
			if( !( sum3( w ) > 0.0f ) ) break;
			// mrt-160: shared by the path tracer and the lamp paths (tracePath's lampQ)
			const bool shared = dot( in->lampG, in->lampG ) > 0.0f && dot( wi, in->lampG ) > 0.0f && kk <= in->lampK && ( params.lamp.surf[t.surf[kk - 1]].bits & LAMP_AIMED )
					&& ( kk < 2 || ( params.lamp.surf[t.surf[0]].bits & LAMP_GLASS ) )
#ifdef MRT_LAMP_ALL
					// (mrt-211: a pane's mirrored light too. Glass costs no bounce, so max_bounces is not asked: lampMirror)
					|| pass && dot( in->lampG, in->lampG ) > 0.0f && dot( wi, in->lampG ) > 0.0f && kk <= in->lampK
						&& ( ( params.lamp.surf[t.surf[0]].bits & LAMP_PANE )
							|| ( in->lampMirror && ( params.lamp.surf[t.surf[0]].bits & LAMP_MIRROR ) ) ) && mneeMirrorSides( t, wx[0], wi, y )
#endif
					;
			// by a flat mirror onto a wide surface: the chain's alone. By a faint one onto a narrow surface: no chain's
			const int kind = pass ? params.materials[t.surf[0]].mneeChain : 0;
			if( kind & CHAIN_FLAT ){
				const bool left = shared || ( kind & CHAIN_FAINT );
				if( left && !in->wide ) break;
				if( in->wide ) flat = MNEE_KEPT | ( left ? MNEE_LEFT : 0 )
					| ( mneeLampBetween( in->p, in->gn, in->off, mnF( wx[0].p ), mnF( y ), in->li, area ) ? MNEE_BLOCKED : 0 );
			}
			else if( shared ) break;
			have = true;
			for( int i = 0; i < kk; i++ ){ vx[i] = wx[i];  own[i] = t.surf[i]; }
#ifdef MRT_LAMP_ALL
			sides = !pass || mneeMirrorSides( t, wx[0], wi, y );
#endif
			k = kk;
			if( exact ){ L = 1;  break; }
		}
		if( have ){
			out->own[out->n] = 0;
			out->flat[out->n] = flat;
#ifdef MRT_IMAGE_BODIES
			if( params.lampSeen.on && params.lampSeen.bodies && Lt.traced ){
				bool by = sides;
				for( int i = 0; i < k; i++ ){
					const int b = params.lamp.surf[own[i]].bits;
					by = by && ( vx[i].ior > 0.0 ? ( b & LAMP_CLEAR ) != 0 : ( b & LAMP_IMAGE_MIRROR ) && !( params.materials[own[i]].gloss > 0.0f ) );
				}
				if( by ) out->own[out->n] = 2 * k + ( vx[0].ior > 0.0 ? 0 : 1 );
			}
#endif
			out->wi[out->n] = wi;
			out->w[out->n] = w * ( K * L );
			out->n++;
		}
	}
}
