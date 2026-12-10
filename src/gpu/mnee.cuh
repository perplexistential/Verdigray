// mrt-100: traced caustics on the GPU, path.cc Scene::mneeDirect's twin (see the
//  comment block above it for the method: specular manifold sampling, Zeltner,
//  Georgiev & Jakob 2020, on the manifold Newton solver of shared/mnee.h).
//  Included by programs.cu before tracePath (it uses traceClosest, visible, leave).
//
//  The float rays only find which primitive a chain vertex lands on; the vertex
//  itself is re-intersected in double (mneeHitD), as Newton's |C| < 1e-7 needs.
//  Differences from the CPU, none of which moves the mean:
//  - a CPU quad is one mirror prim, here two triangles (the pick's K differs);
//  - the cone frame of a glass seed (mn::frameOf here, frameAround there);
//  - the glass objects are in surface order here, scene-file order there.
//  Gap: a moving caster (motion blur) is skipped here (the CPU solves it at the
//  sample's time); its caustic is then only the BSDF path's.

namespace mn = mrt::mnee;

// mrt-100 JIT bisect switches (temporary)
#ifdef MNB_NOSOLVE
#  define MN_SOLVE( ... ) true
#else
#  define MN_SOLVE( ... ) mn::solve( __VA_ARGS__ )
#endif

static __forceinline__ __device__ mn::D3 mnD( float3 v ){ return mn::d3( v.x, v.y, v.z ); }
static __forceinline__ __device__ float3 mnF( const mn::D3& v ){ return f3( (float)v.x, (float)v.y, (float)v.z ); }

#define MN_PI_D 3.14159265358979323846
// The chain's rays go through these two, not inlined: traceClosest and visible are
//  inlined everywhere else, and a copy at each of mneeDirect's call sites made the
//  OptiX JIT run for more than 15 minutes
static __device__ __noinline__ Hit mneeTrace( float3 o, float3 d, float time ){
	return traceClosest( o, d, 0.0f, INF, -1, time );
}
static __device__ __noinline__ bool mneeVisible( float3 o, float3 d, float tmax, float time ){
	float3 trs = f3( 1 );
	return visible( o, d, tmax, -1, trs, time ) && trs.x == 1.0f && trs.y == 1.0f && trs.z == 1.0f;
}

enum { SMS_MAX_TRIALS_GPU = 256 };		// path.cc SMS_MAX_TRIALS

// the hit h of the ray o + t d (d unit), again in double: position, shading and
//  geometric normal, the solver's Shape. false: not a still sphere or scene triangle
static __device__ bool mneeHitD( const Hit& h, const mn::D3& o, const mn::D3& d,
		mn::D3& p, mn::D3& n, mn::D3& gn, mn::Shape& sh ){
	sh = mn::Shape();
	if( h.kind == HIT_SPHERE ){
		const GpuSphere& S = params.spheres[h.prim];
		if( params.materials[S.surface].motion >= 0 ) return false;
		const mn::D3 c = mnD( S.center ), oc = o - c;
		const double r = S.radius, b = mn::dot( oc, d ), disc = b * b - ( mn::dot( oc, oc ) - r * r );
		if( !( disc >= 0.0 ) ) return false;
		const double s = sqrt( disc ), t0 = -b - s, t1 = -b + s;
		const double t = fabs( t0 - (double)h.t ) <= fabs( t1 - (double)h.t ) ? t0 : t1;
		if( !( t > 0.0 ) ) return false;
		p = o + d * t;
		n = gn = mn::unit( p - c );
		sh.kind = 1;  sh.c = c;  sh.r = r;
		return true;
	}
	if( h.kind != HIT_TRIANGLE || (int)h.prim >= params.shellBase ) return false;
	const GpuTriangle& T = params.triangles[h.prim];
	if( params.materials[T.surface].motion >= 0 ) return false;
	const mn::D3 q0 = mnD( T.v0 ), e1 = mnD( T.v1 ) - q0, e2 = mnD( T.v2 ) - q0;
	const mn::D3 fn = mn::cross( e1, e2 );
	const double den = mn::dot( fn, d );
	if( !( fabs( den ) > 0.0 ) ) return false;
	const double t = mn::dot( q0 - o, fn ) / den;
	if( !( t > 0.0 ) ) return false;
	p = o + d * t;
	gn = mn::unit( mnD( T.n ) );
	n = gn;
	if( T.smooth ){		// decodeHit's interpolated normal, on the face's side
		const double d11 = mn::dot( e1, e1 ), d12 = mn::dot( e1, e2 ), d22 = mn::dot( e2, e2 );
		const double dd = d11 * d22 - d12 * d12;
		if( !( fabs( dd ) > 1e-300 ) ) return true;
		const mn::D3 w = p - q0;
		const double w1 = mn::dot( w, e1 ), w2 = mn::dot( w, e2 );
		const double b1 = ( d22 * w1 - d12 * w2 ) / dd, b2 = ( d11 * w2 - d12 * w1 ) / dd;
		const mn::D3 sn = mnD( T.n0 ) * ( 1.0 - b1 - b2 ) + mnD( T.n1 ) * b1 + mnD( T.n2 ) * b2;
		const double l = mn::len( sn );
		if( l > 1e-12 ){
			const double sg = mn::dot( sn, gn ) < 0.0 ? -1.0 : 1.0;
			n = sn * ( sg / l );
			sh.kind = 2;  sh.q0 = q0;  sh.e1 = e1;  sh.e2 = e2;
			sh.n0 = mnD( T.n0 );  sh.n1 = mnD( T.n1 );  sh.n2 = mnD( T.n2 );  sh.sgn = sg;
		}
	}
	return true;
}

// the ray o + t d (d unit) on one mirror prim only (path.cc intersectPrim), in double
static __device__ bool mneePrimT( const GpuMneeMirror& P, const mn::D3& o, const mn::D3& d, double& t ){
	if( P.kind == HIT_SPHERE ){
		const GpuSphere& S = params.spheres[P.prim];
		const mn::D3 oc = o - mnD( S.center );
		const double r = S.radius, b = mn::dot( oc, d ), disc = b * b - ( mn::dot( oc, oc ) - r * r );
		if( !( disc >= 0.0 ) ) return false;
		const double s = sqrt( disc );
		t = -b - s > 1e-9 ? -b - s : -b + s;
		return t > 1e-9;
	}
	const GpuTriangle& T = params.triangles[P.prim];		// Moller-Trumbore
	const mn::D3 q0 = mnD( T.v0 ), e1 = mnD( T.v1 ) - q0, e2 = mnD( T.v2 ) - q0;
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
	mn::D3 gn0;				// x0's geometric normal (the first ray leaves along it)
	int id[mn::MAXV];
	unsigned kind[mn::MAXV], prim[mn::MAXV];
	int surf[mn::MAXV];
	mn::D3 gn[mn::MAXV];
	__device__ bool project( int i, const mn::D3& o, const mn::D3& target, mn::Vtx& vx ){
		mn::D3 d = target - o;
		const double l = mn::len( d );
		if( !( l > 0.0 ) ) return false;
		d = d * ( 1.0 / l );
		const float3 df = mnF( d );
		const Hit h = mneeTrace( leave( mnF( o ), mnF( i ? gn[i - 1] : gn0 ), df ), df, time );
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
		if( id[i] >= 0 && ( mn::dot( d, n ) < 0.0 ) != vx.entering ) return false;
		vx.p = p;  vx.n = n;  vx.sh = sh;
		surf[i] = s;  gn[i] = g;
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
#ifdef MNB_DOUBLETRIG
	return e1 * ( st * cos( ph ) ) + e2 * ( st * sin( ph ) ) + w * ct;
#else
	// float sin/cos: the OptiX JIT segfaulted on libdevice's double __nv_sin/__nv_cos here.
	//  It is only the seed's direction (the trials draw from the same law): no bias
	float sf, cf;
	sincosf( (float)ph, &sf, &cf );
	return e1 * ( st * (double)cf ) + e2 * ( st * (double)sf ) + w * ct;
#endif
}

static __device__ bool mneeSame( const mn::Vtx* a, int ka, const mn::Vtx* b, int kb, double tol ){
	if( ka != kb ) return false;
	for( int i = 0; i < ka; i++ )
		if( mn::len( a[i].p - b[i].p ) > tol ) return false;
	return true;
}

// the light at p (a diffuse vertex, geometric normal gn) through glass and caustic
//  mirrors, f Pi(1 - F or R) Beer Le dw0/dA_y / p(y) / p(seed), summed over the lights.
//  Not inlined: the megakernel's code for scenes without casters stays as it was
#ifdef MRT_MNEE_INLINE
#  define MRT_MNEE_DIRECT __forceinline__
#else
#  define MRT_MNEE_DIRECT __noinline__
#endif
template<class F>
static __device__ MRT_MNEE_DIRECT float3 mneeDirect( float3 pf, float3 gnf, int depth, float lambda, PixelSampler& ps, F evalF ){
#ifdef MNB_EMPTY
	return f3( 0 );
#endif
	const GpuSpectral& S = params.spectral;
	float3 sum = f3( 0 );
	float u, v, um, ug, ua, ub;
	ps.sample2D( depth, PSLOT_MNEE, u, v );		// the light point
	ps.sample2D( depth, PSLOT_MNEE_B, um, ug );	// mirror pick, glass-object pick
	ps.sample2D( depth, PSLOT_MNEE_C, ua, ub );	// the glass seed's direction
	const mn::D3 x0 = mnD( pf );

	MneeTracer tr0;
	tr0.time = ps.time;
	tr0.gn0 = mnD( gnf );
	for( int i = 0; i < mn::MAXV; i++ ){ tr0.id[i] = -1;  tr0.kind[i] = tr0.prim[i] = 0;  tr0.surf[i] = -1;  tr0.gn[i] = tr0.gn0; }

	// a glass seed: object j, direction (a, b) into its bounding sphere, Snell on
	//  through up to MAXV covered crossings (the first on object j)
	auto seedGlass = [&]( int j, double a, double b, mn::Vtx* vx, int& k, MneeTracer& t ) -> bool {
		k = 0;
		const GpuMneeGlass& G = params.mneeGlass[j];
		mn::D3 o = x0, d = mneeConeDir( x0, mnD( G.c ), G.r, a, b ), og = t.gn0;
		while( k < mn::MAXV ){
			const float3 df = mnF( d );
			const Hit h = mneeTrace( leave( mnF( o ), mnF( og ), df ), df, t.time );
			if( h.kind != HIT_TRIANGLE && h.kind != HIT_SPHERE ) break;
			const int s = hitSurface( h );
			const GpuMaterial& m = params.materials[s];
			if( !m.mneeGlass ) break;
			if( !k && s != G.surf ) return false;
			mn::D3 q, n, g;
			mn::Shape sh;
			if( !mneeHitD( h, o, d, q, n, g, sh ) ) return false;
			const bool ent = mn::dot( d, n ) < 0.0;
			vx[k].p = q;  vx[k].n = n;  vx[k].sh = sh;
			vx[k].ior = m.glass.ior;
			vx[k].entering = ent;
			t.id[k] = m.mneeId;  t.surf[k] = s;  t.gn[k] = g;
			k++;
			const mn::D3 nn = ent ? n : n * -1.0;
			const double eta = ent ? 1.0 / vx[k - 1].ior : vx[k - 1].ior;
			const double ci = -mn::dot( d, nn ), s2 = eta * eta * fmax( 0.0, 1.0 - ci * ci );
			if( s2 >= 1.0 ) return false;
			d = mn::unit( d * eta + nn * ( eta * ci - sqrt( 1.0 - s2 ) ) );
			o = q;  og = g;
		}
		return k > 0;
	};
	// a mirror seed on prim P: a direction (a, b) into its bounds' sphere
	auto seedMirror = [&]( const GpuMneeMirror& P, double a, double b, mn::Vtx* vx, MneeTracer& t ) -> bool {
		const mn::D3 lo = mnD( P.lo ), hi = mnD( P.hi );
		const mn::D3 d = mneeConeDir( x0, ( lo + hi ) * 0.5, mn::len( hi - lo ) * 0.5, a, b );
		double tt;
		if( !mneePrimT( P, x0, d, tt ) ) return false;
		t.id[0] = -1;  t.kind[0] = P.kind;  t.prim[0] = P.prim;
		vx[0].ior = 0.0;
		vx[0].entering = true;
		return t.project( 0, x0, x0 + d * tt, vx[0] );
	};

	for( int li = 0; li < params.numLights; li++ ){
		const GpuLight& Lt = params.lights[li];
		if( Lt.directional || ( Lt.traced && !params.lightSampling ) ) continue;
		// the light point and its pdf (area) or, a point light, its position
		const bool area = lightIsArea( Lt );
		mn::D3 y, ny = mn::d3( 0, 0, 1 );
		double lightArea = 0.0;
		if( area ){
			float3 nf;
			float af;
			y = mnD( lightSurfacePoint( Lt, u, v, nf, af ) );
			ny = mnD( nf );
			lightArea = af;
			if( Lt.shape != LIGHT_RECT ){		// a sphere: the half facing x0 (its back never shows)
				const mn::D3 c = mnD( Lt.position );
				if( mn::dot( y - c, x0 - c ) < 0.0 ){ y = c * 2.0 - y;  ny = ny * -1.0; }
				lightArea *= 0.5;
			}
		}
		else
			y = mnD( Lt.position );
		const double scale = mn::len( y - x0 );
		if( !( scale > 1e-9 ) ) continue;
		const double same = 1e-5 * scale;

		// a solved chain's contribution, without the seed's 1/p (path.cc contrib)
		auto contrib = [&]( const mn::Vtx* vx, int k, const MneeTracer& t ) -> float3 {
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
			const float sp = Lt.spot ? lightSpot( Lt, mnF( xk ) ) : 1.0f;
			if( sp <= 0.0f ) return zero;

			// each vertex: the right sides, Fresnel or the mirror's R, Beer inside
			float3 T = f3( 1 );
			double unfolded = 0.0;
			for( int i = 0; i < k; i++ ){
				const mn::D3 a = i == 0 ? x0 : vx[i - 1].p, q = vx[i].p;
				const mn::D3 b = i + 1 < k ? vx[i + 1].p : y;
				mn::D3 din = q - a, dout = b - q;
				const double lin = mn::len( din ), lout = mn::len( dout );
				if( !( lin > 0.0 && lout > 0.0 ) ) return zero;
				din = din * ( 1.0 / lin );  dout = dout * ( 1.0 / lout );
				unfolded += lin;
				const double ci = mn::dot( din, vx[i].n ), co = mn::dot( dout, vx[i].n );
				const GpuMaterial& m = params.materials[t.surf[i]];
				if( vx[i].ior <= 0.0 ){
					if( !( ci * co < 0.0 ) ) return zero;		// a reflection stays on its side
					T = mul( T, m.reflect );
					continue;
				}
				if( !( ci * co > 0.0 ) || ( ci < 0.0 ) != vx[i].entering ) return zero;
				const double eta = vx[i].entering ? 1.0 / vx[i].ior : vx[i].ior;
				const double cosI = fmin( 1.0, fabs( ci ) );
				const double sin2T = eta * eta * fmax( 0.0, 1.0 - cosI * cosI );
				if( sin2T >= 1.0 ) return zero;		// total internal reflection
				T = T * ( 1.0f - fresnelDielectric( (float)cosI, (float)sqrt( 1.0 - sin2T ), (float)eta ) );
				if( !vx[i].entering ){		// Beer over the segment inside
					T = mul( T, beer( m.glass.ext, (float)lin ) );
					if( S.on && lambda > 0.0f && S.mat[t.surf[i]].absorb >= 0 )
						T = T * expf( -curveAt( S.pool + S.mat[t.surf[i]].absorb, lambda ) * (float)lin );
				}
			}
			unfolded += dY;
			// the last segment, to the light (a traced light holding y lets it through);
			//  a thin sheet in the way blocks it, as the CPU's occluded() does
			const float3 dyf = mnF( toY );
			if( !mneeVisible( leave( mnF( xk ), mnF( t.gn[k - 1] ), dyf ), dyf, (float)dY * ( 1.0f - 1e-4f ), t.time ) )
				return zero;
			double dwdA;
#ifdef MNB_NOMEASURE
			dwdA = 1.0;
#else
			if( !mn::measure( vx, k, x0, y, ys, yt, scale, dwdA ) ) return zero;
#endif
			const float3 f = evalF( mnF( mn::unit( vx[0].p - x0 ) ) );
			if( sum3( f ) <= 0.0f ) return zero;
			const float3 C = lightAt( S, Lt, li, lambda, lambda ) * sp;
			// area: Le / p_A(y) = Le A; a point light: pi C unfolded^2 (path.cc)
			const double g = area ? MN_PI_D / (double)lightSolidAngle( Lt, mnF( xk ) ) * lightArea : MN_PI_D * unfolded * unfolded;
			const float3 c = mul( mul( f, T ), C ) * (float)( g * dwdA );
			return isfinite( c.x + c.y + c.z ) ? c : zero;
		};
		// SMS: the trials until a fresh seed finds chain vx again (E = 1/p)
		auto trials = [&]( const mn::Vtx* vx, int k, auto seed ) -> int {
			int L = 0;
			while( L < SMS_MAX_TRIALS_GPU ){
				L++;
				mn::Vtx wx[mn::MAXV];
				int kk = 0;
				MneeTracer t = tr0;
				if( seed( wx, kk, t ) && MN_SOLVE( wx, kk, x0, y, scale, t ) && mneeSame( vx, k, wx, kk, same ) )
					break;
			}
			return L;
		};

		// glass: one object picked (x K), one random seed into it
#ifndef MNB_NOGLASS
		if( params.numMneeGlass > 0 ){
			const int K = params.numMneeGlass, j = min( K - 1, (int)( ug * K ) );
			mn::Vtx vx[mn::MAXV];
			int k = 0;
			MneeTracer t = tr0;
			// the solution must start on object j (the trials are object j's seeds)
			if( seedGlass( j, ua, ub, vx, k, t ) && MN_SOLVE( vx, k, x0, y, scale, t ) && t.surf[0] == params.mneeGlass[j].surf ){
				const float3 c = contrib( vx, k, t );
				if( sum3( c ) > 0.0f ){
					const int L = trials( vx, k, [&]( mn::Vtx* w, int& kk, MneeTracer& tt ){
						return seedGlass( j, ps.rng.uniform(), ps.rng.uniform(), w, kk, tt ); } );
					sum += c * (float)( K * L );
				}
			}
		}

#endif
#ifndef MNB_NOMIRROR
		// mirrors: one prim picked (x K)
		if( params.numMneeMirrors > 0 ){
			const int K = params.numMneeMirrors;
			const GpuMneeMirror& P = params.mneeMirrors[min( K - 1, (int)( um * K ) )];
			const bool smooth = P.kind == HIT_TRIANGLE && params.triangles[P.prim].smooth;
			mn::Vtx vx[mn::MAXV];
			MneeTracer t = tr0;
			if( smooth ){
				// interpolated normals: maybe several chains; SMS as glass, the seeds on P
				if( seedMirror( P, ua, ub, vx, t ) && MN_SOLVE( vx, 1, x0, y, scale, t ) ){
					const float3 c = contrib( vx, 1, t );
					if( sum3( c ) > 0.0f ){
						const int L = trials( vx, 1, [&]( mn::Vtx* w, int& kk, MneeTracer& tt ){
							kk = 1;
							return seedMirror( P, ps.rng.uniform(), ps.rng.uniform(), w, tt ); } );
						sum += c * (float)( K * L );
					}
				}
			}
			else{
				// a flat triangle or a sphere: one chain, seeded at it (p = 1). The
				//  triangle's centroid is on it, the sphere's centre behind it
				mn::D3 c;
				if( P.kind == HIT_TRIANGLE ){
					const GpuTriangle& Tr = params.triangles[P.prim];
					c = ( mnD( Tr.v0 ) + mnD( Tr.v1 ) + mnD( Tr.v2 ) ) * ( 1.0 / 3.0 );
				}
				else
					c = mnD( params.spheres[P.prim].center );
				mn::D3 d = c - x0;
				if( !( mn::len( d ) > 1e-9 ) ) continue;
				d = mn::unit( d );
				double tt;
				if( !mneePrimT( P, x0, d, tt ) ) continue;
				const mn::D3 q = x0 + d * tt;
				mn::D3 target = q;
				if( P.kind == HIT_SPHERE ){
					const GpuSphere& Sp = params.spheres[P.prim];
					const mn::D3 sc = mnD( Sp.center );
					const mn::D3 h = mn::unit( x0 - sc ) + mn::unit( y - sc );
					if( mn::len( h ) > 1e-9 ) target = sc + mn::unit( h ) * (double)Sp.radius;
				}
				else{
					const mn::D3 n = mn::unit( mnD( params.triangles[P.prim].n ) );
					const mn::D3 yr = y - n * ( 2.0 * mn::dot( y - q, n ) );	// y mirrored in the face's plane
					const mn::D3 e = yr - x0;
					const double den = mn::dot( e, n );
					if( fabs( den ) > 1e-12 ){
						const double s = mn::dot( q - x0, n ) / den;
						if( s > 0.0 && s < 1.0 ) target = x0 + e * s;
					}
				}
				t.id[0] = -1;  t.kind[0] = P.kind;  t.prim[0] = P.prim;
				vx[0].ior = 0.0;
				vx[0].entering = true;
				if( !t.project( 0, x0, target, vx[0] ) ) continue;
				if( !MN_SOLVE( vx, 1, x0, y, scale, t ) ) continue;
				sum += contrib( vx, 1, t ) * (float)K;
			}
		}
#endif
	}
	return sum;
}
