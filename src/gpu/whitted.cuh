// *****************************************************************************
//    file: gpu/whitted.cuh
// purpose: Group D: the Whitted integrator on the GPU, a port of castRay
//          (functions.cc), Scene::calcPointColor and what it calls (scene.cc:
//          calcPhongColor with tone shading, calcReflectColor, calcRefractColor,
//          calcEdge, calcHatching, calcStippling; metal.cc calcMetalColor), and
//          the subsurface glow through programs.cu's calcSubsurface.
//
// The CPU's Whitted is a true recursion whose colour is not linear in its children
// (the reflection average drops rays that come back exactly the background, each
// call clamps to [0,1], hatching thresholds the shaded colour), so it is ported as a
// recursion: OptiX ray type 1, whose closest-hit program (__closesthit__whitted)
// shades the hit and traces the reflected and refracted rays from there, as NVIDIA's
// optixWhitted sample does. The depth limits are the CPU's (recDepth < 10; metal 5).
//
// Kept as the CPU has them (2007), so the images match: the highlight's "eye" is the
// eye's position normalized; the exit refraction uses +dDOTn with the flipped normal;
// directions keep the CPU's lengths where the edge test reads them (ray.get_dir() is
// not unit). gloss and blur are rough GGX surfaces (mrt-95, ggx.h); with `gloss_cone
// on` they jitter the ray in the 2007 cone, drawn from the quarter disc [0,1)^2.
// Included by programs.cu (it uses its tracing helpers and params).
// *****************************************************************************

// one camera sample's Whitted state (mray.cc's thread-local pixSamp)
struct WState {
	PixelSampler* ps;
	float  time;
	int    primary, hit, ink;		// pixSamp.primary / hit / ink
	float3 albedo, normal;			// the first hit's, for the denoiser
};
// one castRay: its depth, the length of the CPU's ray direction, the colour back
struct WCall {
	WState* st;
	int     recDepth;
	float   dirLen;
	float3  color;
	RayDiffG diff;		// texture filtering: the ray's differentials (texfilter.h)
};

static __forceinline__ __device__ WCall* wcall( void ){
	const uint64_t u = ( (uint64_t)optixGetPayload_0() << 32 ) | optixGetPayload_1();
	return reinterpret_cast<WCall*>( u );
}

// castRay: the colour seen along o + t dRaw (dRaw as the CPU's ray holds it), clamped
//  to [0,1] on a hit (the background as is).
//  at: what the ray is known to meet (tracePath; the CPU shades that hit): only that is looked for, as nothing nearer may
//  answer: the ray may have left a strand of hair, which it does not meet (hair.h), and the Whitted ray does not know that
static __forceinline__ __device__ float3 castRayW( float3 o, float3 dRaw, int recDepth, WState& st,
		const RayDiffG& diff = noDiff(), const Hit* at = nullptr ){
	WCall c;
	c.st = &st;  c.recDepth = recDepth;  c.color = f3( 0 );
	c.diff = diff;
	c.dirLen = length( dRaw );
	if( !( c.dirLen > 0.0f ) ) return params.bgW;
	const float3 d = dRaw / c.dirLen;
	// a traced light in front (functions.cc castRay, mrt-86): the lamp's radiance,
	//  clamped; a rectangle's back shows too (Whitted lights both ways), a sphere's
	//  inside is black
	if( params.numTraced > 0 && !at ){
		float tl;
		bool front;
		const int li = nearestTracedLight( params, o, d, 0.0f, INF, tl, front );
		float3 tr = f3( 0 );		// as clearW (below): sheets block too
		if( li >= 0 && visible( o, d, tl, -1, tr, st.time ) ){
			const GpuLight& Lt = params.lights[li];
			if( !front && Lt.shape != LIGHT_RECT ) return f3( 0 );
			return clamp01( Lt.color * ( PI / lightSolidAngle( Lt, o ) ) );
		}
	}
	// with edge shells, traceClosest picks the hit (shell or not) and the Whitted ray
	//  is sent to just that set of surfaces, ending a hair past it
	//  (a shell from just before it: a nearer shell of an owner traceClosest left out
	//  must not take its place)
	unsigned mask = 1;
	float tmin = 0.0f, tmax = INF;
	if( params.hasShells || at ){
		const Hit h = at ? *at : traceClosest( o, d, 0.0f, INF, -1, st.time, true, false );
		if( h.kind == HIT_MISS ) return params.bgW;
		mask = h.kind == HIT_TRIANGLE && h.prim >= (unsigned)params.shellBase ? 4 : 1;
		tmax = h.t * ( 1.0f + 1e-5f ) + 1e-6f;
		if( mask == 4 || at ) tmin = fmaxf( 0.0f, h.t * ( 1.0f - 1e-5f ) - 1e-6f );
	}
	const uint64_t u = reinterpret_cast<uint64_t>( &c );
	unsigned a = (unsigned)( u >> 32 ), b = (unsigned)u;
	c.color = params.bgW;	// (the miss program sets it too)
	optixTrace( params.handle, o, d, tmin, tmax, st.time, OptixVisibilityMask( mask ),
		OPTIX_RAY_FLAG_NONE, 1, 1, 2, a, b );
	return c.color;
}

// a shadow test as the CPU's occluded(): every surface blocks, thin-walled sheets too
//  (tr starts at 0, so a sheet's any-hit lets nothing through; as directIrradiance)
static __forceinline__ __device__ bool clearW( float time, float3 o, float3 d, float tmax ){
	float3 tr = f3( 0 );
	return visible( o, d, tmax, -1, tr, time );
}

// pow as C's (pow(0, 0) = 1; fast-math powf is NaN there)
static __forceinline__ __device__ float powW( float x, float e ){
	if( e == 0.0f ) return 1.0f;
	if( x <= 0.0f ) return 0.0f;
	return powf( x, e );
}

// calcReflectColor / calcRefractColor's jitter: a frame around w (the CPU's own way of
//  picking the helper axis), then a point of the quarter disc [0,1)^2 (rejection)
static __device__ float3 jitterW( float3 r, float g, Rng& rng ){
	const float3 w = r / length( r );
	float3 t = w;
	if( t.x < t.y ){
		if( t.x < t.z ) t.x = 1.0f;
		else t.z = 1.0f;
	}
	else if( t.z < t.y ){
		if( t.z < t.x ) t.z = 1.0f;
		else t.x = 1.0f;
	}
	else t.y = 1.0f;
	const float3 cr = cross( t, w );
	const float3 u = cr / length( cr );
	const float3 v = cross( w, u );
	double x, y;
	do {
		x = rng.uniformD();
		y = rng.uniformD();
	} while( x * x + y * y > 1.0 );
	return r + u * (float)( -( g / 2.0 ) + x * g ) + v * (float)( -( g / 2.0 ) + y * g );
}

// Leister's sawtooth and union (scene.cc)
static __forceinline__ __device__ double sawW( double x, double a ){
	const double q = x / a, b = q - floor( q );
	return b >= 1.0 ? 0.0 : b;
}
static __forceinline__ __device__ double unionW( double x1, double x2 ){
	return x2 >= 0.0 ? fmax( x1, x2 ) : fmin( x1, -x2 );
}

// calcHatching: paper or ink from the shaded colour c at p (t: the hit's distance)
static __device__ float3 hatchW( const GpuMaterial& m, float3 p, float tHit, float3 c ){
	const GpuHatch& H = params.hatches[m.w.hatch];
	const double h = ( (double)c.x + c.y + c.z ) / 3.0, thickness = ( h - H.hb ) * H.hf;
	double un = 0.0, sum = 0.0;
	for( int i = 0; i < H.n; i++ ){
		const GpuLamina& A = H.laminae[i];
		const double f = A.e[0] * p.x + A.e[1] * p.y + A.e[2] * p.z + A.e[3];
		const double b = sawW( f, A.a );
		const double cb = A.c * b;
		un = i == 0 ? cb : unionW( un, cb );
		sum += A.d * b;
	}
	if( H.ring ){
		const double r = sawW( tHit, H.a0 );
		un = unionW( un, r * H.c0 );
		sum += r * H.d0;
	}
	if( un + sum + thickness >= 0.5 ){
		float3 paper = H.paper;
		if( H.paperMix > 0.0f ) paper = paper * ( 1.0f - H.paperMix ) + c * H.paperMix;
		return paper;
	}
	return H.hasInk ? H.ink : m.w.edgeColor;
}

// pcg3d (Jarzynski & Olano 2020), as scene.cc
static __forceinline__ __device__ void pcg3dW( uint32_t& x, uint32_t& y, uint32_t& z ){
	x = x * 1664525u + 1013904223u;  y = y * 1664525u + 1013904223u;  z = z * 1664525u + 1013904223u;
	x += y * z;  y += z * x;  z += x * y;
	x ^= x >> 16;  y ^= y >> 16;  z ^= z >> 16;
	x += y * z;  y += z * x;  z += x * y;
}

// calcStippling: a dot field in the object's frame (q: the object point at the ray's time)
static __device__ float3 stippleW( const GpuMaterial& m, float3 q0, float3 c ){
	const GpuStipple& S = params.stipples[m.w.stipple];
	const double h = ( (double)c.x + c.y + c.z ) / 3.0;
	const double ink = 0.5 + S.hf * ( S.hb - h );
	bool isInk;
	if( ink <= 0.0 ) isInk = false;
	else if( ink >= 1.0 ) isInk = true;
	else{
		double r = cbrt( 3.0 * ink / ( 4.0 * PI_D ) );
		if( ink > 0.75 ){
			double s = ( ink - 0.75 ) / 0.25;
			s = s * s * ( 3.0 - 2.0 * s );
			r = r + ( 1.1 - r ) * s;
		}
		const double r2 = r * r;
		const double qx = q0.x / S.spacing, qy = q0.y / S.spacing, qz = q0.z / S.spacing;
		const double fx = floor( qx ), fy = floor( qy ), fz = floor( qz );
		const long long cx = (long long)fx, cy = (long long)fy, cz = (long long)fz;
		const double px = qx - fx, py = qy - fy, pz = qz - fz;
		const double amp = 0.8 * S.jitter;
		const uint32_t seed = S.seed;
		isInk = false;
		for( int dz = -1; dz <= 1 && !isInk; dz++ )
		for( int dy = -1; dy <= 1 && !isInk; dy++ )
		for( int dx = -1; dx <= 1 && !isInk; dx++ ){
			uint32_t hx = (uint32_t)( cx + dx ) + seed * 0x9E3779B9u,
			         hy = (uint32_t)( cy + dy ) + seed * 0x85EBCA6Bu,
			         hz = (uint32_t)( cz + dz );
			pcg3dW( hx, hy, hz );
			const double u = 1.0 / 4294967296.0;
			const double ox = dx + 0.5 + amp * ( hx * u - 0.5 ) - px,
			             oy = dy + 0.5 + amp * ( hy * u - 0.5 ) - py,
			             oz = dz + 0.5 + amp * ( hz * u - 0.5 ) - pz;
			if( ox * ox + oy * oy + oz * oz <= r2 ) isInk = true;
		}
	}
	if( isInk ) return S.hasInk ? S.ink : m.w.edgeColor;
	float3 paper = S.paper;
	if( S.paperMix > 0.0f ) paper = paper * ( 1.0f - S.paperMix ) + c * S.paperMix;
	return paper;
}

// calcPhongColor: ambient, then each light's diffuse (or tone) and Phong highlight,
//  dimmed by the share of its shadow rays that get there
// scene.cc toneBand: the band of tone term t under the material's thresholds
static __forceinline__ __device__ float toneBandW( const GpuWhitted& w, float t ){
	int k = 0;
	while( k < w.toneBands - 1 && t >= w.toneThresh[k] ) k++;
	return (float)k / ( w.toneBands - 1 );
}

// (dn: the ray's unit direction, for the banded tone's rim)
static __device__ float3 phongW( const GpuMaterial& m, float3 p, float3 gn, float off, float3 normal, float3 matColor,
		float diffuseScale, WState& st, float3 dn ){
	const GpuWhitted& w = m.w;
	float3 col = mul( w.ambient, matColor );
	const bool bands = w.tone && w.toneBands > 0;
	PixelSampler& ps = *st.ps;
	// mrt-97 (traced audit #3): the highlight is the path tracer's GGX lobe toward the
	//  true viewer, the diffuse coupled to it (scene.cc calcPhongColor); `shading phong`
	//  and the tone shading keep the 2007 highlight
	const bool ggxW = m.ks > 0.0f && !params.shadingPhong && !w.tone && length( normal ) > 0.0f;
	const float ksG = fminf_( 1.0f, m.ks ), aW = m.specAlpha;
	ggx::RoughFrame frW( f3( 0, 0, 1 ) );
	float3 woW = f3( 0, 0, 1 );
	float EoW = 0.0f, cplW = 1.0f;
	auto specAlbedoW = [&]( float mu ) -> float {
		float x = clampf( mu, 0, 1 ) * SPEC_E_N - 0.5f;
		int i = (int)floorf( x );
		i = i < 0 ? 0 : i > SPEC_E_N - 2 ? SPEC_E_N - 2 : i;
		const float t = clampf( x - i, 0, 1 );
		return m.specE[i] * ( 1.0f - t ) + m.specE[i + 1] * t;
	};
	if( ggxW ){
		float3 nW = normalize( normal );
		if( dot( nW, dn ) > 0.0f ) nW = -nW;
		frW = ggx::RoughFrame( nW );
		woW = frW.toLocal( -dn );
		if( woW.z < 1e-4f ){ woW.z = 1e-4f;  woW = normalize( woW ); }
		EoW = ksG * specAlbedoW( woW.z );
		cplW = 1.0f / ( 1.0f - ksG * m.specEavg );
	}
	for( int li = 0; li < params.numLights; li++ ){
		const GpuLight& Lt = params.lights[li];
		const float3 lightCol = Lt.color;
		float3 l = Lt.directional ? Lt.direction : normalize( Lt.position - p );
		float vis;
		if( !lightIsArea( Lt ) )
			vis = clearW( st.time, leave( p, gn, l, off ), l, INF ) ? 1.0f : 0.0f;
		else{
			const int g = Lt.grid, nRays = g * g;
			const bool strat = ps.stratify && st.primary;
			int reached = 0;
			for( int k = 0; k < nRays; k++ ){
				float u, v;
				if( strat ) ps.stratified2D( DIM_LIGHT + li, k, nRays, u, v );
				else{
					u = ( k % g + ps.rng.uniform() ) / g;
					v = ( k / g + ps.rng.uniform() ) / g;
				}
				const float3 y = lightPointAt( Lt, p, u, v );
				float3 toL = y - p;
				const float dist = length( toL );
				if( dist <= 1e-10f ){ reached++;  continue; }
				toL = toL / dist;
				// aimed at y from the offset origin (shadowToward)
				const float3 o = leave( p, gn, toL, off );
				float3 ws;
				const float ts = shadowToward( o, y, ws );
				if( ts > 0.0f && clearW( st.time, o, ws, ts ) ) reached++;
			}
			vis = (float)reached / nRays;
		}
		if( vis <= 0.0f && !bands ) continue;
		float3 diffuse;
		if( w.tone ){
			const float3 kCool = w.toneShadowSet ? w.toneShadow : f3( 0, 0, w.toneB ) + matColor * w.toneAlpha;
			const float3 kWarm = w.toneLitSet ? w.toneLit : f3( w.toneY, w.toneY, 0 ) + matColor * w.toneBeta;
			float temp = ( 1.0f + dot( l, normal ) ) / 2.0f;
			if( bands ) temp = toneBandW( w, temp * vis );
			diffuse = kWarm * temp + kCool * ( 1.0f - temp );
		}
		else
			diffuse = mul( matColor, lightCol ) * fmaxf_( 0.0f, dot( normal, l ) );
		const float3 r = normal * ( 2.0f * dot( normal, l ) ) - l;
		const float rl = length( r );
		float specT = rl > 0.0f ? fmaxf_( 0.0f, dot( CAM_EYE_N( st.time ), r / rl ) ) : 0.0f;
		specT = powW( specT, m.phongExp );
		if( bands ) specT = specT * vis >= 0.5f ? 1.0f : 0.0f;
		float3 specular;
		if( ggxW ){
			const float3 lW = normalize( frW.toLocal( l ) );
			specular = lightCol * ( PI * ksG * ggx::evalCos( f3( 0.04f ), woW, lW, aW, aW ).x );
			diffuse = diffuse * ( ( 1.0f - EoW ) * ( 1.0f - ksG * specAlbedoW( lW.z ) ) * cplW );
		}
		else
			specular = lightCol * ( specT * m.ks );
		if( diffuseScale != 1.0f ) diffuse = diffuse * diffuseScale;
		col += bands ? diffuse + specular : ( diffuse + specular ) * vis;
	}
	if( bands && w.rimWidth > 0.0f ){
		const float len = length( normal );
		if( len > 0.0f && fabsf( dot( normal / len, dn ) ) < w.rimWidth ) col += w.rimColor;
	}
	return col;
}

// metal.cc calcMetalColor: GGX lit by the lights (area lights MIS with the VNDF rays)
//  and reflecting the scene through VNDF rays (fewer deeper down)
static __device__ float3 metalW( const GpuMaterial& m, float3 p, float3 gn, float off, float3 nIn, float3 d,
		int recDepth, WState& st ){
	enum { METAL_MAX_DEPTH = 5 };
	Rng& rng = st.ps->rng;
	const float3 f0 = m.f0;
	const float ax = m.ax, ay = m.ay;
	const float3 wo = -d;
	float3 n = normalize( nIn );
	if( dot( n, wo ) < 0.0f ) n = -n;
	const float3 t = metalTangent( m, p, n );
	const float3 b = cross( n, t );
	auto toLocal = [&]( float3 v ){ return f3( dot( v, t ), dot( v, b ), dot( v, n ) ); };
	auto toWorld = [&]( float3 v ){ return t * v.x + b * v.y + n * v.z; };
	float3 woL = toLocal( wo );
	if( woL.z < 1e-4f ){ woL.z = 1e-4f;  woL = normalize( woL ); }
	const int nB = recDepth >= METAL_MAX_DEPTH ? 0 : recDepth == 0 ? m.w.metalSamples
	             : recDepth == 1 ? max( 1, m.w.metalSamples / 4 ) : 1;
	float3 color = mul( m.w.ambient, f0 );

	for( int li = 0; li < params.numLights; li++ ){
		const GpuLight& Lt = params.lights[li];
		const float3 C = Lt.color;
		if( !lightIsArea( Lt ) ){
			float3 wi = Lt.directional ? Lt.direction : Lt.position - p;
			if( length( wi ) <= 1e-10f ) continue;
			wi = normalize( wi );
			const float3 fc = ggx::evalCos( f0, woL, toLocal( wi ), ax, ay );
			if( sum3( fc ) <= 0.0f ) continue;
			if( !clearW( st.time, leave( p, gn, wi, off ), wi, INF ) ) continue;
			color += mul( fc, C ) * PI;
			continue;
		}
		const int g = Lt.grid, nL = g * g;
		const float3 Le = C * ( PI / lightSolidAngle( Lt, p ) );
		float3 sum = f3( 0 );
		for( int k = 0; k < nL; k++ ){
			const float u = ( k % g + rng.uniform() ) / g, v = ( k / g + rng.uniform() ) / g;
			const float3 y = lightPointAt( Lt, p, u, v );
			float3 dd = y - p;
			const float dist = length( dd );
			if( dist <= 1e-10f ) continue;
			const float3 wi = dd / dist, wiL = toLocal( wi );
			const float3 fc = ggx::evalCos( f0, woL, wiL, ax, ay );
			if( sum3( fc ) <= 0.0f ) continue;
			const float pl = lightPdfToward( Lt, p, wi, dist );
			if( pl <= 0.0f ) continue;
			// aimed at y from the offset origin (shadowToward)
			const float3 o = leave( p, gn, wi, off );
			float3 ws;
			const float ts = shadowToward( o, y, ws );
			if( !( ts > 0.0f ) || !clearW( st.time, o, ws, ts ) ) continue;
			const float wgt = nB > 0 ? nL * pl / ( nL * pl + nB * ggx::pdfVNDF( woL, wiL, ax, ay ) ) : 1.0f;
			sum += mul( fc, Le ) * ( wgt / pl );
		}
		color += sum / (float)nL;
	}

	float3 refl = f3( 0 );
	for( int j = 0; j < nB; j++ ){
		const float u1 = ( j + rng.uniform() ) / nB, u2 = rng.uniform();
		const float3 wm = ggx::sampleVNDF( woL, ax, ay, u1, u2 );
		const float3 wiL = wm * ( 2.0f * dot( woL, wm ) ) - woL;
		if( wiL.z <= 0.0f ) continue;
		const float3 weight = ggx::schlick( f0, dot( woL, wm ) )
			* ( ggx::G2( woL, wiL, ax, ay ) / ggx::G1( woL, ax, ay ) );
		const float3 wi = normalize( toWorld( wiL ) );
		int hl = -1;
		float tLight = INF;
		for( int li = 0; li < params.numLights; li++ ){
			float tl;
			if( !params.numStops && !params.lights[li].traced ) continue;		// (below)
			if( lightHitBy( params.lights[li], p, wi, tl ) && tl < tLight ){ tLight = tl;  hl = li; }
		}
		// aimed at the light's point p + wi tLight from the offset origin (shadowToward)
		float3 wsL;
		const float3 oL = leave( p, gn, wi, off );
		// (metal.cc `lit`: takes the light of lamp li, met at t, if nothing is in front of it)
		auto lit = [&]( int li, float t ) -> bool {
			const float ts = shadowToward( oL, p + wi * t, wsL );
			if( !( ts > 0.0f ) || !clearW( st.time, oL, wsL, ts ) ) return false;
			const GpuLight& Lt = params.lights[li];
			const int nL = Lt.grid * Lt.grid;
			const float pl = lightPdfToward( Lt, p, wi, t ), pb = ggx::pdfVNDF( woL, wiL, ax, ay );
			const float wgt = nB * pb / ( nL * pl + nB * pb );
			refl += mul( weight, Lt.color * ( PI / lightSolidAngle( Lt, p ) ) ) * wgt;
			return true;
		};
		if( !params.numStops ) for( int li = 0; li < params.numLights; li++ ){		// mrt-206, `--lamps-pass` (metal.cc)
			float t;
			if( !params.lights[li].traced && lightHitBy( params.lights[li], p, wi, t ) && t < tLight ) lit( li, t );
		}
		if( hl >= 0 && lit( hl, tLight ) ) continue;
		refl += mul( weight, castRayW( leave( p, gn, wi, off ), wi, recDepth + 1, st ) );
	}
	if( nB > 0 ) color += refl / (float)nB;
	return color;
}

// calcReflectColor: numRays mirror (or glossy) rays. Sharp and cone: rays that come back
//  exactly the background count for nothing, and the average is over the others. Rough
//  GGX (mrt-95): every ray counts, the background as black
static __device__ float3 reflectW( const GpuMaterial& m, float3 p, float3 gn, float off, float3 normal, float3 d,
		int recDepth, int numRays, WState& st, const TexHit& th, const RayDiffG& diff ){
	const float3 r = d - normal * ( 2.0f * dot( d, normal ) );
	if( m.gloss <= 0.0f ) numRays = 1;
	// texture filtering: a sharp mirror carries the differentials (Scene::calcReflectColor)
	const RayDiffG rdiff = m.gloss <= 0.0f ? tfTransfer( diff, th, p, normal, 1.0f,
		[]( float3 dd, float3 nv, float3& out ){ out = dd - nv * ( 2.0f * dot( dd, nv ) );  return true; } ) : noDiff();
	float3 avg = f3( 0 );
	int misses = 0;
	for( int k = 0; k < numRays; k++ ){
		// gloss: a rough GGX mirror (mrt-95, ggx.h), weight G2/G1; a ray below the
		//  surface carries nothing but still counts. `gloss_cone on`: the 2007 cone
		float3 rp = r;
		float w = 1.0f;
		if( m.gloss > 0.0f && !params.glossCone ){
			const float3 nf = dot( d, normal ) < 0.0f ? normal : -normal;
			const float a = ggx::glossAlpha( m.gloss );
			const float u1 = (float)st.ps->rng.uniformD();
			const float u2 = (float)st.ps->rng.uniformD();
			const float3 wm = ggx::sampleRoughNormal( d, nf, a, u1, u2 );
			rp = d - wm * ( 2.0f * dot( d, wm ) );
			w = ggx::roughWeight( d, rp, nf, a, false );
			if( w <= 0.0f ) continue;
		}
		else if( m.gloss > 0.0f )
			rp = jitterW( r, m.gloss, st.ps->rng );
		float3 c = castRayW( leave( p, gn, rp, off ), rp, recDepth, st, rdiff );
		if( c.x == params.bgW.x && c.y == params.bgW.y && c.z == params.bgW.z ){
			if( !( m.gloss > 0.0f && !params.glossCone ) )
				misses++;		// 2007: not in the average; a rough mirror keeps it (black)
			c = f3( 0 );
		}
		avg += c * w;
	}
	return avg / (float)max( 1, numRays - misses );
}

// Scene::refractRay
static __forceinline__ __device__ bool refractRayW( float3 d, float3 n, float ni, float nt, float dDOTn, float3& dir ){
	float under = 1.0f - ( 1.0f / ( nt * nt ) ) * ( ni * ni ) * ( 1.0f - dDOTn * dDOTn );
	if( under < 0.0f ) return false;
	under = sqrtf( under );
	dir = ( d - n * dDOTn ) * ( ni / nt ) - n * under;
	return true;
}

// calcRefractColor: into the glass from outside; out of it (Beer over the hit's
//  distance), or total internal reflection; Schlick mixes the reflection in
static __device__ float3 refractW( const GpuMaterial& m, float3 p, float3 gn, float off, float3 normal, float3 d, float tHit,
		float3 reflectCol, int recDepth, int numRays, WState& st, const TexHit& th, const RayDiffG& diff ){
	float kr = 1.0f, kg = 1.0f, kb = 1.0f, c;
	const float dDOTn = dot( d, normal );
	float3 tdir = f3( 0 );
	if( dDOTn < 0.0f ){
		refractRayW( d, normal, 1.0f, m.refractIndex, dDOTn, tdir );
		c = dot( -d, normal );
	}
	else{
		const float3 e = m.w.ext;
		kr = expf( -e.x * tHit );  kg = expf( -e.y * tHit );  kb = expf( -e.z * tHit );
		if( refractRayW( d, -normal, m.refractIndex, 1.0f, dDOTn, tdir ) )
			c = dot( normalize( tdir ), normal );
		else
			return f3( kr * reflectCol.x, kg * reflectCol.y, kb * reflectCol.z );
	}
	if( m.w.blur <= 0.0f ) numRays = 1;
	// texture filtering: a clear refraction carries the differentials, the offset rays
	//  bent by refractRayW with the same arguments (Scene::calcRefractColor)
	RayDiffG tdiff = noDiff();
	if( m.w.blur <= 0.0f ){
		const bool entering = dDOTn < 0.0f;
		const float ni = entering ? 1.0f : m.refractIndex, nto = entering ? m.refractIndex : 1.0f;
		tdiff = tfTransfer( diff, th, p, normal, 1.0f, [&]( float3 dd, float3 nv, float3& out ){
			return refractRayW( dd, entering ? nv : -nv, ni, nto, dot( dd, nv ), out );
		} );
	}
	// r0 from the glass's own index on both sides (Scene::calcRefractColor; c is the
	//  air-side cosine). It used the exit side's index (1), so r0 was 0 on exit and
	//  leaving glass had no Fresnel reflection (audit #9b)
	const float ng = m.refractIndex;
	const float r0 = ( ng - 1.0f ) * ( ng - 1.0f ) / ( ( ng + 1.0f ) * ( ng + 1.0f ) );
	const float R = r0 + ( 1.0f - r0 ) * powW( 1.0f - c, 5.0f );
	float3 avg = f3( 0 );
	const float tl = length( tdir );
	const float3 t = tl > 0.0f ? tdir / tl : tdir;
	const bool entering = dDOTn < 0.0f;
	const bool rough = m.w.blur > 0.0f && !params.glossCone;
	for( int k = 0; k < numRays; k++ ){
		float3 tc;
		if( rough ){
			// blur: a rough GGX dielectric (mrt-95, ggx.h): the incoming d refracts about
			//  a sampled visible normal (Snell at that normal, not the 2007 exit quirk),
			//  weight G2/G1; a microfacet that reflects it all gives the reflection
			const float3 nf = entering ? normal : -normal;
			const float a = ggx::blurAlpha( m.w.blur, m.refractIndex );
			const float u1 = (float)st.ps->rng.uniformD();
			const float u2 = (float)st.ps->rng.uniformD();
			const float3 wm = ggx::sampleRoughNormal( d, nf, a, u1, u2 );
			float3 tp;
			if( dot( d, wm ) >= 0.0f )
				tc = f3( 0 );		// a back-facing microfacet (rounding at grazing): lost, as in path mode
			else if( !refractRayW( d, wm, entering ? 1.0f : m.refractIndex, entering ? m.refractIndex : 1.0f,
					dot( d, wm ), tp ) )
				tc = reflectCol;
			else{
				const float w = ggx::roughWeight( d, tp, nf, a, true );
				tc = w > 0.0f ? castRayW( leave( p, gn, tp, off ), tp, recDepth, st, tdiff ) * w : f3( 0 );
			}
		}
		else{
			const float3 tp = m.w.blur > 0.0f ? jitterW( t, m.w.blur, st.ps->rng ) : t;
			tc = castRayW( leave( p, gn, tp, off ), tp, recDepth, st, tdiff );
		}
		avg += f3( kr * ( R * reflectCol.x + ( 1.0f - R ) * tc.x ),
		           kg * ( R * reflectCol.y + ( 1.0f - R ) * tc.y ),
		           kb * ( R * reflectCol.z + ( 1.0f - R ) * tc.z ) );
	}
	return avg / (float)numRays;
}

// Scene::calcPointColor at hit h of the ray o + t d (d unit; dirLen: the CPU's |dir|)
static __device__ float3 whittedPoint( const Hit& h, float3 o, float3 d, float dirLen, int recDepth, WState& st,
		const RayDiffG& diff ){
	const Shade sh = decodeHit( h, o, d );
	const float3 p = sh.p, gn = sh.gn;
	const GpuMaterial& m = params.materials[sh.surf];
	const GpuWhitted& w = m.w;
	float3 n = sh.n;

	const bool firstHit = st.primary && !st.hit;
	if( firstHit ){
		st.hit = 1;
		st.ink = w.nprEdges || w.hatch >= 0 || w.stipple >= 0;
		st.normal = normalize( n );
	}
	// silhouette edges (spheres): the eye ray grazes the surface
	if( w.edges && h.kind == HIT_SPHERE ){
		const float EdotN = dot( d, n ) * dirLen;
		if( EdotN > -w.edgeWidth && EdotN <= w.edgeWidth ){
			if( firstHit ) st.albedo = w.edgeColor;
			return w.edgeColor;
		}
	}
	// the colour, textures and relief (Scene::surfaceAlbedo; may tilt n)
	// texture filtering (texfilter.h): this ray's footprint here
	TexHit th = sh.th;
	if( params.texFilter ) tfFootprint( th, diff, p );
	const float3 matColor = hasTexture( m ) ? surfaceAlbedo( m, params.images, params.procTex, th, n ) : m.color;
	float3 fc = matColor;
	if( firstHit ) st.albedo = matColor;

	if( m.metal ){
		fc = metalW( m, p, gn, sh.off, n, d, recDepth, st );
		if( w.stipple >= 0 ) return stippleW( m, objectPoint( m, sh.th.p ), fc );
		if( w.hatch >= 0 ) return hatchW( m, p, h.t, fc );
		return fc;
	}
	if( !w.shadingOn ) return fc;
	if( m.sss > 0.0f ){
		const float k = m.sss;
		fc = phongW( m, p, gn, sh.off, n, matColor, 1.0f - k, st, d );
		fc += calcSubsurface( m, sh.surf, p, n, matColor, *st.ps, st.ps->stratify && st.primary, h, d ) * k;
	}
	else
		fc = phongW( m, p, gn, sh.off, n, matColor, 1.0f, st, d );

	const int numRays = recDepth < 2 ? 5 : 1;
	st.primary = 0;
	recDepth++;

	float3 reflectColor = f3( 0 );
	if( w.reflective && recDepth < 10 ){
		reflectColor = reflectW( m, p, gn, sh.off, n, d, recDepth, numRays, st, th, diff );
		fc = fc + mul( mul( f3( 1 ) - fc, reflectColor ), m.reflect );
	}
	if( w.dielectric && recDepth < 10 ){
		const float3 rc = refractW( m, p, gn, sh.off, n, d, h.t, reflectColor, recDepth, numRays, st, th, diff );
		fc = fc + mul( f3( 1 ) - fc, rc );
	}
	if( w.stipple >= 0 ) return stippleW( m, objectPoint( m, sh.th.p ), fc );
	if( w.hatch >= 0 ) return hatchW( m, p, h.t, fc );
	return fc;
}

extern "C" __global__ void __miss__whitted(){ wcall()->color = params.bgW; }

extern "C" __global__ void __closesthit__whitted(){
	WCall* c = wcall();
	Hit h;
	h.t = optixGetRayTmax();
	h.prim = primIndex();
	h.time = optixGetRayTime();
	h.b1 = h.b2 = 0.0f;
	const OptixPrimitiveType pt = optixGetPrimitiveType();
	if( pt == OPTIX_PRIMITIVE_TYPE_TRIANGLE ){
		const float2 b = optixGetTriangleBarycentrics();
		h.kind = HIT_TRIANGLE;  h.b1 = b.x;  h.b2 = b.y;
	}
	else if( pt == OPTIX_PRIMITIVE_TYPE_CUSTOM )		// spheres (__intersection__sphere)
		h.kind = HIT_SPHERE;
	else{
		h.kind = HIT_CURVE;
		h.b1 = optixGetCurveParameter();
	}
	tieFirst( h, optixGetWorldRayOrigin(), optixGetWorldRayDirection(), h.time );
	const float3 col = whittedPoint( h, optixGetWorldRayOrigin(), optixGetWorldRayDirection(), c->dirLen, c->recDepth, *c->st, c->diff );
	c->color = clamp01( col );
}
