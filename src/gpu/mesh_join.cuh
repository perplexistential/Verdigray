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

// mrt-199: a share of light in fixed point, 2^-32 units (GpuImages::pixelSum): whole numbers add up the same in any order
static __forceinline__ __device__ unsigned long long imageFixed( float v ){
	return !( v > 0.0f ) ? 0ull : v >= 2147483648.0f ? 0x7FFFFFFFFFFFFFFFull : (unsigned long long)llrint( (double)v * 4294967296.0 );
}

// mrt-211 (LampPicture::add): the same in steps of GpuImages::turnUnit, for the parts that glare or a traced lens gives out
static __forceinline__ __device__ unsigned long long imageSteps( float v ){
	const double n = (double)v / params.lampSeen.turnUnit;
	return !( n > 0.0 ) ? 0ull : n >= 4.6e18 ? 4600000000000000000ull : (unsigned long long)llrint( n );
}

// mrt-212 (lampimage::CamRay): a point's start behind a lens; it lies in the lanes' buffer, written once a point, read at its finds
struct ImageLens { float3 o, d;  int n;  int pixel[optics::HERO_N];  float3 w[optics::HERO_N]; };		// d: unit
// lamp_image.cc lampFilmOf: the film point of a pinhole's or a thin lens's camera that sees along d from its point o of the lens
//  (mrt-211: by the lens words too, in doubles as the rest; seen: how strongly, by those)
static __device__ __noinline__ float imageWords( float3 o, float time, double& fx, double& fy ){
	LAMP_CAM_AT( C, time );
	lamp::LensCam<mn::D3, double> D = {};
	D.eye = mnD( C.eye );  D.U = mnD( C.U );  D.Vv = mnD( C.Vv );
	D.llu = C.llu;  D.llv = C.llv;  D.ru = C.ru;  D.rv = C.rv;
	D.radius = C.radius;  D.blades = C.blades;  D.bladeRot = C.bladeRot;
	D.halfDiag = C.halfDiag;  D.catEye = C.catEye;  D.distort = C.distort;  D.fault = C.fault;
	return (float)lamp::filmSeen( D, mnD( o ), fx, fy );
}
static __forceinline__ __device__ bool imageFilmOf( float3 o, const mn::D3& d, float time, double& fx, double& fy, float* seen = nullptr ){
	LAMP_CAM_AT( C, time );
	const double t = C.wr / mn::dot( d, mnD( C.W ) );
	fx = ( mn::dot( d, mnD( C.U ) ) * t - C.llu ) / C.ru;  fy = ( mn::dot( d, mnD( C.Vv ) ) * t - C.llv ) / C.rv;
	if( t > 0.0 && params.lampSeen.lens && C.radius > 0.0f ){
		// (lamp_lens's thinFilm by the direction alone: in floats a point far from the origin would lose it)
		const mn::D3 f = mnD( o ) - mnD( C.eye ) + d * ( -(double)C.focus / mn::dot( d, mnD( C.W ) ) );
		const double s = -(double)C.wr / C.focus;
		fx = ( mn::dot( f, mnD( C.U ) ) * s - C.llu ) / C.ru;  fy = ( mn::dot( f, mnD( C.Vv ) ) * s - C.llv ) / C.rv;
	}
	if( seen ) *seen = 1.0f;
	if( !( t > 0.0 && C.halfDiag > 0.0f ) ) return t > 0.0;
	const float by = imageWords( o, time, fx, fy );
	if( seen ) *seen = by;
	return by > 0.0f;
}
// the differentials of a camera ray that leaves the lens at o along d (unit) from film point (fx, fy): lamp_image.cc lampFilmDiff
static __device__ __noinline__ void imageFilmDiff( float3 o, float3 d, double fx, double fy, float time, RayDiffG& r ){
	r.valid = 1;
	r.ox = r.oy = o;
	lamp::lensRays( LAMP_CAM( time ), (float)fx, (float)fy, o, d, r.dx, r.dy );
}
// the cell of a camera sample behind a lens (Scene::lampImageWeight): its film point's, or the turned ray's under glare
static __forceinline__ __device__ int imageCellOf( double x, double y, float3 o, float3 dRaw, float time ){
	const GpuImages& G = params.lampSeen;
	const int w = params.lamp.cam.w, h = params.lamp.cam.h;
	if( G.glare && !imageFilmOf( o, mnD( normalize( dRaw ) ), time, x, y ) ) return -1;
	if( !( x >= 0.0 && y >= 0.0 && x < w && y < h ) ) return -1;
	return (int)( x * G.cells ) + (int)( y * G.cells ) * ( w * G.cells );
}
// mray.cc imageCamRay: the ray a camera with a lens, diffraction or a lens distortion sends from film point (x, y), as cameraSample makes it, and
//  its colour weights. false: the lens stops it
static __device__ __noinline__ bool imageCamRay( double x, double y, float time, Rng& rng, ImageLens& r ){
	CAM_AT( cam, time );
	const int px = (int)x, py = (int)y;
	const double ur0 = cam.llu + (double)px * cam.ru, vr0 = cam.llv + (double)py * cam.rv;
	double ur = cam.llu + x * cam.ru, vr = cam.llv + y * cam.rv;
	const double fx = ur / cam.halfDiag, fy = vr / cam.halfDiag;
	if( cam.distortion != 0.0f ){
		const double s = 1.0 + cam.distortion * ( fx * fx + fy * fy );
		ur *= s;  vr *= s;
	}
	float lams[optics::HERO_N], lbs[3 * optics::HERO_N], wh[3], wm[3] = { 1.0f, 1.0f, 1.0f }, su = 0.0f, sv = 0.0f;
	if( cam.pickLambda ){
		const float u = rng.uniform();
		for( int k = 0; k < optics::HERO_N; k++ ){
			float3 f = f3( 1 );
			lams[k] = sampleWavelength( params.lambdaW, params.lambdaCdf, k ? optics::heroU( u, k ) : u, f );		// (RGB: with spectra lamp paths do not go with such a lens)
			lbs[3 * k] = f.x;  lbs[3 * k + 1] = f.y;  lbs[3 * k + 2] = f.z;
		}
	}
	if( cam.diffract ){ su = rng.uniform();  sv = rng.uniform(); }
	const optics::PsfView psf = { cam.psfRow, cam.psfCol, cam.psfN, cam.psfPerUnit };
	r.n = 1;
	r.pixel[0] = px + py * (int)cam.numX;
	if( cam.traced ){
		const bool wide = params.lensWide.out != nullptr;
		const double S = cam.filmScale;
		const float u = rng.uniform(), v = rng.uniform();
		const float rect[4] = { (float)( -( ur0 + cam.ru ) * S ), (float)( -( vr0 + cam.rv ) * S ), (float)( -ur0 * S ), (float)( -vr0 * S ) };
		const float film[4] = { (float)( -( cam.llu + (double)cam.numX * cam.ru ) * S ), (float)( -( cam.llv + (double)cam.numY * cam.rv ) * S ),
			(float)( -(double)cam.llu * S ), (float)( -(double)cam.llv * S ) };
		float weight, wLane[optics::HERO_N], land[2 * optics::HERO_N];
		optics::V3<float> lo, ld;
		if( !optics::heroLens<float>( cam.lens, cam.diffract ? &psf : nullptr, cam.kPsf, (float)( -ur * S ), (float)( -vr * S ), wide ? film : rect, lams, lbs,
				u, v, su, sv, lo, ld, weight, wh, wm, 0.0f, nullptr, wide ? wLane : nullptr
#ifdef MRT_CAMERA_AIM
				, params.camAim.psfSums
#endif
				, wide ? land : nullptr ) ) return false;
		const float s = 1.0f / cam.lens.mmPerUnit;
		r.o = cam.eye + ( cam.U * lo.x + cam.V * lo.y + cam.W * ( lo.z - cam.lens.pupilZ ) ) * s;
		r.d = normalize( cam.U * ld.x + cam.V * ld.y + cam.W * ld.z );
		if( wide ){
			r.n = 0;
			for( int k = 0; k < optics::HERO_N; k++ ) if( wLane[k] > 0.0f ){
				unsigned lx = px, ly = py;
				if( k > 0 ){		// (lensSpread)
					const float X = ( -land[2 * k] / cam.filmScale - cam.llu ) / cam.ru, Y = ( -land[2 * k + 1] / cam.filmScale - cam.llv ) / cam.rv;
					lx = min( (unsigned)fmaxf( X, 0.0f ), cam.numX - 1 );
					ly = min( (unsigned)fmaxf( Y, 0.0f ), cam.numY - 1 );
				}
				r.pixel[r.n] = (int)( ly * cam.numX + lx );
				r.w[r.n++] = f3( lbs[3 * k], lbs[3 * k + 1], lbs[3 * k + 2] ) * wLane[k];
			}
			return r.n > 0;
		}
	}
	else{
		float dx = 0.0f, dy = 0.0f;
		if( cam.diffract ){
#ifdef MRT_CAMERA_AIM
			const float rect[4] = { (float)ur0, (float)vr0, (float)( ur0 + cam.ru ), (float)( vr0 + cam.rv ) };
			optics::heroPsf<float>( psf, cam.kPsf, lams, lbs, su, sv, dx, dy, wh, wm, nullptr, params.camAim.psfSums, rect, (float)ur, (float)vr );
#else
			optics::heroPsf<float>( psf, cam.kPsf, lams, lbs, su, sv, dx, dy, wh, wm );
#endif
		}
		r.o = cam.eye;
		r.d = cam.U * (float)( ur + dx ) + cam.V * (float)( vr + dy ) + cam.W * cam.wr;
		if( cam.aperture > 0.0f ){
			LAMP_CAM_AT( C, time );
			const float u = rng.uniform(), v = rng.uniform();
			const float3 sharp = cam.eye + r.d * ( -cam.focusDist / cam.wr );
			r.o = lamp::lensPoint( C, u, v );
			if( cam.catEye > 0.0f ){		// mray.cc throughBarrel
				const float ox = cam.catEye * (float)fx, oy = cam.catEye * (float)fy;
				for( int tries = 1; ; tries++ ){
					const float3 e = r.o - cam.eye;
					const float lx = dot( e, cam.U ) / cam.aperture - ox, ly = dot( e, cam.V ) / cam.aperture - oy;
					if( !( lx * lx + ly * ly > 1.0f ) ) break;
					if( tries > 32 ){ r.o = cam.eye + ( cam.U * ( 0.5f * ox ) + cam.V * ( 0.5f * oy ) ) * cam.aperture;  break; }
					const float a = rng.uniform(), b = rng.uniform();
					r.o = lamp::lensPoint( C, a, b );
				}
			}
			r.d = sharp - r.o;
		}
		r.d = normalize( r.d );
	}
	r.w[0] = f3( wm[0], wm[1], wm[2] );
	return true;
}

// lampimage::Table::inCell: the points of a cell, in a pixel that is open so
static __forceinline__ __device__ int imageInCell( char open, int mark ){
	const GpuImages& G = params.lampSeen;
	return open == 2 ? ( mark ? G.fullB : 0 ) : mark & IMAGE_MARK_FULL ? G.full : mark ? max( G.few, G.fullB ) : G.few;
}
// a marking point's find: its cell's mark (the cells of a word are written by many lanes at once)
static __forceinline__ __device__ void imageMark( unsigned at, bool body ){
	atomicOr( (unsigned*)params.lampSeen.marks + ( at >> 2 ), ( body ? (unsigned)IMAGE_MARK_BODY : (unsigned)IMAGE_MARK_FULL ) << 8 * ( at & 3 ) ); }
#ifdef MRT_IMAGE_BODIES
// Scene::lampImageCell: the points a pixel has where film point x, y is in a marked cell; else 0
static __forceinline__ __device__ float imageCellPoints( double x, double y ){
	const GpuImages& G = params.lampSeen;
	const int w = params.lamp.cam.w, h = params.lamp.cam.h;
	if( !( G.on && G.bodies && x >= 0.0 && y >= 0.0 && x < w && y < h ) ) return 0.0f;
	const char o = G.open[(int)x + (int)y * w];
	const int mark = o ? G.marks[(size_t)( x * G.cells ) + (size_t)( y * G.cells ) * ( (size_t)w * G.cells )] : 0;
	return mark ? (float)( imageInCell( o, mark ) * G.cells * G.cells ) : 0.0f;
}
// Scene::lampImageMarked: ... where the camera's path is of a marked cell: imageWeight's film point
static __device__ __noinline__ float imageMarked( float3 camD, int camCell TIME_PARAM ){
	const GpuImages& G = params.lampSeen;
	LAMP_PIN_AT( C, time );
	if( G.lens ){
		const int row = C.w * G.cells;
		return camCell < 0 ? 0.0f : imageCellPoints( ( camCell % row + 0.5 ) / G.cells, ( camCell / row + 0.5 ) / G.cells );
	}
	const mn::D3 d = mnD( camD );
	const double t = C.wr / mn::dot( d, mnD( C.W ) );
	return t > 0.0 ? imageCellPoints( ( mn::dot( d, mnD( C.U ) ) * t - C.llu ) / C.ru, ( mn::dot( d, mnD( C.Vv ) ) * t - C.llv ) / C.rv ) : 0.0f;
}
#endif
// Scene::lampImageWeight
//  mirror: by a sharp mirror share on the way (mrt-193: counted apart)
//  of: what the way ends on (lampimage::Kind): a lamp, the environment map (mrt-202), a glowing surface (mrt-211). (No default: in
//  the motion programs a time follows it)
enum ImageOf { IMAGE_OF_LAMP, IMAGE_OF_SKY, IMAGE_OF_GLOW };
// mrt-211: with glare, camD is the ray as it was turned, and its pixel's share and its own weight (`glare_aimed`) come from the
//  sample: the film point of camD is another pixel's
#ifdef MRT_CAMERA_LENS
#define IMAGE_CAM_PARAM , int camCell, float camShare, int camFar
#define IMAGE_CAM_ARG( ps ) , ps.camCell, ps.camShare, ps.camFar
#else
#define IMAGE_CAM_PARAM , int camCell
#define IMAGE_CAM_ARG( ps ) , ps.camCell
#endif
static __device__ __noinline__ float imageWeight( float3 camD, float k, float T, float brings, bool mirror, ImageOf of IMAGE_CAM_PARAM TIME_PARAM ){
	LAMP_PIN_AT( C, time );
	const mn::D3 d = mnD( camD );
	const double t = C.wr / mn::dot( d, mnD( C.W ) );
	double x = ( mn::dot( d, mnD( C.U ) ) * t - C.llu ) / C.ru, y = ( mn::dot( d, mnD( C.Vv ) ) * t - C.llv ) / C.rv;
	if( params.lampSeen.lens ){		// mrt-212: the middle of the sample's cell
		const int row = C.w * params.lampSeen.cells;
		x = camCell < 0 ? -1.0 : ( camCell % row + 0.5 ) / params.lampSeen.cells;  y = ( camCell / row + 0.5 ) / params.lampSeen.cells;
	}
	const bool inside = ( t > 0.0 || params.lampSeen.lens ) && x >= 0.0 && y >= 0.0 && x < C.w && y < C.h;
#ifdef MRT_CAMERA_LENS
	const float seen = brings * camShare;
#else
	const float seen = inside ? brings * passShare( (unsigned long long)( (int)x + (int)y * C.w ) ) : brings;		// (mrt-209: for the report)
#endif
	if( !inside || !params.lampSeen.open[(int)x + (int)y * C.w] ){
		imageCount( IMAGE_MISSED, seen );
		imageCount( IMAGE_MISSES );
		if( seen > params.lampSeen.n * params.lampSeen.limit ) imageCount( IMAGE_STRONG );
		return 1.0f;
	}
	if( of != IMAGE_OF_LAMP ) atomicAdd( params.lampSeen.counts + ( of == IMAGE_OF_SKY ? IMAGE_BY_CAMERA_S : IMAGE_BY_CAMERA_G ), imageFixed( seen / params.lampSeen.n ) );
	else imageCount( mirror ? IMAGE_BY_CAMERA_M : IMAGE_BY_CAMERA, seen );
	imageCount( of == IMAGE_OF_SKY ? IMAGE_FINDS_S : of == IMAGE_OF_GLOW ? IMAGE_FINDS_G : mirror ? IMAGE_FINDS_M : IMAGE_FINDS );
#ifdef MRT_CAMERA_LENS
	if( camFar ) atomicAdd( params.lampSeen.counts + IMAGE_BY_CAMERA_T, imageFixed( seen / params.lampSeen.n ) );
#endif
	const float cam = params.lampSeen.n * k;
	// mrt-193: against the points of the cell the sample fell into
	const GpuImages& G = params.lampSeen;
	const int mark = G.marks[(size_t)( x * G.cells ) + (size_t)( y * G.cells ) * ( (size_t)C.w * G.cells )];
	const float w = cam / ( cam + (float)( imageInCell( G.open[(int)x + (int)y * C.w], mark ) * G.cells * G.cells ) * imageShare( T ) );
	if( of != IMAGE_OF_LAMP ) atomicAdd( G.counts + IMAGE_CAM_WEIGHED_F, imageFixed( seen / G.n * w ) );		// (the report's: what is in the picture)
	else imageCount( IMAGE_CAM_WEIGHED, seen * w * 1024.0f );
	return w;
}

// mrt-202 (Scene::lampThinWeight): the camera's part of what it found by way `code` through sheets and films; (x, y): the sample's film point
//  light: the lamp's number, or -1: the sky, along d; -2: a glowing surface. e: what it brings the sample at weight 1; after: past a dispersive glass
static __device__ __noinline__ float thinWeight( float3 camD, double x, double y, thin::Code code, int light, float3 d, float3 e, bool after, bool deep, float time ){
	const GpuImages& G = params.lampSeen;
	if( G.thinFinds ){		// (Table::views: the CPU gives the share)
		bool listed = false;
		for( int i = 0; i < G.thinNumLights && light > -2 && !listed; i++ ){
			const GpuThinLight& l = G.thinLights[i];
			const float3 off = cross( d, l.at );
			listed = l.light == light && ( light >= 0 || ( dot( d, l.at ) > 0.0f && dot( off, off ) <= l.sinR * l.sinR ) );
		}
		if( !listed ) return 1.0f;
		if( !finite3( e ) ) return 0.0f;		// (before it takes a place)
		const uint3 idx = optixGetLaunchIndex();
		const GpuThinRay& r = G.thinRays[(unsigned long long)idx.y * params.cam.numX + idx.x];
		const unsigned at = atomicAdd( G.thinCount, 1u );
		if( at >= G.thinCap ) return 0.0f;		// (full: lost, and said by the host)
		thin::Find& f = G.thinFinds[at];
		f.from[0] = r.from.x;  f.from[1] = r.from.y;  f.from[2] = r.from.z;
		f.dir[0] = camD.x;  f.dir[1] = camD.y;  f.dir[2] = camD.z;
		f.e[0] = e.x;  f.e[1] = e.y;  f.e[2] = e.z;
		f.n = after ? 1 : r.n;
		for( int k = 0; k < f.n; k++ ){
			const float3 by = after ? r.after : r.before[k];
			f.by[k][0] = by.x;  f.by[k][1] = by.y;  f.by[k][2] = by.z;
			f.pixel[k] = r.pixel[k];
		}
		f.time = time;  f.x = x;  f.y = y;  f.code = code;  f.deep = deep;
		return 0.0f;
	}
	const lamp::Cam<float3, float>& C = params.lamp.cam;		// (none that moves: Scene::buildLampThin)
	if( G.thinTurned && !imageFilmOf( C.eye, mnD( camD ), time, x, y ) ) return 1.0f;
	if( !( x >= 0.0 && y >= 0.0 && x < C.w && y < C.h ) ) return 1.0f;
	const int px = (int)x, py = (int)y;
	const unsigned* at = G.thinAt + (size_t)py * C.w + px;
	if( at[1] == at[0] ) return 1.0f;
	float P;
	return 1.0f - thin::share( G.thinLeaves + at[0], (int)( at[1] - at[0] ), code, (float)( x - px ), (float)( y - py ), G.thinN, P );
}

// a branch of a point's way through the glass, and all a lane keeps between launches
//  W: T, but at a body's lobe a fixed number for what is drawn: what the weights and the chances read; e: the light samples beside k; body: it has met such a lobe (Scene::glassWays)
struct ImageAt { mn::D3 from, d;  GlassIn in;  float3 gn, T, W;  float off, k, p, e;  short len;  unsigned char bounces;  bool glass : 1, mirror : 1, coloured : 1, lobe : 1, body : 1;
#ifdef MRT_LAMP_SPECTRAL
	float lane[4];		// mrt-202 (lamp_image.h Way::lane): what each wavelength of the point is let through
#endif
};		// bounces: the rough mirror shares it has met (at most lampimage::LOBES); lobe: such a one last; glass, mirror, coloured: it has met one (mrt-193; mrt-203: a dispersive one; T is without ImageHot::lambda's colour weight); in: mrt-203, Beer's law as in tracePath (glass_in.h)
// mrt-199: what a lane works with, ray by ray: a copy of it is kept in registers through a launch (ImageLane::h). The branches
//  that wait are read and written in the lanes' buffer itself: indexed by a count, they would put the whole copy in the
//  thread's local memory, so that every ray read and wrote its state through the caches
struct ImageHot {
#ifdef MRT_LAMP_SPECTRAL
	float  ul, lam[4];				// mrt-202: a point's four wavelengths, and the draw they are from
#endif
	Rng    rng;
	double u0, v0;
	float  time;
	int    job, point, waiting;		// job: its number + 1, 0: none
	int    end;						// mrt-193: the job's points are point .. end - 1 of its cell's (marking: of its pixel's)
	float  own;						//  its cell's points as a pixel's (lamp_image.h: P)
	unsigned markAt;				//  marking: the cell of the point on its way, in GpuImages::marks
	bool   going;					// `at` has a ray to trace
	bool   bodies;					// its points go on by narrow lobes of bodies too (a marked cell, or marking)
	int    pointRays;				// mrt-199 (GpuImages::clocks): the rays of the point on its way
	unsigned round;					// mrt-199 (GpuImages::order): the jobs it has taken
	unsigned jobRays;				// mrt-199 (GpuImages::jobRays): its job's rays so far (in the padding before `at`: the size is the same)
	float  lambda;					// mrt-203 (GpuImages::disperses): the point's wavelength, nm, for its ways through dispersive glass
	ImageAt at;
};
struct ImageLane {
	ImageHot  h;
	ImageAt   wait[IMAGE_WAITING];
	ImageLens lens;		// mrt-212
};
#ifdef MRT_LAMP_SPECTRAL
enum { IMAGE_LANE_SIZE = IMAGE_LANE_SPEC };
#else
enum { IMAGE_LANE_SIZE = IMAGE_LANE_BYTES };
#endif
static_assert( sizeof( ImageLane ) <= IMAGE_LANE_SIZE, "gpu_host.cc sizes GpuImages::lanes by it" );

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
// mrt-211 (Scene::lampImageScatters): does a ray from o along d scatter in the fog or a volume before t? By the camera's chance
//  (tracePath, "does the ray scatter before what it reaches?"), on every stretch, inside glass too. The point then ends, and one that
//  gets by takes no factor: that chance is in both sides' densities alike, and cancels (lamp_image.h)
static __device__ __noinline__ bool imageScatters( float3 o, float3 d, float t, Rng& rng ){
	const GpuMedia& M = params.media;
	float t0, t1;
	if( M.fog ){
		const float tf = -logf( 1.0f - fminf_( rng.uniform(), 0.99999994f ) ) / M.fogDensity;
		if( boxSpan( M.fogLo, M.fogHi, o, d, t, t0, t1 ) && t0 + tf < t1 ) return true;
	}
	for( int vi = 0; vi < M.numVolumes; vi++ ) if( volCollide( M.volumes[vi], o, d, t, rng, t0 ) ) return true;
	return false;
}
// the film point of a counting job's point: over its cell; u0, v0: the point's own numbers
static __forceinline__ __device__ void imageFilm( int j, int point, double u0, double v0, double& fx, double& fy ){
	const GpuImages& G = params.lampSeen;
	const int w = params.lamp.cam.w, pixel = G.pixels[j / G.jobsEach], px = pixel % w, py = pixel / w, cell = j % G.jobsEach / G.parts;
	const double u = u0 + point * 0.7548776662466927, v = v0 + point * 0.5698402909980532;		// the R2 sequence
	fx = ( px * G.cells + cell % G.cells + u - floor( u ) ) / G.cells;
	fy = ( py * G.cells + cell / G.cells + v - floor( v ) ) / G.cells;
}
#ifdef MRT_CAMERA_LENS
// mrt-211 (Scene::lampImageTurn, lamp_image.h): of a find v of the point whose ray leaves `from` along d the share F that the camera's glare turns, given out
//  to the pixels it would have come from. Returns how much of v landed in the frame; far: past TURN_FAR
static __device__ __noinline__ float imageTurn( float3 v, float3 from, mn::D3 d, float time, double u0, double v0, float& far ){
	const GpuImages& G = params.lampSeen;
	LAMP_PIN_AT( C, time );
	const mn::D3 W = mnD( C.W );
	const optics::V3<float> w = optics::v3<float>( (float)d.x, (float)d.y, (float)d.z );
	const optics::GlareView glare = glareView();
	const float F = params.cam.glareF, cosW = (float)mn::dot( d, W ), most = ceilf( F * max3( v ) / G.turnPart );
	const int M = most > (float)IMAGE_TURN_MOST ? (int)IMAGE_TURN_MOST : most > 1.0f ? (int)most : 1;
	int lost = 0;
	float landed = 0.0f, here = 1.0f;		// here: how strongly the camera sees along the point's own ray, by its lens words
	far = 0.0f;
	double sx, sy;
	if( params.lampCam.halfDiag > 0.0f && !imageFilmOf( from, d, time, sx, sy, &here ) ) return 0.0f;		// (by a last bit alone: it started there)
	for( int i = 0; i < M; i++ ){
		// evenly spread over the pattern, as the points over a cell
		double a = u0 + i * 0.7548776662466927, b = v0 + i * 0.5698402909980532;
		a -= floor( a );  b -= floor( b );
		float g;
		const optics::V3<float> t0 = optics::glareScatter<float>( glare, w, (float)a, (float)b, g );
		const mn::D3 w0 = mn::d3( t0.x, t0.y, t0.z );
		const double cos0 = mn::dot( w0, W );
		double x, y;
		float there;
		if( !( imageFilmOf( from, w0, time, x, y, &there ) && x >= 0.0 && y >= 0.0 && x < C.w && y < C.h ) ){ lost++;  continue; }
		const float r = cosW / (float)cos0, part = r * r * r * ( there / here ) * F / M;
		unsigned long long* to = G.turnSum + 3 * ( (size_t)x + (size_t)y * C.w );
		atomicAdd( to, imageSteps( v.x * part ) );  atomicAdd( to + 1, imageSteps( v.y * part ) );  atomicAdd( to + 2, imageSteps( v.z * part ) );
		landed += part;
		if( optics::dot( t0, w ) < IMAGE_TURN_FAR ) far += part;
	}
	atomicAdd( G.counts + IMAGE_PARTS, (unsigned long long)M );
	if( lost ) atomicAdd( G.counts + IMAGE_PARTS_LOST, (unsigned long long)lost );
	if( most > (float)IMAGE_TURN_MOST ) imageCount( IMAGE_PARTS_CUT );
	return landed;
}
#endif
#ifdef MRT_LAMP_SPECTRAL
// mrt-202 (Scene::lampImagePixel): what a point's four wavelengths bring together, of a lamp hl (the light Le without a spectrum of its own is
//  all alike) or, under 0, of the light Le; last: over a stretch of so much in the glass the way is in (under 0: none)
static __device__ __noinline__ float3 imageLanes( const float* lam, const float* lane, float ul, int hl, float3 Le, int glass, float last ){
	const GpuSpectral& S = params.spectral;
	float3 E = f3( 0 );
	for( int k = 0; k < 4; k++ ){
		if( !( lane[k] > 0.0f ) ) continue;
		float3 worth;
		cameraWavelength( S, params.lambdaW, params.lambdaCdf, optics::heroU( ul, k ), worth );
		const float3 l = hl >= 0 ? lightAt( S, params.lights[hl], hl, lam[k], lam[k] ) * Le.x : Le;
		E += mul( l, worth ) * ( 0.25f * lane[k] * ( last >= 0.0f ? beerOver( glass, last, lam[k] ).x : 1.0f ) );
	}
	return E;
}
#endif
// (a spectral scene's points have that weight in their lanes: imageLanes)
#ifdef MRT_LAMP_SPECTRAL
#define IMAGE_COLOURS false
#else
#define IMAGE_COLOURS true
#endif
// mrt-203 (Scene::glassWays litK, litP): the light T of L.at's way (without its wavelength's colour weight) that the share k goes by, and p
static __forceinline__ __device__ float imageLitK( const ImageHot& L, float3 T ){ return max3( L.at.coloured && IMAGE_COLOURS ? mul( T, wavelengthColour( L.lambda ) ) : T ); }
static __forceinline__ __device__ float imageLitP( const ImageHot& L, float3 T ){
	if( !( L.at.coloured && IMAGE_COLOURS ) ) return max3( T );
	const float3 c = wavelengthColour( L.lambda );
	return comp( T, split::strongest( c.x, c.y, c.z ) );
}
// a find of light E at the point's own density `own`: to its pixel, over both sides' densities (mrt-199: by pixel, whole numbers).
//  k: Scene::lampImagePixel's k + e. E gets the colour of the way's wavelength here (mrt-203). Returns how much of it is in the picture, for the report: 1, or with glare (mrt-211) what stays and what landed
static __forceinline__ __device__ float imageFind( ImageHot& L, const ImageLens& S, float3& E, float own, float k ){
	if( L.at.coloured && IMAGE_COLOURS ) E = mul( E, wavelengthColour( L.lambda ) );
	const float3 add = E / ( params.lampSeen.n * k + own );
	const int at = ( L.job - 1 ) / params.lampSeen.jobsEach;
	unsigned long long* ps = params.lampSeen.pixelSum + 3 * (size_t)at;
	if( params.lampSeen.lens && !params.lampSeen.glare ){		// mrt-212: by the lens's colours, each wavelength where it lands
		const int pixel = params.lampSeen.pixels[at];
		for( int i = 0; i < S.n; i++ ){
			const float3 e = mul( add, S.w[i] );
			if( S.pixel[i] == pixel ){ atomicAdd( ps, imageFixed( e.x ) );  atomicAdd( ps + 1, imageFixed( e.y ) );  atomicAdd( ps + 2, imageFixed( e.z ) );  continue; }
			unsigned long long* to = params.lampSeen.turnSum + 3 * (size_t)S.pixel[i];
			atomicAdd( to, imageSteps( e.x ) );  atomicAdd( to + 1, imageSteps( e.y ) );  atomicAdd( to + 2, imageSteps( e.z ) );
		}
		return 1.0f;
	}
	atomicAdd( ps, imageFixed( add.x ) );  atomicAdd( ps + 1, imageFixed( add.y ) );  atomicAdd( ps + 2, imageFixed( add.z ) );
#ifdef MRT_CAMERA_LENS
	if( params.lampSeen.glare ){
		LAMP_PIN_AT( C, L.time );
		double fx, fy;
		imageFilm( L.job - 1, L.point - 1, L.u0, L.v0, fx, fy );		// (L.point: the next one's number)
		mn::D3 d = mnD( C.U ) * ( C.llu + fx * C.ru ) + mnD( C.Vv ) * ( C.llv + fy * C.rv ) + mnD( C.W ) * (double)C.wr;
		if( params.lampSeen.lens ) d = mnD( S.d );
		d = d * ( 1.0 / mn::len( d ) );
		const double u = L.rng.uniformD(), v = L.rng.uniformD();
		float far;
		const float landed = imageTurn( add, params.lampSeen.lens ? S.o : C.eye, d, L.time, u, v, far );
		atomicAdd( params.lampSeen.counts + IMAGE_BY_POINTS_T, imageFixed( mean3( E ) / own * far ) );
		return 1.0f - params.cam.glareF + landed;
	}
#endif
	return 1.0f;
}
// for the report, a find by a body's narrow lobe
static __forceinline__ __device__ void imageFoundB( float3 E, float own, float k, float in ){
	atomicAdd( params.lampSeen.counts + IMAGE_BY_POINTS_B, imageFixed( mean3( E ) / own * in ) );
	atomicAdd( params.lampSeen.counts + IMAGE_POINTS_WEIGHED_B, imageFixed( mean3( E ) / ( params.lampSeen.n * k + own ) * in ) );
	imageCount( IMAGE_HITS_B );
}
// does a marking point's find E mark its cell (Scene::markLampImages)? few: white x the points of a cell without a mark
static __forceinline__ __device__ bool imageMarks( const ImageHot& L, float3 E, float few, float k ){
	const GpuImages& G = params.lampSeen;
	const bool own = L.at.body || G.open[G.pixels[( L.job - 1 ) / G.jobsEach]] == 2;		// (no point counts there without a mark)
	return imageLitK( L, E ) > ( own ? G.white * G.n * k : few * L.at.p );
}
// Scene::emitterPdfArea: of the light samples, over a glowing surface's area
static __forceinline__ __device__ float emitPdfAt( const Hit& h, const GpuMaterial& m ){
#ifdef MRT_MESH_KEYS
	if( m.motion >= 0 && h.kind == HIT_SPHERE ) return movedPdfA( params, m.motion, m.emitPdfA0, params.spheres[h.prim].radius, h.time );
#endif
	return m.emitPdfA;
}
// a lane's differentials (GpuImages::diffs)
static __forceinline__ __device__ RayDiffG* imageDiffs( void ){ return params.lampSeen.diffs ? params.lampSeen.diffs + (size_t)optixGetLaunchIndex().x * ( 1 + IMAGE_WAITING ) : nullptr; }
// ... on from the hit h at p, there by d from `from`, by its mirror share or (eta over 0) through glass: texfilter::bounced. nn: the normal it goes
//  by, front: that is the surface's own side
static __device__ __noinline__ void imageDiffOn( const RayDiffG in, const Hit& h, float3 from, float3 d, float3 p, float3 nn, bool front, float eta, RayDiffG& out ){
	out.valid = 0;
	if( !in.valid ) return;
	Shade sh = decodeHit( h, from, d );
	tfFootprint( sh.th, in, p );
	out = eta > 0.0f ? tfTransfer( in, sh.th, p, nn, front ? 1.0f : -1.0f, TfInto{ eta } ) : tfTransfer( in, sh.th, p, nn, front ? 1.0f : -1.0f, TfMirror() );
}
// Scene::pointSide: the surface where a point goes on, as the camera's bounce has it. nn: its smooth normal on the point's side; rd: the point's
//  differentials there, or null
struct ImageSide { float3 n, bare, color;  MapOut maps;  bool relief; };
static __device__ __noinline__ void imageSide( const Hit& h, const GpuMaterial& m, float3 from, float3 d, float3 p, float3 nn, const RayDiffG* rd, ImageSide& a ){
	a.n = a.bare = nn;  a.color = m.color;
	a.maps.rough = -1.0f;  a.maps.spec = 1.0f;  a.maps.bumpVar = 0.0f;
	a.relief = false;
	if( !hasTexture( m ) ) return;
	Shade sh = decodeHit( h, from, d );
	if( rd ) tfFootprint( sh.th, *rd, p );
	float3 n = sh.n;
	a.color = surfaceAlbedo( m, params.images, params.procTex, sh.th, n, &a.maps );
	a.relief = params.lampSeen.maps && ( n.x != sh.n.x || n.y != sh.n.y || n.z != sh.n.z );
	if( a.relief ) a.n = normalize( dot( sh.n, d ) <= 0.0f ? n : -n );		// (the side by the one without: path.cc ngFront)
}
#ifdef MRT_IMAGE_BODIES
// Scene::bodyOn: a point goes on from a body by a narrow lobe (surface.h passDraw). d: its way there, p; side: the surface there, g: the
//  true face's normal; b: the light T, W, k and p before it, and after it, with e and the way on, d. lam: imageTopP's. False: it ends here
struct ImageOn { float3 T, W, d;  float k, e, p; };
static __device__ __noinline__ bool imageBodyOn( int s, float3 d, float3 p, const ImageSide& side, float3 g, float time, int len, float lam, Rng& rng, ImageOn& b ){
	const GpuMaterial& m = params.materials[s];
	const GpuLampSurf& w = params.lamp.surf[s];
	const bool stack = m.kind == MAT_METAL || m.kind == MAT_LAYERED;
	const float3 albedo = toLinear( side.color ), left = stack ? f3( 1 ) : f3( 1 ) - clamp01( m.reflect ), kd = mul( albedo, left );
	SurfLook look;
	surfLook( look, m, params.shadingPhong != 0, params.lobeTables, side.maps.rough, side.maps.spec, side.maps.bumpVar );
	thinfilm::Film film;
	LwFilm lw;
	lw.f = &film;
	SurfColours col;
	const float3 fuzz = surfFuzz( m, look, albedo );
	surfColours( col, look, kd, left, toLinear( m.f0 ), fuzz, stack && surfFilm( m, p, time, film ) ? &lw : nullptr );
	Surf x;
	surfInit( x, look, surfSide( p, -d, side.n, side.bare, side.n, side.relief, false, false ), 0.0f, surfMeans( mean3( kd ), mean3( left ) * look.ks, max3( fuzz ) ), col );
	x.weighIn( surfPlain( m, look, left, toLinear( m.color ) ), surfTextured( m ) );
	Surf::Sampled o;
	Surf::Pass to;
	const float u = rng.uniform(), v = rng.uniform(), c = rng.uniform();
	if( !surfPassDraw( x, u, v, c, o, to ) ) return false;
	b.d = fromLw( o.wi );
	const float l = length( b.d );
	if( !( l > 1e-10f ) || dot( d, g ) * dot( b.d, g ) >= 0.0f ) return false;		// (through the true face)
	b.d = b.d / l;
	const float keeps = 1.0f - w.pm;
	const float3 f = stack ? fromCols( x.tint( o, col ) ) * ( o.scale * x.through( o.wi ) ) : surfF( x, b.d, col, 1.0f - m.sss ) / x.passPdf( o.wi );
	b.T = mul( b.T, f ) / keeps;
	b.W = b.W * to.W;
	b.p = fminf_( b.p, imageShare( imageTopP( lam, b.W ) ) );
	const float chance = ( 1.0f - w.pick ) * to.k / keeps, k = b.k;
	b.k = chance > 0.0f ? split::alongMirror( k, chance, imageTopK( lam, b.W ) / ( k * chance ), len, false ) : 0.0f;		// (a bounce is behind it: the camera takes one way at glass from here)
	b.e = k / ( keeps * to.q );		// (light samples are in it: what the point meets straight is its find too)
	return b.k > 0.0f && max3( b.T ) > 0.0f;
}
#endif
static __forceinline__ __device__ void imageRay( ImageHot& L, ImageAt* wait, const ImageLens& S, long long& tTrace, long long& tLights, unsigned& active ){
	ImageAt& a = L.at;
	LAMP_PIN_AT( C, L.time );
	L.going = false;
	const float3 dir = mnF( a.d ), o = a.len ? leave( mnF( a.from ), a.gn, dir, a.off ) : mnF( a.from );
	const Hit h = traceClosest( o, dir, 0.0f, INF, -1, L.time );
	tTrace = tLights = clock64();
	active = __popc( __activemask() );
	float t = h.kind == HIT_MISS ? INF : h.t, tl;
	bool front = false;
	const int hl = params.numTraced <= 0 ? -1 : nearestTracedLight( params, o, dir, 0.0f, t, tl, front );
	if( hl >= 0 ) t = tl;
	for( int k = 0; a.len && k < params.numStops; k++ ){
		const GpuLight& Lt = params.lights[k];
		if( !Lt.traced && !( params.fireOnce && Lt.forFire && !a.bounces ) && lightHitBy( Lt, o, dir, tl ) && tl < t && lightEmitsToward( Lt, o ) ) return;
	}
	tLights = clock64();
	if( params.media.on ){		// mrt-211 (a copy of the numbers: only what is called by address lies in memory)
		Rng r = L.rng;
		const bool ends = imageScatters( o, dir, t, r );
		L.rng = r;
		if( ends ) return;
	}
	if( hl >= 0 ){
		if( !front || !a.len || a.lobe ) return;		// (straight from a lobe: the camera's, and with `gloss_light_samples on` the light samples')
		const GpuLight& Lt = params.lights[hl];
		const float cone = lightSpotToward( Lt, -dir );		// mrt-211: a spot's by its cone, from where the way meets it (any other lamp: 1)
		if( !( cone > 0.0f ) ) return;
		// (straight from a body's lobe: the camera's light samples there)
		const float sampled = a.e > 0.0f && params.lightSampling ? a.e * ( a.bounces == 1 ? Lt.grid * Lt.grid : 1 ) * lightPdfToward( Lt, mnF( a.from ), dir, t ) : 0.0f;
		if( params.lampSeen.marking ){		// mrt-193: a marking point's find is its cell's mark, and no light (many lanes may write the same 1)
			if( a.body ? imageMarks( L, mul( Lt.color * ( PI / lightSolidAngle( Lt, C.eye ) * cone ), a.in ? mul( a.T, beerOver( beerTop( a.in ), t, 0.0f ) ) : a.T ), 0.0f, a.k + sampled )
					: max3( a.T ) > 0.0f ) imageMark( L.markAt, a.body );
			return;
		}
		float3 E = mul( Lt.color * ( PI / lightSolidAngle( Lt, C.eye ) * cone ), a.in ? mul( a.T, beerOver( beerTop( a.in ), t, 0.0f ) ) : a.T );
#ifdef MRT_LAMP_SPECTRAL
		E = imageLanes( L.lam, a.lane, L.ul, hl, f3( PI / lightSolidAngle( Lt, C.eye ) * cone ), beerTop( a.in ), a.in ? t : -1.0f );
#endif
		const float own = L.own * a.p;		// (mrt-203, lamp_image.h Way::p: what the point was kept by at the last surface, before Beer's law on the way here)
		const float in = imageFind( L, S, E, own, a.k + sampled );
		if( a.body ){ imageFoundB( E, own, a.k + sampled, in );  return; }
		imageCount( a.mirror ? IMAGE_BY_POINTS_M : IMAGE_BY_POINTS, mean3( E ) / own * in * 1024.0f );
		imageCount( IMAGE_POINTS_WEIGHED, mean3( E ) / ( params.lampSeen.n * a.k + own ) * in * 1024.0f );
		imageCount( a.mirror ? IMAGE_HITS_M : IMAGE_HITS );
		return;
	}
	if( h.kind == HIT_MISS ){		// mrt-202 (Scene::glassWays): out to the environment map
		if( !( params.lampSeen.skyLeast > 0.0f ) || !a.len || a.lobe ) return;
		float3 E = mul( envLe( params.env, dir ), a.T );
		const float part = a.p, ke = a.e > 0.0f ? a.k + a.e * envPdf( params.env, dir ) : a.k;
		if( params.lampSeen.marking ){
			if( imageMarks( L, E, params.lampSeen.skyLeast, ke ) ) imageMark( L.markAt, a.body );
			return;
		}
#ifdef MRT_LAMP_SPECTRAL
		E = imageLanes( L.lam, a.lane, L.ul, -1, envLe( params.env, dir ), -1, -1.0f );
#endif
		const float own = L.own * part;
		const float in = imageFind( L, S, E, own, ke );
		if( a.body ){ imageFoundB( E, own, ke, in );  return; }
		atomicAdd( params.lampSeen.counts + IMAGE_BY_POINTS_S, imageFixed( mean3( E ) / own * in ) );
		atomicAdd( params.lampSeen.counts + IMAGE_POINTS_WEIGHED_F, imageFixed( mean3( E ) / ( params.lampSeen.n * a.k + own ) * in ) );
		imageCount( IMAGE_HITS_S );
		return;
	}
	const int s = h.kind == HIT_TRIANGLE || h.kind == HIT_SPHERE ? hitSurface( h ) : -1;
	const int bits = s < 0 ? 0 : params.lamp.surf[s].bits;
	mn::D3 p, nn, g;
	mn::Shape sh;
	if( !( bits & ( LAMP_CLEAR | LAMP_IMAGE_MIRROR | LAMP_IMAGE_GLOW | ( L.bodies ? LAMP_IMAGE_BODY : 0 ) ) ) || !mneeHitD<true>( h, a.from, a.d, p, nn, g, sh ) ) return;
	// mrt-211: a glowing surface's front (tracePath's side) is a find, and the way goes on from it as from any such surface
	if( ( bits & LAMP_IMAGE_GLOW ) && a.len && !a.lobe && mn::dot( nn, a.d ) < 0.0 ){
		float3 E = mul( params.materials[s].emission, a.in ? mul( a.T, beerOver( beerTop( a.in ), t, 0.0f ) ) : a.T );
		const float ke = a.e > 0.0f ? a.k + a.e * emitPdfAt( h, params.materials[s] ) * t * t / fmaxf_( 1e-9f, (float)fabs( mn::dot( g, a.d ) ) ) : a.k;
		if( params.lampSeen.marking ){ if( imageMarks( L, E, params.lampSeen.glowLeast, ke ) ) imageMark( L.markAt, a.body ); }
		else{
#ifdef MRT_LAMP_SPECTRAL
			E = imageLanes( L.lam, a.lane, L.ul, -1, params.materials[s].emission, beerTop( a.in ), a.in ? t : -1.0f );
#endif
			const float own = L.own * a.p;
			const float in = imageFind( L, S, E, own, ke );
			if( a.body ) imageFoundB( E, own, ke, in );
			else{
				atomicAdd( params.lampSeen.counts + IMAGE_BY_POINTS_G, imageFixed( mean3( E ) / own * in ) );
				atomicAdd( params.lampSeen.counts + IMAGE_POINTS_WEIGHED_F, imageFixed( mean3( E ) / ( params.lampSeen.n * a.k + own ) * in ) );
				imageCount( IMAGE_HITS_G );
			}
		}
	}
	auto beerOf = [&]( float3 b ){ a.T = mul( a.T, b );  a.W = mul( a.W, b ); };
	auto beerLanes = [&]( int glass, float len ){
#ifdef MRT_LAMP_SPECTRAL
		for( int k = 0; k < 4; k++ ) a.lane[k] *= beerOver( glass, len, L.lam[k] ).x;
#endif
	};
	auto beerAll = [&](){ if( a.in ){ beerOf( beerOver( beerTop( a.in ), t, 0.0f ) );  beerLanes( beerTop( a.in ), t ); } };		// mrt-203: (what does not end at a glass's face from inside)
	const int most = min( (int)IMAGE_FAR, params.maxVertices - 1 );		// surfaces it goes on from: no more than the camera does (Scene::glassWays)
	// mrt-193 (Scene::glassWays): on by a sharp mirror share, one way: R and the chance of the share from the material's
	//  own colour, as the camera's bounce has them (bsdf.h init: pMirror), the reflection off the normal turned to the ray
	const bool mirrors = params.lampSeen.mirror && ( bits & LAMP_IMAGE_MIRROR ), body = L.bodies && ( bits & LAMP_IMAGE_BODY );
	if( mirrors || body ){
		if( a.len >= most || a.bounces >= min( params.maxBounces, (int)IMAGE_LOBES ) ) return;
		const bool front = mn::dot( nn, a.d ) <= 0.0;
		if( !front ) nn = nn * -1.0;
		const GpuMaterial& m = params.materials[s];
		RayDiffG* const rd = imageDiffs();
		ImageSide side;
		side.color = m.color;  side.relief = false;
		if( body || ( params.lampSeen.maps && hasTexture( m ) ) ){
			imageSide( h, m, o, dir, mnF( p ), normalize( mnF( nn ) ), rd, side );
			if( side.relief ) nn = mnD( side.n );
		}
		const float3 R = clamp01( m.reflect );
		const float aR = mean3( R ), aD = mean3( mul( toLinear( side.color ), f3( 1 ) - R ) );		// (without a narrow lobe the camera's own chance, by the colour it finds there)
		beerAll();
		float pick = aR <= 0.0f ? 0.0f : aD <= 0.0f ? 1.0f : clampf( aR / ( aR + aD ), 0.05f, 0.95f ), pm = 1.0f;
#ifdef MRT_IMAGE_BODIES
		if( body ){		// by a narrow lobe of its body, or by the mirror share if it has one: lampPointPick
			pick = params.lamp.surf[s].pick;  pm = params.lamp.surf[s].pm;
			if( pm <= 0.0f || L.rng.uniform() >= pm ){
				Rng r = L.rng;		// (a copy of the numbers, as above)
				ImageOn b;
				b.T = a.T;  b.W = a.W;  b.k = a.k;  b.p = a.p;
				const bool on = imageBodyOn( s, dir, mnF( p ), side, mnF( g ), L.time, a.len, a.coloured ? L.lambda : 0.0f, r, b );
				L.rng = r;
				if( !on || !( L.rng.uniform() < b.p / a.p ) ) return;
				a.from = p;  a.d = mnD( b.d );  a.gn = mnF( g );  a.off = onFace( h, mnF( p ), a.gn ).off;  a.T = b.T;  a.W = b.W;  a.k = b.k;  a.p = b.p;  a.e = b.e;
				a.len++;  a.bounces++;  a.mirror = a.body = true;  a.lobe = false;
				if( rd ) rd->valid = 0;		// (none after a lobe, the camera's neither)
				L.going = true;
				return;
			}
		}
#endif
		mn::D3 wi = a.d - nn * ( 2.0 * mn::dot( a.d, nn ) );
		float left = 1.0f;		// of the light, by the masking of a narrow rough one (lamp_image.cc lobeOn)
		const bool lobe = m.gloss > 0.0f;
		if( lobe ){
			SurfMirror x;
			float3 to;
			const float alpha = ggx::glossAlpha( m.gloss );
			if( !surf::looksPast( alpha ) ) return;		// (asked in floats, as the camera's bounce and the lamp paths do: at .1 the host's doubles may say otherwise)
			glossInit( x, m, normalize( mnF( nn ) ), normalize( mnF( a.d * -1.0 ) ), alpha );
			const float u = L.rng.uniform(), v = L.rng.uniform();
			left = glossSample( x, u, v, to );
			if( !( left > 0.0f ) ) return;
			wi = mnD( to );
		}
		// (what the terminator leaves under relief: of the light, and not of what the weights read: path.cc surf.through)
		const float soft = side.relief ? surf::terminator( toLw( side.bare ), toLw( side.n ), surf::cosBend( toLw( side.bare ), toLw( side.n ) ), toLw( normalize( mnF( wi ) ) ) ) : 1.0f;
		const float3 T = mul( a.T, R ) * ( left * soft / pm ), W = mul( a.W, R ) * left;
#ifdef MRT_LAMP_SPECTRAL
		for( int k = 0; k < 4; k++ ) a.lane[k] *= specReflectance( params.spectral, R, L.lam[k] ) * ( left * soft / pm );
#endif
		const float p2 = imageShare( imageLitP( L, W ) );
		// (the camera's throughput after the share, T R / ( k pick ), is what its end rule reads; split: it has met glass)
		const float k = split::alongMirror( a.k, pick / pm, imageLitK( L, W ) * pm / ( a.k * pick ), a.len, a.glass && !a.bounces && !lobe );
		const double l = mn::len( wi );
		if( !( L.rng.uniform() < p2 / a.p ) || !( k > 0.0f ) || !( l > 1e-10 ) || !( mn::dot( wi, nn ) > 0.0 ) || !( soft > 0.0f ) ) return;
		if( !( mn::dot( a.d, g ) * mn::dot( wi, g ) < 0.0 ) ) return;		// mrt-202 (lamp_image.cc): and by the true face
		if( rd ){ if( lobe ) rd->valid = 0;  else imageDiffOn( *rd, h, o, dir, mnF( p ), normalize( mnF( nn ) ), front, 0.0f, *rd ); }
		a.from = p;  a.d = wi * ( 1.0 / l );  a.gn = mnF( g );  a.off = onFace( h, mnF( p ), a.gn ).off;  a.T = T;  a.W = W;  a.k = k;  a.p = p2;  a.e = 0.0f;  a.len++;  a.mirror = true;  a.lobe = lobe;  a.bounces += lobe;
		L.going = true;
		return;
	}
	if( !( bits & LAMP_CLEAR ) || a.len >= most ) return;
	const GpuMaterial& m = params.materials[s];
	// mrt-193: the side by the true face, the way by the normal turned to the ray (lamp::glassWay; lamp_image.cc)
	const bool entering = mn::dot( a.d, g ) < 0.0, blended = mn::blendedOver( nn, g );
	const bool facing = mn::dot( a.d, nn ) < 0.0;
	if( !facing ) nn = nn * -1.0;
	if( !entering ){
		beerOf( beer( m.glass.ext, (float)mn::len( p - a.from ) ) );
		beerLanes( s, (float)mn::len( p - a.from ) );
	}
	else beerAll();
	if( m.glass.abbe > 0.0f ){
#ifdef MRT_LAMP_SPECTRAL
		if( !a.coloured ) for( int k = 0; k < 4; k++ ) a.lane[k] = k ? 0.0f : 4.0f * a.lane[0];		// mrt-202: with the first alone (L.lambda), as Scene::glassWays
#endif
		a.coloured = true;
	}
	const double ior = m.glass.abbe > 0.0f ? cauchyIOR( m.glass.ior, m.glass.abbe, L.lambda ) : m.glass.ior, eta = entering ? 1.0 / ior : ior;
	const double ci = fmin( 1.0, -mn::dot( a.d, nn ) ), s2 = eta * eta * fmax( 0.0, 1.0 - ci * ci );
	double F = 1.0, ct = 0.0;
	if( s2 < 1.0 ){
		ct = sqrt( 1.0 - s2 );
		const double rs = ( eta * ci - ct ) / ( eta * ci + ct ), rp = ( ci - eta * ct ) / ( ci + eta * ct );
		F = 0.5 * ( rs * rs + rp * rp );
	}
	const float w = imageLitK( L, a.W ) / a.k, u = L.rng.uniform();
	const ImageAt was = a;
	const float off = onFace( h, mnF( p ), mnF( g ) ).off;
	RayDiffG* const rd = imageDiffs();
	for( int q = 1; q >= 0; q-- ){		// 0: the weaker way, followed now; 1: the other, which waits
		const bool reflected = ( q == 0 ) == ( F <= 0.5 );
		const float share = (float)( reflected ? F : 1.0 - F );
		const float3 T = was.T * share, W = was.W * share;
		const float p2 = imageShare( imageLitP( L, W ) );
		if( !( q ? 1.0f - u < p2 / was.p : u < p2 / was.p ) ) continue;
		const mn::D3 wi = reflected ? was.d + nn * ( 2.0 * ci ) : was.d * eta + nn * ( eta * ci - ct );
		const double l = mn::len( wi );
		const float k = was.bounces ? split::alongOne( was.k, share, w, was.len ) : split::along( was.k, share, w, was.len );		// (after a bounce the camera takes one way)
		if( !( l > 1e-10 ) || !( k > 0.0f ) || ( q && L.waiting >= IMAGE_WAITING ) ) continue;
		if( blended && !lamp::glassWay( reflected, mn::dot( was.d, g ), mn::dot( wi, g ) ) ) continue;
		ImageAt to;
		to.from = p;  to.d = wi * ( 1.0 / l );  to.gn = mnF( g );  to.off = off;  to.T = T;  to.W = W;  to.k = k;  to.p = p2;  to.e = 0.0f;  to.len = was.len + 1;
		to.glass = true;  to.mirror = was.mirror;  to.coloured = was.coloured;  to.lobe = false;  to.body = was.body;  to.bounces = was.bounces;  to.in = reflected ? was.in : beerThrough( was.in, s, entering );
		if( rd ) imageDiffOn( *rd, h, o, dir, mnF( p ), normalize( mnF( nn ) ), facing, reflected ? 0.0f : (float)eta, rd[q ? 1 + L.waiting : 0] );		// (the one that waits is first)
#ifdef MRT_LAMP_SPECTRAL
		for( int j = 0; j < 4; j++ ) to.lane[j] = was.lane[j] * share;
#endif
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
	unsigned long long* clk = G.clocks ? G.clocks + (size_t)( ( (char*)lane - G.lanes ) / IMAGE_LANE_SIZE ) * IMAGE_CLOCKS : nullptr;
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
			int count = G.open[pixel] == 2 ? G.markEachB : G.markEach, cell = 0;
			L.point = r * G.jobPoints;
			L.own = 0.0f;  L.markAt = 0;  L.bodies = G.bodies != 0;
			if( !G.marking ){
				cell = r / G.parts;
				const size_t at = (size_t)( pixel % C.w * G.cells + cell % G.cells ) + (size_t)( pixel / C.w * G.cells + cell / G.cells ) * ( (size_t)C.w * G.cells );
				count = imageInCell( G.open[pixel], G.marks[at] );
				L.bodies = G.bodies && G.marks[at];		// (without a mark such ways are not shared)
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
		if( !L.going && L.waiting ){
			L.at = lane->wait[--L.waiting];  L.going = true;
			if( RayDiffG* rd = imageDiffs() ) rd[0] = rd[1 + L.waiting];
		}
		if( !L.going ){
			if( L.pointRays ) pointEnds();
			if( L.point >= L.end ){ if( G.jobRays ) G.jobRays[j] = L.jobRays;  L.job = 0;  continue; }
			const int pixel = G.pixels[j / G.jobsEach], px = pixel % C.w, py = pixel / C.w;
			double u, v;
			if( G.marking ){		// mrt-193: over its pixel
				u = L.u0 + L.point * 0.7548776662466927;  v = L.v0 + L.point * 0.5698402909980532;		// the R2 sequence
				u -= floor( u );  v -= floor( v );
				L.markAt = (unsigned)( px * G.cells + (int)( u * G.cells ) ) + (unsigned)( py * G.cells + (int)( v * G.cells ) ) * (unsigned)( C.w * G.cells );
				u += px;  v += py;
			}
			else imageFilm( j, L.point, L.u0, L.v0, u, v );
			imagePointSeed( L.rng, G.marking ? 2 : 1, pixel, G.marking ? 0 : j % G.jobsEach / G.parts, L.point );
			L.point++;
			L.time = L.rng.uniform();
			L.lambda = 0.0f;
#ifdef MRT_LAMP_SPECTRAL
			const bool waves = true;		// mrt-202: every point has its four
#else
			const bool waves = G.disperses;
#endif
			if( waves ){		// mrt-203 (Scene::lampImagePixel): its wavelength, evenly over the points of its cell (the golden ratio's sequence); marking: any
				double l = L.rng.uniformD();
				if( !G.marking ){		// (the cell's shift again: its third number)
					Rng shift;
					imagePointSeed( shift, 1, pixel, j % G.jobsEach / G.parts, IMAGE_SHIFT );
					shift.uniformD();  shift.uniformD();
					l = shift.uniformD() + ( L.point - 1 ) * 0.6180339887498949;
					l -= floor( l );
				}
				float3 unused;
#ifdef MRT_LAMP_SPECTRAL
				L.ul = fminf_( (float)l, 1.0f - 1e-6f );
				for( int k = 0; k < 4; k++ ) L.lam[k] = cameraWavelength( params.spectral, params.lambdaW, params.lambdaCdf, optics::heroU( L.ul, k ), unused );
				L.lambda = L.lam[0];
#else
				L.lambda = sampleWavelength( params.lambdaW, params.lambdaCdf, (float)l, unused );
#endif
			}
#ifdef MRT_MESH_KEYS
			LAMP_PIN_AT( C, L.time );		// mrt-209: the camera at this point's time
#endif
			ImageAt& a = L.at;
			if( G.lens ){		// mrt-212 (a copy of the numbers: imageRay)
				Rng r = L.rng;
				const bool passes = imageCamRay( fmin( u, px + 1 - 1e-9 ), fmin( v, py + 1 - 1e-9 ), L.time, r, lane->lens );		// (lampimage::EDGE)
				L.rng = r;
				if( !passes ){ rays++;  continue; }
			}
			a.from = mnD( G.lens ? lane->lens.o : C.eye );
			a.d = mnD( C.U ) * ( C.llu + u * C.ru ) + mnD( C.Vv ) * ( C.llv + v * C.rv ) + mnD( C.W ) * (double)C.wr;
			if( G.lens ) a.d = mnD( lane->lens.d );
			a.d = a.d * ( 1.0 / mn::len( a.d ) );
			if( RayDiffG* rd = imageDiffs() ) imageFilmDiff( mnF( a.from ), mnF( a.d ), u, v, L.time, *rd );
			a.gn = f3( 0 );  a.off = 0.0f;  a.T = a.W = f3( 1 );  a.k = a.p = 1.0f;  a.e = 0.0f;  a.in = glassAround( mnF( a.from ), L.time );  a.len = 0;  a.glass = a.mirror = a.coloured = a.lobe = a.body = false;  a.bounces = 0;
#ifdef MRT_LAMP_SPECTRAL
			for( int k = 0; k < 4; k++ ) a.lane[k] = 1.0f;
#endif
		}
		long long tTrace = 0, tLights = 0;
		unsigned active = 0;
		const long long c0 = clk ? clock64() : 0;
		imageRay( L, lane->wait, lane->lens, tTrace, tLights, active );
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
static __forceinline__ __device__ ImageLane* imageLaneAt(){ return (ImageLane*)( params.lampSeen.lanes + (size_t)optixGetLaunchIndex().x * IMAGE_LANE_SIZE ); }
// mrt-199: the points' launches by a ray generation program of their own. OptiX 9.1 guide, 15.2: continuation callables
//  "need to be executed by the scheduler to support recursive rays with optixTrace. This support of recursion may result in
//  additional overhead"; a ray generation program traces with no callable between
extern "C" __global__ void __raygen__images(){
	imageRun( imageLaneAt() );
}
