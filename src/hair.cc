// *************************************************************************
//    file: hair.cc
// purpose: begin_hair: strand generation and the Embree curve scene (hair.h)
// *************************************************************************

#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include "hair.h"
#include "surfaces.h"
#include "functions.h"

#ifdef MRAY_HAVE_EMBREE
#include <embree4/rtcore.h>
#endif

using namespace std;

namespace {
	thread_local const surface_t* skipSurf = NULL;
	thread_local int skipPrim = -1;
}
void hairSkip::set( const surface_t* s, int prim ){ skipSurf = s;  skipPrim = prim; }

#ifdef MRAY_HAVE_EMBREE
namespace {
RTCDevice hairDevice( void ){
	static RTCDevice dev = rtcNewDevice( NULL );	// one for every hair block; lives to exit
	return dev;
}
struct HairCtx{
	RTCRayQueryContext base;	// must be first
	const int* segStrand;
	int skip;					// prim to skip around (-1: none)
};
}
#endif

struct hairSurface::Impl{
	vector<float> cp;			// control points x y z r (B-spline, with the phantom ends)
	vector<unsigned> segFirst;	// per segment: its first control point
	vector<int> segStrand;		// per segment: its strand
	vector<int> strandFirstSeg;	// per strand: its first segment (and one past the end)
#ifdef MRAY_HAVE_EMBREE
	RTCScene scene = NULL;
#endif
};

#ifdef MRAY_HAVE_EMBREE
// a ray leaving a strand ignores the segment it left and that segment's neighbours
static void hairFilter( const RTCFilterFunctionNArguments* args ){
	const HairCtx* c = (const HairCtx*)args->context;
	if( c->skip < 0 ) return;
	for( unsigned i = 0; i < args->N; i++ ){
		if( args->valid[i] != -1 ) continue;
		const int prim = (int)RTCHitN_primID( args->hit, args->N, i );
		if( abs( prim - c->skip ) <= 1 && c->segStrand[prim] == c->segStrand[c->skip] )
			args->valid[i] = 0;
	}
}
#endif

const vector<float>* hairSurface::curvePoints( void ) const { return impl ? &impl->cp : NULL; }
const vector<unsigned>* hairSurface::curveSegments( void ) const { return impl ? &impl->segFirst : NULL; }
const vector<int>* hairSurface::curveSegmentStrands( void ) const { return impl ? &impl->segStrand : NULL; }

hairSurface::hairSurface(){
	changesWithTime = false;
	timeTransform = gmMatrix4::identity();
	for( int a = 0; a < 3; a++ ){ lo[a] = 0;  hi[a] = 0; }
}

hairSurface::~hairSurface(){
#ifdef MRAY_HAVE_EMBREE
	if( impl && impl->scene ) rtcReleaseScene( impl->scene );
#endif
	delete impl;
}

namespace {
// where strands grow from
struct StrandRoots{
	enum Kind { NONE, SPHERE, RECT, TRIS } kind = NONE;
	gmVector3 c; double r = 0;					// sphere
	gmVector3 p, e, f;							// rect
	vector<gmVector3> tri;						// triangles: 3 points each
	vector<double> cdf;							// by area

	void sample( double u, double v, double w, gmVector3& at, gmVector3& n ) const {
		if( kind == SPHERE ){
			const double z = 1 - 2 * u, s = sqrt( max( 0.0, 1 - z * z ) ), ph = 2 * M_PI * v;
			n = gmVector3( s * cos( ph ), s * sin( ph ), z );
			at = c + n * r;
		}
		else if( kind == RECT ){
			at = p + e * u + f * v;
			n = cross( e, f );
			n.normalize();
		}
		else{
			size_t k = lower_bound( cdf.begin(), cdf.end(), w * cdf.back() ) - cdf.begin();
			if( k >= cdf.size() ) k = cdf.size() - 1;
			const gmVector3 &a = tri[3*k], &b = tri[3*k+1], &cc = tri[3*k+2];
			if( u + v > 1 ){ u = 1 - u;  v = 1 - v; }
			at = a + ( b - a ) * u + ( cc - a ) * v;
			n = cross( b - a, cc - a );
			n.normalize();
		}
	}
};
}

void hairSurface::read( istream& ins, surface_t* previous ){
	string cmd;
	bool seenEnd = false;
	mat = material();
	StrandRoots em;
	int count = 1000, segments = 8, seed = 1, clumpSize = 30;
	double length = 0.2, jitter = 0.2, rootW = 0.004, tipW = 0.0005, spread = 0.1,
		   curl = 0, curlTurns = 2, clump = 0, gravity = 0;
	bool hasDir = false;
	gmVector3 dir;
	while( !ins.eof() && !seenEnd ){
		ins >> cmd;
		if( cmd == "#" ) ins.ignore( numeric_limits<int>::max(), '\n' );
		else if( cmd == end_tag() ) seenEnd = true;
		else if( cmd == "on_sphere" ){ em.kind = StrandRoots::SPHERE;  ins >> em.c >> em.r; }
		else if( cmd == "on_rect" ){ em.kind = StrandRoots::RECT;  ins >> em.p >> em.e >> em.f; }
		else if( cmd == "on_previous" ){
			if( sphere* s = dynamic_cast<sphere*>( previous ) ){
				em.kind = StrandRoots::SPHERE;  em.c = s->getCenter();  em.r = s->getRadius();
			}
			else if( polygon* poly = dynamic_cast<polygon*>( previous ) ){
				em.kind = StrandRoots::TRIS;
				double sum = 0;
				for( int fi = 0; fi < poly->getNumFaces(); fi++ ){
					plane* face = poly->getFacePtr( fi );
					vector<gmVector3> v;
					for( gmVector4* vp : *face->getVertices() ) v.push_back( FourToThree( vp ) );
					const gmVector3 fn = face->getNormal();
					for( size_t k = 1; k + 1 < v.size(); k++ ){
						gmVector3 a = v[0], b = v[k], c = v[k+1];
						gmVector3 n = cross( b - a, c - a );
						if( dot( n, fn ) < 0 ) swap( b, c );		// wind it so the normal is the face's
						const double area = 0.5 * n.length();
						if( !( area > 0 ) ) continue;
						em.tri.push_back( a );  em.tri.push_back( b );  em.tri.push_back( c );
						sum += area;
						em.cdf.push_back( sum );
					}
				}
				if( em.cdf.empty() ) em.kind = StrandRoots::NONE;
			}
			else
				cerr << "begin_hair: on_previous needs a sphere, poly or mesh listed just before it" << endl;
		}
		else if( cmd == "count" ) ins >> count;
		else if( cmd == "length" ) ins >> length;
		else if( cmd == "length_jitter" ) ins >> jitter;
		else if( cmd == "root_width" ) ins >> rootW;
		else if( cmd == "tip_width" ) ins >> tipW;
		else if( cmd == "direction" ){ ins >> dir;  hasDir = dir.length() > 0;  if( hasDir ) dir.normalize(); }
		else if( cmd == "spread" ) ins >> spread;
		else if( cmd == "curl" ) ins >> curl;
		else if( cmd == "curl_turns" ) ins >> curlTurns;
		else if( cmd == "clump" ) ins >> clump;
		else if( cmd == "clump_size" ) ins >> clumpSize;
		else if( cmd == "gravity" ) ins >> gravity;
		else if( cmd == "segments" ) ins >> segments;
		else if( cmd == "seed" ) ins >> seed;
		else if( cmd == "begin_material" ){
			material m;
			m.read( ins );
			mat = m;
		}
		else{
			cerr << "begin_hair: unknown command '" << cmd << "'" << endl;
			ins.ignore( numeric_limits<int>::max(), '\n' );
		}
		if( ins.fail() && !ins.eof() ){
			cerr << "begin_hair: bad number after '" << cmd << "'" << endl;
			ins.clear();
		}
	}
	mat.getHair()->on = true;

#ifndef MRAY_HAVE_EMBREE
	cerr << "begin_hair: built without Embree; hair needs it (install embree-devel and rebuild). Skipped." << endl;
	return;
#else
	if( em.kind == StrandRoots::NONE || count <= 0 ){
		cerr << "begin_hair: no on_sphere / on_rect / on_previous, or count 0; no strands" << endl;
		return;
	}
	const auto tStart = chrono::steady_clock::now();
	segments = max( 2, min( 64, segments ) );
	clump = max( 0.0, min( 1.0, clump ) );
	mt19937_64 rng( seed );
	uniform_real_distribution<double> U( 0.0, 1.0 );
	const gmVector3 down( 0, -1, 0 );

	// one strand's centre line (no clumping), from its own random numbers
	auto strandPath = [&]( vector<gmVector3>& pts ){
		gmVector3 root, n;
		em.sample( U(rng), U(rng), U(rng), root, n );
		gmVector3 d = hasDir ? dir : n;
		if( spread > 0 ){
			gmVector3 j;
			do j = gmVector3( 2*U(rng)-1, 2*U(rng)-1, 2*U(rng)-1 ); while( j.length() > 1 );
			d = d + j * spread;
			if( d.length() < 1e-9 ) d = n;
			d.normalize();
		}
		const double L = length * max( 0.05, 1.0 + jitter * ( 2 * U(rng) - 1 ) );
		gmVector3 a, b;
		{	// a frame around the start direction, for the curl
			gmVector3 t = fabs( d[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 );
			a = cross( d, t );  a.normalize();
			b = cross( d, a );
		}
		const double phase = 2 * M_PI * U(rng);
		pts.resize( segments );
		gmVector3 x = root, dd = d;
		const double h = L / ( segments - 1 );
		for( int k = 0; k < segments; k++ ){
			if( k > 0 ){
				dd = dd + down * ( gravity / ( segments - 1 ) );
				dd.normalize();
				x = x + dd * h;
			}
			const double s = (double)k / ( segments - 1 );
			gmVector3 q = x;
			if( curl > 0 ){
				const double ang = 2 * M_PI * curlTurns * s + phase, ramp = min( 1.0, 4 * s );
				q = q + ( a * cos( ang ) + b * sin( ang ) ) * ( curl * ramp );
			}
			pts[k] = q;
		}
	};

	// clump guides: their own strands; each strand's tip is pulled toward the nearest
	vector< vector<gmVector3> > guides;
	if( clump > 0 ){
		const int ng = max( 1, count / max( 1, clumpSize ) );
		guides.resize( ng );
		for( auto& g : guides ) strandPath( g );
	}

	impl = new Impl;
	vector<gmVector3> pts;
	for( int a = 0; a < 3; a++ ){ lo[a] = numeric_limits<double>::infinity();  hi[a] = -lo[a]; }
	auto addCP = [&]( const gmVector3& q, double r ){
		impl->cp.push_back( (float)q[0] );  impl->cp.push_back( (float)q[1] );
		impl->cp.push_back( (float)q[2] );  impl->cp.push_back( (float)r );
		for( int a = 0; a < 3; a++ ){
			lo[a] = min( lo[a], q[a] - r );  hi[a] = max( hi[a], q[a] + r );
		}
	};
	const double rootR = 0.5 * rootW, tipR = max( 0.5 * tipW, 0.02 * rootR );
	for( int i = 0; i < count; i++ ){
		strandPath( pts );
		if( !guides.empty() ){
			size_t best = 0;
			double bd = numeric_limits<double>::infinity();
			for( size_t g = 0; g < guides.size(); g++ ){
				const double dd = ( guides[g][0] - pts[0] ).lengthSquared();
				if( dd < bd ){ bd = dd;  best = g; }
			}
			const vector<gmVector3>& G = guides[best];
			for( int k = 1; k < segments; k++ ){
				const double s = (double)k / ( segments - 1 );
				// the tip goes toward the guide's, the root stays put
				pts[k] = pts[k] + ( ( G[k] - G[0] ) - ( pts[k] - pts[0] ) + ( G[0] - pts[0] ) * s ) * ( clump * s );
			}
		}
		// B-spline control points: the ends mirrored, so the curve starts at
		//  the root and ends at the tip
		const unsigned first = impl->cp.size() / 4;
		auto radius = [&]( double s ){ return rootR + ( tipR - rootR ) * s; };
		addCP( pts[0] * 2.0 - pts[1], rootR );
		for( int k = 0; k < segments; k++ )
			addCP( pts[k], radius( (double)k / ( segments - 1 ) ) );
		addCP( pts[segments-1] * 2.0 - pts[segments-2], tipR );
		impl->strandFirstSeg.push_back( impl->segFirst.size() );
		for( int k = 0; k + 3 < segments + 2; k++ ){
			impl->segFirst.push_back( first + k );
			impl->segStrand.push_back( i );
		}
	}
	impl->strandFirstSeg.push_back( impl->segFirst.size() );
	nStrands = count;

	RTCDevice dev = hairDevice();
	impl->scene = rtcNewScene( dev );
	rtcSetSceneBuildQuality( impl->scene, RTC_BUILD_QUALITY_HIGH );
	RTCGeometry g = rtcNewGeometry( dev, RTC_GEOMETRY_TYPE_ROUND_BSPLINE_CURVE );
	float* vb = (float*)rtcSetNewGeometryBuffer( g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4,
			4 * sizeof(float), impl->cp.size() / 4 );
	copy( impl->cp.begin(), impl->cp.end(), vb );
	unsigned* ib = (unsigned*)rtcSetNewGeometryBuffer( g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
			sizeof(unsigned), impl->segFirst.size() );
	copy( impl->segFirst.begin(), impl->segFirst.end(), ib );
	rtcSetGeometryIntersectFilterFunction( g, hairFilter );
	rtcCommitGeometry( g );
	rtcAttachGeometry( impl->scene, g );
	rtcReleaseGeometry( g );
	rtcCommitScene( impl->scene );
	const double secs = chrono::duration<double>( chrono::steady_clock::now() - tStart ).count();
	cerr << "hair: " << count << " strands, " << impl->segFirst.size() << " curve segments in "
		<< secs << " s" << endl;
#endif
}

surface_t* hairSurface::intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time ){
#ifdef MRAY_HAVE_EMBREE
	if( !impl || !impl->scene ) return NULL;
	HairCtx ctx;
	rtcInitRayQueryContext( &ctx.base );
	ctx.segStrand = impl->segStrand.data();
	ctx.skip = skipSurf == this ? skipPrim : -1;

	const gmVector3 o = ray.get_origin(), d = ray.get_dir_norm();
	RTCRayHit rh;
	rh.ray.org_x = o[0];  rh.ray.org_y = o[1];  rh.ray.org_z = o[2];
	rh.ray.dir_x = d[0];  rh.ray.dir_y = d[1];  rh.ray.dir_z = d[2];
	rh.ray.tnear = (float)t0;
	rh.ray.tfar = (float)min( t1, 1e30 );
	rh.ray.time = 0;
	rh.ray.mask = 0xFFFFFFFF;
	rh.ray.id = 0;
	rh.ray.flags = 0;
	rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
	rh.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
	RTCIntersectArguments args;
	rtcInitIntersectArguments( &args );
	args.context = &ctx.base;
	rtcIntersect1( impl->scene, &rh, &args );
	if( rh.hit.geomID == RTC_INVALID_GEOMETRY_ID ) return NULL;
	const double t = rh.ray.tfar;
	if( !( t >= t0 && t <= t1 ) ) return NULL;

	const unsigned prim = rh.hit.primID;
	const double u = rh.hit.u;
	// the tangent: the B-spline's derivative at u (double, from the float points)
	const float* P = &impl->cp[ 4 * impl->segFirst[prim] ];
	const double w0 = -3 * ( 1 - u ) * ( 1 - u ), w1 = 9 * u * u - 12 * u,
				 w2 = -9 * u * u + 6 * u + 3, w3 = 3 * u * u;
	gmVector3 T;
	for( int a = 0; a < 3; a++ )
		T[a] = ( w0 * P[a] + w1 * P[4+a] + w2 * P[8+a] + w3 * P[12+a] ) / 6.0;
	gmVector3 n( rh.hit.Ng_x, rh.hit.Ng_y, rh.hit.Ng_z );
	if( n.length() <= 0 ) n = -d;
	n.normalize();

	const int strand = impl->segStrand[prim];
	const int s0 = impl->strandFirstSeg[strand], ns = impl->strandFirstSeg[strand+1] - s0;
	hit.setT( t );
	hit.setNormal( n );
	hit.setHitFaceIndex( (int)prim );
	hit.clearUV();
	hit.setUV( ( ( (int)prim - s0 ) + u ) / max( 1, ns ), 0.0 );
	hit.setTangent( T, 1.0 );
	ray.set_p( t );
	return this;
#else
	return NULL;
#endif
}
