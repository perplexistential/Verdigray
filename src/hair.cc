// *************************************************************************
//    file: hair.cc
// purpose: begin_hair: strand generation and the Embree curve scene (hair.h)
// *************************************************************************

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include "hair.h"
#include "gpu/shared/strand.h"
#include "surfaces.h"
#include "functions.h"
#include "clock_log.h"
#include "file_stamp.h"
#include "gpu/shared/hair_far.h"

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
	const int* strandFirstSeg;
};
}
#endif

struct hairSurface::Impl{
	vector<float> cp;			// control points x y z r (B-spline, with the phantom ends)
	vector< vector<float> > cpKey;	// shutter keys 1 .. K-1 (empty: the strands do not move)
	vector<float> col;			// r g b per control point (`curves` with colours; else empty)
	vector<double> keyLo, keyHi;	// 3 per key (moving strands)
	// the 4 control points of segment prim (16 floats) where they are at time
	void pointsAt( unsigned prim, double time, float* P ) const {
		const size_t at = 4 * (size_t)segFirst[prim];
		if( cpKey.empty() || !( time > 0.0 ) ){ memcpy( P, &cp[at], 16 * sizeof(float) );  return; }
		const int K = (int)cpKey.size() + 1;
		const double x = min( 1.0, time ) * ( K - 1 );
		const int i = min( K - 2, (int)x );
		const float f = (float)( x - i );
		const float* A = i == 0 ? &cp[at] : &cpKey[i-1][at];
		const float* B = &cpKey[i][at];
		for( int a = 0; a < 16; a++ ) P[a] = A[a] + ( B[a] - A[a] ) * f;
	}
	vector<unsigned> segFirst;	// per segment: its first control point
	vector<int> segStrand;		// per segment: its strand
	vector<int> strandFirstSeg;	// per strand: its first segment (and one past the end)
	double farFrom = 0.0;		// a ray that comes from farther off starts at their box (gpu/shared/hair_far.h)
#ifdef MRAY_HAVE_EMBREE
	RTCScene scene = NULL;
#endif
};

#ifdef MRAY_HAVE_EMBREE
// the segment whose end the disc is: two a strand, root and tip
enum { SIDES, ENDS };		// (the scene's geometries)
static int endSegment( const int* strandFirstSeg, int disc ){ return disc & 1 ? strandFirstSeg[disc/2+1] - 1 : strandFirstSeg[disc/2]; }
// a ray leaving a strand ignores the segment it left and that segment's neighbours
static void hairFilter( const RTCFilterFunctionNArguments* args ){
	const HairCtx* c = (const HairCtx*)args->context;
	if( c->skip < 0 ) return;
	for( unsigned i = 0; i < args->N; i++ ){
		if( args->valid[i] != -1 ) continue;
		int prim = (int)RTCHitN_primID( args->hit, args->N, i );
		if( RTCHitN_geomID( args->hit, args->N, i ) == ENDS ) prim = endSegment( c->strandFirstSeg, prim );
		if( abs( prim - c->skip ) <= 1 && c->segStrand[prim] == c->segStrand[c->skip] )
			args->valid[i] = 0;
	}
}
#endif

const vector<float>* hairSurface::curvePoints( void ) const { return impl ? &impl->cp : NULL; }
const vector<float>* hairSurface::curvePoints( int k ) const {
	if( !impl ) return NULL;
	if( k <= 0 ) return &impl->cp;
	return k - 1 < (int)impl->cpKey.size() ? &impl->cpKey[k-1] : NULL;
}
const vector<float>* hairSurface::curveColors( void ) const { return impl ? &impl->col : NULL; }
void hairSurface::keyBounds( int k, double* klo, double* khi ) const {
	const bool has = impl && 3 * (size_t)k + 2 < impl->keyLo.size();
	for( int a = 0; a < 3; a++ ){
		klo[a] = has ? impl->keyLo[3*k+a] : lo[a];
		khi[a] = has ? impl->keyHi[3*k+a] : hi[a];
	}
}
hairbsdf::At hairSurface::at( hit_t& hit, const gmVector3& wo ){
	hair_params hp = *getMaterial()->getHair();
	gmVector3 c;
	if( colorAt( hit, c ) ){ hp.color = c;  hp.hasColor = true; }
	gmVector3 n = hit.getNormal();
	n.normalize();
	return hairbsdf::At( hit.getTangent(), n, wo, hp );
}
// the tube's normal at a place e out from the middle line on an end's disc; on the line itself: other (as the card's hitGeometry)
static mrt::lw::V3<double> tubeNormal( mrt::lw::V3<double> e, mrt::lw::V3<double> T, mrt::lw::V3<double> other ){
	e = e - T * ( mrt::lw::dotv( e, T ) / max( 1e-300, mrt::lw::dotv( T, T ) ) );
	return mrt::lw::dotv( e, e ) > 0.0 ? mrt::lw::normalizev( e ) : other;
}
gmVector3 hairSurface::face( hit_t& hit ){
	gmVector3 n = hit.getV() > 0.5 ? hit.getU() > 0.5 ? hit.getTangent() : -hit.getTangent() : hit.getNormal();
	n.normalize();
	return n;
}
bool hairSurface::leaves( hit_t& hit, const gmVector3& p, const gmVector3& d, double time, hit_t& out ) const {
	if( !impl ) return false;
	const int prim = hit.getHitFaceIndex(), strand = impl->segStrand[prim];
	const int s0 = impl->strandFirstSeg[strand], ns = impl->strandFirstSeg[strand+1] - s0;
	double u = max( 0.0, min( 1.0, hit.getU() * max( 1, ns ) - ( prim - s0 ) ) ), t;
	int k;
	const gmVector3 n0 = hit.getNormal(), f0 = face( hit );
	mrt::lw::V3<double> n = mrt::lw::v3( f0[0], f0[1], f0[2] );
	int tip = hit.getV() > 0.5 ? hit.getU() > 0.5 ? 1 : -1 : 0;
	// (about the crossing: the middle line at u, out by the radius, against the taper's part of the normal)
	float P[16];
	double x[3] = { 0, 0, 0 };
	{
		impl->pointsAt( prim, time, P );
		const double v = 1 - u, w[4] = { v*v*v / 6, ( 3*u*u*u - 6*u*u + 4 ) / 6, ( -3*u*u*u + 3*u*u + 3*u + 1 ) / 6, u*u*u / 6 };
		const gmVector3 T = hit.getTangent();
		gmVector3 a = n0 - T * ( dot( n0, T ) / max( 1e-300, dot( T, T ) ) );
		a.normalize();
		double r = 0;
		for( int i = 0; i < 4; i++ ) r += w[i] * P[4*i+3];
		for( int c = 0; c < 3; c++ ){ for( int i = 0; i < 4; i++ ) x[c] += w[i] * P[4*i+c];  x[c] = tip ? p[c] : x[c] + a[c] * r; }
	}
	auto piece = [&]( int step, mrt::strand::Piece<double>& Q ){
		if( prim + step < s0 || prim + step >= s0 + ns ) return false;
		impl->pointsAt( prim + step, time, P );
		for( int i = 0; i < 4; i++ ){ Q.c[i] = mrt::lw::v3( P[4*i] - x[0], P[4*i+1] - x[1], P[4*i+2] - x[2] );  Q.r[i] = P[4*i+3]; }
		return true;
	};
	if( !mrt::strand::leaves( piece, mrt::lw::v3( d[0], d[1], d[2] ), n, u, t, k, tip, material::hairTips ) ) return false;
	mrt::strand::Piece<double> Q;
	piece( k, Q );
	mrt::lw::V3<double> c, T, c2;
	double r, r1;
	mrt::strand::middle( Q, u, c, T, c2, r, r1 );
	out = hit;
	out.setT( t );
	if( tip ) n = tubeNormal( mrt::lw::v3( d[0], d[1], d[2] ) * t - c, T, mrt::lw::v3( -d[0], -d[1], -d[2] ) );
	out.setNormal( gmVector3( n.x, n.y, n.z ) );
	out.setHitFaceIndex( prim + k );
	out.setUV( ( ( prim + k - s0 ) + u ) / max( 1, ns ), tip ? 1.0 : 0.0 );
	out.setTangent( gmVector3( T.x, T.y, T.z ), 1.0 );
	return true;
}
bool hairSurface::colorAt( hit_t& hit, gmVector3& c ) const {
	if( !impl || impl->col.empty() ) return false;
	const int prim = hit.getHitFaceIndex();
	if( prim < 0 || prim >= (int)impl->segFirst.size() ) return false;
	// the hit's U runs root to tip over the strand (intersect): back to the segment's u
	const int strand = impl->segStrand[prim];
	const int s0 = impl->strandFirstSeg[strand], ns = impl->strandFirstSeg[strand+1] - s0;
	const double u = max( 0.0, min( 1.0, hit.getU() * max( 1, ns ) - ( prim - s0 ) ) );
	const double v = 1 - u;
	const double w[4] = { v*v*v / 6, ( 3*u*u*u - 6*u*u + 4 ) / 6, ( -3*u*u*u + 3*u*u + 3*u + 1 ) / 6, u*u*u / 6 };
	const float* C = &impl->col[ 3 * (size_t)impl->segFirst[prim] ];
	for( int a = 0; a < 3; a++ )
		c[a] = max( 0.0, w[0] * C[a] + w[1] * C[3+a] + w[2] * C[6+a] + w[3] * C[9+a] );
	return true;
}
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

	// tri (TRIS): which triangle, and the point's barycentrics on it (bind_previous)
	void sample( double u, double v, double w, gmVector3& at, gmVector3& n, int* triOut = NULL, double* bary = NULL ) const {
		if( triOut ) *triOut = -1;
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
			if( triOut ){ *triOut = (int)k;  bary[0] = 1 - u - v;  bary[1] = u;  bary[2] = v; }
			at = a + ( b - a ) * u + ( cc - a ) * v;
			n = cross( b - a, cc - a );
			n.normalize();
		}
	}
};

// ---- `curves FILE` and bind_previous (hair.h) ----
struct CurveFile {
	vector<unsigned> count;		// points per strand
	vector<float> pts;			// x y z r per point
	vector<float> rgb;			// r g b per point (empty: the file has none)
};

// a curve file's numbers: every one finite; a radius below 0 is taken as 0 (said once)
static bool curveValuesOk( const string& path, CurveFile& cf, string& why ){
	size_t neg = 0;
	for( size_t i = 0; i < cf.pts.size(); i++ ){
		if( !std::isfinite( cf.pts[i] ) ){ why = "point " + to_string( i / 4 ) + " has a number that is not finite";  return false; }
		if( i % 4 == 3 && cf.pts[i] < 0.0f ){ cf.pts[i] = 0.0f;  neg++; }
	}
	for( size_t i = 0; i < cf.rgb.size(); i++ )
		if( !std::isfinite( cf.rgb[i] ) ){ why = "point " + to_string( i / 3 ) + " has a colour that is not finite";  return false; }
	if( neg ) cerr << "hair: curves '" << path << "': " << neg << " points have a radius below 0; 0 is used" << endl;
	return true;
}

bool readCurveFile( const string& path, CurveFile& cf, string& why ){
	filestamp::of( path );		// mray --sequence: the surfaces are read again when it changes
	ifstream in( path, ios::binary );
	if( !in ){ why = "cannot open it";  return false; }
	char magic[4] = {};
	in.read( magic, 4 );
	if( in.gcount() == 4 && memcmp( magic, "VCRV", 4 ) == 0 ){
		uint32_t h[4];
		in.read( (char*)h, sizeof h );
		if( !in || h[0] != 1 || ( h[3] != 4 && h[3] != 7 ) ){ why = "not a version 1 VCRV file with 4 or 7 floats a point";  return false; }
		// the header's counts against the file's length, before any memory is asked for
		in.seekg( 0, ios::end );
		const uint64_t have = (uint64_t)in.tellg(), need = 20 + 4 * (uint64_t)h[1] + 4 * (uint64_t)h[2] * h[3];
		in.seekg( 20 );
		if( !in || have < need ){ why = "it ends early (its header asks for " + to_string( need ) + " bytes, it has " + to_string( have ) + ")";  return false; }
		cf.count.resize( h[1] );
		in.read( (char*)cf.count.data(), sizeof(uint32_t) * (size_t)h[1] );
		size_t sum = 0;
		for( unsigned c : cf.count ) sum += c;
		if( !in || sum != h[2] ){ why = "its strands' point counts do not add up to its point count";  return false; }
		vector<float> raw( (size_t)h[2] * h[3] );
		in.read( (char*)raw.data(), sizeof(float) * raw.size() );
		if( !in ){ why = "it ends early";  return false; }
		if( h[3] == 4 ) cf.pts.swap( raw );
		else{
			cf.pts.resize( 4 * (size_t)h[2] );  cf.rgb.resize( 3 * (size_t)h[2] );
			for( size_t i = 0; i < h[2]; i++ ){
				memcpy( &cf.pts[4*i], &raw[7*i], 4 * sizeof(float) );
				memcpy( &cf.rgb[3*i], &raw[7*i+4], 3 * sizeof(float) );
			}
		}
		return true;
	}
	in.clear();
	in.seekg( 0 );
	string line, word;
	bool header = false, color = false;
	long want = 0;
	while( getline( in, line ) ){
		const size_t a = line.find_first_not_of( " \t\r" );
		if( a == string::npos || line[a] == '#' ) continue;
		if( want == 0 ){
			istringstream ls( line );
			ls >> word;
			if( word == "curves" && !header ){
				int ver = 0;
				ls >> ver;
				if( ver != 1 ){ why = "its header is not `curves 1`";  return false; }
				if( ls >> word ) color = word == "color";
				header = true;
			}
			else if( word == "strand" && header ){
				ls >> want;
				if( !ls || want < 0 ){ why = "a `strand N` line has no count";  return false; }
				cf.count.push_back( (unsigned)want );
			}
			else{ why = "expected `curves 1 [color]`, then `strand N` lines; found '" + word + "'";  return false; }
			continue;
		}
		const char* c = line.c_str();
		char* e = NULL;
		float v[7];
		const int n = color ? 7 : 4;
		for( int i = 0; i < n; i++ ){
			v[i] = strtof( c, &e );
			if( e == c ){ why = "a point line has fewer than " + to_string( n ) + " numbers";  return false; }
			c = e;
		}
		cf.pts.insert( cf.pts.end(), v, v + 4 );
		if( color ) cf.rgb.insert( cf.rgb.end(), v + 4, v + 7 );
		want--;
	}
	if( !header ){ why = "no `curves 1` header";  return false; }
	if( want != 0 ){ why = "its last strand ends early";  return false; }
	return true;
}

// The control points of the uniform cubic B-spline through n >= 2 values Q (stride apart,
//  dim of them at each) with zero second derivative at both ends: P[0] = Q[0],
//  P[n-1] = Q[n-1], and P[i-1] + 4 P[i] + P[i+1] = 6 Q[i] between (the Thomas algorithm)
void interpolatingBSpline( const float* Q, int n, int stride, int dim, vector<double>& P ){
	P.assign( (size_t)n * dim, 0.0 );
	for( int a = 0; a < dim; a++ ){ P[a] = Q[a];  P[ (size_t)( n - 1 ) * dim + a ] = Q[ (size_t)( n - 1 ) * stride + a ]; }
	const int m = n - 2;
	if( m <= 0 ) return;
	vector<double> cs( m );
	for( int a = 0; a < dim; a++ ){
		double cprev = 0, dprev = 0;
		for( int i = 1; i <= m; i++ ){
			double d = 6.0 * Q[ (size_t)i * stride + a ];
			if( i == 1 ) d -= Q[a];
			if( i == m ) d -= Q[ (size_t)( n - 1 ) * stride + a ];
			const double den = 4.0 - cprev;
			dprev = ( d - dprev ) / den;
			cprev = 1.0 / den;
			cs[i-1] = cprev;
			P[ (size_t)i * dim + a ] = dprev;
		}
		for( int i = m - 1; i >= 1; i-- )
			P[ (size_t)i * dim + a ] -= cs[i-1] * P[ (size_t)( i + 1 ) * dim + a ];
	}
}

// the `v` lines of an OBJ file (rest_file)
bool readObjPositions( const string& path, vector<gmVector3>& pos ){
	filestamp::of( path );
	ifstream in( path );
	if( !in ) return false;
	string line;
	while( getline( in, line ) ){
		if( line.size() < 2 || line[0] != 'v' || ( line[1] != ' ' && line[1] != '\t' ) ) continue;
		const char* c = line.c_str() + 1;
		char* e = NULL;
		gmVector3 p;
		for( int a = 0; a < 3; a++ ){ p[a] = strtod( c, &e );  c = e; }
		pos.push_back( p );
	}
	return !pos.empty();
}

// the point of triangle a b c nearest to p, as barycentrics (Ericson, "Real-Time
//  Collision Detection", 2005, section 5.1.5)
gmVector3 closestOnTriangle( const gmVector3& p, const gmVector3& a, const gmVector3& b, const gmVector3& c, double* bary ){
	const gmVector3 ab = b - a, ac = c - a, ap = p - a;
	const double d1 = dot( ab, ap ), d2 = dot( ac, ap );
	if( d1 <= 0 && d2 <= 0 ){ bary[0] = 1; bary[1] = 0; bary[2] = 0;  return a; }
	const gmVector3 bp = p - b;
	const double d3 = dot( ab, bp ), d4 = dot( ac, bp );
	if( d3 >= 0 && d4 <= d3 ){ bary[0] = 0; bary[1] = 1; bary[2] = 0;  return b; }
	const double vc = d1 * d4 - d3 * d2;
	if( vc <= 0 && d1 >= 0 && d3 <= 0 ){
		const double v = d1 / ( d1 - d3 );
		bary[0] = 1 - v; bary[1] = v; bary[2] = 0;  return a + ab * v;
	}
	const gmVector3 cp = p - c;
	const double d5 = dot( ab, cp ), d6 = dot( ac, cp );
	if( d6 >= 0 && d5 <= d6 ){ bary[0] = 0; bary[1] = 0; bary[2] = 1;  return c; }
	const double vb = d5 * d2 - d1 * d6;
	if( vb <= 0 && d2 >= 0 && d6 <= 0 ){
		const double w = d2 / ( d2 - d6 );
		bary[0] = 1 - w; bary[1] = 0; bary[2] = w;  return a + ac * w;
	}
	const double va = d3 * d6 - d5 * d4;
	if( va <= 0 && ( d4 - d3 ) >= 0 && ( d5 - d6 ) >= 0 ){
		const double w = ( d4 - d3 ) / ( ( d4 - d3 ) + ( d5 - d6 ) );
		bary[0] = 0; bary[1] = 1 - w; bary[2] = w;  return b + ( c - b ) * w;
	}
	const double den = 1.0 / ( va + vb + vc ), v = vb * den, w = vc * den;
	bary[0] = 1 - v - w; bary[1] = v; bary[2] = w;
	return a + ab * v + ac * w;
}

// triangles in a uniform grid, to find the one nearest to a point (the roots of `curves`)
struct TriGrid {
	const vector<gmVector3>* tri = NULL;	// 3 points each
	gmVector3 lo;
	double cell = 1;
	int n[3] = { 1, 1, 1 };
	vector<unsigned> start, item;			// per cell: its triangles
	int cellOf( double x, int a ) const { return max( 0, min( n[a] - 1, (int)floor( ( x - lo[a] ) / cell ) ) ); }
	template<class F> void eachCell( size_t k, const F& f ) const {
		const vector<gmVector3>& t = *tri;
		int a0[3], a1[3];
		for( int a = 0; a < 3; a++ ){
			a0[a] = cellOf( min( t[3*k][a], min( t[3*k+1][a], t[3*k+2][a] ) ), a );
			a1[a] = cellOf( max( t[3*k][a], max( t[3*k+1][a], t[3*k+2][a] ) ), a );
		}
		for( int z = a0[2]; z <= a1[2]; z++ ) for( int y = a0[1]; y <= a1[1]; y++ ) for( int x = a0[0]; x <= a1[0]; x++ )
			f( ( (size_t)z * n[1] + y ) * n[0] + x );
	}
	void build( const vector<gmVector3>& t ){
		tri = &t;
		const size_t nt = t.size() / 3;
		gmVector3 hi;
		for( int a = 0; a < 3; a++ ){ lo[a] = numeric_limits<double>::infinity();  hi[a] = -lo[a]; }
		for( const gmVector3& p : t ) for( int a = 0; a < 3; a++ ){ lo[a] = min( lo[a], p[a] );  hi[a] = max( hi[a], p[a] ); }
		const gmVector3 d = hi - lo;
		// about one triangle a cell if they lay evenly on the box's faces
		cell = max( 1e-12, max( d[0], max( d[1], d[2] ) ) / max( 1.0, min( 256.0, sqrt( (double)nt ) ) ) );
		for( int a = 0; a < 3; a++ ) n[a] = max( 1, min( 256, (int)ceil( d[a] / cell ) ) );
		const size_t nc = (size_t)n[0] * n[1] * n[2];
		start.assign( nc + 1, 0 );
		for( size_t k = 0; k < nt; k++ ) eachCell( k, [&]( size_t c ){ start[c+1]++; } );
		for( size_t c = 0; c < nc; c++ ) start[c+1] += start[c];
		item.resize( start[nc] );
		vector<unsigned> fill( start.begin(), start.end() - 1 );
		for( size_t k = 0; k < nt; k++ ) eachCell( k, [&]( size_t c ){ item[ fill[c]++ ] = (unsigned)k; } );
	}
	// the nearest triangle and the barycentrics of its nearest point
	int nearest( const gmVector3& p, double* bary ) const {
		int c0[3];
		double off = 0;		// how far p is outside its (clamped) cell, at most
		for( int a = 0; a < 3; a++ ){
			c0[a] = cellOf( p[a], a );
			const double l = lo[a] + c0[a] * cell;
			off = max( off, max( l - p[a], p[a] - ( l + cell ) ) );
		}
		int best = -1;
		double bd = numeric_limits<double>::infinity();
		const int rmax = max( n[0], max( n[1], n[2] ) );
		for( int r = 0; r <= rmax; r++ ){
			// rings 0 .. r-1 are done: everything nearer than r-1 cells (less what p is
			//  outside the grid by) has been looked at
			const double seen = ( r - 1 ) * cell - off;
			if( best >= 0 && seen > 0 && bd <= seen * seen ) break;
			for( int z = c0[2] - r; z <= c0[2] + r; z++ ){
				if( z < 0 || z >= n[2] ) continue;
				for( int y = c0[1] - r; y <= c0[1] + r; y++ ){
					if( y < 0 || y >= n[1] ) continue;
					const bool whole = r == 0 || abs( z - c0[2] ) == r || abs( y - c0[1] ) == r;
					for( int x = c0[0] - r; x <= c0[0] + r; x += whole ? 1 : 2 * r ){
						if( x < 0 || x >= n[0] ) continue;
						const size_t c = ( (size_t)z * n[1] + y ) * n[0] + x;
						for( unsigned i = start[c]; i < start[c+1]; i++ ){
							const unsigned k = item[i];
							double b[3];
							const gmVector3 q = closestOnTriangle( p, (*tri)[3*k], (*tri)[3*k+1], (*tri)[3*k+2], b );
							const double dd = ( q - p ).lengthSquared();
							if( dd < bd ){ bd = dd;  best = (int)k;  bary[0] = b[0];  bary[1] = b[1];  bary[2] = b[2]; }
						}
					}
				}
			}
		}
		return best;
	}
};

// a root's frame on its triangle (hair.h, "The tie")
struct RootFrame { gmVector3 o, x, y, n; };
RootFrame rootFrame( const gmVector3* P, const gmVector3* N, const double* b ){
	RootFrame f;
	f.o = P[0] * b[0] + P[1] * b[1] + P[2] * b[2];
	f.n = N[0] * b[0] + N[1] * b[1] + N[2] * b[2];
	if( !( f.n.length() > 1e-30 ) ) f.n = cross( P[1] - P[0], P[2] - P[0] );
	if( !( f.n.length() > 1e-30 ) ) f.n = gmVector3( 0, 1, 0 );
	f.n.normalize();
	gmVector3 e = P[1] - P[0];
	f.x = e - f.n * dot( e, f.n );
	if( !( f.x.length() > 1e-30 ) ){ e = P[2] - P[0];  f.x = e - f.n * dot( e, f.n ); }
	if( !( f.x.length() > 1e-30 ) ) f.x = cross( f.n, fabs( f.n[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ) );
	f.x.normalize();
	f.y = cross( f.n, f.x );
	return f;
}
}

void hairSurface::read( istream& ins, surface_t* previous ){
	clocklog::In timed( clocklog::strands );
	string cmd;
	bool seenEnd = false;
	mat = material();
	StrandRoots em;
	int count = 1000, segments = 8, seed = 1, clumpSize = 30;
	double length = 0.2, jitter = 0.2, rootW = 0.004, tipW = 0.0005, spread = 0.1,
		   curl = 0, curlTurns = 2, clump = 0, gravity = 0;
	bool hasDir = false, onPrevious = false, bind = false;
	gmVector3 dir;
	string curvesPath, restPath;
	vector<string> keyPaths;
	auto unquote = []( string k ){
		return k.size() >= 2 && k.front() == '"' && k.back() == '"' ? k.substr( 1, k.size() - 2 ) : k; };
	while( !ins.eof() && !seenEnd ){
		ins >> cmd;
		if( cmd == "#" ) ins.ignore( numeric_limits<int>::max(), '\n' );
		else if( cmd == end_tag() ) seenEnd = true;
		else if( cmd == "on_sphere" ){ em.kind = StrandRoots::SPHERE;  ins >> em.c >> em.r;  onPrevious = false; }
		else if( cmd == "on_rect" ){ em.kind = StrandRoots::RECT;  ins >> em.p >> em.e >> em.f;  onPrevious = false; }
		else if( cmd == "on_previous" ) onPrevious = true;
		else if( cmd == "curves" ){ string k;  ins >> k;  curvesPath = unquote( k ); }
		else if( cmd == "motion_curves" ){ string k;  ins >> k;  if( !k.empty() ) keyPaths.push_back( unquote( k ) ); }
		else if( cmd == "bind_previous" ) bind = true;
		else if( cmd == "rest_file" ){ string k;  ins >> k;  restPath = unquote( k );  bind = true; }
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
	const auto tStart = chrono::steady_clock::now();
	const bool explicitCurves = !curvesPath.empty();

	// bind_previous: the mesh the strands follow, its shutter keys, and the rest shape
	polygon* bindMesh = NULL;
	int meshKeys = 1;
	vector<gmVector3> restPos;		// rest_file: by vertex index
	if( bind ){
		polygon* poly = dynamic_cast<polygon*>( previous );
		if( !poly || !poly->isMesh() )
			cerr << "begin_hair: bind_previous / rest_file needs a begin_mesh listed just before it; the strands are not tied" << endl;
		else if( !explicitCurves && !onPrevious )
			cerr << "begin_hair: bind_previous / rest_file needs `curves` or on_previous; the strands are not tied" << endl;
		else{
			bindMesh = poly;
			meshKeys = poly->numVertexKeys() > 1 ? poly->numVertexKeys() : poly->numTimeKeys();
			if( !restPath.empty() ){
				int maxIndex = -1;
				for( int f = 0; f < poly->getNumFaces(); f++ )
					for( int i = 0; i < 3; i++ ) maxIndex = max( maxIndex, poly->getFacePtr( f )->vertexIndex( i ) );
				if( !readObjPositions( restPath, restPos ) || (int)restPos.size() <= maxIndex ){
					if( restPos.empty() ) filestamp::miss( restPath, "hair rest_file: no vertices read" );
					cerr << "begin_hair: rest_file '" << restPath << "' " << ( restPos.empty() ? "not read" :
						"has fewer vertices than the mesh uses (is the mesh displaced?)" )
						<< "; the strands are tied to the mesh as it is at the shutter's opening" << endl;
					restPos.clear();
				}
			}
		}
	}
	// corner i of the bound mesh's face f at shutter key k, and on the rest shape
	auto meshCorner = [&]( int f, int i, int k ) -> gmVector3 {
		if( bindMesh->numVertexKeys() > 1 ) return bindMesh->keyCorner( f, i, k );
		gmVector3 p = FourToThree( (*bindMesh->getFacePtr( f )->getVertices())[i] );
		if( k > 0 ){
			gmMatrix4 M = bindMesh->timeKey( k );
			gmVector4 q = M * ThreeToFour( &p );
			p = FourToThree( &q );
		}
		return p;
	};
	auto restCorner = [&]( int f, int i ) -> gmVector3 {
		return restPos.empty() ? meshCorner( f, i, 0 ) : restPos[ bindMesh->getFacePtr( f )->vertexIndex( i ) ]; };

	// on_previous: the triangles to grow on. Tied: those of the rest shape, each
	//  remembering its face and corners
	vector<int> triFace;		// per em.tri triangle: the face, and its 3 corners
	if( onPrevious && !explicitCurves ){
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
					int ib = (int)k, ic = (int)k + 1;
					gmVector3 n = cross( b - a, c - a );
					if( dot( n, fn ) < 0 ){ swap( b, c );  swap( ib, ic ); }	// wind it so the normal is the face's
					if( bindMesh ){		// the same corners on the rest shape
						a = restCorner( fi, 0 );  b = restCorner( fi, ib );  c = restCorner( fi, ic );
						n = cross( b - a, c - a );
					}
					const double area = 0.5 * n.length();
					if( !( area > 0 ) ) continue;
					em.tri.push_back( a );  em.tri.push_back( b );  em.tri.push_back( c );
					if( bindMesh ){ triFace.push_back( fi );  triFace.push_back( 0 );  triFace.push_back( ib );  triFace.push_back( ic ); }
					sum += area;
					em.cdf.push_back( sum );
				}
			}
			if( em.cdf.empty() ) em.kind = StrandRoots::NONE;
		}
		else
			cerr << "begin_hair: on_previous needs a sphere, poly or mesh listed just before it" << endl;
	}

	CurveFile cf;
	if( explicitCurves ){
		string why;
		if( !readCurveFile( curvesPath, cf, why ) || !curveValuesOk( curvesPath, cf, why ) ){
			filestamp::miss( curvesPath, "hair curves: " + why );
			return;
		}
	}
	else if( em.kind == StrandRoots::NONE || count <= 0 ){
		cerr << "begin_hair: no on_sphere / on_rect / on_previous / curves, or count 0; no strands" << endl;
		return;
	}
	segments = max( 2, min( 64, segments ) );
	clump = max( 0.0, min( 1.0, clump ) );
	mt19937_64 rng( seed );
	uniform_real_distribution<double> U( 0.0, 1.0 );
	const gmVector3 down( 0, -1, 0 );

	// one strand's centre line (no clumping), from its own random numbers
	auto strandPath = [&]( vector<gmVector3>& pts, int* tri = NULL, double* bary = NULL ){
		gmVector3 root, n;
		em.sample( U(rng), U(rng), U(rng), root, n, tri, bary );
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
	if( clump > 0 && !explicitCurves ){
		const int ng = max( 1, count / max( 1, clumpSize ) );
		guides.resize( ng );
		for( auto& g : guides ) strandPath( g );
	}

	impl = new Impl;
	vector<gmVector3> pts;
	auto addCP = [&]( const gmVector3& q, double r ){
		impl->cp.push_back( (float)q[0] );  impl->cp.push_back( (float)q[1] );
		impl->cp.push_back( (float)q[2] );  impl->cp.push_back( (float)r );
	};
	// one strand's control points are in: its segments
	auto closeStrand = [&]( unsigned first, int strand ){
		const unsigned n = impl->cp.size() / 4 - first;		// with the 2 phantom ends
		impl->strandFirstSeg.push_back( impl->segFirst.size() );
		for( unsigned k = 0; k + 3 < n; k++ ){
			impl->segFirst.push_back( first + k );
			impl->segStrand.push_back( strand );
		}
	};
	// tied strands: per strand its face, the 3 corners used, and the root's barycentrics
	struct Tie { int face, c[3]; double b[3]; };
	vector<Tie> ties;
	vector<unsigned> strandFirstCP;

	if( !explicitCurves ){
		const double rootR = 0.5 * rootW, tipR = max( 0.5 * tipW, 0.02 * rootR );
		for( int i = 0; i < count; i++ ){
			int tri = -1;
			double bary[3] = { 0, 0, 0 };
			strandPath( pts, bindMesh ? &tri : NULL, bary );
			if( bindMesh && tri >= 0 ){
				Tie t;
				t.face = triFace[4*tri];
				for( int a = 0; a < 3; a++ ){ t.c[a] = triFace[4*tri+1+a];  t.b[a] = bary[a]; }
				ties.push_back( t );
			}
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
			strandFirstCP.push_back( first );
			auto radius = [&]( double s ){ return rootR + ( tipR - rootR ) * s; };
			addCP( pts[0] * 2.0 - pts[1], rootR );
			for( int k = 0; k < segments; k++ )
				addCP( pts[k], radius( (double)k / ( segments - 1 ) ) );
			addCP( pts[segments-1] * 2.0 - pts[segments-2], tipR );
			closeStrand( first, i );
		}
		nStrands = count;
	}
	else{
		// `curves`: each strand's points become the control points of the B-spline through them
		TriGrid grid;
		vector<gmVector3> gridTri;
		vector<int> gridFace;
		if( bindMesh ){
			for( int f = 0; f < bindMesh->getNumFaces(); f++ ){
				if( bindMesh->getFacePtr( f )->getNumVertices() != 3 ) continue;
				for( int i = 0; i < 3; i++ ) gridTri.push_back( restCorner( f, i ) );
				gridFace.push_back( f );
			}
			if( gridFace.empty() ){
				cerr << "begin_hair: the mesh before it has no triangles; the strands are not tied" << endl;
				bindMesh = NULL;  meshKeys = 1;
			}
			else grid.build( gridTri );
		}
		vector<double> P;
		size_t at = 0;
		int dropped = 0, strand = 0;
		const bool hasCol = !cf.rgb.empty();
		for( unsigned n : cf.count ){
			const float* Q = &cf.pts[4*at];
			if( n < 2 ){ at += n;  dropped++;  continue; }
			interpolatingBSpline( Q, (int)n, 4, 3, P );
			const unsigned first = impl->cp.size() / 4;
			strandFirstCP.push_back( first );
			auto cpAt = [&]( int i ){ return gmVector3( P[3*i], P[3*i+1], P[3*i+2] ); };
			auto colAt = [&]( size_t i ){ if( hasCol ) impl->col.insert( impl->col.end(), &cf.rgb[3*(at+i)], &cf.rgb[3*(at+i)] + 3 ); };
			addCP( cpAt( 0 ) * 2.0 - cpAt( 1 ), Q[3] );
			colAt( 0 );
			for( unsigned k = 0; k < n; k++ ){ addCP( cpAt( k ), Q[4*k+3] );  colAt( k ); }
			addCP( cpAt( n - 1 ) * 2.0 - cpAt( n - 2 ), Q[4*(n-1)+3] );
			colAt( n - 1 );
			if( bindMesh ){
				Tie t;
				t.b[0] = t.b[1] = t.b[2] = 1.0 / 3.0;		// (no triangle found: the first one's middle)
				const int k = grid.nearest( gmVector3( Q[0], Q[1], Q[2] ), t.b );
				t.face = gridFace[ k < 0 ? 0 : k ];
				t.c[0] = 0;  t.c[1] = 1;  t.c[2] = 2;
				ties.push_back( t );
			}
			closeStrand( first, strand++ );
			at += n;
		}
		nStrands = strand;
		if( dropped ) cerr << "begin_hair: curves '" << curvesPath << "': " << dropped << " strands of fewer than 2 points dropped" << endl;
		if( nStrands == 0 ){
			cerr << "begin_hair: curves '" << curvesPath << "': no strands" << endl;
			delete impl;  impl = NULL;
			return;
		}
	}
	impl->strandFirstSeg.push_back( impl->segFirst.size() );
	strandFirstCP.push_back( impl->cp.size() / 4 );

	// The shutter keys.
	//  Tied: the control points as made are the rest shape; at each of the mesh's keys
	//  every strand keeps its coordinates in its root's frame (hair.h, "The tie")
	int K = 1;
	if( bindMesh && (int)ties.size() == nStrands ){
		K = max( 1, meshKeys );
		// area-weighted vertex normals of the faces the mesh has, on a shape
		int nV = 0;
		for( int f = 0; f < bindMesh->getNumFaces(); f++ )
			for( int i = 0; i < 3; i++ ) nV = max( nV, bindMesh->getFacePtr( f )->vertexIndex( i ) + 1 );
		auto vertexNormals = [&]( int key, vector<gmVector3>& vn ){		// key -1: the rest shape
			vn.assign( nV, gmVector3() );
			for( int f = 0; f < bindMesh->getNumFaces(); f++ ){
				plane* face = bindMesh->getFacePtr( f );
				if( face->getNumVertices() != 3 ) continue;
				gmVector3 p[3];
				for( int i = 0; i < 3; i++ ) p[i] = key < 0 ? restCorner( f, i ) : meshCorner( f, i, key );
				const gmVector3 g = cross( p[1] - p[0], p[2] - p[0] );
				for( int i = 0; i < 3; i++ ) vn[ face->vertexIndex( i ) ] += g;
			}
		};
		auto frames = [&]( int key, vector<RootFrame>& fr ){
			vector<gmVector3> vn;
			vertexNormals( key, vn );
			fr.resize( ties.size() );
			for( size_t s = 0; s < ties.size(); s++ ){
				const Tie& t = ties[s];
				plane* face = bindMesh->getFacePtr( t.face );
				gmVector3 p[3], n[3];
				for( int i = 0; i < 3; i++ ){
					p[i] = key < 0 ? restCorner( t.face, t.c[i] ) : meshCorner( t.face, t.c[i], key );
					n[i] = vn[ face->vertexIndex( t.c[i] ) ];
					if( n[i].length() > 1e-30 ) n[i].normalize();
				}
				fr[s] = rootFrame( p, n, t.b );
			}
		};
		vector<RootFrame> rest, now;
		frames( -1, rest );
		const vector<float> restCp = impl->cp;
		impl->cpKey.assign( K - 1, vector<float>() );
		for( int k = 0; k < K; k++ ){
			frames( k, now );
			vector<float>& out = k == 0 ? impl->cp : impl->cpKey[k-1];
			out = restCp;
			for( size_t s = 0; s < ties.size(); s++ ){
				const RootFrame &r = rest[s], &w = now[s];
				for( unsigned i = strandFirstCP[s]; i < strandFirstCP[s+1]; i++ ){
					const gmVector3 d = gmVector3( restCp[4*i], restCp[4*i+1], restCp[4*i+2] ) - r.o;
					const gmVector3 q = w.o + w.x * dot( d, r.x ) + w.y * dot( d, r.y ) + w.n * dot( d, r.n );
					for( int a = 0; a < 3; a++ ) out[4*i+a] = (float)q[a];
				}
			}
		}
		if( !keyPaths.empty() )
			cerr << "begin_hair: tied to the mesh: motion_curves ignored (the mesh's keys move the strands)" << endl;
	}
	else if( explicitCurves && !keyPaths.empty() ){
		// motion_curves: the same strands at the later keys
		if( keyPaths.size() > 128 ){
			cerr << "begin_hair: more than 128 motion_curves keys: the rest are ignored" << endl;
			keyPaths.resize( 128 );
		}
		vector<double> P;
		for( const string& kp : keyPaths ){
			CurveFile kf;
			string why;
			if( !readCurveFile( kp, kf, why ) || !curveValuesOk( kp, kf, why ) || kf.count != cf.count ){
				if( !why.empty() ) filestamp::miss( kp, "hair curves: " + why );
				cerr << "begin_hair: motion_curves '" << kp << "': " << ( why.empty() ? "its strands differ from the curves file's" : why )
					<< "; the strands do not move" << endl;
				impl->cpKey.clear();
				break;
			}
			vector<float> out;
			out.reserve( impl->cp.size() );
			size_t at = 0;
			auto put = [&]( const gmVector3& q, float r ){
				out.push_back( (float)q[0] );  out.push_back( (float)q[1] );  out.push_back( (float)q[2] );  out.push_back( r ); };
			for( unsigned n : kf.count ){
				const float* Q = &kf.pts[4*at];
				at += n;
				if( n < 2 ) continue;
				interpolatingBSpline( Q, (int)n, 4, 3, P );
				auto cpAt = [&]( int i ){ return gmVector3( P[3*i], P[3*i+1], P[3*i+2] ); };
				put( cpAt( 0 ) * 2.0 - cpAt( 1 ), Q[3] );
				for( unsigned k = 0; k < n; k++ ) put( cpAt( k ), Q[4*k+3] );
				put( cpAt( n - 1 ) * 2.0 - cpAt( n - 2 ), Q[4*(n-1)+3] );
			}
			impl->cpKey.push_back( std::move( out ) );
		}
		K = (int)impl->cpKey.size() + 1;
	}
	else if( !keyPaths.empty() )
		cerr << "begin_hair: motion_curves needs `curves`; ignored" << endl;
	if( K < 2 ) impl->cpKey.clear();

	// bounds: of every key, and their union
	float wide = 0.0f;
	for( int a = 0; a < 3; a++ ){ lo[a] = numeric_limits<double>::infinity();  hi[a] = -lo[a]; }
	for( int k = 0; k < K; k++ ){
		const vector<float>& c = k == 0 ? impl->cp : impl->cpKey[k-1];
		double klo[3], khi[3];
		for( int a = 0; a < 3; a++ ){ klo[a] = numeric_limits<double>::infinity();  khi[a] = -klo[a]; }
		for( size_t i = 0; i + 3 < c.size(); i += 4 ) wide = max( wide, c[i+3] );
		for( size_t i = 0; i + 3 < c.size(); i += 4 )
			for( int a = 0; a < 3; a++ ){
				klo[a] = min( klo[a], (double)c[i+a] - c[i+3] );  khi[a] = max( khi[a], (double)c[i+a] + c[i+3] );
			}
		for( int a = 0; a < 3; a++ ){ lo[a] = min( lo[a], klo[a] );  hi[a] = max( hi[a], khi[a] ); }
		if( K > 1 ){
			impl->keyLo.insert( impl->keyLo.end(), klo, klo + 3 );
			impl->keyHi.insert( impl->keyHi.end(), khi, khi + 3 );
		}
	}
	vertexKeys = K > 1 ? K : 0;		// surface_t: the strands move within the shutter
	impl->farFrom = material::farHair ? mrt::hairFarFrom( wide ) : 1e30;

	RTCDevice dev = hairDevice();
	impl->scene = rtcNewScene( dev );
	rtcSetSceneBuildQuality( impl->scene, RTC_BUILD_QUALITY_HIGH );
	RTCGeometry g = rtcNewGeometry( dev, RTC_GEOMETRY_TYPE_ROUND_BSPLINE_CURVE );
	if( K > 1 ) rtcSetGeometryTimeStepCount( g, K );
	for( int k = 0; k < K; k++ ){
		const vector<float>& c = k == 0 ? impl->cp : impl->cpKey[k-1];
		float* vb = (float*)rtcSetNewGeometryBuffer( g, RTC_BUFFER_TYPE_VERTEX, k, RTC_FORMAT_FLOAT4,
				4 * sizeof(float), c.size() / 4 );
		copy( c.begin(), c.end(), vb );
	}
	unsigned* ib = (unsigned*)rtcSetNewGeometryBuffer( g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT,
			sizeof(unsigned), impl->segFirst.size() );
	copy( impl->segFirst.begin(), impl->segFirst.end(), ib );
	rtcSetGeometryIntersectFilterFunction( g, hairFilter );
	rtcCommitGeometry( g );
	rtcAttachGeometryByID( impl->scene, g, SIDES );
	rtcReleaseGeometry( g );
	if( material::hairTips ){		// mrt-206: Embree's round curves are open at both ends, OptiX's are closed by flat discs (OPTIX_CURVE_ENDCAP_ON)
		RTCGeometry e = rtcNewGeometry( dev, RTC_GEOMETRY_TYPE_ORIENTED_DISC_POINT );
		const size_t ends = 2 * ( impl->strandFirstSeg.size() - 1 );
		if( K > 1 ) rtcSetGeometryTimeStepCount( e, K );
		for( int k = 0; k < K; k++ ){
			const vector<float>& c = k == 0 ? impl->cp : impl->cpKey[k-1];
			float* vb = (float*)rtcSetNewGeometryBuffer( e, RTC_BUFFER_TYPE_VERTEX, k, RTC_FORMAT_FLOAT4, 4 * sizeof(float), ends );
			float* nb = (float*)rtcSetNewGeometryBuffer( e, RTC_BUFFER_TYPE_NORMAL, k, RTC_FORMAT_FLOAT3, 3 * sizeof(float), ends );
			for( size_t i = 0; i < ends; i++ ){
				const float* P = &c[ 4 * (size_t)impl->segFirst[ endSegment( impl->strandFirstSeg.data(), (int)i ) ] ] + ( i & 1 ? 4 : 0 );
				for( int a = 0; a < 4; a++ ) vb[4*i+a] = ( P[a] + 4 * P[4+a] + P[8+a] ) / 6;
				for( int a = 0; a < 3; a++ ) nb[3*i+a] = ( P[8+a] - P[a] ) * ( i & 1 ? 0.5f : -0.5f );
			}
		}
		rtcSetGeometryIntersectFilterFunction( e, hairFilter );
		rtcCommitGeometry( e );
		rtcAttachGeometryByID( impl->scene, e, ENDS );
		rtcReleaseGeometry( e );
	}
	rtcCommitScene( impl->scene );
	const double secs = chrono::duration<double>( chrono::steady_clock::now() - tStart ).count();
	cerr << "hair: " << nStrands << " strands, " << impl->segFirst.size() << " curve segments";
	if( explicitCurves ) cerr << " (curves" << ( impl->col.empty() ? "" : " with colours" ) << ")";
	if( bindMesh ) cerr << " (tied to the mesh" << ( restPos.empty() ? "" : ", rest_file" ) << ")";
	if( K > 1 ) cerr << " (" << K << " shutter keys)";
	cerr << " in " << secs << " s" << endl;
#endif
}

surface_t* hairSurface::intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time ){
#ifdef MRAY_HAVE_EMBREE
	if( !impl || !impl->scene ) return NULL;
	HairCtx ctx;
	rtcInitRayQueryContext( &ctx.base );
	ctx.segStrand = impl->segStrand.data();
	ctx.skip = skipSurf == this ? skipPrim : -1;
	ctx.strandFirstSeg = impl->strandFirstSeg.data();

	const gmVector3 d = ray.get_dir_norm();
	gmVector3 o = ray.get_origin();
	// from far off the strands are asked from their box's edge on, for a float's step along the whole way is wider than they
	//  are (hair_far.h). gone: the way there; no strand is on it
	const double from[3] = { o[0], o[1], o[2] }, along[3] = { d[0], d[1], d[2] };
	const double in = mrt::boxEntry( lo, hi, mrt::hairRim( lo, hi, from ), from, along ), gone = in > impl->farFrom ? in : 0.0;
	if( gone > 0.0 ){
		if( t1 <= gone ) return NULL;
		o += d * gone;
	}
	RTCRayHit rh;
	rh.ray.org_x = o[0];  rh.ray.org_y = o[1];  rh.ray.org_z = o[2];
	rh.ray.dir_x = d[0];  rh.ray.dir_y = d[1];  rh.ray.dir_z = d[2];
	rh.ray.tnear = (float)max( gone > 0.0 ? 0.0 : t0, t0 - gone );
	rh.ray.tfar = (float)min( t1 - gone, 1e30 );
	rh.ray.time = impl->cpKey.empty() ? 0.0f : (float)max( 0.0, min( 1.0, time ) );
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
	const double t = gone + rh.ray.tfar;
	if( !( t >= t0 && t <= t1 ) ) return NULL;

	const bool end = rh.hit.geomID == ENDS;
	const unsigned prim = end ? endSegment( ctx.strandFirstSeg, (int)rh.hit.primID ) : rh.hit.primID;
	const double u = end ? rh.hit.primID & 1 : rh.hit.u;
	// the tangent: the B-spline's derivative at u (double, from the float points)
	float P[16];
	impl->pointsAt( prim, rh.ray.time, P );
	const double w0 = -3 * ( 1 - u ) * ( 1 - u ), w1 = 9 * u * u - 12 * u,
				 w2 = -9 * u * u + 6 * u + 3, w3 = 3 * u * u;
	gmVector3 T;
	for( int a = 0; a < 3; a++ )
		T[a] = ( w0 * P[a] + w1 * P[4+a] + w2 * P[8+a] + w3 * P[12+a] ) / 6.0;
	gmVector3 n( rh.hit.Ng_x, rh.hit.Ng_y, rh.hit.Ng_z );
	if( n.length() <= 0 ) n = -d;
	n.normalize();
	if( end ){
		const float* Q = P + ( u > 0 ? 4 : 0 );
		double e[3];
		for( int a = 0; a < 3; a++ ) e[a] = o[a] + d[a] * ( t - gone ) - ( (double)Q[a] + 4.0 * Q[4+a] + Q[8+a] ) / 6;
		const mrt::lw::V3<double> r = tubeNormal( mrt::lw::v3( e[0], e[1], e[2] ), mrt::lw::v3( T[0], T[1], T[2] ), mrt::lw::v3( -d[0], -d[1], -d[2] ) );
		n = gmVector3( r.x, r.y, r.z );
	}

	const int strand = impl->segStrand[prim];
	const int s0 = impl->strandFirstSeg[strand], ns = impl->strandFirstSeg[strand+1] - s0;
	hit.setT( t );
	hit.setNormal( n );
	hit.setHitFaceIndex( (int)prim );
	hit.clearUV();
	hit.setUV( ( ( (int)prim - s0 ) + u ) / max( 1, ns ), end ? 1.0 : 0.0 );
	hit.setTangent( T, 1.0 );
	ray.set_p( t );
	return this;
#else
	return NULL;
#endif
}
