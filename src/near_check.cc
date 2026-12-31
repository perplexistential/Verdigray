// *************************************************************************
//    file: near_check.cc
// purpose: mray --near-check N (mrt-223): N rays through the scene by the near set's pieces (gpu/shared/near_set.h) and as one whole
//          ray. The first hit must be the same surface at the same place, and so must every answer to "is there anything before t".
//          Where the two differ the brute loop judges, a face at a time and all in doubles.
//          The card's own steps, in floats, are followed beside: no gap between two pieces, and no hit on the near set in a
//          piece that does not ask for it.
//  Half of the rays come from far off, among them ones that only graze a box; others start in a box or just off it.
// *************************************************************************

#include "accel.h"
#include "scene.h"
#include "near_check.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>

using namespace std;
namespace ns = mrt::nearset;

bool nearCheck( Scene& scene, long n, unsigned long long seed ){
	PrimAccel* tree = dynamic_cast<PrimAccel*>( scene.getAccel() );
	if( !tree ){ cerr << "--near-check: needs the embree tree" << endl;  return false; }
	const FaceList& F = scene.faces();
	const ns::Set set = tree->nearSet;
	if( set.boxes.empty() ){ cerr << "--near-check: no near set here: every ray goes whole" << endl;  return true; }
	unordered_map<surface_t*, int> object;
	vector<const AccelPrim*> held;
	for( const AccelPrim& p : F.prims ){ object[p.owner] = p.object;  if( set.in[p.object] ) held.push_back( &p ); }
	unique_ptr<Accel> brute( makeAccel( "brute", *scene.getSurfaceList(), F ) );
	mt19937_64 rng( seed );
	uniform_real_distribution<double> U( 0.0, 1.0 );
	auto toward = [&]( void ){ gmVector3 v;  do v = gmVector3( 2 * U( rng ) - 1, 2 * U( rng ) - 1, 2 * U( rng ) - 1 ); while( v.lengthSquared() > 1.0 || v.lengthSquared() < 1e-4 );  return v.normalize(); };
	auto within = [&]( const auto& b ){ return gmVector3( b.lo[0] + U( rng ) * ( b.hi[0] - b.lo[0] ), b.lo[1] + U( rng ) * ( b.hi[1] - b.lo[1] ), b.lo[2] + U( rng ) * ( b.hi[2] - b.lo[2] ) ); };
	double most = 0.0;
	for( int a = 0; a < 3; a++ ) most = max( most, F.hi[a] - F.lo[a] );

	static const char* const kinds[4] = { "from far off at the near set", "from far off, grazing a box", "from inside a box", "from just off a box" };
	struct Count { long rays = 0, hits = 0, near = 0, pieces = 0, unlike = 0, wrong = 0, wholeWrong = 0, seen = 0, seenWrong = 0, seenOpen = 0, gaps = 0, missed = 0; double apart = 0.0; } count[4];
	long judged = 0, seenJudged = 0;
	for( long i = 0; i < n; i++ ){
		const int kind = (int)( i % 4 );
		Count& c = count[kind];
		const ns::Box& b = set.boxes[(size_t)( U( rng ) * set.boxes.size() ) % set.boxes.size()];
		gmVector3 o, at;
		if( kind == 0 ) at = within( *held[(size_t)( U( rng ) * held.size() ) % held.size()] );
		else {
			at = within( b );
			if( kind != 2 ){		// a point on an edge of the box, a little to either side of it
				const int along = (int)( U( rng ) * 3 ) % 3;
				for( int a = 0; a < 3; a++ ) if( a != along ) at[a] = ( U( rng ) < 0.5 ? b.lo[a] : b.hi[a] ) + ( U( rng ) - 0.5 ) * pow( 10.0, -4.0 + 4.0 * U( rng ) );
			}
		}
		if( kind == 2 ) o = at;
		else o = at - toward() * ( kind == 3 ? set.far * ( 0.5 + U( rng ) ) : set.far * pow( max( 2.0, most / set.far ), U( rng ) ) );
		const gmVector3 d = kind == 2 ? toward() : ( at - o ).normalize();
		const double time = U( rng ), end = i % 8 < 4 ? 1e30 : numeric_limits<double>::infinity();		// (rays are asked with either)
		c.rays++;

		auto ask = [&]( bool pieces, double t1, hit_t& hit ){
			tree->nearSet.boxes = pieces ? set.boxes : vector<ns::Box>();
			ray_t r;
			r.set_origin( o );  r.set_dir( d );
			surface_t* s = tree->closest( r, 1e-10, t1, hit, time );
			return s;
		};
		auto blocked = [&]( bool pieces, double t1 ){
			tree->nearSet.boxes = pieces ? set.boxes : vector<ns::Box>();
			ray_t r;
			r.set_origin( o );  r.set_dir( d );
			return tree->occluded( r, 1e-10, t1, time );
		};
		hit_t hw, hp;
		surface_t* const w = ask( false, end, hw ), * const p = ask( true, end, hp );
		const double tw = w ? hw.getT() : end, tp = p ? hp.getT() : end;
		if( w ) c.hits++;
		if( w && object.count( w ) && set.in[object[w]] ) c.near++;
		if( w && w == p ) c.apart = max( c.apart, fabs( tw - tp ) / ( 1.0 + tw ) );
		if( w != p || fabs( tw - tp ) > 1e-9 * ( 1.0 + tw ) ){
			c.unlike++;
			if( judged < 20000 ){
				judged++;
				ray_t r;
				hit_t hb;
				r.set_origin( o );  r.set_dir( d );
				surface_t* s = brute->closest( r, 1e-10, end, hb, time );
				const double t = s ? hb.getT() : end;
				if( p != s || fabs( tp - t ) > 1e-9 * ( 1.0 + t ) ) c.wrong++;
				if( w != s || fabs( tw - t ) > 1e-9 * ( 1.0 + t ) ) c.wholeWrong++;
				if( judged <= 20 ) cerr << "near check: " << kinds[kind] << ": whole " << tw << ", pieces " << tp << ", brute " << t << endl;
			}
		}
		for( double t1 : { tp * ( 1.0 - 1e-6 ), tp * ( 1.0 + 1e-6 ), U( rng ) * min( tp * 2.0, 2.0 * most ) } ){
			const bool byPieces = blocked( true, t1 );
			if( blocked( false, t1 ) == byPieces ) continue;
			c.seen++;
			if( seenJudged++ >= 20000 ){ c.seenOpen++;  continue; }
			ray_t r;
			r.set_origin( o );  r.set_dir( d );
			if( brute->occluded( r, 1e-10, t1, time ) != byPieces ){
				c.seenWrong++;
				hit_t hb;
				surface_t* s = brute->closest( r, 1e-10, end, hb, time );
				const double od[3] = { o[0], o[1], o[2] }, dd[3] = { d[0], d[1], d[2] };
				ns::Piece<double> f;
				ns::first( f, set.boxes.data(), (int)set.boxes.size(), set.far, od, dd, 1e-10, t1 );
				cerr.precision( 17 );
				cerr << "near check: " << kinds[kind] << ": before " << t1 << " the pieces say " << byPieces << "; first hit whole " << tw << ", pieces " << tp << ", brute " << ( s ? hb.getT() : end )
					<< ( s && object.count( s ) && set.in[object[s]] ? " (near set)" : "" ) << "; first cut " << f.next << ( f.last ? " (one piece)" : "" ) << ", back " << set.back << endl;
				cerr.precision( 6 );
			}
		}

		// the card's steps (gpu/programs.cu firstPiece, nextPiece)
		const float fo[3] = { (float)o[0], (float)o[1], (float)o[2] }, fd[3] = { (float)d[0], (float)d[1], (float)d[2] }, far = (float)set.far, back = (float)set.back, tmax = 1e30f;
		ns::Piece<float> f;
		ns::first( f, set.boxes.data(), (int)set.boxes.size(), far, fo, fd, 0.0f, tmax );
		double start = 0.0;			// where the piece really starts, along the ray
		const bool near = w && object.count( w ) && set.in[object[w]];
		bool found = !w;
		for( ;; ){
			c.pieces++;
			const double to = f.last ? end : start + f.to;
			if( tw >= start + f.from - 1e-3 * back && tw <= to && ( f.all || !near ) ) found = true;
			if( f.last ) break;
			ns::step( f, back );
			float at3[3];
			for( int a = 0; a < 3; a++ ) at3[a] = fo[a] + fd[a] * f.gone;
			ns::aim( f, set.boxes.data(), (int)set.boxes.size(), far, at3, fd, 0.0f, tmax );
			start = 0.0;
			double dd = 0.0;
			for( int a = 0; a < 3; a++ ){ start += ( (double)at3[a] - fo[a] ) * fd[a];  dd += (double)fd[a] * fd[a]; }
			start /= dd;
			if( start + f.from > to ) c.gaps++;
		}
		if( !found ) c.missed++;
	}
	tree->nearSet.boxes = set.boxes;
	bool ok = true;
	for( int k = 0; k < 4; k++ ){
		const Count& c = count[k];
		ok = ok && !c.wrong && !c.seenWrong && !c.seenOpen && !c.gaps && !c.missed && c.unlike <= c.wholeWrong;
		cerr << "near check: " << kinds[k] << ": " << c.rays << " rays, " << c.hits << " hit something, " << c.near << " of them the near set; pieces and whole unlike " << c.unlike
			<< " (by the brute loop the pieces wrong " << c.wrong << ", the whole ray wrong " << c.wholeWrong << "), t apart by at most " << c.apart << " of it; \"anything before t\" unlike " << c.seen
			<< " of " << 3 * c.rays << " (the pieces wrong " << c.seenWrong << ", not judged " << c.seenOpen << "); the card's steps: " << (double)c.pieces / (double)max( 1L, c.rays ) << " pieces a ray, gaps " << c.gaps << ", hits no piece asks for " << c.missed << endl;
	}
	cerr << "near check: " << ( ok ? "ok" : "FAILED" ) << endl;
	return ok;
}
