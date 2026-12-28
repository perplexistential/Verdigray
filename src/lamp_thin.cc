// A small bright light seen by way of thin sheets and films: see lamp_thin.h.

#include "scene.h"
#include "env.h"
#include "functions.h"
#include "gpu/shared/glass_split.h"
#include "lamp_image.h"
#include "lamp_thin.h"
#include "photon.h"
#include "rng.h"
#include "sampler.h"
#include "surface_look.h"
#include "texfilter.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <thread>
#include <unordered_set>

using std::cerr;
using std::endl;
namespace thin = mrt::thin;

lampthin::Counts lampthin::counts;
using lampthin::counts;
bool lampThinMoves = false;

static inline double max3( const gmVector3& c ){ return std::max( c[0], std::max( c[1], c[2] ) ); }
static inline double mean3( const gmVector3& c ){ return ( c[0] + c[1] + c[2] ) / 3.0; }
static inline gmVector3 mul( const gmVector3& a, const gmVector3& b ){ return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] ); }

// the differentials are taken over so much of a pixel (texfilter::transfer takes finite steps, and a bubble bends a whole pixel's a lot)
static const double STEP = 1e-4;

// do the ways go through it? The one question of the marks, the points and both cameras (the card's LAMP_THIN bit)
bool lampThinGoes( surface_t* s ){
	material* m = s->getMaterial();
	return reliefFree( m ) && ( lampPane( s ) || ( lampThrough( s ) && !m->isDispersive() && !( m->isHair() && !strcmp( s->name(), "hair" ) ) ) );
}

// what a film point looks through: the camera as it is at a time, by a point q of its lens (a pinhole: its eye)
struct Scene::ThinView {
	LampCam moved;
	const LampCam* c;
	const optics::LensSystem* glass = nullptr;		// a traced lens's
	gmVector3 q;
	double time;
	bool alone = false;			// one of Table::views: its marks are this pixel's own
	ThinView( const Scene& s, double t ) : c( &s.camMotion.camAt( s.lamp.cam, t, moved ) ), q( c->eye.x, c->eye.y, c->eye.z ), time( t ){
		if( c->lens != mrt::lamp::LENS_TRACED ) return;
		if( c != &moved ) moved = *c;
		moved.focus = s.lampThin.focus;
		c = &moved;
		glass = s.camMotion.glassAt( s.lamp.lens, t );
	}
	// how far from q the camera's ray along d (unit) starts: a traced lens's front glass, as in Scene::lampSees
	double front( const gmVector3& d ) const {
		if( !glass ) return 0.0;
		auto G = []( const mrt::mnee::D3& v ){ return gmVector3( v.x, v.y, v.z ); };
		const gmVector3 e = q - G( c->eye );
		double back;
		return optics::lampFront<double>( *glass, optics::v3<double>( dot( e, G( c->U ) ) * glass->mmPerUnit, dot( e, G( c->Vv ) ) * glass->mmPerUnit, glass->pupilZ ),
			optics::v3<double>( -dot( d, G( c->U ) ), -dot( d, G( c->Vv ) ), -dot( d, G( c->W ) ) ), back ) ? back / glass->mmPerUnit : 0.0;
	}
	// it is the camera's, whose ray starts at `from`; false: beside the disc, where no point goes
	bool of( const gmVector3& from, const gmVector3& dir ){
		alone = true;
		if( c->lens != mrt::lamp::LENS_TRACED ){ if( c->radius > 0.0 ) q = from;  return true; }
		const gmVector3 eye( c->eye.x, c->eye.y, c->eye.z ), W( c->W.x, c->W.y, c->W.z );
		const double k = dot( dir, W );
		if( !( -k > c->least ) ) return false;
		q = from + dir * ( dot( eye - from, W ) / k );
		return ( q - eye ).length() <= c->radius;
	}
	ThinView( const ThinView& ) = delete;		// (c may point at moved)
	// the ray of a film point, not of unit length
	gmVector3 along( double fx, double fy ) const {
		auto G = []( const mrt::mnee::D3& v ){ return gmVector3( v.x, v.y, v.z ); };
		double u = c->llu + fx * c->ru, v = c->llv + fy * c->rv;
		if( c->distort != 0.0 ) mrt::lamp::bend( *c, u, v );		// mrt-211
		const gmVector3 raw = G( c->U ) * u + G( c->Vv ) * v + G( c->W ) * c->wr;
		return c->radius > 0.0 ? G( c->eye ) + raw * ( -c->focus / c->wr ) - q : raw;		// (lamp.h thinFilm, the other way)
	}
};

// a point's four wavelengths in a spectral scene, and what each is worth to the picture
struct Scene::ThinLanes {
	double lam[4];
	gmVector3 worth[4];
	ThinLanes( Scene& s, double u ){ for( int k = 0; k < 4; k++ ) lam[k] = s.cameraWavelength( optics::heroU( u, k ), worth[k] ); }
	// Le: a light's, or `lit`, the lamp it met (its spectrum), times cone
	gmVector3 of( const double lane[4], const gmVector3& Le, ::Light* lit = nullptr, double cone = 1.0 ) const {
		gmVector3 e;
		for( int k = 0; k < 4; k++ ) e += mul( lit ? lampRadianceAt( lit, lam[k] ) : Le, worth[k] ) * ( lane[k] * cone / 4.0 );
		return e;
	}
};

// a way, where it stands
struct Scene::ThinWay {
	gmVector3 from, d, T;
	gmVector3 prev;			// where it last turned (path.cc's pPrev), and how far from there `from` is, past sheets (tShell)
	double gone;
	double k;				// of the camera's branches, those that keep to it, as glass_split.h has it
	thin::Code code;
	int len;
	RayDiff df;
	GlassList in;
	::Light* lamp = nullptr;	// at its end: the lamp it met
	double lane[4] = { 1.0, 1.0, 1.0, 1.0 };	// a spectral scene's: what each of its wavelengths is let through, but for the last stretch
};

// the ways of a film point's ray through sheets and glass. only 0: all with a light of LEAST or more, ended(): at the end of each,
//  and where one goes on past a glowing surface's front; else that way alone. E: what comes along it (0: nothing); t: how far off, sky: from the map
//  Returns the rays it took
template<class Ended> uint64_t Scene::thinWays( const ThinView& view, double fx, double fy, bool spread, thin::Code only, Ended ended, const ThinLanes* lanes ){
	const double inf = std::numeric_limits<double>::infinity();
	const double time = view.time;
	const int steps = only ? 63 - __builtin_clzll( only & thin::PLAIN ) : 0;
	ThinWay wait[64], a;		// (the weaker of two is followed first: with n waiting it has at most 2^-n of the light, a film's colours aside)
	int n = 0;
	a.gone = 0.0;
	const gmVector3 raw = view.along( fx, fy );
	a.d = raw / raw.length();
	const double start = view.front( a.d );
	a.from = a.prev = start != 0.0 ? view.q + a.d * start : view.q;
	a.T = gmVector3( 1.0, 1.0, 1.0 );
	a.k = 1.0;  a.code = thin::START;  a.len = 0;
	if( spread ){
		a.df.valid = true;
		a.df.ox = a.df.oy = a.from;
		const LampCam& c = *view.c;
		const double at = c.radius > 0.0 ? -c.focus / c.wr : 1.0;
		gmVector3 rx = raw + gmVector3( c.U.x, c.U.y, c.U.z ) * ( c.ru * STEP * at ), ry = raw + gmVector3( c.Vv.x, c.Vv.y, c.Vv.z ) * ( c.rv * STEP * at );
		if( c.distort != 0.0 ){ rx = view.along( fx + STEP, fy );  ry = view.along( fx, fy + STEP ); }		// (each through its own bent film point)
		a.df.dx = rx / rx.length();  a.df.dy = ry / ry.length();
		if( start != 0.0 ){ a.df.ox = view.q + a.df.dx * start;  a.df.oy = view.q + a.df.dy * start; }
	}
	if( beerOn ) glassAroundEye( a.from, time, a.in );
	for( uint64_t rays = 1; ; rays++ ){
		const double t0 = a.len ? gmEPSILON : 0.0;
		ray_t ray;
		ray.set_origin( a.from );
		ray.set_dir( a.d );
		hit_t hit;
		surface_t* s = checkIntersections( ray, t0, inf, hit, time );
		const gmVector3 d = ray.get_dir_norm();
		double t = s ? hit.getT() : inf, tl;
		bool front = false, on = false;
		::Light* lit = tracedLights.empty() ? nullptr : nearestLight( a.from, d, t0, t, tl, front );
		if( lit ) t = tl;
		a.lamp = lit;
		if( a.code & thin::BENT ) for( ::Light* k : lightsInScene )		// (path.cc: the camera sees one only after a mirroring or a refraction)
			if( k->stops() && !( fireOnce && k->forFire ) && k->hitBy( a.prev, d, tl ) && tl > a.gone && tl - a.gone < t && k->emitsToward( a.prev ) ){ a.lamp = lit = k;  front = false;  t = tl - a.gone; }
		const bool whole = !only || a.code == only;		// (else on its way still)
		auto last = [&]( double at[4] ){ for( int k = 0; k < 4; k++ ) at[k] = a.in.n ? a.lane[k] * beer( a.in.top(), t, lanes->lam[k] )[0] : a.lane[k]; };
		if( mediaOn && !spread && lampImageScatters( a.from, d, t ) ){}		// (as in Scene::glassWays; the marks look past it)
		else if( lit || !s ){
			gmVector3 E;
			if( lit ){
				const double cone = front && a.len ? lit->spotToward( -d ) : 0.0;
				double at[4];
				if( cone > 0.0 && lanes ){ last( at );  E = lanes->of( at, gmVector3(), lit, cone ); }
				else if( cone > 0.0 ) E = mul( lampRadianceOf( lit ), a.in.n ? mul( a.T, beer( a.in.top(), t, 0.0 ) ) : a.T ) * cone;
			}
			else if( env && a.len ) E = lanes ? lanes->of( a.lane, env->Le( d ) ) : mul( env->Le( d ), a.T );
			if( whole ) ended( a, E, t, !lit );
		}
		else{
			material* m = s->getMaterial();
			gmVector3 nn = hit.getNormal(), gface;
			nn.normalize();
			double at[4];
			if( whole && a.len && lampImageGlow( s ) && dot( nn, d ) < 0.0 && lanes ){ last( at );  ended( a, lanes->of( at, m->getEmission() ), t, false ); }
			else if( whole && a.len && lampImageGlow( s ) && dot( nn, d ) < 0.0 )
				ended( a, mul( m->getEmission(), a.in.n ? mul( a.T, beer( a.in.top(), t, 0.0 ) ) : a.T ), t, false );
			else if( whole && ( only || !lampThinGoes( s ) ) ) ended( a, gmVector3(), t, false );		// (nothing here; a lamp's image may still be near)
			if( lampThinGoes( s ) && ( only ? a.len < steps : a.len < thin::STEPS - 1 ) && a.len + 1 < settings.vertexLimit() ){		// (path.cc lastVertex: there the camera's end)
				const gmVector3 p = ray.get_p();
				const bool sheet = m->isThinWalled(), blended = glassFace( hit, nn, nn, gface ), entering = dot( d, gface ) < 0.0;
				const double sg = dot( d, nn ) < 0.0 ? 1.0 : -1.0;
				nn = nn * sg;
				if( surface_t* g = !sheet && !entering ? s : a.in.n ? a.in.top() : nullptr ){
					a.T = mul( a.T, beer( g, t, 0.0 ) );
					if( lanes ) for( int k = 0; k < 4; k++ ) a.lane[k] *= beer( g, t, lanes->lam[k] )[0];
				}
				// path.cc's glass: the reflectance R, a colour's, and the chance F where one way is picked
				const double ior = m->getRefractIndex(), eta = entering ? 1.0 / ior : ior, ci = std::min( 1.0, -dot( d, nn ) ), s2 = eta * eta * std::max( 0.0, 1.0 - ci * ci );
				double F = 1.0, ct = 0.0;
				if( s2 < 1.0 ){
					ct = sqrt( 1.0 - s2 );
					const double rs = ( eta * ci - ct ) / ( eta * ci + ct ), rp = ( ci - eta * ct ) / ( ci + eta * ct );
					F = 0.5 * ( rs * rs + rp * rp );
				}
				const gmVector3 one( 1.0, 1.0, 1.0 );
				gmVector3 R = one * F;
				const bool film = !sheet && m->hasThinFilm(), coloured = sheet || ( film && s2 < 1.0 );
				if( coloured ){
					const double n1 = entering ? 1.0 : ior, n3 = entering ? ior : 1.0;
					R = sheet ? shellReflectance( s, m, p, ci, time ) : filmAt( s, m, p, time, n1, gmVector3( n3, n3, n3 ), gmVector3( 0, 0, 0 ) ).R( ci );
					F = mrt::split::pickChance( mean3( R ) );
				}
				texfilter::Footprint fp;
				gmVector3 dndx, dndy;
				if( a.df.valid ){
					fp = texfilter::footprint( a.df, p, texfilter::planeNormal( hit, p ) );
					texfilter::normalDerivs( hit, p, fp, dndx, dndy );
				}
				auto goOn = [&]( bool mirrored, ThinWay& b ) -> bool {
					if( only && ( ( only >> ( steps - 1 - a.len ) ) & 1 ) != (thin::Code)mirrored ) return false;
					b = a;
					b.T = mul( a.T, mirrored ? R : one - R );
					if( lanes ) for( int k = 0; k < 4; k++ ){		// (path.cc goOn: a film's by each lane's own part)
						const double r = coloured ? spectral::reflectance( R, lanes->lam[k] )[0] : F;
						b.lane[k] = a.lane[k] * ( mirrored ? r : 1.0 - r );
					}
					const double light = max3( b.T ), part = mirrored ? F : 1.0 - F, k1 = a.k * part;
					if( !( light > ( only ? 0.0 : lampthin::LEAST ) ) || !( k1 > 0.0 ) ) return false;
					b.k = a.len < mrt::split::LONG ? a.k * mrt::split::chance( light / a.k, a.len ) : k1 * mrt::split::chance( light / k1, a.len );
					b.code = thin::step( a.code, mirrored, sheet, film );
					b.len = a.len + 1;
					b.from = p;
					b.df = RayDiff();
					if( !b.code ) return false;
					if( !mirrored && sheet ){		// straight on: the two rays beside it go on as they were
						b.gone = a.gone + t;
						if( fp.valid ){ b.df = a.df;  b.df.ox = p + fp.dpdx;  b.df.oy = p + fp.dpdy; }
						return true;
					}
					b.prev = p;
					b.gone = 0.0;
					b.d = mirrored ? d + nn * ( 2.0 * ci ) : d * eta + nn * ( eta * ci - ct );
					const double l = b.d.length();
					if( !( l > gmEPSILON ) ) return false;
					b.d = b.d / l;
					if( blended && !mrt::lamp::glassWay( mirrored, dot( d, gface ), dot( b.d, gface ) ) ) return false;
					if( fp.valid ) b.df = texfilter::transfer( a.df, p, fp, nn, dndx * sg, dndy * sg, [&]( const gmVector3& dd, const gmVector3& nv, gmVector3& out ){
						const double x = std::min( 1.0, -dot( dd, nv ) );
						if( mirrored ){ out = dd + nv * ( 2.0 * x );  return true; }
						const double y = eta * eta * std::max( 0.0, 1.0 - x * x );
						if( y >= 1.0 ) return false;
						out = dd * eta + nv * ( eta * x - sqrt( 1.0 - y ) );
						return true;
					} );
					if( beerOn && !mirrored ){ if( entering ) b.in.enter( s );  else b.in.leave( s ); }
					return true;
				};
				ThinWay r, q;
				const bool gr = goOn( true, r ), gq = ( sheet || s2 < 1.0 ) && goOn( false, q );
				if( gr && gq ){
					const bool first = max3( r.T ) <= max3( q.T );
					if( n < 64 ) wait[n++] = first ? q : r;
					a = first ? r : q;
				}
				else if( gr || gq ) a = gr ? r : q;
				on = gr || gq;
			}
		}
		if( on ) continue;
		if( !n ) return rays;
		a = wait[--n];
	}
}

// the offset on the film, pixels, from a way's point to where the middle of light l is seen by it, and the image's half width and height; area: in
//  pixels, 1 at the most; xx, xy, yy: (u, v) from the middle is in the image if xx u u + 2 xy u v + yy v v <= 1.
//  false: it does not say (no differentials, or the light lies aside or behind)
struct ThinImage {
	double x, y, rx, ry, area, xx, xy, yy;
	// does it meet the square of half size h whose middle is (u, v) from its own? (Its box alone does not say: near a fold it is a thin slanted line)
	bool meets( double u, double v, double h ) const {
		const double x0 = u - h, x1 = u + h, y0 = v - h, y1 = v + h;
		if( x0 <= 0.0 && x1 >= 0.0 && y0 <= 0.0 && y1 >= 0.0 ) return true;
		auto in = [&]( double p, double q ){ return xx * p * p + 2.0 * xy * p * q + yy * q * q <= 1.0; };
		auto to = []( double lo, double hi, double w ){ return std::min( hi, std::max( lo, w ) ); };		// (on each edge the least of the form)
		return in( x0, to( y0, y1, -xy * x0 / yy ) ) || in( x1, to( y0, y1, -xy * x1 / yy ) ) || in( to( x0, x1, -xy * y0 / xx ), y0 ) || in( to( x0, x1, -xy * y1 / xx ), y1 );
	}
};
static bool thinImage( const gmVector3& from, const gmVector3& d, const RayDiff& df, const lampthin::Light& l, double t, bool sky, ThinImage& im ){
	if( !df.valid ) return false;
	gmVector3 e, jx, jy;
	if( l.far ){
		const double co = dot( d, l.at );
		if( !sky || co < 0.2 ) return false;
		e = l.at / co - d;
		jx = ( df.dx - d ) / STEP;  jy = ( df.dy - d ) / STEP;
	}
	else{
		const double D = dot( l.at - from, d );
		if( !( D > l.r ) || t < D - 2.0 * l.r ) return false;		// (behind, or something stands before it)
		e = l.at - from - d * D;
		jx = ( df.ox - from + ( df.dx - d ) * D ) / STEP;  jy = ( df.oy - from + ( df.dy - d ) * D ) / STEP;
	}
	jx = jx - d * dot( jx, d );  jy = jy - d * dot( jy, d );
	const double xx = dot( jx, jx ), yy = dot( jy, jy ), xy = dot( jx, jy ), det = xx * yy - xy * xy;
	if( !( det > 1e-12 * xx * yy ) || !( det > 0.0 ) ) return false;
	const double ex = dot( e, jx ), ey = dot( e, jy );
	im.x = ( yy * ex - xy * ey ) / det;  im.y = ( xx * ey - xy * ex ) / det;
	im.rx = l.r * sqrt( yy / det );  im.ry = l.r * sqrt( xx / det );
	im.area = std::min( 1.0, M_PI * l.r * l.r / sqrt( det ) );
	const double rr = l.r * l.r;
	im.xx = xx / rr;  im.xy = xy / rr;  im.yy = yy / rr;
	return std::isfinite( im.x ) && std::isfinite( im.y );
}

// a square to look in; code 0: by all ways. (gx, gy): the middle of light `light`'s image as the larger cell saw it, rx, ry its size, T, k that way's
struct ThinCell { int px, py;  double x, y, size;  int level, hops, light;  thin::Code code;  double gx, gy, rx, ry, T, k; };

// the marks from pixel (px, py), into out (with their pixels: an image may be followed into another)
uint64_t Scene::thinMarks( const ThinView& view, int px, int py, std::vector<thin::Leaf>& out ){
	const lampthin::Table& T = lampThin;
	static thread_local std::vector<ThinCell> todo;
	static thread_local std::unordered_set<uint64_t> been;
	todo.clear();
	if( been.bucket_count() > 4096 ) std::unordered_set<uint64_t>().swap( been );		// (clear() goes through them all)
	else been.clear();
	uint64_t rays = 0;
	const int base = view.alone ? lampthin::BASE_VIEW : lampthin::BASE;
	const double s0 = 1.0 / base, white = T.white * std::max( 1, T.views );		// (a view's find is one of so many)
	const int away = view.alone ? 0 : lampthin::AWAY;
	// a cell to look in, each once, a first one once a hop. (Two of one hash: one is left out, and the camera has its light)
	//  Not further off than AWAY pixels: one image may cover many, and each of them looks for itself
	auto ask = [&]( const ThinCell& c ){
		if( c.px < 0 || c.py < 0 || c.px >= T.w || c.py >= T.h || std::abs( c.px - px ) > away || std::abs( c.py - py ) > away ) return false;
		uint64_t h = (uint64_t)c.py * T.w + c.px;
		for( uint64_t v : { (uint64_t)( c.x * 32768.0 ) << 32 | (uint64_t)( c.y * 32768.0 ), (uint64_t)c.code, (uint64_t)c.light << 16 | (uint64_t)c.level << 8 | (uint64_t)( c.level == 1 ? c.hops : 0 ) } ){
			h = ( h ^ v ) * 0x9E3779B97F4A7C15ULL;
			h ^= h >> 32;
		}
		const bool first = been.insert( h ).second;
		if( first ) todo.push_back( c );
		return first;
	};
	auto mark = [&]( const ThinCell& c, thin::Code code, double light, double Le, double k ){
		const double most = std::min( (double)lampthin::MANY, std::max( (double)lampthin::FEW, light * Le / white * c.size * c.size ) );		// (no find over white)
		const int side = (int)ceil( sqrt( most ) );
		out.push_back( { code, (float)c.x, (float)c.y, (float)c.size, (float)( side * side / ( c.size * c.size ) ), (float)k, c.py * T.w + c.px } );
	};
	// what a look at (u, v) of cell c by way a says of the lights. true: the way is there
	auto test = [&]( const ThinCell& c, double u, double v, const ThinWay& a, double t, bool sky ){
		if( !thin::sought( a.code ) ) return;
		const double light = max3( a.T ), h = 0.5 * c.size;
		for( int i = c.light < 0 ? 0 : c.light; i < ( c.light < 0 ? (int)T.lights.size() : c.light + 1 ); i++ ){
			const lampthin::Light& l = T.lights[i];
			ThinImage im;
			if( !thinImage( a.from, a.d, a.df, l, t, sky, im ) ) continue;
			// (not worth it: so dim that no camera path's find is a dot, or that the pixel hardly has it)
			if( light * l.Le * im.area < T.white * lampthin::DIM || light * l.Le <= T.white * T.n * a.k ) continue;
			const double gx = u + im.x, gy = v + im.y;
			ThinCell to = { c.px, c.py, c.x, c.y, c.size, c.level, c.hops, i, a.code, gx, gy, im.rx, im.ry, light, a.k };
			if( fabs( gx - c.x - h ) > h * ( 1.0 + lampthin::MARGIN ) + im.rx || fabs( gy - c.y - h ) > h * ( 1.0 + lampthin::MARGIN ) + im.ry ){
				// beside the cell: looked for where it lies, in a cell of this size there (lamp_thin.h (1))
				if( c.hops >= ( c.level > 1 ? lampthin::HOPS_FINE : lampthin::HOPS ) || fabs( im.x ) > lampthin::REACH || fabs( im.y ) > lampthin::REACH ) continue;
				const int qx = c.px + (int)floor( gx ), qy = c.py + (int)floor( gy );
				to.px = qx;  to.py = qy;  to.gx = gx - floor( gx );  to.gy = gy - floor( gy );
				const double most = 1.0 / c.size - 1.0;		// (sizes are powers of two: exact. gx may round to 1)
				to.x = std::min( most, floor( to.gx / c.size ) ) * c.size;  to.y = std::min( most, floor( to.gy / c.size ) ) * c.size;
				to.hops++;
				if( ask( to ) ) counts.followed.fetch_add( 1, std::memory_order_relaxed );
				continue;
			}
			if( !im.meets( c.x + h - gx, c.y + h - gy, h * ( 1.0 + lampthin::MARGIN ) ) ) continue;
			if( c.level < lampthin::LEVELS && c.size * c.size * lampthin::FILL > im.area ){
				to.level++;  to.size = 0.25 * c.size;
				for( int q = 0; q < 16; q++ ){
					to.x = c.x + ( q % 4 ) * to.size;  to.y = c.y + ( q / 4 ) * to.size;
					ask( to );
				}
			}
			else{
				mark( c, a.code, light, l.Le, a.k );
				// an image may be a bent arc, and one look says where its middle is on a straight one: so the eight cells round a mark, too (4)
				for( int q = 0; q < 9; q++ ){
					if( q == 4 ) continue;
					to.x = c.x + ( q % 3 - 1 ) * c.size;  to.y = c.y + ( q / 3 - 1 ) * c.size;
					const int ox = (int)floor( to.x ), oy = (int)floor( to.y );
					if( ( ox || oy ) && im.area >= 1.0 ) continue;		// (so large: the next pixel's own first looks find it)
					to.px = c.px + ox;  to.py = c.py + oy;
					to.x -= ox;  to.y -= oy;
					to.gx = gx - ox;  to.gy = gy - oy;
					ask( to );
				}
			}
		}
	};
	for( int q = 0; q < base * base; q++ ){
		const ThinCell c = { px, py, ( q % base ) * s0, ( q / base ) * s0, s0, 1, 0, -1, 0, 0, 0, 0, 0, 0, 0 };
		const double u = c.x + ( 0.25 + 0.5 * randDouble() ) * s0, v = c.y + ( 0.25 + 0.5 * randDouble() ) * s0;
		rays += thinWays( view, px + u, py + v, true, 0, [&]( const ThinWay& a, const gmVector3&, double t, bool sky ){ test( c, u, v, a, t, sky ); } );
	}
	for( int each = 0; !todo.empty() && each < 1 << 16; each++ ){		// (an end, whatever the scene)
		const ThinCell c = todo.back();
		todo.pop_back();
		bool there = false;
		for( int look = 0; look < 2 && !there; look++ ){
			double u, v;
			if( look ){ u = c.x + randDouble() * c.size;  v = c.y + randDouble() * c.size; }
			else{		// nearest the image, a little off, and in the cell
				u = std::min( c.x + 0.95 * c.size, std::max( c.x + 0.05 * c.size, c.gx + ( randDouble() - 0.5 ) * std::min( c.rx, 0.1 * c.size ) ) );
				v = std::min( c.y + 0.95 * c.size, std::max( c.y + 0.05 * c.size, c.gy + ( randDouble() - 0.5 ) * std::min( c.ry, 0.1 * c.size ) ) );
			}
			rays += thinWays( view, c.px + u, c.py + v, true, c.code, [&]( const ThinWay& a, const gmVector3&, double t, bool sky ){
				ThinImage im;
				if( there || !thinImage( a.from, a.d, a.df, T.lights[c.light], t, sky, im ) ) return;
				there = true;
				test( c, u, v, a, t, sky );
			} );
		}
		const double h = 0.5 * c.size;
		if( !there && c.level > 1 && fabs( c.gx - c.x - h ) <= h + c.rx && fabs( c.gy - c.y - h ) <= h + c.ry ){		// (3)
			mark( c, c.code, c.T, T.lights[c.light].Le, c.k );
			counts.guessed.fetch_add( 1, std::memory_order_relaxed );
		}
	}
	return rays;
}

// the points of one mark, their light into `sum`; what the glare turns goes to `turned`
//  own: the `marks` marks of its pixel
uint64_t Scene::thinPoints( const ThinView& view, const thin::Leaf* own, int marks, const thin::Leaf& l, gmVector3& sum, LampPicture& turned ){
	const lampthin::Table& T = lampThin;
	const double views = std::max( 1, T.views );
	const int px = l.pixel % T.w, py = l.pixel / T.w;
	const int side = std::max( 1, (int)lround( l.size * sqrt( (double)l.P ) ) );
	uint64_t rays = 0;
	double light = 0.0;
	lampimage::Turned did;
	LampSeen at;
	auto in = [&]( float from, int i ){		// a place in the mark: in the pixel by the same floats that share() reads
		const float u = (float)( from + ( i + randDouble() ) / side * l.size );
		return std::min( std::max( u, from ), std::nextafter( from + l.size, 0.0f ) );
	};
	for( int q = 0; q < side * side; q++ ){
		const float u = in( l.x, q % side ), v = in( l.y, q / side );
		float P;
		const float part = thin::share( own, marks, l.code, u, v, (float)( T.n / views ), P );
		if( !( part > 0.0f ) ) continue;		// (never: it lies in its own mark)
		double lens = 1.0;
		// mrt-211: a view's lens point is from the whole lens, the camera's from the part that the cat's eye leaves this film point
		const double cat = view.c->catEye > 0.0 ? mrt::lamp::catShare( *view.c, mrt::mnee::d3( view.q[0], view.q[1], view.q[2] ), px + (double)u, py + (double)v ) : 1.0;
		if( !( cat > 0.0 ) ) continue;		// (no ray of the camera's either)
		if( T.sees ){
			gmVector3 d = view.along( px + (double)u, py + (double)v );
			d = d / d.length();
			const LampCam& c = *view.c;
			const double cf = -( d[0] * c.W.x + d[1] * c.W.y + d[2] * c.W.z );
			if( !( cf > c.least ) ) continue;
			if( c.lens == mrt::lamp::LENS_TRACED ) lens = c.gain * c.ru * c.rv * cf * cf * cf * cf / ( c.wr * c.wr );		// (lamp.h lensDensity: a traced lens's over a thin one's)
			else if( c.distort != 0.0 ) lens = 1.0 / mrt::lamp::bentShare( c, mrt::mnee::d3( view.q[0], view.q[1], view.q[2] ), mrt::mnee::d3( d[0], d[1], d[2] ) );		// (lampSees has it for a lamp path's light; a mark's points are even over the film)
			double dist = std::numeric_limits<double>::infinity();
			lampSees( c, camMotion.glassAt( lamp.lens, view.time ), view.q + d, view.q, -d, at, dist, view.time, nullptr, &lamp.glare );
			if( !at.n ) continue;		// (the lens stops it: the camera has no such ray)
		}
		const ThinLanes four( *this, spectralOn ? randDouble() : 0.0 );
		rays += thinWays( view, px + (double)u, py + (double)v, false, l.code, [&]( const ThinWay& a, const gmVector3& E, double, bool sky ){
			if( !( max3( E ) > 0.0 ) || ( view.alone && !thinListed( a.lamp, sky, a.d ) ) ) return;
			gmVector3 e = E * ( (double)part / ( P * views ) );
			if( !T.sees && cat != 1.0 ) e = e * cat;
			light += mean3( E ) * cat / ( P * views );
			counts.hits.fetch_add( 1, std::memory_order_relaxed );
			if( T.sees ){
				for( int i = 0; i < at.n; i++ ){
					const gmVector3 s = mul( e, at.c[i] ) * lens;
					const double rgb[3] = { s[0], s[1], s[2] };
					turned.add( (size_t)at.fx[i] + (size_t)at.fy[i] * T.w, rgb, lampImages.turnUnit );
				}
				return;
			}
			if( !T.turn ){ sum += e;  return; }
			sum += e * ( 1.0 - lamp.glare.share );
			const gmVector3 d = view.along( px + (double)u, py + (double)v );		// (a.d is the way's end; the turn is about its start)
			lampImageTurn( view.q, d / d.length(), view.time, e, turned, did );
		}, spectralOn ? &four : nullptr );
	}
	counts.points.fetch_add( (uint64_t)side * side, std::memory_order_relaxed );
	lampimage::addTo( counts.byPoints, light );
	return rays;
}

// the marks from l[from] on by pixel and code; one that several looks made, once, with the most points
static void thinTidy( std::vector<thin::Leaf>& l, size_t from ){
	std::sort( l.begin() + from, l.end(), []( const thin::Leaf& a, const thin::Leaf& b ){
		if( a.pixel != b.pixel ) return a.pixel < b.pixel;
		if( a.code != b.code ) return a.code < b.code;
		if( a.size != b.size ) return a.size < b.size;
		if( a.x != b.x ) return a.x < b.x;
		if( a.y != b.y ) return a.y < b.y;
		if( a.P != b.P ) return a.P > b.P;
		return a.k > b.k; } );
	l.erase( std::unique( l.begin() + from, l.end(), []( const thin::Leaf& a, const thin::Leaf& b ){
		return a.pixel == b.pixel && a.code == b.code && a.size == b.size && a.x == b.x && a.y == b.y; } ), l.end() );
}

// is what a way met at its end one of the lights that are looked for? (Table::views: the two makers share those alone)
bool Scene::thinListed( const ::Light* lamp, bool sky, const gmVector3& d ) const {
	for( const lampthin::Light& l : lampThin.lights ) if( l.far ? sky && dot( d, l.at ) >= cos( l.r ) : lamp && l.lamp == lamp ) return true;
	return false;
}

// one pixel's views (lamp_thin.h): for each its marks and their points
uint64_t Scene::thinViews( int px, int py, uint64_t seed, gmVector3& sum, LampPicture& turned ){
	const lampthin::Table& T = lampThin;
	const uint64_t pixel = (uint64_t)py * T.w + px;
	static thread_local std::vector<thin::Leaf> own;
	uint64_t rays = 0;
	rngSeed( seed, pixel );
	const double r0 = randDouble(), r1 = randDouble(), r2 = randDouble();
	auto even = []( double r, int j, double step ){ const double x = r + j * step;  return std::min( x - floor( x ), 1.0 - 1e-16 ); };		// (one lattice, shifted: evenly spread)
	for( int j = 0; j < T.views; j++ ){
		ThinView view( *this, even( r2, j, 0.5497004779019703 ) );
		if( view.c->radius > 0.0 ){ const mrt::mnee::D3 q = mrt::lamp::lensPoint( *view.c, even( r0, j, 0.8191725133961645 ), even( r1, j, 0.6710436067037893 ) );  view.q = gmVector3( q.x, q.y, q.z ); }
		view.alone = true;
		const RngState mine = tlsRng;
		rngSeed( T.seed, pixel );		// (the same for every view and for the camera: the marks are a function of the view)
		own.clear();
		const uint64_t looked = thinMarks( view, px, py, own );
		counts.markRays.fetch_add( looked, std::memory_order_relaxed );
		thinTidy( own, 0 );
		tlsRng = mine;
		for( const thin::Leaf& l : own ) rays += thinPoints( view, own.data(), (int)own.size(), l, sum, turned );
	}
	return rays;
}

// the marks and what their points bring, before the first camera sample; for both renderers
void Scene::buildLampThin( double samples, uint64_t seed, int threads, double focus ){
	lampThin = lampthin::Table();
	if( !settings.lampImages || !lamp.on || ( spectralOn && !imageLanes ) ) return;
	bool any = false;
	for( surface_t* s : surfacesInScene ) any = any || ( lampThinGoes( s ) && ( s->getMaterial()->isThinWalled() || s->getMaterial()->hasThinFilm() ) );
	if( !any ) return;
	const LampCam& c = lamp.cam;
	const char* e = getenv( "MRT_POINT_THIN" );
	const char* why = e && e[0] == '0' ? "MRT_POINT_THIN=0" : spectralOn && ( c.lens == mrt::lamp::LENS_TRACED || c.turn & mrt::lamp::TURN_DIFFRACT ) ? "not with a traced lens or diffraction and spectra"
		: anythingMoves() && !lampThinMoves ? "not with motion" : ( c.lens == mrt::lamp::LENS_TRACED || c.radius > 0.0 ) && !lampThinMoves ? "not with a lens"
		: c.turn & mrt::lamp::TURN_DIFFRACT && !lampThinMoves ? "not with diffraction" : nullptr;
	if( why ){ cerr << "lamp images, sheets and films: off (" << why << ")" << endl;  return; }
	const auto t0 = std::chrono::steady_clock::now();
	lampthin::Table& T = lampThin;
	T.n = samples;
	T.sees = c.lens == mrt::lamp::LENS_TRACED || c.turn & mrt::lamp::TURN_DIFFRACT;
	T.turn = c.turn != 0;
	T.focus = focus > 0.0 ? focus : std::max( 1.0, 1e6 * c.radius );		// (0: at infinity)
	const char* views = getenv( "MRT_THIN_VIEWS" );
	if( c.radius > 0.0 || anythingMoves() ) T.views = views ? std::max( 1, atoi( views ) ) : std::max( lampthin::VIEWS_LEAST, (int)lround( samples * lampthin::VIEWS ) );
	T.seed = seed ^ 0x3C6EF372FE94F82BULL;
	T.w = c.w;  T.h = c.h;
	T.white = lampimage::LIMIT * pow( 2.0, -settings.exposure );
	// the lights whose one find, all of it in a pixel's one sample, would be over the limit
	int wide = 0;
	if( env ) wide = env->brightSpots( T.white * samples, lampthin::WIDE, T.lights );
	double top = env ? env->top() : 0.0;
	for( size_t i = 0; i < lamp.lights.size(); i++ ){
		if( !lamp.lights[i]->isTraced() ) continue;		// (`geometry off`)
		const double Le = max3( lampRadianceOf( lamp.lights[i] ) );
		top = std::max( top, Le );
		if( !( Le > T.white * samples ) ) continue;
		gmVector3 lo( 1e300, 1e300, 1e300 ), hi( -1e300, -1e300, -1e300 );
		for( int q = 0; q < 64; q++ ){
			gmVector3 n;
			double area;
			const gmVector3 p = lamp.lights[i]->surfacePoint( ( q % 8 ) / 7.0, ( q / 8 ) / 7.0, n, area );
			for( int a = 0; a < 3; a++ ){ lo[a] = std::min( lo[a], p[a] );  hi[a] = std::max( hi[a], p[a] ); }
		}
		T.lights.push_back( { false, ( lo + hi ) * 0.5, ( hi - lo ).length() * 0.5, Le, lamp.lights[i] } );
	}
	for( surface_t* s : surfacesInScene ) if( lampImageGlow( s ) ) top = std::max( top, max3( s->getMaterial()->getEmission() ) );
	std::stable_sort( T.lights.begin(), T.lights.end(), []( const lampthin::Light& x, const lampthin::Light& y ){ return x.Le > y.Le; } );
	const size_t all = T.lights.size();
	if( all > (size_t)lampthin::LIGHTS ) T.lights.resize( lampthin::LIGHTS );
	if( T.lights.empty() ){ cerr << "lamp images, sheets and films: off (no light so small and bright that a camera path's find is over " << T.white << ")" << endl;  return; }
	// lampImageTurn's numbers, where lamp_image.h's own points are off
	if( !lampImages.on ){ lampImages.white = T.white;  lampImages.turnUnit = top * std::ldexp( 1.0, -53 ); }
	struct Own {		// with --gpu: the CPU's accelerator, as in buildLampImages
		Accel*& a;
		bool made;
		~Own(){ if( made ){ delete a;  a = NULL; } }
	} own = { accel, !accel };
	if( own.made ) accel = makeAccel( defaultAccelName(), *getSurfaceList() );
	T.threads = threads = std::max( 1, threads );
	auto byAll = [&]( const std::function<void( int )>& work ){
		const RngState mine = tlsRng;
		std::vector<std::thread> others;
		for( int i = 1; i < threads; i++ ) others.emplace_back( work, i );
		work( 0 );
		for( std::thread& t : others ) t.join();
		tlsRng = mine;
	};
	counts.byCamera = counts.byPoints = 0.0;
	counts.again = counts.finds = counts.hits = counts.markRays = counts.pointRays = counts.points = counts.followed = counts.guessed = 0;
	if( T.views ){
		const int times = anythingMoves() ? 9 : 1;
		T.cover = filmCover( *getSurfaceList(), lampThinGoes, c, c.lens == mrt::lamp::LENS_TRACED ? T.focus : c.focus, camMotion, times, [&]( const std::function<void()>& work ){ byAll( [&]( int ){ work(); } ); } );
		T.picture.assign( (size_t)T.w * T.h, gmVector3() );
		LampPicture turned;
		turned.reset( T.turn || T.sees ? T.picture.size() : 0 );
		std::atomic<int> row( 0 );
		std::atomic<size_t> pixels( 0 );
		byAll( [&]( int ){
			uint64_t rays = 0;
			size_t looked = 0;
			for( int y; ( y = row.fetch_add( 1 ) ) < T.h; ) for( int x = 0; x < T.w; x++ ) if( const size_t i = (size_t)y * T.w + x; T.cover[i] ){
				looked++;
				rays += thinViews( x, y, seed ^ 0xA54FF53A5F1D36F1ULL, T.picture[i], turned );
			}
			counts.pointRays += rays;
			pixels += looked;
		} );
		if( T.turn || T.sees ) for( size_t i = 0; i < T.picture.size(); i++ ) T.picture[i] += gmVector3( turned.at( i, 0 ), turned.at( i, 1 ), turned.at( i, 2 ) ) * lampImages.turnUnit;
		T.on = true;
		cerr << "lamp images, sheets and films: " << T.lights.size() << " of " << all + wide << " small bright lights looked for (" << wide << " wider than " << lampthin::WIDE << " rad), "
			<< ( c.radius > 0.0 ? "each view by a lens point and a time of its own: " : "each view at a time of its own: " ) << T.views << " view(s) in each of " << pixels << " pixels, "
			<< counts.markRays << " rays for their marks, " << counts.points << " points, " << counts.pointRays << " rays, "
			<< std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;
		return;
	}
	std::vector<std::vector<thin::Leaf>> found( threads );
	const ThinView still( *this, 0.0 );
	std::atomic<int> next( 0 );
	std::atomic<size_t> many( 0 );
	byAll( [&]( int me ){
		uint64_t rays = 0;
		for( int y; many <= lampthin::MOST && ( y = next.fetch_add( 1 ) ) < T.h; ){
			const size_t had = found[me].size();
			for( int x = 0; x < T.w; x++ ){
				rngSeed( seed ^ 0x3C6EF372FE94F82BULL, (uint64_t)y * T.w + x );
				rays += thinMarks( still, x, y, found[me] );
			}
			thinTidy( found[me], had );
			many += found[me].size() - had;
		}
		counts.markRays += rays;
	} );
	// (the count is the same for any number of threads, so this is too)
	if( many > lampthin::MOST ){ cerr << "lamp images, sheets and films: off (over " << lampthin::MOST << " marks)" << endl;  return; }
	for( std::vector<thin::Leaf>& f : found ){ T.leaves.insert( T.leaves.end(), f.begin(), f.end() );  std::vector<thin::Leaf>().swap( f ); }
	thinTidy( T.leaves, 0 );		// (by pixel and code. So no order of the threads shows)
	T.leaves.shrink_to_fit();
	T.at.assign( (size_t)T.w * T.h + 1, 0 );
	for( const thin::Leaf& l : T.leaves ) T.at[l.pixel + 1]++;
	for( size_t i = 1; i < T.at.size(); i++ ) T.at[i] += T.at[i - 1];
	const auto t1 = std::chrono::steady_clock::now();
	cerr << "lamp images, sheets and films: " << T.lights.size() << " of " << all + wide << " small bright lights looked for (" << wide << " wider than " << lampthin::WIDE << " rad), "
		<< T.leaves.size() << " marks (" << counts.guessed << " by a larger cell's word), " << counts.followed << " images followed to their place, " << counts.markRays << " rays, "
		<< std::chrono::duration<double>( t1 - t0 ).count() << " s" << endl;
	if( T.leaves.empty() ) return;
	// the points
	T.picture.assign( (size_t)T.w * T.h, gmVector3() );
	LampPicture turned;
	turned.reset( T.turn ? T.picture.size() : 0 );
	next = 0;
	byAll( [&]( int ){
		uint64_t rays = 0;
		for( int y; ( y = next.fetch_add( 1 ) ) < T.h; )
			for( unsigned i = T.at[(size_t)y * T.w]; i < T.at[( (size_t)y + 1 ) * T.w]; i++ ){
				rngSeed( seed ^ 0xA54FF53A5F1D36F1ULL, i );
				rays += thinPoints( still, &T.leaves[T.at[T.leaves[i].pixel]], (int)( T.at[T.leaves[i].pixel + 1] - T.at[T.leaves[i].pixel] ), T.leaves[i], T.picture[T.leaves[i].pixel], turned );
			}
		counts.pointRays += rays;
	} );
	if( T.turn ) for( size_t i = 0; i < T.picture.size(); i++ ) T.picture[i] += gmVector3( turned.at( i, 0 ), turned.at( i, 1 ), turned.at( i, 2 ) ) * lampImages.turnUnit;
	T.on = true;
	cerr << "lamp images, sheets and films: " << counts.points << " points, " << counts.pointRays << " rays, "
		<< std::chrono::duration<double>( std::chrono::steady_clock::now() - t1 ).count() << " s" << endl;
}

// Table::views: the points' part of what the camera found by way `code`; the marks of that very view, made now. (x, y): the sample's film point
//  byRay: the film point is read off the ray, not (x, y): the card's rays, in floats, are a little beside the sample's own
double Scene::lampThinPart( const gmVector3& from, const gmVector3& camDir, double time, thin::Code code, double x, double y, bool byRay ){
	const lampthin::Table& T = lampThin;
	ThinView view( *this, time );
	if( !view.of( from, camDir ) ) return 0.0;
	if( ( ( T.turn || T.sees || byRay ) && !lampFilmOf( *view.c, view.q, camDir, x, y ) ) || !( x >= 0.0 && y >= 0.0 && x < T.w && y < T.h ) ) return 0.0;
	const int px = (int)x, py = (int)y;
	if( !T.cover[(size_t)py * T.w + px] ) return 0.0;		// (no points there)
	static thread_local std::vector<thin::Leaf> own;
	own.clear();
	const RngState mine = tlsRng;
	rngSeed( T.seed, (uint64_t)py * T.w + px );
	thinMarks( view, px, py, own );
	tlsRng = mine;
	thinTidy( own, 0 );
	counts.again.fetch_add( 1, std::memory_order_relaxed );
	float P;
	const float part = own.empty() ? 0.0f : thin::share( own.data(), (int)own.size(), code, (float)( x - px ), (float)( y - py ), (float)( T.n / T.views ), P );
	if( !( part > 0.0f ) ) return 0.0;
	counts.finds.fetch_add( 1, std::memory_order_relaxed );
	return part;
}

void Scene::lampThinFinds( const std::vector<thin::Find>& finds, double clamp, std::vector<gmVector3>& picture ){
	if( finds.empty() ) return;
	const bool made = !accel;
	if( made ) accel = makeAccel( defaultAccelName(), *getSurfaceList() );
	std::vector<double> kept( finds.size() );
	std::atomic<size_t> next( 0 );
	auto work = [&](){
		for( size_t i; ( i = next.fetch_add( 1 ) ) < finds.size(); ){
			const thin::Find& f = finds[i];
			kept[i] = 1.0 - lampThinPart( gmVector3( f.from[0], f.from[1], f.from[2] ), gmVector3( f.dir[0], f.dir[1], f.dir[2] ), f.time, f.code, f.x, f.y, true );
		}
	};
	std::vector<std::thread> others;
	for( int i = 1; i < lampThin.threads; i++ ) others.emplace_back( work );
	work();
	for( std::thread& t : others ) t.join();
	for( size_t i = 0; i < finds.size(); i++ ){
		const thin::Find& f = finds[i];
		gmVector3 e = gmVector3( f.e[0], f.e[1], f.e[2] ) * kept[i];
		if( f.deep && clamp > 0.0 && max3( e ) > clamp ) e = e * ( clamp / max3( e ) );
		for( int k = 0; k < f.n; k++ ){
			const gmVector3 by( f.by[k][0], f.by[k][1], f.by[k][2] );
			picture[f.pixel[k]] += mul( e, by );
			if( kept[i] < 1.0 ) lampimage::addTo( counts.byCamera, mean3( mul( gmVector3( f.e[0], f.e[1], f.e[2] ), by ) ) );
		}
	}
	if( made ){ delete accel;  accel = NULL; }
}

// the camera's part of what it found by way `code`; light: what it brings, for the report
double Scene::lampThinWeight( const gmVector3& from, const gmVector3& camDir, double time, thin::Code code, double light, const ::Light* lampAt, bool sky, const gmVector3& endDir ){
	const lampthin::Table& T = lampThin;
	if( T.views ){
		const double part = thinListed( lampAt, sky, endDir ) ? lampThinPart( from, camDir, time, code, pixSamp.filmX, pixSamp.filmY ) : 0.0;
		if( part > 0.0 ) lampimage::addTo( counts.byCamera, light * pixSamp.glareW * pixSamp.share );
		return 1.0 - part;
	}
	double fx = pixSamp.filmX, fy = pixSamp.filmY;
	const LampCam& c = lamp.cam;
	if( T.turn ){		// (the glare may have turned the ray: another film point's)
		if( !lampFilmOf( c, from, camDir, fx, fy ) ) return 1.0;
	}
	if( !( fx >= 0.0 && fy >= 0.0 && fx < T.w && fy < T.h ) ) return 1.0;
	const int px = (int)fx, py = (int)fy;
	const size_t pixel = (size_t)py * T.w + px;
	const int n = (int)( T.at[pixel + 1] - T.at[pixel] );
	if( !n ) return 1.0;
	float P;
	const float part = thin::share( &T.leaves[T.at[pixel]], n, code, (float)( fx - px ), (float)( fy - py ), (float)T.n, P );
	if( !( part > 0.0f ) ) return 1.0;
	counts.finds.fetch_add( 1, std::memory_order_relaxed );
	lampimage::addTo( counts.byCamera, light * pixSamp.glareW * pixSamp.share );
	return 1.0 - (double)part;
}

void Scene::lampThinReport( void ){
	if( lampThin.on ) cerr << "lamp images, sheets and films: the light at the marks, unweighted: by the camera's paths " << counts.byCamera / lampThin.n << " (" << counts.finds
		<< " finds), by the points " << counts.byPoints << " (" << counts.hits << ")" << ( lampThin.sees ? ", in front of the lens" : "" ) << endl;
	if( lampThin.on && lampThin.views ) cerr << "lamp images, sheets and films: the marks of " << counts.again << " finds of the camera's made again" << endl;
}
