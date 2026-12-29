// lamp_reach.cc: where the light of a scene is needed (mrt-206; lamp_paths.h). Before a picture a look through the camera, so
//  that the lamp paths and the light samples of glowing surfaces are not spent on what it does not see: a town by the sea with
//  hills that glow a little for the haze had all but one path in 10^8 start on the hills, 8 to 26 km off, and its sky's paths
//  spread over 100 km (MEASURED, mrt-206).
//
// 1. A small depth picture of the scene's faces and spheres, drawn here with the pinhole that the camera is about: the nearest
//    surface in each cell, and the nearest behind glass and thin sheets. No rays, no accelerator (the card's host has none), and
//    the same points for the CPU's picture and the card's. Strands are left out: what they grow on is there.
// 2. Those points in balls, one for each doubling of the distance: as far as they are wide, so a ball's share of the points over
//    its size goes as the camera's own density does. The sky's, the suns' and far lamps' paths are aimed at them. A point on a bare
//    narrow metal counts for nothing there, one on a mirror by what its share leaves: what they show is lit elsewhere, by the paths that would be taken away
//    (MEASURED: gold that mirrors its room and fills the picture had 1.75 times the variance). The ball stays as wide, for what lies about it.
// 3. Each glowing surface's and lamp's chance: the mean, over the points, of its part of the light there. A light picked by its
//    power and its distance: Conty Estevez and Kulla 2018, "Importance Sampling of Many Lights with Adaptive Tree Splitting"
//    (4.1), here with one table for the whole picture instead of a tree for each point. By neither its facing (but
//    a spot's cone) nor what stands between, so a lamp behind a wall keeps its chance; and a tenth goes by power alone, so none is without one.
//
// That light should start where the picture needs it: Jensen 1995 (projection maps), Peter and Pietrek 1998, "Importance driven
//  construction of photon maps"; paths shared among the lamps by use: Grittmann et al. 2018, "Efficient Caustic Rendering with
//  Lightweight Photon Mapping" (5.2). The depth picture and the balls are a simpler way to it than theirs, which learn from
//  paths. All of it is a choice of noise, not of light: the densities are read by every weight.
#include "pieces.h"
#include "scene.h"
#include "accel.h"
#include "surfaces.h"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <map>
#include <sstream>
#include <thread>

static inline double mean3( const gmVector3& c ){ return ( c[0] + c[1] + c[2] ) / 3.0; }
static inline gmVector3 toG( const mrt::mnee::D3& v ){ return gmVector3( v.x, v.y, v.z ); }

namespace {
enum { CELLS = 64, MOST_BALLS = 16, POINTS_ON = 16, MOST_PROBES = 256 };
struct Look {
	gmVector3 eye, U, V, W;
	double llu, llv, du, dv, wr;		// a cell is du x dv of the film
	int w, h;
	std::vector<double> solid, clear;	// the nearest of each, as the factor of ray()
	std::vector<double> own;			// the nearest solid one's lampOwnPart
	double now = 1.0;					// ... and the face or sphere that is drawn now
	gmVector3 ray( int x, int y ) const { return U * ( llu + ( x + 0.5 ) * du ) + V * ( llv + ( y + 0.5 ) * dv ) + W * wr; }
	void put( int x, int y, double t, bool isClear ){
		double& at = ( isClear ? clear : solid )[(size_t)y * w + x];
		if( !( t > 0.0 && t < at ) ) return;
		at = t;
		if( !isClear ) own[(size_t)y * w + x] = now;
	}
	// the cells that the points p (from the eye) may cover; false: none. Behind the eye in part: all
	bool cells( const gmVector3* p, int n, int& x0, int& x1, int& y0, int& y1 ) const {
		double a0 = 1e300, a1 = -1e300, b0 = 1e300, b1 = -1e300;
		int front = 0;
		for( int i = 0; i < n; i++ ){
			const double z = dot( p[i], W ) / wr;
			if( !( z > 0.0 ) ) continue;
			front++;
			const double a = ( dot( p[i], U ) / z - llu ) / du - 0.5, b = ( dot( p[i], V ) / z - llv ) / dv - 0.5;
			a0 = std::min( a0, a );  a1 = std::max( a1, a );  b0 = std::min( b0, b );  b1 = std::max( b1, b );
		}
		if( !front ) return false;
		if( front < n ){ a0 = b0 = 0.0;  a1 = w - 1;  b1 = h - 1; }
		if( a1 < 0.0 || b1 < 0.0 || a0 > w - 1 || b0 > h - 1 ) return false;
		x0 = (int)std::ceil( std::max( 0.0, a0 - 1e-6 ) );  x1 = (int)std::floor( std::min( w - 1.0, a1 + 1e-6 ) );
		y0 = (int)std::ceil( std::max( 0.0, b0 - 1e-6 ) );  y1 = (int)std::floor( std::min( h - 1.0, b1 + 1e-6 ) );
		return x0 <= x1 && y0 <= y1;
	}
	void triangle( const gmVector3& a, const gmVector3& b, const gmVector3& c, bool isClear ){
		const gmVector3 p[3] = { a, b, c };
		int x0, x1, y0, y1;
		if( !cells( p, 3, x0, x1, y0, y1 ) ) return;
		const gmVector3 ab = cross( a, b ), bc = cross( b, c ), ca = cross( c, a ), n = cross( b - a, c - a );
		const double an = dot( a, n );
		for( int y = y0; y <= y1; y++ ) for( int x = x0; x <= x1; x++ ){
			const gmVector3 d = ray( x, y );
			const double s = dot( d, ab ), t = dot( d, bc ), u = dot( d, ca ), dn = dot( d, n );
			if( dn != 0.0 && ( ( s >= 0.0 && t >= 0.0 && u >= 0.0 ) || ( s <= 0.0 && t <= 0.0 && u <= 0.0 ) ) ) put( x, y, an / dn, isClear );
		}
	}
	void ball( const gmVector3& c, double r, bool isClear ){
		gmVector3 p[8];
		for( int k = 0; k < 8; k++ ) p[k] = c + U * ( k & 1 ? r : -r ) + V * ( k & 2 ? r : -r ) + W * ( k & 4 ? r : -r );
		int x0, x1, y0, y1;
		if( !cells( p, 8, x0, x1, y0, y1 ) ) return;
		for( int y = y0; y <= y1; y++ ) for( int x = x0; x <= x1; x++ ){
			const gmVector3 d = ray( x, y );
			const double A = dot( d, d ), B = dot( d, c ), D = B * B - A * ( dot( c, c ) - r * r );
			if( !( D >= 0.0 ) ) continue;
			const double s = std::sqrt( D );
			put( x, y, B - s > 0.0 ? ( B - s ) / A : ( B + s ) / A, isClear );
		}
	}
};
}

void Scene::lookForLamps( const LampCam& cam ){
	reach = LampReach();
	if( settings.integrator != INTEGRATOR_PATH || cam.w < 1 || cam.h < 1 ) return;
	Look L;
	L.eye = toG( cam.eye );  L.U = toG( cam.U );  L.V = toG( cam.Vv );  L.W = toG( cam.W );
	L.w = std::min( (int)CELLS, cam.w );
	L.h = std::max( 1, std::min( std::min( (int)CELLS, cam.h ), (int)std::lround( (double)L.w * cam.h * fabs( cam.rv ) / ( cam.w * fabs( cam.ru ) ) ) ) );
	// `lens_distortion` over 0 looks past the plain frame, at its corners the farthest: so much larger a one
	double wide = 1.0;
	if( cam.distort > 0.0 ) for( int k = 0; k < 4; k++ ){
		const double u0 = cam.llu + ( k & 1 ) * cam.w * cam.ru, v0 = cam.llv + ( k >> 1 ) * cam.h * cam.rv;
		double u = u0, v = v0;
		mrt::lamp::bend( cam, u, v );
		wide = std::max( wide, u0 * u0 + v0 * v0 > 0.0 ? std::sqrt( ( u * u + v * v ) / ( u0 * u0 + v0 * v0 ) ) : 1.0 );
	}
	L.llu = cam.llu * wide;  L.llv = cam.llv * wide;  L.du = cam.ru * cam.w / L.w * wide;  L.dv = cam.rv * cam.h / L.h * wide;  L.wr = cam.wr;
	L.solid.assign( (size_t)L.w * L.h, 1e300 );
	L.clear = L.solid;
	L.own.assign( L.solid.size(), 1.0 );
	for( const AccelPrim& p : faces().prims ){
		const bool through = isClear( p.surf ) || p.surf->getMaterial()->isThinWalled();
		L.now = through ? 1.0 : lampOwnPart( p.surf );
		if( p.face < 0 ){
			sphere* s = dynamic_cast<sphere*>( p.surf );		// (a block of strands has no face either)
			if( !s ) continue;
			L.ball( s->getCenter() - L.eye, s->getRadius(), through );
			continue;
		}
		plane* f = ( (polygon*)p.surf )->getFacePtr( p.face );
		const int n = f->getNumVertices();
		if( n < 3 ) continue;
		gmVector4 v = f->getVertex( 0 );
		const gmVector3 a = gmVector3( v[0], v[1], v[2] ) - L.eye;
		v = f->getVertex( 1 );
		gmVector3 b = gmVector3( v[0], v[1], v[2] ) - L.eye;
		for( int k = 2; k < n; k++ ){		// a fan: the faces are convex
			v = f->getVertex( k );
			const gmVector3 c = gmVector3( v[0], v[1], v[2] ) - L.eye;
			L.triangle( a, b, c, through );
			b = c;
		}
	}
	// the points, and in balls: a slice for each doubling of the distance from the eye, or as many times more as keeps to MOST_BALLS
	std::vector<double> far;
	std::vector<double> counts;		// (the part of a point that is lit by paths that come here)
	double counted = 0.0;
	double least = 1e300, most = 0.0;
	for( int y = 0; y < L.h; y++ ) for( int x = 0; x < L.w; x++ ){
		const size_t i = (size_t)y * L.w + x;
		const gmVector3 d = L.ray( x, y );
		for( const double t : { L.clear[i] < L.solid[i] ? L.clear[i] : 1e300, L.solid[i] } ){
			if( !( t < 1e299 ) ) continue;
			const double r = t * d.length();
			if( !( r > 0.0 ) ) continue;
			reach.points.push_back( L.eye + d * t );
			far.push_back( r );
			counts.push_back( t != L.solid[i] ? 1.0 : L.own[i] );
			counted += counts.back();
			least = std::min( least, r );  most = std::max( most, r );
		}
	}
	if( reach.points.empty() ) return;
	const double step = std::max( std::log( 2.0 ), std::log( most / least ) / MOST_BALLS * ( 1.0 + 1e-9 ) );
	const double cell = 0.5 * std::sqrt( L.du * L.du + L.dv * L.dv ) / fabs( L.wr );		// (half a cell's diagonal, at the distance 1)
	std::map<int, std::vector<size_t> > slices;
	for( size_t i = 0; i < far.size(); i++ ) slices[(int)( std::log( far[i] / least ) / step )].push_back( i );
	for( const auto& s : slices ){
		gmVector3 lo( 1e300, 1e300, 1e300 ), hi( -1e300, -1e300, -1e300 );
		for( size_t i : s.second ) for( int k = 0; k < 3; k++ ){ lo[k] = std::min( lo[k], reach.points[i][k] );  hi[k] = std::max( hi[k], reach.points[i][k] ); }
		const gmVector3 c = ( lo + hi ) * 0.5;
		double r = 0.0;
		double n = 0.0;
		for( size_t i : s.second ){ r = std::max( r, ( reach.points[i] - c ).length() + cell * far[i] );  n += counts[i]; }
		if( n > 0.0 ) reach.balls.push_back( { mrt::mnee::d3( c[0], c[1], c[2] ), r, n / counted } );
	}
	reach.share = REACH_SHARE * ( counted / (double)far.size() );
	cerr << "lamp paths: a look through the camera: " << reach.points.size() << " points, " << least << " to " << most << " away, in "
		<< reach.balls.size() << " ball(s)";
	if( counted < (double)far.size() ) cerr << "; " << 100.0 * ( 1.0 - counted / (double)far.size() ) << "% of what they show is mirrored from elsewhere (bare metals, mirrors): " << 100.0 * reach.share << "% of the paths that go nowhere in particular are aimed";
	cerr << endl;
}

double Scene::lampPathsFrom( learn::From of ) const {
	if( !lamp.on ) return 0.0;
	if( of == learn::SKY ) return lamp.paths() * lamp.envShare;
	double far = 0.0;
	for( size_t i = 0; i < lamp.bare.size(); i++ ) if( lamp.bare[i]->far() ) far += lamp.bareUpTo[i] - ( i ? lamp.bareUpTo[i - 1] : 0.0 );
	far *= lamp.bareShare;
	return lamp.paths() * ( of == learn::SUN ? far : learn::near ? std::max( 0.0, 1.0 - lamp.envShare - far ) : 0.0 );
}
std::string Scene::lampAimsSay( learn::From of ) const {
	const LampAims& a = lamp.aims[of];
	std::ostringstream o;
	o << 100.0 * a.learned << "% of the paths at " << a.found << " places, of the rest " << 100.0 * a.give[0] << "% by " << a.listed << " listed ones, " << 100.0 * a.give[1] << "% by " << a.seen << " that the camera met, " << 100.0 * a.give[2] << "% evenly (" << ( a.tree.size() + 1 ) / 2 << " balls)";
	return o.str();
}
void Scene::lampAims( const learn::Learner& by, double more ){
	auto one = [&]( learn::From of ){ const double n = lampPathsFrom( of );  lamp.aims[of] = n > 0.0 ? by.settle( of, n, lamp.envR, more ) : LampAims(); };
	std::thread suns( one, learn::SUN ), near( one, learn::NEAR );		// (they share nothing)
	one( learn::SKY );
	suns.join();
	near.join();
}
void Scene::lampAims( const LampAims* taught ){
	learn::Learner own;
	lampLearnFrom( own );
	for( int k = 0; k < learn::KINDS; k++ ) lamp.aims[k] = lampPathsFrom( (learn::From)k ) > 0.0 ? own.again( taught[k], lamp.envR ) : LampAims();
}
std::string Scene::lampList( uint64_t& where ){
	std::ostringstream o;
	pieces::Key k;
	auto add = [&]( const gmVector3& v ){ const double c[3] = { v[0], v[1], v[2] };  k.bytes( c, sizeof c ); };
	o << lightsInScene.size() << " lights";
	const char* sep = " ";
	for( Light* l : lightsInScene ){
		o << sep << ( l->far() ? 'd' : l->getIsSpot() ? 's' : l->isArea() ? 'a' : 'p' );
		sep = "";
		add( l->getVector() );
		add( lampRadianceOf( l ) );
	}
	o << ", " << ( env ? "a sky map" : "no sky map" );
	// (what glows is no part of the list: a surface that flickers to black, or a flame that cools, drops out of these)
	for( const Emitter& e : emitters ){ add( e.a );  add( e.emission ); }
	k.add( (long long)lamp.gas.size() );
	where = k.h;
	return o.str();
}
void Scene::lampLearnFrom( learn::Learner& by ) const { by.start( reach.points, lamp.things ); }

// each glowing surface's and lamp's chance, as a factor to its power (surface_t::reach, LampReach::ofLight); the emitters' table anew by it
void Scene::shareLamps( void ){
	struct Lamp { surface_t* surf;  Light* light;  double power, area;  std::vector<gmVector3> at;  double part;  double cone; };		// cone: spotShare
	std::vector<Lamp> lamps;
	for( surface_t* s : surfacesInScene ) s->reach = 1.0;
	std::map<surface_t*, std::vector<const Emitter*> > faces;
	std::vector<surface_t*> order;
	for( const Emitter& e : emitters ){
		std::vector<const Emitter*>& f = faces[e.surface];
		if( f.empty() ) order.push_back( e.surface );
		f.push_back( &e );
	}
	for( surface_t* s : order ){
		Lamp l = { s, nullptr, 0.0, 0.0, {}, 0.0, 1.0 };
		for( const Emitter* e : faces[s] ) l.area += e->area;
		l.power = l.area * mean3( s->getMaterial()->getEmission() );
		double sum = 0.0;
		int k = 0;
		for( const Emitter* e : faces[s] ){		// evenly by area, each at its face's middle
			sum += e->area;
			for( ; k < POINTS_ON && ( k + 0.5 ) / POINTS_ON * l.area <= sum; k++ ) l.at.push_back( e->sphere ? e->a : ( e->a + e->b + e->c ) / 3.0 );
			if( e->sphere ) break;
		}
		if( faces[s][0]->sphere ) l.at.resize( 1 );
		if( l.power > 0.0 && !l.at.empty() ) lamps.push_back( l );
	}
	std::vector<Light*> from = tracedLights;
	for( Light* light : lightsInScene ) if( light->standsIn() ) from.push_back( light );		// (as Scene::buildLampPaths)
	for( Light* light : from ){
		Lamp l = { nullptr, light, 0.0, 0.0, {}, 0.0, spotShare( light ) };
		gmVector3 n;
		for( int k = 0; k < 4; k++ ) l.at.push_back( light->surfacePoint( 0.25 + 0.5 * ( k & 1 ), 0.25 + 0.5 * ( k >> 1 ), n, l.area ) );
		l.power = l.area * mean3( lampRadianceOf( light ) ) * l.cone;		// (buildLampPaths')
		if( l.power > 0.0 ) lamps.push_back( l );
	}
	if( reach.points.empty() || lamps.size() < 2 ) return;
	double all = 0.0;
	for( const Lamp& l : lamps ) all += l.power;
	const size_t every = std::max<size_t>( 1, reach.points.size() / MOST_PROBES );
	std::vector<double> here( lamps.size() );
	size_t seen = 0;
	for( size_t i = every / 2; i < reach.points.size(); i += every ){
		double sum = 0.0;
		for( size_t k = 0; k < lamps.size(); k++ ){
			const Lamp& l = lamps[k];
			const double near2 = l.area / (double)l.at.size();		// (no brighter than the lamp itself)
			double e = 0.0;
			for( const gmVector3& y : l.at ){
				const gmVector3 v = reach.points[i] - y;
				double b = 1.0 / std::max( near2, dot( v, v ) );
				if( l.cone < 1.0 && dot( v, l.light->getSpotDir() ) >= l.light->getSpotCosOuter() * v.length() ) b /= l.cone;		// a spot, in its cone: all of its brightness
				e += b;
			}
			sum += here[k] = l.power * e / (double)l.at.size();
		}
		if( !( sum > 0.0 ) ) continue;
		seen++;
		for( size_t k = 0; k < lamps.size(); k++ ) lamps[k].part += here[k] / sum;
	}
	if( !seen ) return;
	const double BY_POWER = 0.1;
	const Lamp *top = nullptr, *was = nullptr;
	for( Lamp& l : lamps ){
		l.part = ( 1.0 - BY_POWER ) * l.part / (double)seen + BY_POWER * l.power / all;
		const double f = l.part * all / l.power;
		if( l.surf ) l.surf->reach = f; else reach.ofLight[l.light] = f;
		if( !top || l.part > top->part ) top = &l;
		if( !was || l.power > was->power ) was = &l;
	}
	cerr << "lamp paths: " << lamps.size() << " lamps and glowing surfaces by their light where the camera looks: the first " << 100.0 * top->part << "% of the picks (by power "
		<< 100.0 * top->power / all << "%), the strongest " << 100.0 * was->part << "% (by power " << 100.0 * was->power / all << "%)" << endl;
	emitterPower = 0.0;
	emitterCdf.clear();
	for( const Emitter& e : emitters ){
		emitterPower += e.area * mean3( e.emission ) * e.surface->reach;
		emitterCdf.push_back( emitterPower );
	}
}
