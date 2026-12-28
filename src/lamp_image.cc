// A lamp seen through glass alone: see lamp_image.h.

#include "scene.h"
#include "env.h"
#include "gpu/shared/glass_split.h"
#include "surface_look.h"
#include "lamp_image.h"
#include "texfilter.h"
#include "photon.h"
#include "functions.h"
#include "rng.h"
#include "sampler.h"
#include "tonemap.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <thread>

using std::cerr;
using std::endl;

lampimage::Counts lampimage::counts;
using lampimage::counts;

static inline double max3( const gmVector3& c ){ return std::max( c[0], std::max( c[1], c[2] ) ); }
static inline double mean3( const gmVector3& c ){ return ( c[0] + c[1] + c[2] ) / 3.0; }
static inline gmVector3 mul( const gmVector3& a, const gmVector3& b ){ return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] ); }

// mrt-209: where on the film a surface that `shows` may be seen, by pixel: bit j, at time ( j + 0.5 ) / times. Never too little:
//  the accelerators find a face only inside its box (accel.cc gatherAccelPrims), so whatever a ray from the eye meets at that
//  time lies on the film inside the box's own picture then. Too much, as what stands before it is not asked: rays say the rest
//  mrt-212: focus: a lens is sharp there (<= 0: at infinity); each box then with the lens's blur around it
//  mrt-211: `lens_distortion`: the boxes lie on the plain film, as much larger as the bent frame looks (`more`), and a pixel is where it looks there
std::vector<uint16_t> filmCover( std::list<surface_t*>& surfaces, const std::function<bool( surface_t* )>& shows, const LampCam& cam, double focus,
		const CamMotion& motion, int times, const std::function<void( const std::function<void()>& )>& byAll ){
	const double SLACK = 0.01;		// pixels; for the last bits of the sums
	// (in pixels from the frame's corner, which a zoom leaves as they are: the bend goes by the frame's own size)
	auto looksAt = [&]( double x, double y, double& u, double& v ){
		u = cam.llu + x * cam.ru;  v = cam.llv + y * cam.rv;
		mrt::lamp::bend( cam, u, v );
		u = ( u - cam.llu ) / cam.ru;  v = ( v - cam.llv ) / cam.rv;
	};
	int moreX = 0, moreY = 0;
	if( cam.distort > 0.0 ) for( int k = 0; k < 4; k++ ){		// (its corners look the farthest out)
		double u, v;
		looksAt( k & 1 ? cam.w : 0, k & 2 ? cam.h : 0, u, v );
		moreX = std::max( moreX, 1 + (int)ceil( std::max( -u, u - cam.w ) ) );  moreY = std::max( moreY, 1 + (int)ceil( std::max( -v, v - cam.h ) ) );
	}
	const int w = cam.w + 2 * moreX, h = cam.h + 2 * moreY;
	std::vector<uint16_t> cover( (size_t)w * h, 0 );
	std::vector<AccelPrim> boxes, shells;
	std::list<surface_t*> some;
	for( surface_t* s : surfaces ) if( shows( s ) || s->getMaterial()->hasEdges() ) some.push_back( s );
	gatherAccelPrims( some, boxes, shells );
	boxes.insert( boxes.end(), shells.begin(), shells.end() );
	boxes.erase( std::remove_if( boxes.begin(), boxes.end(), [&]( const AccelPrim& p ){ return !shows( p.surf ); } ), boxes.end() );
	if( boxes.empty() ) return std::vector<uint16_t>( (size_t)cam.w * cam.h, 0 );
	const size_t PART = 4096;
	const int TILE = 16, row = w + 1;
	std::vector<std::atomic<int>> sums( (size_t)row * ( h + 1 ) );		// a rectangle is 4 numbers in it, a pixel's count the sum over all above and left of it
	for( int j = 0; j < times; j++ ){
		const double time = ( j + 0.5 ) / times;
		LampCam moved;
		const LampCam& c = motion.camAt( cam, time, moved );
		// a point is eye + U a + V b + W d: before the eye if d > 0, and then on the film at u = a / d, v = b / d
		const gmVector3 eye( c.eye.x, c.eye.y, c.eye.z ), U( c.U.x, c.U.y, c.U.z ), V( c.Vv.x, c.Vv.y, c.Vv.z ), W = gmVector3( c.W.x, c.W.y, c.W.z ) * c.wr;
		const double det = dot( U, cross( V, W ) );
		const gmVector3 A = cross( V, W ) / det, B = cross( W, U ) / det, D = cross( U, V ) / det;
		for( std::atomic<int>& v : sums ) v.store( 0, std::memory_order_relaxed );
		std::atomic<size_t> next( 0 );
		byAll( [&](){
			for( size_t from; ( from = next.fetch_add( PART ) ) < boxes.size(); ) for( size_t i = from; i < std::min( from + PART, boxes.size() ); i++ ){
				const AccelPrim& p = boxes[i];
				double lo[3], hi[3];
				for( int a = 0; a < 3; a++ ){ lo[a] = p.lo[a];  hi[a] = p.hi[a]; }
				if( p.keyBox.size() >= 12 ){		// (it moves in straight lines between two keys, so it stays in the blend of their boxes)
					double s;
					const double* k = &p.keyBox[6 * (size_t)mrt::cammotion::keyAt( (int)( p.keyBox.size() / 6 ), time, s )];
					for( int a = 0; a < 3; a++ ){ lo[a] = k[a] + ( k[a + 6] - k[a] ) * s;  hi[a] = k[a + 3] + ( k[a + 9] - k[a + 3] ) * s; }
				}
				double ca[8], cb[8], cd[8], near = std::numeric_limits<double>::infinity(), far = -near;
				for( int k = 0; k < 8; k++ ){
					const gmVector3 q = gmVector3( k & 1 ? hi[0] : lo[0], k & 2 ? hi[1] : lo[1], k & 4 ? hi[2] : lo[2] ) - eye;
					ca[k] = dot( q, A );  cb[k] = dot( q, B );  cd[k] = dot( q, D );
					near = std::min( near, cd[k] );  far = std::max( far, cd[k] );
				}
				if( far <= 0.0 ) continue;		// behind the eye
				// mrt-212: a point (a, b, d) seen from the lens's point (x, y) lies at u = a / d + x wr ( 1 / z - 1 / focus ), z its depth |wr| d (lamp.h
				//  thinFilm; v likewise). A traced lens: its entrance pupil, and room for what the glass bends otherwise (lens_lamps.h covers)
				const double at = motion.on() ? motion.at( time ).focus : focus, deep = fabs( c.wr ), sharp = at > 0.0 ? 1.0 / at : 0.0;
				const double blur = c.radius > 0.0 ? c.radius * deep * std::max( fabs( 1.0 / ( deep * std::max( near, 1e-6 * far ) ) - sharp ), fabs( 1.0 / ( deep * far ) - sharp ) ) : 0.0;
				const bool glass = c.lens == mrt::lamp::LENS_TRACED;
				// the pixels first..last it may show in, across (ll, r: the film's) or down
				auto span = [&]( const double* at, double ll, double r, int size, int& first, int& last ){
					if( near > 1e-6 * far ){
						double least = std::numeric_limits<double>::infinity(), most = -least;
						for( int k = 0; k < 8; k++ ){
							const double f = ( at[k] / cd[k] - ll ) / r;
							least = std::min( least, f );  most = std::max( most, f );
						}
						if( c.radius > 0.0 ){
							const double more = blur / fabs( r ), room = glass ? 0.1 * ( most - least + more ) + 0.05 * size + 2.0 : 0.0;
							least -= more + room;  most += more + room;
						}
						first = (int)std::max( 0.0, floor( std::min( least - SLACK, (double)size ) ) );
						last = (int)std::min( size - 1.0, floor( std::max( most + SLACK, -1.0 ) ) );
						return;
					}
					// it reaches past the eye's plane, where no corner has a place on the film: every strip of the film whose two sides
					//  do not both have all of it on their other side
					if( c.radius > 0.0 ){ first = 0;  last = size - 1;  return; }		// (nor does the blur have an end there)
					first = size;  last = -1;
					const double way = r < 0.0 ? -1.0 : 1.0;
					for( int t = 0; t < size; t += TILE ){
						const double u0 = ll + ( t - SLACK ) * r, u1 = ll + ( std::min( t + TILE, size ) + SLACK ) * r;
						bool past = false, before = false;
						for( int k = 0; k < 8; k++ ){
							past = past || ( at[k] - u0 * cd[k] ) * way >= 0.0;
							before = before || ( at[k] - u1 * cd[k] ) * way <= 0.0;
						}
						if( past && before ){ first = std::min( first, t );  last = std::min( t + TILE, size ) - 1; }
					}
				};
				int x0, x1, y0, y1;
				span( ca, c.llu - moreX * c.ru, c.ru, w, x0, x1 );
				span( cb, c.llv - moreY * c.rv, c.rv, h, y0, y1 );
				if( x0 > x1 || y0 > y1 ) continue;
				auto add = [&]( int x, int y, int n ){ sums[(size_t)y * row + x].fetch_add( n, std::memory_order_relaxed ); };
				add( x0, y0, 1 );  add( x1 + 1, y0, -1 );  add( x0, y1 + 1, -1 );  add( x1 + 1, y1 + 1, 1 );
			}
		} );
		std::vector<int> above( w, 0 );
		for( int y = 0; y < h; y++ ) for( int x = 0, n = 0; x < w; x++ ){
			n += sums[(size_t)y * row + x].load( std::memory_order_relaxed );
			if( ( above[x] += n ) > 0 ) cover[(size_t)y * w + x] |= (uint16_t)( 1 << j );
		}
	}
	if( cam.distort == 0.0 ) return cover;
	std::vector<uint16_t> bent( (size_t)cam.w * cam.h, 0 );
	for( int y = 0; y < cam.h; y++ ) for( int x = 0; x < cam.w; x++ ){
		double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
		for( int k = 0; k < 4; k++ ){		// (its edges' own bend is far below SLACK)
			double u, v;
			looksAt( x + ( k & 1 ), y + ( k >> 1 ), u, v );
			x0 = std::min( x0, u );  x1 = std::max( x1, u );  y0 = std::min( y0, v );  y1 = std::max( y1, v );
		}
		const int i0 = std::max( 0, (int)floor( x0 - SLACK ) + moreX ), i1 = std::min( w - 1, (int)floor( x1 + SLACK ) + moreX );
		const int j0 = std::max( 0, (int)floor( y0 - SLACK ) + moreY ), j1 = std::min( h - 1, (int)floor( y1 + SLACK ) + moreY );
		for( int j = j0; j <= j1; j++ ) for( int i = i0; i <= i1; i++ ) bent[(size_t)y * cam.w + x] |= cover[(size_t)j * w + i];
	}
	return bent;
}

// mrt-211: is it a glowing surface that the points find? (starSampled: a still sphere or polygons in the emitters' list,
//  shaded where tracePath adds the emission; relief would turn the normal that says which side is its front)
bool Scene::lampImageGlow( surface_t* s ){ return s->getMaterial()->hasEmission() && starSampled( s ) && reliefFree( s->getMaterial() ); }

// mrt-211: what in the camera the points cannot go through; null: nothing. (mrt-212: a lens they can. The glare's turn is undone about
//  a point of a thin lens; a ray that a traced lens or diffraction has sent off its film point has no such way back)
static const char* cameraWhyNot( const LampCam& c ){
	if( !( c.turn & mrt::lamp::TURN_GLARE ) ) return nullptr;
	return c.lens == mrt::lamp::LENS_TRACED ? "traced glare or bloom behind a traced lens" : c.turn & mrt::lamp::TURN_DIFFRACT ? "traced glare or bloom and diffraction together" : nullptr;
}

// on by a rough mirror share, as path.cc's bounce: d comes in, nn is turned to it. Returns what the masking leaves (0: lost)
static double lobeOn( material* m, const gmVector3& nn, const gmVector3& d, gmVector3& wi ){
	SurfMirror lobe;
	lobe.init( toLw( nn ), toLw( -d ), ggx::glossAlpha( m->getGloss() ) );
	const double u = randDouble(), v = randDouble();
	mrt::lw::V3<double> o = mrt::lw::v3( 0.0, 0.0, 0.0 );
	const double w = lobe.sample( u, v, o );
	wi = fromLw( o );
	return w;
}
// a point goes on from a body by a narrow lobe (gpu/shared/surface.h passDraw): b.d, the light it takes along (T: as drawn; W: the fixed number the
//  weights read), k, e and p. d: the point's way there; side: the surface as the point sees it; k: before; pick, pm: the camera's and the point's chance
//  of the mirror share. False: it ends here
template< class At, class LitK, class LitP > bool Scene::bodyOn( surface_t* s, ray_t& ray, hit_t& hit, double time, const lampimage::PointSide& side, const gmVector3& d,
		double k, double pick, double pm, int len, const LitK& litK, const LitP& litP, At& b ){
	material* m = s->getMaterial();
	const bool linear = settings.tonemap != TONEMAP_NONE;
	auto lin = [&]( const gmVector3& c ){ return linear ? tonemap::srgbDecode( c ) : c; };
	const gmVector3 p = ray.get_p(), albedo = lin( side.albedo ), nn = side.n;
	gmVector3 left( 1, 1, 1 );
	if( m->isReflective() && !m->isMetal() && !m->isLayered() ) for( int ch = 0; ch < 3; ch++ ) left[ch] = 1.0 - std::min( 1.0, std::max( 0.0, m->getReflect()[ch] ) );
	const gmVector3 kd = mul( albedo, left );
	const SurfLook look = surfLook( m, settings.shadingPhong, hit.mapRough, hit.mapSpec, hit.bumpVar );
	const bool stack = m->isMetal() || m->isLayered();
	const gmVector3 f0 = stack ? lin( m->getMetal()->f0 ) : gmVector3();
	const std::optional<thinfilm::Film> film = stack ? surfFilm( s, m, p, time, f0 ) : std::nullopt;
	const LwFilm lwFilm{ film ? &*film : nullptr };
	const SurfColours col = surfColours( m, look, albedo, kd, left, f0, &lwFilm );
	Surf x;
	x.init( look, SurfSide{ toLw( p ), toLw( -d ), toLw( nn ), toLw( side.bare ), toLw( nn ), side.relief, false, false }, 0.0,		// (the true face: below)
		SurfMeans{ surfMean( col.kd ), surfMean( col.ks ), surfTop( col.fuzz ) }, col );
	x.weighIn( surfPlain( m, look, left, linear ), surfTextured( m ) );
	Surf::Sampled o;
	Surf::Pass to;
	const double u = randDouble(), v = randDouble(), c = randDouble();
	if( !x.passDraw( u, v, c, o, to ) ) return false;
	b.d = fromLw( o.wi );
	const double l = b.d.length();
	if( !( l > gmEPSILON ) || ( hit.hasTrueNormal() && dot( d, hit.getTrueNormal() ) * dot( b.d, hit.getTrueNormal() ) >= 0.0 ) ) return false;		// (through the true face)
	b.d = b.d / l;
	const double keeps = 1.0 - pm, walk = m->hasSubsurface() ? m->getSubsurfaceStrength() : 0.0;
	const gmVector3 f = stack ? fromCols( x.tint( o, col ) ) * ( o.scale * x.through( o.wi ) ) : fromCols( x.f( o.wi, col, 1.0 - walk ) ) / x.passPdf( o.wi );
	b.T = mul( b.T, f ) / keeps;
	b.W = b.W * to.W;
	b.p = std::min( b.p, lampimage::share( litP( b.W ) ) );
	const double chance = ( 1.0 - pick ) * to.k / keeps;
	b.k = lampimage::alongMirror( k, chance, litK( b.W ) / ( k * chance ), len, false );		// (a bounce is behind it: the camera takes one way at glass from here)
	b.e = k / ( keeps * to.q );
	b.lobe = false;		// (light samples are in e: what it meets straight is its find too)
	b.body = b.mirror = true;
	b.bounces++;
	return b.k > 0.0 && max3( b.T ) > 0.0;
}
// the surface where a point goes on; ray: with the point's differentials; body: by its own colour too, a narrow lobe's or a mirror pick's
lampimage::PointSide Scene::pointSide( surface_t* s, ray_t& ray, hit_t& hit, double time, const gmVector3& d, bool body ){
	lampimage::PointSide a = {};
	a.bare = hit.getNormal();
	a.bare.normalize();
	const bool maps = material::reliefPoints && lampMapped( s->getMaterial() );
	if( body || maps ) a.albedo = surfaceAlbedo( s, ray, hit, time );		// (tilts the hit's normal)
	a.n = hit.getNormal();
	a.n.normalize();
	a.relief = maps && ( a.n[0] != a.bare[0] || a.n[1] != a.bare[1] || a.n[2] != a.bare[2] );
	a.front = dot( a.bare, d ) <= 0.0;		// (by the one without relief: path.cc ngFront)
	if( !a.front ){ a.bare = -a.bare;  a.n = -a.n; }
	return a;
}
// (`layers weighted` has an f of its own)
bool Scene::lampImageBodyOn( surface_t* s ) const {
	return lampImages.bodies && !( settings.layersWeighted && s->getMaterial()->isLayered() ) && lampImageBody( s, settings.shadingPhong ); }
bool Scene::lampImagePasses( surface_t* s ) const {
	return ( lampImages.mirror && lampImageMirror( s ) ) || ( lampImages.lobes && lampImageLobe( s, settings.glossCone ) ); }

// which pixels get points, and how many
//  mrt-212: focus: the lens's (filmCover); camRay: the camera's own rays (lamp_image.h CamRay)
void Scene::buildLampImages( double samples, int threads, double focus, const std::function<bool( double, double, double, lampimage::CamRay& )>& camRay, bool mirror, bool bodies ){
	lampImages = lampimage::Table();
	if( !settings.lampImages ){
		if( lamp.on ) cerr << "lamp images: off (`lamp_images off`)" << endl;
		return;
	}
	int glows = 0, left = 0;		// mrt-211: glowing surfaces that have points, and those that have none
	double top = 0.0;
	if( lamp.on ) for( surface_t* s : surfacesInScene ) if( s->getMaterial()->hasEmission() ){
		if( !lampImageGlow( s ) ){ left++;  continue; }
		glows++;
		top = std::max( top, max3( s->getMaterial()->getEmission() ) );
	}
	if( !lamp.on || ( lamp.lights.empty() && !env && !glows ) ){		// (mrt-202: the environment map has points too)
		if( settings.integrator == INTEGRATOR_PATH ) cerr << "lamp images: off (" << ( lamp.on ? "no lamp with a surface, glowing surface or environment that they find" : "they need lamp paths" ) << ")" << endl;
		return;
	}
	if( spectralOn && !imageLanes ){
		cerr << "lamp images: off (not with spectra)" << endl;
		return;
	}
	if( spectralOn && ( lamp.cam.lens == mrt::lamp::LENS_TRACED || lamp.cam.turn & mrt::lamp::TURN_DIFFRACT ) ){		// mrt-202: a point's pixels there are the lens's own colours, not the lanes'
		cerr << "lamp images: off (not with a traced lens or diffraction and spectra)" << endl;
		return;
	}
	if( const char* why = cameraWhyNot( lamp.cam ) ){
		cerr << "lamp images: off (not with " << why << ")" << endl;
		return;
	}
	const bool turn = ( lamp.cam.turn & mrt::lamp::TURN_GLARE ) != 0;		// mrt-211
	const auto t0 = std::chrono::steady_clock::now();
	std::vector<gmVector3> Le;
	for( Light* l : lamp.lights ) Le.push_back( l->isTraced() ? lampRadianceOf( l ) : gmVector3() );		// (no point looks for a `geometry off` lamp)
	for( const gmVector3& e : Le ) top = std::max( top, max3( e ) );		// (mrt-211: spots too)
	if( env ) top = std::max( top, env->top() );		// mrt-202
	if( spectralOn && lampDraw ) top *= lampDraw->most;		// (the most a wavelength drawn from them is worth, over the light's own)
	if( !( top > 0.0 ) ){ cerr << "lamp images: off (no lamp, glowing surface or environment gives any light)" << endl;  return; }
	// mrt-193: by sharp mirror shares too (lamp_image.h), or, for the check, as before
	if( const char* e = getenv( "MRT_POINT_MIRROR" ) ) mirror = mirror && e[0] != '0';
	bool lobes = mirror && lamp.everywhere;
	if( const char* e = getenv( "MRT_POINT_LOBES" ) ) lobes = lobes && e[0] != '0';
	if( lobes ){
		bool any = false;
		for( surface_t* s : surfacesInScene ) any = any || lampImageLobe( s, settings.glossCone );
		lobes = any;
	}
	// and by the narrow lobes of bodies. Not beside a photon map: what it brings to a coat's or a highlight's body it does not tell apart
	if( const char* e = getenv( "MRT_POINT_BODIES" ) ) bodies = bodies && e[0] != '0';
	bodies = bodies && mirror && lamp.everywhere;
	if( bodies && caustics ){ bodies = false;  cerr << "lamp images: no points by metals, coats and highlights (beside a photon map)" << endl; }
	// nor where a lens's or the glare's colours give one path several places in the picture, by a way that the marks do not follow
	if( bodies && ( lamp.cam.lens == mrt::lamp::LENS_TRACED || ( turn && ( lamp.cam.turn & mrt::lamp::TURN_DIFFRACT ) ) ) ){
		bodies = false;
		cerr << "lamp images: no points by metals, coats and highlights (through a traced lens, or with glare and diffraction together)" << endl;
	}
	if( bodies && spectralOn ){		// (their lobes' weights are RGB's)
		bodies = false;
		cerr << "lamp images: no points by metals, coats and highlights (with spectra)" << endl;
	}
	lampImages.bodies = bodies;		// (lampImageBodyOn asks it)
	if( bodies ){
		bodies = false;
		for( surface_t* s : surfacesInScene ) bodies = bodies || lampImageBodyOn( s );
		lampImages.bodies = bodies;
	}
	auto ends = [&]( surface_t* s ){ return lampGlass( s ) || ( mirror && lampImageMirror( s ) ); };
	auto shows = [&]( surface_t* s ){ return ends( s ) || lampImageBodyOn( s ) || ( lobes && lampImageLobe( s, settings.glossCone ) ); };
	// does a ray come to glass or a sharp mirror share, perhaps by narrow rough ones? (These alone show no lamp to the points)
	//  1: it does; 2: only to a body with a narrow lobe; 0: to none
	auto finds = [&]( const lampimage::CamRay& from, double time ) -> char {
		char seen = 0;
		gmVector3 o = from.o, d = from.d;
		for( int k = 0; k < lampimage::LOBE_LOOKS; k++ ){
			ray_t ray;
			ray.set_origin( o );
			ray.set_dir( d );
			hit_t hit;
			surface_t* s = checkIntersections( ray, k ? gmEPSILON : 0.0, std::numeric_limits<double>::infinity(), hit, time );
			if( !s ) return seen;
			if( ends( s ) ) return 1;
			if( lampImageBodyOn( s ) ) seen = 2;
			if( !( lobes && lampImageLobe( s, settings.glossCone ) ) ) return seen;
			gmVector3 wi;
			d = ray.get_dir_norm();
			if( !k ) ray.diff = from.diff;
			if( !( lobeOn( s->getMaterial(), pointSide( s, ray, hit, time, d, false ).n, d, wi ) > 0.0 ) ) return seen;
			o = ray.get_p();
			d = wi;
		}
		return seen;
	};
	auto byAll = [&]( const std::function<void()>& work ){
		std::vector<std::thread> others;
		for( int i = 1; i < threads; i++ ) others.emplace_back( work );
		work();
		for( std::thread& t : others ) t.join();
	};
	const int times = anythingMoves() ? 9 : 1;
	// mrt-209: rays only where and when there may be such a surface: the same pixels, with 9 times in seconds, not half a minute
	const std::vector<uint16_t> cover = filmCover( *getSurfaceList(), shows, lamp.cam, focus, camMotion, times, byAll );
	// with --gpu: the CPU's accelerator for the points, made here and dropped after
	struct Own {
		Accel*& a;
		bool made;
		~Own(){ if( made ){ delete a;  a = NULL; } }
	} own = { accel, !accel };
	if( own.made ) accel = makeAccel( defaultAccelName(), *getSurfaceList() );
	const LampCam& c = lamp.cam;
	const bool lens = c.lens == mrt::lamp::LENS_TRACED || c.radius > 0.0 || ( c.turn & mrt::lamp::TURN_DIFFRACT );		// mrt-212
	if( lens || c.distort != 0.0 ) lampImages.camRay = camRay;
	if( c.halfDiag > 0.0 ) cerr << "lamp images: the points start as the camera's rays do" << ( c.distort != 0.0 ? ", through the lens distortion" : "" ) << ( c.catEye > 0.0 ? ", through the cat's eye" : "" ) << endl;
	lampImages.parts = c.lens == mrt::lamp::LENS_TRACED;
	const int looks = lampimage::GRID * lampimage::GRID * ( lens ? lampimage::LENS_LOOKS : 1 );
	const RngState mine = tlsRng;		// (the lens points' numbers are their own)
	std::vector<char> glass( (size_t)c.w * c.h, 0 );
	std::atomic<int> next( 0 );
	byAll( [&](){
		for( int y; ( y = next.fetch_add( 1 ) ) < c.h; ) for( int x = 0; x < c.w; x++ ) if( cover[(size_t)y * c.w + x] ){
			if( lens || lobes ) rngSeed( 0x9E6C63D0876A9A47ULL, (uint64_t)y * c.w + x );
			for( int k = 0; k < looks && glass[(size_t)y * c.w + x] != 1; k++ ){
				const double fx = x + ( k % lampimage::GRID + 0.5 ) / lampimage::GRID, fy = y + ( k / lampimage::GRID % lampimage::GRID + 0.5 ) / lampimage::GRID;
				// mrt-206: a pixel is open if it shows glass at any of these times (one, if nothing moves). (One that shows it
				//  between them only gets no points, and there the camera's paths keep the light whole: lampImageWeight)
				for( int j = 0; j < times && glass[(size_t)y * c.w + x] != 1; j++ ){
					if( !( cover[(size_t)y * c.w + x] >> j & 1 ) ) continue;
					lampimage::CamRay from;
					if( !lampImageStart( fx, fy, ( j + 0.5 ) / times, from ) ) continue;		// (mrt-209: the camera at that time)
					if( const char f = finds( from, ( j + 0.5 ) / times ) ) glass[(size_t)y * c.w + x] = f;		// (a lamp before it: points that find nothing)
				}
			}
		}
	} );
	tlsRng = mine;

	size_t byBodies = 0;
	lampImages.open.assign( glass.size(), 0 );
	for( int y = 0; y < c.h; y++ ) for( int x = 0; x < c.w; x++ ){
		bool any = false, body = false;
		const int by = lens || lobes ? 2 : 1;		// (mrt-212: a blurred rim begins with less than a look in a hundred)
		for( int j = std::max( 0, y - by ); j <= std::min( c.h - 1, y + by ); j++ )
			for( int i = std::max( 0, x - by ); i <= std::min( c.w - 1, x + by ); i++ ){
				any |= glass[(size_t)j * c.w + i] == 1;
				body |= glass[(size_t)j * c.w + i] == 2;
			}
		if( !any && !body ) continue;
		byBodies += !any;
		lampImages.open[(size_t)y * c.w + x] = any ? 1 : 2;
		lampImages.pixels.push_back( y * c.w + x );
	}
	if( lampImages.pixels.empty() ){ lampImages.bodies = false;  return; }
	lampImages.on = true;
	lampImages.Le = Le;
	lampImages.mirror = mirror;
	lampImages.lobes = lobes;
	lampImages.sky = env != nullptr;
	lampImages.glow = glows > 0;
	if( left ) cerr << "lamp images: " << left << " glowing surface(s) stay the camera's (they move, are hair, have relief or are not plainly shaded)" << endl;
	lampImages.white = lampimage::LIMIT * pow( 2.0, -settings.exposure );
	lampImages.n = samples;
	lampImages.points = (int)std::min( (double)lampimage::MOST, std::max( 1.0, ceil( top / lampImages.white ) ) );
	// mrt-193: the cells (lamp_image.h). The three numbers, or the environment's for a sweep
	lampimage::Table& T = lampImages;
	int mark = lampimage::MARK;
	double part = lampimage::SHARE;
	if( const char* e = getenv( "MRT_POINT_CELLS" ) ){
		const int v = atoi( e );
		if( v == 1 || v == 2 || v == 4 || v == 8 ) T.cells = v;
		else cerr << "lamp images: MRT_POINT_CELLS=" << e << " is not 1, 2, 4 or 8: " << T.cells << ", as without it" << endl;
	}
	if( const char* e = getenv( "MRT_POINT_MARK" ) ){
		const int v = atoi( e );
		if( v >= 1 ) mark = v;
		else cerr << "lamp images: MRT_POINT_MARK=" << e << " is no count: " << mark << ", as without it" << endl;
	}
	if( const char* e = getenv( "MRT_POINT_SHARE" ) ){
		const double v = atof( e );
		if( v > 0.0 && v <= 1.0 ) part = v;
		else cerr << "lamp images: MRT_POINT_SHARE=" << e << " is not over 0 and at most 1: " << part << ", as without it" << endl;
	}
	// (all rounded up: no limit is over what it says)
	const int cc = T.cells * T.cells;
	T.full = ( T.points + cc - 1 ) / cc;
	T.points = T.full * cc;
	T.few = std::min( T.full, std::max( 1, (int)ceil( part * T.full ) ) );
	T.markEach = ( T.points + mark - 1 ) / mark;
	T.limit = top / T.points;
	T.fullB = (int)std::min( (double)T.full, std::max( 1.0, ceil( lampimage::BODY_EACH * samples / cc ) ) );
	T.markEachB = ( T.fullB * cc + mark - 1 ) / mark;
	T.spreadB = lampimage::BODY_SPREAD;
	if( const char* e = getenv( "MRT_POINT_SPREAD" ) ) T.spreadB = std::max( 0, std::min( 1000, atoi( e ) ) );
	T.turn = turn;
	T.turnUnit = top * std::ldexp( 1.0, -53 );		// (LampTracer::start: a pixel may reach 2^10 times the brightest lamp)
	cerr << "lamp images: " << T.pixels.size() << " pixels show glass; " << T.points << " points in each, so that one find of a lamp brings at most "
		<< T.limit << ", " << std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;
	if( T.bodies ) cerr << "lamp images: " << byBodies << " of them show metals, coats, plastics and highlights alone: " << T.markEachB << " marking points there, and " << T.fullB << " in a cell marked by one or up to " << T.spreadB << " pixels from it, none in any other" << endl;
	if( T.turn ) cerr << "lamp images: glare: " << lamp.glare.share << " of what a point finds goes to other pixels by the glare's pattern, in parts of at most " << T.white / lampimage::LIMIT * lampimage::TURN_STEP << endl;
	cerr << "lamp images: a pixel is " << T.cells << " x " << T.cells << " cells: " << T.markEach << " marking points a pixel first (1 of " << mark << "), then " << T.full
		<< " points in a cell where one of them found a lamp or beside such a cell, " << T.few << " in any other (" << part << " of it; one find there at most "
		<< top / T.perPixel( false ) << ")" << endl;
}

// mrt-193 (lamp_image.h): the marking points. Before the first camera sample: its weight reads the marks
std::vector<unsigned char> Scene::lampMarksAll( void ){
	std::vector<unsigned char> were;
	lampImages.marked.swap( were );
	if( lampImages.on ) lampImages.marked.assign( (size_t)lamp.cam.w * lamp.cam.h * lampImages.cells * lampImages.cells, lampimage::MARK_FULL | lampimage::MARK_BODY );
	return were;
}

void Scene::markLampImages( uint64_t seed, int threads ){
	lampimage::Table& T = lampImages;
	if( !T.on ) return;
	const auto t0 = std::chrono::steady_clock::now();
	const LampCam& c = lamp.cam;
	const size_t cw = (size_t)c.w * T.cells, ch = (size_t)c.h * T.cells;
	counts.points = counts.rays = counts.markPoints = counts.markRays = 0;		// (this picture's)
	if( T.few == T.full && !T.bodies ){		// every cell is full whatever its mark (MRT_POINT_SHARE=1): the points as before the cells, and no marking points
		T.marked.assign( cw * ch, lampimage::MARK_FULL );
		counts.cellsMarked = lampimage::markedCells( T, T.marked, c.w );
		return;
	}
	T.marked.assign( cw * ch, 0 );
	std::atomic<int> next( 0 );
	std::atomic<uint64_t> rays( 0 );
	// (a row of pixels at a time: a point marks a cell of its own pixel, so no two threads write one cell)
	auto rows = [&](){
		uint64_t r = 0;
		lampimage::CamRay start;		// mrt-212
		for( int y; ( y = next.fetch_add( 1 ) ) < c.h; ) for( int x = 0; x < c.w; x++ ){
			const size_t pixel = (size_t)y * c.w + x;
			const char o = T.open[pixel];
			if( !o ) continue;
			const double few = T.white * T.perPixel( false, o );
			// random numbers of their own: neither the camera's nor those of the points that count (lampImagePixel)
			rngSeed( seed ^ 0xB7E151628AED2A6BULL, (uint64_t)pixel );
			const double u0 = randDouble(), v0 = randDouble();
			for( int i = 0; i < T.marking( o ); i++ ){
				// evenly spread over the pixel, as lampImagePixel's over a cell
				double u = u0 + i * 0.7548776662466927, v = v0 + i * 0.5698402909980532;
				u -= floor( u );  v -= floor( v );
				unsigned char& m = T.marked[( (size_t)x * T.cells + (size_t)( u * T.cells ) ) + ( (size_t)y * T.cells + (size_t)( v * T.cells ) ) * cw];
				const double time = randDouble();
				if( !lampImageStart( std::min( x + u, x + 1 - lampimage::EDGE ), std::min( y + v, y + 1 - lampimage::EDGE ), time, start ) ) continue;
				r += glassWays( start, time, lamp.disperses ? randDouble() : 0.0, T.bodies, [&]( const lampimage::Way& w ){
					const double most = max3( w.T );
					if( most > 0.0 && ( ( w.kind == lampimage::Kind::LAMP && !w.body ) || max3( mul( w.Le, w.T ) ) > ( w.body || !( few > 0.0 ) ? T.white * T.n * ( w.k + w.e ) : few * w.p ) ) ) m |= w.body ? lampimage::MARK_BODY : lampimage::MARK_FULL;		// (mrt-202: lamp_image.h, the map's marks; by a body: where the camera's bounce and light samples would leave a dot)
				} );
			}
		}
		rays += r;
	};
	const RngState mine = tlsRng;		// (this thread's numbers stay as they were)
	std::vector<std::thread> others;
	for( int i = 1; i < threads; i++ ) others.emplace_back( rows );
	rows();
	for( std::thread& t : others ) t.join();
	tlsRng = mine;
	const uint64_t found = lampimage::markedCells( T, T.marked, c.w );
	lampimage::spread( T, T.marked, c.w, c.h );
	counts.cellsMarked = lampimage::markedCells( T, T.marked, c.w );
	counts.markPoints = 0;
	for( int pixel : T.pixels ) counts.markPoints += T.marking( T.open[pixel] );
	counts.markRays = rays.load();
	cerr << "lamp images: " << counts.cellsMarked << " of " << T.pixels.size() * T.cells * T.cells << " cells marked (in " << found << " a marking point found a light, the others are beside one), "
		<< std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;
}

// mrt-211: does a ray from o along d (unit) scatter in the fog or a volume before t? The chance is the camera's (path.cc
//  tracePath, "does the ray scatter before what it reaches?"): a free flight in the fog, delta tracking in each volume, on
//  every stretch, inside glass too. Where it scatters does not matter here: the point ends
bool Scene::lampImageScatters( const gmVector3& o, const gmVector3& d, double t ){
	double t0, t1;
	if( fogOn && settings.fogDensity > 0.0 ){
		const double tf = -log( 1.0 - randDouble() ) / settings.fogDensity;
		if( fogSpan( o, d, t, t0, t1 ) && t0 + tf < t1 ) return true;
	}
	for( const Volume& V : volumes ){
		if( !V.span( o, d, t, t0, t1 ) ) continue;
		const double inv = 1.0 / V.density;
		for( double x = t0; ; ){
			x -= log( 1.0 - randDouble() ) * inv;
			if( x >= t1 ) break;
			if( randDouble() * V.density < V.sigmaT( o + d * x ) ) return true;
		}
	}
	return false;
}

// the differentials of the camera ray that leaves the lens at o along d (unit) from film point (fx, fy), as mray.cc's
static RayDiff lampFilmDiff( const LampCam& c, double fx, double fy, const gmVector3& o, const gmVector3& d ){
	mrt::mnee::D3 dx, dy;
	mrt::lamp::lensRays( c, fx, fy, mrt::mnee::d3( o[0], o[1], o[2] ), mrt::mnee::d3( d[0], d[1], d[2] ), dx, dy );
	RayDiff r;
	r.ox = r.oy = o;
	r.dx = gmVector3( dx.x, dx.y, dx.z );
	r.dy = gmVector3( dy.x, dy.y, dy.z );
	r.valid = true;
	return r;
}
// a point's camera ray (mrt-212: by the camera's lens, if it has one). false: the lens stops it
bool Scene::lampImageStart( double fx, double fy, double time, lampimage::CamRay& r ){
	LampCam moved;
	const LampCam& c = camMotion.camAt( lamp.cam, time, moved );		// mrt-209
	auto G = []( const mrt::mnee::D3& v ){ return gmVector3( v.x, v.y, v.z ); };
	if( lampImages.camRay ){ if( !lampImages.camRay( fx, fy, time, r ) ) return false; }
	else{
		r.o = G( c.eye );
		r.d = G( c.U ) * ( c.llu + fx * c.ru ) + G( c.Vv ) * ( c.llv + fy * c.rv ) + G( c.W ) * c.wr;
		r.d = r.d / r.d.length();
		r.w[0] = gmVector3( 1.0, 1.0, 1.0 );
	}
	r.diff = material::reliefPoints && texfilter::enabled ? lampFilmDiff( c, fx, fy, r.o, r.d ) : RayDiff();
	return true;
}

// every way of a film point's ray through glass alone to a lamp, given to `found`: the camera ray's way
//  through the glass, but both ways on at every surface, each kept with the chance lampimage::share() of the light it
//  lets through. The weaker first: a way with n others waiting has at most 2^-n of
//  the light, and under FAINT at most one of the two goes on, so the list is short.
//  Returns the rays it took (mrt-193, for the report)
//  mrt-193: and on by a sharp mirror share, one way (lamp_image.h)
//  mrt-203: from its first dispersive glass on at one wavelength, by the draw uLambda (one for all its branches).
//  a.T is without that one's colour weight, which what is found gets. The shares: glass_split.h strongest
// bodies: by their narrow lobes too (not in a cell without a mark, where such ways are not shared)
//  lam: a spectral scene's, four (mrt-202), and Way::lane is wanted
int Scene::glassWays( const lampimage::CamRay& start, double time, double uLambda, bool bodies, const std::function<void( const lampimage::Way& )>& give, const double* lam ){
	const double inf = std::numeric_limits<double>::infinity();
	struct At { gmVector3 from, d, T, W;  double k, p, e;  int len;  bool glass, mirror, coloured, lobe, body;  int bounces;  GlassList in;  RayDiff diff;  double lane[4]; } wait[lampimage::WAITING];		// glass, mirror: it has met one; lobe: and a rough mirror share last, `bounces` of them in all
	int n = 0;
	At a;
	a.from = start.o;
	a.d = start.d;
	a.T = gmVector3( 1.0, 1.0, 1.0 );
	a.W = a.T;		// (what the weights and the chances read: T, but at a body's lobe a fixed number for what is drawn, surface.h Pass)
	a.k = a.p = 1.0;  a.e = 0.0;  a.len = 0;
	a.glass = a.mirror = a.coloured = a.lobe = a.body = false;
	a.bounces = 0;
	a.diff = start.diff;
	for( double& l : a.lane ) l = 1.0;
	double lambda = 0.0;
	gmVector3 colour( 1, 1, 1 );
	auto litK = [&]( const gmVector3& T ){ return max3( a.coloured ? mul( T, colour ) : T ); };		// (k's light; p's)
	auto litP = [&]( const gmVector3& T ){ return a.coloured && !spectralOn ? T[mrt::split::strongest( colour[0], colour[1], colour[2] )] : max3( T ); };
	auto found = [&]( lampimage::Way w ){
		if( a.coloured ) w.T = mul( w.T, colour );
		if( lam ) for( int k = 0; k < 4; k++ ) w.lane[k] = a.lane[k];
		give( w );
	};
	if( beerOn ) glassAroundEye( a.from, time, a.in );		// mrt-203, Beer's law as in tracePath (scene.h GlassList)
	const int most = std::min( lampimage::FAR, settings.vertexLimit() - 1 );		// surfaces it goes on from: no more than the camera does (path.cc lastVertex)
	for( int rays = 1; ; rays++ ){
		const double t0 = a.len ? gmEPSILON : 0.0;
		ray_t ray;
		ray.set_origin( a.from );
		ray.set_dir( a.d );
		hit_t hit;
		surface_t* s = checkIntersections( ray, t0, inf, hit, time );
		const gmVector3 d = ray.get_dir_norm();
		double t = s ? hit.getT() : inf, tl;
		bool front = false, on = false;
		Light* lit = tracedLights.empty() ? nullptr : nearestLight( a.from, d, t0, t, tl, front );
		if( lit ) t = tl;
		if( a.len ) for( Light* k : lightsInScene )
			if( k->stops() && !( fireOnce && k->forFire && !a.bounces ) && k->hitBy( a.from, d, tl ) && tl < t && k->emitsToward( a.from ) ){ lit = k;  front = false; }
		const bool ends = mediaOn && lampImageScatters( a.from, d, t );		// mrt-211
		auto beerOf = [&]( const gmVector3& b ){ a.T = mul( a.T, b );  a.W = mul( a.W, b ); };
		auto beerIn = [&]( surface_t* g ){
			beerOf( beer( g, t, 0.0 ) );
			if( lam ) for( int k = 0; k < 4; k++ ) a.lane[k] *= beer( g, t, lam[k] )[0];
		};
		auto beerAll = [&](){ if( a.in.n ) beerIn( a.in.top() ); };		// mrt-203 (what does not end at a glass's face from inside)
		const bool finds = a.len && !a.lobe;		// (straight from a lobe: the camera's, and with `gloss_light_samples on` the light samples')
		if( !ends && !lit && s && finds && lampImages.glow && lampImageGlow( s ) ){		// mrt-211: its front (tracePath's side), and then on
			gmVector3 n = hit.getNormal();
			n.normalize();
			const std::array<double, 4> was = { a.lane[0], a.lane[1], a.lane[2], a.lane[3] };		// (behind it the way's own glass is asked again)
			if( a.in.n && lam ) for( int k = 0; k < 4; k++ ) a.lane[k] *= beer( a.in.top(), t, lam[k] )[0];
			if( dot( n, -d ) > 0.0 ) found( { lampimage::Kind::GLOW, s->getMaterial()->getEmission(), a.in.n ? mul( a.T, beer( a.in.top(), t, 0.0 ) ) : a.T, a.k, a.mirror, a.p,
				a.e > 0.0 ? a.e * emitterPdfArea( s, time ) * t * t / std::max( 1e-9, fabs( dot( hit.hasTrueNormal() ? hit.getTrueNormal() : n, d ) ) ) : 0.0, a.body } );
			for( int k = 0; k < 4; k++ ) a.lane[k] = was[k];
		}
		if( ends ){}
		else if( lit ){
			beerAll();
			// mrt-211: a spot's by its cone, from where the way meets it (path.cc LeK)
			const double cone = front && finds ? lit->spotToward( -d ) : 0.0;
			auto lampFound = [&]( size_t l, lampimage::Way w ){
				if( lam ){ w.lanes = 4;  for( int k = 0; k < 4; k++ ) w.LeK[k] = lampRadianceAt( lamp.lights[l], lam[k] ) * cone; }
				found( w );
			};
			if( cone > 0.0 ) for( size_t l = 0; l < lamp.lights.size(); l++ )
				if( lamp.lights[l] == lit ) lampFound( l, { lampimage::Kind::LAMP, lampImages.Le[l] * cone, a.T, a.k, a.mirror, a.p, a.e > 0.0 && settings.lightSampling
					? a.e * ( a.bounces == 1 ? lit->gridN() * lit->gridN() : 1 ) * lit->pdfToward( a.from, d, t ) : 0.0, a.body } );
		}
		else if( !s && finds && lampImages.sky ) found( { lampimage::Kind::SKY, env->Le( d ), a.T, a.k, a.mirror, a.p, a.e > 0.0 ? a.e * env->pdf( d ) : 0.0, a.body } );		// mrt-202: out to the map
		else if( s && lampGlass( s ) && a.len < most ){
			gmVector3 nn = hit.getNormal();
			nn.normalize();
			// mrt-193: the side by the true face, the way by the normal turned to the ray (lamp::glassWay)
			gmVector3 gface;
			const bool blended = glassFace( hit, nn, nn, gface );
			const bool entering = dot( d, gface ) < 0.0, facing = dot( d, nn ) < 0.0;
			if( !facing ) nn = -nn;
			material* m = s->getMaterial();
			if( !entering ) beerIn( s );
			else beerAll();
			if( m->isDispersive() ){
				// mrt-202: with spectra at the first of its four, spread evenly over the points as the one of an RGB scene, and with no colour weight of its own
				gmVector3 unused;
				if( !( lambda > 0.0 ) ) lambda = !spectralOn ? spectrum::sampleWavelength( uLambda, colour ) : lam ? lam[0] : cameraWavelength( uLambda, unused );
				if( spectralOn && !a.coloured ) for( int k = 0; k < 4; k++ ) a.lane[k] = k ? 0.0 : 4.0 * a.lane[0];
				a.coloured = true;
			}
			const double ior = m->getRefractIndexAt( lambda ), eta = entering ? 1.0 / ior : ior;
			const double ci = std::min( 1.0, -dot( d, nn ) ), s2 = eta * eta * std::max( 0.0, 1.0 - ci * ci );
			double F = 1.0, ct = 0.0;
			if( s2 < 1.0 ){
				ct = sqrt( 1.0 - s2 );
				const double rs = ( eta * ci - ct ) / ( eta * ci + ct ), rp = ( ci - eta * ct ) / ( ci + eta * ct );
				F = 0.5 * ( rs * rs + rp * rp );
			}
			const double w = litK( a.W ) / a.k, u = randDouble();
			const At was = a;
			// [0] the weaker way, followed now; [1] the other, which waits
			for( int q = 1; q >= 0; q-- ){
				const bool reflected = ( q == 0 ) == ( F <= 0.5 );
				const double share = reflected ? F : 1.0 - F;
				At b = was;
				b.T = b.T * share;
				for( double& l : b.lane ) l *= share;
				b.W = b.W * share;
				b.e = 0.0;
				b.p = lampimage::share( litP( b.W ) );
				if( !( q ? 1.0 - u < b.p / was.p : u < b.p / was.p ) || !( w > 0.0 ) ) continue;
				b.k = !was.bounces ? mrt::split::along( was.k, share, w, was.len ) : mrt::split::alongOne( was.k, share, w, was.len );
				b.d = reflected ? d + nn * ( 2.0 * ci ) : d * eta + nn * ( eta * ci - ct );
				const double l = b.d.length();
				if( !( l > gmEPSILON ) || !( b.k > 0.0 ) ) continue;
				b.d = b.d / l;
				if( blended && !mrt::lamp::glassWay( reflected, dot( d, gface ), dot( b.d, gface ) ) ) continue;
				b.from = ray.get_p();
				b.len = was.len + 1;
				b.diff = reflected ? texfilter::bounced( was.diff, hit, b.from, nn, facing ? 1.0 : -1.0, texfilter::OffGlass() )
					: texfilter::bounced( was.diff, hit, b.from, nn, facing ? 1.0 : -1.0, texfilter::IntoGlass{ eta } );
				b.glass = true;
				b.lobe = false;
				if( beerOn && !reflected ){ if( entering ) b.in.enter( s );  else b.in.leave( s ); }
				if( !q ){ a = b;  on = true; }
				else if( n < lampimage::WAITING ) wait[n++] = b;		// (always)
			}
		}
		else if( s && a.len < most && a.bounces < std::min( settings.bounceLimit(), lampimage::LOBES ) && ( lampImagePasses( s ) || ( bodies && lampImageBodyOn( s ) ) ) ){
			// mrt-193: a sharp mirror share, as path.cc's bounce takes it (`c < pMirror`): R and the chance from
			//  the material's own colour, the reflection off the normal turned to the ray. (bounceLimit: with
			//  `max_bounces 0` the camera ends at every surface but glass). Or a narrow rough one, by a draw of its lobe
			material* m = s->getMaterial();
			const bool body = bodies && lampImageBodyOn( s );
			ray.diff = a.diff;
			const lampimage::PointSide side = pointSide( s, ray, hit, time, d, body );
			const gmVector3& nn = side.n;
			beerAll();
			gmVector3 R = m->getReflect();
			for( int ch = 0; ch < 3; ch++ ) R[ch] = std::min( 1.0, std::max( 0.0, R[ch] ) );
			// (without its narrow lobes the camera's own chance, by the colour that it finds there: path.cc pMirror)
			const double pick = body || !lampMapped( m ) ? lampPlainPick( m, settings.tonemap != TONEMAP_NONE, body )
				: mirrorPick( mean3( R ), mean3( mul( settings.tonemap != TONEMAP_NONE ? tonemap::srgbDecode( side.albedo ) : side.albedo, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) ) ) );
			const double pm = lampPointPick( m, lampImagePasses( s ), body );
			At b = a;
			b.e = 0.0;
			if( body && ( pm <= 0.0 || randDouble() >= pm ) ){
				if( bodyOn( s, ray, hit, time, side, d, a.k, pick, pm, a.len, litK, litP, b ) && randDouble() < b.p / a.p ){
					b.from = ray.get_p();
					b.len = a.len + 1;
					b.diff = RayDiff();		// (none after a lobe, the camera's neither)
					a = b;  on = true;
				}
				if( on ) continue;
				if( !n ) return rays;
				a = wait[--n];
				continue;
			}
			b.lobe = m->getGloss() > 0.0;
			b.bounces += b.lobe;
			b.d = d - nn * ( 2.0 * dot( d, nn ) );
			const double g = b.lobe ? lobeOn( m, nn, d, b.d ) : 1.0;
			// (what the terminator leaves under relief: of the light, and not of what the weights read: path.cc surf.through)
			const double soft = side.relief ? mrt::surf::terminator( toLw( side.bare ), toLw( nn ), mrt::surf::cosBend( toLw( side.bare ), toLw( nn ) ), toLw( b.d ) ) : 1.0;
			b.T = mul( a.T, R ) * ( g * soft / pm );
			if( lam ) for( int k = 0; k < 4; k++ ) b.lane[k] = a.lane[k] * ( spectral::reflectance( R, lam[k] )[0] * g * soft / pm );
			b.W = mul( a.W, R ) * g;
			b.p = lampimage::share( litP( b.W ) );
			// (the camera's throughput after the share, T R / ( k pick ), is what its roulette reads)
			b.k = lampimage::alongMirror( a.k, pick / pm, litK( b.W ) * pm / ( a.k * pick ), a.len, a.glass && !b.bounces );
			const double l = b.d.length();
			// mrt-202: to the side of the true face it came from, as the camera's bounce (tracePath `through`)
			const bool through = hit.hasTrueNormal() && dot( d, hit.getTrueNormal() ) * dot( b.d, hit.getTrueNormal() ) >= 0.0;
			// (kept with the chance share() gives, as a way at glass)
			if( randDouble() < b.p / a.p && b.k > 0.0 && l > gmEPSILON && dot( b.d, nn ) > 0.0 && soft > 0.0 && !through ){
				b.d = b.d / l;
				b.from = ray.get_p();
				b.len = a.len + 1;
				b.mirror = true;
				b.diff = b.lobe ? RayDiff() : texfilter::bounced( a.diff, hit, b.from, nn, side.front ? 1.0 : -1.0, texfilter::OffMirror() );
				a = b;  on = true;
			}
		}
		if( on ) continue;
		if( !n ){
			return rays;
		}
		a = wait[--n];
	}
}

// the film point of a pinhole's or a thin lens's camera that sees along v from its point o of the lens; false: v leads back, or
//  (mrt-211) no film point sends a ray that way, by the lens words. seen: how strongly, by those (lamp.h filmSeen)
bool lampFilmOf( const LampCam& c, const gmVector3& o, const gmVector3& dir, double& fx, double& fy, double* seen ){
	const mrt::mnee::D3 v = mrt::mnee::d3( dir[0], dir[1], dir[2] );
	const double t = c.wr / dot( v, c.W );
	fx = ( dot( v, c.U ) * t - c.llu ) / c.ru;  fy = ( dot( v, c.Vv ) * t - c.llv ) / c.rv;
	if( t > 0.0 && c.radius > 0.0 ){
		const mrt::mnee::D3 q = mrt::mnee::d3( o[0], o[1], o[2] );
		mrt::lamp::thinFilm( c, q, q + v, fx, fy );
	}
	if( seen ) *seen = 1.0;
	if( !( t > 0.0 && c.halfDiag > 0.0 ) ) return t > 0.0;
	const double by = mrt::lamp::filmSeen( c, mrt::mnee::d3( o[0], o[1], o[2] ), fx, fy );
	if( seen ) *seen = by;
	return by > 0.0;
}

// a camera ray that glare has turned shares its light with the points of the film point it goes on as: with their footprint too
void Scene::lampTurnedDiff( const gmVector3& o, const gmVector3& d, double time, RayDiff& r ){
	if( !( material::reliefPoints && lampImages.on && lampImages.turn ) ) return;
	LampCam moved;
	const LampCam& c = camMotion.camAt( lamp.cam, time, moved );
	double fx, fy;
	if( lampFilmOf( c, o, d, fx, fy ) ) r = lampFilmDiff( c, fx, fy, o, d );
}

// by a body's narrow lobe the points, the bounce and the light samples share only in a marked cell: how many points a pixel are there
double Scene::lampImageCell( double fx, double fy ) const {
	const LampCam& c = lamp.cam;
	if( !( lampImages.on && lampImages.bodies && fx >= 0.0 && fy >= 0.0 && fx < c.w && fy < c.h ) ) return 0.0;
	const char o = lampImages.open[(size_t)fx + (size_t)fy * c.w];
	const int cells = lampImages.cells;
	const int mark = o ? lampImages.marked[(size_t)( fx * cells ) + (size_t)( fy * cells ) * ( (size_t)c.w * cells )] : 0;
	return mark ? lampImages.perPixel( mark, o ) : 0.0;
}
double Scene::lampImageMarked( const gmVector3& camFrom, const gmVector3& camDir, double time ){
	LampCam moved;
	const LampCam& c = camMotion.camAt( lamp.cam, time, moved );
	double fx = pixSamp.filmX, fy = pixSamp.filmY;		// (as lampImageWeight)
	const bool before = !( !lampImages.camRay || lampImages.turn ) || lampFilmOf( c, camFrom, camDir, fx, fy );
	return before ? lampImageCell( fx, fy ) : 0.0;
}

// the weight of a camera path along camDir that met a lamp by glass alone, by a way that k of the camera's
//  branches are expected to keep to and that lets T through (its brightest channel); light: what it brings, for the report
//  mirror: by a sharp mirror share on the way (mrt-193: counted apart)
double Scene::lampImageWeight( const gmVector3& camFrom, const gmVector3& camDir, double k, double T, double light, bool mirror, lampimage::Kind kind, double time ){
	LampCam moved;
	const LampCam& c = camMotion.camAt( lamp.cam, time, moved );		// mrt-209
	light *= pixSamp.glareW * pixSamp.share;		// mrt-211: (1 without glare) as the picture has it; mrt-209: and its part of the pass
	double fx = pixSamp.filmX, fy = pixSamp.filmY;		// mrt-212: behind a lens the sample's own
	const bool before = !( !lampImages.camRay || lampImages.turn ) || lampFilmOf( c, camFrom, camDir, fx, fy );		// (glare has turned the ray: another's)
	if( !( before && fx >= 0.0 && fy >= 0.0 && fx < c.w && fy < c.h ) || !lampImages.open[(size_t)fx + (size_t)fy * c.w] ){
		lampimage::addTo( counts.missed, light );
		counts.misses.fetch_add( 1, std::memory_order_relaxed );
		if( light > lampImages.n * lampImages.limit ) counts.strong.fetch_add( 1, std::memory_order_relaxed );
		return 1.0;
	}
	const bool sky = kind == lampimage::Kind::SKY, glow = kind == lampimage::Kind::GLOW;
	lampimage::addTo( glow ? counts.byCameraG : sky ? counts.byCameraS : mirror ? counts.byCameraM : counts.byCamera, light );
	( glow ? counts.findsG : sky ? counts.findsS : mirror ? counts.findsM : counts.finds ).fetch_add( 1, std::memory_order_relaxed );
	if( pixSamp.glareFar ) lampimage::addTo( counts.byCameraT, light );		// mrt-211
	const double cam = lampImages.n * k;
	// mrt-193: against the points of the cell this sample fell into (the marks: markLampImages, before any sample)
	const int cells = lampImages.cells;
	const int mark = lampImages.marked[(size_t)( fx * cells ) + (size_t)( fy * cells ) * ( (size_t)c.w * cells )];
	const double w = cam / ( cam + lampImages.perPixel( mark, lampImages.open[(size_t)fx + (size_t)fy * c.w] ) * lampimage::share( T ) );
	lampimage::addTo( counts.camWeighed, light * w );
	return w;
}

// mrt-211 (lamp_image.h): of a find v of the point whose ray leaves the lens at `from` along `along` (unit) the share F that the camera's glare turns, given out to the pixels it
//  would have come from. Returns how much of v landed in the frame
double Scene::lampImageTurn( const gmVector3& from, const gmVector3& along, double time, const gmVector3& v, LampPicture& turned, lampimage::Turned& did ){
	const lampimage::Table& T = lampImages;
	LampCam moved;
	const LampCam& c = camMotion.camAt( lamp.cam, time, moved );
	auto V = []( const mrt::mnee::D3& a ){ return optics::v3<double>( a.x, a.y, a.z ); };
	const optics::V3<double> W = V( c.W ), w = optics::v3<double>( along[0], along[1], along[2] );
	const double F = lamp.glare.share, cosW = optics::dot( w, W ), most = ceil( F * max3( v ) / ( T.white / lampimage::LIMIT * lampimage::TURN_STEP ) );
	const int M = most > lampimage::TURN_MOST ? lampimage::TURN_MOST : most > 1.0 ? (int)most : 1;
	const double u0 = randDouble(), v0 = randDouble();
	double landed = 0.0, far = 0.0, here = 1.0;		// here: how strongly the camera sees along the point's own ray, by its lens words
	double x, y;
	if( c.halfDiag > 0.0 && !lampFilmOf( c, from, along, x, y, &here ) ) return 0.0;		// (by a last bit alone: it started there)
	for( int i = 0; i < M; i++ ){
		// evenly spread over the pattern, as the points over a cell
		double a = u0 + i * 0.7548776662466927, b = v0 + i * 0.5698402909980532, g;
		a -= floor( a );  b -= floor( b );
		const optics::V3<double> w0 = optics::glareScatter<double>( lamp.glare.glare, w, a, b, g );
		const double cos0 = optics::dot( w0, W );
		double there;
		if( !( lampFilmOf( c, from, gmVector3( w0.x, w0.y, w0.z ), x, y, &there ) && x >= 0.0 && y >= 0.0 && x < c.w && y < c.h ) ){ did.lost++;  continue; }
		const double r = cosW / cos0, part = r * r * r * ( there / here ) * F / M;
		const double e[3] = { v[0] * part, v[1] * part, v[2] * part };
		turned.add( (size_t)x + (size_t)y * c.w, e, T.turnUnit );
		landed += part;
		if( optics::dot( w0, w ) < lampimage::TURN_FAR ) far += part;
	}
	did.far = far;
	did.parts += M;
	did.cut += most > lampimage::TURN_MOST;
	return landed;
}

// what a pixel's own points bring
gmVector3 Scene::lampImagePixel( uint64_t seed, size_t pixel, LampPicture& turned ){
	gmVector3 sum;
	if( !lampImages.open[pixel] ) return sum;
	rngSeed( seed ^ 0x5D8E3A1B7C4F2069ULL, (uint64_t)pixel );
	const size_t px = pixel % lamp.cam.w, py = pixel / lamp.cam.w;
	const int cells = lampImages.cells;
	uint64_t hits = 0, hitsM = 0, hitsS = 0, hitsG = 0, points = 0, rays = 0;
	lampimage::CamRay start;		// mrt-212
	double light = 0.0, lightM = 0.0, lightS = 0.0, lightG = 0.0, weighed = 0.0;		// (M: by a sharp mirror share, mrt-193)
	double lightB = 0.0, weighedB = 0.0;		// by a body's narrow lobe
	uint64_t hitsB = 0;
	lampimage::Turned did;		// mrt-211
	// mrt-193: cell by cell, each with the points its mark gives it
	for( int cy = 0; cy < cells; cy++ ) for( int cx = 0; cx < cells; cx++ ){
		const int mark = lampImages.marked[( px * cells + cx ) + ( py * cells + cy ) * ( (size_t)lamp.cam.w * cells )];
		const int count = lampImages.inCell( mark, lampImages.open[pixel] );
		const double P = lampImages.perPixel( mark, lampImages.open[pixel] );
		const double u0 = randDouble(), v0 = randDouble(), l0 = lamp.disperses || spectralOn ? randDouble() : 0.0;
		for( int i = 0; i < count; i++ ){
			// evenly spread over the cell (the R2 sequence, Roberts 2018), all shifted by one random step
			const double u = u0 + i * 0.7548776662466927, v = v0 + i * 0.5698402909980532;
			//  (with 1 cell: px + u - floor( u ), the film point of before the cells to the bit)
			const double fx = ( px * cells + cx + u - floor( u ) ) / cells, fy = ( py * cells + cy + v - floor( v ) ) / cells, time = randDouble();
			// mrt-203: and its wavelength, evenly over the same points (the golden ratio's sequence)
			const double l = l0 + i * 0.6180339887498949;
			if( !lampImageStart( std::min( fx, (double)px + 1 - lampimage::EDGE ), std::min( fy, (double)py + 1 - lampimage::EDGE ), time, start ) ) continue;
			double lam[4];
			gmVector3 lb[4];		// mrt-202: a spectral scene: four wavelengths a point, a quarter of the range apart, as the camera's
			if( spectralOn ) for( int k = 0; k < 4; k++ ) lam[k] = cameraWavelength( optics::heroU( std::min( l - floor( l ), 1.0 - 1e-9 ), k ), lb[k] );
			rays += glassWays( start, time, l - floor( l ), mark != 0, [&]( const lampimage::Way& w ){
				const double own = P * w.p, S = lampImages.n * ( w.k + w.e ) + own;
				const bool sky = w.kind == lampimage::Kind::SKY, glow = w.kind == lampimage::Kind::GLOW;
				gmVector3 E;
				if( spectralOn ) for( int k = 0; k < 4; k++ ) E += mul( w.lanes ? w.LeK[k] : w.Le, lb[k] ) * ( w.lane[k] / 4.0 );
				else E = mul( w.Le, w.T );
				const gmVector3 e = E / S;
				for( int i = 0; i < start.n; i++ ){
					if( start.pixel[i] == (int)pixel || !lampImages.camRay ){ sum += mul( e, start.w[i] );  continue; }
					const gmVector3 far = mul( e, start.w[i] );		// mrt-212: a wavelength that the lens sends elsewhere
					const double rgb[3] = { far[0], far[1], far[2] };
					turned.add( (size_t)start.pixel[i], rgb, lampImages.turnUnit );
				}
				( w.body ? weighedB : weighed ) += ( E[0] + E[1] + E[2] ) / 3.0 / S;
				( w.body ? lightB : glow ? lightG : sky ? lightS : w.mirror ? lightM : light ) += ( E[0] + E[1] + E[2] ) / 3.0 / own;		// (alone, the cell's points bring the mean of E / share: still the pixel's)
				( w.body ? hitsB : glow ? hitsG : sky ? hitsS : w.mirror ? hitsM : hits )++;
				if( lampImages.turn ){		// mrt-211: the share F of it goes to other pixels; for the report: some of that out of the picture
					const gmVector3 v = E / S;
					const double landed = lampImageTurn( start.o, start.d, time, v, turned, did ), alone = mean3( E ) / own;
					did.light += alone * did.far;
					( w.body ? weighedB : weighed ) += mean3( v ) * ( landed - lamp.glare.share );
					( w.body ? lightB : glow ? lightG : sky ? lightS : w.mirror ? lightM : light ) += alone * ( landed - lamp.glare.share );
				}
			}, spectralOn ? lam : nullptr );
		}
		points += count;
	}
	lampimage::addTo( counts.byPoints, light );
	lampimage::addTo( counts.pointsWeighed, weighed );
	counts.hits.fetch_add( hits, std::memory_order_relaxed );
	if( hitsB ){
		lampimage::addTo( counts.byPointsB, lightB );
		lampimage::addTo( counts.pointsWeighedB, weighedB );
		counts.hitsB.fetch_add( hitsB, std::memory_order_relaxed );
	}
	if( hitsM ){
		lampimage::addTo( counts.byPointsM, lightM );
		counts.hitsM.fetch_add( hitsM, std::memory_order_relaxed );
	}
	if( hitsS ){
		lampimage::addTo( counts.byPointsS, lightS );
		counts.hitsS.fetch_add( hitsS, std::memory_order_relaxed );
	}
	if( hitsG ){
		lampimage::addTo( counts.byPointsG, lightG );
		counts.hitsG.fetch_add( hitsG, std::memory_order_relaxed );
	}
	if( lampImages.turn ) sum = sum * ( 1.0 - lamp.glare.share );		// mrt-211: what the glare leaves here
	if( did.parts ){
		lampimage::addTo( counts.byPointsT, did.light );
		counts.parts.fetch_add( did.parts, std::memory_order_relaxed );
		counts.partsLost.fetch_add( did.lost, std::memory_order_relaxed );
		counts.partsCut.fetch_add( did.cut, std::memory_order_relaxed );
	}
	counts.points.fetch_add( points, std::memory_order_relaxed );
	counts.rays.fetch_add( rays, std::memory_order_relaxed );
	return sum;
}

void Scene::lampImageReport( void ){
	if( !lampImages.on ) return;
	const double n = lampImages.n;
	cerr << "lamp images: the lamps' light through glass alone, unweighted: by the camera's paths " << counts.byCamera / n << " (" << counts.finds << " finds), by the points "
		<< counts.byPoints << " (" << counts.hits << "); in pixels without points " << counts.missed / n << " (" << counts.misses << " finds, " << counts.strong << " of them over the limit)" << endl;
	// mrt-193: the ways that hold a sharp mirror share (not in the line above; the two agree in the mean)
	if( lampImages.mirror )
		cerr << "lamp images: the lamps' light by a " << ( lampImages.lobes ? "" : "sharp " ) << "mirror share, with glass or without, unweighted: by the camera's paths " << counts.byCameraM / n << " (" << counts.findsM
			<< " finds), by the points " << counts.byPointsM << " (" << counts.hitsM << ")" << endl;
	else cerr << "lamp images: no points by a sharp mirror share (MRT_POINT_MIRROR=0): the camera's alone, as before" << endl;
	if( lampImages.bodies )
		cerr << "lamp images: all light by a narrow lobe of a metal, a coat, a plastic or a highlight, in marked cells: by the points unweighted " << counts.byPointsB << " (" << counts.hitsB
			<< "), with their weights " << counts.pointsWeighedB << "; the rest of it by the camera's bounce and light samples" << endl;
	if( lampImages.sky )
		cerr << "lamp images: the environment map by those ways, unweighted: by the camera's paths " << counts.byCameraS / n << " (" << counts.findsS
			<< " finds), by the points " << counts.byPointsS << " (" << counts.hitsS << ")" << endl;
	if( lampImages.glow )
		cerr << "lamp images: glowing surfaces by those ways, unweighted: by the camera's paths " << counts.byCameraG / n << " (" << counts.findsG
			<< " finds), by the points " << counts.byPointsG << " (" << counts.hitsG << ")" << endl;
	// mrt-211: the same finds, those turned by over 5 degrees (TURN_FAR) alone: a wrong J shows here first
	if( lampImages.turn )
		cerr << "lamp images: of all of it, turned by the glare by over 5 degrees, unweighted: by the camera's paths " << counts.byCameraT / n << ", by the points " << counts.byPointsT << "; " << counts.parts << " parts given out ("
			<< (double)counts.parts / std::max<uint64_t>( 1, counts.rays ) << " for each of the counting points' rays), " << counts.partsLost << " of them outside the picture, "
			<< counts.partsCut << " finds in the most parts there may be (" << lampimage::TURN_MOST << ")" << endl;
	// mrt-193: what is in the picture, all kinds. The two weights add to 1 at every film point, so the sum is the light (the points' unweighted sums together), for any marks
	cerr << "lamp images: the same with their weights: the camera's " << counts.camWeighed / n << " + the points' " << counts.pointsWeighed << " = " << counts.camWeighed / n + counts.pointsWeighed
		<< ", against " << counts.byPoints + counts.byPointsM + counts.byPointsS + counts.byPointsG << endl;
	// mrt-193: the cells. With every cell full (MRT_POINT_SHARE=1) the counting points are `all` and their rays the method's before the cells
	const lampimage::Table& T = lampImages;
	const double cellsAll = (double)T.pixels.size() * T.cells * T.cells, all = (double)T.pixels.size() * T.points;
	const double marked = counts.cellsMarked / cellsAll;
	cerr << "lamp images: " << counts.cellsMarked << " of " << (uint64_t)cellsAll << " cells marked (" << marked << "); marking points " << counts.markPoints << " (" << counts.markRays
		<< " rays), counting points " << counts.points << " (" << counts.rays << " rays): " << ( counts.markPoints + counts.points ) / all << " of the " << (uint64_t)all
		<< " points of full cells" << endl;
}
