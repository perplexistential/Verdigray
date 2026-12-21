// Paths from the lamps through glass to the camera: see lamp_paths.h.

#include "scene.h"
#include "lamp_paths.h"
#include "photon.h"
#include "functions.h"
#include "rng.h"
#include "sampler.h"
#include "accel.h"
#include "texfilter.h"
#include "tonemap.h"
#include "microfacet.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>

using std::cerr;
using std::endl;

static inline gmVector3 mul( const gmVector3& a, const gmVector3& b ){
	return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] );
}
static inline double mean3( const gmVector3& c ){ return ( c[0] + c[1] + c[2] ) / 3.0; }
static inline double max3( const gmVector3& c ){ return std::max( c[0], std::max( c[1], c[2] ) ); }
static inline mrt::mnee::D3 toD( const gmVector3& v ){ return mrt::mnee::d3( v[0], v[1], v[2] ); }
static inline gmVector3 toG( const mrt::mnee::D3& v ){ return gmVector3( v.x, v.y, v.z ); }

// path.cc's surfaces that Whitted shades, where every path ends
static bool whittedShades( material* m ){
	return m->hasHatches() || m->hasStipple() || m->hasNprEdges() || m->hasToneShadingOn()
		|| !( m->isMetal() || m->hasShadingOn() || m->isLayered() );
}

bool lampGlass( surface_t* s ){
	material* m = s->getMaterial();
	return m->isDielectric() && m->getRefractIndex() > 0.0 && !m->isThinWalled() && !m->hasThinFilm()
		&& m->getBlur() <= 0.0 && !m->isDispersive() && reliefFree( m ) && !s->movesWithTime() && !whittedShades( m );
}

bool lampWax( surface_t* s ){
	material* m = s->getMaterial();
	return m->hasSubsurface() && m->subsurfaceWalk() && !m->isMetal() && !m->isLayered() && !m->isHair()
		&& !( m->isDielectric() && m->getRefractIndex() > 0.0 ) && !m->isTextureMapped() && !m->usesUVs()
		&& !m->hasProcTexture() && !s->movesWithTime() && !whittedShades( m );
}

bool lampFace( surface_t* s, hit_t& hit, const gmVector3& n, gmVector3& face ){
	if( s->movesWithTime() ) return false;
	face = n;
	const plane* f = hit.getFace();
	if( !f || hit.getSphereRadius() > 0.0 || !f->getCornerNormals() ) return true;
	face = f->faceNormal();
	face.normalize();
	if( dot( face, n ) < 0.0 ) face = -face;
	return true;
}

// mrt-173: the GGX highlight's albedo toward the camera (cosO: against the shading normal), which
//  the walk under it loses, as tracePath's Eo; pS: its pick there, from the material's own colour
//  as path.cc's lampPS. 0: no such highlight. (glossyF has the same two inline: sharing this
//  function changes how the compiler rounds there, and so the last bit of its light)
static double lampCoat( material* m, const gmVector3& R, double cosO, bool linear, bool shadingPhong, double& pS ){
	pS = 0.0;
	const double ks = m->getSpecularStrength();
	if( !( ks > 0.0 ) || shadingPhong ) return 0.0;
	const double ksG = std::min( 1.0, ks );
	const gmVector3 kS = gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) * ksG;
	const double Eo = ksG * m->specAlbedo( cosO );
	const gmVector3 base = linear ? tonemap::srgbDecode( m->getColor() ) : m->getColor();
	pS = mrt::lamp::specPick( mean3( kS ) * m->specAlbedo( cosO ),
		mean3( mul( base, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) ) ) * ( 1.0 - Eo ) );
	return Eo;
}

// mrt-169: a glossy or waxy surface's f cos toward wi, seen from wo (unit vectors; ns the shading
//  normal on their side), as tracePath's evalF has it: the GGX highlight over the coupled diffuse
//  (`shading phong`: the diffuse alone, its highlight is the light samples'), a random walk's
//  share left out of the diffuse. dens: lamp::glossySeen's factor over Pc, the lobe's pick from
//  the material's own colour as path.cc's lampPS. kd: the albedo as the camera sees it, x (1 - R)
static gmVector3 glossyF( material* m, const gmVector3& kd, const gmVector3& R, const gmVector3& ns,
		const gmVector3& wo, const gmVector3& wi, bool linear, bool shadingPhong, double& dens ){
	dens = 0.0;
	const double ci = dot( ns, wi );
	if( !( ci > 0.0 ) ) return gmVector3();
	const double dShare = 1.0 - ( m->hasSubsurface() ? m->getSubsurfaceStrength() : 0.0 );
	const double ks = m->getSpecularStrength();
	if( !( ks > 0.0 ) || shadingPhong ){
		dens = 1.0;
		return kd * ( dShare * ci / M_PI );
	}
	const double ksG = std::min( 1.0, ks ), sA = m->getSpecAlpha();
	const gmVector3 kS = gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) * ksG;
	gmVector3 tX = cross( fabs( ns[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), ns );
	tX.normalize();
	const gmVector3 tY = cross( ns, tX );
	gmVector3 woL( dot( wo, tX ), dot( wo, tY ), dot( wo, ns ) );
	if( woL[2] < 1e-4 ){ woL[2] = 1e-4;  woL.normalize(); }
	const gmVector3 wiL( dot( wi, tX ), dot( wi, tY ), ci );
	const double Eo = ksG * m->specAlbedo( woL[2] );
	const double coupling = ( 1.0 - Eo ) * ( 1.0 - ksG * m->specAlbedo( ci ) ) / ( 1.0 - ksG * m->getSpecEavg() );
	const gmVector3 base = linear ? tonemap::srgbDecode( m->getColor() ) : m->getColor();
	const double pS = mrt::lamp::specPick( mean3( kS ) * m->specAlbedo( woL[2] ),
		mean3( mul( base, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) ) ) * ( 1.0 - Eo ) );
	dens = mrt::lamp::glossySeen( 1.0, pS, ci, ggx::pdfVNDF( woL, wiL, sA, sA ) );
	return kd * ( dShare * ci / M_PI * coupling ) + mul( kS, ggx::evalCos( gmVector3( 0.04, 0.04, 0.04 ), woL, wiL, sA, sA ) );
}

// a direction about unit vector n, by the cosine
static gmVector3 cosineAbout( const gmVector3& n ){
	double x, z;
	concentricDisc( randDouble(), randDouble(), x, z );
	const double up = sqrt( std::max( 0.0, 1.0 - x * x - z * z ) );
	gmVector3 a = cross( fabs( n[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), n );
	a.normalize();
	return a * x + cross( n, a ) * z + n * up;
}

// a traced light's radiance (the same toward every point: scene.h, mrt-86)
static gmVector3 lampRadiance( Light* l ){
	gmVector3 n;
	double area;
	const gmVector3 y = l->surfacePoint( 0.5, 0.5, n, area );
	return l->getColor() * ( M_PI / l->solidAngle( y ) );
}

double Scene::lampDensity( Light* l ){
	for( Light* k : lamp.lights ) if( k == l ) return mean3( lampRadiance( l ) ) / lamp.total;
	return 0.0;
}
double Scene::lampDensity( surface_t* s ){
	return lamp.emitPower > 0.0 && emitterPdfArea( s ) > 0.0 && starSampled( s )
		? mean3( s->getMaterial()->getEmission() ) / lamp.total : 0.0;
}

void Scene::buildLampPaths( const LampCam& cam, const char* cameraWhyNot ){
	lamp = LampTracer();
	if( settings.integrator != INTEGRATOR_PATH || !settings.lampPaths ) return;
	std::list<surface_t*> glass;
	for( surface_t* s : surfacesInScene ) if( lampGlass( s ) ) glass.push_back( s );
	if( glass.empty() ) return;
	double top = 0.0;
	for( const Emitter& e : emitters ) if( starSampled( e.surface ) ){
		lamp.emitPower = emitterPower;
		top = std::max( top, max3( e.emission ) );
	}
	lamp.total = lamp.emitPower;
	for( Light* l : tracedLights ){
		if( l->getIsSpot() ) continue;
		gmVector3 n;
		double area;
		l->surfacePoint( 0.5, 0.5, n, area );
		const gmVector3 Le = lampRadiance( l );
		const double power = area * mean3( Le );
		if( !( power > 0.0 ) ) continue;
		lamp.total += power;
		lamp.lights.push_back( l );
		lamp.lightPower.push_back( lamp.total );
		top = std::max( top, max3( Le ) );
	}
	if( !( lamp.total > 0.0 ) ) return;
	// what they do not handle yet, for the whole picture
	const char* why = cameraWhyNot ? cameraWhyNot
		: mediaOn ? "fog or volumes"
		: spectralOn ? "lamps or materials with spectra"
		: settings.causticsMode != CAUSTICS_TRACED ? "`caustics photons`"
		: !settings.lightSampling ? "`light_sampling off`"
		: settings.guiding ? "`guiding on`" : nullptr;
	if( why ){
		cerr << "lamp paths: off (not with " << why << ")" << endl;
		return;
	}
	// the glass objects' bounding spheres, in scene-file order
	std::vector<AccelPrim> prims, shells;
	gatherAccelPrims( glass, prims, shells );
	std::map<surface_t*, std::pair<gmVector3, gmVector3> > box;
	for( const AccelPrim& p : prims ){
		const gmVector3 lo( p.lo[0], p.lo[1], p.lo[2] ), hi( p.hi[0], p.hi[1], p.hi[2] );
		auto it = box.find( p.surf );
		if( it == box.end() ){ box[p.surf] = std::make_pair( lo, hi );  continue; }
		for( int a = 0; a < 3; a++ ){
			it->second.first[a] = std::min( it->second.first[a], lo[a] );
			it->second.second[a] = std::max( it->second.second[a], hi[a] );
		}
	}
	std::vector<std::pair<LampTarget, surface_t*> > all;
	for( surface_t* s : glass ){
		auto it = box.find( s );
		if( it == box.end() ) continue;
		LampTarget t;
		t.c = toD( ( it->second.first + it->second.second ) * 0.5 );
		t.r = ( it->second.second - it->second.first ).length() * 0.5;
		// a sphere is its own bounding sphere (its box's is 1.7 times as large)
		if( !strcmp( s->name(), "sphere" ) ) t.r = ( (sphere*)s )->getRadius() * ( 1.0 + 1e-6 );
		if( t.r > 0.0 ) all.push_back( std::make_pair( t, s ) );
	}
	std::stable_sort( all.begin(), all.end(), []( const std::pair<LampTarget, surface_t*>& a, const std::pair<LampTarget, surface_t*>& b ){
		return a.first.r > b.first.r; } );
	if( all.size() > mrt::lamp::MAX_TARGETS ) all.resize( mrt::lamp::MAX_TARGETS );
	if( all.empty() ) return;
	for( const auto& a : all ){ lamp.targets.push_back( a.first );  lamp.objects.push_back( a.second ); }
	lamp.allGlass = std::all_of( mneeGlassObjs.begin(), mneeGlassObjs.end(),
		[&]( surface_t* s ){ return lampGlass( s ) && lamp.aimsAt( s ); } );
	lamp.cam = cam;
	lamp.top = top;
	lamp.on = true;
	const size_t wax = settings.waxLampPaths ? std::count_if( surfacesInScene.begin(), surfacesInScene.end(), lampWax ) : 0;
	lamp.wax = wax > 0;
	lamp.gloss = settings.glossLampPaths;
	if( lamp.gloss ) cerr << "lamp paths: and on from glossy and waxy surfaces" << endl;
	if( lamp.wax ) cerr << "lamp paths: and on through " << wax << " waxy object(s)" << endl;
	cerr << "lamp paths: from " << lamp.lights.size() << " light(s)" << ( lamp.emitPower > 0.0 ? " and the emissive surfaces" : "" )
		<< " through " << all.size() << " glass object(s)" << endl;
}

// Lamp path number `index` of the seed's picture, its light added to `out`
void Scene::lampPath( uint64_t seed, uint64_t index, LampPicture& out ){
	rngSeed( seed ^ 0x1A3B5C7D9E0F2143ULL, index );
	const double inf = std::numeric_limits<double>::infinity();
	const int maxVertices = settings.vertexLimit();	// tracePath's
	const bool linear = settings.tonemap != TONEMAP_NONE;

	// a point on a lamp, by power; its radiance; the direction into a glass object's sphere
	gmVector3 y, ny, Le;
	const double pick = randDouble() * lamp.total, a = randDouble(), b = randDouble();
	if( pick < lamp.emitPower ){
		double unused;
		surface_t* s = nullptr;
		Le = sampleEmitter( gmVector3(), pick / lamp.emitPower, a, b, y, ny, unused, &s );
		if( !starSampled( s ) ) return;
	}
	else{
		const size_t i = std::min( lamp.lights.size() - 1,
			(size_t)( std::upper_bound( lamp.lightPower.begin(), lamp.lightPower.end(), pick ) - lamp.lightPower.begin() ) );
		double area;
		y = lamp.lights[i]->surfacePoint( a, b, ny, area );
		Le = lampRadiance( lamp.lights[i] );
	}
	const double pA = mean3( Le ) / lamp.total;
	const int K = (int)lamp.targets.size(), j = std::min( K - 1, (int)( randDouble() * K ) );
	const double ua = randDouble(), ph = 2.0 * M_PI * randDouble();
	const double time = randDouble();		// in the shutter: what moves can stand in the light's way
	gmVector3 d = toG( mrt::lamp::aim( lamp.targets[j], toD( y ), ua, sin( ph ), cos( ph ) ) );
	d.normalize();
	const double cosL = dot( ny, d );
	if( !( cosL > 0.0 && pA > 0.0 ) ) return;
	const double pw = mrt::lamp::aimPdf( lamp.targets.data(), K, toD( y ), toD( d ) );
	if( !( pw > 0.0 ) ) return;
	gmVector3 beta = Le * ( cosL / ( pA * pw ) );

	ray_t ray;
	ray.set_origin( y );
	ray.set_dir( d );
	int matt = 0;			// matt vertices the path has bounced off
	int most = settings.bounceLimit();		// and may have: tracePath stops at a mirror once they are used up
	// vertex v: the camera's path to it and on to the lamp has v + 1, tracePath's limit maxVertices
	for( int v = 1; v < maxVertices; v++ ){
		hit_t hit;
		surface_t* s = checkIntersections( ray, gmEPSILON, inf, hit, time );
		if( !s ) return;
		d = ray.get_dir_norm();
		const double tHit = hit.getT();
		double tl;
		bool front;
		if( !tracedLights.empty() && nearestLight( ray.get_origin(), d, gmEPSILON, tHit, tl, front ) ) return;
		material* m = s->getMaterial();
		if( whittedShades( m ) || ( m->isHair() && !strcmp( s->name(), "hair" ) ) ) return;
		const gmVector3 p = ray.get_p();
		// a `geometry off` light stops a bounce (not a shadow ray): tracePath, going the other way
		for( Light* l : lightsInScene )
			if( !l->isTraced() && l->hitBy( p, -d, tl ) && tl < tHit && l->emitsToward( p ) ) return;
		gmVector3 n = hit.getNormal();
		n.normalize();
		gmVector3 face;
		if( !lampFace( s, hit, n, face ) ) return;
		const double gi = fabs( dot( d, face ) ), si = fabs( dot( d, n ) );
		if( !( gi > 1e-9 && si > 1e-9 ) ) return;

		if( m->isDielectric() && m->getRefractIndex() > 0.0 ){
			if( !lampGlass( s ) || ( v == 1 && !lamp.aimsAt( s ) ) ) return;
			const bool entering = dot( d, n ) < 0.0;
			if( !entering ){
				const gmVector3 e = m->getRefractExtinction();
				beta = mul( beta, gmVector3( exp( -e[0] * tHit ), exp( -e[1] * tHit ), exp( -e[2] * tHit ) ) );
			}
			const double ior = m->getRefractIndex(), eta = entering ? 1.0 / ior : ior;
			const gmVector3 nn = entering ? n : -n;
			const double cosI = std::min( 1.0, si ), sin2T = eta * eta * std::max( 0.0, 1.0 - cosI * cosI );
			double F = 1.0, cosT = 0.0;
			if( sin2T < 1.0 ){
				cosT = sqrt( 1.0 - sin2T );
				const double rs = ( eta * cosI - cosT ) / ( eta * cosI + cosT ), rp = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
				F = 0.5 * ( rs * rs + rp * rp );
			}
			if( randDouble() < F ) d = d + nn * ( 2.0 * cosI );
			else{
				d = d * eta + nn * ( eta * cosI - cosT );
				// the path tracer carries radiance through glass without its eta^2; the same here,
				//  or a lamp or a camera inside the glass would be off by it
				beta = beta * ( eta * eta );
			}
			d.normalize();
			// light's own direction of travel at an interpolated normal (Veach 1997, 5.3.2)
			const double so = fabs( dot( d, n ) );
			if( !( so > 1e-9 ) ) return;
			beta = beta * ( fabs( dot( d, face ) ) * si / ( so * gi ) );
			ray.set_origin( p );
			ray.set_dir( d );
			continue;
		}
		if( v == 1 ) return;
		// mrt-169: a metal or layered surface is joined to the camera with its own f, and ends the path
		const bool layer = m->isMetal() || m->isLayered();
		if( m->isLayered() && settings.layersWeighted ) return;		// (`layers weighted`: the path tracer's alone)

		// matt and mirror, as tracePath picks between them
		hit_t seen = hit;
		auto look = [&]( ray_t& from, hit_t& at, gmVector3& albedo ) -> bool {		// false: relief
			albedo = surfaceAlbedo( s, from, at, time );		// may tilt the normal
			if( linear ) albedo = tonemap::srgbDecode( albedo );
			gmVector3 nb = at.getNormal();
			nb.normalize();
			return nb[0] == n[0] && nb[1] == n[1] && nb[2] == n[2];
		};
		gmVector3 albedo;
		const bool even = look( ray, hit, albedo );
		gmVector3 R = !layer && m->isReflective() ? m->getReflect() : gmVector3();		// (path.cc: none on a metal or layers)
		for( int c = 0; c < 3; c++ ) R[c] = std::min( 1.0, std::max( 0.0, R[c] ) );
		const gmVector3 kd = mul( albedo, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) );
		const double aD = mean3( kd ), aR = mean3( R );
		const double pMirror = aR <= 0.0 ? 0.0 : aD <= 0.0 ? 1.0 : std::min( 0.95, std::max( 0.05, aR / ( aR + aD ) ) );
		const bool matte = !layer && m->getSpecularStrength() <= 0.0 && !m->hasSubsurface();
		// mrt-169: glossy or waxy, joined to the camera with its whole f (the path tracer's
		//  evalF: the GGX highlight over the coupled diffuse, a random walk's share left out of
		//  the diffuse; the walk's light comes below); a path does not go on from it as
		//  matt. Not the profile's subsurface (path.cc lampGloss)
		const bool gloss = !layer && !matte && ( !m->hasSubsurface() || m->subsurfaceWalk() );
		const gmVector3 N = dot( d, n ) < 0.0 ? n : -n, G = dot( d, face ) < 0.0 ? face : -face;
		if( dot( N, G ) <= 0.0 ) return;		// lit on one side by the face, on the other by its smooth normal

		// joined to the camera
		if( ( matte || gloss || layer ) && matt < most ){
			gmVector3 c = toG( lamp.cam.eye ) - p;
			const double dist = c.length();
			c = c / dist;
			double fx, fy;
			if( dot( c, G ) > 0.0 && dot( c, N ) > 0.0 ){
				const double Pc = mrt::lamp::pixelDensity( lamp.cam, toD( p ), toD( face ), fx, fy );
				if( Pc > 0.0 && fx >= 0.0 && fy >= 0.0 && fx < lamp.cam.w && fy < lamp.cam.h ){
					ray_t sr;
					sr.set_origin( p );
					sr.set_dir( c );
					// the colour as the camera's path sees it: filtered over its pixel, and so the relief
					gmVector3 kdSeen = kd;
					bool flat = even;
					if( texfilter::enabled ){
						ray_t cr;
						cr.set_origin( toG( lamp.cam.eye ) );
						cr.set_dir( -c );
						cr.set_p( dist );
						mrt::mnee::D3 dx, dy;
						mrt::lamp::pixelRays( lamp.cam, fx, fy, dx, dy );
						cr.diff.ox = cr.diff.oy = cr.get_origin();
						cr.diff.dx = toG( dx );
						cr.diff.dy = toG( dy );
						cr.diff.valid = true;
						gmVector3 al;
						flat = look( cr, seen, al );
						kdSeen = mul( al, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) );
					}
					// (a glossy surface with no diffuse: path.cc keeps all its light, aD > 0)
					if( flat && ( matte || layer || mean3( kdSeen ) > 0.0 ) && !occluded( sr, gmEPSILON, dist - gmEPSILON, time ) ){
						gmVector3 e;
						if( matte ){
							const double r = mrt::lamp::ratio( lamp.pixels(), pA, pw, cosL, Pc );
							e = mul( beta, kdSeen ) * ( si / ( gi * M_PI ) * Pc * r / ( 1.0 + r ) );
						}
						else if( layer ){		// (kdSeen: the albedo as the camera sees it, R is 0)
							gmVector3 fc;
							double pdf;
							if( lampLayered( m, kdSeen, p, N, c, -d, fc, pdf ) ){
								const double r = mrt::lamp::ratio( lamp.pixels(), pA, pw, cosL,
									Pc * mrt::lamp::glossySeen( 1.0, 1.0, dot( N, -d ), pdf ) );
								e = mul( beta, fc ) * ( Pc * r / ( gi * ( 1.0 + r ) ) );
							}
						}
						else{
							double dens;
							const gmVector3 fc = glossyF( m, kdSeen, R, N, c, -d, linear, settings.shadingPhong, dens );
							const double r = mrt::lamp::ratio( lamp.pixels(), pA, pw, cosL, Pc * dens );
							e = mul( beta, fc ) * ( Pc * r / ( gi * ( 1.0 + r ) ) );
						}
						const double rgb[3] = { e[0], e[1], e[2] };
						out.add( (size_t)fx + (size_t)fy * lamp.cam.w, rgb, lamp.unit );
					}
				}
			}
		}

		// on
		if( layer || !even ) return;
		if( randDouble() < pMirror ){
			if( m->getGloss() > 0.0 || photonFallbackCaster( m, settings.glossCone ) ) return;
			if( matt == 0 ) most = settings.bounceLimit() - 1;
			d = d - N * ( 2.0 * dot( d, N ) );
			d.normalize();
			if( dot( d, G ) <= 0.0 ) return;
			beta = mul( beta, R ) * ( fabs( dot( d, face ) ) / ( gi * pMirror ) );		// |d.n| is the same after it
		}
		else{
			const double wax = gloss && lamp.wax && aD > 0.0 && lampWax( s ) ? m->getSubsurfaceStrength() : 0.0;
			// mrt-176: from a glossy or waxy surface by the highlight's lobe (pS), the diffuse, or
			//  through the wax (pWalk), about as the light divides
			double pWalk = 1.0, pS = 0.0;
			if( lamp.gloss && gloss ){
				if( !( aD > 0.0 ) ) return;		// (path.cc: shared only with a diffuse)
				const double Eo = lampCoat( m, R, std::max( 1e-4, si ), linear, settings.shadingPhong, pS );
				const double wS = mean3( gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) ) * Eo, wD = aD * ( 1.0 - Eo );
				if( pS > 0.0 ) pS = mrt::lamp::specPick( mean3( gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) ) * Eo, wD );	// (by the texture's colour, not the material's)
				pWalk = wax > 0.0 ? std::min( 0.85, wax * wD / ( wS + wD ) ) : 0.0;
			}
			if( wax > 0.0 && ( !lamp.gloss || randDouble() < pWalk ) ){
				// mrt-173: through the wax, and where the light comes out joined to the camera. The
				//  camera's path has two bounces here (into the wax, and the white matt one at p) and
				//  one vertex more
				if( matt + 1 >= most || v + 1 >= maxVertices ) return;
				SssEnds e;
				gmVector3 x, nx, T;
				if( !sssWalk( s, p, G, albedo, m->getSubsurfaceRadius(), time, x, nx, T, &e ) ) return;
				// (N: the camera's walk would leave at p with its normal turned inward)
				if( !e.ok || dot( N, e.in ) >= 0.0 ) return;
				const auto join = [&](){
				gmVector3 c = toG( lamp.cam.eye ) - x;
				const double dist = c.length();
				c = c / dist;
				if( !( dot( c, e.face ) > 0.0 && dot( c, nx ) > 0.0 ) ) return;
				double fx, fy, pS;
				const double Pc = mrt::lamp::pixelDensity( lamp.cam, toD( x ), toD( e.face ), fx, fy );
				if( !( Pc > 0.0 && fx >= 0.0 && fy >= 0.0 && fx < lamp.cam.w && fy < lamp.cam.h ) ) return;
				const double k = m->getSubsurfaceStrength(), Eo = lampCoat( m, R, std::max( 1e-4, dot( c, nx ) ), linear, settings.shadingPhong, pS );
				const double cosS = dot( e.out, nx ), cosG = dot( e.out, e.face );
				const double seenW = mrt::lamp::walkSeen( Pc, k * ( 1.0 - pS ), cosS, cosG );
				if( !( seenW > 0.0 ) ) return;
				ray_t sr;
				sr.set_origin( x );
				sr.set_dir( c );
				if( occluded( sr, gmEPSILON, dist - gmEPSILON, time ) ) return;
				const double r = mrt::lamp::ratio( lamp.pixels(), pA, pw, cosL, seenW );
				// 1 / pi: the matt bounce at p; the highlight dims the walk where the camera's goes in, as in tracePath
				const gmVector3 e1 = mul( mul( beta, T ), gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) )
					* ( si / ( gi * M_PI * ( 1.0 - pMirror ) ) * k * ( 1.0 - Eo ) * cosS / cosG * Pc * r / ( 1.0 + r ) );
				const double rgb[3] = { e1[0] / pWalk, e1[1] / pWalk, e1[2] / pWalk };
				out.add( (size_t)fx + (size_t)fy * lamp.cam.w, rgb, lamp.unit );
				};
				join();
				if( !lamp.gloss ) return;
				// mrt-176: and on from there, evenly about the true face as from a matt surface
				matt += 2;
				v++;
				const double cosS = dot( e.out, nx ), cosG = dot( e.out, e.face );
				if( matt >= most || !( cosS > 0.0 && cosG > 0.0 ) ) return;
				d = cosineAbout( e.face );
				if( dot( d, nx ) <= 0.0 ) return;
				double unused;
				const double Eo = lampCoat( m, R, std::max( 1e-4, dot( d, nx ) ), linear, settings.shadingPhong, unused );
				const gmVector3 w = mul( T, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) )
					* ( si / ( gi * ( 1.0 - pMirror ) * pWalk ) * wax * ( 1.0 - Eo ) * cosS / cosG );
				const double live = std::min( 1.0, max3( w ) );
				if( !( live > 0.0 ) || randDouble() >= live ) return;
				beta = mul( beta, w ) / live;
				ray.set_origin( x );
				ray.set_dir( d );
				continue;
			}
			if( lamp.gloss && gloss ){		// mrt-176
				if( ++matt >= most ) return;
				const double sA = m->getSpecAlpha();
				gmVector3 tX = cross( fabs( N[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), N );
				tX.normalize();
				const gmVector3 tY = cross( N, tX );
				gmVector3 wiL( -dot( d, tX ), -dot( d, tY ), si );		// toward the light
				if( wiL[2] < 1e-4 ){ wiL[2] = 1e-4;  wiL.normalize(); }
				gmVector3 o;
				if( pS > 0.0 && randDouble() < pS ){
					const double u1 = randDouble(), u2 = randDouble();
					const gmVector3 wm = ggx::sampleVNDF( wiL, sA, sA, u1, u2 );
					const gmVector3 oL = wm * ( 2.0 * dot( wiL, wm ) ) - wiL;
					o = tX * oL[0] + tY * oL[1] + N * oL[2];
					o.normalize();
				}
				else o = cosineAbout( G );
				const double oN = dot( o, N ), oG = dot( o, G );
				if( !( oN > 0.0 && oG > 0.0 ) ) return;
				const gmVector3 oL( dot( o, tX ), dot( o, tY ), oN );
				const double pdf = ( 1.0 - pMirror ) * ( 1.0 - pWalk )
					* ( ( 1.0 - pS ) * oG / M_PI + ( pS > 0.0 ? pS * ggx::pdfVNDF( wiL, oL, sA, sA ) : 0.0 ) );
				if( !( pdf > 0.0 ) ) return;
				double unused;
				const gmVector3 w = glossyF( m, kd, R, N, o, -d, linear, settings.shadingPhong, unused ) * ( oG / ( gi * pdf ) );
				const double live = std::min( 1.0, max3( w ) );
				if( !( live > 0.0 ) || randDouble() >= live ) return;
				beta = mul( beta, w ) / live;
				d = o;
				ray.set_origin( p );
				ray.set_dir( d );
				continue;
			}
			if( !matte || !( aD > 0.0 ) || ++matt >= most ) return;
			const double live = std::min( 1.0, max3( kd ) );
			if( randDouble() >= live ) return;
			double x, z;
			concentricDisc( randDouble(), randDouble(), x, z );
			const double up = sqrt( std::max( 0.0, 1.0 - x * x - z * z ) );
			gmVector3 e1 = cross( fabs( G[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), G );
			e1.normalize();
			const gmVector3 e2 = cross( G, e1 );
			d = e1 * x + e2 * z + G * up;
			if( dot( d, N ) <= 0.0 ) return;
			beta = mul( beta, kd ) * ( si / ( gi * live * ( 1.0 - pMirror ) ) );
		}
		ray.set_origin( p );
		ray.set_dir( d );
	}
}
