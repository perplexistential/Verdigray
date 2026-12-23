// Paths from the lamps through glass to the camera: see lamp_paths.h.

#include "scene.h"
#include "lamp_paths.h"
#include "photon.h"
#include "traced_camera.h"
#include "functions.h"
#include "rng.h"
#include "sampler.h"
#include "accel.h"
#include "texfilter.h"
#include "tonemap.h"
#include "microfacet.h"
#include "skin_lamp.h"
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

LampCheck lampCheck;
thread_local std::vector<merge::Hit>* merge::sink = nullptr;

bool LampTracer::startsAt( surface_t* s ) const { return everywhere ? lampGlass( s ) : aimsAt( s ); }

bool lampMirror( surface_t* s, bool glossCone ){
	material* m = s->getMaterial();
	return m->isReflective() && !m->isMetal() && !m->isLayered() && !m->isHair() && !m->isThinWalled()
		&& !( m->isDielectric() && m->getRefractIndex() > 0.0 ) && m->getGloss() <= 0.0
		&& !photonFallbackCaster( m, glossCone ) && reliefFree( m ) && !s->movesWithTime() && !whittedShades( m );
}

// mrt-193: what is true of a surface where path.cc's bounce comes to `c < pMirror` with no gloss
bool lampMirrorShare( surface_t* s ){
	material* m = s->getMaterial();
	return m->isReflective() && max3( m->getReflect() ) > 0.0 && m->getGloss() <= 0.0 && !m->isMetal() && !m->isLayered()
		&& !( m->isHair() && !strcmp( s->name(), "hair" ) ) && !( m->isDielectric() && m->getRefractIndex() > 0.0 ) && !whittedShades( m );
}
bool lampImageMirror( surface_t* s ){
	material* m = s->getMaterial();
	return lampMirrorShare( s ) && !m->isTextureMapped() && !m->usesUVs() && !m->hasProcTexture() && !s->movesWithTime();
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

bool glassFace( hit_t& hit, const gmVector3& n, const gmVector3& bare, gmVector3& face ){
	if( hit.hasTrueNormal() ) face = hit.getTrueNormal();
	else{
		face = bare;
		if( bare[0] == n[0] && bare[1] == n[1] && bare[2] == n[2] ) return false;		// flat, no bump: as before
	}
	face.normalize();		// (outward as the face is, not turned to n: a strong bump may turn n past it)
	return true;
}

// mrt-173: the GGX highlight's albedo toward the camera (cosO: against the shading normal), which
//  the walk under it loses, as tracePath's Eo; pS: its pick there, from the material's own colour
//  as path.cc's lampPS. 0: no such highlight. (glossyF has the same two inline: sharing this
//  function changes how the compiler rounds there, and so the last bit of its light)
// mrt-194 (skin_lamp.h): the highlight is skin's two lobes and fuzz (tracePath's `gen`), not the one lobe
static inline bool lampLobes( material* m, bool shadingPhong ){ return m->hasLobes() && !shadingPhong; }

//  own: for the path's own picks, at the light's cosine: skin's fuzz left out (skin_lamp.h lampOver)
static double lampCoat( material* m, const gmVector3& R, double cosO, bool linear, bool shadingPhong, double& pS, bool own = false ){
	pS = 0.0;
	if( lampLobes( m, shadingPhong ) )		// mrt-194 (skin_lamp.h): skin's lobes and fuzz
		return skin::lampOver( m, R, linear ? tonemap::srgbDecode( m->getColor() ) : m->getColor(), cosO, pS, !own );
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
	if( lampLobes( m, shadingPhong ) )		// mrt-194 (skin_lamp.h)
		return skin::lampF( m, kd, R, linear ? tonemap::srgbDecode( m->getColor() ) : m->getColor(), ns, wo, wi, dens );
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

gmVector3 lampRadianceOf( Light* l ){ return lampRadiance( l ); }

double Scene::lampDensity( Light* l ){
	for( Light* k : lamp.lights ) if( k == l ) return mean3( lampRadiance( l ) ) / lamp.total;
	return 0.0;
}
double Scene::lampDensity( surface_t* s ){
	return lamp.emitPower > 0.0 && emitterPdfArea( s ) > 0.0 && starSampled( s )
		? mean3( s->getMaterial()->getEmission() ) / lamp.total : 0.0;
}

void Scene::buildLampPaths( const LampCam& cam, const optics::LensSystem* lens, const LampGlare& glare, const char* cameraWhyNot ){
	lamp = LampTracer();
	if( settings.integrator != INTEGRATOR_PATH || !settings.lampPaths ) return;
	std::list<surface_t*> glass;
	for( surface_t* s : surfacesInScene ) if( lampGlass( s ) ) glass.push_back( s );
	if( glass.empty() && !settings.lampPathsEverywhere ) return;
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
	// the bounding spheres of a list of surfaces, the largest first (stable: scene-file order among equals)
	auto spheresOf = [&]( std::list<surface_t*>& list ){
		std::vector<AccelPrim> prims, shells;
		gatherAccelPrims( list, prims, shells );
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
		for( surface_t* s : list ){
			auto it = box.find( s );
			if( it == box.end() ) continue;
			LampTarget t;
			t.c = toD( ( it->second.first + it->second.second ) * 0.5 );
			t.r = ( it->second.second - it->second.first ).length() * 0.5;
			t.p = 0.0;
			// a sphere is its own bounding sphere (its box's is 1.7 times as large)
			if( !strcmp( s->name(), "sphere" ) ) t.r = ( (sphere*)s )->getRadius() * ( 1.0 + 1e-6 );
			if( t.r > 0.0 ) all.push_back( std::make_pair( t, s ) );
		}
		std::stable_sort( all.begin(), all.end(), []( const std::pair<LampTarget, surface_t*>& a, const std::pair<LampTarget, surface_t*>& b ){
			return a.first.r > b.first.r; } );
		return all;
	};
	std::vector<std::pair<LampTarget, surface_t*> > all = spheresOf( glass );
	if( all.size() > mrt::lamp::MAX_TARGETS ) all.resize( mrt::lamp::MAX_TARGETS );
	if( all.empty() && !settings.lampPathsEverywhere ) return;
	lamp.everywhere = settings.lampPathsEverywhere;
	// mrt-193: going everywhere, they aim at the surfaces with a sharp mirror share too. The lamp's
	//  light off such a share onto a matt surface the camera sees (lamp, mirror share, matt, eye) is
	//  the lamp paths' to find: the camera's bounce reaches it only by hitting the lamp's small image
	//  in the share, and its light samples cannot pass a mirror. By the cosine a lamp path meets a
	//  small object seldom, and then brings much (the wine's grapes: the fine sparkle on the table
	//  under them, MEASURED as the largest part of its variance). Aimed at the objects that make such
	//  light, as Jensen's photon maps send their caustic photons only toward specular objects
	//  ("Global Illumination using Photon Maps", 1996, section 3: "emitting photons towards the specular
	//  objects in the scene"). Weighed by the density of the mixture
	//  (pdfW), so a choice of noise, not of light
	std::vector<std::pair<LampTarget, surface_t*> > shiny;
	if( lamp.everywhere ){
		std::list<surface_t*> mirrors;
		for( surface_t* s : surfacesInScene ) if( lampMirrorShare( s ) && !s->movesWithTime() && !lampGlass( s ) ) mirrors.push_back( s );
		shiny = spheresOf( mirrors );
		// not one that holds a point of a lamp (a large mirror-like floor, say): from inside it the aim
		//  is every direction, and half of those leave the lamp backwards (adversarial review)
		std::vector<gmVector3> at;
		for( Light* l : lamp.lights ){
			gmVector3 n;
			double area;
			for( int k = 0; k < 5; k++ ) at.push_back( l->surfacePoint( k == 4 ? 0.5 : k & 1, k == 4 ? 0.5 : k >> 1, n, area ) );
		}
		if( lamp.emitPower > 0.0 ) for( const Emitter& e : emitters ) if( starSampled( e.surface ) ){
			at.push_back( e.a );
			if( !e.sphere ){ at.push_back( e.b );  at.push_back( e.c ); }
		}
		shiny.erase( std::remove_if( shiny.begin(), shiny.end(), [&]( const std::pair<LampTarget, surface_t*>& t ){
			for( const gmVector3& y : at ){
				const mrt::mnee::D3 v = toD( y ) - t.first.c;
				if( v.x * v.x + v.y * v.y + v.z * v.z <= t.first.r * t.first.r ) return true;
			}
			return false; } ), shiny.end() );
		if( all.size() + shiny.size() > mrt::lamp::MAX_TARGETS ) shiny.resize( mrt::lamp::MAX_TARGETS - all.size() );
	}
	// an equal share for each kind there is: by the cosine, at the glass, at the mirror shares. Each
	//  keeps at least a third of the paths it would have alone (a choice of noise, not of light)
	const int kinds = 1 + ( all.empty() ? 0 : 1 ) + ( shiny.empty() ? 0 : 1 );
	lamp.aimShare = !lamp.everywhere ? 1.0 : (double)( kinds - 1 ) / (double)kinds;
	const double toGlass = shiny.empty() ? 1.0 : all.empty() ? 0.0 : 0.5;
	for( auto& a : all ) a.first.p = toGlass / (double)all.size();
	for( auto& a : shiny ) a.first.p = ( 1.0 - toGlass ) / (double)shiny.size();
	lamp.glassTargets = (int)all.size();
	all.insert( all.end(), shiny.begin(), shiny.end() );
	// lamp paths a camera sample: EACH, and with all three kinds as many more as keep each kind its EACH / 2 (12:
	//  MEASURED on the wine at 1080 on the card, with 8 the glass and bottle had 7% and 11% more grain than before
	//  the mirror shares were aimed at, with 12 none; time +7%)
	lamp.each = lamp.everywhere ? settings.lampPathsEach > 0 ? settings.lampPathsEach : mrt::lamp::EACH * std::max( 2, kinds ) / 2 : 1;
	for( const auto& a : all ){ lamp.targets.push_back( a.first );  lamp.objects.push_back( a.second ); }
	if( !shiny.empty() ) cerr << "lamp paths: aimed at " << lamp.glassTargets << " glass object(s) and " << shiny.size() << " with a sharp mirror share, "
		<< 100.0 * lamp.aimShare << "% of them" << endl;
	lamp.allGlass = std::all_of( mneeGlassObjs.begin(), mneeGlassObjs.end(),
		[&]( surface_t* s ){ return lampGlass( s ) && lamp.startsAt( s ); } );
	lamp.cam = cam;
	lamp.lens = lens;
	lamp.glare = glare;
	if( cam.lens == mrt::lamp::LENS_TRACED ){		// here, not sooner: it takes a tenth of a second
		double r;
		if( !lampLensSetup( *lens, cam.ru * cam.rv * cam.filmScale * cam.filmScale, r, lamp.cam.gain, lamp.cam.dens ) ){
			cerr << "lamp paths: off (not with a lens this wide)" << endl;
			return;
		}
		lamp.cam.radius = r / lens->mmPerUnit;
	}
	// mrt-170, the glass balls to join through. Not with a lens: the join solves for the ray from
	//  the eye, and the camera's rays start all over the lens (mrt-178). The path tracer keeps that light
	int ballsLeft = 0;
	double covered = 0.0;
	std::vector<double> covers;
	if( settings.glassJoin ) for( surface_t* s : lamp.objects ){
		if( strcmp( s->name(), "sphere" ) || !lampGlass( s ) ) continue;
		sphere* b = (sphere*)s;
		const JoinBall q = { toD( b->getCenter() ), b->getRadius(), s->getMaterial()->getRefractIndex() };
		const double seen = q.r > 0.0 && q.n > 1.000001 ? mrt::glassjoin::covers( cam, q ) : 0.0;
		if( seen > 0.0 && cam.lens ){ ballsLeft++;  continue; }
		if( seen > 0.0 ){ lamp.balls.push_back( q );  lamp.ballObjs.push_back( s );  covers.push_back( std::min( 1.0, seen ) );  covered += covers.back(); }
	}
	uint64_t upTo = 0;
	for( double c : covers ){		// each at least 1 in 2^32, all together no more than 2^32
		const uint64_t share = 1 + (uint64_t)( c / std::max( 1.0, covered ) * ( 4294967296.0 - covers.size() ) );
		lamp.ballUpTo.push_back( upTo += share );
		lamp.ballOneIn.push_back( 4294967296.0 / share );
	}
	if( !lamp.balls.empty() ){
		std::vector<AccelPrim> all, edges;
		gatherAccelPrims( surfacesInScene, all, edges );
		all.insert( all.end(), edges.begin(), edges.end() );
		lamp.ballEmpty.assign( lamp.balls.size(), 1 );
		for( size_t i = 0; i < lamp.balls.size(); i++ ) for( const AccelPrim& p : all ){
			if( p.owner == lamp.ballObjs[i] ) continue;
			const JoinBall& q = lamp.balls[i];
			const double c[3] = { q.c.x, q.c.y, q.c.z };
			double d2 = 0.0;		// from the centre to the box
			for( int a = 0; a < 3; a++ ){ const double d = std::max( { p.lo[a] - c[a], c[a] - p.hi[a], 0.0 } );  d2 += d * d; }
			if( d2 <= q.r * q.r ){ lamp.ballEmpty[i] = 0;  break; }
		}
	}
	lamp.top = top;
	lamp.on = true;
	const size_t wax = settings.waxLampPaths ? std::count_if( surfacesInScene.begin(), surfacesInScene.end(), lampWax ) : 0;
	lamp.wax = wax > 0;
	lamp.gloss = settings.glossLampPaths;
	if( lamp.gloss ) cerr << "lamp paths: and on from glossy and waxy surfaces" << endl;
	if( lamp.wax ) cerr << "lamp paths: and on through " << wax << " waxy object(s)" << endl;
	cerr << "lamp paths: from " << lamp.lights.size() << " light(s)" << ( lamp.emitPower > 0.0 ? " and the emissive surfaces" : "" )
		<< ( lamp.everywhere ? " towards everything, and" : "" ) << " through " << lamp.glassTargets << " glass object(s)"
		<< ( cam.lens == mrt::lamp::LENS_THIN ? cam.radius > 0.0 ? ", joined to the thin lens" : ", joined to the eye" : cam.lens ? ", joined through the traced lens" : "" )
		<< ( cam.turn & mrt::lamp::TURN_GLARE ? ", spread by the glare" : "" ) << ( cam.turn & mrt::lamp::TURN_DIFFRACT ? ", spread by the diffraction" : "" ) << endl;
	if( ballsLeft ) cerr << "glass join: off (not with a lens or glare): " << ballsLeft << " glass ball(s) left to the path tracer" << endl;
	if( !lamp.balls.empty() )
		cerr << "glass join: to the camera through " << lamp.balls.size() << " glass ball(s) too, " << 100.0 * lamp.ballUpTo.back() / 4294967296.0 << "% of the time" << endl;
}

// mrt-171: the film points that see p by way of the lens point q, w the unit direction to it,
//  and their colours (the pinhole and the thin lens: one, white). dist: to where the camera's
//  rays start, the eye or q, or a traced lens's front glass
void Scene::lampSees( const LampCam& cam, const optics::LensSystem* lens, const gmVector3& p, const gmVector3& q, const gmVector3& w,
		LampSeen& at, double& dist, const double* uLambda, const LampGlare* glare ){
	at.n = 0;
	double g[optics::LAMP_TURN_DIMS];		// mrt-189
	if( cam.turn ) for( double& x : g ) x = randDouble();
	const optics::GlareView none = {};
	const optics::GlareView& G = cam.turn & mrt::lamp::TURN_GLARE ? glare->glare : none;
	const double F = cam.turn & mrt::lamp::TURN_GLARE ? glare->share : 0.0;
	double sx = 0.0, sy = 0.0;				// diffraction: the film point's shift at one nm
	if( cam.turn & mrt::lamp::TURN_DIFFRACT ){
		optics::samplePsf<double>( glare->psf.row, glare->psf.col, glare->psf.n, glare->psf.perUnit, g[2], g[3], sx, sy );
		sx *= glare->kPsf;  sy *= glare->kPsf;
	}
	auto put = [&]( double fx, double fy, const gmVector3& c ){
		if( !( fx >= 0.0 && fy >= 0.0 && fx < cam.w && fy < cam.h ) ) return;
		at.fx[at.n] = fx;  at.fy[at.n] = fy;  at.c[at.n++] = c;
	};
	double fx, fy;
	if( cam.lens != mrt::lamp::LENS_TRACED ){
		if( cam.lens == mrt::lamp::LENS_THIN ) mrt::lamp::thinFilm( cam, toD( q ), toD( p ), fx, fy );
		else if( !( mrt::lamp::pixelDensity( cam, toD( p ), toD( w ), fx, fy ) > 0.0 ) ) return;
		at.ux = fx;  at.uy = fy;
		if( !cam.turn ){ put( fx, fy, gmVector3( 1, 1, 1 ) );  return; }
		const gmVector3 axis = toG( cam.W ), U = toG( cam.U ), V = toG( cam.Vv );
		const optics::V3<double> d = optics::v3<double>( dot( w, U ), dot( w, V ), dot( w, axis ) ), t = optics::lampTurn<double>( G, F, d, g );
		if( !( t.z > 0.0 ) ) return;
		if( t.x != d.x || t.y != d.y ) mrt::lamp::thinFilm( cam, toD( q ), toD( q - ( U * t.x + V * t.y + axis * t.z ) ), fx, fy );
		const double f = d.z / t.z, f3 = f * f * f;
		if( !( cam.turn & mrt::lamp::TURN_DIFFRACT ) ){ put( fx, fy, gmVector3( f3, f3, f3 ) );  return; }
		const double u = randDouble();
		for( int k = 0; k < optics::HERO_N; k++ ){
			gmVector3 c;
			const double lam = cameraWavelength( optics::heroU( u, k ), c );
			put( fx - sx * lam / cam.ru, fy - sy * lam / cam.rv, c * ( f3 / optics::HERO_N ) );
		}
		return;
	}
	const optics::LensSystem& L = *lens;
	const gmVector3 e = q - toG( cam.eye );
	optics::V3<double> ql = optics::v3<double>( dot( e, toG( cam.U ) ) * L.mmPerUnit, dot( e, toG( cam.Vv ) ) * L.mmPerUnit, L.pupilZ );
	optics::V3<double> d = optics::v3<double>( dot( w, toG( cam.U ) ), dot( w, toG( cam.Vv ) ), dot( w, toG( cam.W ) ) );
	double back, f = 1.0;
	if( !( d.z > 0.0 ) || !optics::lampFront<double>( L, ql, d, back ) ) return;
	dist -= back / L.mmPerUnit;
	if( !( dist > 0.0 ) ) return;		// inside the lens
	if( cam.turn && !optics::lampTurnFront<double>( L, G, F, ql, d, g, f ) ) return;
	const double u = uLambda ? *uLambda : randDouble();
	for( int k = 0; k < optics::HERO_N; k++ ){
		gmVector3 c;
		const double lam = cameraWavelength( optics::heroU( u, k ), c );
		if( !optics::lampFilm<double>( L, ql, d, lam, fx, fy ) ) continue;
		if( cam.turn ){ fx -= sx * lam;  fy -= sy * lam; }
		put( ( -fx / cam.filmScale - cam.llu ) / cam.ru, ( -fy / cam.filmScale - cam.llv ) / cam.rv, cam.turn ? c * ( f / optics::HERO_N ) : c * ( 1.0 / optics::HERO_N ) );
	}
	at.ux = at.fx[0];  at.uy = at.fy[0];
}

// mrt-170 (gpu/shared/glass_join.h): the camera's specular paths to p, vertex v of a lamp path,
//  by way of ball b: each one that nothing blocks, given to add() with the direction c it leaves
//  p by, its density, Beer's law along it, its camera ray where textures are filtered, its pixel.
//  N, G: p's shading and true normal on its lit side
void Scene::joinBall( int b, const gmVector3& p, int v, const gmVector3& N, const gmVector3& G, double time,
		const std::function<void( const gmVector3&, double, const gmVector3&, ray_t*, size_t )>& add ){
	namespace gj = mrt::glassjoin;
	const JoinBall& q = lamp.balls[b];
	gj::Pair<mrt::mnee::D3, double> P;
	if( !gj::pairOf( q, lamp.cam.eye, toD( p ), P ) ) return;
	const gmVector3 eye = toG( lamp.cam.eye ), ext = lamp.ballObjs[b]->getMaterial()->getRefractExtinction();
	const double hair = 1e-6 * q.r;		// a segment stops this short of the ball
	const int maxVertices = settings.vertexLimit();
	for( int in = 0; in <= gj::MAX_IN; in++ ){
		if( v + in + 1 >= maxVertices ) break;		// the camera's path has these too
		double t[gj::MAX_WAYS];
		int way[gj::MAX_WAYS];
		const int k = gj::ways( P, q.n, in, t, way );
		for( int i = 0; i < k; i++ ){
			const double s = sin( t[i] );
			gmVector3 x[gj::MAX_IN + 3];		// the eye, the ball's points, p
			x[0] = eye;
			for( int j = 0; j <= in; j++ ) x[j + 1] = toG( gj::vertex( q, P, way[i], t[i], s, j ) );
			x[in + 2] = p;
			gmVector3 c = x[in + 1] - p, w = x[1] - eye;
			c.normalize();
			w.normalize();
			if( !( dot( c, G ) > 0.0 && dot( c, N ) > 0.0 ) ) continue;
			double fx, fy;
			if( !( mrt::lamp::pixelDensity( lamp.cam, toD( x[1] ), toD( w ), fx, fy ) > 0.0 )
				|| !( fx >= 0.0 && fy >= 0.0 && fx < lamp.cam.w && fy < lamp.cam.h ) ) continue;
			const double Pc = gj::density( lamp.cam, q, lamp.ballOneIn[b], toD( p ), toD( w ), in, dot( c, G ) );
			if( !( Pc > 0.0 ) ) continue;
			bool clear = true;
			for( int j = 0; j <= in + 1 && clear; j++ ){
				gmVector3 e = x[j + 1] - x[j];
				const double l = e.length();
				if( !( l > 2.0 * hair ) ){ clear = false;  break; }
				e = e / l;
				ray_t sr;
				sr.set_origin( x[j] );
				sr.set_dir( e );
				const double t0 = j ? hair : 0.0, t1 = l - ( j <= in ? hair : gmEPSILON );
				clear = j > 0 && j <= in && lamp.ballEmpty[b] ? !( hasTracedLights() && lightBlocks( sr, t0, t1 ) )
					: !occluded( sr, t0, t1, time );
				// a `geometry off` light stops a bounce (tracePath; not the camera's own ray)
				double tl;
				if( j && clear ) for( Light* L : lightsInScene )
					if( !L->isTraced() && L->hitBy( x[j], e, tl ) && tl < l && L->emitsToward( x[j] ) ) clear = false;
			}
			if( !clear ) continue;
			const double L = gj::inside( q.n, q.r, in, s );
			const gmVector3 through( exp( -ext[0] * L ), exp( -ext[1] * L ), exp( -ext[2] * L ) );
			ray_t cr;
			if( texfilter::enabled ){		// the camera ray's differentials, carried through the ball as tracePath does
				mrt::mnee::D3 dx, dy;
				mrt::lamp::pixelRays( lamp.cam, fx, fy, dx, dy );
				RayDiff rd;
				rd.ox = rd.oy = eye;
				rd.dx = toG( dx );
				rd.dy = toG( dy );
				rd.valid = true;
				for( int j = 1; j <= in + 1; j++ ){
					const gmVector3 n = ( x[j] - toG( q.c ) ) / q.r;
					const double sgn = j == 1 ? 1.0 : -1.0;		// turned against the ray
					const double eta = in == 0 || ( j > 1 && j <= in ) ? 0.0 : j == 1 ? 1.0 / q.n : q.n;		// 0: reflected
					const texfilter::Footprint fp = texfilter::footprint( rd, x[j], n );
					rd = texfilter::transfer( rd, x[j], fp, n * sgn, fp.dpdx * ( sgn / q.r ), fp.dpdy * ( sgn / q.r ),
						[eta]( const gmVector3& dd, const gmVector3& nv, gmVector3& o ){
							const double ci = std::min( 1.0, -dot( dd, nv ) );
							if( eta <= 0.0 ){ o = dd + nv * ( 2.0 * ci );  return true; }
							const double s2 = eta * eta * std::max( 0.0, 1.0 - ci * ci );
							if( s2 >= 1.0 ) return false;
							o = dd * eta + nv * ( eta * ci - sqrt( 1.0 - s2 ) );
							return true;
						} );
				}
				cr.set_origin( x[in + 1] );
				cr.set_dir( -c );
				cr.set_p( ( p - x[in + 1] ).length() );
				cr.diff = rd;
			}
			add( c, Pc, through, texfilter::enabled ? &cr : nullptr, (size_t)fx + (size_t)fy * lamp.cam.w );
		}
	}
}

// Lamp path number `index` of the seed's picture, its light added to `out`
void Scene::lampPath( uint64_t seed, uint64_t index, LampPicture& out ){
	rngSeed( seed ^ 0x1A3B5C7D9E0F2143ULL, index );
	const double inf = std::numeric_limits<double>::infinity();
	const int maxVertices = settings.vertexLimit();	// tracePath's
	const bool linear = settings.tonemap != TONEMAP_NONE;

	// a point on a lamp, by power; its radiance; the direction into a glass object's sphere
	gmVector3 y, ny, Le;
	Light* fromLight = nullptr;
	surface_t* fromSurf = nullptr;
	const double pick = randDouble() * lamp.total, a = randDouble(), b = randDouble();
	if( pick < lamp.emitPower ){
		double unused;
		surface_t* s = nullptr;
		Le = sampleEmitter( gmVector3(), pick / lamp.emitPower, a, b, y, ny, unused, &s );
		if( !starSampled( s ) ) return;
		fromSurf = s;
	}
	else{
		const size_t i = std::min( lamp.lights.size() - 1,
			(size_t)( std::upper_bound( lamp.lightPower.begin(), lamp.lightPower.end(), pick ) - lamp.lightPower.begin() ) );
		double area;
		y = lamp.lights[i]->surfacePoint( a, b, ny, area );
		Le = lampRadiance( lamp.lights[i] );
		fromLight = lamp.lights[i];
	}
	const double pA = mean3( Le ) / lamp.total;
	const bool aimed = !lamp.everywhere || ( lamp.aimShare > 0.0 && randDouble() < lamp.aimShare );
	const int K = (int)lamp.targets.size(), j = aimed ? mrt::lamp::pickTarget( lamp.targets.data(), K, randDouble() ) : 0;
	const double ua = randDouble(), ph = 2.0 * M_PI * randDouble();
	const double time = randDouble();		// in the shutter: what moves can stand in the light's way
	gmVector3 d;
	if( aimed ) d = toG( mrt::lamp::aim( lamp.targets[j], toD( y ), ua, sin( ph ), cos( ph ) ) );
	else{		// by the cosine about ny
		gmVector3 a1 = cross( fabs( ny[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), ny );
		a1.normalize();
		const double st = sqrt( ua );
		d = a1 * ( st * cos( ph ) ) + cross( ny, a1 ) * ( st * sin( ph ) ) + ny * sqrt( 1.0 - ua );
	}
	d.normalize();
	const double cosL = dot( ny, d );
	if( !( cosL > 0.0 && pA > 0.0 ) ) return;
	const double pw = lamp.pdfW( toD( y ), toD( d ), cosL );
	if( !( pw > 0.0 ) ) return;
	gmVector3 beta = Le * ( cosL / ( pA * pw ) );

	ray_t ray;
	ray.set_origin( y );
	ray.set_dir( d );
	const bool learns = lampAimLearns;		// mrt-179
	bool shiny = false;		// the last vertex was glass or a mirror
	// mrt-180: lamp::sampledRatio at the path's first surface x, 0 where that is glass or a mirror;
	//  xI, xPl: |cos| there against its shading normal, the light samples' density at x
	double sX = 0.0, xI = 0.0, xPl = 0.0;
	// the weight of a path that r (lamp::ratio) says is shared; r = 0: none
	auto part = [&]( double r ){ return lamp.everywhere ? r / ( 1.0 + sX + r ) : r / ( 1.0 + r ); };
	// (--lamp-check) light e of weight part( r ), before it
	auto check = [&]( const gmVector3& e, double r ){
		if( lampCheck.on && r > 0.0 ) LampCheck::add( lampCheck.lamp[sX > 0.0 ? 0 : 1], mean3( e ) * ( 1.0 + sX + r ) / r ); };
	double F = 1.0;			// mrt-180: the product of lamp::tilt so far; Fx: with this surface's own
	int matt = 0;			// matt vertices the path has bounced off
	bool onlyGlass = true;	// (mrt-193, the tags) nothing but glass between the lamp and here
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
		if( whittedShades( m ) || ( m->isHair() && !strcmp( s->name(), "hair" ) ) || m->cameraOnly() ) return;		// (mrt-194: material.h, the camera's paths' alone)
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
		const double Fx = F * lamp.tilt( si, gi );

		if( m->isDielectric() && m->getRefractIndex() > 0.0 ){
			if( !lampGlass( s ) || ( v == 1 && !lamp.startsAt( s ) ) ) return;
			// mrt-193: the side by the true face, the way by n turned to the light (lamp::glassWay, as tracePath)
			gmVector3 gface;
			const bool blended = glassFace( hit, n, n, gface );
			const bool entering = dot( d, gface ) < 0.0;
			if( !entering ){
				const gmVector3 e = m->getRefractExtinction();
				beta = mul( beta, gmVector3( exp( -e[0] * tHit ), exp( -e[1] * tHit ), exp( -e[2] * tHit ) ) );
			}
			const double ior = m->getRefractIndex(), eta = entering ? 1.0 / ior : ior;
			const gmVector3 nn = dot( d, n ) < 0.0 ? n : -n;
			const double inG = dot( d, gface );
			const double cosI = std::min( 1.0, si ), sin2T = eta * eta * std::max( 0.0, 1.0 - cosI * cosI );
			double fresnel = 1.0, cosT = 0.0;
			if( sin2T < 1.0 ){
				cosT = sqrt( 1.0 - sin2T );
				const double rs = ( eta * cosI - cosT ) / ( eta * cosI + cosT ), rp = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
				fresnel = 0.5 * ( rs * rs + rp * rp );
			}
			double through = 1.0;
			const bool reflected = randDouble() < fresnel;
			if( reflected ) d = d + nn * ( 2.0 * cosI );
			else{
				through = eta * eta;
				d = d * eta + nn * ( eta * cosI - cosT );
				// the path tracer carries radiance through glass without its eta^2; the same here,
				//  or a lamp or a camera inside the glass would be off by it
				beta = beta * ( eta * eta );
			}
			d.normalize();
			// (in mrt-180's place: lamp::faceAllows with `lamp_paths_everywhere`)
			if( blended && !mrt::lamp::glassWay( reflected, inG, dot( d, gface ) ) ) return;
			// light's own direction of travel at an interpolated normal (Veach 1997, 5.3.2)
			const double so = fabs( dot( d, n ) );
			if( !( so > 1e-9 ) ) return;
			beta = beta * ( fabs( dot( d, face ) ) * si / ( so * gi ) );
			if( lamp.everywhere ) F = Fx * lamp.tilt( dot( d, face ), so ) * through;
			ray.set_origin( p );
			ray.set_dir( d );
			shiny = true;
			continue;
		}
		if( v == 1 && !lamp.everywhere ) return;
		// mrt-180: lit by the lamp itself: joined straight to the camera it would be the path the
		//  light samples at the first surface are good at: not shared
		const bool straight = v == 1;
		if( straight ){
			xI = si;
			xPl = fromLight ? fromLight->pdfToward( p, -d, tHit ) : emitterPdfArea( fromSurf ) * tHit * tHit / cosL;
		}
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
		const bool lobed = !layer && lampLobes( m, settings.shadingPhong );		// mrt-194 (skin_lamp.h): never matt, its fuzz is no cosine
		const bool matte = !layer && !lobed && m->getSpecularStrength() <= 0.0 && !m->hasSubsurface();
		// mrt-169: glossy or waxy, joined to the camera with its whole f (the path tracer's
		//  evalF: the GGX highlight over the coupled diffuse, a random walk's share left out of
		//  the diffuse; the walk's light comes below); a path does not go on from it as
		//  matt. Not the profile's subsurface (path.cc lampGloss)
		const bool gloss = !layer && !matte && ( !m->hasSubsurface() || m->subsurfaceWalk() );
		const gmVector3 N = dot( d, n ) < 0.0 ? n : -n, G = dot( d, face ) < 0.0 ? face : -face;
		if( dot( N, G ) <= 0.0 ) return;		// lit on one side by the face, on the other by its smooth normal

		if( learns ){		// (in steps of a power of two of the lamps' power: a sum in any order is the same)
			const double unit = ldexp( lamp.total, -28 );
			if( shiny ) lampAim->record( p, -d, unit * floor( mean3( beta ) / unit + 0.5 ) );
			shiny = false;
		}

		// joined to the camera
		// its light toward c there, seen with density Pc; kdS: the albedo as the camera sees it; false: not shared
		//  mrt-197: cnt: byBlock.share() of the pixel it lands on: the camera's samples there over the picture's, which
		//  makes its paths that much denser than Pc in the weight alone (path.cc lampSeenAt does the same). again: the
		//  same hit for another pixel, not counted twice by --lamp-check
		auto shared = [&]( const gmVector3& c, double Pc, const gmVector3& kdS, gmVector3& e, double cnt, bool again = false ) -> bool {
			if( matte ){
				const double r = mrt::lamp::ratio( lamp.paths(), pA, pw, cosL, Pc * cnt * Fx );
				e = mul( beta, kdS ) * ( si / ( gi * M_PI ) * Pc * part( r ) );
				if( !again ) check( e, r );
				return true;
			}
			gmVector3 fc;
			double dens;
			if( layer ){		// (kdS: R is 0)
				double pdf;
				if( !lampLayered( m, kdS, p, N, c, -d, fc, pdf ) ) return false;
				dens = mrt::lamp::glossySeen( 1.0, 1.0, dot( N, -d ), pdf );
			}
			else fc = glossyF( m, kdS, R, N, c, -d, linear, settings.shadingPhong, dens );
			const double r = mrt::lamp::ratio( lamp.paths(), pA, pw, cosL, Pc * cnt * dens * Fx );
			e = mul( beta, fc ) * ( Pc * part( r ) / gi );
			if( !again ) check( e, r );
			return true;
		};
		if( !learns && !straight && ( matte || gloss || layer ) && matt < most ){
			const LampCam& cam = lamp.cam;
			gmVector3 q = toG( cam.eye );		// mrt-171: or a point on the lens
			if( cam.lens ){
				const double u = randDouble(), w = randDouble();
				q = toG( mrt::lamp::lensPoint( cam, u, w ) );
			}
			gmVector3 c = q - p;
			double dist = c.length();
			c = c / dist;
			double fx, fy;
			if( dot( c, G ) > 0.0 && dot( c, N ) > 0.0 ){
				// Pc: the camera's density, for the weight; gain: a pixel's light over it (1 but for a traced lens)
				double Pc = cam.lens ? mrt::lamp::lensDensity( cam, toD( q ), toD( p ), toD( face ) )
					: mrt::lamp::pixelDensity( cam, toD( p ), toD( face ), fx, fy );
				double gain = 1.0;
				if( cam.lens == mrt::lamp::LENS_TRACED ){ Pc *= cam.dens;  gain = cam.gain / cam.dens; }
				LampSeen at;
				if( Pc > 0.0 ) lampSees( cam, lamp.lens, p, q, c, at, dist, nullptr, &lamp.glare );
				if( at.n > 0 ){
					fx = at.ux;  fy = at.uy;
					ray_t sr;
					sr.set_origin( p );
					sr.set_dir( c );
					// the colour as the camera's path sees it: filtered over its pixel, and so the relief
					gmVector3 kdSeen = kd;
					bool flat = even;
					if( texfilter::enabled ){
						ray_t cr;
						cr.set_origin( cam.lens == mrt::lamp::LENS_TRACED ? p + c * dist : q );
						cr.set_dir( -c );
						cr.set_p( dist );
						mrt::mnee::D3 dx, dy;
						if( cam.lens ) mrt::lamp::lensRays( cam, fx, fy, toD( cr.get_origin() ), toD( -c ), dx, dy );
						else mrt::lamp::pixelRays( cam, fx, fy, dx, dy );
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
						double cnt = -1.0;		// (a traced lens lands a hit on up to 4 pixels: each with its own count)
						for( int k = 0; k < at.n; k++ ){
							const size_t pixel = (size_t)at.fx[k] + (size_t)at.fy[k] * cam.w;
							if( byBlock.share( pixel ) != cnt ){
								const bool again = cnt >= 0.0;
								cnt = byBlock.share( pixel );
								e = gmVector3();
								shared( c, Pc, kdSeen, e, cnt, again );
							}
							const double rgb[3] = { e[0] * at.c[k][0] * gain, e[1] * at.c[k][1] * gain, e[2] * at.c[k][2] * gain };
							out.add( pixel, rgb, lamp.unit );
						}
					}
				}
			}
		}

		// mrt-170: joined to the camera through a glass ball, or not (LampTracer::pickBall)
		const int ball = !learns && !straight && ( matte || gloss || layer ) && matt < most && !lamp.balls.empty() ? lamp.pickBall( randDouble() ) : -1;
		if( ball >= 0 ){
			joinBall( ball, p, v, N, G, time, [&]( const gmVector3& c, double Pc, const gmVector3& through, ray_t* cr, size_t pixel ){
				gmVector3 kdSeen = kd;
				bool flat = even;
				if( cr ){		// the colour filtered over the camera's pixel, as above
					hit_t at = hit;
					gmVector3 al;
					flat = look( *cr, at, al );
					kdSeen = mul( al, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) );
				}
				gmVector3 e;
				if( !flat || !( matte || layer || mean3( kdSeen ) > 0.0 ) || !shared( c, Pc, kdSeen, e, byBlock.share( pixel ) ) ) return;
				const double rgb[3] = { e[0] * through[0], e[1] * through[1], e[2] * through[2] };
				out.add( pixel, rgb, lamp.unit );
			} );
		}
		// mrt-174: joined to the camera through glass (mesh_join.h)
		if( !learns && !straight && meshJoin.on && ( matte || gloss || layer ) && even && matt < most && ( layer || aD > 0.0 ) && meshJoinable( s ) )
			meshFind( p, s, time, [&]( const meshjoin::Land& f, double often, double seenBy ){
				const gmVector3 c = f.back;
				if( v + f.chain.len >= maxVertices || !( dot( c, G ) > 0.0 && dot( c, N ) > 0.0 )
					|| !( f.fx >= 0.0 && f.fy >= 0.0 && f.fx < lamp.cam.w && f.fy < lamp.cam.h ) ) return;
				// f cos toward the lamp, and the camera's bounce there over cos / pi
				gmVector3 fc = kd * ( si / M_PI );
				double dens = 1.0;
				if( layer ){
					double pdf;
					if( !lampLayered( m, kd, p, N, c, -d, fc, pdf ) ) return;
					dens = mrt::lamp::glossySeen( 1.0, 1.0, dot( N, -d ), pdf );
				}
				else if( gloss ) fc = glossyF( m, kd, R, N, c, -d, linear, settings.shadingPhong, dens );
				const double r = mrt::lamp::ratio( lamp.paths(), pA, pw, cosL, seenBy * dens * Fx );
				const gmVector3 e = mul( mul( beta, fc ), f.T ) * ( part( r ) / ( gi * f.area * often ) );
				if( r > 0.0 ) meshjoin::addTo( meshjoin::counts.byLamp, mean3( e ) * ( 1.0 + sX + r ) / r );
				check( e, r );
				const double rgb[3] = { e[0], e[1], e[2] };
				merges.tag( (size_t)f.fx + (size_t)f.fy * lamp.cam.w, merge::TAG_MESH, mean3( e ) );
				out.add( (size_t)f.fx + (size_t)f.fy * lamp.cam.w, rgb, lamp.unit );
			} );

		// mrt-193: kept for the camera's paths that see this point through glass (merge.h): what the
		//  joins above cannot reach. The same hits the camera is joined to, with what their weight needs.
		//  (Not their `aD > 0`: the camera takes the surface's colour at its own point, not at the hit)
		if( merge::sink && !learns && !straight && ( matte || gloss || layer ) && even && matt < most && Fx > 0.0 ){
			merge::Hit h;
			for( int c = 0; c < 3; c++ ){ h.p[c] = p[c];  h.wi[c] = (float)-d[c];  h.power[c] = (float)( beta[c] / gi ); }
			h.kF = (float)( pA * pw * M_PI / ( cosL * Fx ) );
			h.sX = (float)sX;
			h.s = s;
			h.v = (uint16_t)std::min( v, 65535 );
			h.glass = onlyGlass;
			h.more = matt + 1 < most;		// (as the walk below: two bounces of the camera's)
			merge::sink->push_back( h );
		}

		// on
		if( layer || !even ) return;
		onlyGlass = false;
		if( randDouble() < pMirror ){
			if( m->getGloss() > 0.0 || photonFallbackCaster( m, settings.glossCone ) ) return;
			if( matt == 0 ) most = settings.bounceLimit() - 1;
			d = d - N * ( 2.0 * dot( d, N ) );
			d.normalize();
			shiny = true;
			if( dot( d, G ) <= 0.0 ) return;
			beta = mul( beta, R ) * ( fabs( dot( d, face ) ) / ( gi * pMirror ) );		// |d.n| is the same after it
			F = Fx * lamp.tilt( dot( d, face ), si );
		}
		else{
			const double wax = gloss && lamp.wax && aD > 0.0 && lampWax( s ) ? m->getSubsurfaceStrength() : 0.0;
			// mrt-176: from a glossy or waxy surface by the highlight's lobe (pS), the diffuse, or
			//  through the wax (pWalk), about as the light divides
			double pWalk = 1.0, pS = 0.0;
			if( lamp.gloss && gloss ){
				if( !( aD > 0.0 ) ) return;		// (path.cc: shared only with a diffuse)
				const double Eo = lampCoat( m, R, std::max( 1e-4, si ), linear, settings.shadingPhong, pS, true );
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
				if( straight ) sX = mrt::lamp::sampledRatio( xPl, xI, 1.0 );		// (the camera's walk comes out here: matt)
				if( !sssWalk( s, p, G, albedo, m->getSubsurfaceRadius(), time, x, nx, T, &e ) ) return;
				// (N: the camera's walk would leave at p with its normal turned inward)
				if( !e.ok || dot( N, e.in ) >= 0.0 ) return;
				const auto join = [&](){
				const LampCam& cam = lamp.cam;
				gmVector3 q = toG( cam.eye );		// mrt-171: or a point on the lens, as above
				if( cam.lens ){
					const double u1 = randDouble(), u2 = randDouble();
					q = toG( mrt::lamp::lensPoint( cam, u1, u2 ) );
				}
				gmVector3 c = q - x;
				double dist = c.length();
				c = c / dist;
				if( !( dot( c, e.face ) > 0.0 && dot( c, nx ) > 0.0 ) ) return;
				double fx, fy, pS, gain = 1.0;
				double Pc = cam.lens ? mrt::lamp::lensDensity( cam, toD( q ), toD( x ), toD( e.face ) )
					: mrt::lamp::pixelDensity( cam, toD( x ), toD( e.face ), fx, fy );
				if( cam.lens == mrt::lamp::LENS_TRACED ){ Pc *= cam.dens;  gain = cam.gain / cam.dens; }
				if( !( Pc > 0.0 ) ) return;
				LampSeen at;
				lampSees( cam, lamp.lens, x, q, c, at, dist, nullptr, &lamp.glare );
				if( !at.n ) return;
				const double k = m->getSubsurfaceStrength(), Eo = lampCoat( m, R, std::max( 1e-4, dot( c, nx ) ), linear, settings.shadingPhong, pS );
				const double cosS = dot( e.out, nx ), cosG = dot( e.out, e.face );
				const double seenW = mrt::lamp::walkSeen( Pc, k * ( 1.0 - pS ), cosS, cosG );
				if( !( seenW > 0.0 ) ) return;
				ray_t sr;
				sr.set_origin( x );
				sr.set_dir( c );
				if( occluded( sr, gmEPSILON, dist - gmEPSILON, time ) ) return;
				// (mrt-197: with the count of the pixel it lands on, as shared())
				gmVector3 e1;
				double cnt = -1.0;
				for( int j = 0; j < at.n; j++ ){
					const size_t pixel = (size_t)at.fx[j] + (size_t)at.fy[j] * cam.w;
					if( byBlock.share( pixel ) != cnt ){
						const bool again = cnt >= 0.0;
						cnt = byBlock.share( pixel );
						const double r = mrt::lamp::ratio( lamp.paths(), pA, pw, cosL, seenW * cnt * Fx );
						// 1 / pi: the matt bounce at p; the highlight dims the walk where the camera's goes in, as in tracePath
						e1 = mul( mul( beta, T ), gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) )
							* ( si / ( gi * M_PI * ( 1.0 - pMirror ) ) * k * ( 1.0 - Eo ) * cosS / cosG * Pc * part( r ) );
						if( !again ) check( e1 / pWalk, r );
					}
					const double rgb[3] = { e1[0] / pWalk * at.c[j][0] * gain, e1[1] / pWalk * at.c[j][1] * gain, e1[2] / pWalk * at.c[j][2] * gain };
					out.add( pixel, rgb, lamp.unit );
				}
				};
				if( !learns ) join();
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
				F = Fx * lamp.tilt( cosS, cosG );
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
				skin::Lobes lb;		// mrt-194: one of skin's two lobes, by its share
				if( lobed ) skin::lobesAt( m, -1.0, 0.0, lb );
				if( pS > 0.0 && randDouble() < pS ){
					const double u1 = randDouble(), u2 = randDouble();
					gmVector3 oL;
					if( lobed ) oL = lb.sample( wiL, u1, u2 );
					else{
						const gmVector3 wm = ggx::sampleVNDF( wiL, sA, sA, u1, u2 );
						oL = wm * ( 2.0 * dot( wiL, wm ) ) - wiL;
					}
					o = tX * oL[0] + tY * oL[1] + N * oL[2];
					o.normalize();
				}
				else o = cosineAbout( G );
				const double oN = dot( o, N ), oG = dot( o, G );
				if( !( oN > 0.0 && oG > 0.0 ) ) return;
				const gmVector3 oL( dot( o, tX ), dot( o, tY ), oN );
				const double pdf = ( 1.0 - pMirror ) * ( 1.0 - pWalk )
					* ( ( 1.0 - pS ) * oG / M_PI + ( pS > 0.0 ? pS * ( lobed ? lb.pdf( wiL, oL ) : ggx::pdfVNDF( wiL, oL, sA, sA ) ) : 0.0 ) );
				if( !( pdf > 0.0 ) ) return;
				double dens;		// of the camera's bounce at x toward the lamp
				const gmVector3 w = glossyF( m, kd, R, N, o, -d, linear, settings.shadingPhong, dens ) * ( oG / ( gi * pdf ) );
				if( straight ) sX = mrt::lamp::sampledRatio( xPl, xI, dens );
				const double live = std::min( 1.0, max3( w ) );
				if( !( live > 0.0 ) || randDouble() >= live ) return;
				beta = mul( beta, w ) / live;
				F = Fx;
				d = o;
				ray.set_origin( p );
				ray.set_dir( d );
				continue;
			}
			if( !matte || !( aD > 0.0 ) || ++matt >= most ) return;
			if( straight ) sX = mrt::lamp::sampledRatio( xPl, xI, 1.0 );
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
			F = Fx;
		}
		ray.set_origin( p );
		ray.set_dir( d );
	}
}

///////////// mrt-181: the lamps seen through the lens (gpu/shared/lens_lamps.h) /////////////

// Can a join stand for each point of s that a camera ray meets, once? A face is drawn as a fan of
//  triangles, which overlap if it is not convex, and buildEmitters drops the tiniest. bend: how far its
//  corners are from the plane of the first three, which the rays meet
static bool facesFit( surface_t* s, double r, double kept, double& bend ){
	if( strcmp( s->name(), "polygon" ) ) return true;
	polygon* poly = (polygon*)s;
	double whole = 0.0;
	bend = 0.0;
	for( int f = 0; f < poly->getNumFaces(); f++ ){
		plane* face = poly->getFacePtr( f );
		const int nv = face->getNumVertices();
		if( nv < 3 ) continue;
		std::vector<gmVector3> v;
		for( int k = 0; k < nv; k++ ){ gmVector4 x = face->getVertex( k );  v.push_back( FourToThree( &x ) - ( k ? v[0] : gmVector3() ) ); }
		gmVector3 sum, first = cross( v[1], v[2] );
		for( int k = 1; k + 1 < nv; k++ ) sum += cross( v[k], v[k + 1] );
		whole += sum.length() * 0.5;
		if( nv == 3 || !( sum.length() > 0.0 ) ) continue;
		if( !( first.length() > 0.0 ) ) return false;
		first.normalize();
		for( int k = 1; k + 1 < nv; k++ ){
			if( dot( cross( v[k], v[k + 1] ), sum ) < 0.0 ) return false;
			bend = std::max( bend, fabs( dot( v[k + 1], first ) ) );
		}
	}
	return bend <= 1e-2 * r && fabs( whole - kept ) <= 1e-3 * whole;
}

void Scene::buildLensLamps( const LampCam& cam, const optics::LensSystem* lens, double focus, const char* cameraWhyNot ){
	lensLamps = LensLamps();
	if( settings.integrator != INTEGRATOR_PATH || !settings.lensLamps || !cam.lens ) return;
	std::vector<LensLamps::Lamp> all;
	for( size_t i = 0; i < emitters.size(); ){		// a surface's faces are in a row
		const Emitter& e = emitters[i];
		size_t j = i;
		LensLamps::Lamp l;
		gmVector3 lo = e.a, hi = e.a;
		for( ; j < emitters.size() && emitters[j].surface == e.surface; j++ ){
			const Emitter& f = emitters[j];
			if( !f.sphere ) for( const gmVector3& x : { f.a, f.b, f.c } )
				for( int k = 0; k < 3; k++ ){ lo[k] = std::min( lo[k], x[k] );  hi[k] = std::max( hi[k], x[k] ); }
			l.area += f.area;
		}
		l.surface = e.surface;  l.Le = e.emission;
		if( e.sphere ){ l.c = e.a;  l.r = e.b[0];  l.area = 0.0; }
		else{ l.c = ( lo + hi ) * 0.5;  l.r = ( hi - lo ).length() * 0.5; }
		i = j;
		if( starSampled( l.surface ) && reliefFree( l.surface->getMaterial() ) && facesFit( l.surface, l.r, l.area, l.bend ) ) all.push_back( l );
	}
	for( Light* t : tracedLights ){
		if( t->getIsSpot() ) continue;
		LensLamps::Lamp l;
		gmVector3 n;
		double area;
		const gmVector3 corner = t->surfacePoint( 0.0, 0.0, n, area );
		l.light = t;  l.Le = lampRadiance( t );  l.c = t->getVector();
		l.r = ( corner - l.c ).length();		// a sphere's radius, a rectangle's half diagonal
		l.area = t->isRect() ? area : 0.0;
		all.push_back( l );
	}
	if( all.empty() ) return;
	const char* why = cameraWhyNot ? cameraWhyNot : mediaOn ? "fog or volumes" : spectralOn ? "lamps or materials with spectra"
		: settings.guiding ? "`guiding on`" : nullptr;
	if( why ){
		cerr << "lens lamps: off (not with " << why << ")" << endl;
		return;
	}
	lensLamps.cam = cam;
	lensLamps.lens = lens;
	if( cam.lens == mrt::lamp::LENS_TRACED ){
		double r;
		if( !lampLensSetup( *lens, cam.ru * cam.rv * cam.filmScale * cam.filmScale, r, lensLamps.cam.gain, lensLamps.cam.dens ) ){
			cerr << "lens lamps: off (not with a lens this wide)" << endl;
			return;
		}
		lensLamps.cam.radius = r / lens->mmPerUnit;
	}
	double sum = 0.0;
	for( LensLamps::Lamp& l : all ){
		l.p = max3( l.Le ) > 0.0 && l.r > 0.0 ? mrt::lenslamps::covers( lensLamps.cam, toD( l.c ), l.r, focus ) : 0.0;
		if( !( l.p > 0.0 ) ) continue;		// not in the picture
		sum += l.p;
		lensLamps.lamps.push_back( l );
		lensLamps.top = std::max( lensLamps.top, max3( l.Le ) );
	}
	if( !( sum > 0.0 ) ) return;
	for( LensLamps::Lamp& l : lensLamps.lamps ) l.p /= sum;
	double upTo = 0.0;
	auto pick = [&]( double p, size_t lamp, int emitter ){
		upTo += p;
		const double x = std::ldexp( upTo, 64 );
		lensLamps.picks.push_back( { x < std::ldexp( 1.0, 64 ) ? (unsigned long long)x : ~0ULL, (int)lamp, emitter } );
	};
	std::map<const surface_t*, size_t> number;
	for( size_t i = 0; i < lensLamps.lamps.size(); i++ ){
		const LensLamps::Lamp& l = lensLamps.lamps[i];
		if( l.area > 0.0 && l.surface ) number[l.surface] = i;
		else pick( l.p, i, -1 );
	}
	for( size_t k = 0; k < emitters.size(); k++ ){
		const auto n = number.find( emitters[k].surface );
		if( n != number.end() ) pick( lensLamps.lamps[n->second].p * emitters[k].area / lensLamps.lamps[n->second].area, n->second, (int)k );
	}
	lensLamps.picks.back().upTo = ~0ULL;
	lensLamps.perPixel = std::min( 1.0, mrt::lenslamps::JOINS * sum / lensLamps.pixels() );
	lensLamps.on = true;
	cerr << "lens lamps: " << lensLamps.lamps.size() << " of " << all.size() << " joined to the camera through its lens, about " << sum
		<< " pixels show them; " << lensLamps.perPixel << " join(s) a camera sample" << endl;
}

double Scene::lensLampShare( int i, const gmVector3& o, const gmVector3& w, const gmVector3& y, const gmVector3& ny ) const {
	namespace ll = mrt::lenslamps;
	mrt::mnee::D3 q;
	if( i < 0 || !ll::lensPointOf( lensLamps.cam, toD( o ), toD( w ), q ) ) return 1.0;
	const LensLamps::Lamp& l = lensLamps.lamps[i];
	double pw;
	if( l.area > 0.0 ){
		const gmVector3 e = y - toG( q );
		const double cosY = fabs( dot( ny, w ) );
		if( !( cosY > 0.0 ) ) return 1.0;
		pw = dot( e, e ) / ( l.area * cosY );
	}
	else{
		const double m = mrt::lamp::coneSize( LampTarget{ toD( l.c ), l.r }, q );
		if( !( m < 1.0 ) ) return 1.0;		// q inside it
		pw = 1.0 / ( 2.0 * M_PI * m );
	}
	const double g = ll::dirDensity( lensLamps.cam, -dot( w, toG( lensLamps.cam.W ) ) );
	// (mrt-197: joins go by the picture's count, the camera's rays by this pixel's: blocks.h)
	return 1.0 / ( 1.0 + ll::ratio( lensLamps.perPixel, lensLamps.pixels(), l.p, pw, g ) / byBlock.share( pixSamp.pixel ) );
}

void Scene::lensLampShift( uint64_t seed, unsigned long long* shift ) const {
	rngSeed( seed ^ 0x5D1C0A7E33B94F61ULL, 0 );
	for( int k = 0; k < mrt::lenslamps::DIMS; k++ ) shift[k] = rngNext();
}

// Join number `index` of the seed's picture, its light added to `out`
void Scene::lensLampJoin( uint64_t seed, uint64_t index, LampPicture& out ){
	namespace ll = mrt::lenslamps;
	double u[ll::DIMS];
	unsigned long long shift[ll::DIMS];
	lensLampShift( seed, shift );
	for( int k = 0; k < ll::DIMS; k++ ) u[k] = (double)( ( shift[k] + index * ll::evenStep( k ) ) >> 11 ) * std::ldexp( 1.0, -53 );
	const LampCam& cam = lensLamps.cam;
	const ll::Pick& pick = ll::pickOf( lensLamps.picks.data(), (int)lensLamps.picks.size(), shift[0] + index * ll::evenStep( 0 ) );
	const LensLamps::Lamp& l = lensLamps.lamps[pick.lamp];
	const gmVector3 q = toG( mrt::lamp::lensPoint( cam, u[1], u[2] ) );
	// the direction to a point of the lamp, and how far that is (a sphere: a bound)
	gmVector3 w;
	double far, pw = 0.0, near = 0.0;
	if( l.area > 0.0 ){
		gmVector3 y, ny;
		double unused;
		if( l.light ) y = l.light->surfacePoint( u[3], u[4], ny, unused );
		else{
			const Emitter& e = emitters[pick.emitter];
			const double su = sqrt( u[3] );
			y = e.a * ( 1.0 - su ) + e.b * ( su * ( 1.0 - u[4] ) ) + e.c * ( su * u[4] );
			ny = cross( e.b - e.a, e.c - e.a );
			ny.normalize();
		}
		w = y - q;
		far = w.length();
		w = w / far;
		const double cosY = -dot( ny, w );
		if( !( cosY > 0.0 ) ) return;		// its back: a front so near it that the hit below is taken for it has joins of its own
		pw = far * far / ( l.area * cosY );
		near = 1e-6 * far + 2.0 * l.bend / cosY;
	}
	else{
		const LampTarget t = { toD( l.c ), l.r };
		const double m = mrt::lamp::coneSize( t, toD( q ) ), ph = 2.0 * M_PI * u[4];
		if( !( m < 1.0 ) ) return;
		w = toG( mrt::lamp::aim( t, toD( q ), u[3], sin( ph ), cos( ph ) ) );
		w.normalize();
		far = ( l.c - q ).length() + l.r;
		pw = 1.0 / ( 2.0 * M_PI * m );
	}
	const double g = ll::dirDensity( cam, -dot( w, toG( cam.W ) ) );
	if( !( g > 0.0 ) ) return;
	LampSeen at;
	double dist = far;
	lampSees( cam, lensLamps.lens, q + w * far, q, -w, at, dist, &u[5] );
	if( !at.n ) return;
	// what the camera's ray along w meets must be this lamp, at this point, by its front
	const gmVector3 o = q + w * ( far - dist );
	ray_t ray;
	ray.set_origin( o );
	ray.set_dir( w );
	hit_t hit;
	const double inf = std::numeric_limits<double>::infinity();
	surface_t* s = checkIntersections( ray, 0.0, inf, hit, u[6] );
	const double tHit = s ? hit.getT() : inf;
	double tl;
	bool front;
	Light* met = tracedLights.empty() ? nullptr : nearestLight( o, w, 0.0, tHit, tl, front );
	if( l.light ? met != l.light || !front : met || s != l.surface ) return;
	if( l.area > 0.0 && fabs( ( met ? tl : tHit ) - dist ) > near ) return;		// another of its faces
	if( !met ){
		gmVector3 n = hit.getNormal();
		if( !( dot( n, w ) < 0.0 ) ) return;
		gmVector3 face;
		if( !lampFace( s, hit, n, face ) || !( dot( face, w ) < 0.0 ) ) return;
	}
	const double r0 = ll::ratio( lensLamps.perPixel, lensLamps.pixels(), l.p, pw, g );
	const double gain = cam.lens == mrt::lamp::LENS_TRACED ? cam.gain / cam.dens : 1.0;
	for( int k = 0; k < at.n; k++ ){
		const size_t pixel = (size_t)at.fx[k] + (size_t)at.fy[k] * cam.w;
		const double r = r0 / byBlock.share( pixel );		// (mrt-197: the count of the pixel it lands on, as lensLampShare)
		const gmVector3 e = l.Le * ( g * gain / ( l.p * pw ) * r / ( 1.0 + r ) );
		const double rgb[3] = { e[0] * at.c[k][0], e[1] * at.c[k][1], e[2] * at.c[k][2] };
		out.add( pixel, rgb, lensLamps.unit );
	}
}
