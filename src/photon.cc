// *****************************************************************************
//    file: photon.cc
// purpose: The caustic photon map (photon.h): photon tracing from the lights
//          (Scene::buildCausticMap), the kd-tree, and the irradiance estimate.
//
// Only caustic paths, L S+ D, are stored: a photon leaves a light, passes
// through or off at least one specular surface (glass, liquid, a mirror lobe),
// and is stored where it first lands on a diffuse (Phong) surface. It is traced
// no further, except on along that surface's own mirror lobe. Photons that land
// on a diffuse surface before any specular one are dropped (direct light already
// covers them). The path integrator (path.cc) looks the map up at a path's first
// diffuse vertex and, from a diffuse bounce there, no longer adds light that it
// reaches through glass or a mirror, so that light is not counted twice.
//
// Photons are aimed at the specular objects only (Jensen 2001, section 5.1.2's
// projection maps, here simplified to one cone per light around the bounding
// sphere of every glass, liquid and mirror surface), so almost none are wasted.
//
// Light units, as path.cc's: a lamp's photons carry its power (scene.h). A point light
// of intensity I sends the flux I / (pdf_dir N), a lamp with a size or an emissive
// surface Le cos / (pdf_area pdf_dir N). Directional lights send parallel photons,
// irradiance pi C. Only an untraced area light (`geometry off`) has no falloff: its
// photons have the intensity pi C and are multiplied by the square of the length of
// their whole path when they are stored, to match its direct light.
//
// Dispersion (`dispersion ABBE`, spectrum.h): a photon that meets a dispersive
// glass picks one wavelength there, its power takes that wavelength's RGB weight,
// and every dispersive surface after refracts it with n(lambda), as tracePath does,
// so a prism's caustic splits into a rainbow.
//
// Not done: fog is ignored by the photons (no attenuation, no scattering);
// moving objects are traced at time 0; Whitted-shaded (NPR) and metal surfaces
// stop a photon without storing it.
// *****************************************************************************

#include "scene.h"
#include "photon.h"
#include "lamp_paths.h"
#include "functions.h"
#include "rng.h"
#include "accel.h"
#include "tonemap.h"
#include "spectrum.h"
#include "microfacet.h"
#include "surface_look.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>

///////////// the kd-tree (Jensen 2001, ch. 6) ////////////////////////////////

void CausticMap::buildRange( int lo, int hi ){
	if( hi - lo <= 0 )
		return;
	if( hi - lo == 1 ){
		photons[lo].axis = 0;
		return;
	}
	float bmin[3], bmax[3];
	for( int a = 0; a < 3; a++ ){ bmin[a] = std::numeric_limits<float>::max(); bmax[a] = -bmin[a]; }
	for( int i = lo; i < hi; i++ )
		for( int a = 0; a < 3; a++ ){
			bmin[a] = std::min( bmin[a], photons[i].pos[a] );
			bmax[a] = std::max( bmax[a], photons[i].pos[a] );
		}
	int axis = 0;
	for( int a = 1; a < 3; a++ )
		if( bmax[a] - bmin[a] > bmax[axis] - bmin[axis] ) axis = a;
	const int mid = ( lo + hi ) / 2;
	std::nth_element( photons.begin() + lo, photons.begin() + mid, photons.begin() + hi,
		[axis]( const Photon& x, const Photon& y ){ return x.pos[axis] < y.pos[axis]; } );
	photons[mid].axis = axis;
	buildRange( lo, mid );
	buildRange( mid + 1, hi );
}

void CausticMap::build( void ){
	buildRange( 0, (int)photons.size() );
}

// the k nearest so far: a max-heap on squared distance
struct KnnHeap {
	std::vector<std::pair<float,int>> h;
	int k;
	float maxD2;		// search radius^2: rMax^2 until k are found, then the k-th nearest
	void add( float d2, int i ){
		if( (int)h.size() < k ){
			h.push_back( { d2, i } );
			std::push_heap( h.begin(), h.end() );
			if( (int)h.size() == k ) maxD2 = h.front().first;
		}
		else if( d2 < h.front().first ){
			std::pop_heap( h.begin(), h.end() );
			h.back() = { d2, i };
			std::push_heap( h.begin(), h.end() );
			maxD2 = h.front().first;
		}
	}
};

void CausticMap::knn( int lo, int hi, const float q[3], KnnHeap& heap ) const {
	if( hi - lo <= 0 )
		return;
	const int mid = ( lo + hi ) / 2;
	const Photon& p = photons[mid];
	if( hi - lo > 1 ){
		const float d = q[p.axis] - p.pos[p.axis];
		if( d < 0.0f ){
			knn( lo, mid, q, heap );
			if( d * d < heap.maxD2 ) knn( mid + 1, hi, q, heap );
		}
		else{
			knn( mid + 1, hi, q, heap );
			if( d * d < heap.maxD2 ) knn( lo, mid, q, heap );
		}
	}
	const float dx = q[0] - p.pos[0], dy = q[1] - p.pos[1], dz = q[2] - p.pos[2];
	const float d2 = dx * dx + dy * dy + dz * dz;
	if( d2 < heap.maxD2 )
		heap.add( d2, mid );
}

gmVector3 CausticMap::irradiance( const gmVector3& p, const gmVector3& ns, const gmVector3& face ) const {
	if( photons.empty() )
		return gmVector3();
	thread_local KnnHeap heap;
	heap.h.clear();
	heap.h.reserve( k );
	heap.k = k;
	heap.maxD2 = (float)( rMax * rMax );
	const float q[3] = { (float)p[0], (float)p[1], (float)p[2] };
	knn( 0, (int)photons.size(), q, heap );
	if( heap.h.empty() )
		return gmVector3();
	// the disc the estimate covers: out to the k-th photon, or rMax if fewer were found
	const double r2 = (int)heap.h.size() == k ? heap.h.front().first : rMax * rMax;
	if( r2 <= 0.0 )
		return gmVector3();
	const double r = sqrt( r2 );
	gmVector3 sum;
	for( const auto& e : heap.h ){
		const Photon& ph = photons[e.second];
		// only light that arrived on the side we are looking at
		if( ph.dir[0] * ns[0] + ph.dir[1] * ns[1] + ph.dir[2] * ns[2] >= 0.0
				|| ph.dir[0] * face[0] + ph.dir[1] * face[1] + ph.dir[2] * face[2] >= 0.0 )
			continue;
		const double w = 1.0 - sqrt( e.first ) / r;		// cone filter, k = 1
		sum += gmVector3( ph.power[0], ph.power[1], ph.power[2] ) * w;
	}
	// cone filter normalisation 1 - 2 / (3k) = 1/3 (Jensen 2001, eq. 7.6)
	return sum / ( ( 1.0 / 3.0 ) * M_PI * r2 );
}

///////////// photon tracing ////////////////////////////////////////////////

static inline gmVector3 mulv( const gmVector3& a, const gmVector3& b ){
	return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] );
}
static inline double mean3v( const gmVector3& c ){ return ( c[0] + c[1] + c[2] ) / 3.0; }
static inline double max3v( const gmVector3& c ){ return std::max( c[0], std::max( c[1], c[2] ) ); }

static inline void frameAroundP( const gmVector3& w, gmVector3& a, gmVector3& b ){
	gmVector3 ref = fabs( w[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 );
	a = cross( ref, w );
	a.normalize();
	b = cross( w, a );
}

// a direction uniform in the cone of half-angle acos(cosMax) around axis
static inline gmVector3 sampleCone( const gmVector3& axis, double cosMax, double u, double v ){
	double c = 1.0 - u * ( 1.0 - cosMax ), s = sqrt( std::max( 0.0, 1.0 - c * c ) ), phi = 2.0 * M_PI * v;
	gmVector3 a, b;
	frameAroundP( axis, a, b );
	return a * ( s * cos( phi ) ) + b * ( s * sin( phi ) ) + axis * c;
}

// A spotlight (`spot_angle`, mrt-96): photons leave only inside its cone, with its
//  falloff (pbrt-v4 SpotLight::SampleLe). The cone sampled is the narrower of the
//  one to the target (axis, cosMax) and the spot's own: directions outside the
//  target cannot reach a caustic caster, directions outside the spot carry nothing,
//  so either is unbiased. Returns the direction and its pdf; the flux takes
//  spotToward(d). Before mrt-96 a spot sent photons in every direction (a bug: its
//  caustics landed outside the cone it lights).
static inline gmVector3 sampleLightCone( Light* L, gmVector3 axis, double cosMax, double u, double v, double& pdf ){
	if( L->getIsSpot() && L->getSpotCosOuter() > cosMax ){
		axis = L->getSpotDir();
		cosMax = L->getSpotCosOuter();
	}
	pdf = 1.0 / ( 2.0 * M_PI * ( 1.0 - cosMax ) );
	return sampleCone( axis, cosMax, u, v );
}

// One photon from o along d with flux phi. unfold: multiply by the squared path
//  length when stored (lights without falloff). Stores at the first diffuse
//  surface after a specular one (path.cc's dielectric and mirror rules).
void Scene::tracePhoton( gmVector3 o, gmVector3 d, gmVector3 phi, bool unfold, bool lampsHave,
		std::vector<Photon>& out ){
	const double inf = std::numeric_limits<double>::infinity();
	const bool linear = settings.tonemap != TONEMAP_NONE;
	int specularCount = 0;
	bool fallback = false;		// met a photonFallbackCaster (Scene::causticFallback); only: one that lamp paths refuse
	bool only = false;
	double pathLen = 0.0;
	double lambda = 0.0;		// dispersion: the photon's wavelength (nm) once it has one
	GlassList inside;			// mrt-203: Beer's law as in tracePath (scene.h; no map in a spectral scene)
	d.normalize();
	for( int depth = 0; depth < 24; depth++ ){
		ray_t ray;
		ray.set_origin( o );
		ray.set_dir( d );
		hit_t hit;
		surface_t* s = checkIntersections( ray, depth == 0 ? 0.0 : gmEPSILON, inf, hit, 0.0 );
		if( !s )
			return;
		const double t = hit.getT();
		if( beerOn && depth == 0 ) glassAround( o + d * std::min( 1.0, 0.5 * t ), 0.0, inside );		// (any point before the first face is in the same glasses; as lampPathAs)
		// a traced light before the surface (mrt-86): it is opaque from both sides and
		//  reflects nothing, so the photon ends there (t-caf9ed: it went through)
		if( !tracedLights.empty() ){
			double tl;
			bool front;
			if( nearestLight( o, d, depth == 0 ? 0.0 : gmEPSILON, t, tl, front ) )
				return;
		}
		pathLen += t;
		const gmVector3 p = ray.get_p();
		material* m = s->getMaterial();
		gmVector3 n = hit.getNormal();
		n.normalize();

		// as tracePath: Whitted-shaded (NPR, unshaded) surfaces end the path, glass too
		const bool npr = m->hasHatches() || m->hasStipple() || m->hasNprEdges() || m->hasToneShadingOn();
		if( npr || !( m->isMetal() || m->hasShadingOn() ) )
			return;

		if( m->isDielectric() && m->getRefractIndex() > 0.0 ){
			// mrt-193: the side by the true face, the way by n turned to the ray (lamp::glassWay, as path.cc)
			gmVector3 gface;
			const bool blended = glassFace( hit, n, n, gface );
			const bool entering = dot( d, gface ) < 0.0;
			if( !entering ) phi = mulv( phi, beer( s, t, 0.0 ) );
			if( inside.n && ( entering || m->isThinWalled() ) ) phi = mulv( phi, beer( inside.top(), t, 0.0 ) );		// (a glass or a sheet in another)
			double ior = m->getRefractIndex();
			if( m->isDispersive() ){		// as path.cc: one wavelength from here on
				if( lambda <= 0.0 ){
					gmVector3 fac;
					lambda = spectrum::sampleWavelength( randDouble(), fac );
					phi = mulv( phi, fac );
				}
				ior = m->getRefractIndexAt( lambda );
			}
			const double eta = entering ? 1.0 / ior : ior;
			const gmVector3 nn = dot( d, n ) < 0.0 ? n : -n;
			// blur: a rough GGX dielectric, as path.cc (mrt-95), unless `gloss_cone on`
			const double blurK = m->getBlur();
			const bool rough = blurK > 0.0 && !settings.glossCone;
			const double roughA = rough ? ggx::blurAlpha( blurK, ior ) : 0.0;
			gmVector3 nm = nn;
			if( rough ){
				const double u1 = randDouble();
				const double u2 = randDouble();
				nm = ggx::sampleRoughNormal( d, nn, roughA, u1, u2 );
			}
			const double cosI = std::min( 1.0, -dot( d, nm ) );
			if( rough && cosI <= 0.0 )
				return;
			const double sin2T = eta * eta * std::max( 0.0, 1.0 - cosI * cosI );
			double F = 1.0, cosT = 0.0;
			if( sin2T < 1.0 ){
				cosT = sqrt( 1.0 - sin2T );
				double rs = ( eta * cosI - cosT ) / ( eta * cosI + cosT );
				double rp = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
				F = 0.5 * ( rs * rs + rp * rp );
			}
			gmVector3 wi;
			bool reflected = false;
			if( rough ){
				const bool refl = randDouble() < F;
				reflected = refl;
				wi = refl ? d + nm * ( 2.0 * cosI ) : d * eta + nm * ( eta * cosI - cosT );
				// what does not leave there goes on to other facets (surface.h RoughGlass; without a film, as F above)
				if( !material::blurFacets ){		// (one facet, as before)
					const double w = ggx::roughWeight( d, wi, nn, roughA, !refl );
					if( w <= 0.0 )
						return;
					phi = phi * w;
				}
				else{
				SurfGlass frost;
				frost.init( toLw( nn ), toLw( -d ), roughA, eta, nullptr );
				mrt::lw::V3<double> way = toLw( wi ), took;
				int facets;
				if( !frost.onward( way, reflected, took, facets ) )
					return;
				wi = fromLw( way );
				}
			}
			else if( randDouble() < F ){
				reflected = true;
				wi = d + nn * ( 2.0 * cosI );
			}
			else{
				wi = d * eta + nn * ( eta * cosI - cosT );
				double blur = m->getBlur();
				if( blur > 0.0 ){
					gmVector3 a, b;
					wi.normalize();
					frameAroundP( wi, a, b );
					wi = wi + a * ( blur * ( randDouble() - 0.5 ) ) + b * ( blur * ( randDouble() - 0.5 ) );
				}
			}
			if( wi.length() <= gmEPSILON )
				return;
			if( blended && !mrt::lamp::glassWay( reflected, dot( d, gface ), dot( wi, gface ) ) )
				return;
			wi.normalize();
			if( beerOn && !reflected && !m->isThinWalled() ){ if( entering ) inside.enter( s );  else inside.leave( s ); }
			specularCount++;
			if( photonFallbackCaster( m, settings.glossCone ) ) fallback = true;
			if( mapsOnly( s, settings.glossCone ) ) only = true;
			o = p;  d = wi;
			continue;
		}

		if( m->isMetal() )
			return;		// not a Lambertian surface: the photon ends unstored
		if( inside.n ) phi = mulv( phi, beer( inside.top(), t, 0.0 ) );		// mrt-203: a thing inside glass

		// a diffuse (Phong) surface: store, if light got here through glass or a mirror
		if( specularCount > 0 && ( !causticFallback || only || ( fallback && !lampsHave ) ) ){
			Photon ph;
			const gmVector3 P = unfold ? phi * ( pathLen * pathLen ) : phi;
			for( int a = 0; a < 3; a++ ){
				ph.pos[a] = (float)p[a];
				ph.power[a] = (float)P[a];
				ph.dir[a] = (float)d[a];
			}
			ph.axis = 0;
			out.push_back( ph );
		}
		// on along the surface's mirror lobe (as path.cc picks it), if it is a
		//  mirror photons are aimed at (isCausticCaster); else done
		if( !isCausticCaster( m ) )
			return;
		gmVector3 R = m->getReflect();
		for( int ch = 0; ch < 3; ch++ ) R[ch] = std::min( 1.0, std::max( 0.0, R[ch] ) );
		hit_t h2 = hit;
		const gmVector3 albedo = linear ? tonemap::srgbDecode( surfaceAlbedo( s, ray, h2, 0.0 ) )
			: surfaceAlbedo( s, ray, h2, 0.0 );
		const gmVector3 kd = mulv( albedo, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) );
		const double aR = mean3v( R ), aD = mean3v( kd );
		const double pMirror = aR <= 0.0 ? 0.0 : aD <= 0.0 ? 1.0
			: std::min( 0.95, std::max( 0.05, aR / ( aR + aD ) ) );
		if( randDouble() >= pMirror )
			return;
		const gmVector3 ns = dot( n, d ) < 0.0 ? n : -n;
		gmVector3 wi = d - ns * ( 2.0 * dot( d, ns ) );
		double g = m->getGloss();
		if( g > 0.0 ){
			gmVector3 a, b;
			frameAroundP( wi, a, b );
			wi = wi + a * ( g * ( randDouble() - 0.5 ) ) + b * ( g * ( randDouble() - 0.5 ) );
			wi.normalize();
		}
		if( dot( wi, ns ) <= 0.0 )
			return;
		// mrt-202: to the side of the true face it came from (path.cc `through`)
		if( hit.hasTrueNormal() && dot( d, hit.getTrueNormal() ) * dot( wi, hit.getTrueNormal() ) >= 0.0 )
			return;
		phi = mulv( phi, R ) / pMirror;
		if( max3v( phi ) <= 0.0 )
			return;
		specularCount++;
		if( photonFallbackCaster( m, settings.glossCone ) ) fallback = true;
		if( mapsOnly( s, settings.glossCone ) ) only = true;
		o = p;  d = wi;
	}
}

long Scene::causticMapPhotons( void ) const {
	if( settings.causticsMode != CAUSTICS_PHOTONS && !causticFallback ) return 0;
	// mrt-108, `caustics traced` with casters it cannot solve: the map for those only,
	//  caustic_photons of them or CAUSTIC_FALLBACK_PHOTONS
	return causticFallback && settings.causticPhotons <= 0 ? (long)CAUSTIC_FALLBACK_PHOTONS : settings.causticPhotons;
}

const char* Scene::causticMapNot( bool& skips ){
	skips = false;
	if( causticMapPhotons() <= 0 ) return "";
	if( spectralOn )		// photons are RGB: they would skip `absorption`, dyes and lamp spectra
		return "caustics: off in a scene with lamp spectra or spectral materials (spectral.h; path tracing finds those caustics, more noisily)";
	bool casters = false, onlyMaps = false;
	for( surface_t* s : surfacesInScene ){
		polygon* poly = dynamic_cast<polygon*>( s );
		if( ( poly && !poly->getNumFaces() ) || !isCausticCaster( s->getMaterial() ) ) continue;
		casters = true;
		onlyMaps = onlyMaps || mapsOnly( s, settings.glossCone );
	}
	if( !casters ) return "caustics: no glass, liquid or mirror to aim photons at; off";
	if( lightsInScene.empty() && !stillEmitters() ) return "caustics: no lights; off";
	// mrt-207 (lamp_paths.h mapsOnly): the lamps whose light through the casters here lamp paths bring
	skips = causticFallback && lamp.on && !onlyMaps;
	if( skips && std::all_of( lightsInScene.begin(), lightsInScene.end(), [&]( Light* L ){ return lampDensity( L ) > 0.0; } )
			&& std::all_of( emitters.begin(), emitters.end(), [&]( const Emitter& e ){ return e.moves || lampDensity( e.surface ) > 0.0; } ) )
		return "caustics: no photon map: lamp paths bring all the light that it held";
	return nullptr;
}

void Scene::buildCausticMap( int numThreads, uint64_t seed ){
	delete caustics;
	caustics = NULL;
	bool skips;
	if( const char* why = causticMapNot( skips ) ){
		if( why[0] ) cerr << why << endl;
		return;
	}
	const long N = causticMapPhotons();
	auto t0 = std::chrono::steady_clock::now();

	// what to aim at: the bounding sphere of the glass, liquid and mirror surfaces
	std::vector<AccelPrim> prims, shells;
	gatherAccelPrims( surfacesInScene, prims, shells );
	double lo[3], hi[3], slo[3], shi[3];
	for( int a = 0; a < 3; a++ ){
		lo[a] = slo[a] = std::numeric_limits<double>::infinity();
		hi[a] = shi[a] = -lo[a];
	}
	for( const AccelPrim& p : prims ){
		for( int a = 0; a < 3; a++ ){ slo[a] = std::min( slo[a], p.lo[a] ); shi[a] = std::max( shi[a], p.hi[a] ); }
		if( !isCausticCaster( p.owner->getMaterial() ) )
			continue;
		for( int a = 0; a < 3; a++ ){ lo[a] = std::min( lo[a], p.lo[a] ); hi[a] = std::max( hi[a], p.hi[a] ); }
	}
	const gmVector3 tc( 0.5 * ( lo[0] + hi[0] ), 0.5 * ( lo[1] + hi[1] ), 0.5 * ( lo[2] + hi[2] ) );
	const double tr = 0.5 * sqrt( ( hi[0] - lo[0] ) * ( hi[0] - lo[0] ) + ( hi[1] - lo[1] ) * ( hi[1] - lo[1] )
		+ ( hi[2] - lo[2] ) * ( hi[2] - lo[2] ) );
	const double sceneR = 0.5 * sqrt( ( shi[0] - slo[0] ) * ( shi[0] - slo[0] ) + ( shi[1] - slo[1] ) * ( shi[1] - slo[1] )
		+ ( shi[2] - slo[2] ) * ( shi[2] - slo[2] ) );
	const double rMax = settings.causticRadius > 0.0 ? settings.causticRadius : 0.05 * tr;

	// the sources: each light, and the emissive surfaces as one; photons shared equally
	std::vector<Light*> lights( lightsInScene.begin(), lightsInScene.end() );
	const int numSources = (int)lights.size() + ( stillEmitters() ? 1 : 0 );
	const long perSource = std::max( 1L, N / numSources );
	const bool shared = causticFallback && lamp.on;		// (causticMapNot)

	// one photon of source src, number i (its own random stream: any thread count, same map)
	auto emit = [&]( int src, std::vector<Photon>& out ){
		const double u = randDouble(), v = randDouble();
		if( src < (int)lights.size() ){
			Light* L = lights[src];
			const gmVector3 C = L->getColor();
			const bool has = shared && lampDensity( L ) > 0.0;
			if( has && skips ) return;		// (none of its photons would be kept)
			if( L->getIdentity() == DIR_LIGHT ){
				// parallel photons over a disc covering the target, from outside the scene
				gmVector3 w = L->getVector();
				w.normalize();
				gmVector3 a, b;
				frameAroundP( w, a, b );
				double r = tr * sqrt( u ), ph = 2.0 * M_PI * v;
				gmVector3 o = tc + w * ( 2.0 * sceneR + tr ) + a * ( r * cos( ph ) ) + b * ( r * sin( ph ) );
				gmVector3 phi = C * ( M_PI * M_PI * tr * tr / (double)perSource );
				tracePhoton( o, -w, phi, false, has, out );
				return;
			}
			// a traced light (scene.h, mrt-86): a uniform point on its surface, a
			//  direction in the cone to the target, flux Le cos / (pdfA pdfW N);
			//  physical, as an emissive surface: no path-length factor (unfold off)
			if( L->isTraced() ){
				gmVector3 nl;
				double area;
				gmVector3 o = L->surfacePoint( randDouble(), randDouble(), nl, area );
				gmVector3 axis = tc - o;
				double dist = axis.length();
				double cosMax = -1.0;
				if( dist > tr ){
					axis = axis / dist;
					cosMax = sqrt( std::max( 0.0, 1.0 - ( tr / dist ) * ( tr / dist ) ) );
				}
				else
					axis = nl;
				double pdf;
				gmVector3 d = sampleLightCone( L, axis, cosMax, u, v, pdf );
				const double c = dot( nl, d );
				if( c <= 0.0 )
					return;		// leaves through the back (or into the sphere)
				gmVector3 Le = C * ( M_PI / L->solidAngle( o ) );
				if( L->getIsSpot() ){
					const double sp = L->spotToward( d );
					if( sp <= 0.0 ) return;
					Le = Le * sp;
				}
				tracePhoton( o + nl * ( 1e-6 * ( 1.0 + dist ) ), d, Le * ( c * area / ( pdf * (double)perSource ) ), false, has, out );
				return;
			}
			// a point light, or an untraced area light: a point on it, then a direction in
			//  the cone to the target
			gmVector3 o = L->isArea() ? L->pointAt( tc, randDouble(), randDouble() ) : L->getVector();
			gmVector3 axis = tc - o;
			double dist = axis.length();
			double cosMax = -1.0;
			if( dist > tr ){
				axis = axis / dist;
				cosMax = sqrt( std::max( 0.0, 1.0 - ( tr / dist ) * ( tr / dist ) ) );
			}
			else
				axis = gmVector3( 0, 1, 0 );
			double pdf;
			gmVector3 d = sampleLightCone( L, axis, cosMax, u, v, pdf );
			if( !L->emitsToward( o + d ) )
				return;		// a rectangle light's back
			const double sp = L->spotToward( d );		// 1: not a spot
			if( sp <= 0.0 )
				return;
			if( L->isArea() )
				tracePhoton( o, d, C * ( M_PI * sp / ( pdf * (double)perSource ) ), true, has, out );
			else		// intensity pi C strength (scene.h)
				tracePhoton( o, d, C * ( M_PI * L->strength() * sp / ( pdf * (double)perSource ) ), false, has, out );
			return;
		}
		// the emissive surfaces: a point by power, then a direction in the cone
		double u0 = randDouble(), u1 = randDouble(), u2 = randDouble();
		gmVector3 y, ny;
		double pA;
		surface_t* on = nullptr;
		gmVector3 E = sampleEmitter( tc, u0, u1, u2, y, ny, pA, &on );
		gmVector3 axis = tc - y;
		double dist = axis.length();
		double cosMax = -1.0;
		if( dist > tr ){
			axis = axis / dist;
			cosMax = sqrt( std::max( 0.0, 1.0 - ( tr / dist ) * ( tr / dist ) ) );
		}
		else
			axis = ny;
		gmVector3 d = sampleCone( axis, cosMax, u, v );
		double c = dot( ny, d );
		if( c <= 0.0 || pA <= 0.0 )
			return;		// emitted on the back
		const double pdf = 1.0 / ( 2.0 * M_PI * ( 1.0 - cosMax ) );
		tracePhoton( y + ny * gmEPSILON, d, E * ( c / ( pA * pdf * (double)perSource ) ), false, shared && on && lampDensity( on ) > 0.0, out );
	};

	// batches of photons on the threads; concatenated in batch order
	const long BATCH = 4096;
	const long batchesPerSource = ( perSource + BATCH - 1 ) / BATCH;
	const long numBatches = batchesPerSource * numSources;
	std::vector<std::vector<Photon>> batchOut( numBatches );
	std::atomic<long> next( 0 );
	auto worker = [&](){
		for( long b; ( b = next.fetch_add( 1 ) ) < numBatches; ){
			const int src = (int)( b / batchesPerSource );
			const long first = ( b % batchesPerSource ) * BATCH;
			const long count = std::min( BATCH, perSource - first );
			rngSeed( seed ^ 0xC0571C5ULL, (uint64_t)src + 1, (uint64_t)b + 1 );
			for( long i = 0; i < count; i++ )
				emit( src, batchOut[b] );
		}
	};
	std::vector<std::thread> pool;
	for( int i = 0; i < std::max( 1, numThreads ); i++ )
		pool.emplace_back( worker );
	for( auto& th : pool )
		th.join();

	caustics = new CausticMap( std::max( 1, settings.causticK ), rMax );
	size_t total = 0;
	for( auto& v : batchOut ) total += v.size();
	caustics->photons.reserve( total );
	for( auto& v : batchOut )
		caustics->photons.insert( caustics->photons.end(), v.begin(), v.end() );
	caustics->build();
	cerr << "caustics: " << perSource * numSources << " photons from " << numSources << " source(s), "
		<< total << " stored, k " << caustics->k << ", radius " << rMax << ", in "
		<< std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count()
		<< " ms" << endl;
	if( total == 0 ){
		delete caustics;
		caustics = NULL;
	}
}
