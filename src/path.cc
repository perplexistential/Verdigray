// *****************************************************************************
//    file: path.cc
// purpose: `integrator path`: a unidirectional path tracer over the scene's
//          physically based materials, so light bounces (colour bleeding, soft
//          ambient fill, lit ceilings). The default; `integrator whitted`, the
//          original renderer, never comes here.
//
// The estimator is the standard one (Veach 1997, ch. 9-10; pbrt-v4 section 13.4,
// "Improving the sampling of light"): at every vertex, next-event estimation
// (one shadow ray per light, or the light's shadow_samples at the camera ray's
// first hit) plus one sampled bounce; a bounce ray that lands on a light or an
// emissive surface adds it, and the two estimates are combined by multiple
// importance sampling (balance heuristic). Russian roulette after bounce 3.
//
// Materials:
//   Phong ("ambient" + "phong")  Lambertian diffuse, albedo = colour (texture,
//       solid texture) x (1 - reflectivity); cosine-weighted bounces. The Phong
//       highlight (`specular` ks > 0) is a sampled GGX lobe, ks (1 - R) GGX(F0
//       0.04, alpha 1/sqrt(2n+1)), the diffuse coupled to it (Kelemen &
//       Szirmay-Kalos 2001; mrt-97, microfacet.h); `shading phong` keeps the 2007
//       highlight as a direct-light term. `reflectivity` (+ `gloss`) is a mirror (or blurred mirror) lobe.
//       `ambient` is ignored: the bounces are the ambient light now.
//       `subsurface`: with `subsurface_method random_walk` (the default) its
//       share of the diffuse is a lobe of the bounce: the light walks through the
//       inside (Scene::sssWalk, gpu/shared/sss_walk.h) and the path goes on from
//       where it leaves, so direct and indirect light both cross the medium. With
//       `profile`, at the first hit its share of the direct light goes through
//       Scene::calcSubsurface (direct light only); bounces see plain diffuse.
//   metal   GGX (microfacet.h): light samples and VNDF-sampled bounces, MIS.
//   plastic, clearcoat, sheen (principled.h)  the principled layers: a soft
//       plastic base (GGX over diffuse), a clearcoat over any base (metal too),
//       a Charlie sheen; sampled as one mixture (lobe picked by albedo), MIS with
//       the lights as metal. Such a material has no Phong highlight, mirror lobe,
//       subsurface or caustic-map lookup here.
//   dielectric (refract_index + refract_extinct)  smooth glass: until the path's
//       first matt or glossy surface it follows both the reflection and the refraction
//       (`glass_split`, gpu/shared/glass_split.h); after it Fresnel picks one. Beer absorption inside, `blur` makes it a
//       rough GGX dielectric (microfacet.h; `gloss_cone on`: jitters the refracted ray). Delta lobes: no light sampling through them.
//       `dispersion ABBE`: the first such surface a path meets picks one
//       wavelength for it (spectrum.h, hero wavelength), and the index is n(lambda).
//       `thin_film D N` (thin_film.h): the Fresnel becomes the film's RGB
//       reflectance (Belcour & Barla 2017); Fresnel picks by its mean, and the
//       throughput takes R / mean or (1 - R) / (1 - mean). `thin_walled on`: a
//       sheet with no inside (a soap bubble): what is not reflected goes straight
//       through, and the crossing is not a vertex for MIS (pPrev, pdfPrev and
//       `specular` are kept, the distance adds up in tShell), so lights and the
//       sky seen through a bubble are weighted as from the last real vertex.
//       Shadow rays pass such sheets, times 1 - R (Scene::shadowThrough).
//   thin_film on metal, plastic, clearcoat: the GGX Fresnel is the film's
//       (thin_film.h; principled.h says which layer it is on).
//   hatching, stippling, edges, tone shading, and materials without shading:
//       shaded by Whitted (Scene::calcPointColor), and the path stops there.
//   emission R G B (any material)  radiance from the surface's front (the side
//       its normal points to: for a begin_poly face, the side from which the
//       vertices run counter-clockwise, as the Cornell box's walls face in;
//       a sphere's outside). Emissive polygons, meshes and spheres are also
//       sampled directly, by power (not moving ones).
//
// Light units. A light with a size is traced geometry (mrt-86; the Light header
// in scene.h): camera, mirror, glass and bounce rays all see it, it casts its own
// shadows, and its radiance Le = pi C Dref^2 / A falls off as 1 / d^2. The others
// have no falloff: a point light of colour C lights a white Lambertian surface to
// C cos(theta) (irradiance pi C cos), and an untraced area light (`geometry off`)
// is given the radiance Le = pi C / Omega(p), Omega(p) the solid angle it covers
// from the receiving point p, as metal.cc does, so path-traced direct light
// matches the Whitted image and old scenes keep their brightness. An untraced area
// light is invisible to camera rays (as in Whitted), but bounce rays (mirrors,
// glass, diffuse) see it. A rectangle light emits on its `normal` side only here
// (Whitted lights both ways, so a lamp just below the ceiling lit the ceiling;
// path tracing does not).
// `emission` is plain radiance, with the usual inverse-square falloff.
//
// Colours: with `tonemap none` the colours are used as written (display values,
// as Whitted does). With aces or agx the image is linear and the tone map ends in
// the sRGB transfer, so material colours (albedo, textures, metal F0), Whitted-
// shaded colours and the background are decoded from sRGB first, and show up as
// written. Light colours and `emission` are intensities, used as written.
//
// Bounces: paths end by Russian roulette, which loses no light. `max_bounces N`
// cuts them after N diffuse and glossy bounces, which does; mirror and glass
// bounces are then free up to N + 8 in total, so light gets through a glass with
// wine in it (six interfaces).
//
// Samples come from the per-pixel Sobol points of sampler.h: each bounce and each
// decision has its own dimension, stratified over the pixel's samples (padded
// 2D points, as pbrt's PaddedSobolSampler). --stratify off: independent randoms.
// The first hit's albedo and normal go to the denoiser (glass: albedo 1, as the
// OIDN docs suggest for dielectrics; metal: its F0).
//
// Fog: `fog density D` (sigma_t per scene unit), `fog_color R G B` (the single-
// scattering albedo sigma_s / sigma_t, an sRGB colour like a material's) and
// `fog_g G` (Henyey-Greenstein anisotropy, > 0 scatters forward). A homogeneous
// medium with a grey extinction, as pbrt's HomogeneousMedium (pbrt-v3 section
// 15.2.1 / pbrt-v4 section 11.4 and 14.2): every ray samples a free-flight
// distance t = -ln(1 - u) / sigma_t; if that comes before the surface (or light)
// the ray would reach, the path scatters there: the throughput takes the albedo
// (transmittance / pdf = 1, as sigma_t is the same in R, G and B), the lights and
// emitters are sampled with the phase function as the "BSDF" (MIS with the
// phase-sampled direction, which is exact for HG: f / pdf = 1), and the new
// direction is drawn from HG. Shadow rays, from surfaces and from the fog, are
// dimmed by the transmittance exp(-sigma_t x). A scattering counts as a bounce.
// The fog fills the scene's bounding box (pbrt attaches a medium to an enclosing
// shape; ours is the box around every surface), so the background and a
// directional light are dimmed by the fog between the point and the box's side
// rather than put out entirely. It fills the inside of glass too. No fog: none
// of this runs, and the image is as before.
//
// Caustics: `caustic_photons N` traces a caustic photon map (photon.cc, after
// Jensen 2001) of the light that reaches a diffuse surface through glass, liquid
// or a mirror. At a path's first diffuse (Phong) vertex the map's irradiance x
// albedo / pi is added; a diffuse bounce from that vertex then no longer adds a
// light or an emissive surface it reaches through a specular chain (the map
// holds that light already). The sky is not in the map and is still added.
// Later diffuse vertices are path traced as before. N = 0 (the default): none
// of this runs, and the image is as before.
//
// Environment: `environment FILE.hdr` (env.h) is the radiance of everything far
// away, in place of the background colours. A ray that leaves the scene (a camera,
// bounce, mirror or glass ray) takes the map's radiance, x `environment_intensity`;
// the camera ray itself sees `background` instead with `environment_visible off`.
// Every vertex (surface or fog) also samples the map once, in proportion to its
// brightness (pbrt-v4's ImageInfiniteLight), and that light sample and a bounce
// that escapes are combined by MIS, as for an area light: a small sun or softbox is
// found by the light sample, a broad sky by the bounce. The map's values are linear
// radiance, used as written (not decoded from sRGB). No environment: none of this
// runs, and the image is as before.
// *****************************************************************************

#include "scene.h"
#include "functions.h"
#include "sampler.h"
#include "microfacet.h"
#include "principled.h"
#include "skin_lamp.h"
#include "gpu/shared/layered_walk.h"
#include "tonemap.h"
#include "accel.h"
#include "photon.h"
#include "env.h"
#include "spectrum.h"
#include "hair.h"
#include "texfilter.h"
#include "camera_optics.h"
#include "gpu/shared/mnee.h"
#include "gpu/shared/glass_split.h"
#include <mutex>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cstring>
#include <map>
#include <atomic>
#include <optional>
#include <thread>

namespace {
// a thin film (thin_film.h) as layered_walk.h reads it
struct LwFilm {
	const thinfilm::Film* f;
	mrt::lw::V3<double> rgb( double c ) const {
		const gmVector3 r = f->R( c );
		return mrt::lw::v3( r[0], r[1], r[2] );
	}
};
inline mrt::lw::V3<double> toLw( const gmVector3& v ){ return mrt::lw::v3( v[0], v[1], v[2] ); }
inline gmVector3 fromLw( const mrt::lw::V3<double>& v ){ return gmVector3( v.x, v.y, v.z ); }

// the traced layers at a vertex, seen from woL (the metal frame): tracePath's tlay, and the
//  lamp paths' join at a layered surface (Scene::lampLayered), from this one place
void makeCoated( mrt::lw::Coated<double, LwFilm>& t, const layer_params& L, bool isMetal, const gmVector3& albedo,
		const gmVector3& f0, double ax, double ay, const gmVector3& woL, const LwFilm* fl0 ){
	const bool plastic = !isMetal && L.plastic, coat = L.coat > 0.0;
	t.wo = toLw( woL );
	t.W = L.coat;
	t.coat.top = { 1.5, L.coatAlpha, L.coatAlpha, coat ? fl0 : nullptr };
	t.coat.bottom = { isMetal, toLw( albedo ), toLw( f0 ), ax, ay };
	t.base = isMetal ? mrt::lw::BASE_METAL : plastic ? mrt::lw::BASE_PLASTIC : mrt::lw::BASE_LAMBERT;
	t.plastic.top = { L.ior, ax, ay, coat ? nullptr : fl0 };
	t.plastic.bottom = { false, toLw( albedo ), toLw( f0 ), ax, ay };
	t.kd = toLw( albedo );
	t.f0 = toLw( f0 );
	t.ax = ax;  t.ay = ay;
	t.metalFilm = coat ? nullptr : fl0;
	// the sheen as principled::Layered has it (Burley 2012 tint, KHR albedo scaling)
	const double lum = 0.3 * albedo[0] + 0.6 * albedo[1] + 0.1 * albedo[2];
	const gmVector3 tint = lum > 0.0 ? albedo / lum : gmVector3( 1, 1, 1 );
	gmVector3 cs = gmVector3( 1, 1, 1 ) * ( 1.0 - L.sheenTint ) + tint * L.sheenTint;
	for( int ch = 0; ch < 3; ch++ ) cs[ch] = std::max( 0.0, cs[ch] );
	t.sheen = L.sheen;  t.sheenA = L.sheenAlpha;  t.csheen = toLw( cs );
	t.Es = L.sheen > 0.0 ? L.sheen * std::min( 1.0, std::max( cs[0], std::max( cs[1], cs[2] ) ) ) * L.sheenAlbedo( woL[2] ) : 0.0;
	t.finish();
}
}

static inline gmVector3 mul( const gmVector3& a, const gmVector3& b ){
	return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] );
}
static inline double mean3( const gmVector3& c ){ return ( c[0] + c[1] + c[2] ) / 3.0; }
static inline double max3( const gmVector3& c ){ return std::max( c[0], std::max( c[1], c[2] ) ); }

// `clamp_indirect X` (default 0 = off): a contribution found after the first
// vertex is scaled down to at most X in its brightest channel. It removes real
// light, so nothing sets it but a scene or --clamp-indirect (mray.cc warns).
static inline void addRadiance( gmVector3& L, gmVector3 c, int depth, double clampMax ){
	if( !std::isfinite( c[0] + c[1] + c[2] ) )
		return;		// NaN, or an infinity a tiny divisor made (programs.cu's finite3 drops NaN only: the card keeps an infinity)
	if( depth > 0 && clampMax > 0.0 ){
		double m = max3( c );
		if( m > clampMax )
			c = c * ( clampMax / m );
	}
	L += c;
}

// mrt-184: the light samples of each area light at a rough mirror (roughMirror), at any depth. A
//  power of two, or stratified2D never takes some of the pixel's points: 40 left an error of 1.6%
//  rms, 30% at worst, that more camera samples did not lower; 32 leaves 0.04% at 144 samples. The
//  rest is the bounce's own spread: with 16, at 3840 x 2160 x 144, about one pixel is over a blurred
//  lamp (gloss .08) by .01 and by a quarter, with 36 none (topics/verdigray-mirror-both-ways)
enum { ROUGH_LIGHT_SAMPLES = 32 };

// sample dimensions of the path (sampler.h's DIM_* are below 100)
enum { PDIM_BASE = 1000, PDIM_PER_DEPTH = 64,
	PSLOT_BSDF = 0, PSLOT_CHOICE = 1, PSLOT_EMIT_A = 2, PSLOT_EMIT_B = 3, PSLOT_FOG = 4, PSLOT_ENV = 5,
	PSLOT_LAMBDA = 6, PSLOT_FLUOR = 7, PSLOT_FLUOR_B = 8, PSLOT_MNEE = 9, PSLOT_MNEE_B = 10, PSLOT_MNEE_C = 11,
	PSLOT_MNEE_D = 12, PSLOT_MNEE_E = 13, PSLOT_MNEE_F = 14,		// E, F: rough glass (mrt-108)
	PSLOT_GLOW = 15,		// mrt-167
	PSLOT_LIGHT = 16 };

// A light's radiance factor (its colour, as mul()'d into the throughput) for light
// of wavelength l reaching a path whose throughput holds the reference white at
// lr (spectral.h): a lamp with a spectrum gives base x S(l) / W(lr); an RGB light
// is C x W(l), so C x W(l) / W(lr). l = lr, or an RGB path (0): getColor().
static inline gmVector3 lightAt( Light* L, double l, double lr ){
	const spectral::Curve* S = L->getSpectrum();
	if( l <= 0.0 || ( !S && l == lr ) )
		return L->getColor();
	const double W = spectral::white( lr );
	if( S )
		return L->getBase() * ( S->at( l ) / W );
	return L->getColor() * ( spectral::white( l ) / W );
}

// a 2D point for this camera sample: stratified over the pixel's samples, or random
static inline void sample2D( int depth, int slot, double& u, double& v ){
	if( pixSamp.stratify )
		stratified2D( PDIM_BASE + depth * PDIM_PER_DEPTH + slot, 0, 1, u, v );
	else{
		u = randDouble();  v = randDouble();
	}
}

// any two unit vectors that make an orthonormal frame with unit w
static inline void frameAround( const gmVector3& w, gmVector3& a, gmVector3& b ){
	gmVector3 ref = fabs( w[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 );
	a = cross( ref, w );
	a.normalize();
	b = cross( w, a );
}

// unpolarised Fresnel reflectance of a smooth dielectric (pbrt-v4 FrDielectric);
//  cosI, cosT > 0, eta = n_incident / n_transmitted
static inline double fresnelDielectric( double cosI, double cosT, double eta ){
	double rs = ( eta * cosI - cosT ) / ( eta * cosI + cosT );
	double rp = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
	return 0.5 * ( rs * rs + rp * rp );
}

///////////// thin films and thin-walled sheets (thin_film.h) //////////////

// the film at point p of surface s: light arriving in index n1, over a base of
//  index n3 + i k3 (per channel), its thickness varied by thin_film_noise
static thinfilm::Film filmAt( surface_t* s, material* m, const gmVector3& p, double time,
		double n1, const gmVector3& n3, const gmVector3& k3 ){
	const thin_film_params* tf = m->getThinFilm();
	thinfilm::Film f;
	f.n1 = n1;  f.nf = tf->ior;  f.n3 = n3;  f.k3 = k3;
	f.d = tf->noiseAmount > 0.0 ? tf->thicknessAt( s->objectPoint( p, time ) ) : tf->thickness;
	return f;
}

// a thin-walled sheet's reflectance at cos theta; it transmits 1 - R, straight on
gmVector3 Scene::shellReflectance( surface_t* s, material* m, const gmVector3& p, double cosI, double time ){
	if( m->hasThinFilm() )		// the sheet is the film: air | film | air
		return filmAt( s, m, p, time, 1.0, gmVector3( 1, 1, 1 ), gmVector3( 0, 0, 0 ) ).R( cosI );
	// a pane of index n: its two faces, the reflections between them added incoherently
	const double n = m->getRefractIndex();
	const double sin2T = ( 1.0 - cosI * cosI ) / ( n * n );
	const double r = fresnelDielectric( cosI, sqrt( std::max( 0.0, 1.0 - sin2T ) ), 1.0 / n );
	const double R = 2.0 * r / ( 1.0 + r );
	return gmVector3( R, R, R );
}

// a shadow ray: true if light gets through [t0, t1]. Thin-walled sheets let it
//  through, tr *= 1 - R at each; with none in the scene, just !occluded().
bool Scene::shadowThrough( ray_t& ray, double t0, double t1, double time, gmVector3& tr ){
	if( !thinShells )
		return !occluded( ray, t0, t1, time );
	if( !tracedLights.empty() && lightBlocks( ray, t0, t1 ) )
		return false;		// a traced light in the way (mrt-86)
	const gmVector3 d = ray.get_dir_norm(), o = ray.get_origin();
	for( int k = 0; k < 32; k++ ){
		hit_t hit;
		surface_t* s = checkIntersections( ray, t0, t1, hit, time );
		if( s == NULL )
			return true;
		material* m = s->getMaterial();
		if( !m->isThinWalled() )
			return false;
		gmVector3 n = hit.getNormal();
		n.normalize();
		const double t = hit.getT();
		tr = mul( tr, gmVector3( 1, 1, 1 ) - shellReflectance( s, m, o + d * t, fabs( dot( d, n ) ), time ) );
		t0 = t + gmEPSILON;
		if( t0 >= t1 || max3( tr ) <= 0.0 )
			return max3( tr ) > 0.0;
	}
	return false;		// a pile of sheets: call it dark
}

///////////// emissive surfaces ////////////////////////////////////////////

void Scene::buildEmitters( void ){
	emitters.clear();
	emitterCdf.clear();
	emitterPower = 0.0;
	thinShells = false;		// (not emitters, but the same once-per-scene pass)
	spectralOn = false;
	for( surface_t* s : surfacesInScene ){
		if( s->getMaterial()->isThinWalled() )
			thinShells = true;
		if( s->getMaterial()->isSpectral() )
			spectralOn = true;
	}
	for( Light* l : lightsInScene )
		if( l->getSpectrum() )
			spectralOn = true;
	spectralClampScale = 1.0;
	if( spectralOn ){
		// the largest S(lambda) / W(lambda) of any lamp (1 for RGB light), times 3 for
		//  the camera's per-channel weights and 4 for a dye's glow
		double peak = 1.0;
		bool dye = false;
		for( Light* l : lightsInScene )
			if( const spectral::Curve* S = l->getSpectrum() )
				for( int i = 0; i < spectral::N; i++ )
					peak = std::max( peak, S->v[i] / std::max( 1e-6, (double)spectral::reference().white.v[i] ) );
		for( surface_t* s : surfacesInScene )
			if( s->getMaterial()->getFluorescence() ) dye = true;
		spectralClampScale = 3.0 * peak * ( dye ? 4.0 : 1.0 );
		if( spectralLanes() > 1 )
			cerr << "path: lamps or materials with spectra: each path carries " << spectralLanes()
				<< " wavelengths (hero-wavelength sampling; spectral.h, --spectral-lanes 1 for one)";
		else cerr << "path: lamps or materials with spectra: each path carries one wavelength (spectral.h)";
		if( settings.clampIndirect > 0.0 )
			cerr << "; clamp_indirect scaled by " << spectralClampScale << " to " << settings.clampIndirect * spectralClampScale;
		cerr << endl;
	}
	int skippedMoving = 0;
	for( surface_t* s : surfacesInScene ){
		material* m = s->getMaterial();
		if( !m->hasEmission() )
			continue;
		if( s->movesWithTime() ){ skippedMoving++; continue; }
		gmVector3 E = m->getEmission();
		if( !strcmp( s->name(), "sphere" ) ){
			sphere* sp = (sphere*)s;
			Emitter e;
			e.surface = s;  e.sphere = true;
			e.a = sp->getCenter();  e.b = gmVector3( sp->getRadius(), 0, 0 );
			e.area = 4.0 * M_PI * sp->getRadius() * sp->getRadius();
			e.emission = E;
			emitters.push_back( e );
		}
		else if( !strcmp( s->name(), "polygon" ) ){
			polygon* poly = (polygon*)s;
			for( int f = 0; f < poly->getNumFaces(); f++ ){
				plane* face = poly->getFacePtr( f );
				int nv = face->getNumVertices();
				if( nv < 3 ) continue;
				gmVector4 v0 = face->getVertex( 0 );
				gmVector3 a = FourToThree( &v0 );
				for( int k = 1; k + 1 < nv; k++ ){		// a fan: the faces are convex
					gmVector4 v1 = face->getVertex( k ), v2 = face->getVertex( k + 1 );
					Emitter e;
					e.surface = s;  e.sphere = false;
					e.a = a;  e.b = FourToThree( &v1 );  e.c = FourToThree( &v2 );
					e.area = 0.5 * cross( e.b - e.a, e.c - e.a ).length();
					e.emission = E;
					if( e.area > 1e-12 )
						emitters.push_back( e );
				}
			}
		}
	}
	for( const Emitter& e : emitters ){
		emitterPower += e.area * mean3( e.emission );
		emitterCdf.push_back( emitterPower );
	}
	if( emitterPower <= 0.0 ){
		emitters.clear();
		emitterCdf.clear();
	}
	if( skippedMoving )
		cerr << "path: " << skippedMoving << " moving emissive surface(s) are not sampled directly"
			" (bounce rays still see them)" << endl;
	if( !emitters.empty() )
		cerr << "path: " << emitters.size() << " emissive triangle(s)/sphere(s) sampled as lights" << endl;
}

// density (per unit area) of the point y on surface s under sampleEmitter
double Scene::emitterPdfArea( surface_t* s ){
	if( emitters.empty() || s->movesWithTime() )
		return 0.0;
	material* m = s->getMaterial();
	return m->hasEmission() ? mean3( m->getEmission() ) / emitterPower : 0.0;
}

// a point y (normal ny) on the emitters, chosen by power then uniformly by area;
//  returns its emission, pdfA its density per unit area
gmVector3 Scene::sampleEmitter( const gmVector3& p, double u0, double u1, double u2,
		gmVector3& y, gmVector3& ny, double& pdfA, surface_t** which ){
	double target = u0 * emitterPower;
	size_t i = std::lower_bound( emitterCdf.begin(), emitterCdf.end(), target ) - emitterCdf.begin();
	if( i >= emitters.size() ) i = emitters.size() - 1;
	const Emitter& e = emitters[i];
	if( which ) *which = e.surface;
	if( e.sphere ){
		double z = 1.0 - 2.0 * u1, r = sqrt( std::max( 0.0, 1.0 - z * z ) ), phi = 2.0 * M_PI * u2;
		ny = gmVector3( r * cos( phi ), r * sin( phi ), z );
		y = e.a + ny * e.b[0];
	}
	else{
		double su = sqrt( u1 );
		y = e.a * ( 1.0 - su ) + e.b * ( su * ( 1.0 - u2 ) ) + e.c * ( su * u2 );
		ny = cross( e.b - e.a, e.c - e.a );
		ny.normalize();
	}
	pdfA = mean3( e.emission ) / emitterPower;
	return e.emission;
}

///////////// environment ////////////////////////////////////////////////

void Scene::buildEnvironment( void ){
	delete env;
	env = NULL;
	if( settings.envPath.empty() )
		return;
	EnvMap* e = new EnvMap();
	if( !e->load( settings.envPath ) ){
		delete e;
		cerr << "environment: off (the background colours light the scene)" << endl;
		return;
	}
	e->setRotation( settings.envRotate );
	e->setIntensity( settings.envIntensity );
	env = e;
	cerr << "environment: rotate " << settings.envRotate << ", intensity " << settings.envIntensity
		<< ( settings.envVisible ? "" : ", hidden from the camera" ) << endl;
}

///////////// fog ////////////////////////////////////////////////////////

// Henyey-Greenstein phase function in terms of the angle between the direction
// the light travels on (d) and on after scattering (wi): cosT = d . wi, so g > 0
// is forward scattering. Normalised over the sphere (1 / 4pi when g = 0).
static inline double phaseHG( double cosT, double g ){
	double denom = 1.0 + g * g - 2.0 * g * cosT;
	return ( 1.0 - g * g ) / ( 4.0 * M_PI * denom * sqrt( std::max( denom, 1e-12 ) ) );
}

// a direction drawn from HG around d (pbrt-v3 HenyeyGreenstein::Sample_p, its
// cosine flipped to be about d rather than about the reversed ray); pdf = phaseHG
static inline gmVector3 sampleHG( const gmVector3& d, double g, double u, double v ){
	double cosT;
	if( fabs( g ) < 1e-3 )
		cosT = 1.0 - 2.0 * u;
	else{
		double sq = ( 1.0 - g * g ) / ( 1.0 + g - 2.0 * g * u );
		cosT = ( 1.0 + g * g - sq * sq ) / ( 2.0 * g );
	}
	cosT = std::max( -1.0, std::min( 1.0, cosT ) );
	double sinT = sqrt( std::max( 0.0, 1.0 - cosT * cosT ) ), phi = 2.0 * M_PI * v;
	gmVector3 a, b;
	frameAround( d, a, b );
	return a * ( sinT * cos( phi ) ) + b * ( sinT * sin( phi ) ) + d * cosT;
}

// mrt-118: the box around every surface (over the whole shutter), for the guiding SD-tree
void Scene::sceneBox( double lo[3], double hi[3] ){
	std::vector<AccelPrim> prims, shells;
	gatherAccelPrims( surfacesInScene, prims, shells );
	for( int a = 0; a < 3; a++ ){ lo[a] = std::numeric_limits<double>::infinity();  hi[a] = -lo[a]; }
	for( const AccelPrim& p : prims )
		for( int a = 0; a < 3; a++ ){ lo[a] = std::min( lo[a], p.lo[a] );  hi[a] = std::max( hi[a], p.hi[a] ); }
	if( prims.empty() )
		for( int a = 0; a < 3; a++ ){ lo[a] = -1.0;  hi[a] = 1.0; }
}

// the box the fog fills: around every surface the accelerator sees
void Scene::buildFog( void ){
	fogOn = false;
	mediaOn = !volumes.empty();
	for( const Volume& v : volumes ){
		cerr << "volume: " << ( v.shape == Volume::SPHERE ? "sphere" : v.shape == Volume::TEARDROP ? "teardrop" : "box" ) << " (" << v.lo << ") - (" << v.hi
			<< "), density " << v.density << ", albedo " << v.albedo << ", g " << v.g
			<< ( v.noise ? ", noise" : ", uniform" ) << ( v.emits ? ", glowing" : "" );
		if( v.tBase > 0.0 )
			cerr << ", fire " << v.tBase << " K to " << v.tTop << " K" << ( v.lightProxy ? ", light_proxy" : "" );
		cerr << endl;
	}
	if( settings.fogDensity <= 0.0 )
		return;
	std::vector<AccelPrim> prims, shells;
	gatherAccelPrims( surfacesInScene, prims, shells );
	if( prims.empty() ){
		cerr << "fog: no surfaces to put it around; off" << endl;
		return;
	}
	for( int k = 0; k < 3; k++ ){ fogLo[k] = std::numeric_limits<double>::infinity();  fogHi[k] = -fogLo[k]; }
	for( const AccelPrim& p : prims )
		for( int k = 0; k < 3; k++ ){
			fogLo[k] = std::min( fogLo[k], p.lo[k] );
			fogHi[k] = std::max( fogHi[k], p.hi[k] );
		}
	fogOn = true;
	mediaOn = true;
	cerr << "fog: density " << settings.fogDensity << ", colour " << settings.fogColor
		<< ", g " << settings.fogG << ", in the box (" << fogLo[0] << " " << fogLo[1] << " " << fogLo[2]
		<< ") - (" << fogHi[0] << " " << fogHi[1] << " " << fogHi[2] << ")" << endl;
}

// the part [t0, t1] of the ray o + t d (d unit), 0 <= t <= tMax, inside the fog's
//  box (slab test); false if none
bool Scene::fogSpan( const gmVector3& o, const gmVector3& d, double tMax, double& t0, double& t1 ){
	t0 = 0.0;  t1 = tMax;
	for( int k = 0; k < 3; k++ ){
		if( fabs( d[k] ) < 1e-15 ){
			if( o[k] < fogLo[k] || o[k] > fogHi[k] ) return false;
			continue;
		}
		double inv = 1.0 / d[k];
		double a = ( fogLo[k] - o[k] ) * inv, b = ( fogHi[k] - o[k] ) * inv;
		if( a > b ) std::swap( a, b );
		t0 = std::max( t0, a );
		t1 = std::min( t1, b );
		if( t0 > t1 ) return false;
	}
	return true;
}

// the fraction of light that gets through the fog from o to o + tMax d (d unit)
double Scene::fogTr( const gmVector3& o, const gmVector3& d, double tMax ){
	double t0, t1;
	if( !fogOn || !fogSpan( o, d, tMax, t0, t1 ) )
		return 1.0;
	return exp( -settings.fogDensity * ( t1 - t0 ) );
}

// the fraction of light that gets through the volumes from o to o + tMax d (d
//  unit): ratio tracking (Cramer 1978; Novak et al. 2014, "Residual ratio
//  tracking"; pbrt-v4's TraceTransmittance with a grey majorant): tentative
//  collisions at the majorant's rate, each keeping 1 - sigma_t / majorant of the
//  light. Unbiased, and never 0 where the medium is thin. Russian roulette once
//  little is left (pbrt-v4: below 0.05, kill 3 in 4). Randoms from the sample's
//  own stream (rng.h), so the Sobol dimensions of a scene without volumes are untouched.
double Scene::volumesTr( const gmVector3& o, const gmVector3& d, double tMax ){
	double tr = 1.0;
	for( const Volume& v : volumes ){
		double t0, t1;
		if( !v.span( o, d, tMax, t0, t1 ) ) continue;
		const double inv = 1.0 / v.density;
		double t = t0;
		for( ;; ){
			t -= log( 1.0 - randDouble() ) * inv;
			if( t >= t1 ) break;
			tr *= 1.0 - v.sigmaT( o + d * t ) * inv;
			if( tr <= 0.0 ) return 0.0;
			if( tr < 0.05 ){
				if( randDouble() < 0.75 ) return 0.0;
				tr /= 0.25;
			}
		}
	}
	return tr;
}

// `glow_along_ray` (mrt-187; derived in folio's topics/verdigray-flame-glow): the integral
//  of T(t) sigma_t(t) Le(t), T what gets through the gas in front. The ray is cut where a
//  volume begins or ends, each part into equal cells, with one random point x in each: its
//  sigma_t Le counts by what gets through the cells before and from the cell's start to x.
//  What gets through a length l is estimated from sigma_t at one point, X = sigma_t l, as
//  exp(-X) x the series of exp(X - tau), whose terms are drawn rarely, so it is right on
//  average (Kettunen et al. 2021, "An unbiased ray-marching transmittance estimator").
//  exp(-X) alone is too bright on average. Below 0.05 roulette as in volumesTr. A ray
//  that meets no glowing gas draws no random number
gmVector3 Scene::volumeGlow( const gmVector3& o, const gmVector3& d, double tMax, bool proxied ){
	gmVector3 G;
	double end = 0.0;		// of the last glowing volume on the way
	for( const Volume& v : volumes ){
		double v0, v1;
		if( v.emits && ( proxied || !v.lightProxy ) && v.span( o, d, tMax, v0, v1 ) ) end = std::max( end, v1 );
	}
	// what gets through [a, a + len]; X: a guess of its optical depth; q: the most that can be
	auto through = [&]( double a, double len, double X, double q ){
		double sum = 1.0, term = 1.0;
		for( int i = 1; randDouble() * i < q; i++ ){
			const gmVector3 p = o + d * ( a + randDouble() * len );
			double s = 0.0;
			for( const Volume& v : volumes ) s += v.sigmaT( p );
			term *= ( X - s * len ) / q;
			sum += term;
		}
		return exp( -X ) * sum;
	};
	double P = 1.0;
	for( double a = 0.0; a < end; ){
		double b = end, mu = 0.0, step = end;
		for( const Volume& v : volumes ){
			double v0, v1;
			if( !v.span( o, d, tMax, v0, v1 ) || v1 <= a ) continue;
			if( v0 > a ){ b = std::min( b, v0 );  continue; }
			b = std::min( b, v1 );
			mu += v.density;
			if( v.emits && ( proxied || !v.lightProxy ) ) step = std::min( step, v.glowStep( v1 - v0 ) );
		}
		if( mu > 0.0 ){
			step = std::min( step, 0.5 / mu );
			const int n = (int)std::min( 1e7, std::max( 1.0, ceil( ( b - a ) / step ) ) );
			const double len = ( b - a ) / n, q = mu * len;
			for( int i = 0; i < n; i++ ){
				const double t = a + i * len, u = randDouble();
				const gmVector3 p = o + d * ( t + u * len );
				double s = 0.0;
				gmVector3 g;
				for( const Volume& v : volumes ){
					gmVector3 Le;
					const double sv = v.sigmaGlow( p, Le );
					if( sv <= 0.0 ) continue;
					s += sv;
					if( v.emits && ( proxied || !v.lightProxy ) ) g += Le * sv;
				}
				if( max3( g ) > 0.0 )
					G += g * ( len * P * through( t, u * len, u * s * len, u * q ) * ( fogOn ? fogTr( o, d, t + u * len ) : 1.0 ) );
				P *= through( t, len, s * len, q );
				if( fabs( P ) < 0.05 ){
					if( randDouble() < 0.75 ) return G;
					P /= 0.25;
				}
			}
		}
		a = b;
	}
	return G;
}

// `aim_at_glow`: a grid for each volume whose glow a matt bounce counts (one with a light_proxy
//  leaves that to its lamp). A cell's share is the mean of sigma_t x Le at 8 points in it, times
//  what of it gets out of this gas (the mean over 14 directions, through the cells' mean
//  sigma_t): thick gas shows its near side alone. EVEN of the whole is spread evenly, so that a
//  wisp between the points can still be aimed at. All this only shapes where rays are sent
void Scene::buildGlowGrids( void ){
	glowGrids.clear();
	glowGridData.clear();
	if( !settings.aimAtGlow || settings.integrator != INTEGRATOR_PATH ) return;
	if( !settings.glowAlongRay ){
		cerr << "warning: aim_at_glow needs glow_along_ray on; ignored" << endl;
		return;
	}
	if( !settings.lightSampling ) return;		// brute force: found by the bounces only
	const int    LONGEST = 64;		// cells along the longest side: cost against grain, not light
	const double EVEN = 0.05;
	for( const Volume& V : volumes ){
		if( !V.emits || V.lightProxy ) continue;
		mrt::GlowGrid g;
		const gmVector3 size = V.hi - V.lo;
		const double h = max3( size ) / LONGEST;
		double cell[3];
		for( int k = 0; k < 3; k++ ){
			g.n[k] = std::max( 1, std::min( (int)LONGEST, (int)ceil( size[k] / h - 1e-9 ) ) );
			g.lo[k] = (float)V.lo[k];
			g.cell[k] = (float)( size[k] / g.n[k] );
			cell[k] = g.cell[k];
		}
		const int nx = g.n[0], ny = g.n[1], nz = g.n[2];
		std::vector<double> m( (size_t)nx * ny * nz ), sig( m.size() ), out( m.size() );
		auto fill = [&]( int j ){
			for( int k = 0; k < nz; k++ )
				for( int i = 0; i < nx; i++ ){
					const size_t c = ( (size_t)j * nz + k ) * nx + i;
					uint64_t r = ( c + 1 ) * 0x9e3779b97f4a7c15ull;		// where in each eighth of the cell
					double sum = 0.0, sigma = 0.0;
					for( int e = 0; e < 8; e++ ){
						double f[3];
						for( int a = 0; a < 3; a++ ){
							r ^= r >> 12;  r ^= r << 25;  r ^= r >> 27;
							f[a] = 0.5 * ( ( ( e >> a ) & 1 ) + ( ( r * 0x2545f4914f6cdd1dull ) >> 40 ) / 16777216.0 );
						}
						gmVector3 Le;
						const double s = V.sigmaGlow( gmVector3( g.lo[0] + ( i + f[0] ) * cell[0],
							g.lo[1] + ( j + f[1] ) * cell[1], g.lo[2] + ( k + f[2] ) * cell[2] ), Le );
						if( s > 0.0 ) sum += s * mean3( Le );
						sigma += s;
					}
					m[c] = sum / 8.0;
					sig[c] = sigma / 8.0;
				}
		};
		const double hop = std::min( cell[0], std::min( cell[1], cell[2] ) );
		auto leave = [&]( int j ){
			for( int k = 0; k < nz; k++ )
				for( int i = 0; i < nx; i++ ){
					const size_t c = ( (size_t)j * nz + k ) * nx + i;
					if( !( m[c] > 0.0 ) ) continue;
					double sum = 0.0;
					int dirs = 0;
					for( int a = 0; a < 27; a++ ){		// the 6 sides and the 8 corners
						const int dx = a % 3 - 1, dy = a / 3 % 3 - 1, dz = a / 9 - 1, r = dx * dx + dy * dy + dz * dz;
						if( r != 1 && r != 3 ) continue;
						const double q = hop / sqrt( (double)r ), sx = dx * q / cell[0], sy = dy * q / cell[1], sz = dz * q / cell[2];
						double x = i + 0.5, y = j + 0.5, z = k + 0.5, tau = -0.5 * sig[c] * hop;		// (from its middle)
						for( ; x >= 0.0 && x < nx && y >= 0.0 && y < ny && z >= 0.0 && z < nz && tau < 20.0; x += sx, y += sy, z += sz )
							tau += sig[( (size_t)y * nz + (size_t)z ) * nx + (size_t)x] * hop;
						sum += exp( -tau );
						dirs++;
					}
					out[c] = sum / dirs;
				}
		};
		auto rows = [&]( auto what ){
			std::atomic<int> row( 0 );
			std::vector<std::thread> pool;
			auto work = [&](){ for( int j; ( j = row++ ) < ny; ) what( j ); };
			for( unsigned t = 1; t < std::min( 4u, std::max( 1u, std::thread::hardware_concurrency() ) ); t++ ) pool.emplace_back( work );
			work();
			for( std::thread& t : pool ) t.join();
		};
		rows( fill );
		rows( leave );
		for( size_t c = 0; c < m.size(); c++ ) m[c] *= out[c];
		double all = 0.0, r2 = 0.0;
		gmVector3 mid;
		auto at = [&]( int i, int j, int k ){ return gmVector3( g.lo[0] + ( i + 0.5 ) * cell[0], g.lo[1] + ( j + 0.5 ) * cell[1], g.lo[2] + ( k + 0.5 ) * cell[2] ); };
		for( int j = 0, c = 0; j < ny; j++ ) for( int k = 0; k < nz; k++ ) for( int i = 0; i < nx; i++, c++ ){ all += m[c];  mid += at( i, j, k ) * m[c]; }
		if( !( all > 0.0 ) ) continue;		// too cold to glow
		mid = mid / all;
		for( int j = 0, c = 0; j < ny; j++ ) for( int k = 0; k < nz; k++ ) for( int i = 0; i < nx; i++, c++ ){
			const gmVector3 e = at( i, j, k ) - mid;
			r2 += m[c] * dot( e, e );
		}
		const double cellV = cell[0] * cell[1] * cell[2];
		for( int k = 0; k < 3; k++ ) g.centre[k] = (float)mid[k];
		g.r2 = (float)( r2 / all + dot( gmVector3( cell[0], cell[1], cell[2] ), gmVector3( cell[0], cell[1], cell[2] ) ) / 12.0 );
		g.power = (float)( all * cellV );
		for( double& x : m ) x = ( 1.0 - EVEN ) * x / all + EVEN / m.size();
		// the running shares, and each cell's density as they give it (they are floats)
		const size_t cdfs = ( ny + 1 ) + (size_t)ny * ( nz + 1 ) + (size_t)ny * nz * ( nx + 1 );
		std::vector<float> data( cdfs + m.size() );
		auto running = [&]( const double* share, int n, float* c ){
			double sum = 0.0, run = 0.0;
			for( int i = 0; i < n; i++ ) sum += share[i];
			c[0] = 0.0f;
			for( int i = 0; i < n; i++ ){ run += share[i];  c[i + 1] = (float)( run / sum ); }
			c[n] = 1.0f;
			return sum;
		};
		std::vector<double> row( nz ), layer( ny );
		float *cy = data.data(), *cz = cy + ny + 1, *cx = cz + (size_t)ny * ( nz + 1 ), *rho = cy + cdfs;
		for( int j = 0; j < ny; j++ ){
			for( int k = 0; k < nz; k++ ) row[k] = running( &m[( (size_t)j * nz + k ) * nx], nx, cx + ( (size_t)j * nz + k ) * ( nx + 1 ) );
			layer[j] = running( row.data(), nz, cz + (size_t)j * ( nz + 1 ) );
		}
		running( layer.data(), ny, cy );
		for( int j = 0; j < ny; j++ ) for( int k = 0; k < nz; k++ ) for( int i = 0; i < nx; i++ ){
			const float *z = cz + (size_t)j * ( nz + 1 ) + k, *x = cx + ( (size_t)j * nz + k ) * ( nx + 1 ) + i;
			rho[( (size_t)j * nz + k ) * nx + i] = (float)( ( (double)cy[j + 1] - cy[j] ) * ( (double)z[1] - z[0] ) * ( (double)x[1] - x[0] ) / cellV );
		}
		glowGridData.push_back( std::move( data ) );
		g.cdf = glowGridData.back().data();
		g.rho = g.cdf + cdfs;
		glowGrids.push_back( g );
		cerr << "aim at glow: " << nx << " x " << ny << " x " << nz << " cells, middle (" << mid << "), light sent out " << g.power << endl;
	}
}

// what a bounce from p along wi adds up in tracePath: the glow to the first surface or lamp,
//  and on through thin-walled sheets, past which goes what the media before them let through
gmVector3 Scene::glowToward( const gmVector3& p, const gmVector3& wi, double time ){
	const double inf = std::numeric_limits<double>::infinity();
	gmVector3 G, tr( 1, 1, 1 );
	ray_t ray;
	ray.set_origin( p );
	ray.set_dir( wi );
	for( int k = 0; k < 32; k++ ){
		hit_t hit;
		surface_t* s = checkIntersections( ray, gmEPSILON, inf, hit, time );
		const double tHit = s ? hit.getT() : inf;
		double tl = tHit, t;
		for( Light* l : lightsInScene )
			if( !l->isTraced() && l->hitBy( p, wi, t ) && t < tl && l->emitsToward( p ) ) tl = t;
		bool front;
		if( !tracedLights.empty() && nearestLight( ray.get_origin(), wi, gmEPSILON, tl, t, front ) ) tl = t;
		const gmVector3 o = ray.get_origin();
		G += mul( tr, volumeGlow( o, wi, tl, false ) );
		if( !s || tl < tHit ) break;
		// (tracePath's own test: it ends at a sheet with ink lines, hatches or no shading)
		material* m = s->getMaterial();
		if( !m->isThinWalled() || !m->isDielectric() || !( m->getRefractIndex() > 0.0 ) || m->hasHatches() || m->hasStipple()
				|| m->hasNprEdges() || m->hasToneShadingOn() || !( m->isMetal() || m->hasShadingOn() || m->isLayered() ) ) break;
		gmVector3 n = hit.getNormal();
		n.normalize();
		const gmVector3 q = o + wi * tHit;
		tr = mul( tr, gmVector3( 1, 1, 1 ) - shellReflectance( s, s->getMaterial(), q, fabs( dot( wi, n ) ), time ) ) * mediaTr( o, wi, tHit );
		if( max3( tr ) <= 0.0 ) break;
		ray.set_origin( q );
	}
	return G;
}

static inline double glowReach( const std::vector<mrt::GlowGrid>& g, const gmVector3& x ){
	const double a[3] = { x[0], x[1], x[2] };
	return mrt::glow::reach( g.data(), (int)g.size(), a );
}

static inline double glowPdf( const std::vector<mrt::GlowGrid>& g, const gmVector3& x, const gmVector3& d ){
	const double a[3] = { x[0], x[1], x[2] }, b[3] = { d[0], d[1], d[2] };
	return mrt::glow::pdf( g.data(), (int)g.size(), a, b );
}

// a direction from x at the glowing gas; its density is glowPdf. The slots' second numbers of the
//  glowing surfaces' and the fog's draws are free
static inline bool glowAim( const std::vector<mrt::GlowGrid>& g, const gmVector3& x, int depth, gmVector3& wi ){
	double uy, uz, ux, pick, unused, y[3];
	sample2D( depth, PSLOT_GLOW, uy, uz );
	sample2D( depth, PSLOT_EMIT_B, unused, ux );
	sample2D( depth, PSLOT_FOG, unused, pick );
	const double a[3] = { x[0], x[1], x[2] };
	mrt::glow::draw( g.data(), (int)g.size(), a, pick, uy, uz, ux, y );
	wi = gmVector3( y[0], y[1], y[2] ) - x;
	const double dist = wi.length();
	if( !( dist > 0.0 ) ) return false;
	wi = wi / dist;
	return true;
}

// next-event estimation at a point p in the fog, the ray having come along d:
//  light from the lights and emitters scattered toward -d (phase x Le x Tr),
//  before the albedo and the path's throughput. MIS with the phase-sampled bounce;
//  last: a bounce limit ends the path here, so no bounce shares the light (weight 1).
//  nl wavelengths lam[] (mrt-102; the lights' colours differ by lane, all else is
//  shared): out[k] for lam[k]
void Scene::fogInScatter( const gmVector3& p, const gmVector3& d, double g, int depth, bool last, double time,
		int nl, const double* lam, gmVector3* out ){
	const double inf = std::numeric_limits<double>::infinity();
	for( int k = 0; k < nl; k++ ) out[k] = gmVector3();
	ray_t shadowRay;
	shadowRay.set_origin( p );
	int li = -1;
	for( Light* light : lightsInScene ){
		li++;
		gmVector3 C[PathLanes::N];
		for( int k = 0; k < nl; k++ ) C[k] = lightAt( light, lam[k], lam[k] );
		// a spot: a point light's from its centre; an area light's per point (below)
		if( light->getIsSpot() && !light->isArea() ){
			const double sp = light->spot( p );
			if( sp <= 0.0 ) continue;
			for( int k = 0; k < nl; k++ ) C[k] = C[k] * sp;
		}
		if( !light->isArea() ){
			// point and directional lights: no falloff (irradiance pi C), as on surfaces
			const bool dir = light->getIdentity() == DIR_LIGHT;
			gmVector3 wi = dir ? light->getVector() : light->getVector() - p;
			double dist = wi.length();
			if( dist <= gmEPSILON ) continue;
			wi = wi / dist;
			if( dir ) dist = inf;
			shadowRay.set_dir( wi );
			if( occluded( shadowRay, gmEPSILON, dir ? inf : dist - gmEPSILON, time ) ) continue;
			const double kf = M_PI * phaseHG( dot( d, wi ), g ) * mediaTr( p, wi, dist );
			for( int k = 0; k < nl; k++ ) out[k] += C[k] * kf;
			continue;
		}
		// area light: one point, MIS with the phase function
		if( !light->emitsToward( p ) ) continue;
		if( light->isTraced() && !settings.lightSampling ) continue;	// brute force
		double u, v;
		sample2D( depth, PSLOT_LIGHT + li, u, v );
		const gmVector3 y = light->pointAt( p, u, v );
		gmVector3 wi = y - p;
		double dist = wi.length();
		if( dist <= gmEPSILON ) continue;
		wi = wi / dist;
		if( light->getIsSpot() ){		// from the point it leaves (spotToward; t-f04f26)
			const double sp = light->spotToward( p - y );
			if( sp <= 0.0 ) continue;
			for( int k = 0; k < nl; k++ ) C[k] = C[k] * sp;
		}
		double pl = light->pdfToward( p, wi, dist );
		if( pl <= 0.0 ) continue;
		shadowRay.set_dir( wi );
		if( occluded( shadowRay, gmEPSILON, dist - gmEPSILON, time ) ) continue;
		const double sa = M_PI / light->solidAngle( p );
		double f = phaseHG( dot( d, wi ), g );
		double w = last ? 1.0 : pl / ( pl + f );
		const double kf = f * mediaTr( p, wi, dist ) * w / pl;
		for( int k = 0; k < nl; k++ ) out[k] += ( C[k] * sa ) * kf;
	}
	// one point on the emissive surfaces
	if( !emitters.empty() ){
		double u0, u1, u2, unused;
		sample2D( depth, PSLOT_EMIT_A, u1, u2 );
		sample2D( depth, PSLOT_EMIT_B, u0, unused );
		gmVector3 y, ny;
		double pA;
		gmVector3 E = sampleEmitter( p, u0, u1, u2, y, ny, pA );
		gmVector3 wi = y - p;
		double dist = wi.length();
		if( dist > gmEPSILON ){
			wi = wi / dist;
			double cosY = -dot( ny, wi );		// one-sided: p must be in front
			if( cosY > 1e-6 ){
				shadowRay.set_dir( wi );
				if( !occluded( shadowRay, gmEPSILON, dist * ( 1.0 - 1e-4 ) - gmEPSILON, time ) ){
					double pe = pA * dist * dist / cosY;
					double f = phaseHG( dot( d, wi ), g );
					double w = last ? 1.0 : pe / ( pe + f );
					const gmVector3 e = E * ( f * mediaTr( p, wi, dist ) * w / pe );
					for( int k = 0; k < nl; k++ ) out[k] += e;
				}
			}
		}
	}
	// one direction on the environment, MIS with the phase function
	if( env ){
		double u, v, pe;
		sample2D( depth, PSLOT_ENV, u, v );
		gmVector3 wi;
		const gmVector3 Le = env->sample( u, v, wi, pe );
		if( pe > 0.0 ){
			shadowRay.set_dir( wi );
			if( !occluded( shadowRay, gmEPSILON, inf, time ) ){
				double f = phaseHG( dot( d, wi ), g );
				double w = last ? 1.0 : pe / ( pe + f );
				const gmVector3 e = Le * ( f * mediaTr( p, wi, inf ) * w / pe );
				for( int k = 0; k < nl; k++ ) out[k] += e;
			}
		}
	}
}

///////////// the integrator ///////////////////////////////////////////////

// mrt-185: every kind of light in the scene, for spectral.h LampDraw. RGB light is all that
//  tracePath adds without lightAt, and the lamps without a spectrum
void Scene::buildLampDraw( void ){
	lampDraw.reset();
	if( !spectralOn || !settings.lampWavelengths ) return;
	std::vector<const spectral::Curve*> lamps;
	std::vector<const spectral::Fluorescence*> dyes;
	bool rgb = env != NULL;
	for( Light* l : lightsInScene ){
		if( l->getSpectrum() ) lamps.push_back( l->getSpectrum() );
		else rgb = true;
	}
	for( const Volume& v : volumes ) if( v.emits ) rgb = true;
	for( double y : { -1.0, 1.0 } ) if( max3( backgroundToward( gmVector3( 0, y, 0 ) ) ) > 0.0 ) rgb = true;
	for( surface_t* s : surfacesInScene ){
		material* m = s->getMaterial();
		// (glowing; shaded by Whitted's code; the subsurface profile, whose lamps are RGB)
		if( m->hasEmission() || m->hasHatches() || m->hasStipple() || m->hasNprEdges() || m->hasToneShadingOn()
				|| !( m->isMetal() || m->hasShadingOn() || m->isLayered() || m->isHair() )
				|| ( m->hasSubsurface() && !m->subsurfaceWalk() ) ) rgb = true;
		if( const spectral::Fluorescence* f = m->getFluorescence() )
			if( std::find( dyes.begin(), dyes.end(), f ) == dyes.end() ) dyes.push_back( f );
	}
	auto d = std::make_shared<spectral::LampDraw>();
	if( !d->build( lamps, rgb, dyes ) ){
		cerr << "path: lamp_wavelengths: no light at the camera's wavelengths; drawn from the eye's curves" << endl;
		return;
	}
	lampDraw = d;
	cerr << "path: wavelengths drawn from the lamps: " << d->sources << " kind(s) of light ("
		<< lamps.size() << " lamp(s) with a spectrum, " << ( rgb ? "RGB light" : "no RGB light" ) << ", " << dyes.size() << " dye(s))" << endl;
}

double Scene::cameraWavelength( double u, gmVector3& beta ){
	if( lampDraw && settings.integrator == INTEGRATOR_PATH ) return lampDraw->wavelength( u, beta );
	if( spectralOn && settings.integrator == INTEGRATOR_PATH ) return spectral::cameraWavelength( u, beta );
	return spectrum::sampleWavelength( u, beta );
}

bool Scene::starSampled( surface_t* s ){
	if( emitterPdfArea( s ) <= 0.0 ) return false;
	if( strcmp( s->name(), "sphere" ) && strcmp( s->name(), "polygon" ) ) return false;	// buildEmitters'
	material* m = s->getMaterial();
	const bool npr = m->hasHatches() || m->hasStipple() || m->hasNprEdges() || m->hasToneShadingOn();
	return !npr && ( m->isMetal() || m->hasShadingOn() || m->isLayered() );	// tracePath's emission branch
}

bool Scene::starEmitter( double u0, double u1, double u2, gmVector3& y, gmVector3& ny, double& pdfA, gmVector3& E ){
	if( !starsSampled() ) return false;
	double target = u0 * emitterPower;
	size_t i = std::lower_bound( emitterCdf.begin(), emitterCdf.end(), target ) - emitterCdf.begin();
	if( i >= emitters.size() ) i = emitters.size() - 1;
	if( !starSampled( emitters[i].surface ) ) return false;	// the camera rays'
	E = sampleEmitter( gmVector3(), u0, u1, u2, y, ny, pdfA );
	return true;
}

// mrt-92: the veiling glare's lamps (mray.cc glareDirect): the emitters starEmitter samples
//  and the traced lights (mrt-86), half each when there are both; a traced light
//  uniformly, then a point on it as the direct lighting takes one (pointAt, pdfToward)
double Scene::glareSelEmit( void ) const {
	const bool e = !emitters.empty(), t = !tracedLights.empty() && settings.lightSampling;
	return e && t ? 0.5 : e ? 1.0 : 0.0;
}
bool Scene::glareLamp( const gmVector3& o, double lambda, double u0, double u1, double u2,
		gmVector3& y, double& pdfW, gmVector3& Le ){
	if( !glareSampled() ) return false;
	const double pe = glareSelEmit();
	if( u0 < pe ){
		gmVector3 ny;
		double pA;
		if( !starEmitter( u0 / pe, u1, u2, y, ny, pA, Le ) || !( pA > 0.0 ) ) return false;
		gmVector3 wi = y - o;
		const double dist = wi.length();
		if( !( dist > 0.0 ) ) return false;
		const double cosY = -dot( ny, wi ) / dist;
		if( !( cosY > 0.0 ) ) return false;		// the emitter's front, as camDirect sees it
		pdfW = pe * pA * dist * dist / cosY;
		return true;
	}
	const size_t nT = tracedLights.size();
	const double ut = ( u0 - pe ) / ( 1.0 - pe ) * nT;
	Light* l = tracedLights[std::min( (size_t)ut, nT - 1 )];
	if( !l->emitsToward( o ) ) return false;
	y = l->pointAt( o, u1, u2 );
	gmVector3 wi = y - o;
	const double dist = wi.length();
	if( !( dist > gmEPSILON ) ) return false;
	wi = wi / dist;
	const double pl = l->pdfToward( o, wi, dist );
	if( !( pl > 0.0 ) ) return false;
	Le = lightAt( l, lambda, lambda ) * ( M_PI / l->solidAngle( o ) );
	if( l->getIsSpot() ) Le = Le * l->spotToward( o - y );		// from y (t-f04f26)
	pdfW = ( 1.0 - pe ) / nT * pl;
	return true;
}

bool Scene::glareLampSeen( const gmVector3& o, const gmVector3& w, double lambda, double time,
		gmVector3& Le, double& pdfW ){
	if( !glareSampled() ) return false;
	const double inf = std::numeric_limits<double>::infinity();
	ray_t r;
	r.set_origin( o );   r.set_dir( w );
	hit_t hit;
	surface_t* s = checkIntersections( r, 0.0, inf, hit, time );
	const double tHit = s ? hit.getT() : inf;
	// a traced light in front of the surface (tracePath's camDirect: only with light
	//  sampling; without it the light still stops the ray)
	if( !tracedLights.empty() ){
		double t;
		bool front;
		Light* l = nearestLight( o, w, 0.0, tHit, t, front );
		if( l ){
			if( !front || !settings.lightSampling ) return false;
			Le = lightAt( l, lambda, lambda ) * ( M_PI / l->solidAngle( o ) );
			if( l->getIsSpot() ) Le = Le * l->spotToward( -w );		// from where w hits it (t-f04f26)
			pdfW = ( 1.0 - glareSelEmit() ) / tracedLights.size() * l->pdfToward( o, w, t );
			return pdfW > 0.0;
		}
	}
	if( !s || !starSampled( s ) ) return false;
	gmVector3 ng = hit.getNormal();
	ng.normalize();
	const double cosY = -dot( ng, w );
	if( !( cosY > 0.0 ) ) return false;		// the emitter's front by its geometric normal, as glareLamp
	Le = s->getMaterial()->getEmission();
	pdfW = glareSelEmit() * emitterPdfArea( s ) * tHit * tHit / cosY;
	return pdfW > 0.0;
}

///////////// traced caustics: specular manifold sampling (gpu/shared/mnee.h) /////////////
//
// `caustics traced` (the default). At a diffuse vertex x0, for each light, one
// point y on it; then the chains x0 -> glass (1 or 2 refractions) -> y and
// x0 -> one picked caustic mirror -> y are solved by the manifold Newton solver
// (Hanika, Droske & Fascione 2015) and added as
//   f Pi(1 - F or R) Beer Le dw0/dA_y / p(y) / p(seed finds this chain).
// Specular manifold sampling (Zeltner, Georgiev & Jakob 2020, sec. 4): a glass
// chain is seeded at random (one glass object picked, a direction into its
// bounding sphere, refracted on through up to 2 crossings), so every chain is
// found with some probability p, and 1/p is estimated without bias by
// Bernoulli trials: fresh seeds until one finds the same chain again, their
// count L (E[L] = 1/p). The count is capped (SMS_MAX_TRIALS; mneeReport tells how
// often the cap was hit, the estimator's only bias besides float precision).
// Several chains to the same y (a ball's fold) are each found with their own p,
// so all count. A flat mirror face or a mirror sphere has one chain per y, its
// exact seed is solved directly (p = 1); a mirror triangle with interpolated
// normals is sampled like glass. The BSDF path drops the light it reaches by
// exactly such a chain from such a vertex (tracePath's mneeTrack) if the solver
// looked for it (mneeTakes, mrt-156), so nothing is counted twice.

namespace mn = mrt::mnee;
static inline mn::D3 toD( const gmVector3& v ){ return mn::d3( v[0], v[1], v[2] ); }
static inline gmVector3 toG( const mn::D3& v ){ return gmVector3( v.x, v.y, v.z ); }

// SMS trial cap, and the render's counts for mneeReport
enum { SMS_MAX_TRIALS = 256 };
static std::atomic<long> smsEstimates( 0 ), smsTrials( 0 ), smsCapped( 0 );

// the surface around a hit, for the solver's normal moves
static void mneeShape( hit_t& hit, mn::Shape& sh ){
	sh = mn::Shape();
	const double r = hit.getSphereRadius();
	if( r > 0.0 ){
		sh.kind = 1;  sh.c = toD( hit.getSphereCenter() );  sh.r = r;
		return;
	}
	const plane* f = hit.getFace();
	const gmVector3* cn = f ? f->getCornerNormals() : NULL;
	if( !cn ) return;
	sh.kind = 2;
	const gmVector3 q0 = f->corner( 0 );
	sh.q0 = toD( q0 );
	sh.e1 = toD( f->corner( 1 ) - q0 );
	sh.e2 = toD( f->corner( 2 ) - q0 );
	sh.n0 = toD( cn[0] );  sh.n1 = toD( cn[1] );  sh.n2 = toD( cn[2] );
	gmVector3 n = hit.getNormal();
	sh.sgn = dot( n, f->faceNormal() ) < 0.0 ? -1.0 : 1.0;		// as plane::intersect turns it
}

// a direction from p into the sphere (c, r), uniform over its cone; from inside
//  it, uniform over all directions (a, b in [0,1))
static gmVector3 smsConeDir( const gmVector3& p, const gmVector3& c, double r, double a, double b ){
	gmVector3 w = c - p;
	const double d = w.length();
	double cosMax = -1.0;
	if( d > r ) cosMax = sqrt( std::max( 0.0, 1.0 - ( r / d ) * ( r / d ) ) );
	w = d > 0.0 ? w / d : gmVector3( 0.0, 0.0, 1.0 );
	const double ct = 1.0 - a * ( 1.0 - cosMax ), st = sqrt( std::max( 0.0, 1.0 - ct * ct ) ), ph = 2.0 * M_PI * b;
	gmVector3 e1, e2;
	frameAround( w, e1, e2 );
	return e1 * ( st * cos( ph ) ) + e2 * ( st * sin( ph ) ) + w * ct;
}

// two solved chains are the same chain
static bool smsSame( const mn::Vtx* a, int ka, const mn::Vtx* b, int kb, double tol ){
	if( ka != kb ) return false;
	for( int i = 0; i < ka; i++ )
		if( mn::len( a[i].p - b[i].p ) > tol ) return false;
	return true;
}

void Scene::buildMnee( void ){
	mneeOn = false;
	mneeMirrors.clear();
	mneeGlassCentres.clear();
	mneeGlassRadii.clear();
	mneeGlassObjs.clear();
	causticFallback = false;
	mneeDisp = false;
	mneeRough = false;
	smsEstimates = 0;  smsTrials = 0;  smsCapped = 0;
	if( settings.integrator != INTEGRATOR_PATH || settings.causticsMode != CAUSTICS_TRACED )
		return;
	std::vector<AccelPrim> prims, shells;
	gatherAccelPrims( surfacesInScene, prims, shells );
	long glass = 0, fallback = 0;
	for( const AccelPrim& p : prims )
		if( photonFallbackCaster( p.owner->getMaterial(), settings.glossCone ) ) fallback++;
	if( fallback && !mediaOn ){		// in fog the bounces find all caustics, as below
		causticFallback = true;
		cerr << "caustics: " << fallback << " caster prims the traced chains cannot solve: their caustics"
			" from the photon map" << endl;
	}
	std::map<surface_t*, std::pair<gmVector3, gmVector3> > box;	// glass object -> lo, hi
	for( const AccelPrim& p : prims ){
		material* m = p.owner->getMaterial();
		if( mneeGlass( m, settings.glossCone ) ){
			glass++;
			if( m->isDispersive() ) mneeDisp = true;
			if( m->getBlur() > 0.0 ) mneeRough = true;		// mneeGlass: not the cone
			const gmVector3 lo( p.lo[0], p.lo[1], p.lo[2] ), hi( p.hi[0], p.hi[1], p.hi[2] );
			auto it = box.find( p.surf );
			if( it == box.end() ) box[p.surf] = std::make_pair( lo, hi );
			else for( int a = 0; a < 3; a++ ){
				it->second.first[a] = std::min( it->second.first[a], lo[a] );
				it->second.second[a] = std::max( it->second.second[a], hi[a] );
			}
		}
		else if( mneeMirror( m ) ) mneeMirrors.push_back( p );
	}
	// in scene-file order, so the pick is the same run to run (gatherAccelPrims
	//  goes in that order)
	for( const AccelPrim& p : prims ){
		auto it = box.find( p.surf );
		if( it == box.end() ) continue;
		mneeGlassObjs.push_back( p.surf );
		mneeGlassCentres.push_back( ( it->second.first + it->second.second ) * 0.5 );
		mneeGlassRadii.push_back( ( it->second.second - it->second.first ).length() * 0.5 );
		box.erase( it );
	}
	int lights = 0;
	for( Light* l : lightsInScene )
		if( l->getIdentity() != DIR_LIGHT && !( l->isTraced() && !settings.lightSampling ) ) lights++;
	if( ( !glass && mneeMirrors.empty() ) || !lights || mediaOn ){
		if( mediaOn && ( glass || !mneeMirrors.empty() ) )
			cerr << "caustics: traced caustics off in fog or volumes (the bounces find them, noisily)" << endl;
		mneeMirrors.clear();
		mneeGlassCentres.clear();
		mneeGlassRadii.clear();
		mneeGlassObjs.clear();
		return;
	}
	mneeOn = true;
	cerr << "caustics: traced (SMS), " << glass << " glass/liquid prims (" << mneeGlassObjs.size() << " objects), " << mneeMirrors.size()
		<< " mirror prims, " << lights << " lights" << endl;
}

// paths that reached RenderSettings::PATH_SAFETY, and the throughput they still had
static std::mutex cutLock;
static long cutPaths = 0;
static double cutLeft = 0.0;
static void countCut( double left ){
	std::lock_guard<std::mutex> g( cutLock );
	cutPaths++;  cutLeft += left;
}

void Scene::pathReport( void ){
	if( cutPaths )
		cerr << "warning: " << cutPaths << " paths were cut at the safety limit of " << RenderSettings::PATH_SAFETY
			<< " vertices; they still carried a throughput of " << cutLeft / cutPaths << " on average, and where they are part of the picture that light is missing" << endl;
	cutPaths = 0;  cutLeft = 0.0;
}

void Scene::mneeReport( void ){
	if( !mneeOn || !smsEstimates ) return;
	cerr << "caustics: " << smsEstimates << " SMS estimates, " << (double)smsTrials / smsEstimates
		<< " trials each on average, " << smsCapped << " (" << 100.0 * smsCapped / smsEstimates
		<< "%) stopped at the cap of " << SMS_MAX_TRIALS << " (counted short: the only bias)" << endl;
}

// mrt-169: see scene.h. The same metal frame, f0, layers and pdf as tracePath's vertex
bool Scene::lampLayered( material* m, const gmVector3& albedo, const gmVector3& p, const gmVector3& ns,
		const gmVector3& wo, const gmVector3& wi, gmVector3& fCos, double& pdf ){
	fCos = gmVector3();
	pdf = 0.0;
	if( m->hasThinFilm() || ( m->isLayered() && settings.layersWeighted ) ) return false;
	metal_params* mp = m->getMetal();
	const gmVector3 f0 = settings.tonemap != TONEMAP_NONE ? tonemap::srgbDecode( mp->f0 ) : mp->f0;
	const gmVector3 tX = metalTangent( *mp, p, ns ), tY = cross( ns, tX );
	gmVector3 woL( dot( wo, tX ), dot( wo, tY ), dot( wo, ns ) );
	if( woL[2] < 1e-4 ){ woL[2] = 1e-4;  woL.normalize(); }
	const gmVector3 wiL( dot( wi, tX ), dot( wi, tY ), dot( wi, ns ) );
	if( !m->isLayered() ){
		fCos = ggx::evalCos( f0, woL, wiL, mp->ax, mp->ay );
		pdf = ggx::pdfVNDF( woL, wiL, mp->ax, mp->ay );
	}
	else{
		mrt::lw::Coated<double, LwFilm> t;
		makeCoated( t, *m->getLayers(), m->isMetal(), albedo, f0, mp->ax, mp->ay, woL, nullptr );
		fCos = fromLw( t.evalCos( toLw( wiL ) ) );
		pdf = t.pdf( toLw( wiL ) );
	}
	return true;
}

bool Scene::mneeTakes( Light* light, const MneeFrom& from, const gmVector3& y, int j ){
	if( from.all ) return true;
	return mn::solverTakes( toD( from.p ), toD( from.ns ), toD( y ), toD( mneeGlassCentres[j] ), (float)mneeGlassRadii[j],
		(int)mneeGlassObjs.size(), light->isTraced() ? (float)light->sampleArea() : 0.0f );
}

gmVector3 Scene::mneeDirect( const MneeFrom& from, int depth, double lambda, double time,
		const std::function<gmVector3( const gmVector3& )>& evalF ){
	const gmVector3& p = from.p;
	const double inf = std::numeric_limits<double>::infinity();
	gmVector3 sum;
	double u, v, um, ug, ua, ub;
	sample2D( depth, PSLOT_MNEE, u, v );		// the light point
	sample2D( depth, PSLOT_MNEE_B, um, ug );		// mirror pick, glass-object pick
	sample2D( depth, PSLOT_MNEE_C, ua, ub );		// the glass seed's direction
	const mn::D3 x0 = toD( p );
	// mrt-108, dispersive glass: the chain is solved at one wavelength, the path's
	//  (spectral, or picked by a dispersive refraction before), else one picked here
	//  whose RGB weight / pdf (lamFac) a chain through dispersive glass takes
	double lamS = lambda;
	gmVector3 lamFac( 1.0, 1.0, 1.0 );
	if( mneeDisp && lamS <= 0.0 ){
		double ul, unused;
		sample2D( depth, PSLOT_MNEE_D, ul, unused );
		lamS = spectrum::sampleWavelength( ul, lamFac );
	}
	// mrt-108, rough glass: chain vertex i's microfacet normal is drawn from (ur[i][0],
	//  ur[i][1]) by its own alpha, once for this estimate (the same in all its trials)
	double ur[mn::MAXV][2] = {};
	static_assert( mn::MAXV == 2, "one sample slot per chain vertex" );
	if( mneeRough ){
		sample2D( depth, PSLOT_MNEE_E, ur[0][0], ur[0][1] );
		sample2D( depth, PSLOT_MNEE_F, ur[1][0], ur[1][1] );
	}

	// the solver's ray casts: vertex i stays on its glass (same material, same side)
	//  or on its mirror prim; surf[i] is what it is on
	struct Tracer {
		Scene* sc;
		double time;
		material* mat[mn::MAXV];
		const AccelPrim* prim[mn::MAXV];
		surface_t* surf[mn::MAXV];
		bool hitOn( int i, const gmVector3& o, const gmVector3& d, hit_t& hit, gmVector3& q, surface_t*& s ){
			ray_t r;
			r.set_origin( o );
			r.set_dir( d );
			s = sc->checkIntersections( r, gmEPSILON, std::numeric_limits<double>::infinity(), hit, time );
			if( !s ) return false;
			q = o + d * hit.getT();
			if( prim[i] )
				return s == prim[i]->surf && ( prim[i]->face < 0 || hit.getHitFaceIndex() == prim[i]->face );
			return s->getMaterial() == mat[i];
		}
		bool project( int i, const mn::D3& o, const mn::D3& target, mn::Vtx& vx ){
			gmVector3 og = toG( o ), d = toG( target - o );
			const double l = d.length();
			// mrt-119: a target within libgm's zero of o (gmIsZero: the divide below asserts
			//  l >= gmEPSILON) is no direction: a degenerate chain, no contribution. It came
			//  from a shading point on a moving flat mirror's own face: the seed aimed at the
			//  face's corner centroid in the base pose (plane::corner; the time's pose since
			//  mrt-122), off the face's plane at the shutter time, so the ray grazed back into
			//  the face at t ~ 4e-10 and the mirrored target landed 1e-14 from x0
			if( !( l >= gmEPSILON ) ) return false;
			d = d / l;
			hit_t hit;
			gmVector3 q;
			surface_t* s;
			// from a hair along: a ray starting exactly ON a sphere (the previous
			//  vertex) must not take it again at t ~ 0
			if( !hitOn( i, og + d * ( 1e-9 * l ), d, hit, q, s ) ) return false;
			gmVector3 n = hit.getNormal();
			n.normalize();
			mn::Shape sh;
			mneeShape( hit, sh );
			// mrt-193: the side by the true face (lamp::glassWay)
			if( !prim[i] && ( mn::faceSide( sh, toD( n ), toD( d ) ) < 0.0 ) != vx.entering ) return false;
			vx.p = toD( q );
			vx.n = toD( n );
			vx.sh = sh;
			surf[i] = s;
			return true;
		}
	};
	Tracer tr0;
	tr0.sc = this;
	tr0.time = time;
	for( int i = 0; i < mn::MAXV; i++ ){ tr0.mat[i] = NULL;  tr0.prim[i] = NULL;  tr0.surf[i] = NULL; }

	// a glass seed: glass object j, direction (a, b) into its bounding sphere,
	//  Snell on through up to MAXV covered crossings (the first on object j)
	auto seedGlass = [&]( int j, double a, double b, mn::Vtx* vx, int& k, Tracer& t ) -> bool {
		k = 0;
		gmVector3 o = p, d = smsConeDir( p, mneeGlassCentres[j], mneeGlassRadii[j], a, b );
		const double scale = mneeGlassRadii[j] + ( mneeGlassCentres[j] - p ).length();
		while( k < mn::MAXV ){
			ray_t r;
			const double off = k ? 1e-9 * scale : 0.0;
			r.set_origin( o + d * off );
			r.set_dir( d );
			hit_t hit;
			surface_t* s = checkIntersections( r, gmEPSILON, inf, hit, time );
			if( !s ) break;
			material* m = s->getMaterial();
			if( !mneeGlass( m, settings.glossCone ) ) break;
			if( !k && s != mneeGlassObjs[j] ) return false;
			gmVector3 n = hit.getNormal();
			n.normalize();
			const gmVector3 q = o + d * ( off + hit.getT() );
			mneeShape( hit, vx[k].sh );
			const bool ent = mn::faceSide( vx[k].sh, toD( n ), toD( d ) ) < 0.0;		// mrt-193: by the true face
			vx[k].p = toD( q );
			vx[k].n = toD( n );
			vx[k].ior = m->getRefractIndexAt( lamS );		// getRefractIndex() unless dispersive
			vx[k].entering = ent;
			vx[k].facing = dot( d, n ) < 0.0;
			// rough (mneeGlass: `blur` without the cone): tracePath's alpha, its m drawn
			vx[k].alpha = m->getBlur() > 0.0 ? ggx::blurAlpha( m->getBlur(), vx[k].ior ) : 0.0;
			vx[k].ms = vx[k].mt = 0.0;
			if( vx[k].alpha > 0.0 ) mn::sampleRoughM( vx[k].alpha, ur[k][0], ur[k][1], vx[k].ms, vx[k].mt );
			t.mat[k] = m;
			t.prim[k] = NULL;
			t.surf[k] = s;
			k++;
			const gmVector3 nn = dot( d, n ) < 0.0 ? n : -n;		// faces the ray
			const double eta = ent ? 1.0 / vx[k - 1].ior : vx[k - 1].ior;
			o = q;
			// rough: on about the vertex's m, so the seed starts in the tilted chain's
			//  basin (about nn, chains through strongly tilted m were never found: -2.8%
			//  at blur 0.5); about nn if m turns it back or reflects it
			if( vx[k - 1].alpha > 0.0 ){
				mn::vtxFrame( vx[k - 1] );
				const gmVector3 mm = toG( mn::roughM( vx[k - 1] ) );
				const double cm = -dot( d, mm ), s2m = eta * eta * std::max( 0.0, 1.0 - cm * cm );
				if( cm > 0.0 && s2m < 1.0 ){
					gmVector3 dm = d * eta + mm * ( eta * cm - sqrt( 1.0 - s2m ) );
					dm.normalize();
					if( dot( dm, nn ) < 0.0 ){ d = dm;  continue; }
				}
			}
			const double ci = -dot( d, nn ), s2 = eta * eta * std::max( 0.0, 1.0 - ci * ci );
			if( s2 >= 1.0 ) return false;
			d = d * eta + nn * ( eta * ci - sqrt( 1.0 - s2 ) );
			d.normalize();
		}
		return k > 0;
	};
	// a mirror seed on prim P: a direction (a, b) into its bounds' sphere
	auto seedMirror = [&]( const AccelPrim& P, double a, double b, mn::Vtx* vx, Tracer& t ) -> bool {
		const gmVector3 lo( P.lo[0], P.lo[1], P.lo[2] ), hi( P.hi[0], P.hi[1], P.hi[2] );
		const gmVector3 d = smsConeDir( p, ( lo + hi ) * 0.5, ( hi - lo ).length() * 0.5, a, b );
		ray_t r;
		r.set_origin( p );
		r.set_dir( d );
		hit_t hit;
		if( !intersectPrim( P, r, gmEPSILON, inf, hit, time ) ) return false;
		t.mat[0] = NULL;
		t.prim[0] = &P;
		vx[0].ior = 0.0;
		vx[0].entering = true;
		return t.project( 0, x0, toD( p + d * hit.getT() ), vx[0] );
	};

	for( Light* light : lightsInScene ){
		if( light->getIdentity() == DIR_LIGHT || ( light->isTraced() && !settings.lightSampling ) )
			continue;
		// the light point and its pdf (area) or, a point light, its position
		const bool area = light->isArea();
		gmVector3 yG, ny;
		double lightArea = 0.0;
		if( area ){
			yG = light->surfacePoint( u, v, ny, lightArea );
			// a sphere: all of it (mrt-108). The chain's last vertex, not x0, sees y, so the half
			//  facing x0 missed light (-3% via a pane beside the receiver); contrib drops y facing away
		}
		else
			yG = light->getVector();
		const mn::D3 y = toD( yG );
		const double scale = len( y - x0 );
		if( !( scale > gmEPSILON ) ) continue;
		const double same = 1e-5 * scale;
		const bool lampShares = dot( from.lampG, from.lampG ) > 0.0 && lampDensity( light ) > 0.0;
		const int lampK = settings.vertexLimit() - depth - 2;	// glass vertices both still have room for

		// a solved chain's contribution, without the seed's 1/p
		auto contrib = [&]( mn::Vtx* vx, int k, Tracer& tr ) -> gmVector3 {
			const gmVector3 zero;
			// the light's side of the last vertex, and the light's front
			const gmVector3 xk = toG( vx[k - 1].p );
			gmVector3 toY = yG - xk;
			const double dY = toY.length();
			if( !( dY > gmEPSILON ) ) return zero;
			toY = toY / dY;
			mn::D3 ys, yt;
			if( area ){
				if( !( dot( ny, xk - yG ) > 0.0 ) || !light->emitsToward( xk ) ) return zero;
				mn::frameOf( toD( ny ), ys, yt );
			}
			else
				mn::frameOf( toD( -toY ), ys, yt );
			// a spot: an area light's from y, the point it leaves (t-f04f26); a point light's from its centre
			const double sp = !light->getIsSpot() ? 1.0 : area ? light->spotToward( xk - yG ) : light->spot( xk );
			if( sp <= 0.0 ) return zero;

			// each vertex: the right sides, Fresnel or the mirror's R, Beer inside
			gmVector3 T( 1.0, 1.0, 1.0 );
			double unfolded = 0.0;
			bool disp = false;		// through dispersive glass: at lamS
			for( int i = 0; i < k; i++ ){
				const gmVector3 a = i == 0 ? p : toG( vx[i - 1].p ), q = toG( vx[i].p );
				const gmVector3 b = i + 1 < k ? toG( vx[i + 1].p ) : yG;
				gmVector3 din = q - a, dout = b - q;
				const double lin = din.length(), lout = dout.length();
				if( !( lin > 0.0 && lout > 0.0 ) ) return zero;
				din = din / lin;  dout = dout / lout;
				unfolded += lin;
				const gmVector3 n = toG( vx[i].n );
				const double ci = dot( din, n ), co = dot( dout, n );
				if( vx[i].ior <= 0.0 ){
					if( !( ci * co < 0.0 ) ) return zero;		// a reflection stays on its side
					material* mm = tr.prim[i]->owner->getMaterial();
					// mrt-193: a sheet's, by its true face too (lamp::glassWay, as tracePath's sheets)
					if( mm->isThinWalled() && !( mn::faceSide( vx[i].sh, vx[i].n, toD( din ) ) * mn::faceSide( vx[i].sh, vx[i].n, toD( dout ) ) < 0.0 ) ) return zero;
					gmVector3 R;
					if( mm->isThinWalled() )		// a sheet (mrt-108): its reflectance at this angle
						R = shellReflectance( tr.surf[i], mm, q, std::min( 1.0, fabs( ci ) ), time );
					else{
						R = mm->getReflect();
						for( int ch = 0; ch < 3; ch++ ) R[ch] = std::min( 1.0, std::max( 0.0, R[ch] ) );
					}
					T = mul( T, R );
					continue;
				}
				// mrt-193: through the true face too, going in as the chain says (lamp::glassWay)
				const double gi = mn::faceSide( vx[i].sh, vx[i].n, toD( din ) ), go = mn::faceSide( vx[i].sh, vx[i].n, toD( dout ) );
				if( !( ci * co > 0.0 ) || !( gi * go > 0.0 ) || ( gi < 0.0 ) != vx[i].entering ) return zero;
				if( vx[i].alpha > 0.0 && ( ci < 0.0 ) != vx[i].facing ) return zero;		// rough: m on the side it was solved on
				if( tr.mat[i]->isDispersive() ) disp = true;
				const double eta = vx[i].entering ? 1.0 / vx[i].ior : vx[i].ior;
				double cosI = std::min( 1.0, fabs( ci ) ), gw = 1.0;
				if( vx[i].alpha > 0.0 ){		// rough: Fresnel about m, and W / (1 - F) (mnee.h)
					gw = mn::roughG( vx[i], toD( -din ), toD( dout ) );
					if( !( gw > 0.0 ) ) return zero;
					cosI = std::min( 1.0, -dot( din, toG( mn::roughM( vx[i] ) ) ) );
				}
				const double sin2T = eta * eta * std::max( 0.0, 1.0 - cosI * cosI );
				if( sin2T >= 1.0 ) return zero;		// total internal reflection
				T = T * ( ( 1.0 - fresnelDielectric( cosI, sqrt( 1.0 - sin2T ), eta ) ) * gw );
				if( !vx[i].entering ){		// Beer over the segment inside
					material* m = tr.mat[i];
					const gmVector3 ext = m->getRefractExtinction();
					T = mul( T, gmVector3( exp( -ext[0] * lin ), exp( -ext[1] * lin ), exp( -ext[2] * lin ) ) );
					if( spectralOn && lambda > 0.0 && m->getAbsorption() )
						T = T * exp( -m->getAbsorption()->at( lambda ) * lin );
				}
			}
			unfolded += dY;
			// the last segment, to the light (a traced light holding y lets it through)
			ray_t sr;
			sr.set_origin( xk );
			sr.set_dir( toY );
			if( occluded( sr, gmEPSILON, dY - gmEPSILON, time ) ) return zero;
			double dwdA;
			if( !mn::measure( vx, k, x0, y, ys, yt, scale, dwdA ) ) return zero;
			gmVector3 w0 = toG( vx[0].p ) - p;
			w0.normalize();
			// mrt-180: a smooth-normal mirror's true face on the bounce's side both ways, as tracePath asks (lampG)
			auto mirrorSides = [&](){
				gmVector3 n = toG( vx[0].n ), G = n;
				const plane* f = tr.prim[0]->face >= 0 ? ( (polygon*)tr.prim[0]->surf )->getFacePtr( tr.prim[0]->face ) : NULL;
				if( f && f->getCornerNormals() ) G = f->faceNormal();
				if( dot( n, w0 ) > 0.0 ) n = -n;
				if( dot( G, n ) < 0.0 ) G = -G;
				return dot( G, w0 ) < 0.0 && dot( G, toY ) > 0.0;
			};
			// mrt-160: shared by the path tracer and the lamp paths (tracePath's LampTrack)
			if( lampShares && dot( w0, from.lampG ) > 0.0 && k <= lampK && ( vx[0].ior > 0.0 ? lamp.startsAt( tr.surf[k - 1] ) && ( k < 2 || lampGlass( tr.surf[0] ) )
						: from.lampMirror && lampMirror( tr.surf[0], settings.glossCone ) && mirrorSides() )
					&& ( !from.shared || ( *from.shared )() ) )
				return zero;
			const gmVector3 f = evalF( w0 );
			if( f[0] + f[1] + f[2] <= 0.0 ) return zero;
			const gmVector3 C = lightAt( light, lambda, lambda ) * sp;
			// area: Le / p_A(y) = Le A. A point light (no falloff, as its direct
			//  light): intensity pi C unfolded^2, as the photon map gives it (photon.cc)
			const double g = area ? M_PI / light->solidAngle( xk ) * lightArea : M_PI * unfolded * unfolded;
			gmVector3 c = mul( mul( f, T ), C ) * ( g * dwdA );
			if( disp ) c = mul( c, lamFac );
			return std::isfinite( c[0] + c[1] + c[2] ) ? c : zero;
		};
		// SMS: the trials until a fresh seed finds chain vx again (E = 1/p)
		auto trials = [&]( const mn::Vtx* vx, int k, const std::function<bool( mn::Vtx*, int&, Tracer& )>& seed ) -> long {
			long L = 0;
			bool found = false;
			while( L < SMS_MAX_TRIALS ){
				L++;
				mn::Vtx wx[mn::MAXV];
				int kk = 0;
				Tracer t = tr0;
				if( seed( wx, kk, t ) && mn::solve( wx, kk, x0, y, scale, t ) && smsSame( vx, k, wx, kk, same ) ){
					found = true;
					break;
				}
			}
			smsEstimates++;
			smsTrials += L;
			if( !found ) smsCapped++;
			return L;
		};

		// glass: one object picked (x K), one random seed into it
		//  (mrt-160: all its chains are shared with the lamp paths where the surface is flat)
		const bool lampTakesAll = lampShares && !from.shared && lampK >= 2 && lamp.allGlass && dot( from.lampG, from.ns ) > 1.0 - 1e-12;
		if( !mneeGlassObjs.empty() && !lampTakesAll ){
			const int K = (int)mneeGlassObjs.size(), j = std::min( K - 1, (int)( ug * K ) );
			mn::Vtx vx[mn::MAXV];
			int k = 0;
			Tracer t = tr0;
			// the solution must start on object j: the trials (object j's seeds) then
			//  see all the seeds that can find it
			if( mneeTakes( light, from, yG, j ) && seedGlass( j, ua, ub, vx, k, t ) && mn::solve( vx, k, x0, y, scale, t )
					&& t.surf[0] == mneeGlassObjs[j] ){
				const gmVector3 c = contrib( vx, k, t );
				if( c[0] + c[1] + c[2] > 0.0 ){
					const long L = trials( vx, k, [&]( mn::Vtx* w, int& kk, Tracer& tt ){
						return seedGlass( j, randDouble(), randDouble(), w, kk, tt ); } );
					sum += c * ( (double)K * L );
				}
			}
		}

		// mirrors: one prim picked (x K)
		if( !mneeMirrors.empty() ){
			const int K = (int)mneeMirrors.size();
			const AccelPrim& P = mneeMirrors[std::min( K - 1, (int)( um * K ) )];
			const plane* face = P.face >= 0 ? ( (polygon*)P.surf )->getFacePtr( P.face ) : NULL;
			mn::Vtx vx[mn::MAXV];
			Tracer t = tr0;
			if( face && face->getCornerNormals() ){
				// interpolated normals: maybe several chains; SMS as glass, the seeds on P
				if( seedMirror( P, ua, ub, vx, t ) && mn::solve( vx, 1, x0, y, scale, t ) ){
					const gmVector3 c = contrib( vx, 1, t );
					if( c[0] + c[1] + c[2] > 0.0 ){
						const long L = trials( vx, 1, [&]( mn::Vtx* w, int& kk, Tracer& tt ){
							kk = 1;
							return seedMirror( P, randDouble(), randDouble(), w, tt ); } );
						sum += c * ( (double)K * L );
					}
				}
			}
			else{
				// a flat face or a sphere: one chain, seeded at it (p = 1). The face's
				//  corner centroid is on it (convex), the sphere's centre is behind it.
				//  mrt-122: both where the prim is at the sample's time, as the intersectors
				//  move it (matrixAtTime when time > 0). The base pose's centroid (and the
				//  sphere's whole-shutter bounds' centre) was off a moving mirror, so the seed
				//  ray missed it and the chain was lost: a translating quad lost 52% of its
				//  caustic (the BSDF path drops what the chain should have found)
				const bool moved = P.surf->movesWithTime() && time > 0.0;
				const gmMatrix4 T = moved ? P.surf->matrixAtTime( time ) : gmMatrix4::identity();
				gmVector3 c( 0.0, 0.0, 0.0 );
				if( face ){
					plane* fp = (plane*)face;
					const int nv = fp->getNumVertices();
					for( int i = 0; i < nv; i++ ) c += moved ? fp->cornerAt( i, T ) : fp->corner( i );
					c = c / std::max( 1, nv );
				}
				else if( moved ){
					gmVector3 sc0 = ( (sphere*)P.surf )->getCenter();
					const gmVector4 sc = T * ThreeToFour( &sc0 );
					c = gmVector3( sc[0], sc[1], sc[2] );
				}
				else
					c = gmVector3( 0.5 * ( P.lo[0] + P.hi[0] ), 0.5 * ( P.lo[1] + P.hi[1] ), 0.5 * ( P.lo[2] + P.hi[2] ) );
				gmVector3 d = c - p;
				if( !( d.length() > gmEPSILON ) ) continue;
				d.normalize();
				ray_t r;
				r.set_origin( p );
				r.set_dir( d );
				hit_t hit;
				if( !intersectPrim( P, r, gmEPSILON, inf, hit, time ) ) continue;
				const gmVector3 q = p + d * hit.getT();
				gmVector3 target = q;
				if( hit.getSphereRadius() > 0.0 ){
					const gmVector3 sc = hit.getSphereCenter();
					gmVector3 a = p - sc, b = yG - sc;
					a.normalize();  b.normalize();
					gmVector3 h = a + b;
					if( h.length() > 1e-9 ){ h.normalize();  target = sc + h * hit.getSphereRadius(); }
				}
				else{
					gmVector3 n = hit.getNormal();
					n.normalize();
					const gmVector3 yr = yG - n * ( 2.0 * dot( yG - q, n ) );	// y mirrored in the face's plane
					const gmVector3 e = yr - p;
					const double den = dot( e, n );
					if( fabs( den ) > 1e-12 ){
						const double tt = dot( q - p, n ) / den;
						if( tt > 0.0 && tt < 1.0 ) target = p + e * tt;
					}
				}
				t.mat[0] = NULL;
				t.prim[0] = &P;
				vx[0].ior = 0.0;
				vx[0].entering = true;
				if( !t.project( 0, x0, toD( target ), vx[0] ) ) continue;
				if( !mn::solve( vx, 1, x0, y, scale, t ) ) continue;
				sum += contrib( vx, 1, t ) * (double)K;
			}
		}
	}
	return sum;
}

gmVector3 Scene::tracePath( ray_t& camRay, double time, double camLambda, const gmVector3* camBeta, gmVector3* camSplit,
		gmVector3* camDirect, double* camDirectPdf, const PathLanes* camLanes ){
	const double inf = std::numeric_limits<double>::infinity();
	const int maxBounces = settings.bounceLimit(), maxVertices = settings.vertexLimit();
	int bounces = 0;			// diffuse and glossy bounces so far
	const double clampMax = spectralOn ? settings.clampIndirect * spectralClampScale : settings.clampIndirect;

	gmVector3 L;
	// mrt-102, hero-wavelength sampling (scene.h PathLanes): nA wavelengths lam[] with
	//  throughputs bet[] and contribution weights cw[]; lane 0 (the hero) is the path's
	//  own lambda and beta, so with one lane this is the single-wavelength tracer as it
	//  was. Every sampling decision is shared by the lanes and none of its pdfs depends
	//  on the wavelength (lobe picks use the lanes' mean albedo), so each lane's weight is
	//  its own f / pdf; where a pdf would depend on it (dispersion, the subsurface walk,
	//  layered materials, the dye's re-emission) the others end and the hero goes on alone
	int nA = 1;
	double lam[PathLanes::N] = { 0, 0, 0, 0 }, cw[PathLanes::N] = { 1, 1, 1, 1 };
	gmVector3 bet[PathLanes::N];
	double& lambda = lam[0];
	gmVector3& beta = bet[0];
	beta = gmVector3( 1.0, 1.0, 1.0 );
	auto terminateSecondary = [&](){ nA = 1; };
	// mrt-185: with the wavelengths drawn from the lamps, what takes the draw's own factor out of
	//  each lane's throughput again (spectral.h LampDraw::plain), for what judges a path by it
	const spectral::LampDraw* const draw = lampDraw.get();
	double plain[PathLanes::N] = { 1, 1, 1, 1 };
	// the radiance X (lambda-free) reaching the camera: sum_k cw_k beta_k x X
	auto betaSum = [&]() -> gmVector3 {
		if( nA == 1 ) return beta;
		gmVector3 b = bet[0] * cw[0];
		for( int k = 1; k < nA; k++ ) b += bet[k] * cw[k];
		return b;
	};
	// ... as the surfaces left it: for the roulette and the guide
	auto plainSum = [&]() -> gmVector3 {
		if( !draw ) return betaSum();
		if( nA == 1 ) return beta * plain[0];
		gmVector3 b = bet[0] * ( cw[0] * plain[0] );
		for( int k = 1; k < nA; k++ ) b += bet[k] * ( cw[k] * plain[k] );
		return b;
	};
	// a contribution with a lane-dependent part: term(k) = beta_k x X_k (x its weights)
	auto addLanes = [&]( auto term, int dep ){
		if( nA == 1 ){ addRadiance( L, term( 0 ), dep, clampMax ); return; }
		gmVector3 c = term( 0 ) * cw[0];
		for( int k = 1; k < nA; k++ ) c += term( k ) * cw[k];
		addRadiance( L, c, dep, clampMax );
	};
	// beta x= f for every lane (f lambda-free), and beta x= s
	auto mulAll = [&]( const gmVector3& f ){ for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], f ); };
	auto scaleAll = [&]( double f ){ for( int k = 0; k < nA; k++ ) bet[k] = bet[k] * f; };
	auto deadAll = [&](){
		for( int k = 0; k < nA; k++ ) if( max3( bet[k] ) > 0.0 ) return false;
		return true;
	};
	// the lanes' mean throughput
	auto meanBeta = [&]() -> gmVector3 {
		if( nA == 1 ) return plainSum();
		double w = 0.0;
		for( int k = 0; k < nA; k++ ) w += cw[k];
		return plainSum() / w;
	};
	// a limit ends the path at this vertex: its light samples take full weight, as no
	//  bounce follows to find the rest
	auto endsAt = [&]( int depth ){ return bounces >= maxBounces || depth + 1 >= maxVertices; };
	// no vertex left after this one; where only the safety limit says so, it is counted
	auto lastVertex = [&]( int depth ){
		if( depth + 1 < maxVertices ) return false;
		if( settings.maxBounces < 0 ) countCut( max3( plainSum() ) );
		return true;
	};
	// Russian roulette on it; true: the path ends
	enum { AIM_RAYS = 16 };		// mrt-179, the fan (below)
	bool fanned = false;		// this path has come from one: no other
	auto roulette = [&]( double c2, double least = 0.05 ){		// least: of the paths that end (at glass and mirrors none, glass_split.h)
		const double mx = max3( meanBeta() ) * ( fanned ? AIM_RAYS : 1 );		// (against its share: mrt-179)
		const double q = std::max( least, 1.0 - mx );
		if( c2 < q ) return true;
		for( int k = 0; k < nA; k++ ) bet[k] = bet[k] / ( 1.0 - q );
		return false;
	};
	// mrt-121: adjoint-driven Russian roulette (after Vorba and Krivanek, "Adjoint-Driven
	//  Russian Roulette and Splitting in Light Transport Simulation", SIGGRAPH 2016) for a
	//  guided bounce. The throughput roulette kills a guided bounce toward a bright light:
	//  its f / pdf is small, so its throughput is. Here the path's expected contribution,
	//  its mean throughput x li (the guide's radiance from the bounce's direction), is
	//  compared with the pixel's estimate I: at or over the weight window's floor
	//  2 / (1 + s) (s = 5, the paper's) it goes on, under it its survival is that ratio,
	//  and never below the throughput roulette's (so no weight exceeds what that one
	//  gives). Any survival > 0 with the 1 / survival weight is unbiased; the estimates
	//  only decide which paths are worth their cost. Without a pixel estimate, the
	//  throughput roulette. After bounce 3, as that one; true: the path ends.
	//  The paper's pure form (survival = the ratio, floored at 0.05) made gap_room's MSE
	//  5x to 45x worse: where the guide underestimates a direction, the 1 / survival
	//  weights compound into fireflies (mrt-121). No splitting (tracePath carries one path)
	auto adrrs = [&]( double c2, double li, int depth ){
		if( depth < 3 ) return false;
		const size_t px = (size_t)pixSamp.pixel;
		const double I = px < guidePixels ? (double)guidePixel[px] : 0.0;
		if( !( I > 0.0 ) ) return roulette( c2 );
		double thr, mx;
		if( nA == 1 ){ const gmVector3 b = plainSum();  thr = mean3( b );  mx = max3( b ); }
		else{
			double w = 0.0;
			for( int k = 0; k < nA; k++ ) w += cw[k];
			const gmVector3 b = plainSum() / w;
			thr = mean3( b );  mx = max3( b );
		}
		const double r = thr * li / I, S = 5.0;
		if( r >= 2.0 / ( 1.0 + S ) ) return false;
		const double surv = std::max( r, std::min( 0.95, mx ) );
		if( c2 < 1.0 - surv ) return true;
		for( int k = 0; k < nA; k++ ) bet[k] = bet[k] / surv;
		return false;
	};
	// mrt-167, `aim_at_glow`: the rays at the glowing gas wait until the path has ended, so that
	//  those that can bring next to nothing beside its light are mostly not traced (glow::keep).
	//  Its light must be counted where it is found in a training pass (gRec), a spectral scene, and
	//  on hair (the strand's own segment is skipped only there): those go at once, as does the
	//  oldest one where too many wait. f: throughput x f cos; pdfB: the bounce's density that way (0:
	//  none follows)
	struct GlowRay { gmVector3 p, wi, f; double pdfB, est; int depth; };
	enum { GLOW_WAIT = 8 };
	GlowRay glowWait[GLOW_WAIT];
	int numGlow = 0;
	auto sendGlow = [&]( const GlowRay& r ){
		const double q = mrt::glow::keep( r.est, mean3( L ) );
		if( q < 1.0 && randDouble() >= q ) return;
		const double pA = glowPdf( glowGrids, r.p, r.wi );
		if( pA > 0.0 )
			addRadiance( L, mul( r.f, glowToward( r.p, r.wi, time ) ) / ( q * ( pA + r.pdfB ) ), r.depth, clampMax );
	};
	const bool glowNow = spectralOn || camSplit || ( guide && guideRecord );
	auto aimGlow = [&]( const gmVector3& p, const gmVector3& wi, const gmVector3& f, double pdfB, int depth, bool now = false ){
		const GlowRay r = { p, wi, f, pdfB, mean3( f ) * glowReach( glowGrids, p ), depth };
		if( now || glowNow ){ sendGlow( r );  return; }
		if( numGlow == GLOW_WAIT ){
			sendGlow( glowWait[0] );
			for( int i = 1; i < GLOW_WAIT; i++ ) glowWait[i - 1] = glowWait[i];
			numGlow--;
		}
		glowWait[numGlow++] = r;
	};
	ray_t ray = camRay;
	bool specular = true;		// the last bounce was a mirror / glass (the camera counts)
	double pdfPrev = 0.0;		// solid-angle pdf the last bounce was sampled with (specular: 0, or a rough mirror's, roughMirror)
	gmVector3 pPrev = ray.get_origin();
	// thin-walled sheets (thin_film.h): the distance crossed since pPrev through
	//  them, and how many the path has crossed (each took a `depth`)
	double tShell = 0.0;
	int shellHops = 0;
	// tone mapped: surface and background colours are decoded from sRGB (see the top).
	//  Light colours and `emission` are intensities and stay as written.
	const bool linear = settings.tonemap != TONEMAP_NONE;
	auto toLinear = [&]( const gmVector3& c ){ return linear ? tonemap::srgbDecode( c ) : c; };
	// fog: sigma_t, and the albedo (a colour, decoded like a material's)
	const double sigmaT = fogOn ? settings.fogDensity : 0.0;
	const gmVector3 fogAlbedo = toLinear( settings.fogColor );
	bool prevFog = false;		// the last vertex was a scattering in the fog
	bool prevRough = false;		// ... a rough mirror that took light samples (roughMirror)
	// mrt-193: ... the path's x1, its first surface that is no sharp glass and no sharp mirror share (none of
	//  the camera's bounces before it: bounces 0 there, 1 after its own)
	bool prevX1 = false;
	// the light samples a vertex took of an area light: its shadow_samples at x1, seen directly as before,
	//  and since mrt-193 through glass or by a sharp mirror share too. There the lamp straight onto x1 is the
	//  light samples' and the bounce's alone (no lamp path keeps that hit), and with one sample the bounce
	//  kept a weight of 0.1 to 0.4 on the wine's table close under the window, seen through the glass: dots
	//  (MEASURED, mrt-193 worker 8). Balance heuristic with nL samples (Veach and Guibas 1995)
	auto lampSamples = [&]( Light* l, bool first, bool rough ){
		const int n = first ? l->gridN() * l->gridN() : 1;
		return rough ? std::max( (int)nextPow2( (uint32_t)n ), (int)ROUGH_LIGHT_SAMPLES ) : n;
	};
	// caustic photon map: looked up at the first diffuse vertex; from a diffuse
	//  bounce there, light reached through glass or a mirror is the map's
	bool causticLooked = false, causticCovered = false;
	// mrt-108, causticFallback: the covered chain met a photonFallbackCaster (only
	//  such light is in the map then)
	bool causticFb = false;
	auto causticDrop = [&](){ return causticCovered && specular && ( !causticFallback || causticFb ); };
	// traced caustics (MNEE): from a diffuse bounce at a vertex that solved the
	//  chains (mneeHere), the light reached through exactly such a chain is theirs:
	//  tracked while the path follows one (mneeLen vertices so far, mneeR a mirror).
	//  mrt-156: if the solver took it (mneeTakes), from where it began (mneeFrom) through
	//  the glass it met first; else it stays the bounce's, clamped as the solver's would be
	// mrt-160, paths from the lamps (lamp_paths.h): may one make this path too, so far?
	//  q > 0: yes: the density of its first vertex, seen directly, which scattered
	//  as matt; glass: the last vertex is glass they aim at. first: no vertex yet
	//  mrt-170, or seen in a glass ball: ball (its number, -1: none), in: segments inside it so
	//  far, open: still inside, d0: the camera ray
	//  mrt-180, lamp paths everywhere: glass: or a sharp mirror; deep: the last vertex is matt, glossy
	//  or wax and not the first; cosI, dens: there, the bounce's cosine and density (sampledRatio);
	//  q holds lamp::tilt of every surface the path has left since
	struct LampTrack { bool first = true, glass = false, deep = false;  double q = 0.0, cosI = 0.0, dens = 1.0;
		int ball = -1, in = 0;  bool open = false;  gmVector3 d0;
		bool seen( void ) const { return first || ( ball >= 0 && !open ); } } lt;
	// where lt.seen(): the density of the camera's paths at p, true normal n on their side
	//  mrt-197 (blocks.h): times this pixel's samples over the picture's: lamp paths go by the picture's count, so
	//  where a block takes more samples the camera's paths are that much denser. The lamp path's side asks the
	//  same of the pixel it lands on (lamp_paths.cc), which is this one
	static const bool lampCountBroken = blocks::brokenByEnv();
	const double lampCount = lampCountBroken ? 1.0 : byBlock.share( pixSamp.pixel );
	auto lampSeenAt = [&]( const gmVector3& p, const gmVector3& n ){
		if( lt.first ) return lampCount * mrt::lamp::seenFrom( lamp.cam, toD( ray.get_origin() ), toD( p ), toD( n ) );
		return lampCount * mrt::glassjoin::density( lamp.cam, lamp.balls[lt.ball], lamp.ballOneIn[lt.ball], toD( p ), toD( lt.d0 ), lt.in, dot( n, ray.get_dir_norm() ) );
	};
	lt.first = lamp.on;
	// mrt-174 (mesh_join.h): or was its first vertex D seen through glass? eyeLen: the glass
	//  surfaces from the camera on, nothing else yet (-1: something else), eyeKey: which. far:
	//  lt.q lacks the density of the camera's paths at D, which a lookup gives (0: a lamp path does
	//  not find this one), made only when the lamp is met
	//  (and for lamp_image.h: the lamp itself, seen so)
	int eyeLen = meshJoin.on || lampImages.on || merges.on || merges.tagPixels ? 0 : -1;
	// mrt-193 (merge.h): eyeDist: the path's length through that glass, up to its last surface;
	//  behind: the first surface that is no glass was seen through glass (the tags)
	//  eyeMirror: one of those surfaces was no glass but a sharp mirror share (a grape's 7%), which is glass
	//  to the look: the lamp paths' hits are merged at the first surface after it too. The paper's own rule
	//  (Georgiev, "Implementing Vertex Connection and Merging", 5.4): of a mixture the sharp part is followed
	//  with its chance and the rest "is still stored and used for connection and merging". The chance is in
	//  the camera's path up to here, which every maker of the path shares, so no weight changes.
	//  behindM: `behind`, by way of such a share
	double eyeDist = 0.0;
	//  mirrorSince: a sharp mirror share was followed since the last surface's bounce (the unweighted check counts
	//  what only glass lies behind, as the lamp paths' `onlyGlass` does)
	bool behind = false, eyeMirror = false, behindM = false, mirrorSince = false;
	//  waxBounce (the check of the look where a walk comes out, below): the last bounce that was no glass's left the exit
	//  of a walk that went in where a look was made through glass alone
	bool waxBounce = false;
	uint64_t eyeKey = 0;
	double eyeK = 1.0;		// camera paths that keep to it, expected (glass_split.h along)
	//  mrt-193: past a sharp mirror share too (lamp_image.h alongMirror); 0: by one that no point of the lamp images goes by
	struct FarSeen { bool on = false, asked = false, mirror = false;  gmVector3 D;  surface_t* s = nullptr;  uint64_t key = 0;  int len = 0;  double seen = 0.0; } far;
	auto farSeen = [&]() -> double {
		if( !far.asked ){
			far.asked = true;
			gmVector3 w = camRay.get_dir_norm();
			far.seen = meshSeen( far.D, far.s, w, far.key, far.len, time );
		}
		return far.seen;
	};
	std::function<bool()> farShared;
	if( meshJoin.on || merges.on ) farShared = [&](){ return farSeen() > 0.0; };
	// the path tracer's share of lamp light from y, met along d past such a glass (1: all of it)
	auto lampShared = [&](){ return lt.q > 0.0 && ( specular ? lt.glass : lt.deep ) && ( !far.on || farSeen() > 0.0 ); };
	auto lampWeight = [&]( const gmVector3& y, const gmVector3& ny, double pA ){
		const double cosL = -dot( ny, ray.get_dir_norm() );
		return pA > 0.0 && cosL > 0.0 ? 1.0 / ( 1.0 + lamp.weight( toD( y ), toD( -ray.get_dir_norm() ), cosL, pA, far.on ? lt.q * farSeen() : lt.q ) ) : 1.0;
	};
	// mrt-180: the same after a bounce that is not a mirror's: the light samples (density pl) share too
	auto lampWeight3 = [&]( const gmVector3& y, const gmVector3& ny, double pA, double pl, double w ){
		const double cosL = -dot( ny, ray.get_dir_norm() );
		if( !( pA > 0.0 && cosL > 0.0 ) ) return w;
		return 1.0 / ( 1.0 + mrt::lamp::sampledRatio( pl, lt.cosI, lt.dens )
			+ lamp.weight( toD( y ), toD( -ray.get_dir_norm() ), cosL, pA, far.on ? lt.q * farSeen() : lt.q ) );
	};
	auto lampNormal = []( Light* l, const gmVector3& from, const gmVector3& y ){
		gmVector3 ny = l->isRect() ? l->sampleNormal( from ) : y - l->getVector();
		ny.normalize();
		return ny;
	};
	bool mneeTrack = false, mneeR = false;
	int mneeLen = 0;
	MneeFrom mneeFrom;
	surface_t* mneeSurf = NULL;
	auto mneeTook = [&]( Light* l, const gmVector3& y ){
		if( mneeR ) return true;
		for( size_t j = 0; j < mneeGlassObjs.size(); j++ )
			if( mneeGlassObjs[j] == mneeSurf ) return mneeTakes( l, mneeFrom, y, (int)j );
		return false;
	};
	// dispersion: the path's wavelength (nm), picked at its first dispersive surface; 0 = RGB.
	//  A spectral scene (spectral.h) picks it at the camera, and the throughput starts
	//  as w(lambda) / pdf x k x W(lambda). lambda is lam[0] (above)
	// mrt-85: camSplit gets the radiance gathered before the path's first event that
	//  depends on the wavelength (a dispersive refraction): up to there the camera's
	//  four wavelengths share the path, after it only the hero holds
	bool splitDone = false;
	gmVector3 shared, branchL;	// that radiance, over the branches (below); L when this one began
	if( camDirect ) *camDirect = gmVector3();
	if( camDirectPdf ) *camDirectPdf = 0.0;
	if( camLanes && camLanes->n > 1 ){		// the traced camera's, several (mrt-102)
		nA = camLanes->n;
		for( int k = 0; k < nA; k++ ){
			lam[k] = camLanes->lam[k];  bet[k] = camLanes->beta[k];  cw[k] = camLanes->cw[k]; }
	}
	else if( camLambda > 0.0 ){		// the traced camera's (mrt-76)
		lambda = camLambda;
		beta = *camBeta;
	}
	else if( spectralOn ){
		double ul, vl;
		sample2D( 0, PSLOT_LAMBDA, ul, vl );
		nA = spectralLanes();
		// mrt-106: with lanes, stratify the lanes' offset, not the hero's quarter
		if( nA > 1 && pixSamp.stratify ) ul = optics::heroStratU( ul, vl );
		lambda = cameraWavelength( ul, beta );
		// mrt-102: the others at u + k / n (camera_optics.h heroU), each an equal share
		for( int k = 1; k < nA; k++ )
			lam[k] = cameraWavelength( optics::heroU( ul, k ), bet[k] );
		if( nA > 1 )
			for( int k = 0; k < nA; k++ ) cw[k] = 1.0 / nA;
	}
	if( draw ) for( int k = 0; k < nA; k++ ) plain[k] = draw->plain( lam[k] );
	// mrt-118 path guiding (guiding.h): gSamp, the trained SD-tree a bounce may be aimed
	//  by (null: guiding off, or no pass yet); gRec, a training pass: each non-specular
	//  surface bounce is noted (where, which way, its pdf, the throughput after it, L so
	//  far) and at the end gets the radiance that came back through it
	const guiding::SDTree* gSamp = ( guide && guide->ready() ) ? guide : nullptr;
	const bool gRec = guide && guideRecord;
	const guiding::SDTree* aimTree = ( lampAim && lampAim->ready() ) ? lampAim : nullptr;		// mrt-179
	bool aimed = false;		// since such a bounce only glass and mirrors: no roulette
	struct GVert { gmVector3 p, w, L; double pdf, thr; };
	static thread_local std::vector<GVert> gv;
	if( gRec ) gv.clear();

	// hair: rays leaving a strand skip the segment they left (hair.h)
	hairSkip::clear();
	struct SkipReset{ ~SkipReset(){ hairSkip::clear(); } } skipReset;

	// mrt-168, both ways at glass (gpu/shared/glass_split.h): the branches left to follow. Each
	//  was left before any matt or glossy bounce, so this is all that sets it apart from a new
	//  path (causticLooked: a part-mirror on the way reads the caustic map for its matt part)
	struct Branch {
		ray_t ray;
		gmVector3 bet[PathLanes::N], pPrev;
		double lambda, tShell, plain;
		int nA, depth, shellHops, ball, in;		// (ball, in, open: LampTrack's; its d0 is every branch's)
		bool splitDone, causticLooked, open, eyeMirror, mirrorSince;
		uint64_t name, eyeKey;
		int eyeLen;
		double eyeK, eyeDist;
	};
	static thread_local Branch waiting[mrt::split::MAX_WAITING];
	int numWaiting = 0, firstDepth = 0;
	bool splitting = false;		// this path has come to glass that way
	pixSamp.branch = 0;
	// mrt-179: where a bounce is aimed by the lamp paths (below), AIM_RAYS of them go on, each with
	//  its share: what one can carry is that much less. One such fan at a time
	struct Fan {
		Branch at;
		int left = 0, bounces;
		bool mnee;
		struct Ray { gmVector3 wi, bet[PathLanes::N]; double pdf; uint64_t name; } ray[AIM_RAYS];
	};
	static thread_local Fan fan;
	fan.left = 0;
	auto branchNow = [&]( int depth ) -> Branch {
		Branch b;
		b.ray = ray;  b.pPrev = pPrev;  b.lambda = lambda;  b.tShell = tShell;  b.plain = plain[0];
		b.nA = nA;  b.depth = depth;  b.shellHops = shellHops;  b.splitDone = splitDone;
		b.causticLooked = causticLooked;  b.name = pixSamp.branch;
		b.ball = lt.ball;  b.in = lt.in;  b.open = lt.open;
		b.eyeKey = eyeKey;  b.eyeLen = eyeLen;  b.eyeK = eyeK;  b.eyeDist = eyeDist;  b.eyeMirror = eyeMirror;  b.mirrorSince = mirrorSince;
		for( int k = 0; k < nA; k++ ) b.bet[k] = bet[k];
		return b;
	};
	auto take = [&]( const Branch& b ){
		ray = b.ray;  pPrev = b.pPrev;  lambda = b.lambda;  tShell = b.tShell;  plain[0] = b.plain;
		nA = b.nA;  shellHops = b.shellHops;  splitDone = b.splitDone;
		causticLooked = b.causticLooked;  pixSamp.branch = b.name;
		lt.ball = b.ball;  lt.in = b.in;  lt.open = b.open;
		eyeKey = b.eyeKey;  eyeLen = b.eyeLen;  eyeK = b.eyeK;  eyeDist = b.eyeDist;  eyeMirror = b.eyeMirror;  mirrorSince = b.mirrorSince;
		for( int k = 0; k < nA; k++ ) bet[k] = b.bet[k];
	};
	// may the path end here? Russian roulette after bounce 3; a branch that has made no
	//  matt bounce by the floor instead: roulette would bring a weak one back to full strength
	auto ends = [&]( double c2, int depth ) -> bool {
		const double least = specular ? mrt::split::least<double>( depth ) : 0.05;
		if( aimed ){
			if( c2 < least ) return true;
			if( least > 0.0 ) scaleAll( 1.0 / ( 1.0 - least ) );
			return false;
		}
		if( !splitting || bounces > 0 ) return depth >= 3 && roulette( c2, least );
		const double k = mrt::split::keep( max3( meanBeta() ), c2, depth );
		if( k != 1.0 ) scaleAll( k );
		return k <= 0.0;
	};

	for( ;; ){		// a branch of the path
	for( int depth = firstDepth; ; depth++ ){
		// the depth without the thin-walled sheets crossed (thin_film.h): what the
		//  camera sees through a bubble is still seen directly
		int rdepth = depth - shellHops;
		bool walkExit = false;		// shading where a subsurface walk left (see the bounce)
		double walkQ = 0.0;			// mrt-173: there, LampTrack::q past its matt bounce, and the true face
		gmVector3 walkG;
		// mrt-193, the look where a walk came out. lookRad: the radius of the look made at this surface (0: none);
		//  walkKind: the walk went in where that look was made, seen through glass alone; walkLook: and its exit is looked at
		double lookRad = 0.0;
		bool walkKind = false, walkLook = false;
		hit_t hit;
		surface_t* s = checkIntersections( ray, depth == 0 ? 0.0 : gmEPSILON, inf, hit, time );
		const double tHit = s ? hit.getT() : inf;
		const bool onHair = s && s->getMaterial()->isHair() && !strcmp( s->name(), "hair" );
		if( onHair )
			hairSkip::set( s, hit.getHitFaceIndex() );
		else
			hairSkip::clear();
		const gmVector3 d = ray.get_dir_norm();

		// a light on the way. An untraced light (`geometry off`) is invisible to the
		//  camera ray itself, as in Whitted, and its back lets the ray past; a traced
		//  one (mrt-86) is seen by every ray, and its back (or inside) is black
		Light* hl = NULL;
		double tl = tHit;
		bool hlFront = true;
		if( rdepth > 0 ){
			for( Light* l : lightsInScene ){
				double t;
				if( l->isTraced() ) continue;
				// a rectangle light's back emits nothing; the ray goes on past it
				if( l->hitBy( pPrev, d, t ) && t < tl && l->emitsToward( pPrev ) ){ tl = t; hl = l; }
			}
		}
		if( !tracedLights.empty() ){
			double t;
			bool front;
			// from the ray's own origin (past any thin-walled sheets), as tHit is
			Light* l = nearestLight( ray.get_origin(), d, depth == 0 ? 0.0 : gmEPSILON, tl, t, front );
			if( l ){ tl = t;  hl = l;  hlFront = front; }
		}

		////////// fog and volumes: does the ray scatter before what it reaches? //////////
		if( mediaOn ){
			const gmVector3 o = ray.get_origin();
			if( settings.glowAlongRay && !volumes.empty() ){
				gmVector3 G = volumeGlow( o, d, tl, specular );
				// mrt-167: after a bounce the last vertex has aimed at the gas too (balance heuristic,
				//  by the direction from there alone)
				if( !glowGrids.empty() && !specular && ( G[0] != 0.0 || G[1] != 0.0 || G[2] != 0.0 ) )
					G = G * ( pdfPrev / ( pdfPrev + glowPdf( glowGrids, pPrev, d ) ) );
				addRadiance( L, mul( betaSum(), G ), depth, clampMax );
			}
			double tc = inf;
			int med = -2;		// -1: the fog; 0..: that volume
			if( sigmaT > 0.0 ){
				double f0, f1, uf, unused;
				sample2D( depth, PSLOT_FOG, uf, unused );
				const double tf = -log( 1.0 - std::min( uf, 1.0 - 1e-12 ) ) / sigmaT;
				if( fogSpan( o, d, tl, f0, f1 ) && f0 + tf < f1 ){ tc = f0 + tf;  med = -1; }
			}
			// each volume: delta (Woodcock) tracking for its first real collision.
			//  The media are independent, so the nearest of their first collisions is
			//  the first collision in their sum (each search stops at the best so far)
			for( size_t vi = 0; vi < volumes.size(); vi++ ){
				const Volume& V = volumes[vi];
				double v0, v1;
				if( !V.span( o, d, std::min( tl, tc ), v0, v1 ) ) continue;
				const double inv = 1.0 / V.density;
				double t = v0;
				for( ;; ){
					t -= log( 1.0 - randDouble() ) * inv;
					if( t >= v1 ) break;
					if( randDouble() * V.density < V.sigmaT( o + d * t ) ){ tc = t;  med = (int)vi;  break; }
				}
			}
			if( med > -2 ){
				const gmVector3 pm = o + d * tc;
				hairSkip::clear();		// scattering in the medium, not on the strand
				const double g = med < 0 ? settings.fogG : volumes[med].g;
				const gmVector3 medAlbedoRGB = med < 0 ? fogAlbedo : toLinear( volumes[med].albedo );
				// a glowing volume: the collision estimator of its emission (per unit sigma_t)
				//  (a fire with a light_proxy: only where its light cannot stand in, volume.h)
				if( !settings.glowAlongRay && med >= 0 && volumes[med].emits && ( specular || !volumes[med].lightProxy ) )
					addRadiance( L, mul( betaSum(), volumes[med].emissionAt( pm ) ), depth, clampMax );
				for( int k = 0; k < nA; k++ ){
					const gmVector3 medAlbedo = ( spectralOn && lam[k] > 0.0 )
						? spectral::reflectance( medAlbedoRGB, lam[k] ) : medAlbedoRGB;
					bet[k] = mul( bet[k], medAlbedo );		// sigma_s / sigma_t; Tr / pdf = 1
				}
				// the camera ray scattered first: the medium is what the denoiser sees here
				if( depth == 0 && pixSamp.primary && !pixSamp.hit ){
					pixSamp.hit = true;
					pixSamp.ink = false;
					pixSamp.albedo = medAlbedoRGB;
					pixSamp.normal = gmVector3();
				}
				gmVector3 fogS[PathLanes::N];
				fogInScatter( pm, d, g, depth, endsAt( depth ), time, nA, lam, fogS );
				addLanes( [&]( int k ){ return mul( bet[k], fogS[k] ); }, depth );
				if( !glowGrids.empty() ){		// mrt-167: and one direction at the glowing gas
					gmVector3 wg;
					if( glowAim( glowGrids, pm, depth, wg ) ){
						const double f = phaseHG( dot( d, wg ), g );
						aimGlow( pm, wg, betaSum() * f, endsAt( depth ) ? 0.0 : f, depth );
					}
				}
				pixSamp.primary = false;
				if( bounces >= maxBounces || deadAll() || lastVertex( depth ) )
					break;
				double u, v, c, c2;
				sample2D( depth, PSLOT_BSDF, u, v );
				sample2D( depth, PSLOT_CHOICE, c, c2 );
				gmVector3 wi = sampleHG( d, g, u, v );		// f / pdf = 1
				pdfPrev = phaseHG( dot( d, wi ), g );
				specular = false;
				prevFog = true;
				causticCovered = false;
				mneeTrack = false;
				waxBounce = false;
				bounces++;
				pPrev = pm;
				tShell = 0.0;
				ray.set_origin( pm );
				ray.set_dir( wi );
				if( depth >= 3 && roulette( c2 ) )
					break;
				continue;
			}
		}

		if( hl && ( rdepth > 0 || hl->isTraced() ) ){
			{
				if( rdepth == 0 ){
					// the camera sees the lamp: the denoiser's albedo is its colour
					gmVector3 a = hlFront ? hl->getColor() : gmVector3();
					a.clamp( 0.0, 1.0 );
					pixSamp.albedo = a;
				}
				if( !hlFront )
					break;		// a traced light's back: opaque and black
				if( causticDrop() )
					break;		// in the caustic map already
				const bool chain = mneeTrack && specular && mneeLen > 0 && !( hl->isTraced() && !settings.lightSampling );
				const double lampPA = lampShared() ? lampDensity( hl ) : 0.0;
				if( chain && !( lampPA > 0.0 ) && mneeTook( hl, pPrev + d * ( tShell + tl ) ) )
					break;		// the manifold chain's (mneeDirect) already
				gmVector3 LeK[PathLanes::N];
				for( int k = 0; k < nA; k++ ){
					LeK[k] = lightAt( hl, lam[k], lam[k] ) * ( M_PI / hl->solidAngle( pPrev ) );
					if( hl->getIsSpot() )		// an area light: from where the ray hits it (t-f04f26)
						LeK[k] = LeK[k] * hl->spotToward( -d );
				}
				auto seen = [&](){
					if( nA == 1 ) return mul( beta, LeK[0] );
					gmVector3 c = mul( bet[0], LeK[0] ) * cw[0];
					for( int k = 1; k < nA; k++ ) c += mul( bet[k], LeK[k] ) * cw[k];
					return c;
				};
				// mrt-92, the glare's MIS: a traced light the camera ray sees directly
				if( camDirectPdf && depth == 0 && hl->isTraced() && settings.lightSampling && !tracedLights.empty() ){
					*camDirect = seen();
					*camDirectPdf = ( 1.0 - glareSelEmit() ) / tracedLights.size() * hl->pdfToward( pPrev, d, tShell + tl );
				}
				double w = 1.0;
				if( depth == 0 && lensLamps.on ){		// mrt-181: the joins through the lens bring the rest
					const gmVector3 y = pPrev + d * ( tShell + tl );
					gmVector3 ny = hl->isRect() ? hl->sampleNormal( pPrev ) : y - hl->getVector();
					ny.normalize();
					w = lensLampShare( lensLamps.of( hl ), pPrev, d, y, ny );
				}
				if( ( !specular || pdfPrev > 0.0 ) && !( hl->isTraced() && !settings.lightSampling ) ){
					// the previous vertex took nL samples of this light (a fog vertex: 1)
					int nL = lampSamples( hl, prevX1 && !prevFog, prevRough && !prevFog );
					double pl = hl->pdfToward( pPrev, d, tShell + tl );
					w = pdfPrev / ( nL * pl + pdfPrev );
				}
				if( lampPA > 0.0 ){
					const gmVector3 y = pPrev + d * ( tShell + tl );
					gmVector3 ny = hl->isRect() ? hl->sampleNormal( pPrev ) : y - hl->getVector();
					ny.normalize();
					w = specular ? lampWeight( y, ny, lampPA ) : lampWeight3( y, ny, lampPA, hl->pdfToward( pPrev, d, tShell + tl ), w );
					if( lampCheck.on ) LampCheck::add( lampCheck.bounce[specular ? 1 : 0], mean3( mul( betaSum(), LeK[0] ) ) );
					if( far.on ) meshjoin::addTo( meshjoin::counts.byCamera, mean3( mul( betaSum(), LeK[0] ) ) );
					if( merges.on && far.on && !far.mirror && specular && bounces == 1 && !mirrorSince ){
						merge::Store::add( merges.byBounce, mean3( mul( betaSum(), LeK[0] ) ) );
						if( w < 1.0 ) merge::Store::add( merges.byBounceW, mean3( mul( betaSum(), LeK[0] ) ) );
					}
				}
				// mrt-182: by glass alone; mrt-193: or by sharp mirror shares that the points go by too (eyeK, above; else the camera's alone)
				if( lampImages.on && eyeLen > 0 && ( !eyeMirror || eyeK > 0.0 ) && hl->isTraced() )
					w = lampImageWeight( camRay.get_dir_norm(), eyeK, max3( meanBeta() ) * eyeK, mean3( mul( betaSum(), LeK[0] ) ), eyeMirror );
				if( ( behind || behindM ) && specular && bounces == 1 ){
				merges.tag( pixSamp.pixel, behindM ? merge::TAG_MIRROR_BOUNCE : merge::TAG_BOUNCE, mean3( mul( betaSum(), LeK[0] ) ) * w );
				if( behindM && merges.on && !mirrorSince ){		// (shared or not: with the look off it is the camera's alone)
					merge::Store::add( merges.byBounceM, mean3( mul( betaSum(), LeK[0] ) ) );
					if( w < 1.0 ) merge::Store::add( merges.byBounceWM, mean3( mul( betaSum(), LeK[0] ) ) );
				}
			}
				if( waxBounce && specular && merges.on ){		// mrt-193: a walk's exit, glass, lamp (shared or not, as above)
					merge::Store::add( merges.byBounceX, mean3( mul( betaSum(), LeK[0] ) ) );
					if( w < 1.0 ) merge::Store::add( merges.byBounceWX, mean3( mul( betaSum(), LeK[0] ) ) );
				}
				addLanes( [&]( int k ){ return mul( bet[k], LeK[k] ) * w; }, chain ? mneeFrom.rdepth : rdepth );
				break;
			}
		}

		if( s == NULL ){
			if( env && ( rdepth > 0 || settings.envVisible ) ){
				// the environment; MIS with the light sample taken at the last vertex
				const gmVector3 Le = env->Le( d );
				double w = 1.0;
				if( !specular || pdfPrev > 0.0 ){
					const double pe = env->pdf( d );
					w = pdfPrev / ( pdfPrev + pe );
				}
				if( rdepth == 0 ){
					gmVector3 a = Le;
					a.clamp( 0.0, 1.0 );
					pixSamp.albedo = a;
				}
				addRadiance( L, mul( betaSum(), Le ) * w, rdepth, clampMax );
				break;
			}
			gmVector3 bg = toLinear( backgroundToward( d ) );
			if( rdepth == 0 )
				pixSamp.albedo = bg;
			addRadiance( L, mul( betaSum(), bg ), rdepth, clampMax );
			break;
		}

		material* m = s->getMaterial();
		const bool npr = m->hasHatches() || m->hasStipple() || m->hasNprEdges() || m->hasToneShadingOn();
		if( !onHair && ( npr || !( m->isMetal() || m->hasShadingOn() || m->isLayered() ) ) ){
			// Whitted shades it, and the path ends (calcPointColor notes the AOVs)
			gmVector3 c = calcPointColor( s, ray, hit, view.getEye(), rdepth, time );
			c.clamp( 0.0, 1.0 );
			c = toLinear( c );
			addRadiance( L, mul( betaSum(), c ), rdepth, clampMax );
			break;
		}

		gmVector3 p = ray.get_p();
		gmVector3 ng = hit.getNormal();		// before any bump or normal map
		ng.normalize();
		const gmVector3 albedoRGB = toLinear( surfaceAlbedo( s, ray, hit, time ) );	// may bump the normal
		// a spectral scene: the colour's reflectance at the path's wavelength (spectral.h)
		const bool spec = spectralOn && lambda > 0.0;
		const spectral::Curve* refl = spec ? m->getReflectance() : nullptr;	// `reflectance`
		const gmVector3 albedo = !spec ? albedoRGB
			: refl ? gmVector3( 1, 1, 1 ) * refl->at( lambda ) : spectral::reflectance( albedoRGB, lambda );
		gmVector3 n = hit.getNormal();
		n.normalize();
		gmVector3 wo = -d;
		// the side the ray arrived on, read from the surface, not the bumped normal
		bool ngFront = dot( ng, wo ) >= 0.0;
		gmVector3 ns = ngFront ? n : -n;
		gmVector3 ngs = ngFront ? ng : -ng;
		// relief (bump, normal map): light from below the true surface is dropped, and
		//  the shadow terminator softened (Chiang, Li & Burley, "Taming the Shadow
		//  Terminator", SIGGRAPH 2019 talk; Cycles does the same). No relief: 1.
		bool relief = n[0] != ng[0] || n[1] != ng[1] || n[2] != ng[2];
		double cosNgNs = std::max( 1e-6, dot( ngs, ns ) );
		auto terminator = [&]( const gmVector3& wi ) -> double {
			if( !relief ) return 1.0;
			const double cg = dot( ngs, wi ), cs = dot( ns, wi );
			if( cg <= 0.0 || cs <= 0.0 ) return 0.0;
			const double g = std::min( 1.0, cg / ( cs * cosNgNs ) );
			return g * ( 1.0 + g - g * g );		// -g^3 + g^2 + g
		};

		// texture filtering (texfilter.h): the differentials a perfect mirror or glass
		//  bounce passes on; N the normal it bounces off (dN oriented as N: sgn), rule
		//  its direction rule for an offset ray
		const RayDiff inDiff = ray.diff;
		RayDiff outDiff;
		auto specDiff = [&]( const gmVector3& N, double sgn, auto rule ) -> RayDiff {
			if( !inDiff.valid ) return RayDiff();
			const texfilter::Footprint fp = texfilter::footprint( inDiff, hit, p );
			gmVector3 dndx, dndy;
			texfilter::normalDerivs( hit, p, fp, dndx, dndy );
			return texfilter::transfer( inDiff, p, fp, N, dndx * sgn, dndy * sgn, rule );
		};

		// the camera ray's first hit: the denoiser's guides
		if( depth == 0 && pixSamp.primary && !pixSamp.hit ){
			pixSamp.hit = true;
			pixSamp.ink = false;
			pixSamp.normal = n;
			pixSamp.albedo = onHair ? m->getHair()->albedo()
				: m->isMetal() ? toLinear( m->getMetal()->f0 )
				: m->isDielectric() ? gmVector3( 1.0, 1.0, 1.0 ) : albedoRGB;
		}

		// a glowing surface (its front only: the side its normal points to)
		if( m->hasEmission() && dot( n, wo ) > 0.0 && !( causticDrop() && emitterPdfArea( s ) > 0.0 ) ){
			double w = 1.0;
			if( ( !specular || pdfPrev > 0.0 ) && rdepth > 0 ){
				double pA = emitterPdfArea( s );
				if( pA > 0.0 ){
					double cosY = std::max( fabs( dot( n, d ) ), 1e-9 );
					double pe = pA * ( tShell + tHit ) * ( tShell + tHit ) / cosY;
					w = pdfPrev / ( pdfPrev + pe );
				}
			}
			gmVector3 face;
			if( lampShared() && lampFace( s, hit, ng, face ) ){
				const double pA = lampDensity( s ), cosL = fabs( dot( face, d ) );
				w = specular ? lampWeight( p, face, pA )
					: lampWeight3( p, face, pA, emitterPdfArea( s ) * ( tShell + tHit ) * ( tShell + tHit ) / std::max( 1e-9, cosL ), w );
				if( lampCheck.on && pA > 0.0 ) LampCheck::add( lampCheck.bounce[specular ? 1 : 0], mean3( mul( betaSum(), m->getEmission() ) ) );
				if( far.on ) meshjoin::addTo( meshjoin::counts.byCamera, mean3( mul( betaSum(), m->getEmission() ) ) );
				if( merges.on && far.on && !far.mirror && pA > 0.0 && specular && bounces == 1 && !mirrorSince ){
					merge::Store::add( merges.byBounce, mean3( mul( betaSum(), m->getEmission() ) ) );
					if( w < 1.0 ) merge::Store::add( merges.byBounceW, mean3( mul( betaSum(), m->getEmission() ) ) );
				}
			}
			if( depth == 0 && lensLamps.on && dot( ng, wo ) > 0.0 && lampFace( s, hit, ng, face ) && dot( face, wo ) > 0.0 )		// mrt-181, as above
				w = lensLampShare( lensLamps.of( s ), camRay.get_origin(), d, p, face );
			if( ( behind || behindM ) && specular && bounces == 1 ){
				merges.tag( pixSamp.pixel, behindM ? merge::TAG_MIRROR_BOUNCE : merge::TAG_BOUNCE, mean3( mul( betaSum(), m->getEmission() ) ) * w );
				if( behindM && merges.on && !mirrorSince ){		// (shared or not: with the look off it is the camera's alone)
					merge::Store::add( merges.byBounceM, mean3( mul( betaSum(), m->getEmission() ) ) );
					if( w < 1.0 ) merge::Store::add( merges.byBounceWM, mean3( mul( betaSum(), m->getEmission() ) ) );
				}
			}
			if( waxBounce && specular && merges.on ){		// mrt-193: a walk's exit, glass, lamp (shared or not, as above)
				merge::Store::add( merges.byBounceX, mean3( mul( betaSum(), m->getEmission() ) ) );
				if( w < 1.0 ) merge::Store::add( merges.byBounceWX, mean3( mul( betaSum(), m->getEmission() ) ) );
			}
			addRadiance( L, mul( betaSum(), m->getEmission() ) * w, rdepth, clampMax );
			// the stars' share (starNee tests the emitter's front by its geometric normal)
			if( camDirect && depth == 0 && dot( ng, wo ) > 0.0 && starSampled( s ) ){
				*camDirect = mul( betaSum(), m->getEmission() ) * w;
				// mrt-92, the glare's MIS: the emitter sampling's density for this point, per
				//  steradian from the ray's origin (geometric normal, as the NEE uses)
				if( camDirectPdf ){
					const gmVector3 e = p - camRay.get_origin();
					const double cosY = fabs( dot( ng, d ) );
					*camDirectPdf = cosY > 0.0 ? glareSelEmit() * emitterPdfArea( s ) * dot( e, e ) / cosY : 0.0;
				}
			}
		}

		////////// glass: Fresnel picks reflection or refraction //////////
		if( !onHair && m->isDielectric() && m->getRefractIndex() > 0.0 ){
			// mrt-193: which side the ray is on by the true face, the way by n turned to the ray, and
			//  a way to the wrong side of the face is lost (lamp::glassWay)
			gmVector3 gface;
			const bool blended = glassFace( hit, n, ng, gface );
			const bool entering = dot( d, gface ) < 0.0, facing = dot( d, n ) < 0.0;
			const bool sheet = m->isThinWalled();		// no inside (thin_film.h)
			const int ballHere = lt.first && entering ? lamp.ballOf( s ) : -1;
			lt.first = false;		// seen through glass first: no lamp path gets to the camera
			if( eyeLen >= 0 && ( eyeLen >= lampimage::FAR || !lampGlass( s ) ) ){ eyeLen = -1;  behind = behindM = false; }	// (but by mrt-174)
			if( lt.q > 0.0 ){
				if( lampGlass( s ) ) lt.glass = lamp.startsAt( s );
				else lt.q = 0.0;
			}
			if( !entering && !sheet ){
				// Beer: the ray crossed the inside (refract_extinct is per unit length)
				gmVector3 ext = m->getRefractExtinction();
				mulAll( gmVector3( exp( -ext[0] * tHit ), exp( -ext[1] * tHit ), exp( -ext[2] * tHit ) ) );
				// `absorption` (spectral.h): Beer at the path's wavelength
				if( spectralOn && lambda > 0.0 && m->getAbsorption() )
					for( int k = 0; k < nA; k++ )
						bet[k] = bet[k] * exp( -m->getAbsorption()->at( lam[k] ) * tHit );
			}
			if( lastVertex( depth ) )
				break;
			double ior = m->getRefractIndex();
			if( m->isDispersive() && !sheet ){
				if( !splitDone ){ shared += L - branchL;  splitDone = true; }
				terminateSecondary();		// mrt-102: the refraction depends on the wavelength
				// the first dispersive surface picks the path's wavelength (stratified over
				//  the pixel's samples); its RGB weight / pdf goes into the throughput
				if( lambda <= 0.0 ){
					double ul, unused;
					sample2D( depth, PSLOT_LAMBDA, ul, unused );
					gmVector3 fac;
					lambda = spectrum::sampleWavelength( ul, fac );
					beta = mul( beta, fac );
				}
				ior = m->getRefractIndexAt( lambda );
			}
			const double eta = entering ? 1.0 / ior : ior;
			const gmVector3 nn = facing ? n : -n;		// faces the incoming ray
			// blur: a rough GGX dielectric (mrt-95, microfacet.h; Walter et al. 2007),
			//  unless `gloss_cone on`. The ray meets a sampled visible microfacet normal
			//  nm in place of nn: Fresnel picks reflection or refraction at nm, and the
			//  throughput takes G2/G1
			const double blurK = m->getBlur();
			const bool rough = blurK > 0.0 && !sheet && !settings.glossCone;
			const double roughA = rough ? ggx::blurAlpha( blurK, ior ) : 0.0;
			double u, v, c, c2;
			gmVector3 nm = nn;
			if( rough ){
				sample2D( depth, PSLOT_BSDF, u, v );
				nm = ggx::sampleRoughNormal( d, nn, roughA, u, v );
			}
			const double cosI = std::min( 1.0, -dot( d, nm ) );
			if( rough && cosI <= 0.0 )
				break;		// a back-facing microfacet (past a grazing shading normal)
			const double sin2T = eta * eta * std::max( 0.0, 1.0 - cosI * cosI );
			double F = 1.0, cosT = 0.0;
			if( sin2T < 1.0 ){
				cosT = sqrt( 1.0 - sin2T );
				F = fresnelDielectric( cosI, cosT, eta );
			}
			// a thin film or a thin-walled sheet: the reflectance is RGB. Fresnel picks
			//  by its mean; the throughput takes Fc / F or (1 - Fc) / (1 - F)
			gmVector3 Fc;
			bool coloured = false;
			if( sheet ){
				Fc = shellReflectance( s, m, p, cosI, time );
				coloured = true;
			}
			else if( m->hasThinFilm() && sin2T < 1.0 ){
				const double n1 = entering ? 1.0 : ior, n3 = entering ? ior : 1.0;
				Fc = filmAt( s, m, p, time, n1, gmVector3( n3, n3, n3 ), gmVector3( 0, 0, 0 ) ).R( cosI );
				coloured = true;
			}
			if( coloured )
				F = std::min( 0.999, std::max( 0.001, mean3( Fc ) ) );
			if( !rough )
				sample2D( depth, PSLOT_BSDF, u, v );
			sample2D( depth, PSLOT_CHOICE, c, c2 );
			// the ray goes on as the reflection or the refraction; false: it is lost. share:
			//  this way's part of the throughput; NULL: Fresnel picked it, and cancels
			auto goOn = [&]( bool reflected, const gmVector3* share ) -> bool {
				gmVector3 wi;
				RayDiff out;
				// mrt-170: but by way of one glass ball, off it or through it
				if( ballHere >= 0 ){ lt.ball = ballHere;  lt.in = reflected ? 0 : 1;  lt.open = !reflected;  lt.d0 = d; }
				else if( lt.ball >= 0 ){
					if( !lt.open || entering || lamp.ballObjs[lt.ball] != s || ( reflected && ++lt.in > mrt::glassjoin::MAX_IN ) ) lt.ball = -1;
					else lt.open = reflected;
				}
				if( eyeLen >= 0 ){
					const double part = reflected ? F : 1.0 - F;
					eyeK = settings.glassSplit ? mrt::split::along( eyeK, part, max3( meanBeta() ), eyeLen )
						: mrt::split::alongOne( eyeK, part, max3( meanBeta() ), eyeLen );
				}
				if( eyeLen >= 0 ){ eyeLen++;  eyeDist += tHit;  eyeKey = meshjoin::nextKey( eyeKey, s, reflected ); }
				if( mneeTrack ){
					if( !reflected && !sheet && mneeGlass( m, settings.glossCone ) && mneeLen < mn::MAXV && !mneeR ){
						if( mneeLen++ == 0 ) mneeSurf = s;
					}
					else if( reflected && sheet && mneeLen == 0 && mneeMirror( m ) ){ mneeLen = 1;  mneeR = true; }	// mrt-108
					else mneeTrack = false;
				}
				if( share ){
					mulAll( *share );
					if( reflected ) pixSamp.branch = mrt::split::name( pixSamp.branch, depth );
				}
				else if( coloured )
					for( int k = 0; k < nA; k++ )
						bet[k] = reflected ? mul( bet[k], Fc ) / F : mul( bet[k], gmVector3( 1, 1, 1 ) - Fc ) / ( 1.0 - F );
				if( rough ){
					// no ray differentials through a rough surface (as the cone had none)
					wi = reflected ? d + nm * ( 2.0 * cosI ) : d * eta + nm * ( eta * cosI - cosT );
					const double w = ggx::roughWeight( d, wi, nn, roughA, !reflected );
					if( w <= 0.0 ) return false;		// scattered to the wrong side
					scaleAll( w );
				}
				else if( reflected ){
					wi = d + nn * ( 2.0 * cosI );
					out = specDiff( nn, facing ? 1.0 : -1.0,
						[]( const gmVector3& dd, const gmVector3& nv, gmVector3& out ){
							out = dd + nv * ( 2.0 * std::min( 1.0, -dot( dd, nv ) ) );
							return true;
						} );
				}
				else if( sheet ){
					// straight through: not a vertex for MIS (see the top); only the
					//  distance and the vertex count are noted
					tShell += tHit;
					shellHops++;
					ray.set_origin( p );
					pixSamp.primary = false;
					return true;
				}
				else{
					wi = d * eta + nn * ( eta * cosI - cosT );
					double blur = m->getBlur();
					if( blur <= 0.0 )
						out = specDiff( nn, facing ? 1.0 : -1.0,
							[eta]( const gmVector3& dd, const gmVector3& nv, gmVector3& out ){
								const double ci = std::min( 1.0, -dot( dd, nv ) );
								const double s2 = eta * eta * std::max( 0.0, 1.0 - ci * ci );
								if( s2 >= 1.0 ) return false;
								out = dd * eta + nv * ( eta * ci - sqrt( 1.0 - s2 ) );
								return true;
							} );
					if( blur > 0.0 ){
						gmVector3 a, b;
						wi.normalize();
						frameAround( wi, a, b );
						wi = wi + a * ( blur * ( u - 0.5 ) ) + b * ( blur * ( v - 0.5 ) );
					}
				}
				if( wi.length() <= gmEPSILON )
					return false;
				// mrt-193 (in mrt-180's place: lamp::faceAllows past the first matt bounce)
				if( blended && !mrt::lamp::glassWay( reflected, dot( d, gface ), dot( wi, gface ) ) ) return false;
				if( lamp.everywhere && lt.q > 0.0 ){		// mrt-180 (a lamp path enters where this one leaves: 1 / eta^2)
					gmVector3 face;
					lt.q = lampFace( s, hit, n, face ) ? lt.q * lamp.tilt( dot( wi, n ), dot( wi, face ) ) * lamp.tilt( dot( d, face ), dot( d, n ) )
						/ ( reflected ? 1.0 : eta * eta ) : 0.0;
				}
				if( causticCovered && !isCausticCaster( m ) )
					causticCovered = false;		// photons don't come this way
				if( photonFallbackCaster( m, settings.glossCone ) ) causticFb = true;
				specular = true;
				pdfPrev = 0.0;
				pPrev = p;
				tShell = 0.0;
				prevFog = false;
				ray.set_origin( p );
				ray.set_dir( wi );
				ray.diff = out;
				pixSamp.primary = false;
				return true;
			};
			if( settings.glassSplit && bounces == 0 ) splitting = true;
			if( splitting && bounces == 0 && ( sheet || sin2T < 1.0 ) && numWaiting < mrt::split::MAX_WAITING && depth < mrt::split::LONG ){
				// both ways (glass_split.h): the stronger one waits
				const gmVector3 one( 1, 1, 1 ), fR = coloured ? Fc : one * F, fT = one - fR, b = meanBeta();
				const double wR = max3( mul( b, fR ) ), wT = max3( mul( b, fT ) );
				const double kR = mrt::split::keep( wR, c, depth ), kT = mrt::split::keep( wT, c2, depth );
				const gmVector3 sR = fR * kR, sT = fT * kT;
				bool reflected = kR > 0.0;
				if( !reflected && kT <= 0.0 )
					break;
				if( reflected && kT > 0.0 ){
					reflected = wR <= wT;
					const Branch here = branchNow( depth );
					if( goOn( !reflected, reflected ? &sT : &sR ) )
						waiting[numWaiting++] = branchNow( depth );
					take( here );
				}
				if( !goOn( reflected, reflected ? &sR : &sT ) )
					break;
				continue;
			}
			const bool through = sheet && !( c < F );
			if( !goOn( c < F, NULL ) )
				break;
			if( ends( c2, depth ) )
				break;
			if( through && deadAll() )
				break;
			continue;
		}

		////////// direct light: evalF(wi) = BSDF x cos, pdfB(wi) = the bounce's pdf //////////
		// (a subsurface walk's exit comes back here, walkExit: there the surface is
		//  a white Lambertian boundary, the walk's throughput already holds the colour)
	shadeVertex:
		const bool isMetal = !walkExit && !onHair && m->isMetal();
		const bool layered = !walkExit && !onHair && m->isLayered();	// principled layers (principled.h)
		// mrt-194 (cloth.h): a thin sheet of cloth: matt toward both sides, f on the whole sphere
		const cloth_params* const cb = !walkExit && !onHair && m->isCloth() ? m->getCloth() : nullptr;
		// mrt-102: a layered material's pdf depends on the wavelength (its albedo and f0;
		//  the traced walk's is stochastic): the hero alone from here, before its light samples
		if( layered ) terminateSecondary();
		// each lane's albedo (the hero's is albedo)
		gmVector3 albedoK[PathLanes::N];
		albedoK[0] = albedo;
		for( int k = 1; k < nA; k++ )
			albedoK[k] = refl ? gmVector3( 1, 1, 1 ) * refl->at( lam[k] ) : spectral::reflectance( albedoRGB, lam[k] );
		gmVector3 R = ( !walkExit && !onHair && !isMetal && !layered && m->isReflective() ) ? m->getReflect() : gmVector3();
		for( int ch = 0; ch < 3; ch++ ) R[ch] = std::min( 1.0, std::max( 0.0, R[ch] ) );
		// a fluorescent dye on a diffuse surface (spectral.h; spectral scenes only): the
		//  base reflects 1 - a(lambda) of the light (kd), and the dye gives out
		//  F(lambda) (kfl) of the light at shorter wavelengths, read at lamS (one
		//  wavelength drawn for the light samples here)
		const spectral::Fluorescence* fl = ( !walkExit && !onHair && !isMetal && !layered && lambda > 0.0 )
			? m->getFluorescence() : nullptr;
		gmVector3 kdK[PathLanes::N];
		for( int k = 0; k < nA; k++ )
			kdK[k] = onHair || cb ? gmVector3()
				: walkExit ? gmVector3( 1.0, 1.0, 1.0 )
				: fl ? mul( albedoK[k], gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) ) * ( 1.0 - fl->absorb( lam[k] ) )
				: mul( albedoK[k], gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) );
		gmVector3 kflK[PathLanes::N];
		// flRatio: an RGB source at lamS, W(lamS) / W(lambda); per lane, from the same draw
		double lamSK[PathLanes::N] = { 0, 0, 0, 0 }, flRatioK[PathLanes::N] = { 0, 0, 0, 0 };
		double srcK[PathLanes::N] = { 1, 1, 1, 1 };
		const float* const flDraw = fl && draw ? draw->dye( fl ) : nullptr;
		if( fl ){
			double u1, u2;
			sample2D( depth, PSLOT_FLUOR, u1, u2 );
			for( int k = 0; k < nA; k++ ){
				// (mrt-185: from the lamps, its weight in srcK; each lane at its own quarter)
				lamSK[k] = flDraw ? spectral::LampDraw::source( flDraw, *fl, optics::heroU( u1, k ), lam[k], srcK[k] )
					: fl->sampleSource( u1, lam[k] );
				if( lamSK[k] > 0.0 ){
					kflK[k] = gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) * fl->reemission( lam[k] );
					flRatioK[k] = spectral::white( lamSK[k] ) / spectral::white( lam[k] ) * srcK[k];
				}
			}
		}
		auto any = []( const gmVector3& f ){ return f[0] + f[1] + f[2] > 0.0; };
		// the diffuse's pick: the lanes' mean albedo (mrt-102: one pdf for all of them)
		double aD = fl ? mean3( kdK[0] + kflK[0] ) : mean3( kdK[0] );
		if( nA > 1 ){
			for( int k = 1; k < nA; k++ ) aD += fl ? mean3( kdK[k] + kflK[k] ) : mean3( kdK[k] );
			aD /= nA;
		}
		const double aR = mean3( R );
		const double pMirror = mirrorPick( aR, aD );		// (lamp_paths.h: the lamp images' points read it too, mrt-193)
		// subsurface: its share of the diffuse. The random walk (default) takes it at
		//  every vertex, as a lobe of the bounce; the profile takes its share of the
		//  first hit's direct light only
		const double sss = ( !walkExit && m->hasSubsurface() && !layered && !onHair
				&& ( m->subsurfaceWalk() || rdepth == 0 ) ) ? m->getSubsurfaceStrength() : 0.0;

		// metal frame
		metal_params* mp = m->getMetal();
		// mrt-194 (material.h): a metal's or the layers' base roughness here, as the maps give it
		//  (hit.h): roughness_map in place of `roughness`, widened by the bump the pixel averaged
		//  away (skin.h)
		double mAx = mp->ax, mAy = mp->ay;
		if( ( isMetal || layered ) && ( hit.mapRough >= 0.0 || hit.bumpVar > 0.0 ) )
			skin::mapped( mAx, mAy, hit.mapRough, hit.bumpVar );
		gmVector3 f0K[PathLanes::N];
		for( int k = 0; k < nA; k++ )
			f0K[k] = spec ? spectral::reflectance( toLinear( mp->f0 ), lam[k] ) : toLinear( mp->f0 );
		const gmVector3& f0 = f0K[0];
		gmVector3 tX, tY, woL;
		if( isMetal || layered ){
			tX = metalTangent( *mp, p, ns );
			tY = cross( ns, tX );
			woL = gmVector3( dot( wo, tX ), dot( wo, tY ), dot( wo, ns ) );
			if( woL[2] < 1e-4 ){ woL[2] = 1e-4; woL.normalize(); }
		}
		// the Phong highlight: by default a GGX lobe ks (1 - R) GGX(F0 0.04) over the
		//  diffuse, the diffuse coupled to it (Kelemen & Szirmay-Kalos 2001; mrt-97,
		//  microfacet.h); `shading phong` keeps the 2007 direct-light highlight (ks)
		//  mrt-194 (skin.h): `gen`: the highlight by the lobes' table: skin's two lobes and
		//  its fuzz, or one lobe whose roughness the maps give here (hit.h)
		const bool phongKind = !( isMetal || layered || onHair || cb || walkExit );
		const double ksAll = phongKind ? m->getSpecularStrength() * hit.mapSpec : 0.0;
		const bool gen = phongKind && m->hasLobes() && !settings.shadingPhong;
		const bool ggxSpec = ( ksAll > 0.0 || gen ) && !settings.shadingPhong;
		const double ks = ggxSpec ? 0.0 : ksAll;
		const double ksG = ggxSpec ? std::min( 1.0, ksAll ) : 0.0;
		const double sA = ggxSpec ? m->getSpecAlpha() : 0.0;
		const gmVector3 kS = gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) * ksG;
		double Eo = 0.0, cplN = 1.0, pS = 0.0;		// ks E(wo), 1 / (1 - ks Eavg), the lobe's pick
		skin::Lobes lobes;
		//  skin's fuzz (the sheen of principled.h on top): its strength, alpha and colour, its
		//  albedo at wo, what it leaves for the rest (1 - Es), and its pick within the lobe's
		double shW = 0.0, shA = 0.5, shEs = 0.0, shK = 1.0, pSh = 0.0;
		gmVector3 cSheenK[PathLanes::N];
		auto specE = [&]( double mu ) -> double { return gen ? lobes.E( mu ) : m->specAlbedo( mu ); };
		if( ggxSpec ){
			frameAround( ns, tX, tY );
			woL = gmVector3( dot( wo, tX ), dot( wo, tY ), dot( wo, ns ) );
			if( woL[2] < 1e-4 ){ woL[2] = 1e-4; woL.normalize(); }
			if( gen ){
				skin::lobesAt( m, hit.mapRough, hit.bumpVar, lobes );		// (skin_lamp.h: the lamp paths' too)
			}
			Eo = ksG * specE( woL[2] );
			cplN = 1.0 / ( 1.0 - ksG * ( gen ? lobes.Eavg() : m->getSpecEavg() ) );
			const double wS = mean3( kS ) * specE( woL[2] ), wD = aD * ( 1.0 - Eo );
			pS = wD <= 0.0 ? 1.0 : std::min( 0.85, std::max( 0.15, wS / ( wS + wD ) ) );
			const layer_params* L = m->getLayers();
			if( gen && m->isSkin() && L->sheen > 0.0 ){
				shW = L->sheen;  shA = L->sheenAlpha;
				double top = 0.0;
				for( int k = 0; k < nA; k++ ){
					// the fuzz's colour: white to the skin colour's hue (Burley 2012, as principled.h)
					const gmVector3& al = albedoK[k];
					const double lum = 0.3 * al[0] + 0.6 * al[1] + 0.1 * al[2];
					const gmVector3 tint = lum > 0.0 ? al / lum : gmVector3( 1, 1, 1 );
					cSheenK[k] = gmVector3( 1, 1, 1 ) * ( 1.0 - L->sheenTint ) + tint * L->sheenTint;
					for( int c = 0; c < 3; c++ ) cSheenK[k][c] = std::max( 0.0, cSheenK[k][c] );
					top = std::max( top, max3( cSheenK[k] ) );
				}
				shEs = shW * std::min( 1.0, top ) * L->sheenAlbedo( woL[2] );
				shK = 1.0 - shEs;
				const double wF = shEs, wSk = shK * wS, wDk = shK * wD;
				pS = wDk <= 0.0 ? 1.0 : std::min( 0.85, std::max( 0.15, ( wSk + wF ) / ( wSk + wF + wDk ) ) );
				pSh = wF > 0.0 ? std::min( 0.9, std::max( 0.1, wF / ( wF + wSk ) ) ) : 0.0;
			}
		}
		// the diffuse's share toward wi: (1 - ks E(wo)) (1 - ks E(wi)) / (1 - ks Eavg)
		auto coupling = [&]( const gmVector3& wi ) -> double {
			return ( 1.0 - Eo ) * ( 1.0 - ksG * specE( dot( ns, wi ) ) ) * cplN; };
		const gmVector3 F04( 0.04, 0.04, 0.04 );
		auto evalFl = [&]( const gmVector3& wi, double diffuseShare, int k ) -> gmVector3 {
			const double c = dot( ns, wi );
			if( c <= 0.0 ) return gmVector3();
			gmVector3 f = kflK[k] * ( diffuseShare * c / M_PI );
			if( ggxSpec ) f = f * coupling( wi );
			return relief ? f * terminator( wi ) : f;
		};
		auto toLocal = [&]( const gmVector3& v ){
			return gmVector3( dot( v, tX ), dot( v, tY ), dot( v, ns ) ); };
		// thin film (thin_film.h): over the bare metal, or the layers' top interface
		//  (per lane: a bare metal's index comes from its f0)
		std::optional<thinfilm::Film> filmK[PathLanes::N];
		std::optional<thinfilm::Film>& film = filmK[0];
		if( ( isMetal || layered ) && m->hasThinFilm() )
			for( int k = 0; k < nA; k++ ){
				const layer_params* lp = m->getLayers();
				gmVector3 n3( 1.5, 1.5, 1.5 ), k3( 0, 0, 0 );		// the clearcoat's index
				if( !( layered && lp->coat > 0.0 ) ){
					if( isMetal ) thinfilm::metalIndex( f0K[k], n3, k3 );
					else n3 = gmVector3( lp->ior, lp->ior, lp->ior );	// the plastic
				}
				filmK[k] = filmAt( s, m, p, time, 1.0, n3, k3 );
			}
		std::optional<principled::Layered> lay;
		if( layered && settings.layersWeighted )
			lay.emplace( *m->getLayers(), isMetal, f0, mAx, mAy, albedo, woL, film ? &*film : nullptr );
		// traced layers (default, mrt-97): the coat and the plastic's skin are
		//  dielectric interfaces the light refracts through (layered_walk.h)
		std::optional<mrt::lw::Coated<double, LwFilm>> tlay;
		LwFilm lwFilm{ film ? &*film : nullptr };
		if( layered && !settings.layersWeighted ){
			tlay.emplace();
			makeCoated( *tlay, *m->getLayers(), isMetal, albedo, f0, mAx, mAy, woL, film ? &lwFilm : nullptr );
		}

		// hair (hair_bsdf.h): x along the strand, z = wo across it, h = where
		//  across the fibre's width the ray struck (the tube's normal on y)
		std::optional<hairbsdf::BSDF> hb;
		gmVector3 hX, hY, hZ, hwo;
		if( onHair ){
			hX = hit.getTangent();
			if( hX.length() <= 0.0 ) hX = cross( n, wo );
			hX.normalize();
			hZ = wo - hX * dot( wo, hX );
			if( hZ.length() < 1e-9 ){ gmVector3 a, b;  frameAround( hX, a, b );  hZ = a; }
			hZ.normalize();
			hY = cross( hZ, hX );
			gmVector3 nPerp = n - hX * dot( n, hX );
			const double hval = nPerp.length() > 0.0 ? dot( nPerp, hY ) / nPerp.length() : 0.0;
			// a `curves` file's colour at this point of the strand replaces hair_color (hair.h)
			gmVector3 strandColor;
			if( static_cast<hairSurface*>( s )->colorAt( hit, strandColor ) ){
				hair_params hp = *m->getHair();
				hp.color = strandColor;
				hp.hasColor = true;
				hb.emplace( hval, hp );
			}
			else
				hb.emplace( hval, *m->getHair() );
			hwo = gmVector3( dot( wo, hX ), dot( wo, hY ), dot( wo, hZ ) );
		}
		auto toHair = [&]( const gmVector3& v ){
			return gmVector3( dot( v, hX ), dot( v, hY ), dot( v, hZ ) ); };

		auto evalF0 = [&]( const gmVector3& wi, double diffuseShare, int k ) -> gmVector3 {
			if( hb )
				return hb->evalCos( hwo, toHair( wi ) );
			if( cb )
				return albedoK[k] * cb->lobeCos( dot( ns, wi ) );
			if( tlay )
				return fromLw( tlay->evalCos( toLw( toLocal( wi ) ) ) );
			if( lay )
				return lay->evalCos( toLocal( wi ) );
			if( isMetal && filmK[k] ){
				double cosH;
				const double g = ggx::evalCosNoF( woL, toLocal( wi ), mAx, mAy, cosH );
				return g > 0.0 ? filmK[k]->R( cosH ) * g : gmVector3();
			}
			if( isMetal )
				return ggx::evalCos( f0K[k], woL, toLocal( wi ), mAx, mAy );
			double c = dot( ns, wi );
			if( gen ){
				// skin.h: fuzz + (1 - Es) (the lobes + what goes under)
				if( !( c > 0.0 ) ) return gmVector3();
				const gmVector3 wiL = toLocal( wi );
				gmVector3 f = kdK[k] * ( diffuseShare * c / M_PI * coupling( wi ) ) + mul( kS, lobes.evalCos( woL, wiL ) );
				if( shW > 0.0 ) f = f * shK + cSheenK[k] * ( shW * principled::sheenCos( woL, wiL, shA ) );
				return f;
			}
			if( ggxSpec )
				return c > 0.0 ? kdK[k] * ( diffuseShare * c / M_PI * coupling( wi ) )
					+ mul( kS, ggx::evalCos( F04, woL, toLocal( wi ), sA, sA ) ) : gmVector3();
			return c > 0.0 ? kdK[k] * ( diffuseShare * c / M_PI ) : gmVector3();
		};
		auto evalF = [&]( const gmVector3& wi, double diffuseShare, int k ) -> gmVector3 {
			const gmVector3 f = evalF0( wi, diffuseShare, k );
			return relief && !cb ? f * terminator( wi ) : f;		// (cloth.h: light from the far side is the sheet's too)
		};
		auto pdfB = [&]( const gmVector3& wi ) -> double {
			if( hb )
				return hb->pdf( hwo, toHair( wi ) );
			if( cb )
				return cb->lobeCos( dot( ns, wi ) );		// the side's pick x cos / pi
			if( tlay )
				return tlay->pdf( toLw( toLocal( wi ) ) );
			if( lay )
				return lay->pdf( toLocal( wi ) );
			if( isMetal )
				return ggx::pdfVNDF( woL, toLocal( wi ), mAx, mAy );
			double c = dot( ns, wi );
			if( gen ){
				if( !( c > 0.0 ) ) return 0.0;
				const double pl = lobes.pdf( woL, toLocal( wi ) );
				return ( 1.0 - pMirror ) * ( ( 1.0 - pS ) * c / M_PI + pS * ( pSh * c / M_PI + ( 1.0 - pSh ) * pl ) );
			}
			if( ggxSpec )
				return c > 0.0 ? ( 1.0 - pMirror ) * ( ( 1.0 - pS ) * c / M_PI
					+ pS * ggx::pdfVNDF( woL, toLocal( wi ), sA, sA ) ) : 0.0;
			return c > 0.0 ? ( 1.0 - pMirror ) * c / M_PI : 0.0;
		};
		// the 2007 Phong highlight (`shading phong`; not for metals), as Whitted draws it
		const int phongN = m->getPhongExponent();
		auto highlight = [&]( const gmVector3& wi ) -> double {
			if( ks <= 0.0 ) return 0.0;
			if( relief && terminator( wi ) <= 0.0 ) return 0.0;
			double c = dot( ns, wi );
			if( c <= 0.0 ) return 0.0;
			gmVector3 r = ns * ( 2.0 * c ) - wi;
			return ks * pow( std::max( 0.0, dot( wo, r ) ), phongN );
		};

		// mrt-118 path guiding: a guided vertex aims its non-mirror bounce by the SD-tree's
		//  leaf at p with probability ALPHA, else by the BSDF as below, so its bounce pdf
		//  is the mixture pdfMix (the light samples' MIS takes it too: pdfL). Only where the
		//  BSDF has an exact f and pdf and one bounce rule: not hair, the traced layers
		//  (a stochastic pdf), a dye (its re-emission), the subsurface lobe, an invalid
		//  weighted stack, or the photon map's vertex (its drop rule depends on the lobe)
		const bool caustVertex = caustics && !causticLooked && !walkExit && !isMetal && !layered && aD > 0.0;
		int gLeaf = -1;
		const guiding::SDTree* gTree = gSamp;
		bool aimHere = false;		// mrt-179: gTree is the lamp paths' (below)
		auto gFit = [&](){ return !hb && !cb && !tlay && !fl && !gen && sss <= 0.0 && !( lay && !lay->valid() ) && !caustVertex; };
		if( gSamp && gFit() ){
			gLeaf = gSamp->leafAt( p );
			if( !gSamp->usable( gLeaf ) ) gLeaf = -1;
		}
		bool guided = gLeaf >= 0;
		auto pdfMix = [&]( const gmVector3& wi ) -> double {
			return ( 1.0 - guiding::ALPHA ) * pdfB( wi )
				+ guiding::ALPHA * ( 1.0 - pMirror ) * gTree->pdf( gLeaf, wi );
		};
		const bool last = endsAt( depth );
		auto pdfL = [&]( const gmVector3& wi ) -> double { return last ? 0.0 : guided ? pdfMix( wi ) : pdfB( wi ); };

		// mrt-184, `gloss_light_samples`: a rough mirror (`gloss`) gets light samples too, or a lamp
		//  in the tail of its lobe is found by rare bounces at full strength: bright dots. The
		//  mirror's share is weighted apart from the body's; they use the same samples and shadow
		//  rays. Its bounce has the density pMirror p, p the visible normals' (Heitz 2018), and
		//  brings R G2/G1 / pMirror; its f cos is R p G2/G1. With pl a sample's density, nL of them,
		//    the bounce: pMirror p / ( nL pl + pMirror p )    the samples: nL pl / ( the same )
		//  so no hit is over f cos Le / ( nL pl ), about the light itself. Not at the smallest
		//  alpha (glossAlpha's floor), a mirror to the eye: there p is far over any pl. Not where no
		//  bounce follows: the samples would bring light that the bounces never do. Not where the
		//  bumped normal faces away from the eye: the bounce there has another density
		const double mirrorA = pMirror > 0.0 && settings.glossLightSamples && !settings.glossCone && !last && m->getGloss() > 0.0 && dot( wo, ns ) > 0.0
			? ggx::glossAlpha( m->getGloss() ) : 0.0;
		const bool roughMirror = mirrorA > 1e-3;
		// f cos / R toward wi; pm: the bounce's density
		auto mirrorF = [&]( const gmVector3& wi, double& pm ) -> double {
			pm = 0.0;
			if( !roughMirror || dot( wi, ns ) <= 0.0 ) return 0.0;
			const ggx::RoughFrame fr( ns );
			gmVector3 woM = fr.toLocal( wo );
			woM[2] = std::max( woM[2], 1e-6 );
			woM.normalize();
			const double p1 = ggx::pdfVNDF( woM, fr.toLocal( wi ), mirrorA, mirrorA );
			const double f1 = p1 * ggx::roughWeight( d, wi, ns, mirrorA, false );
			pm = pMirror * p1;
			return relief ? f1 * terminator( wi ) : f1;
		};

		// mrt-160: can a lamp path come here, by way of the same surfaces? lampG: the true
		//  normal on the camera's side; lampQ: LampTrack::q if it goes on as matt
		//  (mrt-169: a metal or traced layers only where seen directly, lampGloss below; not `layers weighted`)
		const bool lampBall = lt.seen() && !lt.first;		// mrt-170: seen in one glass ball: its join has it, not mrt-174's
		// mrt-193: seen through glass, any number of surfaces: the lamp paths' hits near here are merged (below)
		//  (or by a sharp mirror share, eyeMirror: the table's key of the mesh join knows none)
		const bool lampMerged = merges.on && eyeLen > 0 && ( !eyeMirror || merges.mirror ) && !lampBall && !walkExit;
		const bool lampFar = lampMerged || ( meshJoin.on && eyeLen > 0 && !eyeMirror && eyeLen <= meshJoin.maxLen && !lampBall && !walkExit && meshJoinable( s ) );		// mrt-174: seen through glass
		if( eyeLen >= 0 ){ behind = eyeLen > 0 && !eyeMirror;  behindM = eyeLen > 0 && eyeMirror; }
		const int eyeWas = walkExit ? -1 : eyeLen;		// (the mirror share below goes on from it)
		mirrorSince = false;
		eyeLen = -1;
		const bool lampSeen = lt.seen() || lampFar;
		const bool lampSmooth = ( lampSeen || lt.q > 0.0 ) && ( lampSeen || !( isMetal || layered ) ) && !lay && !onHair && !walkExit && !relief && !m->cameraOnly();		// (mrt-194: material.h, the camera's paths alone)
		gmVector3 lampG;
		bool lampOk = lampSmooth && lampFace( s, hit, n, lampG );
		if( lampOk ){
			if( !ngFront ) lampG = -lampG;
			lampOk = dot( lampG, wo ) > 0.0;
		}
		double lampQ = 0.0;
		if( lampOk && !isMetal && !layered && !gen && aD > 0.0 && m->getSpecularStrength() <= 0.0 && !m->hasSubsurface() ){		// (mrt-194: skin is never matt, lamp_paths.cc `lobed`)
			lampQ = lampFar ? 1.0 : lampSeen ? lampSeenAt( p, lampG ) : lt.q;
		}
		// mrt-169: or seen directly and glossy or waxy (the highlight's lobe; a random walk's share
		//  of the diffuse): a lamp path joins here too, with the whole f (Scene::lampPath). The
		//  weight takes the bounce's density toward wi (lamp::glossySeen, after the bounce), its
		//  lobe pick from the material's own colour: lampPc, lampPS. Not the profile's subsurface,
		//  whose bounce carries the whole albedo while its light samples carry 1 - sss. A metal or
		//  layered surface (no thin film): its own f and the bounce's whole pdf (Scene::lampLayered),
		//  lampPS 1 with lampBsdf
		//  mrt-194 (skin_lamp.h): skin's lobes and fuzz: the same with the two lobes' density (lampLobe) and
		//  the picks of skin::lampPicks; lampPW: the pick of all that is not the diffuse or the walk
		//  (the plain highlight: lampPS itself)
		bool lampGloss = false, lampBsdf = false;
		double lampPc = 0.0, lampPS = 0.0, lampPW = 0.0;
		auto lampLobe = [&]( const gmVector3& wi ) -> double {
			return gen ? lobes.pdf( woL, toLocal( wi ) ) : ggx::pdfVNDF( woL, toLocal( wi ), sA, sA ); };
		auto lampPick = [&]( double& all ) -> double {
			if( gen ){
				const skin::Picks pk = skin::lampPicks( m, lobes, R, toLinear( m->getColor() ), woL[2] );
				all = pk.all;
				return pk.lobe;
			}
			return all = mrt::lamp::specPick( mean3( kS ) * m->specAlbedo( woL[2] ),
				mean3( mul( toLinear( m->getColor() ), gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) ) ) * ( 1.0 - Eo ) );
		};
		if( lampOk && lampSeen && ( isMetal || layered ) && !m->hasThinFilm() ){
			lampPc = lampFar ? 1.0 : lampSeenAt( p, lampG );
			lampGloss = lampBsdf = lampPc > 0.0;
			lampPS = 1.0;
		}
		else if( lampOk && lampSeen && !( lampQ > 0.0 ) && aD > 0.0 && !fl && ( !m->hasSubsurface() || m->subsurfaceWalk() ) ){
			lampPc = lampFar ? 1.0 : lampSeenAt( p, lampG );
			lampGloss = lampPc > 0.0;
			if( lampGloss && ggxSpec ) lampPS = lampPick( lampPW );
		}

		else if( lamp.gloss && lampOk && lt.q > 0.0 && !( lampQ > 0.0 ) && aD > 0.0 && !fl && ( !m->hasSubsurface() || m->subsurfaceWalk() ) ){
			lampGloss = true;		// mrt-176: further along, a lamp path goes on from it; the weight stays the first vertex's
			lampPc = lt.q;
		}

		if( lampFar ){
			far.on = true;  far.asked = false;  far.mirror = eyeMirror;
			far.D = p;  far.s = s;  far.key = eyeKey;  far.len = depth;
		}
		// mrt-193 (merge.h): every lamp path's hit within rad of here stands for a lamp path that came
		//  here: its light toward the camera, weighed as a joined one's with 1 / (pi rad^2) in the place
		//  of the pixel's density. That number is all the camera's other makers of the path need
		//  (farSeen), so no lookup is made for them. The hit must lie on this surface, lit from the
		//  side seen, and the whole path be one the camera's bounces could make (vertices)
		if( lampMerged ){
			const double at[3] = { p[0], p[1], p[2] };
			const double rad = mrt::merge::radius( merges.coef, eyeDist + tHit, merges.fromEye( at ) );
			far.asked = true;
			far.seen = rad > 0.0 ? 1.0 / ( M_PI * rad * rad ) : 0.0;
			if( far.seen > 0.0 && lampOk && ( lampQ > 0.0 || lampGloss ) ){
				const double norm = far.seen / merges.paths;
				uint64_t took = 0;
				lookRad = rad;
				merges.each( at, rad, [&]( const merge::Hit& h ){
					if( h.s != s || h.v + depth >= maxVertices ) return;
					const gmVector3 wi( h.wi[0], h.wi[1], h.wi[2] );
					const double ci = dot( ns, wi );
					if( !( ci > 0.0 && dot( wi, lampG ) > 0.0 ) ) return;
					const double dens = lampQ > 0.0 ? 1.0
						: mrt::lamp::glossySeen( 1.0, lampPS, ci, lampBsdf ? pdfB( wi ) : lampPS > 0.0 ? lampLobe( wi ) : 0.0 );
					if( !( dens > 0.0 ) ) return;
					const double r = lamp.paths() * h.kF / ( far.seen * dens );
					if( !( r > 0.0 ) ) return;
					const double w = mrt::lamp::share( r, lamp.everywhere ? 1.0 + (double)h.sX : 1.0 );		// (lampPath: part)
					const gmVector3 P( h.power[0], h.power[1], h.power[2] );
					took++;
					const double all = mean3( mul( bet[0], mul( evalF( wi, 1.0 - sss, 0 ), P ) ) ) * norm;
					if( h.glass ) merge::Store::add( far.mirror ? merges.byMergeM : merges.byMerge, all );
					merges.tag( pixSamp.pixel, far.mirror ? ( h.glass ? merge::TAG_MIRROR_MERGED : merge::TAG_MIRROR_MERGED_MORE )
						: h.glass ? merge::TAG_MERGED : merge::TAG_MERGED_MORE, all * w );
					addLanes( [&]( int k ){ return mul( bet[k], mul( evalF( wi, 1.0 - sss, k ), P ) ) * ( w * norm ); }, rdepth );
				} );
				merges.asked.fetch_add( 1, std::memory_order_relaxed );
				if( eyeDist + tHit > mrt::merge::LONGEST * merges.fromEye( at ) ) merges.limited.fetch_add( 1, std::memory_order_relaxed );
				merges.taken.fetch_add( took, std::memory_order_relaxed );
			}
		}
		// mrt-193, the same where a walk came out whose way in was looked at through glass alone (walkLook, at the
		//  walk below). Eye, glass, wax, the walk, here, glass, lamp was the bounce's alone, at weight 1: no lamp
		//  path's own walk (mrt-173) is joined to the eye through glass. The hits that ARRIVE within the first
		//  surface's radius of here stand for lamp paths that came here: f is the light samples' here (evalF: the
		//  white matt boundary), the camera's throughput holds the walk, and the weight is a matt surface's (dens 1)
		//  with the same 1 / (pi rad^2), far.seen. As at any look, the lamp straight onto this point is no hit
		//  (lamp_paths.cc `straight`): that light stays the light samples' and the bounce's (lampHere and lt.deep,
		//  below). A hit must leave the camera's path its two bounces, the walk and the one here (merge::Hit::more)
		if( walkLook && bounces < maxBounces ){
			const double at[3] = { p[0], p[1], p[2] };
			const double norm = far.seen / merges.paths;
			uint64_t took = 0;
			merges.each( at, lookRad, [&]( const merge::Hit& h ){
				if( h.s != s || !h.more || h.v + depth >= maxVertices ) return;
				const gmVector3 wi( h.wi[0], h.wi[1], h.wi[2] );
				if( !( dot( ns, wi ) > 0.0 && dot( wi, walkG ) > 0.0 ) ) return;
				const double r = lamp.paths() * h.kF / far.seen;
				if( !( r > 0.0 ) ) return;
				const double w = mrt::lamp::share( r, lamp.everywhere ? 1.0 + (double)h.sX : 1.0 );		// (lampPath: part)
				const gmVector3 P( h.power[0], h.power[1], h.power[2] );
				took++;
				if( h.glass ) merge::Store::add( merges.byMergeX, mean3( mul( bet[0], mul( evalF( wi, 1.0 - sss, 0 ), P ) ) ) * norm );
				addLanes( [&]( int k ){ return mul( bet[k], mul( evalF( wi, 1.0 - sss, k ), P ) ) * ( w * norm ); }, rdepth );
			} );
			merges.asked.fetch_add( 1, std::memory_order_relaxed );
			merges.taken.fetch_add( took, std::memory_order_relaxed );
		}

		// mrt-179, lamp aim (lamp_paths.h): light that no lamp path shares is the bounce's alone, and a
		//  small lamp behind glass is a direction in thousands: its rare hits were bright dots. So the
		//  bounce here goes by where the lamp paths' light comes from (its density in pdfMix)
		if( aimTree && gLeaf < 0 && !last && gFit()
				&& !( ( walkExit ? walkQ > 0.0 : lampQ > 0.0 || lampGloss ) && ( !far.on || farSeen() > 0.0 ) ) ){
			gLeaf = aimTree->leafAt( p );
			if( !aimTree->usable( gLeaf ) ) gLeaf = -1;
			else{ gTree = aimTree;  aimHere = guided = true; }
		}

		// mrt-180: and is this the last surface before a lamp for one, so that the light samples here
		//  share with it? lampHere: its q (0: no); where the camera sees it first, no (lamp_paths.h)
		double lampHere = 0.0, lampHerePS = 0.0;
		gmVector3 lampHereG;
		if( lamp.everywhere && walkExit && !walkLook ){ lampHere = walkQ;  lampHereG = walkG; }		// (walkLook: as where lampSeen)
		else if( lamp.everywhere && !lampSeen && ( lampQ > 0.0 || lampGloss ) ){
			lampHere = lampQ > 0.0 ? lampQ : lampPc;
			lampHereG = lampG;
			double unused;
			if( lampGloss && ggxSpec ) lampHerePS = lampPick( unused );		// as lampPS, and lamp_paths.cc's glossyF
		}
		// the bounce's density toward wi over cos / pi there, one function of the path for all makers
		auto lampDens = [&]( const gmVector3& wi ) -> double {
			return lampHerePS > 0.0 ? mrt::lamp::glossySeen( 1.0, lampHerePS, dot( ns, wi ), lampLobe( wi ) ) : 1.0; };
		// the weight of a light sample toward y (normal ny, density pl, dist away along wi) on a lamp of
		//  density pA, nothing but thin sheets between; w: its weight where no lamp path brings it
		bool lampShare = false;		// (it does)
		auto lampSampled = [&]( const gmVector3& wi, const gmVector3& y, const gmVector3& ny, double dist, double pl, double pA, double w ) -> double {
			lampShare = false;
			const double ci = dot( ns, wi ), cosL = -dot( ny, wi );
			if( !( pA > 0.0 && ci > 0.0 && cosL > 0.0 && dot( wi, lampHereG ) > 0.0 ) ) return w;
			ray_t sr;
			sr.set_origin( p );
			sr.set_dir( wi );
			if( thinShells && occluded( sr, gmEPSILON, dist * ( 1.0 - 1e-4 ) - gmEPSILON, time ) ) return w;		// lamp paths end at a sheet
			double tl;		// and at a `geometry off` light, as a bounce does
			for( Light* l : lightsInScene )
				if( !l->isTraced() && l->hitBy( p, wi, tl ) && tl < dist && l->emitsToward( p ) ) return w;
			if( far.on && !( farSeen() > 0.0 ) ) return w;
			lampShare = true;
			const double sR = mrt::lamp::sampledRatio( pl, ci, lampDens( wi ) );
			return sR / ( 1.0 + sR + lamp.weight( toD( y ), toD( -wi ), cosL, pA, ( far.on ? lampHere * farSeen() : lampHere ) * lamp.tilt( ci, dot( wi, lampHereG ) ) ) );
		};

		// mrt-102: each lane's direct light; the light samples, shadow rays and MIS weights
		//  are shared (no pdf here depends on the wavelength), only f and the lights'
		//  colours differ
		gmVector3 directK[PathLanes::N];
		ray_t shadowRay;
		shadowRay.set_origin( p );
		int li = -1;
		for( Light* light : lightsInScene ){
			li++;
			gmVector3 C[PathLanes::N], Cs[PathLanes::N];
			for( int k = 0; k < nA; k++ ) C[k] = lightAt( light, lam[k], lam[k] );
			double sp = 1.0;
			// a spot: a point light's from its centre; an area light's from each point
			//  on it (spotToward below), as its photons leave (t-f04f26)
			const bool areaSpot = light->getIsSpot() && light->isArea();
			if( light->getIsSpot() && !areaSpot ){
				sp = light->spot( p );
				if( sp <= 0.0 ) continue;
				for( int k = 0; k < nA; k++ ) C[k] = C[k] * sp;
			}
			// the dye's share: this light at lamS (spectral.h)
			if( fl )
				for( int k = 0; k < nA; k++ ) Cs[k] = lightAt( light, lamSK[k], lam[k] ) * ( sp * srcK[k] );
			if( light->isTraced() && !settings.lightSampling )
				continue;		// brute force: found by the bounces only
			gmVector3 f[PathLanes::N], ffl[PathLanes::N];
			// f and the dye's ffl toward wi for each lane; false: nothing reflected in any
			auto evalLanes = [&]( const gmVector3& wi, double h ){
				bool some = false;
				for( int k = 0; k < nA; k++ ){
					f[k] = evalF( wi, 1.0 - sss, k );
					ffl[k] = fl ? evalFl( wi, 1.0 - sss, k ) : gmVector3();
					if( !( f[k][0] + f[k][1] + f[k][2] + h <= 0.0 && !any( ffl[k] ) ) ) some = true;
				}
				return some;
			};
			if( !light->isArea() ){
				gmVector3 wi = light->getIdentity() == DIR_LIGHT ? light->getVector() : light->getVector() - p;
				const double lightDist = light->getIdentity() == DIR_LIGHT ? inf : wi.length();
				if( wi.length() <= gmEPSILON ) continue;
				wi.normalize();
				double h = highlight( wi );
				if( !evalLanes( wi, h ) ) continue;
				shadowRay.set_dir( wi );
				gmVector3 tr( 1, 1, 1 );		// through thin-walled sheets
				if( !shadowThrough( shadowRay, gmEPSILON, lightDist - gmEPSILON, time, tr ) ) continue;	// to the lamp, not past it
				// through the fog and volumes to the light (or the fog's side)
				const double mt = mediaOn ? mediaTr( p, wi, lightDist ) : 1.0;
				for( int k = 0; k < nA; k++ ){
					const gmVector3 Ct = thinShells ? mul( C[k], tr ) : C[k];
					if( fl ){
						const gmVector3 Cst = thinShells ? mul( Cs[k], tr ) : Cs[k];
						directK[k] += ( mul( f[k], Ct ) * M_PI + Ct * h + mul( ffl[k], Cst ) * M_PI ) * mt;
					}
					else if( mediaOn )
						directK[k] += ( mul( f[k], Ct ) * M_PI + Ct * h ) * mt;
					else
						directK[k] += mul( f[k], Ct ) * M_PI + Ct * h;
				}
				continue;
			}
			// area light: nL points (lampSamples), MIS with the bounce
			const int nL = lampSamples( light, bounces == 0, roughMirror );		// (x1: prevX1)
			const double sa = M_PI / light->solidAngle( p );
			const double lampPA = lampHere > 0.0 && !last ? lampDensity( light ) : 0.0;		// (the last vertex: no bounce, no lamp path)
			gmVector3 sum[PathLanes::N];
			for( int j = 0; j < nL; j++ ){
				double u, v;
				if( rdepth == 0 && pixSamp.stratify )
					stratified2D( DIM_LIGHT + li, j, nL, u, v );
				else if( pixSamp.stratify )
					stratified2D( PDIM_BASE + depth * PDIM_PER_DEPTH + PSLOT_LIGHT + li, j, nL, u, v );
				else
					sample2D( depth, PSLOT_LIGHT + li, u, v );
				if( !light->emitsToward( p ) ) break;	// p is behind the rectangle
				const gmVector3 y = light->pointAt( p, u, v );
				gmVector3 wi = y - p;
				double dist = wi.length();
				if( dist <= gmEPSILON ) continue;
				wi = wi / dist;
				const double spk = areaSpot ? light->spotToward( p - y ) : 1.0;
				if( spk <= 0.0 ) continue;
				double h = highlight( wi );
				double pm;
				const double fm = mirrorF( wi, pm );
				if( !evalLanes( wi, h ) && !( fm > 0.0 ) ) continue;
				double pl = light->pdfToward( p, wi, dist );
				if( pl <= 0.0 ) continue;
				shadowRay.set_dir( wi );
				gmVector3 tr( 1, 1, 1 );
				if( !shadowThrough( shadowRay, gmEPSILON, dist - gmEPSILON, time, tr ) ) continue;
				double w = nL * pl / ( nL * pl + pdfL( wi ) );
				if( lampPA > 0.0 ){
					// (where a lamp path shares, all three makers count one light sample here: nL is 1 past the
					//  first surface, or more at a rough mirror's body, whose mean the sum's / nL makes)
					w = lampSampled( wi, y, lampNormal( light, p, y ), dist, pl, lampPA, w );
					if( lampCheck.on && lampShare ) LampCheck::add( lampCheck.sample[0], mean3( mul( bet[0], mul( f[0], C[0] ) ) ) * sa / ( pl * nL ) );
				}
				// the Phong highlight falls off with a traced light (Light::colorScale)
				if( light->isTraced() && h > 0.0 ) h *= light->colorScale( p, wi, dist );
				const double mt = mediaOn ? mediaTr( p, wi, dist ) : 1.0;
				for( int k = 0; k < nA; k++ ){
					gmVector3 cl = mul( f[k], C[k] * sa ) * ( w / pl ) + C[k] * h;
					if( fl ) cl += mul( ffl[k], Cs[k] * sa ) * ( w / pl );
					if( fm > 0.0 ) cl += mul( R, C[k] * sa ) * ( fm * nL / ( nL * pl + pm ) );
					if( areaSpot ) cl = cl * spk;
					if( thinShells ) cl = mul( cl, tr );
					if( mediaOn )
						sum[k] += cl * mt;
					else
						sum[k] += cl;
				}
			}
			for( int k = 0; k < nA; k++ ) directK[k] += sum[k] / (double)nL;
		}
		// one point on the emissive surfaces
		if( !emitters.empty() ){
			double u0, u1, u2, unused;
			sample2D( depth, PSLOT_EMIT_A, u1, u2 );
			sample2D( depth, PSLOT_EMIT_B, u0, unused );
			gmVector3 y, ny;
			double pA;
			surface_t* onSurf = nullptr;
			gmVector3 E = sampleEmitter( p, u0, u1, u2, y, ny, pA, &onSurf );
			gmVector3 wi = y - p;
			double dist = wi.length();
			if( dist > gmEPSILON ){
				wi = wi / dist;
				double cosY = -dot( ny, wi );		// one-sided: p must be in front
				gmVector3 f[PathLanes::N];
				bool some = false;
				for( int k = 0; k < nA; k++ ){
					f[k] = evalF( wi, 1.0 - sss, k );
					if( fl ) f[k] += evalFl( wi, 1.0 - sss, k ) * flRatioK[k];	// RGB emission at lamS
					if( f[k][0] + f[k][1] + f[k][2] > 0.0 ) some = true;
				}
				double pm;
				const double fm = mirrorF( wi, pm );
				if( cosY > 1e-6 && ( some || fm > 0.0 ) ){
					shadowRay.set_dir( wi );
					gmVector3 tr( 1, 1, 1 );
					if( shadowThrough( shadowRay, gmEPSILON, dist * ( 1.0 - 1e-4 ) - gmEPSILON, time, tr ) ){
						double pe = pA * dist * dist / cosY;
						double w = pe / ( pe + pdfL( wi ) );
						if( lampHere > 0.0 && !last ){
							w = lampSampled( wi, y, ny, dist, pe, lampDensity( onSurf ), w );
							if( lampCheck.on && lampShare ) LampCheck::add( lampCheck.sample[0], mean3( mul( bet[0], mul( f[0], E ) ) ) / pe );
						}
						const double mt = mediaOn ? mediaTr( p, wi, dist ) : 1.0;
						for( int k = 0; k < nA; k++ ){
							gmVector3 ce = mul( f[k], E ) * ( w / pe * mt );
							if( fm > 0.0 ) ce += mul( R, E ) * ( fm / ( pe + pm ) * mt );
							directK[k] += thinShells ? mul( ce, tr ) : ce;
						}
					}
				}
			}
		}
		// one direction on the environment, MIS with the bounce. The Phong highlight
		//  takes it as a light of colour Le dw / pi (a light of colour C gives C h)
		if( env ){
			double u, v, pe;
			sample2D( depth, PSLOT_ENV, u, v );
			gmVector3 wi;
			const gmVector3 Le = env->sample( u, v, wi, pe );
			if( pe > 0.0 ){
				gmVector3 f[PathLanes::N];
				double h = highlight( wi );
				bool some = false;
				for( int k = 0; k < nA; k++ ){
					f[k] = evalF( wi, 1.0 - sss, k );
					if( fl ) f[k] += evalFl( wi, 1.0 - sss, k ) * flRatioK[k];	// the sky at lamS
					if( f[k][0] + f[k][1] + f[k][2] + h > 0.0 ) some = true;
				}
				double pm;
				const double fm = mirrorF( wi, pm );
				if( some || fm > 0.0 ){
					shadowRay.set_dir( wi );
					gmVector3 tr( 1, 1, 1 );
					if( shadowThrough( shadowRay, gmEPSILON, inf, time, tr ) ){
						double w = pe / ( pe + pdfL( wi ) );
						const double mt = mediaOn ? mediaTr( p, wi, inf ) : 1.0;
						for( int k = 0; k < nA; k++ ){
							gmVector3 c = mul( f[k], Le ) * ( w / pe ) + Le * ( h / ( M_PI * pe ) );
							if( fm > 0.0 ) c += mul( R, Le ) * ( fm / ( pe + pm ) );
							if( thinShells ) c = mul( c, tr );
							directK[k] += mediaOn ? c * mt : c;
						}
					}
				}
			}
		}
		if( sss > 0.0 && !m->subsurfaceWalk() )
			for( int k = 0; k < nA; k++ )
				directK[k] += calcSubsurface( s, m, ray, hit, albedoK[k], time ) * sss;
		addLanes( [&]( int k ){ return mul( bet[k], directK[k] ); }, rdepth );

		// mrt-167, `aim_at_glow`: one direction at the glowing gas, and all the glow along it, MIS with
		//  the bounce. (The profile's subsurface: its bounce carries the whole albedo, so this does)
		if( !glowGrids.empty() ){
			gmVector3 wi, f[PathLanes::N];
			if( glowAim( glowGrids, p, depth, wi ) ){
				const double share = sss > 0.0 && !m->subsurfaceWalk() ? 1.0 : 1.0 - sss;
				bool some = false;
				for( int k = 0; k < nA; k++ ){
					f[k] = evalF( wi, share, k );
					if( fl ) f[k] += evalFl( wi, share, k ) * flRatioK[k];	// the glow at lamS
					if( f[k][0] + f[k][1] + f[k][2] > 0.0 ) some = true;
				}
				if( some ){
					gmVector3 b;
					for( int k = 0; k < nA; k++ ) b += mul( bet[k], f[k] ) * ( nA > 1 ? cw[k] : 1.0 );
					aimGlow( p, wi, b, pdfL( wi ), rdepth, onHair );
				}
			}
		}

		// the caustic map, at the path's first diffuse vertex (not clamped: it is smooth)
		bool causticHere = false;
		if( caustics && !causticLooked && !walkExit && !isMetal && !layered && aD > 0.0 ){
			causticLooked = causticHere = true;
			const gmVector3 E = caustics->irradiance( p, ns );
			if( E[0] + E[1] + E[2] > 0.0 )
				addLanes( [&]( int k ){
					return mul( bet[k], mul( kdK[k], E ) ) * ( ( 1.0 - sss ) / M_PI * ( ggxSpec ? ( 1.0 - Eo ) * shK : 1.0 ) ); }, 0 );
		}

		// traced caustics: the chains through glass or a mirror to the lights
		const bool mneeHere = mneeOn && !walkExit && !isMetal && !layered && !onHair && !fl && aD > 0.0;
		if( mneeHere ){
			mneeFrom.p = p;  mneeFrom.ns = ns;  mneeFrom.rdepth = rdepth;
			// no bounce, or not enough vertices left for glass, glass, lamp; or the profile's
			//  subsurface, whose bounce carries the whole albedo and not 1 - sss of it
			mneeFrom.lampG = ( lampQ > 0.0 || lampGloss ) && bounces < maxBounces ? lampG : gmVector3();
			mneeFrom.lampMirror = lamp.everywhere && bounces + 1 < maxBounces;		// (a bounce ends at a mirror once they are used up)
			mneeFrom.shared = far.on ? &farShared : nullptr;
			mneeFrom.all = bounces >= maxBounces || depth + 3 >= maxVertices || ( sss > 0.0 && !m->subsurfaceWalk() );
			const gmVector3 E = mneeDirect( mneeFrom, depth, lambda, time,
				[&]( const gmVector3& wi ){ return evalF( wi, 1.0 - sss, 0 ); } );
			if( E[0] + E[1] + E[2] > 0.0 )
				addRadiance( L, mul( beta, E ), rdepth, clampMax );
		}

		pixSamp.primary = false;	// from here on, not the camera ray's first hit

		////////// the bounce //////////
		if( bounces >= maxBounces || lastVertex( depth ) )
			break;
		double u, v, c, c2;
		sample2D( depth, PSLOT_BSDF, u, v );
		sample2D( depth, PSLOT_CHOICE, c, c2 );
		gmVector3 wi;
		bool gBounce = false;		// mrt-118: a guided vertex's non-mirror bounce
		if( guided && c >= pMirror ){
			// the mirror keeps its pick (c < pMirror, below); the rest of the time a
			//  direction from the guide (ALPHA) or from the BSDF's non-mirror lobes as the
			//  branches below sample them, weighed by the whole f cos over the mixture's
			//  pdf (one-sample MIS, balance heuristic; pdfMix carries the 1 - pMirror)
			auto aimedAt = [&]( double u, double v, double cc, gmVector3& wi, double& pdf ) -> bool {
							if( cc < guiding::ALPHA ){
					double pg;
					wi = gTree->sample( gLeaf, u, v, pg );
				}
				else{
					cc = ( cc - guiding::ALPHA ) / ( 1.0 - guiding::ALPHA );
					if( lay ){
						gmVector3 wiL;
						if( !lay->sample( u, v, cc, wiL ) ) return false;
						wi = tX * wiL[0] + tY * wiL[1] + ns * wiL[2];
					}
					else if( isMetal || ( ggxSpec && cc < pS ) ){
						const double ax = isMetal ? mAx : sA, ay = isMetal ? mAy : sA;
						const gmVector3 wm = ggx::sampleVNDF( woL, ax, ay, u, v );
						const gmVector3 wiL = wm * ( 2.0 * dot( woL, wm ) ) - woL;
						wi = tX * wiL[0] + tY * wiL[1] + ns * wiL[2];
					}
					else{
						double x, y;
						concentricDisc( u, v, x, y );
						const double z = sqrt( std::max( 0.0, 1.0 - x * x - y * y ) );
						gmVector3 a, b;
						frameAround( ns, a, b );
						wi = a * x + b * y + ns * z;
					}
				}
				if( dot( wi, ns ) <= 0.0 ) return false;		// below the surface: nothing reflected
				pdf = pdfMix( wi );
				if( !( pdf > 0.0 ) ) return false;
				return true;
			};
			double pdf;
			if( aimHere && bounces > 0 ){
				// a later one ends by the surface's colour, not by the path's throughput: roulette on
				//  that would bring a weak path back to full strength
				const double on = std::min( 0.95, std::max( 0.05, aD + pS ) );
				if( c2 >= on ) break;
				scaleAll( 1.0 / on );
			}
			const int rays = aimHere && pMirror <= 0.0 && !fanned && !gRec ? AIM_RAYS : 1;
			if( rays > 1 ){
				// the others wait: from the same place, by random numbers of their own
				const uint64_t own = pixSamp.branch;
				for( int i = 1; i < rays; i++ ){
					Fan::Ray& f = fan.ray[fan.left];
					double ui, vi;
					f.name = pixSamp.branch = mrt::split::name( own, depth + 1024 * i );
					sample2D( depth, PSLOT_BSDF, ui, vi );
					if( !aimedAt( ui, vi, ( i + c ) / rays, f.wi, f.pdf ) ) continue;
					for( int k = 0; k < nA; k++ ) f.bet[k] = mul( bet[k], evalF( f.wi, 1.0, k ) ) / ( f.pdf * rays );
					fan.left++;
				}
				pixSamp.branch = own;
				fan.at = branchNow( depth );
				fan.at.pPrev = p;
				fan.at.tShell = 0.0;
				fan.at.eyeLen = -1;
				fan.at.ray.set_origin( p );
				fan.at.ray.diff = outDiff;
				fan.bounces = bounces + 1;
				fan.mnee = mneeHere;
				fanned = true;
			}
			if( !aimedAt( u, v, rays > 1 ? c / rays : ( c - pMirror ) / ( 1.0 - pMirror ), wi, pdf ) ) break;
			for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], evalF( wi, 1.0, k ) ) / ( pdf * rays );
			pdfPrev = pdf;
			specular = false;
			causticCovered = false;
			bounces++;
			gBounce = true;
		}
		else if( hb ){
			// a lobe (R, TT, TRT or the rest) picked by c, then its cone and azimuth
			gmVector3 wiL;
			if( !hb->sample( hwo, c, u, v, wiL ) ) break;
			const double pdf = hb->pdf( hwo, wiL );
			if( !( pdf > 0.0 ) ) break;
			const gmVector3 fh = hb->evalCos( hwo, wiL );		// lambda-free (RGB)
			for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], fh ) / pdf;
			wi = hX * wiL[0] + hY * wiL[1] + hZ * wiL[2];
			pdfPrev = pdf;
			specular = false;
			causticCovered = false;
			bounces++;
		}
		else if( cb ){
			// cloth.h: the side by F, then cosine-weighted about that side's normal:
			//  f cos / pdf = the colour (pbrt-v4 DiffuseTransmissionBxDF::Sample_f)
			double x, y;
			concentricDisc( u, v, x, y );
			const double z = sqrt( std::max( 0.0, 1.0 - x * x - y * y ) );
			gmVector3 a, b;
			frameAround( ns, a, b );
			wi = a * x + b * y + ns * ( c < cb->through ? -z : z );
			const double pdf = cb->lobeCos( dot( ns, wi ) );
			if( !( pdf > 0.0 ) ) break;
			for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], albedoK[k] );
			pdfPrev = pdf;
			specular = false;
			causticCovered = false;
			bounces++;
		}
		else if( tlay ){
			// a part (sheen, coated, uncoated) picked by c, then its direction, for
			//  the stacks by the walk (pbrt-v4 LayeredBxDF::Sample_f): the weight is
			//  f cos / pdf of that walk; MIS takes the stochastic PDF
			mrt::lw::V3<double> wiL, w;
			if( !tlay->sample( u, v, c, wiL, w ) ) break;
			const double pdf = tlay->pdf( wiL );
			if( !( pdf > 0.0 ) ) break;
			beta = mul( beta, fromLw( w ) );
			wi = tX * wiL.x + tY * wiL.y + ns * wiL.z;
			pdfPrev = pdf;
			specular = false;
			causticCovered = false;
			bounces++;
		}
		else if( lay ){
			// one lobe, picked by c; the weight is the whole f cos over the mixture pdf
			gmVector3 wiL;
			if( !lay->valid() || !lay->sample( u, v, c, wiL ) ) break;
			const double pdf = lay->pdf( wiL );
			if( pdf <= 0.0 ) break;
			beta = mul( beta, lay->evalCos( wiL ) ) / pdf;
			wi = tX * wiL[0] + tY * wiL[1] + ns * wiL[2];
			pdfPrev = pdf;
			specular = false;
			causticCovered = false;
			bounces++;
		}
		else if( isMetal ){
			gmVector3 wm = ggx::sampleVNDF( woL, mAx, mAy, u, v );
			gmVector3 wiL = wm * ( 2.0 * dot( woL, wm ) ) - woL;
			if( wiL[2] <= 0.0 ) break;		// scattered below the surface: lost
			const double gm = ggx::G2( woL, wiL, mAx, mAy ) / ggx::G1( woL, mAx, mAy );
			for( int k = 0; k < nA; k++ )
				bet[k] = mul( bet[k], filmK[k] ? filmK[k]->R( dot( woL, wm ) ) : ggx::schlick( f0K[k], dot( woL, wm ) ) ) * gm;
			wi = tX * wiL[0] + tY * wiL[1] + ns * wiL[2];
			pdfPrev = ggx::pdfVNDF( woL, wiL, mAx, mAy );
			specular = false;
			causticCovered = false;
			bounces++;
		}
		else if( c < pMirror ){
			// mirror, roughened by gloss as in Whitted: a rough GGX mirror (mrt-95,
			//  microfacet.h), or the 2007 cone with `gloss_cone on`
			wi = d - ns * ( 2.0 * dot( d, ns ) );
			double g = m->getGloss();
			double roughW = 1.0, mirrorPdf = 0.0;		// (mirrorPdf: roughMirror's bounce)
			// mrt-193: a sharp mirror share is glass to the look (eyeMirror, above): the next surface that is
			//  neither merges the lamp paths' hits. The path's length goes on through it, as the pixel's width does
			//  (without the look, MRT_MERGE_MIRROR=0, the tags still say which light went this way)
			//  The lamp images' points go by it as well (lamp_image.h), where its chance is the material's own: pointsGo
			const bool pointsGo = lampImages.mirror && eyeWas >= 0 && lampImageMirror( s );
			if( eyeWas >= 0 && eyeWas < lampimage::FAR && lampMirrorShare( s ) && ( ( merges.mirror ? merges.on : merges.tagPixels > 0 ) || pointsGo ) ){
				eyeLen = eyeWas + 1;  eyeDist += tHit;  eyeMirror = true;
			}
			mirrorSince = true;
			if( g <= 0.0 )
				outDiff = specDiff( ns, ngFront ? 1.0 : -1.0,
					[]( const gmVector3& dd, const gmVector3& nv, gmVector3& out ){
						out = dd - nv * ( 2.0 * dot( dd, nv ) );
						return true;
					} );
			if( g > 0.0 && !settings.glossCone ){
				const double a = ggx::glossAlpha( g );
				const gmVector3 wm = ggx::sampleRoughNormal( d, ns, a, u, v );
				wi = d - wm * ( 2.0 * dot( d, wm ) );
				roughW = ggx::roughWeight( d, wi, ns, a, false );
				if( roughW <= 0.0 ) break;		// scattered below the surface: lost
				mirrorF( wi, mirrorPdf );
				bounces++;
			}
			else if( g > 0.0 ){
				gmVector3 a, b;
				frameAround( wi, a, b );
				wi = wi + a * ( g * ( u - 0.5 ) ) + b * ( g * ( v - 0.5 ) );
				wi.normalize();
				bounces++;
			}
			if( dot( wi, ns ) <= 0.0 ) break;
			for( int k = 0; k < nA; k++ ){
				bet[k] = mul( bet[k], R ) / pMirror;
				if( roughW != 1.0 )
					bet[k] = bet[k] * roughW;
			}
			// mrt-193: k as the points' (Scene::glassWays): the chance of this share, and that of going on with this
			//  throughput (ends(), below: no bounce yet, so by `splitting`). 0: no point goes this way
			if( eyeLen >= 0 ) eyeK = pointsGo ? lampimage::alongMirror( eyeK, pMirror, max3( meanBeta() ), depth, splitting ) : 0.0;
			pdfPrev = mirrorPdf;
			specular = true;
			if( causticCovered && !isCausticCaster( m ) )
				causticCovered = false;		// photons don't come this way
			if( photonFallbackCaster( m, settings.glossCone ) ) causticFb = true;
			if( mneeTrack ){
				if( mneeLen == 0 && g <= 0.0 && !relief && !walkExit && mneeMirror( m ) ){ mneeLen = 1;  mneeR = true; }
				else mneeTrack = false;
			}
		}
		else if( gen && ( c - pMirror ) / ( 1.0 - pMirror ) < pS ){
			// mrt-194 (skin.h): the lobes and the fuzz, one of them picked (pSh the fuzz, by
			//  the cosine; else a visible normal of one lobe), weighted by all of them over
			//  the density of the pick: f / ( pS (pSh cos/pi + (1 - pSh) pdf_lobes) )
			gmVector3 wiL;
			if( pSh > 0.0 && u < pSh ){
				double x, y;
				concentricDisc( u / pSh, v, x, y );
				wiL = gmVector3( x, y, sqrt( std::max( 0.0, 1.0 - x * x - y * y ) ) );
			}
			else
				wiL = lobes.sample( woL, pSh > 0.0 ? ( u - pSh ) / ( 1.0 - pSh ) : u, v );
			if( wiL[2] <= 0.0 ) break;		// scattered below the surface: lost
			const double pl = pSh * wiL[2] / M_PI + ( 1.0 - pSh ) * lobes.pdf( woL, wiL );
			if( !( pl > 0.0 ) ) break;
			const gmVector3 fg = mul( kS, lobes.evalCos( woL, wiL ) ) * shK;
			const double fz = shW > 0.0 ? shW * principled::sheenCos( woL, wiL, shA ) : 0.0;
			const double over = 1.0 / ( pl * pS * ( 1.0 - pMirror ) );
			for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], fg + cSheenK[k] * fz ) * over;
			wi = tX * wiL[0] + tY * wiL[1] + ns * wiL[2];
			pdfPrev = pdfB( wi );
			specular = false;
			causticCovered = false;
			bounces++;
		}
		else if( ggxSpec && ( c - pMirror ) / ( 1.0 - pMirror ) < pS ){
			// the GGX lobe (mrt-97): a visible normal (Heitz 2018), weight
			//  ks (1 - R) F G2/G1 over the lobe's pick; MIS takes the whole pdfB
			const gmVector3 wm = ggx::sampleVNDF( woL, sA, sA, u, v );
			const gmVector3 wiL = wm * ( 2.0 * dot( woL, wm ) ) - woL;
			if( wiL[2] <= 0.0 ) break;		// scattered below the surface: lost
			const gmVector3 fs = mul( kS, ggx::schlick( F04, dot( woL, wm ) ) );
			const double gs = ggx::G2( woL, wiL, sA, sA ) / ggx::G1( woL, sA, sA ) / ( pS * ( 1.0 - pMirror ) );
			for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], fs ) * gs;
			wi = tX * wiL[0] + tY * wiL[1] + ns * wiL[2];
			pdfPrev = pdfB( wi );
			specular = false;
			causticCovered = false;
			bounces++;
		}
		else{
			// the subsurface random walk (Scene::sssWalk), picked with probability sss
			//  among the diffuse lobes: the light goes in here and the path goes on
			//  from where it comes out, a new vertex shaded as a white Lambertian
			//  boundary (full light sampling and a cosine bounce, as Cycles does).
			//  The reflected share keeps pdfB's (1 - pMirror) cos / pi: its pdf and its
			//  f both carry (1 - sss), so the MIS weights still sum to one
			if( sss > 0.0 && m->subsurfaceWalk() && randDouble() < sss ){
				terminateSecondary();		// mrt-102: the walk depends on the albedo
				gmVector3 pi, ni, T;
				// mrt-173: seen directly (not in a ball or through glass) or, mrt-176, further along, a lamp path may bring this light too (Scene::lampPath)
				const bool lampWalk = lamp.wax && ( lt.first || !lampSeen ) && lampGloss && !lampBsdf && lampWax( s );
				// mrt-193: or seen through glass alone, where the look was made (lookRad): the lamp paths' hits near
				//  where the walk comes out are merged there (the look above, walkLook). Not behind a sharp mirror
				//  share. Not where a texture may tilt the normal: a lamp path keeps no hit there (its `even`), and
				//  the walk's exit does not read the texture
				const bool waxLook = lookRad > 0.0 && !far.mirror && lampGloss && !lampBsdf && reliefFree( m );
				SssEnds ends;
				if( !sssWalk( s, p, ngs, albedo, m->getSubsurfaceRadius(), time, pi, ni, T, lampWalk || waxLook ? &ends : nullptr ) )
					break;		// absorbed inside
				if( lampWalk && ends.ok && dot( ends.out, ends.face ) > 0.0 ){
					const double cosS = -dot( ends.in, ngs ), cosG = -dot( ends.in, lampG );
					walkQ = lt.first ? mrt::lamp::walkSeen( lampPc, sss * ( 1.0 - lampPW ), cosS, cosG ) : cosS > 0.0 && cosG > 0.0 ? lampPc * lamp.tilt( cosS, cosG ) : 0.0;
					walkG = ends.face;
				}
				else if( waxLook && ends.ok && dot( ends.out, ends.face ) > 0.0 ){
					walkKind = true;		// (the check counts it with the look off too: MRT_MERGE_WAX=0)
					if( merges.wax ){
						// as a matt surface's lampQ where the look is made (lampFar's 1: far.seen is in every weight
						//  after it). The walk itself is in the camera's path up to here, which the look and the
						//  bounce share: no factor of it (walkSeen is for a lamp path that walks)
						walkLook = true;
						walkQ = 1.0;
						walkG = ends.face;
					}
				}
				// T stands in for albedo in the diffuse lobe's kd: the walk gets the
				//  (1 - R) the mirror leaves, and a fluorescent dye's 1 - a(lambda), as kd
				gmVector3 kR( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] );
				if( fl ) kR = kR * ( 1.0 - fl->absorb( lambda ) );
				beta = mul( mul( beta, T ), kR ) / ( 1.0 - pMirror );
				if( ggxSpec )		// the diffuse's albedo under the lobe, over its pick
					beta = beta * ( ( 1.0 - Eo ) * shK / ( 1.0 - pS ) );
				if( max3( beta ) <= 0.0 )
					break;
				p = pi;
				n = ng = ns = ngs = wo = ni;
				ngFront = true;
				relief = false;
				cosNgNs = 1.0;
				outDiff = RayDiff();
				causticCovered = false;
				specular = false;
				bounces++;
				depth++;
				rdepth = depth - shellHops;
				walkExit = true;
				goto shadeVertex;
			}
			// cosine-weighted diffuse bounce: BSDF x cos / pdf = albedo
			if( aD <= 0.0 ) break;
			double x, y;
			concentricDisc( u, v, x, y );
			double z = sqrt( std::max( 0.0, 1.0 - x * x - y * y ) );
			gmVector3 a, b;
			frameAround( ns, a, b );
			wi = a * x + b * y + ns * z;
			if( ggxSpec )		// the coupled diffuse over its pick (mrt-97)
				scaleAll( coupling( wi ) * shK / ( 1.0 - pS ) );
			if( fl ){
				// the base's reflection or the dye's light, picked by their albedos; the
				//  dye's comes from a shorter wavelength, where the path goes on
				double ul, uw;
				sample2D( depth, PSLOT_FLUOR_B, ul, uw );
				//  (mrt-102: by the lanes' mean albedos; the dye's light goes on in the hero alone)
				double sKd = mean3( kdK[0] ), sKfl = mean3( kflK[0] );
				for( int k = 1; k < nA; k++ ){ sKd += mean3( kdK[k] );  sKfl += mean3( kflK[k] ); }
				const double pE = sKd / ( sKd + sKfl );
				if( ul < pE )
					for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], kdK[k] ) / ( pE * ( 1.0 - pMirror ) );
				else{
					terminateSecondary();
					double src = 1.0;
					const double ls = flDraw ? spectral::LampDraw::source( flDraw, *fl, uw, lambda, src ) : fl->sampleSource( uw, lambda );
					if( ls <= 0.0 ) break;
					const double moved = spectral::white( ls ) / spectral::white( lambda ) * src;
					beta = mul( beta, kflK[0] ) * ( moved
						/ ( ( 1.0 - pE ) * ( 1.0 - pMirror ) ) );
					if( flDraw ) plain[0] /= moved;
					lambda = ls;
				}
			}
			else
				for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], kdK[k] ) / ( 1.0 - pMirror );
			pdfPrev = ggxSpec ? pdfB( wi ) : ( 1.0 - pMirror ) * z / M_PI;
			specular = false;
			causticCovered = causticHere;
			causticFb = false;
			bounces++;
		}
		if( walkQ > 0.0 ){		// mrt-173: the matt bounce where a walk came out
			lt.q = dot( wi, walkG ) > 0.0 ? walkQ * lamp.tilt( dot( ns, wi ), dot( wi, walkG ) ) : 0.0;
			lt.first = lt.glass = false;
			lt.deep = lamp.everywhere && !walkLook;  lt.cosI = dot( ns, wi );  lt.dens = 1.0;		// (walkLook: as where lampSeen)
		}
		else if( lampSeen || lt.q > 0.0 ){		// mrt-160: after a sharp mirror (not the first vertex), or as matt
			if( specular ? lampSeen || !lampOk || m->getGloss() > 0.0 || photonFallbackCaster( m, settings.glossCone ) : !( lampQ > 0.0 || lampGloss ) ) lt.q = 0.0;
			else if( !specular && lampGloss ){		// (a random walk went to shadeVertex: walkQ)
				const double ci = dot( ns, wi );
				lt.q = mrt::lamp::glossySeen( lampPc, lampPS, ci, lampBsdf ? pdfB( wi ) : lampPS > 0.0 ? lampLobe( wi ) : 0.0 );
			}
			else if( !specular ) lt.q = lampQ;
			if( lt.q > 0.0 && dot( wi, lampG ) <= 0.0 ) lt.q = 0.0;
			if( lt.q > 0.0 ) lt.q *= lamp.tilt( dot( ns, wi ), dot( wi, lampG ) ) * ( specular ? lamp.tilt( dot( wo, lampG ), dot( wo, ns ) ) : 1.0 );
			lt.first = lt.glass = false;
			if( lamp.everywhere && specular ) lt.glass = lt.q > 0.0;
			else if( lamp.everywhere ){ lt.deep = !lampSeen;  lt.cosI = dot( ns, wi );  lt.dens = lt.deep && lt.q > 0.0 ? lampDens( wi ) : 1.0; }
		}
		if( aimHere && gBounce ) lt.q = 0.0;		// mrt-179: no lamp path shares it
		lt.ball = -1;
		waxBounce = walkKind;		// mrt-193 (the check): this bounce left such a walk's exit
		if( !specular ){		// a new start for a manifold chain (or none)
			mneeTrack = mneeHere;
			mneeLen = 0;
			mneeR = false;
		}
		if( relief && !gBounce && !cb ){		// (a guided bounce's evalF has the terminator; cloth.h: none)
			const double g = terminator( wi );
			if( g <= 0.0 ) break;		// into the surface: lost
			scaleAll( g );
		}
		if( deadAll() )
			break;
		// mrt-118, a training pass: note this bounce (its pdf given that the mirror wasn't
		//  picked, and the lanes' throughput after it; before the roulette, whose 1 / (1 - q)
		//  the radiance that comes back carries)
		if( gRec && !specular && pdfPrev > 0.0 ){
			const double thr = mean3( plainSum() );
			if( thr > 0.0 ) gv.push_back( { p, wi, L, pdfPrev / ( 1.0 - pMirror ), thr } );
		}
		pPrev = p;
		tShell = 0.0;
		prevFog = false;
		prevRough = roughMirror;
		prevX1 = bounces == 1;		// (its bounce is counted above; a sharp vertex after x1 leaves pdfPrev 0, so nL goes unread)
		ray.set_origin( p );
		ray.set_dir( wi );
		ray.diff = outDiff;		// a perfect mirror's; invalid after any other bounce
		// Russian roulette after bounce 3; mrt-121: a guided vertex's non-mirror bounce
		//  adjoint-driven once the training passes give a pixel estimate (adrrs)
		if( !specular ) aimed = false;
		if( aimHere && gBounce ) aimed = true;		// (its throughput is small where the light is strong)
		else if( gBounce ){
			if( guidePixel ? adrrs( c2, gSamp->radiance( gLeaf, wi ), depth ) : depth >= 3 && roulette( c2 ) )
				break;
		}
		else if( ends( c2, depth ) )
			break;
	}
	if( numGlow ){
		hairSkip::clear();
		for( int i = 0; i < numGlow; i++ ) sendGlow( glowWait[i] );
		numGlow = 0;
	}
	if( !splitDone ) shared += L - branchL;
	// mrt-118: each noted bounce's incident radiance, Li = (what came back after it) / (the
	//  throughput after it), recorded as Li / pdf (Mueller et al. 2017). Scalar (the mean
	//  of RGB): it only shapes the guide, whose pdf stays exact whatever it learns
	if( gRec ){
		for( const GVert& g : gv ){
			const double li = std::max( 0.0, mean3( L - g.L ) ) / g.thr;
			guide->record( g.p, g.w, li / g.pdf );
		}
		gv.clear();
	}
	if( fan.left ){		// mrt-179: the next ray of the fan
		const Fan::Ray& f = fan.ray[--fan.left];
		take( fan.at );
		pixSamp.branch = f.name;
		ray.set_dir( f.wi );
		for( int k = 0; k < nA; k++ ) bet[k] = f.bet[k];
		firstDepth = fan.at.depth + 1;
		branchL = L;
		bounces = fan.bounces;
		specular = false;
		pdfPrev = f.pdf;
		prevFog = prevRough = false;		// (a fan's vertex has no mirror share)
		prevX1 = fan.bounces == 1;
		causticCovered = causticFb = false;
		mneeTrack = fan.mnee;
		mneeR = false;
		mneeLen = 0;
		lt.first = lt.glass = false;
		lt.ball = -1;
		lt.q = 0.0;
		far.on = false;
		waxBounce = false;
		aimed = fanned = true;
		pixSamp.primary = false;
		hairSkip::clear();
		continue;
	}
	if( !numWaiting )
		break;
	// the next branch, from the glass where it was left. It has made no matt bounce: what
	//  the one before noted about its own starts afresh
	const Branch& next = waiting[--numWaiting];
	take( next );
	firstDepth = next.depth + 1;
	branchL = L;
	bounces = 0;
	specular = true;
	pdfPrev = 0.0;
	prevFog = false;
	causticCovered = causticFb = false;
	mneeTrack = mneeR = false;
	mneeLen = 0;
	lt.first = lt.glass = false;		// (its ball: take)
	lt.q = 0.0;
	far.on = false;
	waxBounce = false;
	aimed = fanned = false;
	pixSamp.primary = false;
	hairSkip::clear();
	}
	pixSamp.branch = 0;
	if( camSplit ) *camSplit = shared;
	return L;
}
