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
//       (gpu/shared/glass_split.h); after it Fresnel picks one. Beer absorption inside, `blur` makes it a
//       rough GGX dielectric (microfacet.h; `gloss_cone on`: jitters the refracted ray). Smooth, it takes no light samples;
//       rough, it does (frostLit).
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
//       sampled directly, by power (of moving ones the spheres alone).
//
// Light units. Every lamp has a power of its own (`power`, or `falloff D`; the Light
// header in scene.h) and its light weakens as 1 / d^2. A light with a size is traced
// geometry (mrt-86): camera, mirror, glass and bounce rays all see it, and it casts its
// own shadows. A point light is the same lamp with no size, so nothing can see it. A
// directional light of colour C gives the irradiance pi C cos(theta). Only an untraced
// area light (`geometry off`) without `falloff` has no falloff: it is given the
// radiance Le = pi C / Omega(p), Omega(p) the solid angle it covers from the receiving
// point p, as metal.cc does. An untraced area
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
#include "surface_look.h"
#include "tonemap.h"
#include "accel.h"
#include "photon.h"
#include "env.h"
#include "spectrum.h"
#include "hair.h"
#include "gpu/shared/strand.h"
#include "texfilter.h"
#include "camera_optics.h"
#include "gpu/shared/mnee.h"
#include "gpu/shared/glass_split.h"
#include "gpu/shared/fog_lamp.h"
#include "finds.h"
#include <sstream>
#include <mutex>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cstring>
#include <map>
#include <atomic>
#include <optional>
#include <thread>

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
	if( finds::on ) finds::count( mean3( c ) * pixSamp.share * pixSamp.glareW, pixSamp.pixel );
	L += c;
}

// mrt-184: the light samples of each area light at a rough mirror (roughMirror), at any depth. A
//  power of two, or stratified2D never takes some of the pixel's points: 40 left an error of 1.6%
//  rms, 30% at worst, that more camera samples did not lower; 32 leaves 0.04% at 144 samples. The
//  rest is the bounce's own spread: with 16, at 3840 x 2160 x 144, about one pixel is over a blurred
//  lamp (gloss .08) by .01 and by a quarter, with 36 none (topics/verdigray-mirror-both-ways)
enum { ROUGH_LIGHT_SAMPLES = 32 };
int roughLightSamples( int n ){ return std::max( (int)nextPow2( (uint32_t)n ), (int)ROUGH_LIGHT_SAMPLES ); }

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

gmVector3 lampRadianceAt( Light* l, double lambda ){
	gmVector3 n;
	double area;
	const gmVector3 y = l->surfacePoint( 0.5, 0.5, n, area );
	return lightAt( l, lambda, lambda ) * ( M_PI / l->solidAngle( y ) );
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

// the unit normal at a hit of such a sheet that its reflectance is read by: with relief that one, at the point itself (tracePath's own is
//  filtered over the pixel, where it sees the sheet first)
gmVector3 Scene::sheetNormal( surface_t* s, ray_t& ray, hit_t& hit, double time ){
	gmVector3 n = hit.getNormal();
	if( material::reliefPanes && !reliefFree( s->getMaterial() ) ){
		hit_t at = hit;
		surfaceAlbedo( s, ray, at, time );
		n = at.getNormal();
	}
	n.normalize();
	return n;
}

// a shadow ray: true if light gets through [t0, t1]. Thin-walled sheets let it
//  through, tr *= 1 - R at each; with none in the scene, just !occluded().
bool Scene::shadowThrough( ray_t& ray, double t0, double t1, double time, gmVector3& tr, const double* at, int nAt, double* trAt, int* panes ){
	if( panes ) *panes = 0;
	for( int k = 0; k < nAt; k++ ) trAt[k] = 1.0;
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
		const gmVector3 n = sheetNormal( s, ray, hit, time );
		const double t = hit.getT();
		const gmVector3 Rs = shellReflectance( s, m, o + d * t, fabs( dot( d, n ) ), time );
		tr = mul( tr, gmVector3( 1, 1, 1 ) - Rs );
		for( int k = 0; k < nAt; k++ ) trAt[k] *= 1.0 - spectral::reflectance( Rs, at[k] )[0];
		if( panes && *panes >= 0 ) *panes = lampPane( s ) ? *panes + 1 : -1;
		t0 = t + gmEPSILON;
		if( t0 >= t1 || max3( tr ) <= 0.0 )
			return max3( tr ) > 0.0;
	}
	return false;		// a pile of sheets: call it dark
}

// mrt-211: the same from a point of the fog or a volume
bool Scene::fogReaches( ray_t& ray, double t0, double t1, double time, gmVector3& tr, int* panes, int nl, const double* lam, gmVector3* trK ){
	*panes = 0;
	const bool lanes = thinShells && nl > 0 && lam[0] > 0.0;
	double at[PathLanes::N] = { 1, 1, 1, 1 };
	if( !shadowThrough( ray, t0, t1, time, tr, lam, lanes ? nl : 0, at, panes ) ) return false;
	for( int k = 0; k < nl; k++ ) trK[k] = lanes ? gmVector3( 1, 1, 1 ) * at[k] : tr;
	return true;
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
	for( const Volume& v : volumes )
		if( v.emits && ( v.ownSpectrum || v.spd ) )
			spectralOn = true;
	glowHued = false;
	for( const Volume& v : volumes )
		glowHued |= spectralOn && v.emits && v.bySpectrum();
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
		for( const Volume& v : volumes )
			if( v.emits && v.bySpectrum() )
				for( int l = (int)spectrum::LAMBDA_MIN; l <= (int)spectrum::LAMBDA_MAX; l++ ) peak = std::max( peak, v.overWhite( l, v.tBase ) );
		for( surface_t* s : surfacesInScene )
			if( s->getMaterial()->getFluorescence() ) dye = true;
		spectralClampScale = 3.0 * peak * ( dye ? 4.0 : 1.0 );
		if( spectralLanes() > 1 )
			cerr << "path: lamps or materials with spectra: each path carries " << spectralLanes()
				<< " wavelengths (hero-wavelength sampling; spectral.h, --spectral-lanes 1 for one)";
		else cerr << "path: lamps or materials with spectra: each path carries one wavelength (spectral.h)";
		if( dye && spectralLanes() > 1 ) cerr << "; past a dye " << ( spectral::dyeLanes() ? "all of them" : "one alone (MRT_DYE_LANES=0)" );
		if( settings.clampIndirect > 0.0 )
			cerr << "; clamp_indirect scaled by " << spectralClampScale << " to " << settings.clampIndirect * spectralClampScale;
		cerr << endl;
	}
	int skippedMoving = 0;
	std::vector<Emitter> movers;
	for( surface_t* s : surfacesInScene ){
		material* m = s->getMaterial();
		if( !m->hasEmission() )
			continue;
		const bool moves = s->movesWithTime();
		gmVector3 E = m->getEmission();
		// (one of no size at t = 0 has no power to be picked by: the bounces' alone)
		if( moves && ( strcmp( s->name(), "sphere" ) || !( ( (sphere*)s )->getRadius() > 0.0 ) ) ){ skippedMoving++; continue; }
		if( !strcmp( s->name(), "sphere" ) ){
			sphere* sp = (sphere*)s;
			Emitter e;
			e.surface = s;  e.sphere = true;
			e.a = sp->getCenter();  e.b = gmVector3( sp->getRadius(), 0, 0 );
			e.area = 4.0 * M_PI * sp->getRadius() * sp->getRadius();
			e.emission = E;
			e.moves = moves;
			( moves ? movers : emitters ).push_back( e );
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
	emitters.insert( emitters.end(), movers.begin(), movers.end() );
	for( const Emitter& e : emitters ){
		e.surface->reach = 1.0;		// (shareLamps knows better, later)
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
	if( !emitters.empty() ){
		cerr << "path: " << emitters.size() << " emissive triangle(s)/sphere(s) sampled as lights";
		if( !movers.empty() ) cerr << ", " << movers.size() << " of them moving";
		cerr << endl;
	}
}

// a moving sphere's area at t = 0 over its area at time: it is picked by its power at t = 0, and
//  the point goes where its normal is then, so this is what the point's density takes
static inline double areaRatio( sphere* sp, double time, gmVector3& c, double& r ){
	sp->at( time, c, r );
	r = fabs( r );
	const double k = r > 0.0 ? sp->getRadius() / r : 0.0;		// (none there: nothing to sample)
	return k * k;
}

// density (per unit area) of the point y on surface s under sampleEmitter
double Scene::emitterPdfArea( surface_t* s, double time ){
	const bool moves = s->movesWithTime();
	if( emitters.empty() || ( moves && ( time < 0.0 || strcmp( s->name(), "sphere" ) ) ) )
		return 0.0;
	material* m = s->getMaterial();
	if( !m->hasEmission() ) return 0.0;
	const double pA = mean3( m->getEmission() ) * ( reach.asked == 2 ? 1.0 : s->reach ) / emitterPower;
	if( !moves ) return pA;
	gmVector3 c;
	double r;
	return pA * areaRatio( (sphere*)s, time, c, r );
}

// a point y (normal ny) on the emitters, chosen by power then uniformly by area;
//  returns its emission, pdfA its density per unit area
gmVector3 Scene::sampleEmitter( const gmVector3& p, double u0, double u1, double u2,
		gmVector3& y, gmVector3& ny, double& pdfA, surface_t** which, double time ){
	double target = u0 * emitterPower;
	size_t i = std::lower_bound( emitterCdf.begin(), emitterCdf.end(), target ) - emitterCdf.begin();
	if( i >= emitters.size() ) i = emitters.size() - 1;
	const Emitter& e = emitters[i];
	if( which ) *which = e.surface;
	double moved = 1.0;
	if( e.sphere ){
		double z = 1.0 - 2.0 * u1, r = sqrt( std::max( 0.0, 1.0 - z * z ) ), phi = 2.0 * M_PI * u2;
		ny = gmVector3( r * cos( phi ), r * sin( phi ), z );
		y = e.a + ny * e.b[0];
		if( e.moves && time < 0.0 ) moved = 0.0;
		else if( e.moves ){
			gmVector3 c;
			double rt;
			moved = areaRatio( (sphere*)e.surface, time, c, rt );
			y = c + ny * rt;
		}
	}
	else{
		double su = sqrt( u1 );
		y = e.a * ( 1.0 - su ) + e.b * ( su * ( 1.0 - u2 ) ) + e.c * ( su * u2 );
		ny = cross( e.b - e.a, e.c - e.a );
		ny.normalize();
	}
	pdfA = mean3( e.emission ) * ( reach.asked == 2 ? 1.0 : e.surface->reach ) / emitterPower;
	if( e.moves ) pdfA *= moved;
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
		delete e;		// (noted, file_stamp.h miss: mray stops)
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

// the same two for the lamp paths (lamp_paths.cc)
double fogPhase( double cosT, double g ){ return phaseHG( cosT, g ); }
gmVector3 fogScatter( const gmVector3& d, double g, double u, double v ){ return sampleHG( d, g, u, v ); }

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

///////////// Beer's law in solid glass (mrt-203: scene.h GlassList) /////////////

void Scene::buildBeer( void ){
	static std::atomic<uint64_t> made( 0 );
	beerStamp = ++made;
	beerOn = beerMoves = false;
	beerBox.clear();
	std::list<surface_t*> glass;
	for( surface_t* s : surfacesInScene ){
		material* m = s->getMaterial();
		if( !solidGlass( m ) ) continue;
		if( s->movesWithTime() ) beerMoves = true;
		if( tintedGlass( m ) ) glass.push_back( s );
	}
	if( glass.empty() ) return;
	std::vector<AccelPrim> prims, shells;
	gatherAccelPrims( glass, prims, shells );
	const double inf = std::numeric_limits<double>::infinity();
	std::map<surface_t*, size_t> number;
	beerBox.push_back( std::make_pair( gmVector3( inf, inf, inf ), gmVector3( -inf, -inf, -inf ) ) );
	for( const AccelPrim& p : prims ){
		const auto at = number.insert( std::make_pair( p.surf, beerBox.size() ) );
		if( at.second ) beerBox.push_back( beerBox[0] );		// (whatever it holds: set below)
		std::pair<gmVector3, gmVector3>& b = beerBox[at.first->second];
		for( int a = 0; a < 3; a++ ){
			b.first[a] = at.second ? p.lo[a] : std::min( b.first[a], p.lo[a] );
			b.second[a] = at.second ? p.hi[a] : std::max( b.second[a], p.hi[a] );
		}
	}
	for( size_t i = 1; i < beerBox.size(); i++ ){
		std::pair<gmVector3, gmVector3>& b = beerBox[i];
		const gmVector3 size = b.second - b.first;
		// a flat one may be the open face of a liquid, whose inside is all that lies under it. The box is only what is asked before a line is
		//  followed (glassAround), so an open one costs time and no light. Flat: under 0.05 of its width, A GUESS: of a liquid whose open
		//  face is more curved than that, a point deep inside is not found to be in it
		const int thin = size[0] <= size[1] && size[0] <= size[2] ? 0 : size[1] <= size[2] ? 1 : 2;
		if( size[thin] < 0.05 * std::min( size[( thin + 1 ) % 3], size[( thin + 2 ) % 3] ) ){ b.first[thin] = -inf;  b.second[thin] = inf; }
		for( int a = 0; a < 3; a++ ){
			beerBox[0].first[a] = std::min( beerBox[0].first[a], b.first[a] );
			beerBox[0].second[a] = std::max( beerBox[0].second[a], b.second[a] );
		}
	}
	beerOn = beerBox.size() > 1;
}

gmVector3 Scene::beer( surface_t* g, double t, double lambda ){
	if( !g || !( t < std::numeric_limits<double>::infinity() ) ) return gmVector3( 1, 1, 1 );		// (out of an open one, to the sky: no maker dims it)
	material* m = g->getMaterial();
	const gmVector3 e = m->getRefractExtinction();
	if( !( spectralOn && lambda > 0.0 ) ) return gmVector3( exp( -e[0] * t ), exp( -e[1] * t ), exp( -e[2] * t ) );
	const double T = exp( -spectral::extinction( e, lambda ) * t ) * ( m->getAbsorption() ? exp( -m->getAbsorption()->at( lambda ) * t ) : 1.0 );		// (mrt-201)
	return gmVector3( T, T, T );
}

// searches of glassAround that ended at FACES (pathReport)
static std::atomic<long> glassCut( 0 );

// By a fixed line from p: every glass that it leaves without having gone into it, the first one innermost
void Scene::glassAround( const gmVector3& p, double time, GlassList& in ){
	in.n = 0;
	if( !beerOn ) return;
	auto holds = [&]( size_t i ){
		for( int a = 0; a < 3; a++ ) if( !( p[a] >= beerBox[i].first[a] && p[a] <= beerBox[i].second[a] ) ) return false;
		return true;
	};
	if( !holds( 0 ) ) return;
	size_t i = 1;
	while( i < beerBox.size() && !holds( i ) ) i++;
	if( i == beerBox.size() ) return;
	// a guard: each face costs a ray, and a line through a wood or a heap could meet thousands. A glass is missed only if p is inside it and
	//  its far side lies behind so many faces, of anything; then it is counted and said (pathReport). 64 is a choice, not measured
	enum { FACES = 64 };
	surface_t *left[GlassList::MOST], *met[FACES];
	int numLeft = 0, numMet = 0;
	ray_t ray;
	ray.set_origin( p );
	ray.set_dir( gmVector3( 0.36, 0.48, 0.8 ) );
	for( int k = 0; ; k++ ){
		if( k == FACES ){ glassCut++;  break; }
		hit_t hit;
		surface_t* s = checkIntersections( ray, gmEPSILON, std::numeric_limits<double>::infinity(), hit, time );
		if( !s ) break;
		if( solidGlass( s->getMaterial() ) ){
			gmVector3 n = hit.getNormal(), face;
			n.normalize();
			glassFace( hit, n, n, face );
			if( dot( ray.get_dir_norm(), face ) > 0.0 ){
				int j = numMet - 1;
				while( j >= 0 && met[j] != s ) j--;
				if( j >= 0 ) met[j] = met[--numMet];
				else if( numLeft < GlassList::MOST ) left[numLeft++] = s;
			}
			else met[numMet++] = s;
		}
		const gmVector3 q = ray.get_p();
		ray.set_origin( q );
	}
	while( numLeft ) in.in[in.n++] = left[--numLeft];
}

void Scene::glassAroundEye( const gmVector3& o, double time, GlassList& in ){
	static thread_local uint64_t of = 0;
	static thread_local double x = 0.0, y = 0.0, z = 0.0, when = 0.0;
	static thread_local GlassList kept;
	if( of != beerStamp || o[0] != x || o[1] != y || o[2] != z || ( beerMoves && when != time ) ){
		glassAround( o, time, kept );
		of = beerStamp;  x = o[0];  y = o[1];  z = o[2];  when = time;
	}
	in = kept;
}

// the box the fog fills: around every surface the accelerator sees
void Scene::buildFog( void ){
	fogOn = false;
	mediaOn = !volumes.empty();
	glassSolids = false;
	for( surface_t* s : surfacesInScene ){
		if( solidGlass( s->getMaterial() ) ) glassSolids = true;
	}
	buildBeer();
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

// `glow_along_ray` (mrt-187): the integral
//  of T(t) sigma_t(t) Le(t), T what gets through the gas in front. The ray is cut where a
//  volume begins or ends, each part into equal cells, with one random point x in each: its
//  sigma_t Le counts by what gets through the cells before and from the cell's start to x.
//  What gets through a length l is estimated from sigma_t at one point, X = sigma_t l, as
//  exp(-X) x the series of exp(X - tau), whose terms are drawn rarely, so it is right on
//  average (Kettunen et al. 2021, "An unbiased ray-marching transmittance estimator").
//  exp(-X) alone is too bright on average. Below 0.05 roulette as in volumesTr. A ray
//  that meets no glowing gas draws no random number
gmVector3 Scene::volumeGlow( const gmVector3& o, const gmVector3& d, double tMax, bool proxied, surface_t* in, double lambda, GlowLanes* by ){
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
	gmVector3 gBy[GlowLanes::MOST];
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
				bool some = false;
				if( by ) for( int k = 0; k < by->n; k++ ) gBy[k] = gmVector3();
				for( const Volume& v : volumes ){
					gmVector3 Le;
					if( by ){		// (one way through the gas for all wavelengths: its density has none)
						double T;
						const double sv = v.sigmaGlow( p, Le, T );
						if( sv <= 0.0 ) continue;
						s += sv;
						if( !v.emits || ( v.lightProxy && !proxied ) ) continue;
						const bool own = v.bySpectrum();
						for( int k = 0; k < by->n; k++ ){
							gBy[k] += Le * ( own ? sv * v.overWhite( by->lam[k], T ) : sv );
							some |= max3( gBy[k] ) > 0.0;
						}
						continue;
					}
					const double sv = v.sigmaGlow( p, Le );
					if( sv <= 0.0 ) continue;
					s += sv;
					if( v.emits && ( proxied || !v.lightProxy ) ) g += Le * sv;
				}
				if( in ) g = mul( g, beer( in, t + u * len, lambda ) );		// mrt-203: gas inside glass
				if( some ){
					const double f = len * P * through( t, u * len, u * s * len, u * q ) * ( fogOn ? fogTr( o, d, t + u * len ) : 1.0 );
					for( int k = 0; k < by->n; k++ ) by->G[k] += ( in ? mul( gBy[k], beer( in, t + u * len, by->lam[k] ) ) : gBy[k] ) * f;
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
// mrt-206: which `geometry off` lamps stand for a fire with a light_proxy: those with their centre in its bounds. With `--fire-once` such a fire
//  counts once: a way of sharp mirrors and glass alone from the eye (tracePath eyeClear) sees its glow and not the lamp, which nothing but the
//  camera's own ray could find there; every other way sees the lamp, which light samples, lamp paths, chains and the bounce share as before, and
//  not the glow. Only where every such fire has a lamp: else a way by mirrors to one without would find nothing
void Scene::markFireLamps( void ){
	fireOnce = false;
	for( Light* l : lightsInScene ) l->forFire = false;
	if( !material::fireOnce || settings.integrator != INTEGRATOR_PATH ) return;
	int fires = 0, bare = 0, i = 0;
	string taken, other;		// (by their number in the scene, from 1, and the line their block ends at)
	for( const Volume& v : volumes ) if( v.emits && v.lightProxy ){
		bool any = false;
		for( Light* l : lightsInScene ){
			const gmVector3 c = l->getVector();
			if( l->isTraced() || l->far() || ( l->isArea() && l->isRect() ) || l->getIsSpot() ) continue;		// (a ball, or a point: it lights every side. No ray meets a point, but a rough mirror's light sample brings it)
			bool in = true;
			for( int k = 0; k < 3; k++ ) in = in && c[k] >= v.lo[k] && c[k] <= v.hi[k];
			if( in ) l->forFire = any = true;
		}
		fires++;
		if( !any ) bare++;
	}
	fireOnce = fires > 0 && !bare;
	for( Light* l : lightsInScene ){
		string& to = l->forFire ? taken : other;
		i++;
		if( !l->isTraced() && ( l->isArea() || l->forFire ) ) to += ( to.empty() ? "" : ", " ) + to_string( i ) + " (line " + to_string( l->inputLine() ) + ")";
		l->forFire = l->forFire && fireOnce;
	}
	if( !fires ) return;
	cerr << "fire: " << fires << " with a light_proxy; `geometry off` lamps in them: " << ( taken.empty() ? "none" : taken ) << ( other.empty() ? "" : "; not taken for a fire (elsewhere, or no ball), so lamps of their own: " + other ) << endl;
	if( bare ) cerr << "fire: " << bare << " without such a lamp, so all stay as before: by mirrors and glass both the fire and its lamps are seen" << endl;
	else cerr << "fire: those lamps stand for the fire: mirrors and glass show the eye the fire alone, all else gets the lamps' light alone" << endl;
}

void Scene::buildGlowGrids( void ){
	glowGrids.clear();
	gasGrids.clear();
	glowGridData.clear();
	gasTop = 0.0;
	if( settings.integrator != INTEGRATOR_PATH ) return;
	if( !settings.aimAtGlow ){
		int left = 0;		// mrt-206: said, not silent
		for( const Volume& V : volumes ) if( V.emits && !V.lightProxy ) left++;
		if( left && settings.lightSampling ) cerr << "aim at glow: off (`aim_at_glow on` aims at " << left << " glowing volume(s) that light the scene; "
			<< ( settings.lampPaths ? "bounces and lamp paths find them now)" : "bounces alone find them now)" ) << endl;
	}
	else if( !settings.glowAlongRay ) cerr << "warning: aim_at_glow needs glow_along_ray on; ignored" << endl;
	if( !settings.lightSampling ) return;		// brute force: found by the bounces only
	const bool aimed = settings.aimAtGlow && settings.glowAlongRay;
	if( !aimed && !settings.lampPaths ) return;		// (mrt-203: lamp paths start in the gas, aimed at or not)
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
		std::vector<double> m( (size_t)nx * ny * nz ), sig( m.size() ), out( m.size() ), most( ny );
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
						const gmVector3 x( g.lo[0] + ( i + f[0] ) * cell[0], g.lo[1] + ( j + f[1] ) * cell[1], g.lo[2] + ( k + f[2] ) * cell[2] );
						double T;
						const double s = glowHued ? V.sigmaGlow( x, Le, T ) : V.sigmaGlow( x, Le );
						if( glowHued && s > 0.0 ) Le = V.seenRGB( Le, T );
						if( s > 0.0 ){ sum += s * mean3( Le );  most[j] = std::max( most[j], max3( Le ) ); }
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
		gasGrids.push_back( g );
		gasTop = std::max( gasTop, *std::max_element( most.begin(), most.end() ) );
		if( !aimed ) continue;
		glowGrids.push_back( g );
		cerr << "aim at glow: " << nx << " x " << ny << " x " << nz << " cells, middle (" << mid << "), light sent out " << g.power << endl;
	}
}

// what a bounce from p along wi adds up in tracePath: the glow to the first surface or lamp,
//  and on through thin-walled sheets, past which goes what the media before them let through
gmVector3 Scene::glowToward( const gmVector3& p, const gmVector3& wi, double time, double first, int room, surface_t* in, double lambda, GlowLanes* by ){
	const double inf = std::numeric_limits<double>::infinity();
	gmVector3 G, tr( 1, 1, 1 );
	double trBy[GlowLanes::MOST];
	for( double& x : trBy ) x = 1.0;
	ray_t ray;
	ray.set_origin( p );
	ray.set_dir( wi );
	double gone = 0.0;		// mrt-211: up to the last sheet, as tracePath's tShell
	for( int k = 0; k < 32; k++ ){
		hit_t hit;
		surface_t* s = checkIntersections( ray, gmEPSILON, inf, hit, time );
		const double tHit = s ? hit.getT() : inf;
		double tl = tHit, t;
		for( Light* l : lightsInScene )
			if( l->stops() && l->hitBy( p, wi, t ) && t > gone && t - gone < tl && l->emitsToward( p ) ) tl = t - gone;
		bool front;
		if( !tracedLights.empty() && nearestLight( ray.get_origin(), wi, gmEPSILON, tl, t, front ) ) tl = t;
		const gmVector3 o = ray.get_origin();
		if( by ){
			GlowLanes here;
			for( int j = 0; j < by->n; j++ ) here.add( by->lam[j], gmVector3() );
			volumeGlow( o, wi, tl, false, in, lambda, &here );
			for( int j = 0; j < by->n; j++ ) by->G[j] += here.G[j] * ( trBy[j] * first );
		}
		else G += mul( tr, volumeGlow( o, wi, tl, false, in, lambda ) ) * first;
		if( !s || tl < tHit ) break;
		// (tracePath's own test: it ends at a sheet with ink lines, hatches or no shading)
		material* m = s->getMaterial();
		if( !m->isThinWalled() || !m->isDielectric() || !( m->getRefractIndex() > 0.0 ) || m->hasHatches() || m->hasStipple()
				|| m->hasNprEdges() || m->hasToneShadingOn() || !( m->isMetal() || m->hasShadingOn() || m->isLayered() ) ) break;
		const gmVector3 n = sheetNormal( s, ray, hit, time );
		const gmVector3 q = o + wi * tHit;
		if( k >= room || !lampPane( s ) ) first = 1.0;		// (mrt-211: no lamp path from past it)
		const gmVector3 Rs = shellReflectance( s, s->getMaterial(), q, fabs( dot( wi, n ) ), time );
		const double past = mediaTr( o, wi, tHit );
		tr = mul( tr, gmVector3( 1, 1, 1 ) - Rs ) * past;
		if( in ) tr = mul( tr, beer( in, tHit, lambda ) );
		for( int j = 0; by && j < by->n; j++ ) trBy[j] *= ( 1.0 - spectral::reflectance( Rs, by->lam[j] )[0] ) * past * ( in ? beer( in, tHit, by->lam[j] )[0] : 1.0 );
		if( max3( tr ) <= 0.0 ) break;
		ray.set_origin( q );
		gone += tHit;
	}
	return G;
}

static inline double glowReach( const std::vector<mrt::GlowGrid>& g, const gmVector3& x ){
	const double a[3] = { x[0], x[1], x[2] };
	return mrt::glow::reach( g.data(), (int)g.size(), a );
}

double glowPdf( const std::vector<mrt::GlowGrid>& g, const gmVector3& x, const gmVector3& d ){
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

// a lamp in the fog (gpu/shared/fog_lamp.h): the ways to its light, and how they share it
static mrt::foglamp::Range<double> fogLampRange( Light* l, const gmVector3& o, const gmVector3& d, double f0, double f1 ){
	return mrt::foglamp::range<double, gmVector3>( o, d, f0, f1, l->getVector(), l->reach(), l->getIsSpot(), l->getSpotDir(), l->getSpotCosOuter() );
}

double Scene::fogLampPdf( Light* l, const FogAt& at, double& pd ){
	pd = 1.0;
	if( !at.on || !l->fades() || ( l->isTraced() && !settings.lightSampling ) ) return 0.0;
	pd = at.pd;
	return mrt::foglamp::density( fogLampRange( l, at.o, at.d, at.a, at.b ), at.t );
}

// the part of the ray, up to tMax, where the lamps are looked for: from the first to the last of the fog and the volumes that
//  scatter (a flame may only glow)
bool Scene::lampLine( const gmVector3& o, const gmVector3& d, double tMax, FogAt& at ){
	at.o = o;  at.d = d;
	at.on = fogOn && fogSpan( o, d, tMax, at.f0, at.f1 );
	if( at.on ){ at.a = at.f0;  at.b = at.f1; }
	else{ at.f0 = 1.0;  at.f1 = 0.0; }
	for( const Volume& V : volumes ){
		double t0, t1;
		if( !( max3( V.albedo ) > 0.0 ) || !V.span( o, d, tMax, t0, t1 ) ) continue;
		at.a = at.on ? std::min( at.a, t0 ) : t0;
		at.b = at.on ? std::max( at.b, t1 ) : t1;
		at.on = true;
	}
	return at.on;
}

// ratio tracking as volumesTr, but it may not end early: the weights read the product (mediaPd)
double Scene::volumesSkipped( const gmVector3& o, const gmVector3& d, double tMax ){
	double all = 1.0;
	for( const Volume& v : volumes ){
		double t0, t1;
		if( !v.span( o, d, tMax, t0, t1 ) ) continue;
		const double inv = 1.0 / v.density;
		for( double t = t0; ; ){
			t -= log( 1.0 - randDouble() ) * inv;
			if( t >= t1 ) break;
			all *= 1.0 - v.sigmaT( o + d * t ) * inv;
			if( all <= 0.0 ) return 0.0;
		}
	}
	return all;
}

// f Le Tr / ( pl + f + pe pl / pd ) for the fog's draw (its Tr / pd = 1 is in the throughput; last: no f, none
//  follows). For the equi-angular one the fog's light through to p comes on top, over pe, and the weight is
//  the third's: the two make the same expression, so it stays bounded however near the lamp is
// mrt-203: where lamp paths share the light, all four weights are fogLampShare's
void Scene::fogLampSample( Light* light, const FogAt& at, const gmVector3& p, const gmVector3& d, double g, double u, double v, bool last,
		double time, double pd, double pe, bool drawn, int nl, const double* lam, gmVector3* out, LampSight* sight ){
	if( !light->emitsToward( p ) ) return;
	if( light->isTraced() && !settings.lightSampling ) return;	// brute force
	const gmVector3 y = light->pointAt( p, u, v );
	gmVector3 wi = y - p;
	const double dist = wi.length();
	if( dist <= gmEPSILON ) return;
	wi = wi / dist;
	const double sp = light->getIsSpot() ? light->spotToward( p - y ) : 1.0;		// from the point it leaves (t-f04f26)
	if( sp <= 0.0 ) return;
	const double pl = light->pdfToward( p, wi, dist );
	if( pl <= 0.0 ) return;
	const double f = phaseHG( dot( d, wi ), g );
	const double all = pd * ( last ? pl : pl + f ) + pe * pl;
	if( !( pd > 0.0 && all > 0.0 ) ) return;
	LampSight own;
	LampSight& see = sight ? *sight : own;
	if( !see.known ){
		see.known = true;
		ray_t shadowRay;
		shadowRay.set_origin( p );
		shadowRay.set_dir( wi );
		see.tr = gmVector3( 1, 1, 1 );		// mrt-211: through thin-walled sheets, as from a surface
		see.clear = fogReaches( shadowRay, gmEPSILON, dist - gmEPSILON, time, see.tr, &see.panes, nl, lam, see.trK );
		if( see.clear ) see.through = mediaTr( p, wi, dist );
	}
	if( !see.clear ) return;
	const gmVector3 tr = see.tr;
	const double through = see.through;
	const int panes = see.panes;
	const gmVector3* trK = see.trK;
	double share = pd / all;
	if( at.q > 0.0 ){
		double over;
		gmVector3 ny = light->isRect() ? light->sampleNormal( p ) : y - light->getVector();
		ny.normalize();
		const double s = fogLampShare( at, p, wi, dist, y, ny, f, pl, lampDensity( light ), light, panes, time, over );
		if( s >= 0.0 ) share = s / pl * ( drawn ? over * pd / pe : 1.0 );
		if( s >= 0.0 && lampCheck.on && !drawn )
			LampCheck::add( lampCheck.sample[2], mul( mul( mul( lightAt( light, lam[0], lam[0] ), tr ), at.check ), beer( at.in, dist, lam[0] ) ) * ( sp * ( M_PI / light->solidAngle( p ) ) * f / pl * through ) );
	}
	const double k = sp * ( M_PI / light->solidAngle( p ) ) * f * through * share;
	for( int j = 0; j < nl; j++ ){
		gmVector3 c = lightAt( light, lam[j], lam[j] ) * k;
		if( thinShells ) c = mul( c, trK[j] );
		if( at.in ) c = mul( c, beer( at.in, dist, lam[j] ) );		// mrt-203: (no solid glass's face is in the way: all of it lies in that glass)
		out[j] += c;
	}
}

// mrt-203: see scene.h. The range is the ray's whole way through the fog (fog_lamp.h over)
double Scene::fogLampOver( Light* l, const gmVector3& o, const gmVector3& d, double t, int med ){
	FogAt whole;
	if( !l->fades() || ( l->isTraced() && !settings.lightSampling )
			|| !lampLine( o, d, std::numeric_limits<double>::infinity(), whole ) ) return 0.0;
	const double pd = med >= 0 ? mediaPd( volumes[med].sigmaT( o + d * t ), o, d, t, 1.0 )
		: t >= whole.f0 && t <= whole.f1 ? mrt::foglamp::fogDensity( settings.fogDensity, whole.f0, t ) : 0.0;
	return mrt::foglamp::over( fogLampRange( l, o, d, whole.a, whole.b ), pd, t );
}

double Scene::gasRatio( const gmVector3& p, const gmVector3& w, double seen ){
	if( !( lamp.gasShare > 0.0 && seen > 0.0 ) ) return 0.0;
	double pw, mean;
	const double pA = lamp.gasLine( mrt::mnee::d3( p[0], p[1], p[2] ), mrt::mnee::d3( w[0], w[1], w[2] ), pw, mean );
	// (added up along the ray, the glow needs no luck to come through the fog, as a lamp path does)
	return mrt::lamp::ratio( lamp.paths(), settings.glowAlongRay && pA > 0.0 ? pA * lampTr( p, w, mean ) : pA, pw, 1.0, seen );
}

// mrt-212 (gpu/shared/near_join.h)
bool Scene::looksTwice( void ) const { return secondLook && lamp.on && lamp.everywhere && merges.classes() && !spectralOn && !( settings.fogDensity > 0.0 ) && volumes.empty() && settings.glossLightSamples; }
double Scene::nearAsk( void ) const {
	return lamp.on && lamp.everywhere && ( !spectralOn || lampLanes ) ? mrt::nearjoin::askOf( lamp.sends, lamp.paths(), lampimage::LIMIT * pow( 2.0, -settings.exposure ) ) : 0.0; }
double Scene::nearAt( const gmVector3& x1, const gmVector3& x2, double cosFace ){
	const gmVector3 w = x2 - x1;
	const double d2 = dot( w, w ), dist = sqrt( d2 );
	return d2 > 0.0 ? cosFace / d2 * lampTr( x1, w / dist, dist ) : 0.0;
}
bool Scene::nearJoin( const gmVector3& x1, double time, int bounces, int v, int list, NearLight& to, const NearWants* wants, int nl, const double* lam, int hero0 ){
	const std::vector<merge::Place>& lit = merges.lit[list];
	merges.joined.fetch_add( 1, std::memory_order_relaxed );
	const merge::Place& h = lit[std::min( lit.size() - 1, (size_t)( randDouble() * (double)lit.size() ) )];
	if( h.more <= bounces + 1 || h.v + v >= settings.vertexLimit() ) return false;		// (x1's bounce comes before x2's)
	const gmVector3 x2( h.p[0], h.p[1], h.p[2] ), n( h.n[0], h.n[1], h.n[2] );
	gmVector3 wi = x2 - x1;
	const double d2 = dot( wi, wi ), dist = sqrt( d2 );
	if( !( dist > 2.0 * gmEPSILON ) ) return false;
	wi = wi / dist;
	double cosFace, f2 = 0.0, dens = 1.0;
	PlaceSeen seen;
	int pts = -1;
	if( h.med == merge::Place::NONE ){
		cosFace = -dot( wi, gmVector3( h.face[0], h.face[1], h.face[2] ) );
		if( h.s ){
			if( !placeSeen( h, wi * -1.0, time, seen, spectralOn ? lam : nullptr, nl, hero0 ) || ( h.chained && seen.cls == 0 ) ) return false;		// (chained: the chain's)
			cosFace = fabs( cosFace );		// (a sheet is seen from both sides)
			dens = seen.dens;
			if( h.pts >= 0 && seen.passes ) pts = h.pts + 1;
		}
		else if( !( cosFace > 0.0 && dot( wi, n ) < 0.0 ) ) return false;
		if( wants && !( *wants )( wi, std::min( seen.cls, (int)h.past ), h.fogged && seen.foggy, pts, h.v ) ) return false;
	}
	else{
		f2 = phaseHG( -dot( wi, n ), h.g );		// (the light goes along n, then along -wi)
		cosFace = M_PI * f2;
		if( wants && !( *wants )( wi, h.past, h.fogged, pts, h.v ) ) return false;
	}
	to.at = nearAt( x1, x2, cosFace * dens );
	if( !( to.at > 0.0 ) ) return false;
	// what stops the camera's bounce on that way: any lamp
	double tl;
	bool front;
	if( !tracedLights.empty() && nearestLight( x1, wi, gmEPSILON, dist, tl, front ) ) return false;
	for( Light* l : lightsInScene ) if( l->stops() && l->hitBy( x1, wi, tl ) && tl < dist && l->emitsToward( x1 ) ) return false;
	ray_t sr;
	sr.set_origin( x1 );
	sr.set_dir( wi );
	gmVector3 tr( 1, 1, 1 );
	if( !( spectralOn ? lampReaches( sr, dist, h.v + v, time, tr, lam, nl, to.lane ) : lampReaches( sr, dist, h.v + v, time, tr ) ) ) return false;
	if( spectralOn ){		// mrt-202: (the panes' share too is each lane's own)
		tr = gmVector3( 1, 1, 1 );
		for( int k = 0; k < nl; k++ ) to.lane[k] *= h.s ? seen.lane[k] : h.lane[( hero0 + k ) % spectralLanes()];		// (not matt: its f is in it, placeSeen)
	}
	to.wi = wi;
	to.pane = tr[0] != 1.0 || tr[1] != 1.0 || tr[2] != 1.0;
	to.kF = fabs( h.kF );
	to.rest = h.kF < 0.0f ? 0.0 : 1.0;
	double sX = h.lit ? h.sX / dens : h.sX;
	if( h.lit && h.med != merge::Place::NONE ){
		sX = f2 > 0.0 ? sX / f2 : 0.0;
		if( h.owed ) sX *= 1.0 + fogLampOver( (Light*)h.owed, x1, wi, dist, h.med );
	}
	to.rest += sX;
	const double k = ( h.med == merge::Place::NONE ? cosFace : f2 ) / d2 * mediaTr( x1, wi, dist ) * (double)lit.size() / merges.placePaths;
	to.L = gmVector3( h.out[0] * tr[0], h.out[1] * tr[1], h.out[2] * tr[2] ) * k;
	if( h.s ) to.L = mul( to.L, seen.f );
	return max3( to.L ) > 0.0;
}

double Scene::fogLampShare( const FogAt& at, const gmVector3& p, const gmVector3& wi, double dist, gmVector3 y, gmVector3 ny,
		double f, double pl, double pA, Light* l, int panes, double time, double& over ){
	over = 0.0;
	if( l ) l->lampLeaves( p, wi, y, ny );		// mrt-206
	const double cosL = pA < 0.0 ? 1.0 : -dot( ny, wi );
	if( !( at.q > 0.0 && pA != 0.0 && cosL > 0.0 ) ) return -1.0;
	if( panes < 0 || panes > at.room ) return -1.0;		// (mrt-211)
	double tl;		// (lamp paths end at a `geometry off` light, as a bounce does; not those from a light without a size)
	if( !l || l->isArea() ) for( Light* k : lightsInScene )
		if( k != l && k->stops() && k->hitBy( p, wi, tl ) && tl < dist && k->emitsToward( p ) ) return -1.0;
	const double s = mrt::lamp::sampledRatio( pl, 1.0, mrt::lamp::fogDens( f, lampTr( p, wi, dist ) ) );
	if( l && at.on ) over = fogLampOver( l, at.from, at.d, at.before + at.t, at.med );
	const mrt::mnee::D3 P = mrt::mnee::d3( p[0], p[1], p[2] ), Y = mrt::mnee::d3( y[0], y[1], y[2] ), W = mrt::mnee::d3( wi[0], wi[1], wi[2] );
	const double q = at.near > 0.0 ? mrt::nearjoin::shared( at.q, at.near, nearAt( at.from, p, M_PI * f ) ) : at.q;		// mrt-212
	const double r = pA < 0.0 ? lamp.weightEnv( P, W, pl, q ) : lamp.weight( Y, W * -1.0, cosL, pA, q, l );
	if( l && !l->isArea() ) return mrt::lamp::sampleShare( s, r );		// (no bounce meets it, no equi-angular draw is made for it)
	return s / ( 1.0 + s * ( 1.0 + over ) + r );
}

//  before the albedo and the path's throughput, as fogInScatter
void Scene::fogLamps( FogAt at, double g, int depth, bool last, double time, int nl, const double* lam, gmVector3* out, gmVector3* vol,
		const std::function<gmVector3( int, double )>& albedo ){
	for( int k = 0; k < nl; k++ ) out[k] = vol[k] = gmVector3();
	int li = -1;
	for( Light* light : lightsInScene ){
		li++;
		if( !light->fades() || ( light->isTraced() && !settings.lightSampling ) ) continue;
		const mrt::foglamp::Range<double> r = fogLampRange( light, at.o, at.d, at.a, at.b );
		if( !r.on ) continue;
		double ut, unused, u, v;
		sample2D( depth + mrt::foglamp::DEPTH_T, PSLOT_LIGHT + li, ut, unused );
		sample2D( depth + mrt::foglamp::DEPTH_Y, PSLOT_LIGHT + li, u, v );
		at.t = mrt::foglamp::draw( r, ut );
		const double pe = mrt::foglamp::density( r, at.t );
		if( !( pe > 0.0 ) ) continue;
		const gmVector3 p = at.o + at.d * at.t;
		const double skipped = volumes.empty() ? 1.0 : volumesSkipped( at.o, at.d, at.t );
		LampSight sight;
		auto dimmed = [&]( const gmVector3& c, int k ){ return at.in ? mul( c, beer( at.in, at.t, lam[k] ) ) : c; };		// (mrt-203: the ray's way there; c has the lamp's)
		if( at.t >= at.f0 && at.t <= at.f1 ){
			at.med = -1;
			at.pd = mrt::foglamp::fogDensity( settings.fogDensity, at.f0, at.t );
			gmVector3 c[PathLanes::N];
			fogLampSample( light, at, p, at.d, g, u, v, last, time, at.pd, pe, true, nl, lam, c, &sight );
			// the volumes on the way (the fog's own is in pd)
			for( int k = 0; k < nl; k++ ) out[k] += dimmed( c[k], k ) * skipped;
		}
		// and what the volumes there scatter of the same light: the way to p, skipped points and all, is in their pd
		if( skipped > 0.0 ) for( size_t i = 0; i < volumes.size(); i++ ){
			const Volume& V = volumes[i];
			double t0, t1;
			if( !( max3( V.albedo ) > 0.0 ) || !V.span( at.o, at.d, at.b, t0, t1 ) || at.t < t0 || at.t > t1 ) continue;
			const double sigma = V.sigmaT( p );
			if( !( sigma > 0.0 ) ) continue;
			at.med = (int)i;
			at.pd = mediaPd( sigma, at.o, at.d, at.t, skipped );
			gmVector3 c[PathLanes::N];
			fogLampSample( light, at, p, at.d, V.g, u, v, last, time, at.pd, pe, true, nl, lam, c, &sight );
			for( int k = 0; k < nl; k++ ) vol[k] += mul( dimmed( c[k], k ), albedo( (int)i, lam[k] ) );
		}
	}
}

// next-event estimation at a point p in the fog, the ray having come along d:
//  light from the lights and emitters scattered toward -d (phase x Le x Tr),
//  before the albedo and the path's throughput. MIS with the phase-sampled bounce;
//  last: a bounce limit ends the path here, so no bounce shares the light (weight 1).
//  nl wavelengths lam[] (mrt-102; the lights' colours differ by lane, all else is
//  shared): out[k] for lam[k]
void Scene::fogInScatter( const gmVector3& p, const gmVector3& d, double g, int depth, bool last, double time,
		int nl, const double* lam, gmVector3* out, const FogAt& at ){
	const double inf = std::numeric_limits<double>::infinity();
	for( int k = 0; k < nl; k++ ) out[k] = gmVector3();
	gmVector3 trK[PathLanes::N];		// (what thin-walled sheets let by at each lane; tr: RGB, where lamp paths share)
	ray_t shadowRay;
	shadowRay.set_origin( p );
	int li = -1;
	for( Light* light : lightsInScene ){
		li++;
		if( !light->isArea() ){
			gmVector3 C[PathLanes::N];
			for( int k = 0; k < nl; k++ ) C[k] = lightAt( light, lam[k], lam[k] );
			if( light->getIsSpot() ){		// a point light's from its centre; an area light's per point (fogLampSample)
				const double sp = light->spot( p );
				if( sp <= 0.0 ) continue;
				for( int k = 0; k < nl; k++ ) C[k] = C[k] * sp;
			}
			// a directional light: irradiance pi C; a point light's fades (scene.h), as on surfaces
			const bool dir = light->getIdentity() == DIR_LIGHT;
			gmVector3 wi = dir ? light->getVector() : light->getVector() - p;
			double dist = wi.length();
			if( dist <= gmEPSILON ) continue;
			wi = wi / dist;
			if( dir ) dist = inf;
			shadowRay.set_dir( wi );
			gmVector3 tr( 1, 1, 1 );
			int panes;
			if( !fogReaches( shadowRay, gmEPSILON, dir ? inf : dist - gmEPSILON, time, tr, &panes, nl, lam, trK ) ) continue;
			if( thinShells ) for( int k = 0; k < nl; k++ ) C[k] = mul( C[k], trK[k] );
			const double f = phaseHG( dot( d, wi ), g );
			double kf = M_PI * f * mediaTr( p, wi, dist );
			if( !dir ) kf *= light->fade( dist );
			if( at.q > 0.0 ){		// mrt-203: lamp paths bring it too
				double unused;
				const double s = fogLampShare( at, p, wi, dist, dir ? p : light->getVector(), wi * -1.0, f, light->samplePdf( p, wi, dist ),
					lampDensity( light ), light, panes, time, unused );
				if( s >= 0.0 && lampCheck.on ) LampCheck::add( lampCheck.sample[3], mul( mul( C[0], at.check ), beer( at.in, dist, lam[0] ) ) * kf );
				if( s >= 0.0 ) kf *= s;
			}
			if( at.in ) for( int k = 0; k < nl; k++ ) C[k] = mul( C[k], beer( at.in, dist, lam[k] ) );		// mrt-203
			for( int k = 0; k < nl; k++ ) out[k] += C[k] * kf;
			continue;
		}
		// area light: one point, MIS with the phase function and the equi-angular draw
		double u, v, pd = 1.0;
		sample2D( depth, PSLOT_LIGHT + li, u, v );
		const double pe = fogLampPdf( light, at, pd );
		fogLampSample( light, at, p, d, g, u, v, last, time, pd, pe, false, nl, lam, out );
	}
	// one point on the emissive surfaces
	if( !emitters.empty() ){
		double u0, u1, u2, unused;
		sample2D( depth, PSLOT_EMIT_A, u1, u2 );
		sample2D( depth, PSLOT_EMIT_B, u0, unused );
		gmVector3 y, ny;
		double pA;
		surface_t* on = nullptr;
		gmVector3 E = sampleEmitter( p, u0, u1, u2, y, ny, pA, &on, time );
		gmVector3 wi = y - p;
		double dist = wi.length();
		if( dist > gmEPSILON ){
			wi = wi / dist;
			double cosY = -dot( ny, wi );		// one-sided: p must be in front
			if( cosY > 1e-6 && pA > 0.0 ){
				shadowRay.set_dir( wi );
				gmVector3 tr( 1, 1, 1 );
				int panes;
				if( fogReaches( shadowRay, gmEPSILON, dist * ( 1.0 - 1e-4 ) - gmEPSILON, time, tr, &panes, nl, lam, trK ) ){
					double pe = pA * dist * dist / cosY;
					double f = phaseHG( dot( d, wi ), g );
					double w = last ? 1.0 : pe / ( pe + f );
					bool shares = false;
					if( at.q > 0.0 ){		// mrt-203
						double unused2;
						const double s = fogLampShare( at, p, wi, dist, y, ny, f, pe, lampDensity( on, time ), nullptr, panes, time, unused2 );
						if( s >= 0.0 ) w = s;
						shares = s >= 0.0;
					}
					const double through = mediaTr( p, wi, dist );
					if( shares && lampCheck.on ) LampCheck::add( lampCheck.sample[2], mul( mul( mul( E, tr ), at.check ), beer( at.in, dist, lam[0] ) ) * ( f * through / pe ) );
					const gmVector3 e = E * ( f * through * w / pe );
					for( int k = 0; k < nl; k++ ){
						const gmVector3 c = at.in ? mul( e, beer( at.in, dist, lam[k] ) ) : e;		// (mrt-203)
						out[k] += thinShells ? mul( c, trK[k] ) : c;
					}
				}
			}
		}
	}
	// one direction on the environment, MIS with the phase function
	if( env ){
		double u, v, pe;
		sample2D( depth, PSLOT_ENV, u, v );
		gmVector3 wi;
		gmVector3 Le = env->sample( u, v, wi, pe );
		if( pe > 0.0 ){
			shadowRay.set_dir( wi );
			gmVector3 tr( 1, 1, 1 );
			int panes;
			if( fogReaches( shadowRay, gmEPSILON, inf, time, tr, &panes, nl, lam, trK ) ){
				double f = phaseHG( dot( d, wi ), g );
				double w = last ? 1.0 : pe / ( pe + f );
				bool shares = false;
				if( at.q > 0.0 && lamp.envShare > 0.0 ){		// mrt-203
					double unused2;
					const double s = fogLampShare( at, p, wi, inf, p, wi, f, env->pdf( wi ), -1.0, nullptr, panes, time, unused2 );
					if( s >= 0.0 ) w = s;
					shares = s >= 0.0;
				}
				const double through = mediaTr( p, wi, inf );
				if( shares && lampCheck.on ) LampCheck::add( lampCheck.sample[2], mul( mul( Le, tr ), at.check ) * ( f * through / pe ) );
				const gmVector3 e = Le * ( f * through * w / pe );
				for( int k = 0; k < nl; k++ ) out[k] += thinShells ? mul( e, trK[k] ) : e;
			}
		}
	}
}

///////////// the integrator ///////////////////////////////////////////////

// mrt-185: every kind of light in the scene, for spectral.h LampDraw. RGB light is all that
//  tracePath adds without lightAt, and the lamps without a spectrum
void Scene::buildLampDraw( void ){
	if( lampDraw && lampDraw->sources > 0 ) spectralClampScale *= lampDraw->sources / lampDraw->most;		// (built again: mray.cc, a merged run)
	lampDraw.reset();
	const bool eye = !settings.lampWavelengths;		// mrt-202: --even-sets alone shapes the eye's own draw
	if( !spectralOn || ( eye && !( spectral::evenSets && spectralLanes() > 1 ) ) ) return;
	std::vector<const spectral::Curve*> lamps;
	std::vector<const spectral::Fluorescence*> dyes;
	bool rgb = env != NULL;
	for( Light* l : lightsInScene ){
		if( l->getSpectrum() ) lamps.push_back( l->getSpectrum() );
		else rgb = true;
	}
	std::vector<spectral::Curve> gas;		// mrt-201: a glow's own spectrum (a fire's at its hottest; the cooler gas is redder, with light at every wavelength of it)
	for( const Volume& v : volumes ) if( v.emits ){
		if( v.bySpectrum() ) gas.push_back( v.curve() );
		else rgb = true;
	}
	for( const spectral::Curve& c : gas ) lamps.push_back( &c );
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
	const bool any = d->build( lamps, rgb, dyes, spectralLanes(), eye );
	if( eye && d->shape.empty() ){
		cerr << "path: --even-sets: no better shape of the eye's draw" << endl;
		return;
	}
	if( !any ){
		cerr << "path: lamp_wavelengths: no light at the camera's wavelengths; drawn from the eye's curves" << endl;
		return;
	}
	lampDraw = d;
	if( d->sources > 0 ) spectralClampScale *= d->most / d->sources;		// (1 without --even-sets)
	if( eye ) cerr << "path: wavelengths drawn from the eye's curves, shaped for sets of " << spectralLanes() << endl;
	else cerr << "path: wavelengths drawn from the lamps: " << d->sources << " kind(s) of light ("
		<< lamps.size() << " lamp(s) with a spectrum, " << ( rgb ? "RGB light" : "no RGB light" ) << ", " << dyes.size() << " dye(s)"
		<< ( dyes.empty() ? "" : spectral::dyeKinds() ? ", their light by what each takes in" : ", in equal parts (MRT_DYE_KINDS=0)" ) << ")" << endl;
	if( d->evenWas[1] > 0.0 ){
		auto range = []( const double* e ){ std::ostringstream o;  o << e[0];  if( e[1] > e[0] ) o << " to " << e[1] << " (by the light)";  return o.str(); };
		cerr << "path: a set of " << spectralLanes() << " wavelengths on grey is off its light, over its brightness, by " << range( d->evenIs );
		if( d->evenPart > 0.0 ) cerr << ", by the plain draw " << range( d->evenWas ) << "; " << d->evenPart << " of the shape found is taken, a wavelength is worth at most " << d->most << " times its light" << endl;
		else cerr << ": no better shape of their draw" << endl;
	}
}

double Scene::cameraWavelength( double u, gmVector3& beta ){
	if( lampDraw && settings.integrator == INTEGRATOR_PATH ) return lampDraw->wavelength( u, beta );
	if( spectralOn && settings.integrator == INTEGRATOR_PATH ) return spectral::cameraWavelength( u, beta );
	return spectrum::sampleWavelength( u, beta );
}

bool Scene::starSampled( surface_t* s, double time ){
	if( emitterPdfArea( s, time ) <= 0.0 ) return false;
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
	const bool e = stillEmitters(), t = !tracedLights.empty() && settings.lightSampling;
	return e && t ? 0.5 : e ? 1.0 : 0.0;
}
bool Scene::glareLamp( const gmVector3& o, double lambda, double u0, double u1, double u2,
		gmVector3& y, double& pdfW, gmVector3& Le, double time ){
	if( mediaOn || !glareLamps() ) return false;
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
		Le = mul( Le, beerFromEye( o, dist, lambda, time ) );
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
	Le = mul( Le, beerFromEye( o, dist, lambda, time ) );
	pdfW = ( 1.0 - pe ) / nT * pl;
	return true;
}

bool glareSky = false;
// a sun in the environment is a lamp like the others: a direction drawn by the map's light
bool Scene::glareSkyPoint( double u0, double u1, gmVector3& wi, double& pdfW, gmVector3& Le ) const {
	if( mediaOn || !glareSkyOn() ) return false;
	Le = env->sample( u0, u1, wi, pdfW );
	return pdfW > 0.0;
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
			Le = mul( Le, beerFromEye( o, t, lambda, time ) );
			pdfW = ( 1.0 - glareSelEmit() ) / tracedLights.size() * l->pdfToward( o, w, t );
			return pdfW > 0.0;
		}
	}
	if( !s && glareSkyOn() ){
		Le = env->Le( w );
		pdfW = env->pdf( w );
		return true;
	}
	if( !s || !starSampled( s ) ) return false;
	gmVector3 ng = hit.getNormal();
	ng.normalize();
	const double cosY = -dot( ng, w );
	if( !( cosY > 0.0 ) ) return false;		// the emitter's front by its geometric normal, as glareLamp
	Le = mul( s->getMaterial()->getEmission(), beerFromEye( o, tHit, lambda, time ) );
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
	mneeFlats.clear();
	mneeKept.clear();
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
	// may the chain keep the light by flat mirrors? Not where a pane may stand in the way (the chain ends there, a lamp path goes on), nor
	//  beside a photon map or with spectra, which lamp paths and the map divide in ways of their own
	auto convex = []( plane* f ){		// all turns one way, and once round: the pick's test and the chain's seed ask for it
		const int n = f->getNumVertices();
		const gmVector3 N = f->faceNormal();
		double turn = 0.0;
		int side = 0;
		for( int i = 0; i < n; i++ ){
			const gmVector3 a = f->corner( ( i + 1 ) % n ) - f->corner( i ), b = f->corner( ( i + 2 ) % n ) - f->corner( ( i + 1 ) % n );
			const double s = dot( cross( a, b ), N ), c = dot( a, b );
			if( fabs( s ) > 1e-12 * a.length() * b.length() ){
				if( side && ( s > 0.0 ) != ( side > 0 ) ) return false;
				side = s > 0.0 ? 1 : -1;
			}
			turn += atan2( s, c );
		}
		return n >= 3 && fabs( turn ) < 3.0 * M_PI;
	};
	auto flatFace = [&]( const AccelPrim& p ){
		plane* f = p.face >= 0 ? ( (polygon*)p.surf )->getFacePtr( p.face ) : NULL;
		return f && !f->getCornerNormals() && !p.surf->movesWithTime() && p.owner == p.surf && convex( f ); };
	const char* sw = getenv( "MRT_CHAIN_MIRRORS" );
	bool keeps = !( sw && sw[0] == '0' ) && !causticFallback && !spectralOn && !mediaOn && shells.empty() && settings.lightSampling;
	for( const AccelPrim& p : prims ) keeps = keeps && !p.owner->getMaterial()->isThinWalled();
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
		else if( mneeMirror( m ) || ( keeps && lampMirrorShare( p.owner ) && lampMirror( p.owner, settings.glossCone ) && flatFace( p ) ) ) mneeMirrors.push_back( p );
	}
	{
		static const size_t FLAT_MOST = 256;		// (each is asked at every matt point) in triangles, as the card has them
		// a surface's faces all or none, so that `is it a flat mirror` is asked of the surface
		std::map<surface_t*, int> faces;
		std::map<surface_t*, size_t> triangles;
		for( const AccelPrim& p : mneeMirrors ) if( flatFace( p ) ){ faces[p.surf]++;  triangles[p.surf] += ( (polygon*)p.surf )->getFacePtr( p.face )->getNumVertices() - 2; }
		size_t room = FLAT_MOST;
		std::map<surface_t*, bool> in;
		for( const AccelPrim& p : mneeMirrors ){
			auto it = faces.find( p.surf );
			if( it == faces.end() || in.count( p.surf ) ) continue;
			const bool whole = it->second == (int)( (polygon*)p.surf )->getNumFaces() && triangles[p.surf] <= room;
			in[p.surf] = whole;
			if( whole ) room -= triangles[p.surf];
			if( whole && keeps && lampMirrorShare( p.surf ) && lampMirror( p.surf, settings.glossCone ) ) mneeKept.push_back( p.surf );
		}
		std::sort( mneeKept.begin(), mneeKept.end(), std::less<surface_t*>() );
		std::vector<AccelPrim> rest;
		std::vector<AccelPrim> flat;
		for( const AccelPrim& p : mneeMirrors ){
			plane* f = p.face >= 0 ? ( (polygon*)p.surf )->getFacePtr( p.face ) : NULL;
			auto it = in.find( p.surf );
			if( it == in.end() || !it->second ){
				if( mneeMirror( p.owner->getMaterial() ) ) rest.push_back( p );		// (a faint one that is not kept: the bounce's and the lamp paths', as ever)
				continue;
			}
			FlatMirror a;
			const gmVector3 R = p.owner->getMaterial()->getReflect();
			a.R = p.owner->getMaterial()->isThinWalled() ? 0.1 : ( R[0] + R[1] + R[2] ) / 3.0;		// (a guess is enough: it moves noise alone)
			a.n = f->faceNormal();
			for( int i = 0; i < f->getNumVertices(); i++ ) a.corners.push_back( f->corner( i ) );
			a.q = a.corners[0];
			mneeFlats.push_back( a );  flat.push_back( p );
		}
		mneeMirrors = flat;
		mneeMirrors.insert( mneeMirrors.end(), rest.begin(), rest.end() );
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
		mneeFlats.clear();
		mneeKept.clear();
		mneeGlassCentres.clear();
		mneeGlassRadii.clear();
		mneeGlassObjs.clear();
		return;
	}
	mneeOn = true;
	cerr << "caustics: traced (SMS), " << glass << " glass/liquid prims (" << mneeGlassObjs.size() << " objects), " << mneeMirrors.size()
		<< " mirror prims, " << lights << " lights" << endl;
	if( !mneeKept.empty() ) cerr << "caustics: a lamp's light by " << mneeKept.size() << " surface(s) of flat mirrors is the chains' alone, not the lamp paths'" << endl;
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
	if( const long n = glassCut.exchange( 0 ) )
		cerr << "warning: " << n << " searches for the glasses round a point stopped at their 64th face: a glass whose far side lies behind it is not known there, and what it absorbs is missing" << endl;
}

void Scene::mneeReport( void ){
	if( !mneeOn || !smsEstimates ) return;
	cerr << "caustics: " << smsEstimates << " SMS estimates, " << (double)smsTrials / smsEstimates
		<< " trials each on average, " << smsCapped << " (" << 100.0 * smsCapped / smsEstimates
		<< "%) stopped at the cap of " << SMS_MAX_TRIALS << " (counted short: the only bias)" << endl;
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
		lamS = disperse( ul, lamFac );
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
			bool disp = false;		// through dispersive glass: at lamS
			GlassList in;			// mrt-203: the glasses it is in, from p's on
			if( from.in ) in = *from.in;
			for( int i = 0; i < k; i++ ){
				const gmVector3 a = i == 0 ? p : toG( vx[i - 1].p ), q = toG( vx[i].p );
				const gmVector3 b = i + 1 < k ? toG( vx[i + 1].p ) : yG;
				gmVector3 din = q - a, dout = b - q;
				const double lin = din.length(), lout = dout.length();
				if( !( lin > 0.0 && lout > 0.0 ) ) return zero;
				din = din / lin;  dout = dout / lout;
				if( in.n && ( vx[i].ior <= 0.0 || vx[i].entering ) ) T = mul( T, beer( in.top(), lin, lambda ) );
				const gmVector3 n = toG( vx[i].n );
				const double ci = dot( din, n ), co = dot( dout, n );
				if( vx[i].ior <= 0.0 ){
					if( !( ci * co < 0.0 ) ) return zero;		// a reflection stays on its side
					material* mm = tr.prim[i]->owner->getMaterial();
					// mrt-193, mrt-202: by its true face too, a sheet's (lamp::glassWay) and an opaque mirror's (tracePath `through`)
					if( !( mn::faceSide( vx[i].sh, vx[i].n, toD( din ) ) * mn::faceSide( vx[i].sh, vx[i].n, toD( dout ) ) < 0.0 ) ) return zero;
					gmVector3 R;
					if( mm->isThinWalled() )		// a sheet (mrt-108): its reflectance at this angle
						R = shellReflectance( tr.surf[i], mm, q, std::min( 1.0, fabs( ci ) ), time );
					else{
						R = mm->getReflect();
						for( int ch = 0; ch < 3; ch++ ) R[ch] = std::min( 1.0, std::max( 0.0, R[ch] ) );
					}
					if( spectralOn && lambda > 0.0 ) R = spectral::reflectance( R, lambda );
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
					gw = mn::roughG( vx[i], toD( -din ), toD( dout ), material::blurFacets );
					if( !( gw > 0.0 ) ) return zero;
					cosI = std::min( 1.0, -dot( din, toG( mn::roughM( vx[i] ) ) ) );
				}
				const double sin2T = eta * eta * std::max( 0.0, 1.0 - cosI * cosI );
				if( sin2T >= 1.0 ) return zero;		// total internal reflection
				T = T * ( ( 1.0 - fresnelDielectric( cosI, sqrt( 1.0 - sin2T ), eta ) ) * gw );
				if( !vx[i].entering ) T = mul( T, beer( tr.surf[i], lin, lambda ) );		// over the segment inside
				if( beerOn ){ if( vx[i].entering ) in.enter( tr.surf[i] );  else in.leave( tr.surf[i] ); }
			}
			if( in.n ) T = mul( T, beer( in.top(), dY, lambda ) );		// (the lamp is in there too)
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
			//  mrt-211: a pane's mirrored light too. Glass costs no bounce, so max_bounces is not asked (lampMirror)
			// by a flat mirror onto a wide surface: the chain's alone. By a faint one onto a narrow surface: no chain's
			const bool kept = k == 1 && !( vx[0].ior > 0.0 ) && flatMirror( tr.surf[0] );
			const bool mine = kept && from.wide && ( *from.wide )( w0 );
			if( kept && !mine && !mneeMirror( tr.surf[0]->getMaterial() ) ) return zero;
			// another lamp in the way stops a bounce and a lamp path, so it stops this (`geometry off` ones, as there, only for a lamp that a bounce can meet)
			if( mine ){
				const gmVector3 q = toG( vx[0].p );
				const double far1 = ( q - p ).length(), far2 = ( yG - q ).length();
				double tl;
				bool front;
				if( !tracedLights.empty() && nearestLight( p, w0, gmEPSILON, far1, tl, front ) ) return zero;
				if( area ) for( Light* l : lightsInScene )
					if( l->stops() && ( ( l->hitBy( p, w0, tl ) && tl < far1 && l->emitsToward( p ) )
							|| ( l != light && l->hitBy( q, ( yG - q ) / far2, tl ) && tl < far2 && l->emitsToward( q ) ) ) ) return zero;
			}
			if( !mine && lampShares && dot( w0, from.lampG ) > 0.0 && k <= lampK && ( vx[0].ior > 0.0 ? lamp.startsAt( tr.surf[k - 1] ) && ( k < 2 || lamp.passes( tr.surf[0] ) )
						: ( lampPane( tr.surf[0] ) || ( from.lampMirror && lampMirror( tr.surf[0], settings.glossCone ) ) ) && mirrorSides() )
					&& ( !from.shared || ( *from.shared )() ) )
				return zero;
			// the lamp images' points bring it, with the camera's bounce
			if( from.pts && light->isTraced() && ( vx[0].ior > 0.0 || mirrorSides() ) ){
				bool by = true, mirrors = false;		// (a mirror needs a bounce left, as on a lamp path)
				for( int i = 0; i < k; i++ ) mirrors = mirrors || !( vx[i].ior > 0.0 );
				for( int i = 0; i < k; i++ ) by = by && ( vx[i].ior > 0.0 ? lampGlass( tr.surf[i] ) : lampMirrorShare( tr.surf[i] ) && lampImagePasses( tr.surf[i] ) );
				if( by && ( *from.pts )( w0, k, mirrors ) ) return zero;
			}
			const gmVector3 f = evalF( w0 );
			if( f[0] + f[1] + f[2] <= 0.0 ) return zero;
			const gmVector3 C = lightAt( light, lambda, lambda ) * sp;
			// area: Le / p_A(y) = Le A. A point light: its intensity (scene.h)
			const double g = area ? M_PI / light->solidAngle( xk ) * lightArea : M_PI * light->strength();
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
			// a flat face by the light that the lamp's image in it would bring, none where the image is not in the face: no chain is
			//  there. The others blindly, half of the picks if there are both. K: 1 / the pick's chance
			const int nFlat = (int)mneeFlats.size(), nRest = (int)mneeMirrors.size() - nFlat;
			thread_local std::vector<double> upTo;
			upTo.assign( nFlat, 0.0 );
			double all = 0.0;
			for( int i = 0; i < nFlat; i++ ){
				const FlatMirror& a = mneeFlats[i];
				const double hp = dot( p - a.q, a.n ), hy = dot( yG - a.q, a.n );
				if( hp * hy > 0.0 ){
					const gmVector3 e = yG - a.n * ( 2.0 * hy ) - p, at = p + e * ( hp / ( hp + hy ) );
					bool in = true;
					int side = 0;
					const int nc = (int)a.corners.size();
					for( int c = 0; c < nc && in; c++ ){		// (a hair wide: the solver says what is on it)
						const gmVector3 edge = a.corners[( c + 1 ) % nc] - a.corners[c];
						const double t = dot( cross( edge, at - a.corners[c] ), a.n ), slack = 1e-6 * edge.lengthSquared();
						if( fabs( t ) <= slack ) continue;
						if( side && ( t > 0.0 ) != ( side > 0 ) ) in = false;
						side = t > 0.0 ? 1 : -1;
					}
					const double d2 = e.lengthSquared();
					if( in && d2 > 0.0 ) all += a.R * std::max( 0.05, fabs( dot( from.ns, e ) ) / sqrt( d2 ) ) / d2;
				}
				upTo[i] = all;
			}
			const double pRest = nRest ? all > 0.0 ? 0.5 : 1.0 : 0.0;
			int pick = -1;
			double K = 0.0;
			if( um < pRest ){
				pick = nFlat + std::min( nRest - 1, (int)( um / pRest * nRest ) );
				K = nRest / pRest;
			}
			else if( all > 0.0 ){
				const double x = ( um - pRest ) / ( 1.0 - pRest ) * all;
				pick = 0;
				while( pick < nFlat - 1 && !( upTo[pick] > x ) ) pick++;
				while( pick > 0 && !( upTo[pick] > upTo[pick - 1] ) ) pick--;		// (never one of no chance)
				K = all / ( ( 1.0 - pRest ) * ( upTo[pick] - ( pick ? upTo[pick - 1] : 0.0 ) ) );
			}
			if( pick < 0 ) continue;
			const AccelPrim& P = mneeMirrors[pick];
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
						sum += c * ( K * L );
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
				sum += contrib( vx, 1, t ) * K;
			}
		}
	}
	return sum;
}

gmVector3 Scene::tracePath( ray_t& camRay, double time, double camLambda, const gmVector3* camBeta, gmVector3* camSplit,
		gmVector3* camDirect, double* camDirectPdf, const PathLanes* camLanes, StarLamp* camLamp ){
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
	//  layered materials) the others end and the hero goes on alone. Past a dye's re-emission each goes on at a
	//  source wavelength of its own (mrt-202)
	int nA = 1;
	int hero0 = 0;		// mrt-201: lane k is the pass's wavelength number ( hero0 + k ) % spectralLanes()
	double lam[PathLanes::N] = { 0, 0, 0, 0 }, cw[PathLanes::N] = { 1, 1, 1, 1 };
	gmVector3 bet[PathLanes::N];
	double& lambda = lam[0];
	gmVector3& beta = bet[0];
	beta = gmVector3( 1.0, 1.0, 1.0 );
	double lone = 1.0;		// mrt-202: what the hero counts once it is alone (lamp_draw.h loneLane)
	// mrt-185: with the wavelengths drawn from the lamps, what takes the draw's own factor out of
	//  each lane's throughput again (spectral.h LampDraw::plain), for what judges a path by it
	const spectral::LampDraw* const draw = lampDraw.get();
	double plain[PathLanes::N] = { 1, 1, 1, 1 };
	auto terminateSecondary = [&](){
		if( nA > 1 && lone != 1.0 ){ beta = beta * lone;  plain[0] /= lone; }
		nA = 1;
	};
	// the hero for what counts it alone, whatever the others do after: light by traced caustics (one wavelength's way), the checks
	auto heroBeta = [&](){ return nA > 1 ? bet[0] * lone : bet[0]; };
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
	auto leastAt = [&]( int depth ){ return mrt::split::ends<double>( depth, false, material::longLives ); };		// (at no glass or mirror)
	auto roulette = [&]( double c2, double least ){		// least: of the paths that end (glass_split.h ends)
		const double mx = max3( meanBeta() );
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
		if( !( I > 0.0 ) ) return roulette( c2, leastAt( depth ) );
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
		const double surv = std::max( r, std::min( 1.0 - leastAt( depth ), mx ) );
		if( c2 < 1.0 - surv ) return true;
		for( int k = 0; k < nA; k++ ) bet[k] = bet[k] / surv;
		return false;
	};
	// mrt-203, Beer's law (scene.h GlassList): the glasses the path is in
	GlassList inside;
	if( beerOn ) glassAroundEye( camRay.get_origin(), time, inside );
	// is the gas's glow, one RGB sum for all lanes elsewhere, each lane's own here?
	auto glowByLane = [&](){ return spectralOn && lambda > 0.0 && inside.n > 0; };
	// mrt-167, `aim_at_glow`: the rays at the glowing gas wait until the path has ended, so that
	//  those that can bring next to nothing beside its light are mostly not traced (glow::keep).
	//  Its light must be counted where it is found in a training pass (gRec), a spectral scene, and
	//  on hair (the strand's own segment is skipped only there): those go at once, as does the
	//  oldest one where too many wait. f: throughput x f cos; pdfB: the bounce's density that way (0:
	//  none follows)
	//  mrt-203: s, r: lamp paths bring this light too (s 0: no): s times the ray's density is lamp::sampledRatio, r lamp::ratio
	//  (mrt-211: room: FogAt's) in, lc: the glass p stands in, and the wavelength of its colour (Scene::volumeGlow)
	struct GlowRay { gmVector3 p, wi, f; double pdfB, est; int depth; double s, r; int room; surface_t* in; double lc; };
	enum { GLOW_WAIT = 8 };
	GlowRay glowWait[GLOW_WAIT];
	int numGlow = 0;
	//  by: a spectral scene's f, by wavelength (lam, and in G the throughput x f cos there); r.f is then only a measure
	auto sendGlow = [&]( const GlowRay& r, const GlowLanes* by ){
		const double q = mrt::glow::keep( r.est, mean3( L ) );
		if( q < 1.0 && randDouble() >= q ) return;
		const double pA = glowPdf( glowGrids, r.p, r.wi );
		if( !( pA > 0.0 ) ) return;
		const double alone = 1.0 / ( pA + r.pdfB ), shared = r.s > 0.0 ? r.s / ( 1.0 + r.s * pA + r.r ) : alone;
		gmVector3 lit;
		if( by ){
			GlowLanes at;
			for( int k = 0; k < by->n; k++ ) at.add( by->lam[k], gmVector3() );
			glowToward( r.p, r.wi, time, shared / alone, r.room, r.in, r.lc, &at );
			for( int k = 0; k < by->n; k++ ) lit += mul( by->G[k], at.G[k] );
		}
		else lit = mul( r.f, glowToward( r.p, r.wi, time, shared / alone, r.room, r.in, r.lc ) );
		if( finds::on ) finds::mark( finds::Way(), finds::OTHER, r.s > 0.0 );
		if( lampCheck.on && r.s > 0.0 ) LampCheck::add( lampCheck.sample[4], lit * ( alone / ( shared * q * pA ) ) );
		addRadiance( L, lit * ( alone / q ), r.depth, clampMax );
	};
	const bool glowNow = spectralOn || camSplit || ( guide && guideRecord );
	auto aimGlow = [&]( const gmVector3& p, const gmVector3& wi, const gmVector3& f, double pdfB, int depth, double s, double ratio, int room, bool now = false, double lc = 0.0, const GlowLanes* by = nullptr ){
		const GlowRay r = { p, wi, f, pdfB, mean3( f ) * glowReach( glowGrids, p ), depth, s, ratio, room, inside.top(), lc };
		if( now || glowNow ){ sendGlow( r, by );  return; }		// (glowNow: always in a spectral scene)
		if( numGlow == GLOW_WAIT ){
			sendGlow( glowWait[0], nullptr );
			for( int i = 1; i < GLOW_WAIT; i++ ) glowWait[i - 1] = glowWait[i];
			numGlow--;
		}
		glowWait[numGlow++] = r;
	};
	ray_t ray = camRay;
	bool specular = true;		// the last bounce was a mirror / glass (the camera counts)
	bool eyeClear = true;		// mrt-206, Scene::fireOnce: from the eye to this ray sharp mirrors and glass alone
	double pdfPrev = 0.0;		// solid-angle pdf the last bounce was sampled with (specular: 0, or a rough mirror's, roughMirror, or rough glass's)
	gmVector3 pPrev = ray.get_origin();
	// thin-walled sheets (thin_film.h): the distance crossed since pPrev through
	//  them, and how many the path has crossed (each took a `depth`)
	//  (mrt-211: shellRun: how many since pPrev)
	double tShell = 0.0;
	int shellHops = 0, shellRun = 0;
	// tone mapped: surface and background colours are decoded from sRGB (see the top).
	//  Light colours and `emission` are intensities and stay as written.
	const bool linear = settings.tonemap != TONEMAP_NONE;
	auto toLinear = [&]( const gmVector3& c ){ return linear ? tonemap::srgbDecode( c ) : c; };
	// fog: sigma_t, and the albedo (a colour, decoded like a material's)
	const double sigmaT = fogOn ? settings.fogDensity : 0.0;
	const gmVector3 fogAlbedo = toLinear( settings.fogColor );
	bool prevFog = false;		// the last vertex was a scattering in the fog
	FogAt prevAt;				// ... and where on its ray
	bool prevRough = false;		// ... a rough mirror that took light samples (roughMirror)
	// mrt-193: ... the path's x1, its first surface that is no sharp glass and no sharp mirror share (none of
	//  the camera's bounces before it: bounces 0 there, 1 after its own)
	bool prevX1 = false;
	// the light samples a vertex took of an area light: its shadow_samples at x1, seen directly as before,
	//  and since mrt-193 through glass or by a sharp mirror share too. There the lamp straight onto x1 is the
	//  light samples' and the bounce's alone (no lamp path keeps that hit), and with one sample the bounce
	//  kept a weight of 0.1 to 0.4 on the wine's table close under the window, seen through the glass: dots
	//  (MEASURED, mrt-193). Balance heuristic with nL samples (Veach and Guibas 1995)
	auto lampSamples = [&]( Light* l, bool first, bool rough ){
		const int n = first ? l->gridN() * l->gridN() : 1;
		return rough ? roughLightSamples( n ) : n;
	};
	// caustic photon map: looked up at the first diffuse vertex; from a diffuse
	//  bounce there, light reached through glass or a mirror is the map's
	bool causticLooked = false, causticCovered = false;
	// mrt-108, causticFallback: the covered chain met a photonFallbackCaster (only
	//  such light is in the map then)
	//  mrt-207: causticOnly: one that lamp paths refuse too. Else the light is theirs and the bounce's, but from a lamp that
	//  they do not start from (pA 0, lampDensity)
	bool causticFb = false, causticOnly = false;
	auto causticDropAs = [&]( double pA, bool covered, bool fb, bool only ){ return covered && ( !causticFallback || only || ( fb && !( pA > 0.0 ) ) ); };
	auto causticDrop = [&]( double pA ){ return specular && causticDropAs( pA, causticCovered, causticFb, causticOnly ); };
	// traced caustics (MNEE): from a diffuse bounce at a vertex that solved the
	//  chains (mneeHere), the light reached through exactly such a chain is theirs:
	//  tracked while the path follows one (mneeLen vertices so far, mneeR a mirror).
	//  mrt-156: if the solver took it (mneeTakes), from where it began (mneeFrom) through
	//  the glass it met first; else it stays the bounce's, clamped as the solver's would be
	// mrt-160, paths from the lamps (lamp_paths.h): may one make this path too, so far?
	//  q > 0: yes: the density of its first vertex, seen directly, which scattered
	//  as matt; glass: the last vertex is glass they aim at. first: no vertex yet
	//  mrt-180, lamp paths everywhere: glass: or a sharp mirror; deep: the last vertex is matt, glossy
	//  or wax and not the first; cosI, dens: there, the bounce's cosine and density (sampledRatio);
	//  q holds lamp::tilt of every surface the path has left since
	//  mrt-212 (surface.h narrowness): cls: the class of the surface that collects this path's lamp paths so far; 0: it is wide, or there
	//  is none, and no later one can. later: that surface is not x1 (its density is far.seen, as where x1 was merged at)
	//  foggy: every surface so far lets the fog and the volumes behind it collect (fogTakes): they do where this path scatters next
	struct LampTrack { bool first = true, glass = false, deep = false, later = false, foggy = false;  int cls = 0;  double q = 0.0, cosI = 0.0, dens = 1.0;
		bool seen( void ) const { return first; } } lt;
	// mrt-212 (gpu/shared/near_join.h): x1, the path's first point, is joined to lit places; k: from(), what the next point needs of it
	struct NearFrom { double k = 0.0;  gmVector3 x1; } near;
	auto nearHere = [&](){ return near.k > 0.0 && pPrev[0] == near.x1[0] && pPrev[1] == near.x1[1] && pPrev[2] == near.x1[2]; };		// (the last vertex is x1)
	// where lt.seen(): the density of the camera's paths at p, true normal n on their side
	auto lampSeenAt = [&]( const gmVector3& p, const gmVector3& n ){
		LampCam moved;		// (mrt-209: the camera at this path's time)
		//  (mrt-211: from pPrev, the camera's or the lens's point, not from a pane passed on the way)
		const double seen = mrt::lamp::seenFrom( camMotion.camAt( lamp.cam, time, moved ), toD( pPrev ), toD( p ), toD( n ) );
		return fogOn ? seen * lampTr( pPrev, ray.get_dir_norm(), ( p - pPrev ).length() ) : seen;		// mrt-203
	};
	lt.first = lamp.on;
	// the second look (merge.h). on: the path left x1 wide, len ago, and looks at a matt x2 at least `least` away; done: it
	//  has, and what no light sample can bring has its weight from there: times ratio, the density at x2 over the one at x1
	struct Second { bool on = false, done = false;  double len = 0.0, least = 0.0, ratio = 1.0; } x2;
	// or was its first vertex D seen through glass? eyeLen: the glass surfaces from the camera on,
	//  nothing else yet (-1: something else); for merging (merge.h) and lamp_image.h (the lamp itself,
	//  seen so). far: D was merged at, and lt.q lacks the density of the camera's paths there: far.seen,
	//  1 / (pi rad^2)
	int eyeLen = lampImages.on || merges.on || merges.tagPixels ? 0 : -1;
	// mrt-193 (merge.h): eyeDist: the path's length through that glass, up to its last surface;
	//  behind: the first surface that is no glass was seen through glass (the tags)
	//  eyeMirror: one of those surfaces was no glass but a sharp mirror share (a grape's 7%), which is glass
	//  to the look: the lamp paths' hits are merged at the first surface after it too. The paper's own rule
	//  (Georgiev, "Implementing Vertex Connection and Merging", 5.4): of a mixture the sharp part is followed
	//  with its chance and the rest "is still stored and used for connection and merging". The chance is in
	//  the camera's path up to here, which every maker of the path shares, so no weight changes.
	//  behindM: `behind`, by way of such a share
	//  mrt-212: and on past narrow surfaces, while lt.cls is over 0
	double eyeDist = 0.0;
	//  mirrorSince: a sharp mirror share was followed since the last surface's bounce (the unweighted check counts
	//  what only glass lies behind, as the lamp paths' `onlyGlass` does)
	bool behind = false, eyeMirror = false, behindM = false, mirrorSince = false;
	//  waxBounce (the check of the look where a walk comes out, below): the last bounce that was no glass's left the exit
	//  of a walk that went in where a look was made through glass alone
	bool waxBounce = false;
	finds::Way ways;		// --heavy-check: the surfaces that the path has left (finds.h), and its next find: at a surface of the kind `here` (END: at none)
	auto mark = [&]( int here, finds::Maker by, bool shared ){ if( finds::on ) finds::mark( here ? ways.with( here ) : ways, by, shared ); };
	// (lamp_learn.h) light v, weighed, that came to p from along wi, and that lamp paths bring too, with this share of the weight
	const double sampleIs = pixSamp.share * pixSamp.glareW;
	auto learnKept = [&]( const learn::Start& at, double v, double share ){
		const double kept = std::min( 1.0, share / learn::WEAK );
		if( kept < 1.0 && !( randDouble() < kept ) ) return;
		learn::own( at, pixSamp.pixel, v * sampleIs, share, 1.0 / kept );
	};
	// ... from the sky or a sun
	auto learnOwn = [&]( const gmVector3& p, const gmVector3& wi, bool sun, double v, double share ){
		learnKept( learn::startAt( p, -wi, lamp.pdfAcross( toD( p ), toD( -wi ), sun ), sun ? learn::SUN : learn::SKY ), v, share );
	};
	// ... from `away`, a lamp or gas; base: the density by which a path leaves it that is not aimed
	auto learnNear = [&]( const gmVector3& p, const gmVector3& wi, double away, double base, double v, double share ){
		if( away > 0.0 ) learnKept( learn::startAt( p, -wi, lamp.aimedPdf( toD( p + wi * away ), toD( -wi ), base ), learn::NEAR, away, base ), v, share );
	};
	auto leaves = [&]( int letter ){ if( finds::on ) ways.add( letter ); };
	bool eyeLobe = false;		// its last surface was a narrow rough mirror share: what is met straight from there is no point's find (lamp_image.h)
	double eyeK = 1.0;		// camera paths that keep to it, expected (glass_split.h along)
	//  ptsLen: eyeLen's follower once the points' way has gone on by a body's narrow lobe (-1: it has not): eyeT, eyeK, eyeKept go on with
	//  it, but the looks do not, for eyeLen ends there. ptsE: straight from such a lobe, the light samples taken there over a sample's
	//  density, as lamp_image.cc bodyOn's e; ptsP: points a pixel in the path's marked cell (-1: not asked yet; 0: not marked, all as without points)
	int ptsLen = -1;
	double ptsE = 0.0, ptsP = -1.0;
	auto ptsMarked = [&](){ if( ptsP < 0.0 ) ptsP = lampImageMarked( camRay.get_origin(), camRay.get_dir_norm(), time );  return ptsP; };
	//  mrt-193: past a sharp mirror share too (lamp_image.h alongMirror); 0: by one that no point of the lamp images goes by
	//  mrt-211: the light it lets through, as the lamp images' points have it (glassWays): each surface's share, the glass's
	//  absorption, the mirrors' reflectance. Not worked back from the throughput: where the list of branches is full the path
	//  takes one way by its share, and its throughput is then no longer eyeT / eyeK. Both weights must read the same two numbers
	//  (mrt-203: eyeKept: its brightest channel as it left the last surface, by which the points were kept, lamp_image.h Way::p:
	//  the glass that the lamp itself stands in takes from eyeT after that)
	gmVector3 eyeT( 1.0, 1.0, 1.0 );
	double eyeKept = 1.0;
	auto eyeMost = [&](){ return eyeKept; };
	// mrt-202: the name of the way so far, through sheets and clear glass alone (lamp_thin.h); 0: by something else, or no marks
	mrt::thin::Code eyeCode = lampThin.on ? mrt::thin::START : 0;
	// mrt-203: eyeT is without the colour weight of the path's wavelength, `colour`, from its first dispersive glass on (glass_split.h strongest)
	gmVector3 colour( 1.0, 1.0, 1.0 );
	//  (lamp.disperses: false behind a lens or diffraction that gives the path its wavelength: no point goes by such glass there)
	auto eyeLit = [&](){ return lamp.disperses && !spectralOn && lambda > 0.0 ? eyeT[mrt::split::strongest( colour[0], colour[1], colour[2] )] : max3( eyeT ); };
	auto ptsShare = [&]( double k, double e, double kept, double own ){ return lampImages.n * own / ( lampImages.n * ( k + e ) + ptsMarked() * lampimage::share( kept ) ); };
	// the weight of the bounce that finds a lamp, the sky or a glowing surface by such a way (pl: the light samples' density there); under 0: it is no such way
	auto ptsFind = [&]( double pl ){ return ptsLen > 0 && eyeK > 0.0 && !eyeLobe && ptsMarked() > 0.0 ? ptsShare( eyeK, ptsE * pl, eyeKept, eyeK ) : -1.0; };
	auto eyeW = [&](){ return eyeK > 0.0 ? max3( lambda > 0.0 ? mul( eyeT, colour ) : eyeT ) / eyeK : 0.0; };		// the throughput of a branch that keeps to it
	// mrt-203, Beer's law in glass g (null: none) over a stretch of length t; beerAll: one that does not end at a glass's face from inside
	auto beerIn = [&]( surface_t* g, double t ){
		if( !g ) return;
		for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], beer( g, t, lam[k] ) );
		if( eyeLen >= 0 || ptsLen >= 0 ) eyeT = mul( eyeT, beer( g, t, 0.0 ) );		// (mrt-211; RGB, with spectra too: lamp_image.h Way)
	};
	auto beerAll = [&]( double t ){ beerIn( inside.top(), t ); };
	struct FarSeen { bool on = false, mirror = false;  double seen = 0.0; } far;
	auto farSeen = [&]() -> double { return far.seen; };
	std::function<bool()> farShared;
	if( merges.on ) farShared = [&](){ return farSeen() > 0.0; };
	// the path tracer's share of lamp light from y, met along d past such a glass (1: all of it)
	auto lampShared = [&](){ return lt.q > 0.0 && ( specular ? lt.glass : lt.deep ) && ( !far.on || farSeen() > 0.0 ); };
	// mrt-212 (merge.h byBounceN): a bounce found light v that lamp paths merged at a later surface than x1 bring too
	auto foundLater = [&]( const gmVector3& v ){ if( lt.later && merges.on ) merge::Store::add( merges.byBounceN, mean3( v ) ); };
	double nearOwn = 0.0, nearBase = 0.0;		// (lamp_learn.h) by these two: the lamp paths' share of the weight, and learnNear's base
	auto lampWeight = [&]( gmVector3 y, gmVector3 ny, double pA, Light* l ){
		if( l ) l->lampLeaves( pPrev, ray.get_dir_norm(), y, ny );		// mrt-206
		const double cosL = -dot( ny, ray.get_dir_norm() );
		nearOwn = 0.0;
		if( !( pA > 0.0 && cosL > 0.0 ) ) return 1.0;
		const double w = 1.0 / ( 1.0 + lamp.weight( toD( y ), toD( -ray.get_dir_norm() ), cosL, pA, ( far.on ? lt.q * farSeen() : lt.q ) * ( x2.done ? x2.ratio : 1.0 ), l ) );
		if( learn::here ) nearOwn = 1.0 - w, nearBase = lamp.freePdf( toD( -ray.get_dir_norm() ), cosL, l );
		return w;
	};
	// mrt-180: the same after a bounce that is not a mirror's: the light samples (density pl) share too. mrt-203: after one
	//  in the fog also the equi-angular draw about light l; and what the fog lets by to the lamp, dist away
	//  (mrt-211: everything here is from pPrev, the last vertex: a thin-walled sheet passed since then is none)
	auto lampSampledAt = [&]( double pl, double dist, Light* l ){
		const double s = mrt::lamp::sampledRatio( pl, lt.cosI, fogOn ? lt.dens * lampTr( pPrev, ray.get_dir_norm(), dist ) : lt.dens );
		return l && prevFog && prevAt.on ? s * ( 1.0 + fogLampOver( l, prevAt.from, prevAt.d, prevAt.before + prevAt.t, prevAt.med ) ) : s;
	};
	// mrt-207: this ray left a rough mirror share where light samples were taken for it: `specular`, but they have a part.
	//  mrt-212: or rough glass, which always takes them (frostLit, below)
	auto roughBounce = [&](){ return specular && pdfPrev > 0.0; };
	auto lampWeight3 = [&]( gmVector3 y, gmVector3 ny, double pA, double pl, double w, Light* l ){
		const double way = ( y - pPrev ).length();
		if( l ) l->lampLeaves( pPrev, ray.get_dir_norm(), y, ny );		// mrt-206
		const double cosL = -dot( ny, ray.get_dir_norm() );
		nearOwn = 0.0;
		if( !( pA > 0.0 && cosL > 0.0 ) ) return w;
		const double s = lampSampledAt( pl, way, l ), r = lamp.weight( toD( y ), toD( -ray.get_dir_norm() ), cosL, pA, far.on ? lt.q * farSeen() : lt.q, l );
		if( learn::here ) nearOwn = mrt::lamp::share( r, 1.0 + s ), nearBase = lamp.freePdf( toD( -ray.get_dir_norm() ), cosL, l );
		return 1.0 / ( 1.0 + s + r );
	};
	auto gasAway = [&]( const gmVector3& p, const gmVector3& w ){ double pw, mean = 0.0;  lamp.gasLine( toD( p ), toD( w ), pw, mean );  return mean; };
	// mrt-203: the glow that this ray meets, up to tl: lamp paths start in the gas too. w: its weight without them; G: with the throughput
	auto glowWeight = [&]( double w, const gmVector3& G ){
		if( !( lamp.gasShare > 0.0 && lampShared() ) ) return w;
		const gmVector3 d = ray.get_dir_norm();
		const double r = gasRatio( pPrev, d, far.on ? lt.q * farSeen() : lt.q );
		if( !( r > 0.0 ) ) return w;
		if( lampCheck.on ) LampCheck::add( lampCheck.bounce[specular ? 1 : 4], G );
		foundLater( G );
		const double all = 1.0 / ( 1.0 + ( specular || glowGrids.empty() ? 0.0 : mrt::lamp::sampledRatio( glowPdf( glowGrids, pPrev, d ), lt.cosI, lt.dens ) ) + r );
		if( learn::here ) learnNear( pPrev, d, gasAway( pPrev, d ), mrt::lamp::pointPdf( 0.0, -1.0 ), mean3( G ) * all, mrt::lamp::share( r, 1.0 / all - r ) );
		return all;
	};
	auto lampNormal = []( Light* l, const gmVector3& from, const gmVector3& y ){
		gmVector3 ny = l->isRect() ? l->sampleNormal( from ) : y - l->getVector();
		ny.normalize();
		return ny;
	};
	bool mneeTrack = false, mneeR = false;
	bool mneeWide = false, mneeFlat = false, mneeFaint = false;		// it began at a surface wide for it (lampChainAt); its mirror is flat (flatMirror), and too faint for a chain otherwise
	int mneeLen = 0;
	MneeFrom mneeFrom;
	surface_t* mneeSurf = NULL;
	auto mneeTook = [&]( Light* l, const gmVector3& y, surface_t* met ){		// (met: the glass it met first)
		if( mneeR ) return true;
		for( size_t j = 0; j < mneeGlassObjs.size(); j++ )
			if( mneeGlassObjs[j] == met ) return mneeTakes( l, mneeFrom, y, (int)j );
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
	if( camLamp ) camLamp->pdfA = 0.0;
	if( camLanes && camLanes->n > 1 ){		// the traced camera's, several (mrt-102)
		nA = camLanes->n;
		for( int k = 0; k < nA; k++ ){
			lam[k] = camLanes->lam[k];  bet[k] = camLanes->beta[k];  cw[k] = camLanes->cw[k]; }
		lone = camLanes->lone;
		hero0 = camLanes->hero0;
	}
	else if( camLambda > 0.0 ){		// the traced camera's (mrt-76)
		lambda = camLambda;
		beta = *camBeta;
		if( camLanes ) hero0 = camLanes->hero0;
	}
	else if( spectralOn ){
		double ul, vl;
		sample2D( 0, PSLOT_LAMBDA, ul, vl );
		nA = spectralLanes();
		const bool shaped = nA > 1 && loneShaped();
		if( shaped ){		// mrt-202: the hero picked as if its wavelength were drawn without the shape (vl: its place in the set, as below)
			double often[PathLanes::N];
			const double u0 = passU >= 0.0 ? passU : pixSamp.stratify ? ul / nA : fmod( ul, 1.0 / nA );
			ul = loneU( u0, vl, often );
			hero0 = std::min( nA - 1, (int)( ( ul - u0 ) * nA + 0.5 ) );
			lone = 1.0 / often[0];
		}
		// mrt-106: with lanes, stratify the lanes' offset, not the hero's quarter
		else if( nA > 1 && pixSamp.stratify ) ul = optics::heroStratU( ul, vl );
		// mrt-201: merging: the pass's set, its lamp paths' too (merge.h passWavelengths). Which of the set is
		//  the hero is each sample's own pick: a path that goes on with its hero alone (a dye, wax, dispersive
		//  glass) must find every wavelength there, and the pass's u is in the first quarter only
		if( passU >= 0.0 && !shaped ){
			hero0 = std::min( nA - 1, (int)( vl * nA ) );
			ul = optics::heroU( passU, hero0 );
		}
		lambda = cameraWavelength( ul, beta );
		// mrt-102: the others at u + k / n (camera_optics.h heroU), each an equal share
		for( int k = 1; k < nA; k++ )
			lam[k] = cameraWavelength( passU >= 0.0 ? optics::heroU( passU, ( hero0 + k ) % nA ) : optics::heroU( ul, k ), bet[k] );
		if( nA > 1 )
			for( int k = 0; k < nA; k++ ) cw[k] = 1.0 / nA;
	}
	if( draw ) for( int k = 0; k < nA; k++ ) plain[k] = draw->plain( lam[k] );
	if( camLanes && nA == 1 ) plain[0] /= camLanes->lone;		// mrt-202: (one from the start: its weight, loneLane's, is in its throughput)
	// mrt-203: a merged hit's light, with the pass's colour weight where this path has not taken it
	auto lightOf = [&]( const merge::Hit& h ){
		const gmVector3 P( h.power[0], h.power[1], h.power[2] );
		return mrt::merge::owesColour( h.coloured, lambda > 0.0 ) ? mul( P, passColour ) : P;
	};
	// mrt-118 path guiding (guiding.h): gSamp, the trained SD-tree a bounce may be aimed
	//  by (null: guiding off, or no pass yet); gRec, a training pass: each non-specular
	//  surface bounce is noted (where, which way, its pdf, the throughput after it, L so
	//  far) and at the end gets the radiance that came back through it
	const guiding::SDTree* gSamp = ( guide && guide->ready() ) ? guide : nullptr;
	const bool gRec = guide && guideRecord;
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
		double lam[PathLanes::N], plain[PathLanes::N], tShell, pdfPrev;		// (lam, plain: a dye further on changes them, mrt-202. pdfPrev: mrt-212, rough glass's: a pane is no vertex)
		int nA, depth, shellHops, shellRun;
		bool splitDone, causticLooked, eyeMirror, mirrorSince, first, glass, foggy, eyeClear;		// (first, glass, q: LampTrack's: a pane is no vertex, and past wide rough glass q goes on)
		double q;
		int cls;		// (LampTrack's: past wide rough glass)
		uint64_t name;
		int eyeLen;
		double eyeK, eyeDist;
		mrt::thin::Code eyeCode;
		GlassList inside;
		gmVector3 eyeT, colour;
		double eyeKept;
		finds::Way ways;
	};
	static thread_local Branch waiting[mrt::split::MAX_WAITING];
	gmVector3 walked( 1, 1, 1 );		// the T of the walks under wax and skin this path has made, multiplied (sss_walk.h's v)
	int numWaiting = 0, firstDepth = 0;
	bool splitting = false;		// this path has come to glass that way
	pixSamp.branch = 0;
	auto branchNow = [&]( int depth ) -> Branch {
		Branch b;
		b.ray = ray;  b.pPrev = pPrev;  b.tShell = tShell;  b.pdfPrev = pdfPrev;
		b.nA = nA;  b.depth = depth;  b.shellHops = shellHops;  b.shellRun = shellRun;  b.splitDone = splitDone;
		b.causticLooked = causticLooked;  b.name = pixSamp.branch;
		b.first = lt.first;  b.glass = lt.glass;  b.q = lt.q;  b.cls = lt.cls;  b.foggy = lt.foggy;
		b.eyeLen = eyeLen;  b.eyeK = eyeK;  b.eyeDist = eyeDist;  b.eyeMirror = eyeMirror;  b.mirrorSince = mirrorSince;
		if( beerOn ) b.inside = inside;
		b.eyeCode = eyeCode;  b.eyeClear = eyeClear;
		b.ways = ways;
		b.eyeT = eyeT;  b.eyeKept = eyeKept;  b.colour = colour;
		for( int k = 0; k < nA; k++ ){ b.bet[k] = bet[k];  b.lam[k] = lam[k];  b.plain[k] = plain[k]; }
		return b;
	};
	// mrt-212: the path left glass, rough (its light samples have a part in what it finds next) with density pb, or smooth: 0
	auto frostLeft = [&]( double pb ){ pdfPrev = pb;  lt.cosI = 1.0;  lt.dens = M_PI * pb;  prevX1 = prevRough = false; };
	auto take = [&]( const Branch& b ){
		ray = b.ray;  pPrev = b.pPrev;  tShell = b.tShell;
		nA = b.nA;  shellHops = b.shellHops;  shellRun = b.shellRun;  splitDone = b.splitDone;
		causticLooked = b.causticLooked;  pixSamp.branch = b.name;
		lt.first = b.first;  lt.glass = b.glass;  lt.q = b.q;  lt.cls = b.cls;  lt.foggy = b.foggy;  lt.later = false;		// (left before any bounce)
		eyeLen = b.eyeLen;  eyeK = b.eyeK;  eyeDist = b.eyeDist;  eyeMirror = b.eyeMirror;  mirrorSince = b.mirrorSince;  eyeLobe = false;  ptsLen = -1;		// (left before any bounce)
		if( beerOn ) inside = b.inside;
		eyeCode = b.eyeCode;  eyeClear = b.eyeClear;
		ways = b.ways;
		eyeT = b.eyeT;  eyeKept = b.eyeKept;  colour = b.colour;
		frostLeft( b.pdfPrev );
		for( int k = 0; k < nA; k++ ){ bet[k] = b.bet[k];  lam[k] = b.lam[k];  plain[k] = b.plain[k]; }
		walked = gmVector3( 1, 1, 1 );		// (a branch is left before any matt bounce, so before any walk)
	};
	// may the path end here? Russian roulette after bounce 3; a branch that has made no
	//  matt bounce by the floor instead: roulette would bring a weak one back to full strength
	//  sheet: straight on through a thin-walled one, glass whatever the last bounce was (`--long-lives on`; the card's always)
	auto ends = [&]( double c2, int depth, bool sheet = false ) -> bool {
		const double least = mrt::split::ends<double>( depth, specular || ( sheet && material::longLives ), material::longLives );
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
		//  walkLook: the walk went in where that look was made, seen through glass or by mirror shares alone, and its exit is looked at
		double lookRad = 0.0;
		bool walkLook = false;
		hit_t hit;
		surface_t* s = checkIntersections( ray, depth == 0 ? 0.0 : gmEPSILON, inf, hit, time );
		const double tHit = s ? hit.getT() : inf;
		if( x2.on && s ) x2.len += tHit;
		const bool onHair = s && s->getMaterial()->isHair() && !strcmp( s->name(), "hair" );
		if( onHair )
			hairSkip::set( s, hit.getHitFaceIndex() );
		else
			hairSkip::clear();
		const gmVector3 d = ray.get_dir_norm();
		mark( finds::Way::END, finds::BOUNCE, false );

		// a light on the way. An untraced light (`geometry off`) is invisible to the
		//  camera ray itself, as in Whitted, and its back lets the ray past; a traced
		//  one (mrt-86) is seen by every ray, and its back (or inside) is black
		//  (mrt-206: nor by the eye's way of mirrors and glass, if it stands for a fire seen there: Scene::fireOnce)
		if( !specular || pdfPrev > 0.0 || bounces > 0 ) eyeClear = false;		// (bounces: a rough mirror, light samples or not)
		const bool firesHere = specular && ( !fireOnce || eyeClear ), noStandIn = fireOnce && eyeClear;
		Light* hl = NULL;
		double tl = tHit;
		bool hlFront = true;
		if( rdepth > 0 ){
			for( Light* l : lightsInScene ){
				double t;
				if( !l->stops() || ( noStandIn && l->forFire ) ) continue;
				// a rectangle light's back emits nothing; the ray goes on past it
				//  (mrt-211: t is from pPrev, tl from the ray's origin, past any thin-walled sheets)
				if( l->hitBy( pPrev, d, t ) && t > tShell && t - tShell < tl && l->emitsToward( pPrev ) ){ tl = t - tShell; hl = l; }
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
		double tc = inf;
		int med = -2;		// -1: the fog; 0..: that volume
		FogAt at;
		bool fogRay = false;
		double fogQ = 0.0, sigmaHere = 0.0;
		static thread_local std::vector<std::pair<double, double> > skipped;		// (mediaPd's points: where, 1 - sigma / density)
		auto volAlbedo = [&]( int i, double l ){
			const gmVector3 a = toLinear( volumes[i].albedo );
			return spectralOn && l > 0.0 ? spectral::reflectance( a, l ) : a; };
		if( mediaOn ){
			const gmVector3 o = ray.get_origin();
			if( settings.glowAlongRay && glowHued && lambda > 0.0 ){		// mrt-201: the same, each lane's own, in one walk
				auto glow = [&]( bool proxied, GlowLanes& by ){
					for( int k = 0; k < nA; k++ ) by.add( lam[k], gmVector3() );
					volumeGlow( o, d, tl, proxied, inside.top(), 0.0, &by ); };
				GlowLanes by;
				glow( firesHere, by );
				auto seen = [&]( int k ){ return mul( bet[k], by.G[k] ); };
				gmVector3 lit;
				for( int k = 0; k < nA; k++ ) lit += seen( k ) * ( nA > 1 ? cw[k] : 1.0 );
				if( lit[0] != 0.0 || lit[1] != 0.0 || lit[2] != 0.0 ){
					const bool aimed = !glowGrids.empty() && !specular;
					const double w = aimed ? pdfPrev / ( pdfPrev + glowPdf( glowGrids, pPrev, d ) ) : 1.0, all = glowWeight( w, lit );
					if( firesHere && lamp.gasProxied && all < 1.0 ){
						GlowLanes own;
						glow( false, own );
						for( int k = 0; k < nA; k++ ) by.G[k] = by.G[k] - own.G[k] * ( 1.0 - all );
					}
					else if( aimed || all < 1.0 ) for( int k = 0; k < nA; k++ ) by.G[k] = by.G[k] * all;
				}
				addLanes( seen, depth );
			}
			else if( settings.glowAlongRay && !volumes.empty() ){
				const bool each = glowByLane();		// mrt-203
				gmVector3 c;
				for( int k = 0; k < ( each ? nA : 1 ); k++ ){
					const double lc = each ? lam[k] : 0.0;
					const gmVector3 b = !each ? betaSum() : nA > 1 ? bet[k] * cw[k] : beta;
					gmVector3 G = volumeGlow( o, d, tl, firesHere, inside.top(), lc );
					// mrt-167: after a bounce the last vertex has aimed at the gas too (balance heuristic,
					//  by the direction from there alone)
					if( G[0] != 0.0 || G[1] != 0.0 || G[2] != 0.0 ){
						const bool aimed = !glowGrids.empty() && !specular;
						const double w = aimed ? pdfPrev / ( pdfPrev + glowPdf( glowGrids, pPrev, d ) ) : 1.0, all = glowWeight( w, mul( b, G ) );
						// (what a mirror shows of a fire with a light_proxy: no path starts there)
						if( firesHere && lamp.gasProxied && all < 1.0 ) G = G - volumeGlow( o, d, tl, false, inside.top(), lc ) * ( 1.0 - all );
						else if( aimed || all < 1.0 ) G = G * all;
					}
					c += mul( b, G );
				}
				addRadiance( L, c, depth, clampMax );
			}
			lampLine( o, d, tl, at );
			at.from = pPrev;  at.before = tShell;  at.room = maxVertices - depth - 2;		// mrt-211
			at.in = inside.top();
			// mrt-203: lamp paths share the lamps' light to a scattering on this ray, if it is not the path's first vertex
			// mrt-212 (surface.h FOGGY): or those are all collected by the first point where this path scatters: its light samples (the lamp straight onto
			//  it, as at a surface) share with none
			fogRay = lamp.fogRays && merges.on && merges.classes() && lt.q > 0.0 && lt.foggy;
			at.near = nearHere() && !fogRay ? near.k * merges.K[mrt::nearjoin::EVEN] : 0.0;		// (fogRay: nor is x1 joined to a place there, NearWants)
			fogQ = lamp.everywhere && lt.q > 0.0 && !fogRay && !endsAt( depth ) ? far.on ? lt.q * farSeen() : lt.q : 0.0;
			if( sigmaT > 0.0 ){
				double f0, f1, uf, unused;
				sample2D( depth, PSLOT_FOG, uf, unused );
				const double tf = -log( 1.0 - std::min( uf, 1.0 - 1e-12 ) ) / sigmaT;
				if( fogSpan( o, d, tl, f0, f1 ) && f0 + tf < f1 ){ tc = f0 + tf;  med = -1; }
			}
			if( at.on ){		// each lamp's light from one more point of the ray, drawn about the lamp (fog_lamp.h)
				at.q = fogQ;  at.check = lampCheck.on ? mul( betaSum(), fogAlbedo ) : gmVector3();
				hairSkip::clear();
				gmVector3 fogS[PathLanes::N], volS[PathLanes::N];
				fogLamps( at, settings.fogG, depth, endsAt( depth ), time, nA, lam, fogS, volS, volAlbedo );
				mark( finds::Way::V, finds::SAMPLE, fogQ > 0.0 );
				if( at.f0 <= at.f1 ) addLanes( [&]( int k ){
					const gmVector3 a = ( spectralOn && lam[k] > 0.0 ) ? spectral::reflectance( fogAlbedo, lam[k] ) : fogAlbedo;
					return mul( mul( bet[k], a ), fogS[k] ); }, depth );
				if( !volumes.empty() ) addLanes( [&]( int k ){ return mul( bet[k], volS[k] ); }, depth );
				if( onHair ) hairSkip::set( s, hit.getHitFaceIndex() );
			}
			// mrt-212: every lamp path's hit in the fog and the volumes within its radius of this ray, up to what the ray meets, stands for a lamp path
			//  that came to that point of it (merge_grid.h raySeen). The ray is looked along whole, wherever this path scatters: for all it meets
			//  on the way what is let by to there is a factor, where that scatters it is a chance
			if( fogRay && bounces < maxBounces ){
				const double at[3] = { o[0], o[1], o[2] }, to[3] = { d[0], d[1], d[2] }, before = eyeDist;		// (eyeDist has the panes passed since the last surface)
				uint64_t took = 0;
				double tookN = 0.0;
				merges.along( at, to, tl, before, [&]( const merge::Hit& h, double t, double rad ){
					if( h.more <= bounces || h.v + depth >= maxVertices ) return;
					const double f = phaseHG( dot( d, gmVector3( h.wi[0], h.wi[1], h.wi[2] ) ), h.med < 0 ? settings.fogG : volumes[h.med].g );
					const double r = mrt::merge::ratio( lamp.paths(), (double)fabs( h.kF ), mrt::merge::raySeen( rad, lampTr( o, d, t ) ), mrt::lamp::fogDens( f, 1.0 ) );
					if( !( r > 0.0 ) ) return;
					const double w = mrt::lamp::share( r, h.kF < 0.0f ? (double)h.sX : 1.0 + (double)h.sX ), norm = f * mrt::merge::seen( rad ) / merges.paths * mediaTr( o, d, t );
					const gmVector3 P = lightOf( h );
					gmVector3 E;		// (betaSum, as it will be when the path has scattered there)
					for( int k = 0; k < nA; k++ ){
						gmVector3 b = mul( bet[k], h.med < 0 ? spectralOn && lam[k] > 0.0 ? spectral::reflectance( fogAlbedo, lam[k] ) : fogAlbedo : volAlbedo( h.med, lam[k] ) );
						if( inside.top() ) b = mul( b, beer( inside.top(), t, lam[k] ) );
						if( spectralOn ) b = b * (double)h.lane[( hero0 + k ) % spectralLanes()];		// mrt-202
						E += nA > 1 ? b * cw[k] : b;
					}
					E = mul( E, P ) * norm;
					took++;
					if( h.kF >= 0.0f ) tookN += mean3( E );
					if( lampCheck.on && h.kind != merge::Hit::NONE ) LampCheck::add( lampCheck.merged[h.kind], E );
					if( learn::here ) learn::hit( h.tell, pixSamp.pixel, mean3( E ) * w * sampleIs, w );
					if( finds::on ) finds::mark( ways.with( finds::Way::V ).to( h.tell ), finds::MERGED, true );
					addRadiance( L, E * w, depth, clampMax );
				} );
				merges.raysN.fetch_add( 1, std::memory_order_relaxed );
				merges.raysTook.fetch_add( took, std::memory_order_relaxed );
				merges.looksN.fetch_add( 1, std::memory_order_relaxed );
				if( tookN > 0.0 ) merge::Store::add( merges.byMergeN, tookN );
			}
			// each volume: delta (Woodcock) tracking for its first real collision.
			//  The media are independent, so the nearest of their first collisions is
			//  the first collision in their sum (each search stops at the best so far)
			skipped.clear();
			for( size_t vi = 0; vi < volumes.size(); vi++ ){
				const Volume& V = volumes[vi];
				double v0, v1;
				if( !V.span( o, d, std::min( tl, tc ), v0, v1 ) ) continue;
				const double inv = 1.0 / V.density;
				double t = v0;
				for( ;; ){
					t -= log( 1.0 - randDouble() ) * inv;
					if( t >= v1 ) break;
					const double sigma = V.sigmaT( o + d * t );
					if( randDouble() * V.density < sigma ){ tc = t;  med = (int)vi;  sigmaHere = sigma;  break; }
					if( at.on ) skipped.push_back( std::make_pair( t, 1.0 - sigma * inv ) );
				}
			}
		}

		////////// the lamps on the way //////////
		// mrt-206, `--lamps-pass`: first those that stop nothing (`geometry off`), as far as the path goes: it takes the light of each and goes on,
		//  as its shadow rays go past them all (else its share of what lies behind one is lost). Then the lamp that ends it
		const bool passes = material::lampsPass && rdepth > 0;
		gmVector3 betWas[PathLanes::N];
		const gmVector3 eyeTWas = eyeT;
		if( passes ) std::copy( bet, bet + nA, betWas );
		bool ended = false;
		for( auto next = passes ? lightsInScene.begin() : lightsInScene.end(); !ended; ){
			Light* met = NULL;
			double tMet = 0.0;
			for( ; next != lightsInScene.end() && !met; ++next ){
				Light* l = *next;
				double t;
				if( !l->isTraced() && !( noStandIn && l->forFire ) && l->hitBy( pPrev, d, t ) && t > tShell && t - tShell < std::min( tl, tc ) && l->emitsToward( pPrev ) ){ met = l;  tMet = t - tShell; }
			}
			const bool passed = met != NULL;
			if( passes ){		// (without what the glass took on the way to the lamp before this one)
				std::copy( betWas, betWas + nA, bet );
				eyeT = eyeTWas;
				mark( finds::Way::END, finds::BOUNCE, false );
			}
			if( !passed ){
				if( !hl || med > -2 ) break;
				met = hl;  tMet = tl;  ended = true;
			}
			beerAll( tMet );		// mrt-203
			if( rdepth == 0 ){
				// the camera sees the lamp: the denoiser's albedo is its colour
				gmVector3 a = hlFront ? met->getColor() : gmVector3();
				a.clamp( 0.0, 1.0 );
				pixSamp.albedo = a;
			}
			if( !passed && !hlFront )
				continue;		// a traced light's back: opaque and black
			// by a way of the points past a narrow lobe, in a marked cell: no manifold chain's (mneeDirect: pts)
			const bool ptsAt = ptsLen > 0 && eyeK > 0.0 && !eyeLobe && met->isTraced() && ptsMarked() > 0.0;
			if( causticDrop( lampDensity( met ) ) )
				continue;		// in the caustic map already
			// by one flat mirror onto a wide surface: the chain's alone; by a faint one onto a narrow surface: none
			const bool kept = mneeTrack && mneeR && mneeFlat && mneeWide;
			const bool chain = mneeTrack && specular && mneeLen > 0 && !( met->isTraced() && !settings.lightSampling ) && ( kept || !mneeR || !mneeFlat || !mneeFaint );
			const double lampPA = !kept && lampShared() ? lampDensity( met ) : 0.0;
			if( chain && !ptsAt && !( lampPA > 0.0 ) && mneeTook( met, pPrev + d * ( tShell + tMet ), mneeSurf ) )
				continue;		// the manifold chain's (mneeDirect) already
			gmVector3 LeK[PathLanes::N];
			for( int k = 0; k < nA; k++ ){
				LeK[k] = lightAt( met, lam[k], lam[k] ) * ( M_PI / met->solidAngle( pPrev ) );
				if( met->getIsSpot() )		// an area light: from where the ray hits it (t-f04f26)
					LeK[k] = LeK[k] * met->spotToward( -d );
			}
			auto seen = [&](){
				if( nA == 1 ) return mul( beta, LeK[0] );
				gmVector3 c = mul( bet[0], LeK[0] ) * cw[0];
				for( int k = 1; k < nA; k++ ) c += mul( bet[k], LeK[k] ) * cw[k];
				return c;
			};
			// mrt-92, the glare's MIS: a traced light the camera ray sees directly
			if( camDirectPdf && depth == 0 && met->isTraced() && settings.lightSampling && !tracedLights.empty() ){
				*camDirect = seen();
				*camDirectPdf = ( 1.0 - glareSelEmit() ) / tracedLights.size() * met->pdfToward( pPrev, d, tShell + tMet );
			}
			double w = 1.0;
			nearOwn = 0.0;
			if( depth == 0 && lensLamps.on ){		// mrt-181: the joins through the lens bring the rest
				const gmVector3 y = pPrev + d * ( tShell + tMet );
				gmVector3 ny = met->isRect() ? met->sampleNormal( pPrev ) : y - met->getVector();
				ny.normalize();
				w = lensLampShare( lensLamps.of( met ), pPrev, d, y, ny, time );
			}
			if( ( !specular || pdfPrev > 0.0 ) && !( met->isTraced() && !settings.lightSampling ) ){
				// the previous vertex took nL samples of this light (a fog vertex: 1)
				int nL = lampSamples( met, prevX1 && !prevFog, prevRough && !prevFog );
				double pl = met->pdfToward( pPrev, d, tShell + tMet );
				w = pdfPrev / ( nL * pl + pdfPrev );
				if( prevFog ){		// and by the equi-angular draw (fog_lamp.h)
					double pd;
					const double pe = fogLampPdf( met, prevAt, pd );
					if( pe > 0.0 ) w = pd * pdfPrev / ( pd * ( pl + pdfPrev ) + pe * pl );
				}
			}
			if( lampPA > 0.0 ){
				mark( finds::Way::END, finds::BOUNCE, true );
				const gmVector3 y = pPrev + d * ( tShell + tMet );
				gmVector3 ny = met->isRect() ? met->sampleNormal( pPrev ) : y - met->getVector();
				ny.normalize();
				const bool rough = roughBounce();
				w = specular && !rough ? lampWeight( y, ny, lampPA, met ) : lampWeight3( y, ny, lampPA,
					met->pdfToward( pPrev, d, tShell + tMet ) * ( rough ? lampSamples( met, prevX1, prevRough ) : 1 ), w, met );
				if( lampCheck.on ) LampCheck::add( lampCheck.bounce[specular && !rough ? 1 : prevFog ? 2 : 0], seen() );
				foundLater( seen() );
				if( merges.on && far.on && !far.mirror && specular && bounces == 1 && !mirrorSince ){
					merge::Store::add( merges.byBounce, mean3( seen() ) );
					if( w < 1.0 ) merge::Store::add( merges.byBounceW, mean3( seen() ) );
				}
			}
			// mrt-182: by glass alone; mrt-193: or by sharp mirror shares that the points go by too (eyeK, above; 0, by glass too: the camera's alone)
			//  (mrt-211: a spot too, where it sends light this way at all: elsewhere no point has a find. Nor by a pane, passed
			//  or mirroring, where no point goes: eyeK is 0)
			if( lampImages.on && eyeLen > 0 && eyeK > 0.0 && !eyeLobe && met->isTraced() && ( !met->getIsSpot() || met->spotToward( -d ) > 0.0 ) )
				w = lampImageWeight( camRay.get_origin(), camRay.get_dir_norm(), eyeK, eyeMost(), mean3( seen() ), eyeMirror, lampimage::Kind::LAMP, time ), nearOwn = 0.0;
			else if( mrt::thin::sought( eyeCode ) && met->isTraced() && ( !met->getIsSpot() || met->spotToward( -d ) > 0.0 ) )		// mrt-202: by sheets and films
				w = lampThinWeight( camRay.get_origin(), camRay.get_dir_norm(), time, eyeCode, mean3( seen() ), met, false, d ), nearOwn = 0.0;
			if( ptsLen > 0 && met->isTraced() && ( !met->getIsSpot() || met->spotToward( -d ) > 0.0 ) )
				if( const double wp = ptsFind( ptsE > 0.0 && settings.lightSampling ? ( bounces == 1 ? met->gridN() * met->gridN() : 1 ) * met->pdfToward( pPrev, d, tMet ) : 0.0 ); wp >= 0.0 ) w = wp, nearOwn = 0.0;
			if( learn::here && nearOwn > 0.0 ) learnNear( pPrev, d, tShell + tMet, nearBase, mean3( seen() ) * w, nearOwn );
			if( ( behind || behindM ) && specular && bounces == 1 ){
				merges.tag( pixSamp.pixel, behindM ? merge::TAG_MIRROR_BOUNCE : merge::TAG_BOUNCE, mean3( seen() ) * w );
				if( behindM && merges.on && !mirrorSince ){		// (shared or not: with the look off it is the camera's alone)
					merge::Store::add( merges.byBounceM, mean3( seen() ) );
					if( w < 1.0 ) merge::Store::add( merges.byBounceWM, mean3( seen() ) );
				}
			}
			if( waxBounce && specular && merges.on ){		// mrt-193: a walk's exit, glass, lamp (shared or not, as above)
				merge::Store::add( merges.byBounceX, mean3( seen() ) );
				if( w < 1.0 ) merge::Store::add( merges.byBounceWX, mean3( seen() ) );
			}
			addLanes( [&]( int k ){ return mul( bet[k], LeK[k] ) * w; }, chain ? mneeFrom.rdepth : rdepth );
		}
		if( ended ) break;

		if( mediaOn ){
			const gmVector3 o = ray.get_origin();
			if( med > -2 ){
				const gmVector3 pm = o + d * tc;
				hairSkip::clear();		// scattering in the medium, not on the strand
				const double g = med < 0 ? settings.fogG : volumes[med].g;
				const gmVector3 medAlbedoRGB = med < 0 ? fogAlbedo : toLinear( volumes[med].albedo );
				beerAll( tc );		// (at a face, or whatever the ray meets next, only the rest is)
				// a glowing volume: the collision estimator of its emission (per unit sigma_t)
				//  (a fire with a light_proxy: only where its light cannot stand in, volume.h)
				if( !settings.glowAlongRay && med >= 0 && volumes[med].emits && ( firesHere || !volumes[med].lightProxy ) ){
					const Volume& V = volumes[med];
					gmVector3 Le, lit;
					double T;
					if( !( glowHued && lambda > 0.0 ) ) lit = mul( betaSum(), V.emissionAt( pm ) );
					else if( V.sigmaGlow( pm, Le, T ) > 0.0 )		// mrt-201: each lane's own
						for( int k = 0; k < nA; k++ ) lit += mul( bet[k], Le ) * ( ( V.bySpectrum() ? V.overWhite( lam[k], T ) : 1.0 ) * ( nA > 1 ? cw[k] : 1.0 ) );
					addRadiance( L, lit * ( V.lightProxy ? 1.0 : glowWeight( 1.0, lit ) ), depth, clampMax );
				}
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
				at.t = tc;
				at.med = med;
				if( med < 0 ) at.pd = mrt::foglamp::fogDensity( settings.fogDensity, at.f0, tc );
				else if( at.on ){
					double all = 1.0;
					for( const std::pair<double, double>& k : skipped ) if( k.first < tc ) all *= k.second;		// (a nearer volume may have cut the way short)
					at.pd = mediaPd( sigmaHere, o, d, tc, all );
				}
				at.q = fogQ;
				at.check = lampCheck.on ? betaSum() : gmVector3();
				gmVector3 fogS[PathLanes::N];
				fogInScatter( pm, d, g, depth, endsAt( depth ), time, nA, lam, fogS, at );
				mark( finds::Way::V, finds::SAMPLE, fogQ > 0.0 );
				addLanes( [&]( int k ){ return mul( bet[k], fogS[k] ); }, depth );
				if( !glowGrids.empty() ){		// mrt-167: and one direction at the glowing gas
					gmVector3 wg;
					if( glowAim( glowGrids, pm, depth, wg ) ){
						const double f = phaseHG( dot( d, wg ), g );
						const double r = fogQ > 0.0 && f > 0.0 ? gasRatio( pm, wg, at.near > 0.0 ? mrt::nearjoin::shared( fogQ, at.near, nearAt( pPrev, pm, M_PI * f ) ) : fogQ ) : 0.0;		// mrt-203
						if( glowHued && lambda > 0.0 ){		// mrt-201
							GlowLanes by;
							for( int k = 0; k < nA; k++ ) by.add( lam[k], bet[k] * ( f * ( nA > 1 ? cw[k] : 1.0 ) ) );
							aimGlow( pm, wg, betaSum() * f, endsAt( depth ) ? 0.0 : f, depth, r > 0.0 ? 1.0 / f : 0.0, r, at.room, false, 0.0, &by );
						}
						else if( glowByLane() ) for( int k = 0; k < nA; k++ )
							aimGlow( pm, wg, bet[k] * ( ( nA > 1 ? cw[k] : 1.0 ) * f ), endsAt( depth ) ? 0.0 : f, depth, r > 0.0 ? 1.0 / f : 0.0, r, at.room, false, lam[k] );
						else aimGlow( pm, wg, betaSum() * f, endsAt( depth ) ? 0.0 : f, depth, r > 0.0 ? 1.0 / f : 0.0, r, at.room );
					}
				}
				// mrt-203: seen through glass (or by a mirror share): the lamp paths' hits near here, as at a surface (lampMerged, below)
				const bool fogFar = !fogRay && lamp.everywhere && merges.on && lamp.behind && eyeLen > 0;
				if( fogRay ){		// (looked for along the ray, above)
					const double at3[3] = { o[0], o[1], o[2] }, to3[3] = { d[0], d[1], d[2] };
					far.on = lt.later = true;  far.seen = mrt::merge::raySeen( merges.rayRad( at3, to3, tc, eyeDist ), lampTr( o, d, tc ) );
				}
				if( fogFar ){
					const double at3[3] = { pm[0], pm[1], pm[2] };
					const double rad = mrt::merge::radius( merges.coef, eyeDist + tc, merges.fromEye( at3 ) );
					far.on = true;  far.mirror = eyeMirror;
					far.seen = mrt::merge::fogSeen( rad, med < 0 ? settings.fogDensity : volumes[med].sigmaT( pm ) );
					if( far.seen > 0.0 ){
						const double norm = far.seen / merges.paths;
						uint64_t took = 0;
						merges.each( at3, rad, [&]( const merge::Hit& h ){
							if( h.s || h.med != med || h.more <= bounces || h.v + depth >= maxVertices ) return;
							const double f = phaseHG( dot( d, gmVector3( h.wi[0], h.wi[1], h.wi[2] ) ), g );
							const double r = mrt::merge::ratio( lamp.paths(), (double)fabs( h.kF ), far.seen, mrt::lamp::fogDens( f, 1.0 ) );
							if( !( r > 0.0 ) ) return;
							const double w = mrt::lamp::share( r, h.kF < 0.0f ? (double)h.sX : 1.0 + (double)h.sX );
							const gmVector3 P = lightOf( h );
							took++;
							const gmVector3 E = spectralOn ? mul( heroBeta(), P ) * ( f * norm * h.lane[hero0] ) : mul( betaSum(), P ) * ( f * norm );		// (as at a surface)
							const double all = spectralOn ? mean3( E ) : mean3( mul( betaSum(), P ) ) * ( f * norm );
							if( learn::here ) learn::hit( h.tell, pixSamp.pixel, all * w * sampleIs, w );
							if( lampCheck.on && h.kind != merge::Hit::NONE ) LampCheck::add( lampCheck.merged[h.kind], E );
							if( h.glass && bounces == 0 ) merge::Store::add( far.mirror ? merges.byMergeM : merges.byMerge, all );
							if( bounces == 0 ) merges.tag( pixSamp.pixel, far.mirror ? ( h.glass ? merge::TAG_MIRROR_MERGED : merge::TAG_MIRROR_MERGED_MORE )
								: h.glass ? merge::TAG_MERGED : merge::TAG_MERGED_MORE, all * w );
							if( finds::on ) finds::mark( ways.with( finds::Way::V ).to( h.tell ), finds::MERGED, true );
							if( spectralOn ) addLanes( [&]( int k ){ return mul( bet[k], P ) * ( f * w * norm * h.lane[( hero0 + k ) % spectralLanes()] ); }, depth );		// (as at a surface)
							else addRadiance( L, mul( betaSum(), P ) * ( f * w * norm ), depth, clampMax );
						} );
						merges.asked.fetch_add( 1, std::memory_order_relaxed );
						merges.taken.fetch_add( took, std::memory_order_relaxed );
					}
				}
				// mrt-212: seen first, and close: joined to a place that a lamp path lit (near_join.h)
				double nearA = 0.0, nearSeen = 0.0;
				if( merges.on && lamp.everywhere && lt.first && !fogFar && bounces == 0 && !inTinted( inside ) && !endsAt( depth ) ){
					LampCam moved;
					const LampCam& cam = camMotion.camAt( lamp.cam, time, moved );
					nearSeen = mrt::lamp::seenFrom( cam, toD( pPrev ), toD( pm ), toD( d ) ) * lampTr( pPrev, d, tShell + tc );
					nearA = merges.nearChance( nearSeen );
					NearLight to;
					for( int l = 0; l < mrt::nearjoin::LISTS; l++ ) if( nearA > 0.0 && merges.nearList( l ) && ( nearA >= 1.0 || randDouble() < nearA ) && nearJoin( pm, time, bounces, depth + 1, l, to, nullptr, nA, lam, hero0 ) ){
						const double f = phaseHG( dot( d, to.wi ), g ), rc = mrt::nearjoin::ratio( nearA, merges.K[l], to.kF, f, to.at );
						const double w = mrt::lamp::share( rc, to.rest + mrt::lamp::ratio( lamp.paths(), to.kF / M_PI, 1.0, 1.0, nearSeen * M_PI * f / ( med < 0 ? 1.0 + eyeFogGain( cam, pm, to.wi ) : 1.0 ) ) );
						merges.joinedLit.fetch_add( 1, std::memory_order_relaxed );
						mark( finds::Way::V, finds::NEAR, true );
						if( rc > 0.0 ){
							if( spectralOn ) addLanes( [&]( int k ){ return mul( bet[k], to.L ) * ( f * w / nearA * to.lane[k] ); }, depth );
							else addRadiance( L, mul( betaSum(), to.L ) * ( f * w / nearA ), depth, clampMax );
						}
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
				if( lamp.on ){		// mrt-203: a lamp path can come this way too (lamp_paths.cc lampMedium)
					const bool first = lt.first;
					LampCam moved;
					if( first ){
						const LampCam& cam = camMotion.camAt( lamp.cam, time, moved );
						lt.q = mrt::lamp::fogSeen( mrt::lamp::seenFrom( cam, toD( pPrev ), toD( pm ), toD( d ) ), pdfPrev, lampTr( pPrev, d, tShell + tc ) );
						if( med < 0 ) lt.q /= 1.0 + eyeFogGain( cam, pm, wi );		// mrt-212 (eye_fog.h): lamp paths make the point more often
					}
					if( fogFar || fogRay ) lt.q = mrt::lamp::fogDens( pdfPrev, 1.0 );		// (and far.seen)
					if( at.near > 0.0 ) lt.q = mrt::nearjoin::shared( lt.q, at.near, nearAt( pPrev, pm, M_PI * pdfPrev ) );		// mrt-212
					near.k = 0.0;
					if( nearA > 0.0 && lt.q > 0.0 ){ near.k = mrt::nearjoin::from( nearA, lamp.paths(), pdfPrev );  near.x1 = pm; }
					if( first || fogFar || fogRay ) lt.cls = 0;
					lt.foggy = false;
					if( lt.cls > 0 ) eyeDist += tc;
					lt.first = lt.glass = false;
					lt.deep = lamp.everywhere && !first && !fogFar && !fogRay;
					lt.cosI = 1.0;
					lt.dens = mrt::lamp::fogDens( pdfPrev, 1.0 );
					eyeLen = ptsLen = -1;
					eyeCode = 0;
					behind = fogFar && !far.mirror;  behindM = fogFar && far.mirror;  mirrorSince = false;
				}
				specular = false;
				leaves( finds::Way::V );
				prevFog = true;
				prevAt = at;
				causticCovered = false;
				mneeTrack = false;
				waxBounce = false;
				bounces++;
				pPrev = pm;
				tShell = 0.0;
				shellRun = 0;
				ray.set_origin( pm );
				ray.set_dir( wi );
				if( depth >= 3 && roulette( c2, leastAt( depth ) ) )
					break;
				continue;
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
				// mrt-202: lamp paths start from the map too (lamp.h acrossPdf)
				const bool shares = lamp.envShare > 0.0 && lampShared();
				double own = 0.0;		// (lamp_learn.h: the lamp paths' share of the weight)
				if( shares ){
					mark( finds::Way::END, finds::BOUNCE, true );
					const double pe = env->pdf( d ), r = lamp.weightEnv( toD( pPrev ), toD( d ), pe, far.on ? lt.q * farSeen() : lt.q );
					w = 1.0 / ( 1.0 + ( specular && !roughBounce() ? 0.0 : lampSampledAt( pe, inf, nullptr ) ) + r );
					own = r * w;
					if( lampCheck.on ) LampCheck::add( lampCheck.bounce[specular && !roughBounce() ? 1 : prevFog ? 2 : 0], mul( betaSum(), Le ) );
					foundLater( mul( betaSum(), Le ) );
				}
				// mrt-202: seen by the ways the lamp images' points go (eyeK over 0): they collect it too
				if( lampImages.sky && eyeLen > 0 && eyeK > 0.0 && !eyeLobe )
					w = lampImageWeight( camRay.get_origin(), camRay.get_dir_norm(), eyeK, eyeMost(), mean3( mul( betaSum(), Le ) ), eyeMirror, lampimage::Kind::SKY, time ), own = 0.0;
				else if( mrt::thin::sought( eyeCode ) ) w = lampThinWeight( camRay.get_origin(), camRay.get_dir_norm(), time, eyeCode, mean3( mul( betaSum(), Le ) ), nullptr, true, d ), own = 0.0;
				if( ptsLen > 0 && lampImages.sky )
					if( const double wp = ptsFind( env->pdf( d ) ); wp >= 0.0 ) w = wp, own = 0.0;
				if( learn::here && own > 0.0 ) learnOwn( pPrev, d, false, mean3( mul( betaSum(), Le ) ) * w, own );
				if( merges.on && specular && bounces == 1 && !mirrorSince ){		// (as at a lamp)
					const double all = mean3( mul( betaSum(), Le ) );
					if( shares && far.on && !far.mirror ){
						merge::Store::add( merges.byBounce, all );
						if( w < 1.0 ) merge::Store::add( merges.byBounceW, all );
					}
					if( behindM ){
						merge::Store::add( merges.byBounceM, all );
						if( w < 1.0 ) merge::Store::add( merges.byBounceWM, all );
					}
				}
				if( waxBounce && specular && merges.on ){
					merge::Store::add( merges.byBounceX, mean3( mul( betaSum(), Le ) ) );
					if( w < 1.0 ) merge::Store::add( merges.byBounceWX, mean3( mul( betaSum(), Le ) ) );
				}
				if( rdepth == 0 ){
					gmVector3 a = Le;
					a.clamp( 0.0, 1.0 );
					pixSamp.albedo = a;
				}
				addRadiance( L, mul( betaSum(), Le ) * w, rdepth, clampMax );
				if( camDirectPdf && depth == 0 && !( tShell > 0.0 ) && glareSkyOn() ){		// (nothing before it, as glareLampSeen)
					*camDirect = mul( betaSum(), Le ) * w;
					*camDirectPdf = env->pdf( d );
				}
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
			if( inside.n && !( solidGlass( m ) && dot( d, hit.getNormal() ) >= 0.0 ) ) beerAll( tHit );		// (glass from inside: calcRefractColor has it)
			gmVector3 c = calcPointColor( s, ray, hit, eyeAt( time ), rdepth, time );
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
		// the side the ray arrived on, read from the surface, not the bumped normal. A smooth normal that looks away from
		//  the eye (a coarse mesh's outline) is turned round, and no lamp path comes to the eye there (lampG below; lamp_paths.cc: in front of both)
		bool ngFront = dot( ng, wo ) >= 0.0;
		// mrt-202: a smooth normal is blended over a mesh's flat faces, and what is in front of it may be behind the
		//  face, inside the thing: light went through solid metal so. What is opaque reflects to the side of its true
		//  face the light came from, and to no other (pbrt, 3rd ed., 9.1, BSDF::f: the geometric normal tells
		//  reflection from transmission, "light leaks are avoided"). faceS: that face, on wo's side. Not glass, which has its
		//  own rule (lamp::glassWay), nor hair and thin cloth, lit from both sides
		bool solid = !onHair && !m->isCloth() && hit.hasTrueNormal() && !( m->isDielectric() && m->getRefractIndex() > 0.0 );
		gmVector3 faceS;
		if( solid ){
			faceS = hit.getTrueNormal();
			faceS.normalize();
			if( dot( faceS, wo ) < 0.0 ) faceS = -faceS;
		}
		else if( !onHair && m->isCloth() && lampFace( s, hit, ng, faceS ) ){		// (surface.h SHEET: its sides are the face's too)
			if( dot( faceS, wo ) < 0.0 ) faceS = -faceS;
			ngFront = dot( ng, faceS ) >= 0.0;
		}
		gmVector3 ns = ngFront ? n : -n;
		gmVector3 ngs = ngFront ? ng : -ng;
		bool relief = n[0] != ng[0] || n[1] != ng[1] || n[2] != ng[2];		// (bump, normal map)
		// texture filtering (texfilter.h): the differentials a perfect mirror or glass
		//  bounce passes on; N the normal it bounces off (dN oriented as N: sgn), rule
		//  its direction rule for an offset ray
		const RayDiff inDiff = ray.diff;
		RayDiff outDiff;
		auto specDiff = [&]( const gmVector3& N, double sgn, auto rule ) -> RayDiff { return texfilter::bounced( inDiff, hit, p, N, sgn, rule ); };

		// the camera ray's first hit: the denoiser's guides
		if( depth == 0 && pixSamp.primary && !pixSamp.hit ){
			pixSamp.hit = true;
			pixSamp.ink = false;
			pixSamp.normal = n;
			pixSamp.albedo = onHair ? m->getHair()->albedo()
				: m->isMetal() ? toLinear( m->getMetal()->f0 )
				: m->isDielectric() ? gmVector3( 1.0, 1.0, 1.0 ) : albedoRGB;
		}

		// mrt-203: Beer's law for the glass the ray came through, but for a glass's face from inside, which has its own below
		if( inside.n ){
			gmVector3 f;
			bool leaving = false;
			if( !onHair && solidGlass( m ) ){ glassFace( hit, n, ng, f );  leaving = dot( d, f ) >= 0.0; }
			if( !leaving ) beerAll( tHit );
		}

		// a glowing surface (its front only: the side its normal points to)
		if( m->hasEmission() && dot( n, wo ) > 0.0 && !( causticDrop( lampDensity( s ) ) && emitterPdfArea( s ) > 0.0 ) ){
			double w = 1.0;
			if( ( !specular || pdfPrev > 0.0 ) && rdepth > 0 ){
				double pA = emitterPdfArea( s, time );
				if( pA > 0.0 ){
					double cosY = std::max( fabs( dot( n, d ) ), 1e-9 );
					double pe = pA * ( tShell + tHit ) * ( tShell + tHit ) / cosY;
					w = pdfPrev / ( pdfPrev + pe );
				}
			}
			gmVector3 face;
			nearOwn = 0.0;
			if( lampShared() && lampFace( s, hit, ng, face ) ){
				const double pA = lampDensity( s, time ), cosL = fabs( dot( face, d ) );
				mark( finds::Way::END, finds::BOUNCE, pA > 0.0 );
				w = specular && !roughBounce() ? lampWeight( p, face, pA, nullptr )
					: lampWeight3( p, face, pA, emitterPdfArea( s, time ) * ( tShell + tHit ) * ( tShell + tHit ) / std::max( 1e-9, cosL ), w, nullptr );
				if( lampCheck.on && pA > 0.0 ) LampCheck::add( lampCheck.bounce[specular && !roughBounce() ? 1 : prevFog ? 2 : 0], mul( betaSum(), m->getEmission() ) );
				if( pA > 0.0 ) foundLater( mul( betaSum(), m->getEmission() ) );
				if( merges.on && far.on && !far.mirror && pA > 0.0 && specular && bounces == 1 && !mirrorSince ){
					merge::Store::add( merges.byBounce, mean3( mul( betaSum(), m->getEmission() ) ) );
					if( w < 1.0 ) merge::Store::add( merges.byBounceW, mean3( mul( betaSum(), m->getEmission() ) ) );
				}
			}
			if( depth == 0 && lensLamps.on && dot( ng, wo ) > 0.0 && lampFace( s, hit, ng, face ) && dot( face, wo ) > 0.0 )		// mrt-181, as above
				w = lensLampShare( lensLamps.of( s ), camRay.get_origin(), d, p, face, time );
			// mrt-211: seen by the ways the lamp images' points go: they find it too
			if( lampImages.glow && eyeLen > 0 && eyeK > 0.0 && !eyeLobe && lampImageGlow( s ) )
				w = lampImageWeight( camRay.get_origin(), camRay.get_dir_norm(), eyeK, eyeMost(), mean3( mul( betaSum(), m->getEmission() ) ), eyeMirror, lampimage::Kind::GLOW, time ), nearOwn = 0.0;
			else if( mrt::thin::sought( eyeCode ) && lampImageGlow( s ) ) w = lampThinWeight( camRay.get_origin(), camRay.get_dir_norm(), time, eyeCode, mean3( mul( betaSum(), m->getEmission() ) ), nullptr, false, d ), nearOwn = 0.0;
			if( ptsLen > 0 && lampImages.glow && lampImageGlow( s ) )		// (the true face, as the light samples have it)
				if( const double wp = ptsFind( ptsE > 0.0 ? emitterPdfArea( s, time ) * tHit * tHit / std::max( 1e-9, fabs( dot( hit.hasTrueNormal() ? hit.getTrueNormal() : n, d ) ) ) : 0.0 ); wp >= 0.0 ) w = wp, nearOwn = 0.0;
			if( learn::here && nearOwn > 0.0 ) learnNear( pPrev, d, tShell + tHit, nearBase, mean3( mul( betaSum(), m->getEmission() ) ) * w, nearOwn );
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
				if( camLamp ){		// (by the face's own normal, as starEmitter has it: a smooth mesh's ng is blended)
					const gmVector3 nf = hit.hasTrueNormal() ? hit.getTrueNormal() : ng;
					*camLamp = { p, nf, dot( nf, wo ) > 0.0 ? emitterPdfArea( s ) : 0.0 };
				}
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
			const bool pane = sheet && lampPane( s );	// mrt-211: one that lamp paths pass too
			// mrt-207: rough glass that the camera sees first, from outside, and wide (surface.h looksPast): lamp paths are joined to the
			//  camera here, as at a rough mirror, and it is no glass to the look then. frostQ: the density of the camera's paths here
			gmVector3 frostFace;
			const bool frostJoin = lamp.everywhere && lt.first && entering && lampFrostWide( s, settings.glossCone ) && lampFace( s, hit, ng, frostFace );
			// or wide and seen through clear glass (or by a sharp mirror share), from either side: the lamp paths' hits near here are
			//  merged, below. frostQ: 1 / ( pi rad^2 ) then
			const bool frostSeen = !frostJoin && merges.on && lamp.everywhere && eyeLen > 0 && eyeLen < lampimage::FAR && lampFrostKept( s, settings.glossCone ) && lampFace( s, hit, ng, frostFace );
			const double frostAt[3] = { p[0], p[1], p[2] }, frostRad = frostSeen ? mrt::merge::radius( merges.coef, eyeDist + tHit, merges.fromEye( frostAt ) ) : 0.0;
			const double frostQ = frostJoin ? lampSeenAt( p, dot( d, frostFace ) < 0.0 ? frostFace : -frostFace ) : frostSeen ? mrt::merge::seen( frostRad ) : 0.0;
			if( frostJoin || frostSeen ) eyeLen = -1;
			if( frostSeen ) far.on = false;		// (a surface seen before it, by whose sharp mirror share the path came, was looked at: that look's density is not this path's)
			if( m->getBlur() > 0.0 && !sheet ) x2.on = false;		// (a sheet has no blur here)
			// seen through glass first: no lamp path gets to the camera. But through a pane, straight on (mrt-211: goOn, below)
			if( !pane ) lt.first = false;
			if( eyeLen >= 0 && ( eyeLen >= lampimage::FAR || !( lamp.passes( s ) || pane ) ) ){ eyeLen = -1;  behind = behindM = false; }	// (but by mrt-174)
			if( ptsLen >= 0 && ( ptsLen >= lampimage::FAR || pane || !lampGlass( s ) ) ) ptsLen = -1;
			if( lt.q > 0.0 ){
				if( lamp.passes( s ) ) lt.glass = lamp.startsAt( s );
				else if( !pane ) lt.q = 0.0;		// (a pane passed straight on is no vertex: nothing changes)
			}
			// Beer: the ray crossed the inside (refract_extinct is per unit length), here from the last thin-walled sheet in it
			if( !entering && !sheet ) beerIn( s, tHit );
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
					lambda = disperse( ul, colour );		// (mrt-203: or the pass's, as its lamp paths')
					beta = mul( beta, colour );
				}
				ior = m->getRefractIndexAt( lambda );
			}
			const double eta = entering ? 1.0 / ior : ior;
			const gmVector3 nn = facing ? n : -n;		// faces the incoming ray
			// blur: a rough GGX dielectric (mrt-95, microfacet.h; Walter et al. 2007),
			//  unless `gloss_cone on`. The ray meets a sampled visible microfacet normal
			//  nm in place of nn: Fresnel picks reflection or refraction at nm, and what
			//  does not get out from there goes on to other facets (surface.h RoughGlass)
			const double blurK = m->getBlur();
			const bool rough = blurK > 0.0 && !sheet && !settings.glossCone;
			const double roughA = rough ? ggx::blurAlpha( blurK, ior ) : 0.0;
			SurfGlass frost;
			std::optional<GlassFilm> frostFilm;
			const bool facetsOn = material::blurFacets;		// (off: one facet, the lines of before; they go with the switch)
			// a film's colour in a spectral scene is each wavelength's own: over many facets it is taken in the bands' shares
			const bool frostBands = rough && facetsOn && spectralOn && lambda > 0.0 && m->hasThinFilm();
			if( rough ){
				frostFilm.emplace( s, m, p, time, ior, entering, frostBands );
				frost.init( toLw( nn ), toLw( -d ), roughA, eta, frostFilm->get() );
			}
			// what facets took of the light, c, in lane k
			auto facetLane = [&]( const gmVector3& c, int k ) -> gmVector3 { return frostBands ? gmVector3( 1, 1, 1 ) * spectral::byBands( c, lam[k] ) : c; };
			// LampTrack::q of a path that goes on from here toward unit vector wi. pb: rough glass's density that way
			auto qPast = [&]( const gmVector3& wi, bool reflected, double pb ) -> double {
				// mrt-207: the camera's density toward wi
				if( frostJoin || frostSeen ) return pb > 0.0 ? frostQ * frost.dens( toLw( wi ), pb ) * lamp.tilt( dot( wi, n ), dot( wi, frostFace ) ) : 0.0;
				if( !( lamp.everywhere && lt.q > 0.0 ) ) return lt.q;
				// mrt-180 (a lamp path enters where this one leaves: 1 / eta^2)
				//  (mrt-207: the face by ng, the normal without relief: a ball or a flat face has no other)
				gmVector3 face;
				if( !lampFace( s, hit, ng, face ) ) return 0.0;
				const double q = lt.q * lamp.tilt( dot( wi, n ), dot( wi, face ) ) * lamp.tilt( dot( d, face ), dot( d, n ) );
				if( rough && facetsOn ) return q * frost.way( toLw( wi ) );		// (the index in it)
				return q / ( reflected ? 1.0 : eta * eta ) * ( rough ? ggx::roughWay( -d, wi, nn, roughA ) : 1.0 );
			};
			// mrt-212, light samples at rough glass: one point on each lamp with a size, one on the glowing surfaces, one direction on
			//  the environment, as at a surface and with the balance heuristic. The bounce alone found a lamp through it by chance,
			//  one path in many worth many times its share: dots that no other maker covered where a lamp shines straight onto
			//  the glass, or where lamp paths do not come. The three makers (this, the bounce, the lamp path) read ONE density,
			//  RoughGlass's with its chance: pb. Not of lamps without a size (no bounce meets them: lamp paths have always brought them
			//  here, alone) nor of glowing gas (as at a rough mirror share: the bounce's and the lamp paths').
			//  What a bounce that way would not count, this does not either: the caustic map's, the caustics solver's, the wrong side
			//  y, ny: on lamp l or glowing surface `on` (neither: the environment); Lk: each lane's radiance from there
			auto frostLit = [&]( const gmVector3& wi, double dist, double reach, double pl, const gmVector3& y, const gmVector3& ny,
					Light* l, surface_t* on, const gmVector3* Lk ){
				bool mirrors = dot( wi, nn ) > 0.0, filmed = false;
				double pb, one = 0.0;
				gmVector3 f1, Rm;		// (facetsOn: a film's colour in f1; else one, and that colour in Rm)
				if( facetsOn ) f1 = fromLw( frost.f( toLw( wi ), pb ) );
				else{
					double p1, cosM;
					one = frost.one( toLw( wi ), p1, mirrors, cosM );
					double chance = frost.fresnel( cosM );
					Rm = gmVector3( chance, chance, chance );
					filmed = one > 0.0 && m->hasThinFilm() && chance < 1.0;
					if( filmed ){
						const double n1 = entering ? 1.0 : ior, n3 = entering ? ior : 1.0;
						Rm = filmAt( s, m, p, time, n1, gmVector3( n3, n3, n3 ), gmVector3( 0, 0, 0 ) ).R( cosM );
						chance = mrt::split::pickChance( mean3( Rm ) );
					}
					if( !mirrors ) chance = 1.0 - chance;
					pb = p1 * chance;
					if( !( pb > 0.0 ) ) return;
					f1 = gmVector3( one, one, one );
				}
				if( !( max3( f1 ) > 0.0 && pl > 0.0 ) || ( blended && !mrt::lamp::glassWay( mirrors, dot( d, gface ), dot( wi, gface ) ) ) ) return;
				const double pA = l ? lampDensity( l ) : on ? lampDensity( on, time ) : lamp.envShare > 0.0 ? -1.0 : 0.0;
				// (a glowing sphere that moves is not in the map: its light is the bounce's and this sample's alone)
				if( ( l || ( on && emitterPdfArea( on ) > 0.0 ) ) && causticDropAs( pA, causticCovered && isCausticCaster( m ), causticFb || photonFallbackCaster( m, settings.glossCone ),
						causticOnly || mapsOnly( s, settings.glossCone ) ) ) return;
				ray_t sr;
				sr.set_origin( p );
				sr.set_dir( wi );
				double at[PathLanes::N], got[PathLanes::N];
				const int nTr = thinShells && spectralOn && lambda > 0.0 ? nA : 0;
				for( int k = 0; k < nTr; k++ ) at[k] = lam[k];
				gmVector3 tr( 1, 1, 1 );
				int panes;
				if( !shadowThrough( sr, gmEPSILON, reach, time, tr, at, nTr, got, &panes ) ) return;
				// do lamp paths bring it too? (as lampSampled at a surface, and lampShared past the bounce)
				gmVector3 yL = y, nL = ny;
				if( l ) l->lampLeaves( p, wi, yL, nL );		// mrt-206
				const double q = qPast( wi, mirrors, pb ) * ( far.on ? farSeen() : 1.0 ), cosL = l || on ? -dot( nL, wi ) : 1.0;
				bool share = q > 0.0 && ( frostJoin ? lamp.startsAt( s ) : lt.glass && !frostSeen ) && pA != 0.0;		// (the lamp straight onto here is no hit)
				// the caustics solver's: a chain that this glass ends (a bounce through a pane is none). It knows ways of one facet: what
				//  met more is still this sample's, as it is the bounce's (goOn, mneeTrack)
				const bool chain = l && mneeTrack && !mirrors && !panes && mneeLen < mn::MAXV && !mneeR && mneeGlass( m, settings.glossCone );
				if( chain && !share && mneeTook( l, y, mneeLen ? mneeSurf : s ) ){
					if( !facetsOn ) return;
					f1 = fromLw( frost.f( toLw( wi ), pb, true ) );
					if( !( max3( f1 ) > 0.0 ) ) return;
				}
				if( !( cosL > 0.0 ) || panes < 0 || ( panes && depth + 1 + panes >= maxVertices ) ) share = false;
				double tl;
				if( share ) for( Light* k : lightsInScene )
					if( k != l && k->stops() && k->hitBy( p, wi, tl ) && tl < reach && k->emitsToward( p ) ){ share = false;  break; }
				double w = pl / ( pl + pb );
				if( share ){
					const double sR = mrt::lamp::sampledRatio( pl, 1.0, M_PI * pb * ( fogOn ? lampTr( p, wi, dist ) : 1.0 ) );
					w = sR / ( 1.0 + sR + ( pA < 0.0 ? lamp.weightEnv( toD( p ), toD( wi ), pl, q ) : lamp.weight( toD( yL ), toD( -wi ), cosL, pA, q, l ) ) );
				}
				// Beer's law on the side wi is on, as the bounce would have it
				GlassList in = inside;
				if( beerOn && !mirrors ){ if( entering ) in.enter( s );  else in.leave( s ); }
				const double med = mediaOn ? mediaTr( p, wi, dist ) : 1.0, mt = facetsOn ? med / pl : one / pl * med;
				auto lane = [&]( int k ) -> gmVector3 {
					gmVector3 c;
					if( facetsOn ) c = facetLane( f1, k );
					else{
						c = filmed && spectralOn && lambda > 0.0 ? gmVector3( 1, 1, 1 ) * spectral::reflectance( Rm, lam[k] )[0] : Rm;
						if( !mirrors ) c = gmVector3( 1, 1, 1 ) - c;
					}
					c = mul( mul( bet[k], c ), Lk[k] ) * mt;
					if( in.n && ( l || on ) ) c = mul( c, beer( in.top(), dist, lam[k] ) );
					return thinShells ? nTr ? c * got[k] : mul( c, tr ) : c;
				};
				if( lampCheck.on && share ) LampCheck::add( lampCheck.sample[0], lane( 0 ) * ( nA > 1 ? lone : 1.0 ) );
				mark( finds::Way::S, finds::SAMPLE, share );
				addLanes( [&]( int k ){ return lane( k ) * w; }, chain ? mneeFrom.rdepth : rdepth );
			};
			// every hit within frostRad stands for a lamp path that came here, as at a surface (lampMerged, below), with the glass's f and
			//  the one density of the bounce and the light samples. The face is met from two sides: a hit counts on the one it came to
			if( frostSeen && frostQ > 0.0 ){
				const double norm = frostQ / merges.paths;
				const int setN = spectralOn ? spectralLanes() : 1;
				const bool classes = merges.classes(), carved = !reliefFree( m );
				uint64_t took = 0;
				merges.each( frostAt, frostRad, [&]( const merge::Hit& h ){
					if( h.s != s || h.more <= bounces || h.v + depth >= maxVertices ) return;
					const gmVector3 wi( h.wi[0], h.wi[1], h.wi[2] );
					const double cg = dot( wi, frostFace );
					if( ( cg > 0.0 ) != h.outer ) return;
					if( blended && !mrt::lamp::glassWay( dot( wi, nn ) > 0.0, dot( d, gface ), dot( wi, gface ) ) ) return;
					if( ( classes && frost.narrow( toLw( wi ) ) > h.past ) || ( h.fogged && frost.fogTakes( toLw( wi ) ) ) ) return;		// (a wider surface behind it collects it, or the fog)
					double pb;
					const gmVector3 f1 = fromLw( frost.f( toLw( wi ), pb ) );
					const double dens = pb > 0.0 ? frost.dens( toLw( wi ), pb ) * ( carved ? lamp.tilt( dot( wi, n ), cg ) : 1.0 ) : 0.0;		// (relief: the hit's F is without this surface's tilt)
					const double r = mrt::merge::ratio( lamp.paths(), fabs( (double)h.kF ), frostQ, dens );
					if( !( r > 0.0 && max3( f1 ) > 0.0 ) ) return;
					const double w = mrt::lamp::share( r, h.kF < 0.0f ? (double)h.sX : 1.0 + (double)h.sX );
					const gmVector3 P = lightOf( h );
					auto light = [&]( int k ){ return mul( bet[k], mul( facetLane( f1, k ), P ) ) * ( spectralOn ? norm * h.lane[( hero0 + k ) % setN] : norm ); };
					took++;
					if( learn::here ) learn::hit( h.tell, pixSamp.pixel, mean3( light( 0 ) ) * ( nA > 1 ? lone : 1.0 ) * w * sampleIs, w );
					if( lampCheck.on && h.kind != merge::Hit::NONE ) LampCheck::add( lampCheck.merged[h.kind], light( 0 ) * ( nA > 1 ? lone : 1.0 ) );
					if( finds::on ) finds::mark( ways.with( finds::Way::S ).to( h.tell ), finds::MERGED, true );
					addLanes( [&]( int k ){ return light( k ) * w; }, rdepth );
				} );
				merges.asked.fetch_add( 1, std::memory_order_relaxed );
				merges.taken.fetch_add( took, std::memory_order_relaxed );
			}
			if( rough ){
				const double inf = std::numeric_limits<double>::infinity();
				gmVector3 Lk[PathLanes::N], y, ny, wi;
				double a, b, e, unused, pA;
				int li = -1;
				for( Light* l : lightsInScene ){
					li++;
					if( !l->isArea() || ( l->isTraced() && !settings.lightSampling ) || !l->emitsToward( p ) ) continue;
					sample2D( depth, PSLOT_LIGHT + li, a, b );
					y = l->pointAt( p, a, b );
					wi = y - p;
					const double dist = wi.length(), spk = l->getIsSpot() ? l->spotToward( p - y ) : 1.0;
					if( !( dist > gmEPSILON && spk > 0.0 ) ) continue;
					wi = wi / dist;
					for( int k = 0; k < nA; k++ ) Lk[k] = lightAt( l, lam[k], lam[k] ) * ( M_PI / l->solidAngle( p ) * spk );
					frostLit( wi, dist, dist - gmEPSILON, l->pdfToward( p, wi, dist ), y, lampNormal( l, p, y ), l, nullptr, Lk );
				}
				if( !emitters.empty() ){
					surface_t* on = nullptr;
					sample2D( depth, PSLOT_EMIT_A, a, b );
					sample2D( depth, PSLOT_EMIT_B, e, unused );
					const gmVector3 E = sampleEmitter( p, e, a, b, y, ny, pA, &on, time );
					wi = y - p;
					const double dist = wi.length();
					if( dist > gmEPSILON ){
						wi = wi / dist;
						const double cosY = -dot( ny, wi );
						for( int k = 0; k < nA; k++ ) Lk[k] = E;
						if( cosY > 1e-6 && pA > 0.0 ) frostLit( wi, dist, dist * ( 1.0 - 1e-4 ) - gmEPSILON, pA * dist * dist / cosY, y, ny, nullptr, on, Lk );
					}
				}
				if( env ){
					sample2D( depth, PSLOT_ENV, a, b );
					const gmVector3 Le = env->sample( a, b, wi, e );
					for( int k = 0; k < nA; k++ ) Lk[k] = Le;
					if( e > 0.0 ) frostLit( wi, inf, inf, e, p, wi, nullptr, nullptr, Lk );
				}
			}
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
			if( frostBands && coloured ) Fc = spectral::bandShares( Fc );
			if( coloured )
				F = mrt::split::pickChance( mean3( Fc ) );
			if( !rough )
				sample2D( depth, PSLOT_BSDF, u, v );
			sample2D( depth, PSLOT_CHOICE, c, c2 );
			// the ray goes on as the reflection or the refraction; false: it is lost. share:
			//  1 over the chance this way was kept with, its part of the light comes on top; NULL: Fresnel picked it, and cancels
			//  mirrored: at the first facet; reflected: as the ray leaves (rough glass: later facets may have turned it)
			auto goOn = [&]( bool mirrored, const double* share ) -> bool {
				gmVector3 wi;
				RayDiff out;
				bool reflected = mirrored;
				int facets = 1;
				if( rough && facetsOn ){
					// no ray differentials through a rough surface (as the cone had none)
					mrt::lw::V3<double> way = toLw( mirrored ? d + nm * ( 2.0 * cosI ) : d * eta + nm * ( eta * cosI - cosT ) ), took;
					if( !frost.onward( way, reflected, took, facets ) ) return false;
					wi = fromLw( way );
					for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], facetLane( fromLw( took ), k ) );
				}
				if( eyeLen >= 0 || ptsLen >= 0 ){
					const int len = ptsLen >= 0 ? ptsLen : eyeLen;
					const double part = mirrored ? F : 1.0 - F;
					// (mrt-211: the lamp images' points end at a pane; mrt-207: and at a film, relief, rough glass)
					eyeK = pane || !lampGlass( s ) ? 0.0 : bounces == 0 ? mrt::split::along( eyeK, part, eyeW(), len )
						: mrt::split::alongOne( eyeK, part, eyeW(), len );
					eyeT = eyeT * part;
					eyeKept = eyeLit();
					eyeLobe = false;
					if( ptsLen >= 0 ) ptsLen++;
					ptsE = 0.0;
				}
				if( eyeCode ) eyeCode = lampThinGoes( s ) ? mrt::thin::step( eyeCode, reflected, sheet, m->hasThinFilm() ) : 0;
				// mrt-211: a pane that mirrors is glass to the look; one passed only makes the way longer
				if( eyeLen >= 0 ){ eyeLen += reflected || !sheet;  eyeDist += tHit; }
				else if( lt.cls > 0 || lt.foggy ) eyeDist += tHit;		// (mrt-212)
				if( reflected ) lt.first = false;
				if( mneeTrack ){
					if( !reflected && facets == 1 && !sheet && mneeGlass( m, settings.glossCone ) && mneeLen < mn::MAXV && !mneeR ){
						if( mneeLen++ == 0 ) mneeSurf = s;
					}
					else if( reflected && sheet && mneeLen == 0 && mneeMirror( m ) ){ mneeLen = 1;  mneeR = true;  mneeFlat = mneeFaint = false; }	// mrt-108
					else mneeTrack = false;
				}
				// a coloured film in a spectral scene: each lane's own part
				const bool byLane = coloured && spectralOn && lambda > 0.0;
				if( byLane ){
					const double over = share ? *share : 1.0 / ( mirrored ? F : 1.0 - F );
					for( int k = 0; k < nA; k++ ){
						const double r = frostBands ? spectral::byBands( Fc, lam[k] ) : spectral::reflectance( Fc, lam[k] )[0];
						bet[k] = bet[k] * ( ( mirrored ? r : 1.0 - r ) * over );
					}
				}
				if( share ){
					const gmVector3 one( 1, 1, 1 ), fR = coloured ? Fc : one * F;
					if( !byLane ) mulAll( ( mirrored ? fR : one - fR ) * *share );
					if( mirrored ) pixSamp.branch = mrt::split::name( pixSamp.branch, depth );
				}
				else if( coloured && !byLane )
					for( int k = 0; k < nA; k++ )
						bet[k] = mirrored ? mul( bet[k], Fc ) / F : mul( bet[k], gmVector3( 1, 1, 1 ) - Fc ) / ( 1.0 - F );
				if( rough && !facetsOn ){
					wi = reflected ? d + nm * ( 2.0 * cosI ) : d * eta + nm * ( eta * cosI - cosT );
					const double w = ggx::roughWeight( d, wi, nn, roughA, !reflected );
					if( w <= 0.0 ) return false;		// scattered to the wrong side
					scaleAll( w );
				}
				else if( rough ){}		// (its way: above)
				else if( reflected ){
					wi = d + nn * ( 2.0 * cosI );
					out = specDiff( nn, facing ? 1.0 : -1.0, texfilter::OffGlass() );
				}
				else if( sheet ){
					// straight through: not a vertex for MIS (see the top); only the
					//  distance and the vertex count are noted
					tShell += tHit;
					shellHops++;
					if( ++shellRun > LAMP_PANES ){ lt.q = 0.0;  lt.first = false; }		// mrt-211: no lamp path passes more
					ray.set_origin( p );
					pixSamp.primary = false;
					return true;
				}
				else{
					wi = d * eta + nn * ( eta * cosI - cosT );
					double blur = m->getBlur();
					if( blur <= 0.0 )
						out = specDiff( nn, facing ? 1.0 : -1.0, texfilter::IntoGlass{ eta } );
					if( blur > 0.0 ){
						gmVector3 a, b;
						wi.normalize();
						frameAround( wi, a, b );
						wi = wi + a * ( blur * ( u - 0.5 ) ) + b * ( blur * ( v - 0.5 ) );
					}
				}
				if( wi.length() <= gmEPSILON )
					return false;
				if( blended && !mrt::lamp::glassWay( reflected, dot( d, gface ), dot( wi, gface ) ) ) return false;
				if( pane ) lt.glass = lt.q > 0.0;		// (mrt-211: a vertex now, as glass that mirrors)
				gmVector3 to = wi;
				to.normalize();
				double pb = 0.0;		// mrt-212: rough: the density toward wi, with Fresnel's chance (not what glass_split kept)
				if( rough && facetsOn ) pb = frost.pdf( toLw( to ) );
				else if( rough ){
					double p1, c1;
					bool back;
					frost.one( toLw( to ), p1, back, c1 );
					if( back == reflected ) pb = p1 * ( reflected ? F : 1.0 - F );
				}
				lt.q = qPast( to, reflected, pb );
				if( frostJoin || frostSeen ){
					lt.glass = frostJoin && lt.q > 0.0 && lamp.startsAt( s );
					lt.cls = lt.q > 0.0 && merges.classes() ? frost.narrow( toLw( to ) ) : 0;		// (mrt-212: a wider surface behind it collects)
					lt.foggy = lamp.fogRays && lt.q > 0.0 && merges.classes() && frost.fogTakes( toLw( to ) );
					if( lt.cls > 0 || lt.foggy ) eyeDist += tHit;
				}
				if( causticCovered && !isCausticCaster( m ) )
					causticCovered = false;		// photons don't come this way
				if( photonFallbackCaster( m, settings.glossCone ) ) causticFb = true;
				if( mapsOnly( s, settings.glossCone ) ) causticOnly = true;
				if( beerOn && !reflected ){ if( entering ) inside.enter( s );  else inside.leave( s ); }		// mrt-203
				specular = true;
				leaves( sheet ? finds::Way::M : finds::Way::S );
				frostLeft( pb );
				pPrev = p;
				tShell = 0.0;
				shellRun = 0;
				prevFog = false;
				ray.set_origin( p );
				ray.set_dir( wi );
				ray.diff = out;
				pixSamp.primary = false;
				return true;
			};
			if( bounces == 0 ) splitting = true;
			if( splitting && bounces == 0 && ( sheet || sin2T < 1.0 ) && numWaiting < mrt::split::MAX_WAITING && depth < mrt::split::LONG ){
				// both ways (glass_split.h): the stronger one waits
				const gmVector3 one( 1, 1, 1 ), fR = coloured ? Fc : one * F, fT = one - fR, b = meanBeta();
				const double wR = max3( mul( b, fR ) ), wT = max3( mul( b, fT ) );
				const double kR = mrt::split::keep( wR, c, depth ), kT = mrt::split::keep( wT, c2, depth );
				bool reflected = kR > 0.0;
				if( !reflected && kT <= 0.0 )
					break;
				if( reflected && kT > 0.0 ){
					reflected = wR <= wT;
					const Branch here = branchNow( depth );
					if( goOn( !reflected, reflected ? &kT : &kR ) )
						waiting[numWaiting++] = branchNow( depth );
					take( here );
				}
				if( !goOn( reflected, reflected ? &kR : &kT ) )
					break;
				continue;
			}
			const bool through = sheet && !( c < F );
			if( !goOn( c < F, NULL ) )
				break;
			if( ends( c2, depth, through ) )
				break;
			if( through && deadAll() )
				break;
			continue;
		}

		////////// direct light: evalF(wi) = BSDF x cos, pdfB(wi) = the bounce's pdf //////////
		// (a subsurface walk's exit comes back here, walkExit: there the surface is
		//  a white Lambertian boundary, the walk's throughput already holds the colour)
	shadeVertex:
		// mrt-194 (cloth.h): a thin sheet of cloth: matt toward both sides, f on the whole sphere
		const bool sheet = !walkExit && !onHair && m->isCloth();
		const bool isMetal = !walkExit && !onHair && !sheet && m->isMetal();
		const bool layered = !walkExit && !onHair && !sheet && m->isLayered();	// principled layers (principled.h)
		// mrt-102: a layered material's pdf depends on the wavelength (its albedo and f0;
		//  the traced walk's is stochastic): the hero alone from here, before its light samples
		if( layered ) terminateSecondary();
		// each lane's albedo (the hero's is albedo)
		gmVector3 albedoK[PathLanes::N];
		albedoK[0] = albedo;
		for( int k = 1; k < nA; k++ )
			albedoK[k] = refl ? gmVector3( 1, 1, 1 ) * refl->at( lam[k] ) : spectral::reflectance( albedoRGB, lam[k] );
		gmVector3 R = ( !walkExit && !onHair && !sheet && !isMetal && !layered && m->isReflective() ) ? m->getReflect() : gmVector3();
		for( int ch = 0; ch < 3; ch++ ) R[ch] = std::min( 1.0, std::max( 0.0, R[ch] ) );
		// each lane's R, and the 1 - R it leaves; R itself is for the picks
		gmVector3 RK[PathLanes::N], leftK[PathLanes::N];
		for( int k = 0; k < nA; k++ ){
			RK[k] = spec ? spectral::reflectance( R, lam[k] ) : R;
			leftK[k] = gmVector3( 1.0 - RK[k][0], 1.0 - RK[k][1], 1.0 - RK[k][2] );
		}
		// a fluorescent dye on a diffuse surface (spectral.h; spectral scenes only): the
		//  base reflects 1 - a(lambda) of the light (kd), and the dye gives out
		//  F(lambda) (kfl) of the light at shorter wavelengths, read at lamS (one
		//  wavelength drawn for the light samples here)
		const spectral::Fluorescence* fl = ( !walkExit && !onHair && !isMetal && !layered && lambda > 0.0 )
			? m->getFluorescence() : nullptr;
		gmVector3 kdK[PathLanes::N];
		for( int k = 0; k < nA; k++ )
			kdK[k] = onHair ? gmVector3()
				: walkExit ? gmVector3( 1.0, 1.0, 1.0 )
				: fl ? mul( albedoK[k], leftK[k] ) * ( 1.0 - fl->absorb( lam[k] ) )
				: mul( albedoK[k], leftK[k] );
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
					kflK[k] = leftK[k] * fl->reemission( lam[k] );
					flRatioK[k] = spectral::white( lamSK[k] ) / spectral::white( lam[k] ) * srcK[k];
				}
			}
		}
		auto any = []( const gmVector3& f ){ return f[0] + f[1] + f[2] > 0.0; };
		// thin-walled sheets before a light: what they let through at each lane, and after those at each
		//  wavelength a dye here takes in (shadowThrough); no spectrum: RGB
		double trLam[2 * PathLanes::N], trAt[2 * PathLanes::N];
		const int nTr = spec && thinShells ? fl ? 2 * nA : nA : 0;
		for( int k = 0; k < nTr; k++ ) trLam[k] = k < nA ? lam[k] : lamSK[k - nA];
		auto sheets = [&]( const gmVector3& tr, int k ) -> gmVector3 { return nTr ? gmVector3( 1, 1, 1 ) * trAt[k] : tr; };
		// the diffuse's pick: the lanes' mean albedo (mrt-102: one pdf for all of them)
		double aD = fl ? mean3( kdK[0] + kflK[0] ) : mean3( kdK[0] );
		if( nA > 1 ){
			for( int k = 1; k < nA; k++ ) aD += fl ? mean3( kdK[k] + kflK[k] ) : mean3( kdK[k] );
			aD /= nA;
		}
		const double aR = mean3( R );
		// does a point of the lamp images that came here as this path did go on by a narrow lobe of the body, and share it (a marked cell)?
		//  Then a black body's lobe has its picks too: all who share a light must be able to find it
		const bool ptsBody = lampImages.bodies && !walkExit && ( ptsLen >= 0 || eyeLen >= 0 ) && lampImageBodyOn( s ) && ptsMarked() > 0.0;
		//  (mrt-202: nor may a dyed body, black at this path's wavelengths, leave its highlight unpicked: lamp paths count on it, lampAnyBody)
		const double pMirror = ptsBody || ( fl && lampLanes ) ? std::min( MIRROR_MOST, mirrorPick( aR, aD ) ) : mirrorPick( aR, aD );		// (lamp_paths.h: the lamp images' points read it too, mrt-193)
		// subsurface: its share of the diffuse. The random walk (default) takes it at
		//  every vertex, as a lobe of the bounce; the profile takes its share of the
		//  first hit's direct light only
		const double sss = ( !walkExit && m->hasSubsurface() && !layered && !onHair && !sheet
				&& ( m->subsurfaceWalk() || rdepth == 0 ) ) ? m->getSubsurfaceStrength() : 0.0;

		// the surface (gpu/shared/surface.h), as the lamp paths have it: what the material and the maps say here (hit.h: a metal's or
		//  the layers' base roughness, a highlight's roughness and strength, widened by the bump that the pixel averaged away,
		//  skin.h), each lane's colours, the side it is seen from.
		//  The Phong highlight is by default a GGX lobe ks (1 - R) GGX(F0 0.04) over the diffuse, the diffuse coupled
		//  to it (Kelemen & Szirmay-Kalos 2001; mrt-97, microfacet.h), or by the lobes' table (mrt-194, skin.h): skin's two
		//  and its fuzz, or one whose roughness the maps give; `shading phong` keeps the 2007 direct-light highlight (ks).
		//  Hair and `layers weighted` have an f of their own below (of the last the frame alone is the surface's)
		const bool own = onHair || walkExit, weighted = layered && settings.layersWeighted;
		SurfLook look = own ? surfMatt() : surfLook( m, settings.shadingPhong, hit.mapRough, hit.mapSpec, hit.bumpVar );
		if( weighted ) look.kind = mrt::surf::METAL;
		const bool ggxSpec = look.kind == mrt::surf::GLOSS || look.kind == mrt::surf::LOBES, gen = look.kind == mrt::surf::LOBES;
		const double ks = !own && !sheet && !isMetal && !layered && settings.shadingPhong ? m->getSpecularStrength() * hit.mapSpec : 0.0;
		const gmVector3 left( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] );		// (for the picks; leftK: each lane's)
		// thin film (thin_film.h), per lane: a bare metal's index comes from its f0
		std::optional<thinfilm::Film> filmK[PathLanes::N];
		LwFilm lwFilm[PathLanes::N];
		SurfColours colK[PathLanes::N];
		gmVector3 f0;
		// (the fuzz's albedo and the picks: one number for all lanes, from its RGB)
		const double topFuzz = look.sheen > 0.0 ? max3( skin::fuzzColour( albedoRGB, m->getLayers()->sheenTint ) ) : 0.0;
		for( int k = 0; k < nA; k++ ){
			gmVector3 f0k;
			if( isMetal || layered ){
				f0k = spec ? spectral::reflectance( toLinear( m->getMetal()->f0 ), lam[k] ) : toLinear( m->getMetal()->f0 );
				if( k == 0 ) f0 = f0k;
				filmK[k] = surfFilm( s, m, p, time, f0k );
			}
			lwFilm[k].f = filmK[k] ? &*filmK[k] : nullptr;
			colK[k] = surfColours( m, look, albedoRGB, kdK[k], leftK[k], f0k, &lwFilm[k], spec ? lam[k] : 0.0 );
		}
		Surf surf;
		surf.init( look, SurfSide{ toLw( p ), toLw( wo ), toLw( ns ), toLw( ngs ), toLw( faceS ), relief, solid, false },
			pMirror, SurfMeans{ aD, surfMean( toCols( left * look.ks ) ), topFuzz }, colK[0] );
		auto toLocal = [&]( const gmVector3& v ){ return fromLw( surf.toLocal( toLw( v ) ) ); };
		std::optional<principled::Layered> lay;
		if( weighted )
			lay.emplace( *m->getLayers(), isMetal, f0, look.ax, look.ay, albedo, fromCols( colK[0].fuzz ), topFuzz, fromLw( surf.woL ), filmK[0] ? &*filmK[0] : nullptr );
		// a dye's light (its colour in place of the body's)
		auto evalFl = [&]( const gmVector3& wi, double diffuseShare, int k ) -> gmVector3 {
			return kflK[k] * ( surf.dyed( toLw( wi ), diffuseShare ) * surf.through( toLw( wi ) ) ); };

		// hair (hair_bsdf.h): x along the strand, z = wo across it, h = where
		//  across the fibre's width the ray struck (the tube's normal on y)
		// a `curves` file's colour at this point of the strand replaces hair_color (hair.h)
		std::optional<hairbsdf::At> hb;
		if( onHair ) hb.emplace( static_cast<hairSurface*>( s )->at( hit, wo ) );

		auto evalF = [&]( const gmVector3& wi, double diffuseShare, int k ) -> gmVector3 {
			if( hb )
				return hb->evalCos( wi ) * surf.through( toLw( wi ) );
			if( lay )
				return lay->evalCos( toLocal( wi ) ) * surf.through( toLw( wi ) );
			return fromCols( surf.f( toLw( wi ), colK[k], diffuseShare ) );
		};
		auto pdfB = [&]( const gmVector3& wi ) -> double {
			if( hb )
				return hb->pdf( wi );
			if( lay )
				return lay->pdf( toLocal( wi ) );
			return surf.pdf( toLw( wi ) );
		};
		// the 2007 Phong highlight (`shading phong`; not for metals), as Whitted draws it
		const int phongN = m->getPhongExponent();
		auto highlight = [&]( const gmVector3& wi ) -> double {
			if( ks <= 0.0 || surf.through( toLw( wi ) ) <= 0.0 ) return 0.0;
			double c = dot( ns, wi );
			if( c <= 0.0 ) return 0.0;
			gmVector3 r = ns * ( 2.0 * c ) - wi;
			return ks * pow( std::max( 0.0, dot( wo, r ) ), phongN );
		};

		// mrt-118 path guiding: a guided vertex aims its non-mirror bounce by the SD-tree's
		//  leaf at p with probability ALPHA, else by the BSDF as below, so its bounce pdf
		//  is the mixture pdfMix (the light samples' MIS takes it too: pdfL). Only where the
		//  BSDF has an exact f and pdf and one bounce rule: not hair, the traced layers and
		//  rough metals (their pdf serves the weights only, facets.h), a dye (its re-emission), the subsurface lobe, an invalid
		//  weighted stack, or the photon map's vertex (its drop rule depends on the lobe)
		const bool caustVertex = caustics && !causticLooked && !walkExit && !sheet && !isMetal && !layered && aD > 0.0;
		int gLeaf = -1;
		const guiding::SDTree* gTree = gSamp;
		auto gFit = [&](){ return !hb && !sheet && !isMetal && !( layered && !lay ) && !fl && !gen && sss <= 0.0 && !( lay && !lay->valid() ) && !caustVertex; };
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
		//  so no hit is over f cos Le / ( nL pl ), about the light itself. Not where no
		//  bounce follows: the samples would bring light that the bounces never do. Not where the
		//  bumped normal faces away from the eye: the bounce there has another density
		//  mrt-206: and of a lamp without a size, all of its light: no bounce can hit one. That one where the path ends too, as a metal's (roughLast)
		const double glossA = pMirror > 0.0 && !settings.glossCone && m->getGloss() > 0.0 ? ggx::glossAlpha( m->getGloss() ) : 0.0;
		SurfMirror glossy;		// (mrt-207: the one description of it, surface.h; the lamp paths' too)
		if( glossA > 0.0 ) glossy.init( toLw( ns ), toLw( wo ), glossA );
		const bool roughLast = glossA > 0.0 && settings.glossLightSamples && dot( wo, ns ) > 0.0, roughMirror = roughLast && !last;
		// f cos / R toward wi; pm: the bounce's density
		auto mirrorF = [&]( const gmVector3& wi, double& pm, bool bare = false ) -> double {		// (bare: from a lamp without a size)
			pm = 0.0;
			if( !( bare ? roughLast : roughMirror ) || dot( wi, ns ) <= 0.0 ) return 0.0;
			double p1;
			const double f1 = glossy.f( toLw( wi ), p1 );
			pm = pMirror * p1;
			return f1 * surf.through( toLw( wi ) );
		};

		// mrt-160: can a lamp path come here, by way of the same surfaces? lampG: the true
		//  normal on the camera's side; lampQ: LampTrack::q if it goes on as matt
		//  (mrt-169, mrt-202: a metal or traced layers too, lampGloss below; not `layers weighted`)
		// mrt-193: seen through glass, any number of surfaces: the lamp paths' hits near here are merged (below)
		//  (or by a sharp mirror share, eyeMirror)
		const bool lampMerged = merges.on && eyeLen > 0 && !walkExit;
		const bool lampFar = lampMerged;		// seen through glass
		if( eyeLen >= 0 ){ behind = eyeLen > 0 && !eyeMirror;  behindM = eyeLen > 0 && eyeMirror; }
		const int eyeWas = walkExit ? -1 : eyeLen;		// (the mirror share below goes on from it)
		const int ptsWas = walkExit ? -1 : ptsLen >= 0 ? ptsLen : eyeLen;		// (and the points' way, by a narrow lobe too)
		ptsLen = -1;
		mirrorSince = false;
		eyeLen = -1;
		eyeCode = 0;
		const bool lampSeen = lt.seen() || lampFar;
		const bool lampSmooth = ( lampSeen || lt.q > 0.0 ) && !lay && !onHair && !walkExit
			&& !( spectralOn && lampSpectralEnd( m ) );		// (mrt-201)
		// mrt-207: relief has lamp paths too (lamp_paths.cc `carved`): the face is asked of the normal without it, ng, lamp::tilt and
		//  the densities take ns, f has the terminator. Its mirror share too (lampReliefMirror, lampRough), else that is the bounce's alone, and lt.q ends there
		const bool carved = !reliefFree( m );
		// a sheet is lit from both sides: there no cosine says that a lamp path cannot come (surface.h SHEET)
		// (nor does one at a hair: gpu/shared/strand.h)
		auto cosTo = [&]( const gmVector3& wi, const gmVector3& N ) -> double { const double c = dot( N, wi );  return onHair ? 1.0 : sheet ? fabs( c ) : c; };
		gmVector3 lampG;
		bool lampOk = lampSmooth && lampFace( s, hit, ng, lampG );
		if( lampOk ){
			if( !ngFront ) lampG = -lampG;
			lampOk = dot( lampG, wo ) > 0.0;
			// (from behind a relief's normal all but a matt surface is seen by a lobe that never goes there from the lamp: a lamp path
			//  that came that way by the diffuse's draw would carry thousands of times its light. lamp_paths.cc: the same)
			if( relief && !sheet && !lampSeen && dot( ns, wo ) <= 0.0
				&& ( isMetal || layered || m->hasLobes() || m->getSpecularStrength() > 0.0 || m->hasSubsurface() ) ) lampOk = false;
		}
		double lampQ = 0.0;
		if( lampOk && !isMetal && !layered && !gen && !sheet && aD > 0.0 && m->getSpecularStrength() <= 0.0 && !m->hasSubsurface() ){		// (mrt-194: skin is never matt, lamp_paths.cc `lobed`)
			lampQ = lampFar ? 1.0 : lampSeen ? lampSeenAt( p, lampG ) : lt.q;
			if( lampQ > 0.0 && !lampSeen && nearHere() ) lampQ = mrt::nearjoin::shared( lampQ, near.k * merges.K[mrt::nearjoin::EVEN], nearAt( pPrev, p, dot( lampG, wo ) ) );		// mrt-212
		}
		double nearHereK = 0.0;		// mrt-212: x1 was joined to places here: from() x K over what the way between lets by. nearTo( q, wi ): q with that join in it
		// mrt-169: or seen directly and glossy or waxy (the highlight's lobe; a random walk's share
		//  of the diffuse): a lamp path joins here too, with the whole f (Scene::lampPath). The
		//  weight takes the bounce's density toward wi (Surface::dens, after the bounce), its
		//  lobe pick from the material's own colour (weighIn): lampPc x that. Not the profile's subsurface,
		//  whose bounce carries the whole albedo while its light samples carry 1 - sss. A metal or
		//  layered surface: lampBsdf
		const bool lampBody = aD > 0.0 || ( spectralOn && lampAnyBody( m ) );
		bool lampGloss = false, lampBsdf = false;
		double lampPc = 0.0;
		auto weighIn = [&](){ if( ggxSpec || isMetal || layered ) surf.weighIn( surfPlain( m, look, left, linear ), surfTextured( m ) ); };
		if( lampOk && sheet ){		// (as a matt surface, but for its side's share, Surface::dens, where it is seen first)
			lampPc = !lampSeen ? lt.q : lampFar ? 1.0 : lampSeenAt( p, lampG );
			lampGloss = aD > 0.0 && lampPc > 0.0;
		}
		else if( lampOk && lampSeen && ( isMetal || layered ) ){
			lampPc = lampFar ? 1.0 : lampSeenAt( p, lampG );
			lampGloss = lampBsdf = lampPc > 0.0;
		}
		else if( lampOk && ( isMetal || layered ) ){		// mrt-202: further along they go on from it too, as below
			lampGloss = lampBsdf = lt.q > 0.0;
			lampPc = lt.q;
		}
		else if( lampOk && lampSeen && !( lampQ > 0.0 ) && lampBody && ( !fl || lampLanes ) && ( !m->hasSubsurface() || m->subsurfaceWalk() ) ){
			lampPc = lampFar ? 1.0 : lampSeenAt( p, lampG );
			lampGloss = lampPc > 0.0;
			if( lampGloss ) weighIn();
		}

		else if( lamp.gloss && lampOk && lt.q > 0.0 && !( lampQ > 0.0 ) && lampBody && ( !fl || lampLanes ) && ( !m->hasSubsurface() || m->subsurfaceWalk() ) ){
			lampGloss = true;		// mrt-176: further along, a lamp path goes on from it; the weight stays the first vertex's
			lampPc = lt.q;
		}

		// mrt-207: and its rough mirror share, apart from the body (lamp_paths.cc roughA). roughQ: the density of the camera's paths
		//  here, as lampPc or lt.q. Seen first, a wide one is lamp paths' too (roughJoin); a narrow one is passed, below
		//  (from behind a relief's normal, further along: no lamp path leaves it that way, so the bounce shares with none; a matt body, above, does)
		const bool roughOk = lamp.everywhere && glossA > 0.0 && lampOk && lampRough( s, settings.glossCone ) && !( relief && !lampSeen && dot( ns, wo ) <= 0.0 );
		const bool roughJoin = roughOk && lampSeen && !mrt::surf::looksPast( glossA );
		const double roughQ = roughJoin ? ( lampFar ? 1.0 : lampSeenAt( p, lampG ) ) : roughOk && !lampSeen ? lt.q : 0.0;

		// mrt-206: a hair (gpu/shared/strand.h). hairQ: as roughQ. (Seen through glass its light stays the camera's paths')
		const gmVector3 hairN = onHair && hit.getV() > 0.5 ? hairSurface::face( hit ) : n;		// (an end's disc)
		const double hairQ = !( onHair && ( lampSeen || lt.q > 0.0 ) && !lampFar && lamp.everywhere && lampHair( s ) && dot( hairN, wo ) > 0.0 ) ? 0.0
			: lampSeen ? lampSeenAt( p, hairN ) : lt.q;
		// ... where a path goes on from it: lamp::tilt's part
		auto hairWay = [&]( const gmVector3& wi ) -> double {
			return mrt::strand::onFactor( hb->pdf( wi ), dot( hairN, wo ), dot( hairN, wi ), mrt::strand::pick( toLw( hb->along() ), toLw( hairN ), toLw( wi ), toLw( wo ) ) * hb->seenFrom( wi ).pdf( wo ) ); };

		double leastX2 = inf, seenX2 = 0.0;		// (x1: how far an x2 is at least; x2: 1 / ( pi rad^2 ) of its look)
		if( merges.second && lampFar ){ const double at[3] = { p[0], p[1], p[2] };  leastX2 = merge::FAR_LOOK * merges.fromEye( at ); }
		if( lampFar ){
			far.on = true;  far.mirror = eyeMirror;  far.seen = 0.0;
		}
		// mrt-193 (merge.h): every lamp path's hit within rad of here stands for a lamp path that came
		//  here: its light toward the camera, weighed as a joined one's with 1 / (pi rad^2) in the place
		//  of the pixel's density. That number is all the camera's other makers of the path need
		//  (farSeen), so no lookup is made for them. The hit must lie on this surface, lit from the
		//  side seen, and the whole path be one the camera's bounces could make (vertices)
		// mrt-212: or this is a later surface, all before it were narrow for the path, and it collects those lamp paths for which it is
		//  wider than they (surface.h narrowness). Which, the way to the light says: `collects`. The class of x1 counts too, against the
		//  surfaces behind the hit (Hit::past)
		const bool classes = lamp.everywhere && merges.classes();
		const bool later = classes && !lampSeen && lt.cls > 0 && lampOk && ( lampQ > 0.0 || lampGloss );
		if( later && lampGloss ) weighIn();
		auto collects = [&]( const gmVector3& wi ) -> bool { return later && surf.narrow( toLw( wi ) ) < lt.cls; };
		// the points' way goes on from here by a narrow lobe of the body (lamp_image.cc bodyOn, the same numbers): in a marked cell the points,
		//  the bounce and the light samples share what is met so, and nobody else brings it
		//  (mrt-202: a spectral scene's pMirror reads the lanes: there too the points' own, which is the plain colour's)
		const double ptsPick = ptsBody || ( spectralOn && lampImages.on ) ? lampPlainPick( m, settings.tonemap != TONEMAP_NONE, ptsBody ) : pMirror, ptsPm = ptsBody ? lampPointPick( m, lampImagePasses( s ), true ) : 1.0;
		const bool ptsGo = ptsBody && ptsWas >= 0 && ptsWas < lampimage::FAR && eyeK > 0.0 && !last && bounces < lampimage::LOBES;
		if( ptsGo ) weighIn();
		auto ptsTo = [&]( const gmVector3& wi, Surf::Pass& to ) -> bool {
			return ptsGo && surf.passes( toLw( wi ), to ) && !( hit.hasTrueNormal() && dot( d, hit.getTrueNormal() ) * dot( wi, hit.getTrueNormal() ) >= 0.0 ); };
		// is a way on from here such a one, by len surfaces more, that need so many bounces (merge::Hit::pts)?
		auto ptsOwn = [&]( const gmVector3& wi, int len, int rough ) -> bool {
			Surf::Pass to;
			return ptsGo && bounces + rough < std::min( maxBounces, lampimage::LOBES ) && ptsWas + 1 + len <= lampimage::FAR && depth + 1 + len < maxVertices && ptsTo( wi, to ); };
		double seenLater = 0.0;		// 1 / ( pi rad^2 ) of its look
		if( lampMerged || later ){
			const double at[3] = { p[0], p[1], p[2] };
			const double rad = mrt::merge::radius( merges.coef, eyeDist + tHit, merges.fromEye( at ) );
			const double seenHere = rad > 0.0 ? 1.0 / ( M_PI * rad * rad ) : 0.0;
			if( later ) seenLater = seenHere;
			else far.seen = seenHere;
			const bool bodyToo = lampQ > 0.0 || lampGloss;
			if( seenHere > 0.0 && lampOk && ( bodyToo || roughJoin ) && !( later && last ) ){		// (last: no bounce left for a hit, h.more)
				const double norm = seenHere / merges.paths;
				const int setN = spectralOn ? spectralLanes() : 1;
				uint64_t took = 0;
				double tookN = 0.0;
				if( lampMerged ) lookRad = rad;
				merges.each( at, rad, [&]( const merge::Hit& h ){
					if( h.s != s || h.more <= bounces || h.v + depth >= maxVertices ) return;		// (bounces: rough mirrors passed)
					const gmVector3 wi( h.wi[0], h.wi[1], h.wi[2] );
					const double ci = cosTo( wi, ns );
					if( !( ci > 0.0 && cosTo( wi, lampG ) > 0.0 ) ) return;
					// (dens, fk( k ): of the body, or of the rough mirror share)
					auto look = [&]( double dens, auto&& fk ){
					if( !( dens > 0.0 ) ) return;
					double r = lamp.paths() * fabs( h.kF ) / ( seenHere * dens );
					if( carved ){		// (the hit's F is without this surface's tilt)
						const double t = lamp.tilt( ci, dot( wi, lampG ) );
						r = t > 0.0 ? r / t : 0.0;
					}
					if( !( r > 0.0 ) ) return;
					const double w = mrt::lamp::share( r, h.kF < 0.0f ? (double)h.sX : lamp.everywhere ? 1.0 + (double)h.sX : 1.0 );		// (lampPath: part)
					const gmVector3 P = lightOf( h );
					took++;
					const double all = mean3( mul( heroBeta(), mul( fk( 0 ), P ) ) ) * ( spectralOn ? norm * h.lane[hero0] : norm );
					if( learn::here ) learn::hit( h.tell, pixSamp.pixel, all * w * sampleIs, w );
					if( h.glass && bounces == 0 ) merge::Store::add( far.mirror ? merges.byMergeM : merges.byMerge, all );
					if( bounces == 0 && !later ) merges.tag( pixSamp.pixel, far.mirror ? ( h.glass ? merge::TAG_MIRROR_MERGED : merge::TAG_MIRROR_MERGED_MORE )
						: h.glass ? merge::TAG_MERGED : merge::TAG_MERGED_MORE, all * w );
					if( later && h.kF >= 0.0f ) tookN += all;
					if( lampCheck.on && h.kind != merge::Hit::NONE ) LampCheck::add( lampCheck.merged[h.kind], mul( heroBeta(), mul( fk( 0 ), P ) ) * ( spectralOn ? norm * h.lane[hero0] : norm ) );
					if( finds::on ) finds::mark( ways.with( surf.narrow( toLw( wi ) ) > 0 ? finds::Way::G : finds::Way::D ).to( h.tell ), finds::MERGED, true );
					if( spectralOn )		// mrt-201: the hit's light at each lane (setN: of the pass, whatever this path has left)
						addLanes( [&]( int k ){ return mul( bet[k], mul( fk( k ), P ) ) * ( w * norm * h.lane[( hero0 + k ) % setN] ); }, rdepth );
					else
					addLanes( [&]( int k ){ return mul( bet[k], mul( fk( k ), P ) ) * ( w * norm ); }, rdepth );
					};
					const int cls = classes && bodyToo ? surf.narrow( toLw( wi ) ) : 0;
					// (fogged: the fog behind collects it, if the surfaces before let it too: not past a walk through wax)
					if( bodyToo && cls <= h.past && !( !later && cls == 0 && h.back > 0.0f && h.back >= leastX2 ) && !( h.fogged && ( lampSeen || lt.foggy ) && surf.fogTakes( toLw( wi ) ) ) && ( !later || cls < lt.cls ) && !( h.pts >= 0 && ptsOwn( wi, h.v - 1, h.pts ) )
							&& !( h.chained && surf.narrow( toLw( wi ) ) == 0 ) ) look( surf.dens( toLw( wi ) ), [&]( int k ){
								return h.dye ? gmVector3( 1, 1, 1 ) * ( surf.dyed( toLw( wi ), 1.0 - sss ) * surf.through( toLw( wi ) ) ) : evalF( wi, 1.0 - sss, k ); } );
					if( roughJoin && !h.dye && !( classes && glossy.narrow( toLw( wi ) ) > h.past ) && !( h.fogged && glossy.fogTakes( toLw( wi ) ) ) ){
						double p1;
						const double f1 = glossy.f( toLw( wi ), p1 ) * surf.through( toLw( wi ) );
						look( glossy.dens( toLw( wi ) ), [&]( int k ){ return RK[k] * f1; } );
					}
				} );
				merges.asked.fetch_add( 1, std::memory_order_relaxed );
				if( later ){ merges.looksN.fetch_add( 1, std::memory_order_relaxed );  if( tookN > 0.0 ) merge::Store::add( merges.byMergeN, tookN ); }
				if( eyeDist + tHit > mrt::merge::LONGEST * merges.fromEye( at ) ) merges.limited.fetch_add( 1, std::memory_order_relaxed );
				merges.taken.fetch_add( took, std::memory_order_relaxed );
			}
		}
		if( x2.on && !lampSeen && !walkExit && lampQ > 0.0 && x2.len >= x2.least ){		// the second look (merge.h)
			const double at[3] = { p[0], p[1], p[2] }, eye = merges.fromEye( at );
			const double rad = mrt::merge::radius( merges.coef, merge::WIDE_LOOK * ( eye + x2.len ), eye );
			seenX2 = rad > 0.0 ? 1.0 / ( M_PI * rad * rad ) : 0.0;
			if( seenX2 > 0.0 ){
				const double norm = seenX2 / merges.paths;
				uint64_t took = 0;
				merges.each( at, rad, [&]( const merge::Hit& h ){
					if( h.s != s || !h.deep || h.chained || h.more <= bounces || h.v + depth >= maxVertices ) return;
					const gmVector3 wi( h.wi[0], h.wi[1], h.wi[2] );
					const double ci = dot( wi, ns );
					if( !( ci > 0.0 && dot( wi, lampG ) > 0.0 ) ) return;
					double r = lamp.paths() * h.kF / seenX2;
					if( carved ){
						const double t = lamp.tilt( ci, dot( wi, lampG ) );
						r = t > 0.0 ? r / t : 0.0;
					}
					if( !( r > 0.0 ) ) return;
					const double w = mrt::lamp::share( r, 1.0 );
					const gmVector3 P = lightOf( h ), f = evalF( wi, 1.0 - sss, 0 );
					took++;
					if( learn::here ) learn::hit( h.tell, pixSamp.pixel, mean3( mul( heroBeta(), mul( f, P ) ) ) * norm * w * sampleIs, w );
					if( finds::on ) finds::mark( ways.with( finds::Way::D ).to( h.tell ), finds::MERGED, true );
					addLanes( [&]( int k ){ return mul( bet[k], mul( evalF( wi, 1.0 - sss, k ), P ) ) * ( w * norm ); }, rdepth );
				} );
				merges.looks2.fetch_add( 1, std::memory_order_relaxed );
				merges.took2.fetch_add( took, std::memory_order_relaxed );
			}
		}
		// mrt-212: seen first, and close: joined to a place that a lamp path lit (near_join.h). With the body's f and with a wide rough
		//  mirror share's, each weighed as its own lamp paths are; which of the two may have the way is asked before the shadow ray
		double nearA = 0.0;
		const bool nearBody = lampQ > 0.0 || ( merges.nearAll && lampGloss ), nearRough = merges.nearAll && roughJoin;
		if( merges.on && lamp.everywhere && lampSeen && !lampFar && ( nearBody || nearRough ) && bounces == 0 && !inTinted( inside ) && !last && !fl ){		// (fl, a dye: a place does not hold the light it takes in)
			nearA = merges.nearChance( lampSeenAt( p, ray.get_dir_norm() ) );
			NearLight to;
			bool byBody = nearBody, byRough = nearRough, point = false;		// (point: in a marked cell the lamp images' find, if no pane is between)
			const NearWants wants = [&]( const gmVector3& wi, int cls, bool foggy, int pts, int len ) -> bool {
				byBody = nearBody && !( classes && surf.narrow( toLw( wi ) ) > cls ) && !( foggy && surf.fogTakes( toLw( wi ) ) );
				point = pts >= 0 && ptsOwn( wi, len, pts );
				byRough = nearRough && !( classes && glossy.narrow( toLw( wi ) ) > cls ) && !( foggy && glossy.fogTakes( toLw( wi ) ) );
				return byBody || byRough; };
			for( int l = 0; l < mrt::nearjoin::LISTS; l++ ) if( nearA > 0.0 && merges.nearList( l ) && ( nearA >= 1.0 || randDouble() < nearA ) && nearJoin( p, time, bounces, depth + 1, l, to, &wants, nA, lam, hero0 ) ){
				const double ci = cosTo( to.wi, ns ), cg = cosTo( to.wi, lampG );
				if( ci > 0.0 && cg > 0.0 ){
					// (q: of the lamp paths joined to the eye here, times the density toward wi)
					auto add = [&]( double q, double dens, auto&& fk ){
						const double rc = mrt::nearjoin::ratio( nearA, merges.K[l], to.kF, dens * ci / M_PI, to.at );
						const double w = mrt::lamp::share( rc, to.rest + mrt::lamp::ratio( lamp.paths(), to.kF / M_PI, 1.0, 1.0, q * dens * lamp.tilt( ci, cg ) ) );
						if( rc > 0.0 ) addLanes( [&]( int k ){ return mul( bet[k], mul( fk( k ), to.L ) ) * ( w / nearA * to.lane[k] ); }, rdepth );
					};
					merges.joinedLit.fetch_add( 1, std::memory_order_relaxed );
					if( byBody && !( point && !to.pane ) ){
						mark( surf.narrow( toLw( to.wi ) ) > 0 ? finds::Way::G : finds::Way::D, finds::NEAR, true );
						add( lampQ > 0.0 ? lampQ : lampPc, surf.dens( toLw( to.wi ) ), [&]( int k ){ return evalF( to.wi, 1.0 - sss, k ); } );
					}
					if( byRough ){
						double p1;
						const double f1 = glossy.f( toLw( to.wi ), p1 ) * surf.through( toLw( to.wi ) );
						mark( finds::Way::G, finds::NEAR, true );
						add( roughQ, glossy.dens( toLw( to.wi ) ), [&]( int k ){ return RK[k] * f1; } );
					}
				}
			}
		}

		// mrt-193, the same where a walk came out whose way in was looked at through glass or by mirror shares alone, or (mrt-206) that
		//  went into textured wax the camera sees directly (walkLook, at the walk below). Eye, glass, wax, the walk, here, glass,
		//  lamp was the bounce's alone, at weight 1: no lamp
		//  path's own walk (mrt-173) is joined to the eye through glass. The hits that ARRIVE within the first
		//  surface's radius of here stand for lamp paths that came here: f is the light samples' here (evalF: the
		//  white matt boundary), the camera's throughput holds the walk, and the weight is a matt surface's (dens 1)
		//  with the same 1 / (pi rad^2), far.seen. As at any look, the lamp straight onto this point is no hit
		//  (lamp_paths.cc `straight`): that light stays the light samples' and the bounce's (lampHere and lt.deep,
		//  below). A hit must leave the camera's path its bounces, the walk's and the one here (merge::Hit::more)
		if( walkLook && bounces < maxBounces ){
			const double at[3] = { p[0], p[1], p[2] };
			const double norm = far.seen / merges.paths;
			uint64_t took = 0;
			merges.each( at, lookRad, [&]( const merge::Hit& h ){
				if( h.s != s || h.dye || h.more <= bounces || h.v + depth >= maxVertices ) return;
				const gmVector3 wi( h.wi[0], h.wi[1], h.wi[2] );
				if( !( dot( ns, wi ) > 0.0 && dot( wi, walkG ) > 0.0 ) ) return;
				double r = lamp.paths() * fabs( h.kF ) / far.seen;
				if( carved ){		// (as in the look above; ns: the exit's own, without the relief)
					const double t = lamp.tilt( dot( ns, wi ), dot( wi, walkG ) );
					r = t > 0.0 ? r / t : 0.0;
				}
				if( !( r > 0.0 ) ) return;
				const double w = mrt::lamp::share( r, h.kF < 0.0f ? (double)h.sX : lamp.everywhere ? 1.0 + (double)h.sX : 1.0 );		// (lampPath: part)
				const gmVector3 P = lightOf( h );
				took++;
				if( lampCheck.on && h.kind != merge::Hit::NONE )
					LampCheck::add( lampCheck.merged[h.kind], mul( heroBeta(), mul( evalF( wi, 1.0 - sss, 0 ), P ) ) * ( spectralOn ? norm * h.lane[hero0] : norm ) );
				if( learn::here ) learn::hit( h.tell, pixSamp.pixel, mean3( mul( heroBeta(), mul( evalF( wi, 1.0 - sss, 0 ), P ) ) ) * ( spectralOn ? norm * h.lane[hero0] : norm ) * w * sampleIs, w );
				if( h.glass ) merge::Store::add( merges.byMergeX, mean3( mul( heroBeta(), mul( evalF( wi, 1.0 - sss, 0 ), P ) ) ) * ( spectralOn ? norm * h.lane[hero0] : norm ) );
				if( finds::on ) finds::mark( ways.with( finds::Way::D ).to( h.tell ), finds::MERGED, true );
				if( spectralOn )		// mrt-202: the hit's light at each lane, as above
					addLanes( [&]( int k ){ return mul( bet[k], mul( evalF( wi, 1.0 - sss, k ), P ) ) * ( w * norm * h.lane[( hero0 + k ) % spectralLanes()] ); }, rdepth );
				else addLanes( [&]( int k ){ return mul( bet[k], mul( evalF( wi, 1.0 - sss, k ), P ) ) * ( w * norm ); }, rdepth );
			} );
			merges.asked.fetch_add( 1, std::memory_order_relaxed );
			merges.taken.fetch_add( took, std::memory_order_relaxed );
		}

		// mrt-180: and is this the last surface before a lamp for one, so that the light samples here
		//  share with it? lampHere: its q (0: no); where the camera sees it first, no (lamp_paths.h)
		double lampHere = 0.0;
		gmVector3 bodyHereG;
		if( lamp.everywhere && walkExit && !walkLook ){ lampHere = walkQ;  bodyHereG = walkG; }		// (walkLook: as where lampSeen)
		else if( lamp.everywhere && !lampSeen && ( lampQ > 0.0 || lampGloss ) ){
			lampHere = lampQ > 0.0 ? lampQ : lampPc;
			bodyHereG = lampG;
			if( lampGloss ) weighIn();
		}
		else if( !lampSeen ) lampHere = hairQ;
		// the bounce's density toward wi over cos / pi there, one function of the path for all makers
		auto lampDens = [&]( const gmVector3& wi ) -> double { return hb ? mrt::strand::dens( hb->pdf( wi ) ) : surf.dens( toLw( wi ) ); };
		if( merges.nearAll && lampGloss && !lampSeen && nearHere() )		// (matt: lampQ has it)
			if( const double at = nearAt( pPrev, p, dot( lampG, wo ) ); at > 0.0 ) nearHereK = near.k * merges.K[mrt::nearjoin::OTHER] / at;
		auto nearTo = [&]( double q, const gmVector3& wi ) -> double { return nearHereK > 0.0 ? mrt::nearjoin::shared( q, nearHereK, lampDens( wi ) ) : q; };
		// lamp::tilt here toward wi, as Scene::lampPath's F takes it from a lamp path: joined or merged here, or gone on from here
		auto lampTilt = [&]( const gmVector3& wi, const gmVector3& G ) -> double { return hb ? hairWay( wi ) : lamp.tilt( cosTo( wi, ns ), dot( wi, G ) ); };
		// the weight of a light sample toward y (normal ny, density pl, dist away along wi) on a lamp of
		//  density pA (mrt-202: under 0: on the environment map, y and ny unused), nothing but thin sheets between (panes: shadowThrough's);
		//  w: its weight where no lamp path brings it
		//  mirror (mrt-207): the rough mirror share's, not the body's; pl then times the samples taken for it
		const double mirrorHere = roughMirror && !lampSeen ? roughQ : 0.0;
		// ... where a path goes on from it, lamp::tilt and what its two densities differ by (lamp_paths.cc: F)
		auto roughWay = [&]( const gmVector3& wi ) -> double {
			return lamp.tilt( dot( ns, wi ), dot( wi, lampG ) ) * lamp.tilt( dot( wo, lampG ), dot( wo, ns ) ) * glossy.way( toLw( wi ) ); };
		// mrt-212: ... and as nearTo, where x1 was joined to places of such shares: q with that join in it (roughWay's tilt toward wi is in both)
		double nearRoughK = 0.0;
		if( merges.nearMirror && roughQ > 0.0 && !lampSeen && nearHere() )
			if( const double at = nearAt( pPrev, p, dot( lampG, wo ) ); at > 0.0 ) nearRoughK = near.k * merges.K[mrt::nearjoin::OTHER] / at;
		auto nearRoughTo = [&]( double q, const gmVector3& wi ) -> double {
			return nearRoughK > 0.0 ? mrt::nearjoin::shared( q, nearRoughK, glossy.dens( toLw( wi ) ) / ( lamp.tilt( dot( wo, lampG ), dot( wo, ns ) ) * glossy.way( toLw( wi ) ) ) ) : q; };
		bool lampShare = false;		// (it does)
		bool sampleShared = false;	// (finds.h: one of them has)
		double sampleOwn = 0.0;		// (lamp_learn.h: the lamp paths' share of the weight)
		auto lampSampled = [&]( const gmVector3& wi, gmVector3 y, gmVector3 ny, double dist, double pl, double pA, double w, Light* l, int panes, bool mirror = false ) -> double {
			lampShare = false;
			if( l ) l->lampLeaves( p, wi, y, ny );		// mrt-206
			const gmVector3& lampHereG = mirror ? lampG : bodyHereG;
			const double ci = cosTo( wi, ns ), cosL = pA < 0.0 ? 1.0 : -dot( ny, wi );
			if( !( pA != 0.0 && ci > 0.0 && cosL > 0.0 && cosTo( wi, lampHereG ) > 0.0 ) ) return w;
			// lamp paths end at a sheet with ink, or relief (not with `--relief-panes`), and past the vertex limit, as a bounce does (mrt-211: a plain one they pass)
			if( panes < 0 || ( panes && depth + 1 + panes >= maxVertices ) ) return w;
			double tl;		// and at a `geometry off` light, as a bounce does (not those from a light without a size)
			if( !l || l->isArea() ) for( Light* k : lightsInScene )
				if( k != l && k->stops() && k->hitBy( p, wi, tl ) && tl < dist && k->emitsToward( p ) ) return w;
			if( far.on && !( farSeen() > 0.0 ) ) return w;
			if( !mirror && collects( wi ) ) return w;		// (mrt-212: the lamp straight onto the surface that collects)
			const double here = mirror ? nearRoughTo( mirrorHere, wi ) : nearTo( lampHere, wi );
			const double q = ( far.on ? here * farSeen() : here ) * ( mirror ? roughWay( wi ) : lampTilt( wi, lampHereG ) );
			if( mirror && !( q > 0.0 ) ) return w;		// (no lamp path goes that way: the bounce says the same, lt.q)
			lampShare = sampleShared = true;
			const double dens = mirror ? glossy.dens( toLw( wi ) ) : lampDens( wi );
			const double sR = mrt::lamp::sampledRatio( pl, ci, fogOn ? dens * lampTr( p, wi, dist ) : dens );
			const double r = pA < 0.0 ? lamp.weightEnv( toD( p ), toD( wi ), pl, q ) : lamp.weight( toD( y ), toD( -wi ), cosL, pA, q, l );
			if( l && !l->isArea() ){ const double w = mrt::lamp::sampleShare( sR, r );  sampleOwn = 1.0 - w;  return w; }		// (no bounce meets it)
			sampleOwn = r / ( 1.0 + sR + r );
			return sR / ( 1.0 + sR + r );
		};

		struct PtsWay { gmVector3 T;  double k, kept, e; };
		auto ptsWay = [&]( const gmVector3& wi, PtsWay& o ) -> bool {
			Surf::Pass to;
			if( !ptsTo( wi, to ) ) return false;
			const gmVector3 was = eyeT;
			eyeT = o.T = eyeT * to.W;		// (eyeLit, eyeW read it)
			const double keeps = 1.0 - ptsPm, chance = ( 1.0 - ptsPick ) * to.k / keeps;
			o.kept = std::min( eyeKept, eyeLit() );
			o.k = chance > 0.0 ? lampimage::alongMirror( eyeK, chance, eyeW() / chance, depth, false ) : 0.0;
			o.e = eyeK / ( keeps * to.q );
			eyeT = was;
			return o.k > 0.0;
		};
		// the weight of a light sample toward wi, pl its density times the samples taken; under 0: no such way
		auto ptsSample = [&]( const gmVector3& wi, double dist, double pl, int panes ) -> double {
			PtsWay o;
			if( !ptsGo || panes || !ptsWay( wi, o ) ) return -1.0;
			double tl;		// (the points and the bounce end at a `geometry off` light)
			for( Light* k : lightsInScene ) if( k->stops() && k->hitBy( p, wi, tl ) && tl < dist && k->emitsToward( p ) ) return -1.0;
			return ptsShare( o.k, o.e * pl, o.kept, o.e * pl );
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
				double pm;
				double fm = mirrorF( wi, pm, true );		// mrt-206: a rough mirror's share too, as a metal has it: no bounce meets this lamp
				if( !evalLanes( wi, h ) && !( fm > 0.0 ) ) continue;
				shadowRay.set_dir( wi );
				gmVector3 tr( 1, 1, 1 );		// through thin-walled sheets
				int panes;
				if( !shadowThrough( shadowRay, gmEPSILON, lightDist - gmEPSILON, time, tr, trLam, nTr, trAt, &panes ) ) continue;	// to the lamp, not past it
				// mrt-203, Beer: a lamp in the same glass (no solid glass is between). The dye's light came at lamS
				if( inside.n ) for( int k = 0; k < nA; k++ ){
					C[k] = mul( C[k], beer( inside.top(), lightDist, lam[k] ) );
					if( fl ) Cs[k] = mul( Cs[k], beer( inside.top(), lightDist, lamSK[k] ) );
				}
				// through the fog and volumes to the light (or the fog's side)
				const double mt = mediaOn ? mediaTr( p, wi, lightDist ) : 1.0;
				// a point light weakens with the square of the distance (scene.h)
				if( light->getIdentity() != DIR_LIGHT ){
					const double fd = light->fade( lightDist );
					h *= fd;
					fm *= fd;
					for( int k = 0; k < nA; k++ ){ f[k] = f[k] * fd;  ffl[k] = ffl[k] * fd; }
				}
				if( const double bareP = lampHere > 0.0 && !last && lamp.bareShare > 0.0 ? lampDensity( light ) : 0.0; bareP > 0.0 ){
					// mrt-203: lamp paths bring its light too, but for the Phong highlight's, h, which only a light sample has
					const double w = lampSampled( wi, light->far() ? p : light->getVector(), wi * -1.0, lightDist,
						light->samplePdf( p, wi, lightDist ), bareP, 1.0, light, panes );
					if( lampCheck.on && lampShare )
						LampCheck::add( lampCheck.sample[3], mul( heroBeta(), mul( f[0], mul( C[0], tr ) ) ) * ( M_PI * mt ) );
					if( learn::here && lampShare ){
						const double v = mean3( mul( heroBeta(), mul( f[0], mul( C[0], tr ) ) ) ) * ( M_PI * mt * w );
						if( light->far() ) learnOwn( p, wi, true, v, sampleOwn );
						else learnNear( p, wi, lightDist, lamp.freePdf( toD( -wi ), 1.0, light ), v, sampleOwn );
					}
					for( int k = 0; k < nA; k++ ){ f[k] = f[k] * w;  ffl[k] = ffl[k] * w; }		// (mrt-202: and to a dye. With --lamp-lanes off none come to one: lampHere is 0)
				}
				// (the mirror's share is weighed apart from the body's: all of it, but where lamp paths come from there too)
				if( const double bareP = fm > 0.0 && mirrorHere > 0.0 ? lampDensity( light ) : 0.0; bareP > 0.0 ){		// (none at the last vertex: mirrorHere)
					const double w = lampSampled( wi, light->far() ? p : light->getVector(), wi * -1.0, lightDist,
						light->samplePdf( p, wi, lightDist ), bareP, 1.0, light, panes, true );
					if( lampCheck.on && lampShare )
						LampCheck::add( lampCheck.sample[3], mul( heroBeta(), mul( RK[0], mul( C[0], tr ) ) ) * ( M_PI * mt * fm ) );
					fm *= w;
				}
				for( int k = 0; k < nA; k++ ){
					const gmVector3 Ct = thinShells ? mul( C[k], sheets( tr, k ) ) : C[k];
					if( fl ){
						const gmVector3 Cst = thinShells ? mul( Cs[k], sheets( tr, nA + k ) ) : Cs[k];
						directK[k] += ( mul( f[k], Ct ) * M_PI + Ct * h + mul( ffl[k], Cst ) * M_PI ) * mt;
					}
					else if( mediaOn )
						directK[k] += ( mul( f[k], Ct ) * M_PI + Ct * h ) * mt;
					else
						directK[k] += mul( f[k], Ct ) * M_PI + Ct * h;
					if( fm > 0.0 ) directK[k] += mul( RK[k], Ct ) * ( M_PI * fm * mt );
				}
				continue;
			}
			// area light: nL points (lampSamples), MIS with the bounce
			const int nL = lampSamples( light, bounces == 0, roughMirror );		// (x1: prevX1)
			const double sa = M_PI / light->solidAngle( p );
			const double lampPA = ( lampHere > 0.0 || mirrorHere > 0.0 ) && !last ? lampDensity( light ) : 0.0;		// (the last vertex: no bounce, no lamp path)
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
				int panes;
				if( !shadowThrough( shadowRay, gmEPSILON, dist - gmEPSILON, time, tr, trLam, nTr, trAt, &panes ) ) continue;
				double w = nL * pl / ( nL * pl + pdfL( wi ) );
				if( lampPA > 0.0 && lampHere > 0.0 ){
					// (where a lamp path shares, all three makers count one light sample here: nL is 1 past the
					//  first surface, or more at a rough mirror's body, whose mean the sum's / nL makes)
					w = lampSampled( wi, y, lampNormal( light, p, y ), dist, pl, lampPA, w, light, panes );
				}
				bool byPts = false;
				if( ptsGo && light->isTraced() )
					if( const double wp = ptsSample( wi, dist, ( bounces == 0 ? light->gridN() * light->gridN() : 1 ) * pl, panes ); wp >= 0.0 ) w = wp, byPts = true;
				// the Phong highlight falls off with a traced light (Light::colorScale)
				if( light->isTraced() && h > 0.0 ) h *= light->colorScale( p, wi, dist );
				const double mt = mediaOn ? mediaTr( p, wi, dist ) : 1.0;
				gmVector3 Cd[PathLanes::N];		// mrt-203, Beer: a lamp in the same glass, as above
				for( int k = 0; k < nA; k++ ) Cd[k] = inside.n ? mul( C[k], beer( inside.top(), dist, lam[k] ) ) : C[k];
				if( learn::here && lampPA > 0.0 && lampHere > 0.0 && lampShare && !byPts )
					learnNear( p, wi, dist, lamp.freePdf( toD( -wi ), -dot( lampNormal( light, p, y ), wi ), light ), mean3( mul( heroBeta(), mul( f[0], mul( Cd[0], tr ) ) ) ) * ( sa * spk * mt * w / ( pl * nL ) ), sampleOwn );
				if( lampPA > 0.0 && lampHere > 0.0 && lampCheck.on && lampShare )
					LampCheck::add( lampCheck.sample[0], mul( heroBeta(), mul( f[0], mul( Cd[0], tr ) ) ) * ( sa * spk * mt / ( pl * nL ) ) );
				double fw = fm * nL / ( nL * pl + pm );		// the mirror share's sample, weighed, over its density
				if( fm > 0.0 && lampPA > 0.0 && mirrorHere > 0.0 ){
					const double wm = lampSampled( wi, y, lampNormal( light, p, y ), dist, pl * nL, lampPA, 0.0, light, panes, true );
					if( lampShare ){
						fw = fm * wm / pl;
						if( lampCheck.on ) LampCheck::add( lampCheck.sample[0], mul( heroBeta(), mul( RK[0], mul( Cd[0], tr ) ) ) * ( fm * sa * spk * mt / ( pl * nL ) ) );
					}
				}
				for( int k = 0; k < nA; k++ ){
					gmVector3 cl = mul( f[k], Cd[k] * sa ) * ( w / pl ) + Cd[k] * h;
					if( fm > 0.0 ) cl += mul( RK[k], Cd[k] * sa ) * fw;
					if( areaSpot ) cl = cl * spk;
					if( thinShells ) cl = mul( cl, sheets( tr, k ) );
					if( fl ){		// (its light passes the sheets at the wavelength the dye takes in)
						const gmVector3 cd = mul( ffl[k], ( inside.n ? mul( Cs[k], beer( inside.top(), dist, lamSK[k] ) ) : Cs[k] ) * sa ) * ( w / pl * ( areaSpot ? spk : 1.0 ) );
						cl += thinShells ? mul( cd, sheets( tr, nA + k ) ) : cd;
					}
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
			gmVector3 E = sampleEmitter( p, u0, u1, u2, y, ny, pA, &onSurf, time );
			gmVector3 wi = y - p;
			double dist = wi.length();
			if( dist > gmEPSILON ){
				wi = wi / dist;
				double cosY = -dot( ny, wi );		// one-sided: p must be in front
				gmVector3 f[PathLanes::N];
				bool some = false;
				for( int k = 0; k < nA; k++ ){
					f[k] = evalF( wi, 1.0 - sss, k );
					gmVector3 dye;
					if( fl ) dye = evalFl( wi, 1.0 - sss, k ) * flRatioK[k];	// RGB emission at lamS
					if( inside.n ){		// mrt-203, Beer: a lamp in the same glass, as above
						f[k] = mul( f[k], beer( inside.top(), dist, lam[k] ) );
						if( fl ) dye = mul( dye, beer( inside.top(), dist, lamSK[k] ) );
					}
					if( fl ) f[k] += dye;
					if( f[k][0] + f[k][1] + f[k][2] > 0.0 ) some = true;
				}
				double pm;
				const double fm = mirrorF( wi, pm );
				if( cosY > 1e-6 && pA > 0.0 && ( some || fm > 0.0 ) ){
					shadowRay.set_dir( wi );
					gmVector3 tr( 1, 1, 1 );
					int panes;
					if( shadowThrough( shadowRay, gmEPSILON, dist * ( 1.0 - 1e-4 ) - gmEPSILON, time, tr, trLam, nTr, trAt, &panes ) ){
						double pe = pA * dist * dist / cosY;
						double w = pe / ( pe + pdfL( wi ) );
						if( lampHere > 0.0 && !last ){
							w = lampSampled( wi, y, ny, dist, pe, lampDensity( onSurf, time ), w, nullptr, panes );
						}
						bool byPts = false;
						if( ptsGo && lampImages.glow && lampImageGlow( onSurf ) )
							if( const double wp = ptsSample( wi, dist, pe, panes ); wp >= 0.0 ) w = wp, byPts = true;
						const double mt = mediaOn ? mediaTr( p, wi, dist ) : 1.0;
						if( learn::here && lampHere > 0.0 && !last && lampShare && !byPts )
							learnNear( p, wi, dist, lamp.freePdf( toD( -wi ), cosY, nullptr ), mean3( mul( heroBeta(), mul( f[0], mul( E, tr ) ) ) ) * ( w * mt / pe ), sampleOwn );
						if( lampHere > 0.0 && !last && lampCheck.on && lampShare )
							LampCheck::add( lampCheck.sample[0], mul( heroBeta(), mul( f[0], mul( E, tr ) ) ) * ( mt / pe ) );
						double fw = fm / ( pe + pm );
						if( fm > 0.0 && mirrorHere > 0.0 && !last ){
							const double wm = lampSampled( wi, y, ny, dist, pe, lampDensity( onSurf, time ), 0.0, nullptr, panes, true );
							if( lampShare ){
								fw = fm * wm / pe;
								if( lampCheck.on ) LampCheck::add( lampCheck.sample[0], mul( heroBeta(), mul( RK[0], mul( inside.n ? mul( E, beer( inside.top(), dist, lam[0] ) ) : E, tr ) ) ) * ( fm * mt / pe ) );
							}
						}
						for( int k = 0; k < nA; k++ ){
							gmVector3 ce = mul( f[k], E ) * ( w / pe * mt );
							if( fm > 0.0 ) ce += mul( RK[k], inside.n ? mul( E, beer( inside.top(), dist, lam[k] ) ) : E ) * ( fw * mt );
							directK[k] += thinShells ? mul( ce, sheets( tr, k ) ) : ce;
						}
					}
				}
			}
		}
		if( learn::here && lampHere > 0.0 && !last ) learn::seen( p, mean3( betaSum() ) );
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
					int panes;
					if( shadowThrough( shadowRay, gmEPSILON, inf, time, tr, trLam, nTr, trAt, &panes ) ){
						double w = pe / ( pe + pdfL( wi ) );
						if( lampHere > 0.0 && !last && lamp.envShare > 0.0 ){		// mrt-202
							w = lampSampled( wi, p, wi, inf, env->pdf( wi ), -1.0, w, nullptr, panes );
						}
						bool byPts = false;
						if( ptsGo && lampImages.sky )
							if( const double wp = ptsSample( wi, inf, env->pdf( wi ), panes ); wp >= 0.0 ) w = wp, byPts = true;
						const double mt = mediaOn ? mediaTr( p, wi, inf ) : 1.0;
						if( learn::here && lampHere > 0.0 && !last && lamp.envShare > 0.0 && lampShare && !byPts )
							learnOwn( p, wi, false, mean3( mul( heroBeta(), mul( f[0], mul( Le, tr ) ) ) ) * ( w * mt / pe ), sampleOwn );
						if( lampHere > 0.0 && !last && lamp.envShare > 0.0 && lampCheck.on && lampShare )
							LampCheck::add( lampCheck.sample[0], mul( heroBeta(), mul( f[0], mul( Le, tr ) ) ) * ( mt / pe ) );
						double fw = fm / ( pe + pm );
						if( fm > 0.0 && mirrorHere > 0.0 && !last && lamp.envShare > 0.0 ){
							const double wm = lampSampled( wi, p, wi, inf, env->pdf( wi ), -1.0, 0.0, nullptr, panes, true );
							if( lampShare ){
								fw = fm * wm / pe;
								if( lampCheck.on ) LampCheck::add( lampCheck.sample[0], mul( heroBeta(), mul( RK[0], mul( Le, tr ) ) ) * ( fm * mt / pe ) );
							}
						}
						for( int k = 0; k < nA; k++ ){
							gmVector3 c = mul( f[k], Le ) * ( w / pe ) + Le * ( h / ( M_PI * pe ) );
							if( fm > 0.0 ) c += mul( RK[k], Le ) * fw;
							if( thinShells ) c = mul( c, sheets( tr, k ) );
							directK[k] += mediaOn ? c * mt : c;
						}
					}
				}
			}
		}
		if( sss > 0.0 && !m->subsurfaceWalk() )
			for( int k = 0; k < nA; k++ )
				directK[k] += calcSubsurface( s, m, ray, hit, albedoK[k], time, inside.top(), lam[k] ) * sss;		// (inside: mrt-203, Beer)
		mark( onHair ? finds::Way::H : lay ? finds::Way::G : finds::Way::D, finds::SAMPLE, sampleShared );
		addLanes( [&]( int k ){ return mul( bet[k], directK[k] ); }, rdepth );

		// mrt-167, `aim_at_glow`: one direction at the glowing gas, and all the glow along it, MIS with
		//  the bounce. (The profile's subsurface: its bounce carries the whole albedo, so this does)
		if( !glowGrids.empty() ){
			gmVector3 wi, f[PathLanes::N], dye[PathLanes::N];
			if( glowAim( glowGrids, p, depth, wi ) ){
				const double share = sss > 0.0 && !m->subsurfaceWalk() ? 1.0 : 1.0 - sss;
				bool some = false;
				for( int k = 0; k < nA; k++ ){
					f[k] = evalF( wi, share, k );
					if( fl ) dye[k] = evalFl( wi, share, k ) * flRatioK[k];	// the glow at lamS
					const gmVector3 all = f[k] + dye[k];
					if( all[0] + all[1] + all[2] > 0.0 ) some = true;
				}
				if( some ){
					gmVector3 b;
					for( int k = 0; k < nA; k++ ) b += mul( bet[k], f[k] + dye[k] ) * ( nA > 1 ? cw[k] : 1.0 );
					double s = 0.0, r = 0.0;		// mrt-203: as lampSampled
					const double ci = cosTo( wi, ns );
					if( lamp.gasShare > 0.0 && lampHere > 0.0 && !last && ci > 0.0 && cosTo( wi, bodyHereG ) > 0.0 && ( !far.on || farSeen() > 0.0 ) && !collects( wi ) ){
						r = gasRatio( p, wi, ( far.on ? lampHere * farSeen() : nearTo( lampHere, wi ) ) * lampTilt( wi, bodyHereG ) );
						if( r > 0.0 ) s = mrt::lamp::sampledRatio( 1.0, ci, lampDens( wi ) );
					}
					const int room = maxVertices - depth - 2;
					if( glowHued && lambda > 0.0 ){		// mrt-201
						GlowLanes by;
						for( int k = 0; k < nA; k++ ){
							const double c = nA > 1 ? cw[k] : 1.0;
							by.add( lam[k], mul( bet[k], f[k] ) * c );
							if( fl && lamSK[k] > 0.0 ) by.add( lamSK[k], mul( bet[k], dye[k] ) * c );
						}
						aimGlow( p, wi, b, pdfL( wi ), rdepth, s, r, room, onHair, 0.0, &by );
					}
					else if( glowByLane() ) for( int k = 0; k < nA; k++ ){		// mrt-203 (a dye's light comes at lamS through the glass)
						aimGlow( p, wi, mul( bet[k], f[k] ) * ( nA > 1 ? cw[k] : 1.0 ), pdfL( wi ), rdepth, s, r, room, onHair, lam[k] );
						if( fl && lamSK[k] > 0.0 ) aimGlow( p, wi, mul( bet[k], dye[k] ) * ( nA > 1 ? cw[k] : 1.0 ), pdfL( wi ), rdepth, s, r, room, onHair, lamSK[k] );
					}
					else aimGlow( p, wi, b, pdfL( wi ), rdepth, s, r, room, onHair );
				}
			}
		}

		// the caustic map, at the path's first diffuse vertex (not clamped: it is smooth)
		bool causticHere = false;
		if( caustics && !causticLooked && !walkExit && !sheet && !isMetal && !layered && aD > 0.0 ){
			causticLooked = causticHere = true;
			const gmVector3 E = caustics->irradiance( p, ns, solid ? faceS : ns );
			mark( finds::Way::D, finds::OTHER, false );
			if( E[0] + E[1] + E[2] > 0.0 )
				addLanes( [&]( int k ){
					return mul( bet[k], mul( kdK[k], E ) ) * ( ( 1.0 - sss ) / M_PI * surf.under() ); }, 0 );
		}

		// traced caustics: the chains through glass or a mirror to the lights
		//  (what the chain keeps, by a highlight's wide directions too where the body is black: lamp paths do not know the texture there)
		const bool chainAt = !mneeKept.empty() && lampChainAt( s );
		const bool mneeHere = mneeOn && !walkExit && !sheet && !isMetal && !layered && !onHair && !fl && ( aD > 0.0 || chainAt );
		if( mneeHere ){
			mneeFrom.p = p;  mneeFrom.ns = ns;  mneeFrom.rdepth = rdepth;
			// no bounce, or not enough vertices left for glass, glass, lamp; or the profile's
			//  subsurface, whose bounce carries the whole albedo and not 1 - sss of it
			mneeFrom.lampG = ( lampQ > 0.0 || lampGloss ) && bounces < maxBounces ? lampG : gmVector3();
			mneeFrom.lampMirror = lamp.everywhere && bounces + 1 < maxBounces;		// (a bounce ends at a mirror once they are used up)
			mneeFrom.shared = far.on ? &farShared : nullptr;
			mneeFrom.in = inside.n ? &inside : nullptr;
			const std::function<bool( const gmVector3&, int, int )> ptsChain = [&]( const gmVector3& wi, int len, int rough ){ return ptsOwn( wi, len, rough ); };
			mneeFrom.pts = ptsGo ? &ptsChain : nullptr;
			const std::function<bool( const gmVector3& )> wideFor = [&]( const gmVector3& wi ){ return surf.narrow( toLw( wi ) ) == 0; };
			mneeFrom.wide = chainAt && bounces + 1 < maxBounces ? &wideFor : nullptr;		// (a bounce ends at the mirror once they are used up, a lamp path too)
			mneeFrom.all = bounces >= maxBounces || depth + 3 >= maxVertices || ( sss > 0.0 && !m->subsurfaceWalk() );
			const gmVector3 E = mneeDirect( mneeFrom, depth, lambda, time,
				[&]( const gmVector3& wi ){ return evalF( wi, 1.0 - sss, 0 ); } );
			mneeFrom.pts = nullptr;
			mneeFrom.wide = nullptr;
			mark( finds::Way::D, finds::CHAIN, false );
			if( E[0] + E[1] + E[2] > 0.0 )
				addRadiance( L, mul( heroBeta(), E ), rdepth, clampMax );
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
						wi = fromLw( surf.toWorld( toLw( wiL ) ) );
					}
					else{
						Surf::Sampled o;
						if( !surf.sample( u, v, cc, o ) ) return false;
						wi = fromLw( o.wi );
					}
				}
				if( dot( wi, ns ) <= 0.0 ) return false;		// below the surface: nothing reflected
				pdf = pdfMix( wi );
				if( !( pdf > 0.0 ) ) return false;
				return true;
			};
			double pdf;
			if( !aimedAt( u, v, ( c - pMirror ) / ( 1.0 - pMirror ), wi, pdf ) ) break;
			for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], evalF( wi, 1.0, k ) ) / pdf;
			pdfPrev = pdf;
			specular = false;
			causticCovered = false;
			bounces++;
			gBounce = true;
		}
		else if( hb ){
			// a lobe (R, TT, TRT or the rest) picked by c, then its cone and azimuth
			gmVector3 fh;		// lambda-free (RGB)
			const double pdf = hb->sample( c, u, v, wi, fh );
			if( !( pdf > 0.0 ) ) break;
			for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], fh ) / pdf;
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
			wi = fromLw( surf.toWorld( toLw( wiL ) ) );
			pdfPrev = pdf;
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
			//  The lamp images' points go by it as well (lamp_image.h), where its chance is the material's own: pointsGo
			//  By a narrow rough one too, unless there were more than a point counts
			const bool lobe = glossA > 0.0 && mrt::surf::looksPast( glossA );
			const bool pointsGo = ptsWas >= 0 && bounces < lampimage::LOBES && lampImagePasses( s );
			if( eyeWas >= 0 && eyeWas < lampimage::FAR && lampMirrorShare( s ) && ( merges.on || pointsGo ) ){
				eyeLen = eyeWas + 1;  eyeDist += tHit;  eyeMirror = true;  eyeLobe = false;
			}
			// mrt-207: so is a narrow rough one (surface.h looksPast; a wide one was joined and looked at above). It costs a bounce,
			//  which the look leaves out of what a hit may have had (Hit::more)
			if( lamp.everywhere && lobe && eyeWas >= 0 && eyeWas < lampimage::FAR && ( merges.on || pointsGo ) ){
				eyeLen = eyeWas + 1;  eyeDist += tHit;  eyeMirror = eyeLobe = true;
			}
			if( eyeWas < 0 && pointsGo && ptsWas < lampimage::FAR ){ ptsLen = ptsWas + 1;  eyeLobe = g > 0.0; }
			mirrorSince = true;
			if( g <= 0.0 )
				outDiff = specDiff( ns, ngFront ? 1.0 : -1.0, texfilter::OffMirror() );
			if( g > 0.0 && !settings.glossCone ){
				mrt::lw::V3<double> o;
				roughW = glossy.sample( u, v, o );
				if( !( roughW > 0.0 ) ) break;		// it never left the facets
				wi = fromLw( o );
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
				bet[k] = mul( bet[k], RK[k] ) / pMirror;
				if( roughW != 1.0 )
					bet[k] = bet[k] * roughW;
			}
			// mrt-193: k as the points' (Scene::glassWays): the chance of this share, and that of going on with this
			//  throughput (ends(), below: by `splitting` before any bounce, a rough share's own too). 0: no point goes this way
			ptsE = 0.0;
			if( eyeLen >= 0 || ptsLen >= 0 ){
				eyeT = mul( eyeT, R ) * roughW;
				eyeKept = eyeLit();
				eyeK = pointsGo ? lampimage::alongMirror( eyeK, ptsPick / ptsPm, eyeW() * ptsPm / ptsPick, depth, splitting && bounces == 0 ) : 0.0;
			}
			pdfPrev = mirrorPdf;
			specular = true;
			if( causticCovered && !isCausticCaster( m ) )
				causticCovered = false;		// photons don't come this way
			if( photonFallbackCaster( m, settings.glossCone ) ) causticFb = true;
			if( mapsOnly( s, settings.glossCone ) ) causticOnly = true;
			if( mneeTrack ){
				if( mneeLen == 0 && g <= 0.0 && !relief && !walkExit && ( mneeMirror( m ) || flatMirror( s ) ) ){
					mneeLen = 1;  mneeR = true;
					mneeFlat = flatMirror( s );  mneeFaint = !mneeMirror( m );
				}
				else mneeTrack = false;
			}
		}
		else{
			// all that is not the mirror share, picked by what is left of c: a highlight's lobe or a metal's or the layers', or the diffuse
			const double cc = ( c - pMirror ) / ( 1.0 - pMirror );
			// the subsurface random walk (Scene::sssWalk), picked with probability sss
			//  among the diffuse lobes: the light goes in here and the path goes on
			//  from where it comes out, a new vertex shaded as a white Lambertian
			//  boundary (full light sampling and a cosine bounce, as Cycles does).
			//  The reflected share keeps pdfB's (1 - pMirror) cos / pi: its pdf and its
			//  f both carry (1 - sss), so the MIS weights still sum to one
			if( !surf.picksLobe( cc ) && sss > 0.0 && m->subsurfaceWalk() && randDouble() < sss ){
				terminateSecondary();		// mrt-102: the walk depends on the albedo
				gmVector3 pi, ni, T;
				// mrt-173: seen directly (not in a ball or through glass) or, mrt-176, further along, a lamp path may bring this light too (Scene::lampPath)
				const bool lampWalk = lamp.wax && ( lt.first || !lampSeen ) && lampGloss && !lampBsdf && lampWax( s );
				// mrt-193: or seen through glass alone, where the look was made (lookRad): the lamp paths' hits near
				//  where the walk comes out are merged there (the look above, walkLook); by a mirror share, sharp or narrow, the same.
				//  (Under relief: lampWalkLook. A lamp path's own walk is not shared there: lampWax)
				// mrt-206: or seen directly, where a texture bars the lamp paths' own walk (lampWax: they would need the
				//  colour of the point they come out at before they go in): this walk has its own point's colour,
				//  so the hits are merged at its exit too, with a radius taken for that alone
				const bool waxOwn = merges.on && lt.first && !lampFar && lampGloss && !lampBsdf && lampWalkLook( s ) && !lampWax( s );
				if( waxOwn ){
					const double at[3] = { p[0], p[1], p[2] };
					lookRad = mrt::merge::radius( merges.coef, merges.fromEye( at ), merges.fromEye( at ) );
				}
				const bool waxLook = lookRad > 0.0 && lampGloss && !lampBsdf && lampWalkLook( s );
				SssEnds ends;
				if( !sssWalk( s, p, ngs, albedo, m->getSubsurfaceRadius(), walked, time, pi, ni, T, lampWalk || waxLook ? &ends : nullptr ) )
					break;		// absorbed inside
				walked = mul( walked, T );
				if( lampWalk && ends.ok && dot( ends.out, ends.face ) > 0.0 ){
					const double cosS = -dot( ends.in, ngs ), cosG = -dot( ends.in, lampG );
					walkQ = lt.first ? mrt::lamp::walkSeen( lampPc, sss * ( 1.0 - surf.pOwnAll ), cosS, cosG ) : cosS > 0.0 && cosG > 0.0 ? lampPc * lamp.tilt( cosS, cosG ) : 0.0;
					walkG = ends.face;
				}
				else if( waxLook && ends.ok && dot( ends.out, ends.face ) > 0.0 ){
					// as a matt surface's lampQ where the look is made (lampFar's 1: far.seen is in every weight
					//  after it). The walk itself is in the camera's path up to here, which the look and the
					//  bounce share: no factor of it (walkSeen is for a lamp path that walks)
					walkLook = true;
					walkQ = 1.0;
					walkG = ends.face;
					if( waxOwn ){ far.on = true;  far.mirror = false;  far.seen = 1.0 / ( M_PI * lookRad * lookRad ); }
				}
				// T stands in for albedo in the diffuse lobe's kd: the walk gets the
				//  (1 - R) the mirror leaves, and a fluorescent dye's 1 - a(lambda), as kd
				gmVector3 kR = leftK[0];		// (one lane is left)
				if( fl ) kR = kR * ( 1.0 - fl->absorb( lambda ) );
				beta = mul( mul( beta, T ), kR ) / ( 1.0 - pMirror );
				beta = beta * ( surf.under() / ( 1.0 - surf.pS ) );		// the diffuse's albedo under the lobe, over its pick
				if( max3( beta ) <= 0.0 )
					break;
				p = pi;
				if( beerOn ) glassAround( p, time, inside );		// mrt-203: (it may stand half in a glass)
				n = ng = ns = ngs = wo = ni;
				ngFront = true;
				relief = solid = false;
				outDiff = RayDiff();
				causticCovered = false;
				specular = false;
				bounces++;
				depth++;
				rdepth = depth - shellHops;
				walkExit = true;
				leaves( finds::Way::W );
				goto shadeVertex;
			}
			Surf::Sampled o;
			if( !surf.sample( u, v, cc, o ) ) break;		// scattered below the surface: lost
			wi = fromLw( o.wi );
			if( fl && o.body ){
				// the base's reflection or the dye's light, picked by their albedos; the
				//  dye's comes from a shorter wavelength, where the path goes on
				double ul, uw;
				sample2D( depth, PSLOT_FLUOR_B, ul, uw );
				//  (mrt-102: by the lanes' mean albedos: one chance for all of them)
				double sKd = mean3( kdK[0] ), sKfl = mean3( kflK[0] );
				for( int k = 1; k < nA; k++ ){ sKd += mean3( kdK[k] );  sKfl += mean3( kflK[k] ); }
				const double pE = sKd / ( sKd + sKfl );
				if( ul < pE )
					for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], kdK[k] ) * ( o.scale / pE );
				else if( nA > 1 && spectral::dyeLanes() ){
					// mrt-202: every lane goes on, to a source wavelength of its own (optics::heroU: each is as likely
					//  anywhere as the hero's). One with none to go to ends; it still counts in the lanes' shares.
					//  They are no longer the pass's wavelengths, and no lamp path's hit is asked for after it: a dye is wide (surface.h
					//  Look::wide), so the lamp paths are joined to the camera, or looked for, here or before
					for( int k = 0; k < nA; k++ ){
						double src = 1.0;
						const double u = optics::heroU( uw, k );
						const double ls = flDraw ? spectral::LampDraw::source( flDraw, *fl, u, lam[k], src ) : fl->sampleSource( u, lam[k] );
						if( !( ls > 0.0 ) ){ bet[k] = gmVector3();  continue; }
						const double moved = spectral::white( ls ) / spectral::white( lam[k] ) * src;
						bet[k] = mul( bet[k], kflK[k] ) * ( moved * o.scale / ( 1.0 - pE ) );
						if( flDraw ) plain[k] /= moved;
						lam[k] = ls;
					}
				}
				else{
					terminateSecondary();
					double src = 1.0;
					const double ls = flDraw ? spectral::LampDraw::source( flDraw, *fl, uw, lambda, src ) : fl->sampleSource( uw, lambda );
					if( ls <= 0.0 ) break;
					const double moved = spectral::white( ls ) / spectral::white( lambda ) * src;
					beta = mul( beta, kflK[0] ) * ( moved * o.scale / ( 1.0 - pE ) );
					if( flDraw ) plain[0] /= moved;
					lambda = ls;
				}
			}
			else
				for( int k = 0; k < nA; k++ ) bet[k] = mul( bet[k], fromCols( surf.tint( o, colK[k] ) ) ) * o.scale;
			pdfPrev = o.pdf;
			specular = false;
			causticCovered = o.body && causticHere;
			if( o.body ) causticFb = causticOnly = false;
			bounces++;
		}
		if( PtsWay o; ptsGo && !specular && ptsWay( wi, o ) ){
			ptsLen = ptsWas + 1;
			eyeT = o.T;  eyeK = o.k;  eyeKept = o.kept;  ptsE = o.e;
			eyeLobe = false;
		}
		const bool takes = !specular && !walkExit && collects( wi );		// mrt-212: from here on this surface collects the lamp paths, not the one before
		if( walkQ > 0.0 ){		// mrt-173: the matt bounce where a walk came out
			lt.q = dot( wi, walkG ) > 0.0 ? walkQ * lamp.tilt( dot( ns, wi ), dot( wi, walkG ) ) : 0.0;
			if( lt.first || walkLook ) lt.cls = 0;		// (mrt-212: its walk was x1's)
			lt.first = lt.glass = false;
			lt.deep = lamp.everywhere && !walkLook;  lt.cosI = dot( ns, wi );  lt.dens = 1.0;		// (walkLook: as where lampSeen)
		}
		else if( onHair && ( lampSeen || lt.q > 0.0 ) ){		// mrt-206
			lt.q = !( hairQ > 0.0 ) ? 0.0 : lampSeen ? mrt::strand::seen( hairQ, dot( hairN, wi ), hb->pdf( wi ) ) : hairQ * hairWay( wi );
			near.k = 0.0;
			lt.first = lt.glass = false;
			lt.deep = lamp.everywhere && !lampSeen;  lt.cosI = 1.0;  lt.dens = lt.deep && lt.q > 0.0 ? lampDens( wi ) : 1.0;
		}
		else if( lampSeen || lt.q > 0.0 ){		// mrt-160: after a sharp mirror (not the first vertex), or as matt
			const bool rough = specular && glossA > 0.0;		// mrt-207: a rough mirror share, weighed apart: as roughQ says
			if( rough ){
				lt.q = !( roughQ > 0.0 ) || dot( wi, lampG ) <= 0.0 ? 0.0
					: lampSeen ? roughQ * glossy.dens( toLw( wi ) ) * lamp.tilt( dot( ns, wi ), dot( wi, lampG ) ) : nearRoughTo( roughQ, wi ) * roughWay( wi );
				lt.cosI = dot( ns, wi );
				lt.dens = lt.q > 0.0 ? glossy.dens( toLw( wi ) ) : 1.0;
			}
			else if( specular ? lampSeen || !lampOk || m->getGloss() > 0.0 || ( !lampReliefMirror( s ) && ( carved || photonFallbackCaster( m, settings.glossCone ) ) ) : !( lampQ > 0.0 || lampGloss ) ) lt.q = 0.0;
			else if( takes ){
				lt.q = surf.dens( toLw( wi ) );
				far.on = lt.later = true;  far.seen = seenLater;
			}
			else if( !specular && lampGloss ){		// (a random walk went to shadeVertex: walkQ)
				const double ci = cosTo( wi, ns );
				lt.q = nearTo( lampPc, wi ) * ( lampSeen ? surf.dens( toLw( wi ) ) : ci > 0.0 ? 1.0 : 0.0 );
			}
			else if( !specular ) lt.q = lampQ;
			if( lt.q > 0.0 && cosTo( wi, lampG ) <= 0.0 ) lt.q = 0.0;
			if( lt.q > 0.0 && !rough ) lt.q *= ( specular ? lamp.tilt( dot( ns, wi ), dot( wi, lampG ) ) : lampTilt( wi, lampG ) ) * ( specular ? lamp.tilt( dot( wo, lampG ), dot( wo, ns ) ) : 1.0 );
			near.k = 0.0;		// mrt-212
			if( nearA > 0.0 && lt.q > 0.0 && ( specular ? rough && nearRough : nearBody ) ){
				near.k = mrt::nearjoin::from( nearA, lamp.paths(), ( rough ? glossy.dens( toLw( wi ) ) : surf.dens( toLw( wi ) ) ) * cosTo( wi, ns ) / M_PI );
				near.x1 = p;
			}
			lt.first = lt.glass = false;
			if( lamp.everywhere && specular ) lt.glass = lt.q > 0.0 && !( rough && lampSeen );		// (seen first: the lamp straight onto it is no lamp path's)
			else if( lamp.everywhere ){ lt.deep = !lampSeen && !takes;  lt.cosI = cosTo( wi, ns );  lt.dens = lt.deep && lt.q > 0.0 ? lampDens( wi ) : 1.0; }
		}
		if( merges.second && !x2.done && ( !specular || glossA > 0.0 ) ){		// (a sharp mirror passes the path on)
			if( specular || walkExit || walkQ > 0.0 || onHair || !( lt.q > 0.0 ) ) x2.on = false;
			else if( lampSeen ){ x2.on = lampFar && surf.narrow( toLw( wi ) ) == 0;  x2.len = 0.0;  x2.least = leastX2; }
			else if( x2.on && seenX2 > 0.0 ){ x2.done = true;  x2.on = false;  x2.ratio = seenX2 / ( lampQ * ( far.on ? far.seen : 1.0 ) ); }
			else x2.on = false;
		}
		//  (a surface that only passes them on leaves lt.cls as it is. specular with a q: seen first, a wide rough mirror share)
		if( walkExit ? !( walkQ > 0.0 ) : lampSeen || takes || !( lt.q > 0.0 ) )
			lt.cls = !( classes && lt.q > 0.0 ) || onHair ? 0 : specular ? glossy.narrow( toLw( wi ) ) : surf.narrow( toLw( wi ) );
		if( lamp.fogRays ) lt.foggy = classes && lt.q > 0.0 && !walkExit && !onHair && ( specular ? lampSeen ? glossy.fogTakes( toLw( wi ) ) : lt.foggy
			: ( lampSeen || lt.foggy ) && surf.fogTakes( toLw( wi ) ) );		// (a hair lets no fog behind it collect, as a matt surface: Scene::lampPath's fogged)
		if( ( lt.cls > 0 || lt.foggy ) && eyeLen < 0 ) eyeDist += tHit;
		waxBounce = walkLook;		// mrt-193 (the check): this bounce left such a walk's exit
		if( !specular ){		// a new start for a manifold chain (or none)
			mneeTrack = mneeHere;
			mneeWide = mneeHere && chainAt && surf.narrow( toLw( wi ) ) == 0;
			mneeLen = 0;
			mneeR = false;
		}
		if( solid || relief ){
			const double g = surf.through( toLw( wi ) );
			if( g <= 0.0 ) break;		// into the solid or the surface: lost
			if( !gBounce ) scaleAll( g );		// (a guided bounce's evalF has it)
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
		if( finds::on ) leaves( specular ? m->getGloss() > 0.0 ? finds::Way::G : finds::Way::M : onHair ? finds::Way::H : lay || ( !walkExit && surf.narrow( toLw( wi ) ) > 0 ) ? finds::Way::G : finds::Way::D );
		pPrev = p;
		tShell = 0.0;
		shellRun = 0;
		prevFog = false;
		prevRough = roughMirror;
		prevX1 = bounces == 1;		// (its bounce is counted above; a sharp vertex after x1 leaves pdfPrev 0, so nL goes unread)
		ray.set_origin( p );
		ray.set_dir( wi );
		ray.diff = outDiff;		// a perfect mirror's; invalid after any other bounce
		// Russian roulette after bounce 3; mrt-121: a guided vertex's non-mirror bounce
		//  adjoint-driven once the training passes give a pixel estimate (adrrs)
		if( gBounce ){
			if( guidePixel ? adrrs( c2, gSamp->radiance( gLeaf, wi ), depth ) : depth >= 3 && roulette( c2, leastAt( depth ) ) )
				break;
		}
		else if( ends( c2, depth ) )
			break;
	}
	if( numGlow ){
		hairSkip::clear();
		for( int i = 0; i < numGlow; i++ ) sendGlow( glowWait[i], nullptr );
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
	if( !numWaiting )
		break;
	// the next branch, from the glass where it was left. It has made no matt bounce: what
	//  the one before noted about its own starts afresh
	const Branch& next = waiting[--numWaiting];
	take( next );
	firstDepth = next.depth + 1;
	branchL = L;
	bounces = 0;
	specular = true;		// (pdfPrev: take)
	prevFog = false;
	causticCovered = causticFb = causticOnly = false;
	mneeTrack = mneeR = false;
	mneeLen = 0;
	far.on = false;		// (lt: take)
	x2 = Second();
	waxBounce = false;
	pixSamp.primary = false;
	hairSkip::clear();
	}
	pixSamp.branch = 0;
	if( camSplit ) *camSplit = shared;
	return L;
}
