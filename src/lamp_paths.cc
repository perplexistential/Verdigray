// Paths from the lamps through glass to the camera: see lamp_paths.h.

#include "scene.h"
#include "lamp_paths.h"
#include "finds.h"
#include "photon.h"
#include "env.h"
#include "traced_camera.h"
#include "functions.h"
#include "rng.h"
#include "sampler.h"
#include "accel.h"
#include "texfilter.h"
#include "tonemap.h"
#include "microfacet.h"
#include "surface_look.h"
#include "hair.h"
#include "gpu/shared/strand.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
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

bool lampDisperses = false, rainbowLanes = false, filmLanes = false, clothDye = false, glareLanes = false, lensLanes = false, diffractLanes = false, fogRays = false, nearAll = false, nearMirror = false, secondLook = false, eyeFog = false, frostMerged = false;

void Scene::setPassU( double u ){
	passU = u;
	if( u >= 0.0 && !spectralOn ) passLambda = spectrum::sampleWavelength( u, passColour );
}
double Scene::disperse( double u, gmVector3& colour ) const {
	if( !( passU >= 0.0 ) ) return spectrum::sampleWavelength( u, colour );
	colour = passColour;
	return passLambda;
}

bool lampThrough( surface_t* s ){
	material* m = s->getMaterial();
	return m->isDielectric() && m->getRefractIndex() > 0.0 && !m->isThinWalled()
		&& m->getBlur() <= 0.0 && ( lampDisperses || !m->isDispersive() ) && !whittedShades( m );
}
bool lampGlass( surface_t* s ){ return lampThrough( s ) && !s->getMaterial()->hasThinFilm() && reliefFree( s->getMaterial() ); }
bool lampFrosted( surface_t* s, bool glossCone ){
	material* m = s->getMaterial();
	return m->isDielectric() && m->getRefractIndex() > 0.0 && !m->isThinWalled()
		&& m->getBlur() > 0.0 && !glossCone && ( lampDisperses || !m->isDispersive() ) && ( material::reliefGlass || reliefFree( m ) ) && !whittedShades( m );
}
bool lampFrostWide( surface_t* s, bool glossCone ){
	material* m = s->getMaterial();
	return lampFrosted( s, glossCone ) && !mrt::surf::looksPast( ggx::blurAlpha( m->getBlur(), m->getRefractIndex() ) );
}
bool lampFrostKept( surface_t* s, bool glossCone ){ return frostMerged && material::blurFacets && lampFrostWide( s, glossCone ); }
bool mapsOnly( surface_t* s, bool glossCone ){
	return photonFallbackCaster( s->getMaterial(), glossCone ) && !lampThrough( s ) && !lampFrosted( s, glossCone ) && !lampReliefMirror( s ); }

bool lampPane( surface_t* s ){
	material* m = s->getMaterial();
	return m->isThinWalled() && m->getRefractIndex() > 0.0 && ( material::reliefPanes || reliefFree( m ) ) && !whittedShades( m )
		&& !( m->isHair() && !strcmp( s->name(), "hair" ) );
}

// mrt-202: in a spectral scene they go on from a metal and skin with all their wavelengths, from layers and wax with one, as the camera's
//  paths do, and from a dye with the light it gives out (Scene::lampPathAs `srcs`). `--lamp-lanes off`: they end at all of these, and
//  nothing they could bring is shared there (mrt-201)
bool lampLanes = false;
bool imageLanes = false;		// (`--image-lanes`: lamp_image.cc)
LampLaneCounts lampLaneCounts;
bool lampSpectralEnd( material* m ){
	if( lampLanes ) return false;
	return m->getFluorescence() || m->hasSubsurface() || m->isMetal() || m->isLayered() || m->hasLobes();
}
// the dye on a surface, as the camera's paths ask it (path.cc `fl`)
static const spectral::Fluorescence* lampDye( material* m ){ return m->isMetal() || m->isLayered() || m->isHair() ? nullptr : m->getFluorescence(); }
// A glossy surface with a black body has its light from the camera's paths alone. Whether it is black must not hang on the wavelengths that
//  a path has left, or the two sides would answer differently: with spectra none is taken for black. (A mirror share takes all the camera's
//  picks where the body is black: there the old question stays)
bool lampAnyBody( material* m ){ return lampLanes && ( !m->isReflective() || lampDye( m ) ); }
// mrt-202: the wavelengths at which lamp paths carry light for the dyes (lamp_draw.h's table): each dye's own draw of what it takes in
//  (spectral.h LampDraw), added up as equals. Empty: there is none
void Scene::buildLampDyes( void ){
	lampDyes.clear();
	if( !spectralOn || !lampLanes ) return;
	std::vector<const spectral::Fluorescence*> dyes;
	spectral::LampDraw::Builder sum;
	std::fill( sum.h.begin(), sum.h.end() - 1, 1.0 );
	for( surface_t* s : surfacesInScene ){
		const spectral::Fluorescence* f = lampDye( s->getMaterial() );
		if( !f || std::find( dyes.begin(), dyes.end(), f ) != dyes.end() ) continue;
		dyes.push_back( f );
		const float* t = lampDraw ? lampDraw->dye( f ) : nullptr;
		spectral::Curve c;
		for( int i = 0; i < spectral::N; i++ ) c.v[i] = (float)( f->seg[std::min( i, spectral::N - 2 )] * ( t ? t[spectral::N + i] : 1.0 ) );
		sum.add( c, 1.0 );
	}
	if( !dyes.empty() ) lampDyes = sum.table();
}
// a source lane's number is what it brings to a dye's light over this many nm, about a dye's band: so the lanes are about alike where the
//  picks and the roulette add them up. It is divided out again: no light hangs on it
static const double DYE_NM = 40.0;

LampCheck lampCheck;
thread_local std::vector<merge::Hit>* merge::sink = nullptr;
thread_local std::vector<merge::Place>* merge::places = nullptr;

bool LampTracer::passes( surface_t* s ) const { return lampThrough( s ) || ( frosted && lampFrosted( s, false ) ); }
bool LampTracer::startsAt( surface_t* s ) const { return everywhere ? passes( s ) : aimsAt( s ); }

bool lampMirror( surface_t* s, bool glossCone ){
	material* m = s->getMaterial();
	return m->isReflective() && !m->isMetal() && !m->isLayered() && !m->isHair() && !m->isThinWalled()
		&& !( m->isDielectric() && m->getRefractIndex() > 0.0 ) && m->getGloss() <= 0.0
		&& !photonFallbackCaster( m, glossCone ) && reliefFree( m ) && !whittedShades( m );
}

bool lampChainAt( surface_t* s ){
	material* m = s->getMaterial();
	return !m->isMetal() && !m->isLayered() && !m->isCloth() && !m->isHair() && !m->isThinWalled() && !( m->isDielectric() && m->getRefractIndex() > 0.0 )
		&& !m->getFluorescence() && !m->hasSubsurface() && reliefFree( m ) && !m->getRoughMap() && !m->getSpecMap() && !m->getSlopeMap() && !whittedShades( m );
}

// mrt-193: what is true of a surface where path.cc's bounce comes to `c < pMirror` with no gloss
bool lampMirrorShare( surface_t* s ){
	material* m = s->getMaterial();
	return m->isReflective() && max3( m->getReflect() ) > 0.0 && m->getGloss() <= 0.0 && !m->isMetal() && !m->isLayered()
		&& !( m->isHair() && !strcmp( s->name(), "hair" ) ) && !( m->isDielectric() && m->getRefractIndex() > 0.0 ) && !whittedShades( m );
}
bool lampHair( surface_t* s ){
	material* m = s->getMaterial();
	return material::hairLamps && m->isHair() && !strcmp( s->name(), "hair" ) && reliefFree( m ) && !( m->isDielectric() && m->getRefractIndex() > 0.0 );		// (hair is path traced whatever else its material says: path.cc)
}
bool lampRough( surface_t* s, bool glossCone ){
	material* m = s->getMaterial();
	return m->isReflective() && max3( m->getReflect() ) > 0.0 && m->getGloss() > 0.0 && !glossCone && !m->isMetal() && !m->isLayered() && !m->isCloth()
		&& !( m->isHair() && !strcmp( s->name(), "hair" ) ) && !( m->isDielectric() && m->getRefractIndex() > 0.0 )
		&& ( material::reliefMirror || reliefFree( m ) ) && !whittedShades( m );
}
bool lampReliefMirror( surface_t* s ){
	return material::reliefMirror && lampMirrorShare( s ) && !s->getMaterial()->isThinWalled() && !reliefFree( s->getMaterial() );
}
bool lampWalkLook( surface_t* s ){ return material::reliefWax || reliefFree( s->getMaterial() ); }
double lampOwnPart( surface_t* s, bool shadingPhong ){
	material* m = s->getMaterial();
	if( m->isHair() || m->isCloth() || whittedShades( m ) || ( m->isDielectric() && m->getRefractIndex() > 0.0 ) ) return 1.0;
	if( m->isMetal() ){
		if( m->getRoughMap() ) return 1.0;
		const SurfLook k = surfLook( m, shadingPhong );		// (METAL, or LAYERS with a metal under them)
		return !( k.sheen > 0.0 ) && mrt::surf::looksPast( std::sqrt( k.ax * k.ay ) ) && ( !( k.coat > 0.0 ) || mrt::surf::looksPast( k.coatA ) ) ? 0.0 : 1.0;
	}
	if( !m->isReflective() || m->isLayered() || ( m->getGloss() > 0.0 && !mrt::surf::looksPast( ggx::glossAlpha( m->getGloss() ) ) ) ) return 1.0;
	gmVector3 R = m->getReflect();
	for( int ch = 0; ch < 3; ch++ ) R[ch] = std::min( 1.0, std::max( 0.0, R[ch] ) );
	return 1.0 - mean3( R );
}
bool lampBrightShare( surface_t* s, bool shadingPhong ){
	material* m = s->getMaterial();
	if( ( m->isHair() && !strcmp( s->name(), "hair" ) ) || ( m->isDielectric() && m->getRefractIndex() > 0.0 ) || m->isCloth() || whittedShades( m ) ) return false;
	auto mean = []( image_texture* map, double none ) -> double {		// a map's, by the last level of its pyramid, one texel
		if( !map ) return none;
		float x[3];
		map->copyLevel( map->levels() - 1, 0, 3, x );
		return x[0];
	};
	const SurfLook k = surfLook( m, shadingPhong, mean( m->getRoughMap(), -1.0 ), mean( m->getSpecMap(), 1.0 ) );
	auto peak = []( double f0, double aa ){ return f0 > 0.0 ? f0 / std::max( 4.0 * aa, 1e-12 ) : 0.0; };		// aa: alpha^2
	switch( k.kind ){
	case mrt::surf::GLOSS: return peak( 0.04 * k.ks, k.alpha * k.alpha ) >= 1.0;
	case mrt::surf::LOBES: return peak( k.ks * k.lobeF0 * k.w1, k.a1 * k.a1 ) + peak( k.ks * k.lobeF0 * ( 1.0 - k.w1 ), k.a2 * k.a2 ) >= 1.0;
	case mrt::surf::METAL: return peak( max3( m->getMetal()->f0 ), k.ax * k.ay ) >= 1.0;
	case mrt::surf::LAYERS: return peak( 0.04 * k.coat, k.coatA * k.coatA ) >= 1.0 || ( k.conductor ? peak( max3( m->getMetal()->f0 ), k.ax * k.ay ) : k.plastic ? peak( 0.04, k.ax * k.ay ) : 0.0 ) >= 1.0;
	default: return false;
	}
}
bool lampMapped( material* m ){ return m->isTextureMapped() || m->usesUVs() || m->hasProcTexture(); }
bool lampImageMirror( surface_t* s ){
	material* m = s->getMaterial();
	return lampMirrorShare( s ) && ( material::reliefPoints || !lampMapped( m ) );
}
bool lampImageLobe( surface_t* s, bool glossCone ){
	material* m = s->getMaterial();
	return lampRough( s, glossCone ) && mrt::surf::looksPast( ggx::glossAlpha( m->getGloss() ) ) && ( material::reliefPoints || !lampMapped( m ) );
}

bool lampImageBody( surface_t* s, bool shadingPhong ){
	material* m = s->getMaterial();
	if( ( m->isHair() && !strcmp( s->name(), "hair" ) ) || ( m->isDielectric() && m->getRefractIndex() > 0.0 ) || m->isCloth() || whittedShades( m )
		|| m->getFluorescence() || ( m->hasSubsurface() && !m->subsurfaceWalk() )
		|| ( !material::reliefPoints && ( !reliefFree( m ) || m->getRoughMap() || m->getSpecMap() ) ) ) return false;
	if( m->isReflective() && !m->isMetal() && !m->isLayered() && std::min( { m->getReflect()[0], m->getReflect()[1], m->getReflect()[2] } ) >= 1.0 ) return false;		// (its mirror share leaves the body nothing)
	const SurfLook k = surfLook( m, shadingPhong, m->getRoughMap() ? m->getRoughMap()->least() : -1.0 );		// (narrow anywhere: passes() says where)
	auto narrow = []( double a, double b ){ return mrt::surf::looksPast( std::sqrt( a * b ) ); };
	switch( k.kind ){
	case mrt::surf::GLOSS: return narrow( k.alpha, k.alpha );
	case mrt::surf::LOBES: return narrow( k.a1, k.a1 ) || ( k.w1 < 1.0 && narrow( k.a2, k.a2 ) );
	case mrt::surf::METAL: return narrow( k.ax, k.ay );
	case mrt::surf::LAYERS: return ( k.coat > 0.0 && narrow( k.coatA, k.coatA ) ) || ( ( k.conductor || k.plastic ) && narrow( k.ax, k.ay ) );
	default: return false;
	}
}

double lampPlainPick( material* m, bool linear, bool body ){
	if( m->isMetal() || m->isLayered() ) return 0.0;		// (path.cc: no mirror share beside them)
	gmVector3 R = m->getReflect();
	for( int ch = 0; ch < 3; ch++ ) R[ch] = std::min( 1.0, std::max( 0.0, R[ch] ) );
	const gmVector3 base = linear ? tonemap::srgbDecode( m->getColor() ) : m->getColor();
	const double pick = mirrorPick( mean3( R ), mean3( mul( base, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) ) ) );
	return body ? std::min( MIRROR_MOST, pick ) : pick;
}
double lampPointPick( material* m, bool mirror, bool body ){
	if( !mirror || !body ) return mirror ? 1.0 : 0.0;
	const double r = mean3( m->getReflect() );
	return std::min( 0.9, std::max( 0.1, r / ( r + 0.04 * std::min( 1.0, m->getSpecularStrength() ) ) ) );
}

bool lampWax( surface_t* s ){
	material* m = s->getMaterial();
	return m->hasSubsurface() && m->subsurfaceWalk() && !m->isMetal() && !m->isLayered() && !m->isHair()
		&& !( m->isDielectric() && m->getRefractIndex() > 0.0 ) && !m->isTextureMapped() && !m->getColorMap() && reliefFree( m )
		&& !m->hasProcTexture() && !whittedShades( m );
}

bool lampFace( surface_t* s, hit_t& hit, const gmVector3& n, gmVector3& face ){
	face = n;
	if( s->movesWithTime() ){		// mrt-206: the face as it is at the hit's time (plane::intersectAt; no getFace there)
		if( hit.hasTrueNormal() ) face = hit.getTrueNormal();
		face.normalize();
		if( dot( face, n ) < 0.0 ) face = -face;
		return true;
	}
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

// a direction about unit vector n, by the cosine
static gmVector3 cosineAbout( const gmVector3& n ){
	auto draw = [](){ return randDouble(); };
	return fromLw( Surf::cosineAbout( draw, toLw( n ) ) );
}

// a light's strength (scene.h): a traced lamp's radiance, the same toward every point (mrt-86); of the lights without a
//  size, a point's intensity and a sun's irradiance. A path carries that over its densities, a flux, so the light on
//  what it meets thins out as 1 / distance^2 by itself, through glass and by mirrors too; a sun's paths run along lines
static gmVector3 lampRadiance( Light* l ){
	if( !l->isArea() ) return l->getColor() * ( M_PI * l->strength() );
	if( l->standsIn() ) return l->getColor() * ( M_PI / l->nominalAngle() );		// mrt-206
	gmVector3 n;
	double area;
	const gmVector3 y = l->surfacePoint( 0.5, 0.5, n, area );
	return l->getColor() * ( M_PI / l->solidAngle( y ) );
}

gmVector3 lampRadianceOf( Light* l ){ return lampRadiance( l ); }

// mrt-203: a spot's part of the light its whole surface would send out: its cone's, about
double spotShare( Light* l ){
	if( !l->getIsSpot() ) return 1.0;
	const double cone = 2.0 * mrt::lamp::beamSize( l->getSpotCosOuter() );		// over pi
	return l->isRect() ? std::min( 1.0, cone ) : cone / 4.0;
}

double LampTracer::pdfW( const mrt::mnee::D3& y, const mrt::mnee::D3& w, double cosL, Light* from ) const {
	const bool bare = from && !from->isArea();
	if( bare && from->far() ) return pdfAcross( y, w, true );
	if( !from || !( bare || from->getIsSpot() ) ) return pdfW( y, w, cosL );
	return aimedPdf( y, w, freePdf( w, cosL, from ) );
}
double LampTracer::freePdf( const mrt::mnee::D3& w, double cosL, Light* from ) const {
	return from && ( !from->isArea() || from->getIsSpot() ) ? mrt::lamp::pointPdf( dot( toG( w ), from->getSpotDir() ), from->getSpotCosOuter() ) : cosL * 0.3183098861837907;
}

// 0 with lamp paths off, also where buildLampPaths refused them after it had listed the lamps: else a camera path leaves a lamp to
//  them that only the photon map has, and both count it (path.cc causticDropAs)
double Scene::lampDensity( Light* l ){
	if( !lamp.on ) return 0.0;
	if( !l->isArea() ){		// mrt-203: its chance
		for( size_t i = 0; i < lamp.bare.size(); i++ )
			if( lamp.bare[i] == l ) return lamp.bareShare * ( lamp.bareUpTo[i] - ( i ? lamp.bareUpTo[i - 1] : 0.0 ) );
		return 0.0;
	}
	for( Light* k : lamp.lights ) if( k == l ) return mean3( lampRadiance( l ) ) * spotShare( l ) * ( reach.asked == 2 ? 1.0 : reach.of( l ) ) / lamp.total;
	return 0.0;
}
double Scene::lampDensity( surface_t* s, double time ){
	if( s->movesWithTime() )		// mrt-206: its point's density as the light samples have it (areaRatio), by the share of them all
		return lamp.on && lamp.emitPower > 0.0 && material::lampMovers && starSampled( s, time ) ? emitterPdfArea( s, time ) * emitterPower / lamp.total : 0.0;
	return lamp.on && lamp.emitPower > 0.0 && emitterPdfArea( s ) > 0.0 && starSampled( s )
		? mean3( s->getMaterial()->getEmission() ) * ( reach.asked == 2 ? 1.0 : s->reach ) / lamp.total : 0.0;
}

// mrt-206: which light has no lamp paths, whatever the picture: a switch-off is never silent
void Scene::sayLampsLeftOut( void ){
	int unseen = 0, proxied = 0, glows = 0, moving = 0;
	for( Light* l : lightsInScene ){
		if( l->isTraced() || l->standsIn() ) continue;
		if( l->isArea() ) unseen++;
	}
	for( const Volume& v : volumes ) if( v.emits && v.lightProxy ) proxied++;
	for( surface_t* s : surfacesInScene ) if( s->getMaterial()->hasEmission() && !lampStarts( s ) ) ( s->movesWithTime() ? moving : glows )++;
	auto say = [&]( int n, const char* what, const char* why ){
		if( n ) cerr << "lamp paths: none from " << n << " " << what << " (" << why << ")" << endl; };
	say( unseen, "lamp(s) with `geometry off`", "they have no surface to start from and no light that falls off with distance" );
	say( proxied, "glowing volume(s)", "a `light_proxy` stands in for them" );
	say( moving, "moving glowing surface(s)", "not built: their light is the camera paths' alone" );
	say( glows, "glowing surface(s)", "hair, or not plainly shaded" );
}

// mrt-209: the camera at a time in the shutter (lamp_paths.h CamMotion)
void CamMotion::start( void ){
	static std::atomic<uint64_t> made( 0 );
	stamp = ++made;
}
const CamPose& CamMotion::at( double time ) const {
	static thread_local uint64_t of = 0;
	static thread_local double when = 0.0;
	static thread_local CamPose p;
	if( of != stamp || when != time ){
		p = mrt::cammotion::poseAt( keys.data(), (int)keys.size(), time );
		if( lensMoves() ) p.filmScale = lensAt( time ).filmHalfX / -p.llu;		// (the film's edge is the frame's at every time)
		of = stamp;  when = time;
	}
	return p;
}
// One design at every key and keys close together (mray.cc cameraKeys), so its numbers go in a straight line between two. The exit pupil is drawn from bounds that hold both keys': a sample's weight has the
//  bounds' area, so larger ones cost samples that the stop blocks and change no light
const optics::LensSystem& CamMotion::lensAt( double time ) const {
	static thread_local uint64_t of = 0;
	static thread_local double when = 0.0;
	static thread_local optics::LensSystem L;
	if( of == stamp && when == time ) return L;
	double s;
	const int k = mrt::cammotion::keyAt( (int)lenses.size(), time, s );
	const optics::LensSystem& a = lenses[k];
	const optics::LensSystem& b = lenses[k + 1];
	L = a;
	const auto mix = [&]( float x, float y ){ return (float)mrt::cammotion::mix( (double)x, (double)y, s ); };
	for( int i = 0; i < a.count; i++ ){
		L.e[i].radius = mix( a.e[i].radius, b.e[i].radius );
		L.e[i].thickness = mix( a.e[i].thickness, b.e[i].thickness );
		L.e[i].apRadius = mix( a.e[i].apRadius, b.e[i].apRadius );
	}
	L.stopRadius = mix( a.stopRadius, b.stopRadius );
	L.filmHalfX = mix( a.filmHalfX, b.filmHalfX );  L.filmHalfY = mix( a.filmHalfY, b.filmHalfY );
	L.filmHalfDiag = mix( a.filmHalfDiag, b.filmHalfDiag );
	L.rearZ = mix( a.rearZ, b.rearZ );  L.frontZ = mix( a.frontZ, b.frontZ );  L.pupilZ = mix( a.pupilZ, b.pupilZ );
	L.weightNorm = mix( a.weightNorm, b.weightNorm );
	for( int i = 0; i < optics::PUPIL_BINS; i++ ){
		for( int c = 0; c < 2; c++ ){
			L.pupil[i][c] = std::min( a.pupil[i][c], b.pupil[i][c] );
			L.pupil[i][c + 2] = std::max( a.pupil[i][c + 2], b.pupil[i][c + 2] );
		}
		L.pupilEll[i][0] = L.pupilEll[i][1] = 0.0f;
	}
	of = stamp;  when = time;
	return L;
}
const LampCam& CamMotion::camAt( const LampCam& cam, double time, LampCam& store ) const {
	if( !on() ) return cam;
	const CamPose& p = at( time );
	store = cam;
	store.eye = p.eye;  store.U = p.U;  store.Vv = p.Vv;  store.W = p.W;
	store.llu = p.llu;  store.llv = p.llv;  store.ru = p.ru;  store.rv = p.rv;  store.wr = p.wr;
	if( cam.halfDiag > 0.0 ) store.halfDiag = p.halfDiag;		// (mrt-211)
	if( cam.lens == mrt::lamp::LENS_THIN && cam.radius > 0.0 ){ store.radius = p.aperture;  store.focus = p.focus; }
	if( cam.lens == mrt::lamp::LENS_TRACED ){
		store.filmScale = p.filmScale;
		if( lensMoves() ){		// (traced_camera.cc lampLensSetup's two, with the disc that holds every key's)
			const optics::LensSystem& L = lensAt( time );
			double area;
			optics::sampleExitPupil<double>( L, 0.0, 0.0, 0.5, 0.5, area );
			const double r = cam.radius * L.mmPerUnit, disc = M_PI * r * r / ( p.ru * p.rv * p.filmScale * p.filmScale );
			store.gain = L.weightNorm * disc;
			store.dens = disc * L.rearZ * L.rearZ / area;
		}
	}
	return store;
}
gmVector3 Scene::eyeAt( double time ) const { return camMotion.on() ? toG( camMotion.at( time ).eye ) : view.getEye(); }

// mrt-211 (traced_camera.h lampLensSetup, lamp.h LensCam::least)
static void sayLampLeast( const char* who ){
	cerr << who << ": a very wide lens: light that comes in over " << (int)( acos( LAMP_LEAST ) * 180.0 / M_PI + 0.5 ) << " degrees off its axis stays the camera paths' alone" << endl;
}

void Scene::buildLampPaths( const LampCam& cam, const optics::LensSystem* lens, const LampGlare& glare, const char* cameraWhyNot ){
	lamp = LampTracer();
	merges.rays = false;
	const bool lensColours = cam.lens == mrt::lamp::LENS_TRACED || cam.turn & mrt::lamp::TURN_DIFFRACT;		// (the camera's own rays have wavelengths)
	// mrt-202: ... and with spectra they are the lamp paths' own (LampSeen::eye), where the switches let that be
	const char* lanesNot = !spectralOn ? nullptr : cam.lens == mrt::lamp::LENS_TRACED && !lensLanes ? "a traced lens and spectra"
		: cam.turn & mrt::lamp::TURN_DIFFRACT && !diffractLanes ? "diffraction and spectra" : cam.turn & mrt::lamp::TURN_GLARE && !glareLanes ? "glare and spectra" : nullptr;
	lampDisperses = spectralOn ? rainbowLanes && !lanesNot : !lensColours;
	if( settings.integrator != INTEGRATOR_PATH ) return;
	if( !settings.lampPaths ){
		cerr << "lamp paths: off (`lamp_paths off`)" << endl;
		return;
	}
	lamp.frosted = !settings.glossCone;
	for( surface_t* s : surfacesInScene ) if( lampFrostWide( s, settings.glossCone ) ) lamp.spare = 1;
	std::list<surface_t*> glass;
	for( surface_t* s : surfacesInScene ) if( lamp.passes( s ) ){
		glass.push_back( s );
		lamp.disperses = lamp.disperses || s->getMaterial()->isDispersive();
	}
	double top = 0.0;
	for( const Emitter& e : emitters ) if( lampStarts( e.surface ) ){
		lamp.emitPower = emitterPower;
		top = std::max( top, max3( e.emission ) );
	}
	lamp.total = lamp.emitPower;
	std::vector<Light*> from = tracedLights;
	for( Light* l : lightsInScene ) if( l->standsIn() ) from.push_back( l );		// mrt-206
	for( Light* l : from ){
		gmVector3 n;
		double area;
		l->surfacePoint( 0.5, 0.5, n, area );
		const gmVector3 Le = lampRadiance( l );
		const double power = area * mean3( Le ) * spotShare( l ) * reach.of( l );		// (mrt-206)
		if( !( power > 0.0 ) ) continue;
		lamp.total += power;
		lamp.lights.push_back( l );
		lamp.lightPower.push_back( lamp.total );
		top = std::max( top, max3( Le ) );
	}
	sayLampsLeftOut();
	// mrt-203: the lights without a size, suns and points. The caustics solver has a point's light through glass and by
	//  mirrors too (path.cc mneeDirect): each such path is one maker's alone, the solver leaves those that a lamp path can
	//  make (lampShares there). A sun's it never had: they are the lamp paths' alone
	bool suns = false;
	for( Light* l : lightsInScene ){
		if( l->isArea() || !( mean3( lampRadiance( l ) ) > 0.0 ) || ( l->far() && !( l->getVector().length() > 0.0 ) ) ) continue;
		lamp.bare.push_back( l );
		suns = suns || l->far();
	}
	if( mediaOn ) lamp.gas = gasGrids;		// mrt-203: and the glowing gas
	if( !( lamp.total > 0.0 ) && !env && lamp.bare.empty() && lamp.gas.empty() ){
		cerr << "lamp paths: off (no lamp, glowing surface or environment they can start from)" << endl;
		return;
	}
	// what they do not handle yet, for the whole picture
	const char* why = cameraWhyNot ? cameraWhyNot
		: spectralOn && mediaOn && !lampLanes ? "fog or volumes and spectra"
		: lanesNot ? lanesNot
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
		std::map<surface_t*, std::vector<double> > keys;		// (mrt-206: a moving sphere's boxes at its shutter keys)
		for( const AccelPrim& p : prims ){
			if( p.face < 0 && !p.keyBox.empty() ) keys[p.surf] = p.keyBox;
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
			// a sphere is its own bounding sphere (its box's is 1.7 times as large). mrt-206: one that moves has
			//  one about all of the shutter; between two keys centre and radius go in straight lines, so the keys do
			if( !strcmp( s->name(), "sphere" ) ){
				const std::vector<double>& K = keys[s];
				if( K.empty() ) t.r = ( (sphere*)s )->getRadius() * ( 1.0 + 1e-6 );
				else{
					const gmVector3 c = toG( t.c );
					t.r = 0.0;
					for( size_t k = 0; k + 5 < K.size(); k += 6 ){
						const gmVector3 lo( K[k], K[k + 1], K[k + 2] ), hi( K[k + 3], K[k + 4], K[k + 5] );
						t.r = std::max( t.r, ( ( lo + hi ) * 0.5 - c ).length() + ( hi[0] - lo[0] ) * 0.5 );
					}
					t.r *= 1.0 + 1e-6;
				}
			}
			if( t.r > 0.0 ) all.push_back( std::make_pair( t, s ) );
		}
		std::stable_sort( all.begin(), all.end(), []( const std::pair<LampTarget, surface_t*>& a, const std::pair<LampTarget, surface_t*>& b ){
			return a.first.r > b.first.r; } );
		return all;
	};
	std::vector<std::pair<LampTarget, surface_t*> > all = spheresOf( glass );
	if( all.size() > mrt::lamp::MAX_TARGETS ) all.resize( mrt::lamp::MAX_TARGETS );
	lamp.everywhere = true;		// mrt-193: always (`lamp_paths_everywhere`, mrt-180, is gone; the code of `off` is still here)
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
	auto shinyOf = [&]( bool bright ){
		std::list<surface_t*> mirrors;
		for( surface_t* s : surfacesInScene ) if( ( lampMirrorShare( s ) || ( bright && lampBrightShare( s, settings.shadingPhong ) ) ) && !lamp.passes( s ) ) mirrors.push_back( s );
		std::vector<std::pair<LampTarget, surface_t*> > shiny = spheresOf( mirrors );
		// not one that holds a point of a lamp (a large mirror-like floor, say): from inside it the aim
		//  is every direction, and half of those leave the lamp backwards (adversarial review)
		std::vector<gmVector3> at;
		for( Light* l : lamp.lights ){
			gmVector3 n;
			double area;
			for( int k = 0; k < 5; k++ ) at.push_back( l->surfacePoint( k == 4 ? 0.5 : k & 1, k == 4 ? 0.5 : k >> 1, n, area ) );
		}
		for( Light* l : lamp.bare ) if( !l->far() ) at.push_back( l->getVector() );		// mrt-203
		if( lamp.emitPower > 0.0 ) for( const Emitter& e : emitters ) if( lampStarts( e.surface ) ){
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
		return shiny;
	};
	// an equal share for each kind there is: by the cosine, at the glass, at the mirror shares. Each
	//  keeps at least a third of the paths it would have alone (a choice of noise, not of light)
	const std::vector<std::pair<LampTarget, surface_t*> > shiny = shinyOf( false );
	const int kinds = 1 + ( all.empty() ? 0 : 1 ) + ( shiny.empty() ? 0 : 1 );
	lamp.glassTargets = (int)all.size();
	auto aimAt = []( const std::vector<const std::vector<std::pair<LampTarget, surface_t*> >*>& kinds, std::vector<LampTarget>& targets ){		// returns the share aimed
		const int n = (int)std::count_if( kinds.begin(), kinds.end(), []( auto* k ){ return !k->empty(); } );
		for( auto* k : kinds ) for( auto a : *k ){ a.first.p = 1.0 / ( n * (double)k->size() );  targets.push_back( a.first ); }
		return (double)n / (double)( n + 1 );
	};
	const double aimShare = aimAt( { &all, &shiny }, lamp.targets );
	lamp.aimShare = lamp.everywhere ? aimShare : 1.0;
	for( const auto& a : all ) lamp.objects.push_back( a.second );
	for( const auto& a : shiny ) lamp.objects.push_back( a.second );
	// lamp paths a camera sample: EACH, and with all three kinds as many more as keep each kind its EACH / 2 (12:
	//  MEASURED on the wine at 1080 on the card, with 8 the glass and bottle had 7% and 11% more grain than before
	//  the mirror shares were aimed at, with 12 none; time +7%)
	lamp.each = lamp.everywhere ? settings.lampPathsEach > 0 ? settings.lampPathsEach : mrt::lamp::EACH * std::max( 2, kinds ) / 2 : 1;
	// mrt-202: and as many from the environment map, beside the lamps' own (a choice of noise, not of light)
	//  mrt-203: and again from the lights without a size; a sun's come along lines, as the map's
	const int starts = ( lamp.total > 0.0 ? 1 : 0 ) + ( env ? 1 : 0 ) + ( lamp.bare.empty() ? 0 : 1 ) + ( lamp.gas.empty() ? 0 : 1 );
	if( env || !lamp.bare.empty() || learn::asked ){		// (lamp_learn.h: its balls are measured against the scene)
		std::vector<AccelPrim> prims, shells;
		gatherAccelPrims( surfacesInScene, prims, shells );
		if( prims.empty() && ( env || suns ) ){ cerr << "lamp paths: off (nothing they could land on)" << endl;  return; }
		double lo[3], hi[3];
		sceneBox( lo, hi );
		if( prims.empty() && !volumes.empty() ) for( int k = 0; k < 3; k++ ){ lo[k] = volumes[0].lo[k];  hi[k] = volumes[0].hi[k]; }
		for( const Volume& v : volumes ) for( int k = 0; k < 3; k++ ){ lo[k] = std::min( lo[k], v.lo[k] );  hi[k] = std::max( hi[k], v.hi[k] ); }		// mrt-203
		const gmVector3 a( lo[0], lo[1], lo[2] ), b( hi[0], hi[1], hi[2] );
		lamp.envC = toD( ( a + b ) * 0.5 );
		lamp.envR = ( b - a ).length() * 0.5;
		if( !( lamp.envR > 0.0 ) ){ cerr << "lamp paths: off (a scene without a size)" << endl;  return; }
	}
	// mrt-203: a sun's paths come evenly over the whole scene's disc, so they seldom meet what is small in it (DERIVED: five
	//  heads of 0.15 on a floor of 6 x 6 get well under 1 % of them). They alone, then, are aimed at two kinds more, each kind
	//  with its equal share: the bright highlights, and all the other things, whatever their surface: skin, wax and plain matt
	//  throw light on themselves and their neighbours too (MEASURED on five heads side by side: aimed at the skin heads too, the
	//  dots on the left one went from 14 to 1). Not a thing whose disc is over half of the scene's: the even paths find it.
	//  The other lights' are not: a bounce meets those lights, and one more kind of target would cost each of them EACH / 2 paths more
	size_t sunShiny = 0, sunRest = 0;
	if( suns ){
		const std::vector<std::pair<LampTarget, surface_t*> > bright = shinyOf( true );
		std::list<surface_t*> others;
		for( surface_t* s : surfacesInScene ) if( !lamp.passes( s ) && !lampMirrorShare( s ) && !lampBrightShare( s, settings.shadingPhong ) ) others.push_back( s );
		std::vector<std::pair<LampTarget, surface_t*> > rest = spheresOf( others );
		rest.erase( std::remove_if( rest.begin(), rest.end(), [&]( const std::pair<LampTarget, surface_t*>& t ){
			return 2.0 * t.first.r * t.first.r > lamp.envR * lamp.envR; } ), rest.end() );
		rest.resize( std::min( rest.size(), mrt::lamp::MAX_TARGETS - all.size() - bright.size() ) );
		sunShiny = bright.size();  sunRest = rest.size();
		lamp.sunAim = aimAt( { &all, &bright, &rest }, lamp.sunTargets );
	}
	// mrt-203 (lamp_learn.h): in the place of all those kinds, one list: whatever is not large, glass, panes and all, with the same chance each
	if( learn::asked ) for( const std::pair<LampTarget, surface_t*>& t : spheresOf( surfacesInScene ) )
		if( 2.0 * t.first.r * t.first.r <= lamp.envR * lamp.envR ) lamp.things.push_back( { t.first.c, t.first.r, 1.0, 0 } );
	if( env ) top = std::max( top, env->top() );
	// mrt-206: most of the paths that would go nowhere in particular, to what the camera sees (lamp_reach.cc)
	auto alsoBalls = [&]( std::vector<LampTarget>& targets, double& g ) -> int {
		if( reach.balls.empty() ) return 0;
		const double was = g;
		g += ( 1.0 - g ) * reach.share;
		for( LampTarget& t : targets ) t.p *= was / g;
		for( LampTarget t : reach.balls ){ t.p *= ( 1.0 - was ) * reach.share / g;  targets.push_back( t ); }
		return (int)reach.balls.size();
	};
	if( lamp.everywhere ) lamp.balls = alsoBalls( lamp.targets, lamp.aimShare );
	if( suns ) alsoBalls( lamp.sunTargets, lamp.sunAim );
	// the lights without a size, each by the flux it sends (a choice of noise, not of light): a point's all round or into its
	//  cone, a sun's over the scene's disc. The picture's grain (LampTracer::start): their light has no limit, near a point
	//  or through a lens of glass, so there is room for 2^6 times a sun's, and for a point's from 1/1024 of the way to the
	//  scene's far end. Half of the paths by that flux, half evenly: a sun over a wide ground must not starve a lamp in it
	double sent = 0.0;
	for( Light* l : lamp.bare ){
		const gmVector3 I = lampRadiance( l );
		sent += mean3( I ) * ( l->far() ? M_PI * lamp.envR * lamp.envR : 4.0 * M_PI * spotShare( l ) );
		lamp.bareUpTo.push_back( sent );
		const double end = l->far() ? 1.0 : ( l->getVector() - toG( lamp.envC ) ).length() + lamp.envR;
		top = std::max( top, max3( I ) / M_PI * ( l->far() ? 64.0 : 1048576.0 / ( end * end ) ) );
	}
	for( size_t i = 0; i < lamp.bare.size(); i++ ) lamp.bareUpTo[i] = 0.5 * lamp.bareUpTo[i] / sent + 0.5 * ( i + 1 ) / lamp.bare.size();
	// a `geometry off` lamp's radiance grows with the distance it is seen from (seenFrom), and a mirror shows it as it is: the
	//  same room up to the scene's far end
	for( Light* l : lamp.lights ) if( l->standsIn() ){
		const double end = ( l->getVector() - toG( lamp.envC ) ).length() + lamp.envR;
		top = std::max( top, max3( lampRadiance( l ) ) * l->nominalAngle() * end * end / ( 1024.0 * l->sampleArea() ) );
	}
	if( !lamp.gas.empty() ) top = std::max( top, 4.0 * gasTop );		// (seen at some points of it only)
	// mrt-203: `one` paths a camera sample from each kind of start, `bare` from the lights without a size
	const bool sunsOnly = !lamp.bare.empty() && std::all_of( lamp.bare.begin(), lamp.bare.end(), []( Light* l ){ return l->far(); } );
	const double one = lamp.each, bare = lamp.bare.empty() ? 0.0 : sunsOnly && !( settings.lampPathsEach > 0 ) ? std::min( one, (double)mrt::lamp::SUN_EACH ) : one;
	const double sum = one * ( starts - ( lamp.bare.empty() ? 0 : 1 ) ) + bare;
	if( env ) lamp.envShare = one / sum;
	if( !lamp.gas.empty() ) lamp.gasShare = one / sum;
	if( !lamp.bare.empty() ) lamp.bareShare = bare / sum;
	if( !( settings.lampPathsEach > 0 ) ) lamp.each = (int)sum;
	// mrt-212, near_join.h askOf: what the brightest kind's paths carry each, x the paths (a choice of noise, not of light)
	lamp.sends = lamp.total * sum / one;
	if( env ){
		gmVector3 d;
		double pe;
		const gmVector3 L = env->sample( 0.5, 0.5, d, pe );
		if( pe > 0.0 ) lamp.sends = std::max( lamp.sends, lamp.envR * lamp.envR * mean3( L ) / ( pe * lamp.envShare ) );
	}
	if( lamp.bareShare > 0.0 ) lamp.sends = std::max( lamp.sends, sent / ( M_PI * lamp.bareShare ) );
	if( lamp.gasShare > 0.0 ){
		double all = 0.0;
		for( const mrt::GlowGrid& g : lamp.gas ) all += g.power;
		lamp.sends = std::max( lamp.sends, 4.0 * all / lamp.gasShare );
	}
	lamp.total = lamp.total > 0.0 ? lamp.total * sum / one : 1.0;		// lampPath's pick, and the lamps' densities
	if( !shiny.empty() ) cerr << "lamp paths: aimed at " << lamp.glassTargets << " glass object(s) and " << shiny.size() << " with a sharp mirror share, "
		<< 100.0 * lamp.aimShare << "% of them" << endl;
	if( !lamp.sunTargets.empty() ) cerr << "lamp paths: a sun's aimed at " << lamp.glassTargets << " glass object(s), " << sunShiny
		<< " with a mirror share or a bright highlight and " << sunRest << " other(s), " << 100.0 * lamp.sunAim << "% of them" << endl;
	lamp.allGlass = std::all_of( mneeGlassObjs.begin(), mneeGlassObjs.end(),
		[&]( surface_t* s ){ return lamp.passes( s ) && lamp.startsAt( s ); } );
	lamp.cam = cam;
	lamp.lens = lens;
	lamp.glare = glare;
	if( cam.lens == mrt::lamp::LENS_TRACED ){		// here, not sooner: it takes a tenth of a second
		double r;
		if( !lampLensSetup( *lens, cam.ru * cam.rv * cam.filmScale * cam.filmScale, r, lamp.cam.gain, lamp.cam.dens, lamp.cam.least ) ){
			cerr << "lamp paths: off (no light gets through the lens)" << endl;
			return;
		}
		for( const optics::LensSystem& L : camMotion.lenses ){		// mrt-209: one disc that holds every key's (camAt: its gain and dens)
			double rk, g, d;
			if( !lampLensSetup( L, 1.0, rk, g, d, lamp.cam.least ) ){ cerr << "lamp paths: off (no light gets through the lens)" << endl;  return; }
			r = std::max( r, rk );
		}
		lamp.cam.radius = r / lens->mmPerUnit;
		if( lamp.cam.least > cam.least ) sayLampLeast( "lamp paths" );
	}
	lamp.top = top;
	lamp.on = true;
	buildLampDyes();
	lamp.eyeFog = eyeFogReach();
	if( lamp.eyeFog > 0.0 ) cerr << "lamp paths: one more point of the fog on every stretch that passes the eye within " << lamp.eyeFog << endl;
	if( mediaOn ){		// mrt-203
		for( surface_t* s : surfacesInScene ) if( lamp.passes( s ) || lampPane( s ) || lampMirrorShare( s ) || lampRough( s, settings.glossCone ) ) lamp.behind = true;
		for( const Volume& v : volumes ) if( v.emits && v.lightProxy ) lamp.gasProxied = !lamp.gas.empty();
		// mrt-212: (without fogRays surfaces alone collect lamp paths behind a highlight)
		lamp.fogRays = lamp.everywhere && fogRays && std::any_of( surfacesInScene.begin(), surfacesInScene.end(), [&]( surface_t* s ){
			material* m = s->getMaterial();
			return m->isMetal() || m->isLayered() || m->hasLobes() || m->getSpecularStrength() > 0.0 || lampRough( s, settings.glossCone ) || lampFrosted( s, settings.glossCone ); } );
		merges.rays = lamp.fogRays;
		cerr << "lamp paths: and scattered by the fog and the volumes" << endl;
		if( !lamp.gas.empty() ) cerr << "lamp paths: and from " << lamp.gas.size() << " glowing volume(s), " << 100.0 * lamp.gasShare << "% of them" << endl;
	}
	if( !lamp.bare.empty() ) cerr << "lamp paths: and from " << lamp.bare.size() << " light(s) without a size (a sun, a point), "
		<< 100.0 * lamp.bareShare << "% of them" << endl;
	const size_t moving = std::count_if( surfacesInScene.begin(), surfacesInScene.end(), []( surface_t* s ){ return s->movesWithTime(); } );		// mrt-206
	if( moving ) cerr << "lamp paths: " << moving << " moving object(s), each met where it is at the path's time in the shutter" << endl;
	if( camMotion.on() ) cerr << "lamp paths: joined to the camera where it is at the path's time in the shutter" << endl;		// mrt-209
	const size_t wax = std::count_if( surfacesInScene.begin(), surfacesInScene.end(), lampWax );		// (mrt-193: `wax_lamp_paths` is gone: always)
	lamp.wax = wax > 0;
	lamp.gloss = true;		// (mrt-193: `gloss_lamp_paths` is gone: always)
	if( lamp.gloss ) cerr << "lamp paths: and on from glossy" << ( spectralOn && !lampLanes ? "" : " and waxy" ) << " surfaces" << endl;
	if( lamp.wax && ( !spectralOn || lampLanes ) ) cerr << "lamp paths: and on through " << wax << " waxy object(s)" << endl;
	const size_t painted = std::count_if( surfacesInScene.begin(), surfacesInScene.end(), []( surface_t* s ){		// mrt-206 (path.cc waxOwn)
		material* m = s->getMaterial();
		return m->hasSubsurface() && m->subsurfaceWalk() && !m->isMetal() && !m->isLayered() && !lampWax( s ) && reliefFree( m ); } );
	if( painted && ( !spectralOn || lampLanes ) ) cerr << "lamp paths: not through " << painted << " waxy object(s) with a texture; merged where the camera's walk comes out" << endl;
	if( spectralOn ) cerr << "lamp paths: at " << spectralLanes() << " wavelength(s) each" << ( !lampLanes ? "; they end at dyes, wax, skin, metals and layers" : lampDyes.empty() ? "" : ", and as many more for the dyes" ) << endl;
	if( thinShells ){		// mrt-211
		const size_t panes = std::count_if( surfacesInScene.begin(), surfacesInScene.end(), lampPane ),
			others = std::count_if( surfacesInScene.begin(), surfacesInScene.end(), []( surface_t* s ){ return s->getMaterial()->isThinWalled(); } ) - panes;
		if( panes ) cerr << "lamp paths: and through " << panes << " thin-walled sheet(s), and mirrored by them, to what the camera sees through them and in them; a lamp seen so itself is the camera's paths'" << endl;
		if( others ) cerr << "lamp paths: " << others << " thin-walled sheet(s) with relief, ink or toon: light by way of them stays the camera's paths'" << endl;
	}
	// mrt-207: where one ends and its light stays with the camera's paths (more noise, no light lost): never without a word
	auto ends = [&]( const char* what, auto is ){
		const size_t n = std::count_if( surfacesInScene.begin(), surfacesInScene.end(), [&]( surface_t* s ){ return !whittedShades( s->getMaterial() ) && is( s, s->getMaterial() ); } );
		if( n ) cerr << "lamp paths: end at " << n << " " << what << ": light by way of them stays the camera's paths'" << endl; };
	auto hair = []( surface_t* s ){ return s->getMaterial()->isHair() && !strcmp( s->name(), "hair" ); };
	auto isGlass = []( material* m ){ return m->isDielectric() && m->getRefractIndex() > 0.0; };
	auto body = [&]( surface_t* s, material* m ){ return !hair( s ) && !isGlass( m ) && !m->isMetal() && !m->isLayered() && !m->isCloth(); };
	ends( "surface(s) with `subsurface_method profile` (a fitted blur of the direct light; the default walk has them)",
		[&]( surface_t* s, material* m ){ return ( !spectralOn || lampLanes ) && body( s, m ) && m->hasSubsurface() && !m->subsurfaceWalk(); } );
	ends( "waxy surface(s) with a texture or relief (at the walk through them)",
		[&]( surface_t* s, material* m ){ return ( !spectralOn || lampLanes ) && body( s, m ) && m->hasSubsurface() && m->subsurfaceWalk() && !lampWax( s ); } );
	ends( "hair surface(s)", [&]( surface_t* s, material* ){ return hair( s ) && !( lamp.everywhere && lampHair( s ) ); } );
	if( lamp.disperses ) cerr << "lamp paths: through dispersive glass at one wavelength each" << endl;
	if( !lampDisperses ) ends( "glass object(s) with dispersion (not in a spectral scene, nor with a traced lens or diffraction)",
		[&]( surface_t* s, material* m ){ return !hair( s ) && !m->isThinWalled() && m->isDispersive(); } );
	ends( "rough glass object(s) with `gloss_cone on`, or with relief (`--relief-glass off`)",
		[&]( surface_t* s, material* m ){ return !hair( s ) && isGlass( m ) && !m->isThinWalled() && ( lampDisperses || !m->isDispersive() ) && !lampThrough( s ) && !lampFrosted( s, settings.glossCone ); } );
	ends( "layered surface(s) (`layers weighted`)", [&]( surface_t* s, material* m ){ return ( !spectralOn || lampLanes ) && !hair( s ) && !isGlass( m ) && !m->isCloth() && m->isLayered() && settings.layersWeighted; } );
	ends( "mirror share(s) with relief, with `gloss_cone on`, or left to the photon map", [&]( surface_t* s, material* m ){
		return body( s, m ) && m->isReflective() && max3( m->getReflect() ) > 0.0 && !lampReliefMirror( s )
			&& ( photonFallbackCaster( m, settings.glossCone ) || ( !lampMirror( s, settings.glossCone ) && !lampRough( s, settings.glossCone ) ) ); } );
	cerr << "lamp paths: from " << lamp.lights.size() << " light(s)" << ( lamp.emitPower > 0.0 ? " and the emissive surfaces" : "" ) << ( env ? " and the environment" : "" )
		<< ( lamp.everywhere ? " towards everything, and" : "" ) << " through " << lamp.glassTargets << " glass object(s)"
		<< ( cam.lens == mrt::lamp::LENS_THIN ? cam.radius > 0.0 ? ", joined to the thin lens" : ", joined to the eye" : cam.lens ? ", joined through the traced lens" : "" )
		<< ( cam.turn & mrt::lamp::TURN_GLARE ? ", spread by the glare" : "" ) << ( cam.turn & mrt::lamp::TURN_DIFFRACT ? ", spread by the diffraction" : "" )
		<< ( cam.catEye > 0.0 ? ", through the cat's eye" : "" ) << ( cam.distort != 0.0 ? ", through the lens distortion" : "" ) << endl;
}

// mrt-171: the film points that see p by way of the lens point q, w the unit direction to it,
//  and their colours (the pinhole and the thin lens: one, white). dist: to where the camera's
//  rays start, the eye or q, or a traced lens's front glass
void Scene::lampSees( const LampCam& cam, const optics::LensSystem* lens, const gmVector3& p, const gmVector3& q, const gmVector3& w,
		LampSeen& at, double& dist, double time, const double* uLambda, const LampGlare* glare, const double* own, const double* light, int ownN ){
	at.n = 0;
	double g[optics::LAMP_TURN_DIMS];		// mrt-189
	if( cam.turn ) for( double& x : g ) x = randDouble();
	const optics::GlareView none = {};
	const optics::GlareView& G = cam.turn & mrt::lamp::TURN_GLARE ? glare->glare : none;
	const double F = cam.turn & mrt::lamp::TURN_GLARE ? glare->share : 0.0;
	double sx = 0.0, sy = 0.0;				// diffraction: the film point's shift at one nm
	if( cam.turn & mrt::lamp::TURN_DIFFRACT ){
		optics::samplePsf<double>( glare->psf.row, glare->psf.col, glare->psf.n, glare->psf.perUnit, g[2], g[3], sx, sy );
		const double size = camMotion.on() ? camMotion.at( time ).kPsf : glare->kPsf;		// (mrt-209)
		sx *= size;  sy *= size;
	}
	auto seenAt = [&]( double& fx, double& fy ) -> double { return cam.halfDiag > 0.0 ? mrt::lamp::filmSeen( cam, toD( q ), fx, fy ) : 1.0; };		// mrt-211
	auto keep = [&]( double fx, double fy, const gmVector3& c ){
		if( !( fx >= 0.0 && fy >= 0.0 && fx < cam.w && fy < cam.h ) ) return;
		if( cam.halfDiag > 0.0 && !at.n ){
			at.own = mrt::lamp::filmSeen( cam, toD( q ), at.ux, at.uy ) > 0.0;
			if( !at.own ){ at.ux = fx;  at.uy = fy; }		// (the glare turned it in from where none looks)
		}
		at.fx[at.n] = fx;  at.fy[at.n] = fy;  at.c[at.n++] = c;
	};
	auto put = [&]( double fx, double fy, const gmVector3& c ){
		const double seen = seenAt( fx, fy );
		if( seen > 0.0 ) keep( fx, fy, c * seen );
	};
	// own: the path's wavelengths, light: in each (LampSeen::eye); film: where one lands, in pixels, and its light there (seenAt; 0: nowhere)
	auto lanesAt = [&]( auto film, double f ){
		double X[PathLanes::N], Y[PathLanes::N];
		double seen[PathLanes::N];
		bool in[PathLanes::N];
		double all, with = 0.0;
		const int j = mrt::lamp::laneDrawn( light, ownN, randDouble(), all );
		if( j < 0 ) return;
		for( int k = 0; k < ownN; k++ ){
			seen[k] = film( own[k], X[k], Y[k] );
			in[k] = seen[k] > 0.0 && X[k] >= 0.0 && Y[k] >= 0.0 && X[k] < cam.w && Y[k] < cam.h;
		}
		if( !in[j] ) return;
		for( int k = 0; k < ownN; k++ ){
			in[k] = in[k] && (size_t)X[k] == (size_t)X[j] && (size_t)Y[k] == (size_t)Y[j];
			if( in[k] ) with += light[k];
		}
		for( int k = 0; k < ownN; k++ ) at.eye[k] = in[k] ? all / with * seen[k] : 0.0;
		keep( X[j], Y[j], gmVector3( f, f, f ) );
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
		if( own ){
			lanesAt( [&]( double lam, double& X, double& Y ) -> double { X = fx - sx * lam / cam.ru;  Y = fy - sy * lam / cam.rv;  return seenAt( X, Y ); }, f3 );
			return;
		}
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
	if( own ){
		lanesAt( [&]( double lam, double& X, double& Y ) -> double {
			if( !optics::lampFilm<double>( L, ql, d, lam, X, Y ) ) return 0.0;
			X = ( -( X - sx * lam ) / cam.filmScale - cam.llu ) / cam.ru;  Y = ( -( Y - sy * lam ) / cam.filmScale - cam.llv ) / cam.rv;
			return 1.0; }, f );
		at.ux = at.fx[0];  at.uy = at.fy[0];
		return;
	}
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

///////////// mrt-203: lamp paths in fog and volumes /////////////
//
// A lamp path scatters where the light does: the distance by the medium's density (as tracePath's own), the way on by the
//  phase function, times the albedo. Each point but the one the lamp lights itself is joined to the camera (Pharr, Jakob and
//  Humphreys, "Physically Based Rendering", 3rd ed., 16.3.3, the case t = 1, with a medium's vertex: the phase function and
//  what the medium lets by, no cosine). So the light that a camera path finds only by scattering close beside a small
//  lamp, or onto a shiny thing and by its highlight into the lamp, comes from many lamp paths instead.
double glowPdf( const std::vector<mrt::GlowGrid>& g, const gmVector3& x, const gmVector3& d );		// path.cc, these three
double fogPhase( double cosT, double g );
gmVector3 fogScatter( const gmVector3& d, double g, double u, double v );

// mrt-212 (gpu/shared/near_join.h): the lamp path's last vertex, if it is a place that the camera's first point can be joined to: one
//  joined to the eye from the next vertex shares its light with that join
struct NearPlace { bool on = false;  gmVector3 p, n;  double kF = 0.0, g = 0.0;  int med = merge::Place::NONE, list = mrt::nearjoin::EVEN; };		// n: the face, or the light's way in the fog

// a spectral scene's lanes (lampPathAs), as the fog dims and joins them: n of them in all, the camera sees the first `seen`; 0: an RGB path
struct LampLight { int n = 0, seen = 0;  double *lam = nullptr, *lane = nullptr;  const gmVector3* eye = nullptr; };
struct Scene::LampWalk {
	enum { GOES_ON, SCATTERS, ENDS };		// (to the surface; at a point of the medium, and there is a new ray)
	Light* light;				// where it started: a light, a surface, or the environment
	surface_t* surf;
	bool fromEnv, fromFar;		// (fromFar: the environment or a sun: from beyond everything)
	double &pA, &pw, cosL, pe, time;
	bool fromGas, &open;		// mrt-203: (open: LampCheck's [4], no glass or mirror next to the gas)
	double one;					// 1; 0: a light without a size, that no bounce meets (lamp.h pointPdf)
	ray_t& ray;
	gmVector3& beta;
	double &F, &sX;
	bool &inFog, &onlyGlass;
	int &matt, &most;
	bool &first;				// mrt-211: nothing yet but panes it passed (a passed pane is no vertex)
	double &since;				// and how far through them since the last vertex
	const GlassList& inside;	// mrt-203: the glasses the path is in
	int v;						// every surface, those panes too
	// the first vertex lies in the fog, at `lit`: the equi-angular draw's part of sX waits for the next one, where the
	//  camera's ray through it comes from
	Light* owed;
	gmVector3 lit;
	int med;					// ... and what scatters there (FogAt::med)
	// LampCheck's kind of its light; under 0: not counted
	int kind( void ) const { return one > 0.0 ? fromGas ? open ? 4 : 1 : inFog ? 2 : sX > 0.0 ? 0 : 1 : sX > 0.0 ? 3 : -1; }
	bool   free;				// from a light without a size, and not scattered yet (lampPathAs)
	const double& lambda;		// mrt-203: lampPathAs's
	const gmVector3& colour;
	NearPlace &near;			// mrt-212
	LampLight lanes;			// mrt-202
	const int& past;			// (merge::Hit::past)
	double away, base;			// (gas: how far back its mean point is) and the density by which a path leaves that is not aimed
	// (lamp_learn.h) on its way along d it has met its first surface or its first point of the fog
	const gmVector3& from;		// where it left
	//  (then `on`: how far on its way would have ended: at the haze's points, which lie all along it, the balls would be far wider than what the lamp lights)
	void teach( const gmVector3& q, const gmVector3& d, double on = 0.0 ) const {
		if( !learn::here ) return;
		const gmVector3 p = q + d * on;
		const double back = fromGas ? away + on : ( p - from ).length();
		if( fromFar ) learn::starts[learn::path] = learn::startAt( p, d, pw, fromEnv ? learn::SKY : learn::SUN );
		else if( back > 0.0 ) learn::starts[learn::path] = learn::startAt( p, d, pw, learn::NEAR, back, base );
	}
	void arrive( Scene& scene, const gmVector3& p ){
		gmVector3 w = lit - p;
		const double t = w.length();
		if( t > 0.0 ) sX *= 1.0 + scene.fogLampOver( owed, p, w / t, t, med );
		owed = nullptr;
	}
};

void Scene::gasLeft( LampWalk& w, const gmVector3& p, const gmVector3& d ){
	w.pA = lamp.gasLine( toD( p ), toD( -d ), w.pw, w.away );
	if( settings.glowAlongRay && w.pA > 0.0 ) w.pA *= lampTr( p, -d, w.away );		// (gasRatio's)
}

bool Scene::standInLit( Light* l, const gmVector3& p, const gmVector3& d, double& way, int v, double time, surface_t* in, gmVector3& beta, const double* lam, double* lane, int lanes ){
	const gmVector3 wi = -d;
	double to = way;
	if( !l->isRect() ){
		// the lamp is the disc about its centre that faces p, somewhat behind where the path left its ball
		if( !l->hitBy( p, wi, to ) ) return false;
		const double more = to - way;
		if( more > 2.0 * gmEPSILON ){
			const gmVector3 y = p - d * way;
			double t;
			bool front;
			if( !tracedLights.empty() && nearestLight( y, wi, gmEPSILON, more, t, front ) ) return false;
			for( Light* k : lightsInScene ) if( k != l && k->stops() && k->hitBy( p, wi, t ) && t < to && k->emitsToward( p ) ) return false;
			ray_t sr;
			sr.set_origin( y );
			sr.set_dir( wi );
			gmVector3 tr( 1, 1, 1 );
			double at[2 * PathLanes::N] = { 1, 1, 1, 1, 1, 1, 1, 1 };		// (lampPathAs MOST: a dye's own wavelengths too)
			if( !lampReaches( sr, more, v, time, tr, lam, lanes, lanes ? at : nullptr ) ) return false;
			if( lanes ) for( int k = 0; k < lanes; k++ ) lane[k] *= at[k] * ( in ? beer( in, more, lam[k] )[0] : 1.0 );
			else{
				if( thinShells ) beta = mul( beta, tr );
				if( in ) beta = mul( beta, beer( in, more, 0.0 ) );
			}
			if( mediaOn ) beta = beta * mediaTr( y, wi, more );
		}
		else to = way;
	}
	way = to;
	beta = beta * l->seenFrom( p );
	return max3( beta ) > 0.0;
}

// mrt-212 (gpu/shared/eye_fog.h)
double Scene::eyeFogReach( void ) const {
	if( !eyeFog || !fogOn || !( settings.fogDensity > 0.0 ) ) return 0.0;
	const mrt::mnee::D3 on = lamp.cam.W * ( lamp.cam.wr < 0.0 ? -1.0 : 1.0 );
	double fx, fy;
	return mrt::eyefog::reachOf( mrt::lamp::pixelDensity( lamp.cam, lamp.cam.eye + on, on, fx, fy ), nearAsk() );
}
double Scene::eyeFogGain( const LampCam& cam, const gmVector3& x, const gmVector3& d ) const {
	return lamp.eyeFog > 0.0 ? mrt::eyefog::gain( toD( x ) - cam.eye, toD( d ), lamp.eyeFog, settings.fogDensity ) : 0.0; }
// the path's stretch from its last vertex (or pane) to tEnd: a point of the fog drawn about the eye, joined to it as the path's own is. The path
//  stays as it was
void Scene::lampEyePoint( LampWalk& w, double tEnd, LampPicture& out ){
	const gmVector3 o = w.ray.get_origin(), d = w.ray.get_dir_norm();
	LampCam moved;
	double t, t0, t1, tl;
	if( !mrt::eyefog::draw( toD( o ), toD( d ), camMotion.camAt( lamp.cam, w.time, moved ).eye, lamp.eyeFog, randDouble(), t ) ) return;
	if( !( t > gmEPSILON ) || !fogSpan( o, d, tEnd, t0, t1 ) || !( t > t0 && t < t1 ) ) return;
	const gmVector3 p = o + d * t;
	// (what stops the camera's path on its way from here: as in lampMedium)
	for( Light* l : lightsInScene )
		if( !w.free && l->stops() && l->hitBy( p, -d, tl ) && tl < t && l->emitsToward( p ) ) return;
	const gmVector3 beta = w.beta;
	const double sX = w.sX;
	Light* const owed = w.owed;
	gmVector3 albedo = settings.fogColor;
	if( settings.tonemap != TONEMAP_NONE ) albedo = tonemap::srgbDecode( albedo );
	const LampLight& at = w.lanes;		// (with spectra: each lane its own, as in lampMedium)
	double was[2 * PathLanes::N], reflects[2 * PathLanes::N];
	for( int k = 0; k < at.n; k++ ){
		was[k] = at.lane[k];
		if( w.inside.n ) at.lane[k] *= beer( w.inside.top(), t, at.lam[k] )[0];
		reflects[k] = spectral::reflectance( albedo, at.lam[k] )[0];
	}
	if( w.inside.n && !at.n ) w.beta = mul( w.beta, beer( w.inside.top(), t, 0.0 ) );
	if( w.owed ) w.arrive( *this, p );
	const double by = mediaTr( o, d, t );
	if( by > 0.0 ) lampFogJoin( w, p, -1, settings.fogG, albedo, reflects, false, by, out );
	for( int k = 0; k < at.n; k++ ) at.lane[k] = was[k];
	w.beta = beta;
	w.sX = sX;
	w.owed = owed;
}

int Scene::lampMedium( LampWalk& w, double tEnd, LampPicture& out ){
	const double inf = std::numeric_limits<double>::infinity();
	const gmVector3 o = w.ray.get_origin(), d = w.ray.get_dir_norm();
	double tl;
	bool front;
	if( !tracedLights.empty() && nearestLight( o, d, gmEPSILON, tEnd, tl, front ) ) tEnd = tl;
	if( lamp.eyeFog > 0.0 && !w.first && w.matt < w.most ) lampEyePoint( w, tEnd, out );		// mrt-212
	// the first scattering before that, as tracePath finds it
	double tc = inf;
	int med = -2;		// -1: the fog; 0..: that volume
	double t0, t1;
	if( fogOn && fogSpan( o, d, tEnd, t0, t1 ) ){
		const double t = t0 - log( 1.0 - randDouble() ) / settings.fogDensity;
		if( t < t1 ){ tc = t;  med = -1; }
	}
	for( size_t i = 0; i < volumes.size(); i++ ){
		const Volume& V = volumes[i];
		if( !V.span( o, d, std::min( tEnd, tc ), t0, t1 ) ) continue;
		for( double t = t0; ; ){
			t -= log( 1.0 - randDouble() ) / V.density;
			if( t >= t1 ) break;
			if( randDouble() * V.density < V.sigmaT( o + d * t ) ){ tc = t;  med = (int)i;  break; }
		}
	}
	if( med == -2 ) return LampWalk::GOES_ON;
	const gmVector3 p = o + d * tc;
	// what stops the camera's path on its way from here
	const bool first = w.first;
	const double back = w.fromFar && w.v == 1 ? inf : tc;
	double way = w.since + tc;
	Light* const own = first && w.light && w.light->standsIn() ? w.light : nullptr;		// mrt-206
	if( back > tc && !tracedLights.empty() && nearestLight( p, -d, gmEPSILON, inf, tl, front ) ) return LampWalk::ENDS;
	for( Light* l : lightsInScene )
		if( !w.free && l != own && l->stops() && l->hitBy( p, -d, tl ) && tl < back && l->emitsToward( p ) ) return LampWalk::ENDS;
	const LampLight& at = w.lanes;		// mrt-202: with spectra: each lane its own, as tracePath has it
	if( own && !( at.n ? standInLit( own, p, d, way, w.v, w.time, w.inside.top(), w.beta, at.lam, at.lane, at.n ) : standInLit( own, p, d, way, w.v, w.time, w.inside.top(), w.beta ) ) ) return LampWalk::ENDS;
	if( w.inside.n ){		// (as tracePath)
		if( at.n ) for( int k = 0; k < at.n; k++ ) at.lane[k] *= beer( w.inside.top(), tc, at.lam[k] )[0];
		else w.beta = mul( w.beta, beer( w.inside.top(), tc, 0.0 ) );
	}
	if( w.owed ) w.arrive( *this, p );
	if( w.fromGas && first ) gasLeft( w, p, d );
	if( first ) w.teach( p, d, tEnd < inf ? tEnd - tc : 0.0 );
	const double g = med < 0 ? settings.fogG : volumes[med].g;
	gmVector3 albedo = med < 0 ? settings.fogColor : volumes[med].albedo;
	if( settings.tonemap != TONEMAP_NONE ) albedo = tonemap::srgbDecode( albedo );
	if( at.n ) lampLaneCounts.fog.fetch_add( 1, std::memory_order_relaxed );
	double reflects[2 * PathLanes::N];		// the albedo at each lane; albedo: their mean over the light they carry, a grey
	if( at.n ){
		double sum = 0.0, all = 0.0;
		for( int k = 0; k < at.n; k++ ){ reflects[k] = spectral::reflectance( albedo, at.lam[k] )[0];  sum += at.lane[k] * reflects[k];  all += at.lane[k]; }
		const double mean = all > 0.0 ? sum / all : 0.0;
		albedo = gmVector3( mean, mean, mean );
	}
	const bool glass = w.onlyGlass;
	w.onlyGlass = false;
	// (the lamp straight onto the first point that the camera sees: its light samples and the equi-angular draw are good at that)
	if( !first && w.matt < w.most ) lampFogJoin( w, p, med, g, albedo, reflects, true, 1.0, out );
	const double pl = !first ? 0.0 : w.fromGas ? glowGrids.empty() ? 0.0 : glowPdf( glowGrids, p, -d ) : w.fromEnv ? w.pe : w.light ? w.light->samplePdf( p, -d, way ) : emitterPdfArea( w.surf, w.time ) * way * way / w.cosL;
	const double toLamp = !first || w.fromGas ? 1.0 : lampTr( p, -d, w.fromFar ? inf : way );
	w.near.on = false;
	if( merges.ask > 0.0 && merges.on && !inTinted( w.inside ) && w.F > 0.0 && w.most - w.matt > 1 ){		// mrt-212: a place for the camera's first point
		w.near = NearPlace{ true, p, d, w.pA * w.pw * M_PI / ( w.cosL * w.F ), g, med };
		if( merge::places ){
			merge::Place h = {};
			const gmVector3 lit = at.n ? w.beta : mul( w.lambda > 0.0 ? mul( w.beta, w.colour ) : w.beta, albedo );		// (the camera's first point, seen directly, has not met the glass: merge_grid.h owesColour)
			for( int c = 0; c < 3; c++ ){ h.p[c] = p[c];  h.n[c] = (float)d[c];  h.out[c] = (float)lit[c]; }
			for( int k = 0; k < at.seen; k++ ) h.lane[k] = (float)( at.lane[k] * reflects[k] );
			h.kF = (float)( w.one > 0.0 ? w.near.kF : -w.near.kF );
			h.sX = (float)( first ? toLamp > 0.0 ? pl / toLamp : 0.0 : w.sX );
			h.g = (float)g;
			h.owed = first ? w.light : nullptr;
			h.med = (int16_t)med;
			h.v = (uint16_t)std::min( w.v, 65535 );
			h.more = (uint8_t)std::min( 255, w.most - w.matt );
			h.lit = first;
			h.past = (uint8_t)w.past;
			h.fogged = lamp.fogRays;
			h.pts = -1;
			merge::places->push_back( h );
		}
	}
	if( !first && w.matt < w.most && merge::sink && ( lamp.behind || lamp.fogRays ) && w.F > 0.0 ){		// kept for the camera's paths that see it through glass (merge.h), as on a surface, or look along a ray
		merge::Hit h;
		for( int c = 0; c < 3; c++ ){ h.p[c] = p[c];  h.wi[c] = (float)-d[c];  h.power[c] = (float)w.beta[c]; }
		for( int k = 0; k < at.seen; k++ ) h.lane[k] = (float)at.lane[k];
		h.dye = false;
		h.coloured = w.lambda > 0.0;
		h.kF = (float)( ( w.one > 0.0 ? w.pA : -w.pA ) * w.pw * M_PI / ( w.cosL * w.F ) );
		h.sX = (float)w.sX;
		h.s = nullptr;
		h.med = (int16_t)med;
		h.v = (uint16_t)std::min( w.v, 65535 );
		h.glass = glass;
		h.more = (uint8_t)std::min( 255, w.most - w.matt );
		h.past = 0;		// (not asked there)
		h.fogged = false;
		h.pts = -1;
		h.tell = learn::here ? learn::path : (uint32_t)finds::lampWay.bits;
		h.chained = h.deep = false;
		h.back = 0.0f;
		h.outer = true;
		h.kind = w.kind() < 0 ? (uint8_t)merge::Hit::NONE : (uint8_t)w.kind();
		merge::sink->push_back( h );
	}
	if( ++w.matt >= w.most + lamp.spare ) return LampWalk::ENDS;
	const double live = std::min( 1.0, max3( albedo ) );
	if( !( live > 0.0 ) || randDouble() >= live ) return LampWalk::ENDS;
	w.beta = mul( w.beta, albedo ) / live;
	for( int k = 0; k < at.n; k++ ) at.lane[k] *= reflects[k] / albedo[0];		// (their mean is in beta)
	const double u = randDouble(), v = randDouble();
	const gmVector3 on = fogScatter( d, g, u, v );
	if( first ){
		w.sX = mrt::lamp::sampledRatio( pl, 1.0, mrt::lamp::fogDens( fogPhase( dot( d, on ), g ), toLamp ) );
		w.inFog = w.open = true;
		if( w.light ){ w.owed = w.light;  w.lit = p;  w.med = med; }
	}
	w.ray.set_origin( p );
	w.ray.set_dir( on );
	if( finds::on ) finds::lampWay.add( finds::Way::V );
	return LampWalk::SCATTERS;
}

// mrt-212: the surface of a place as the camera's x1 has it, along c from there: the set-up of lampPath's own join (seenFrom, normalFrom)
//  lam (a spectral scene): the camera's nl wavelengths, the first of them the pass's number hero0
bool Scene::placeSeen( const merge::Place& h, const gmVector3& c, double time, PlaceSeen& o, const double* lam, int nl, int hero0 ){
	const gmVector3 p( h.p[0], h.p[1], h.p[2] ), d( h.d[0], h.d[1], h.d[2] ), n( h.n[0], h.n[1], h.n[2] ), G( h.face[0], h.face[1], h.face[2] ),
		b( h.b[0], h.b[1], h.b[2] ), kd( h.kd[0], h.kd[1], h.kd[2] );
	surface_t* s = const_cast<surface_t*>( h.s );
	material* m = s->getMaterial();
	const bool linear = settings.tonemap != TONEMAP_NONE, sheet = m->isCloth(), layer = !sheet && ( m->isMetal() || m->isLayered() );
	const bool relief = !sheet && ( b[0] != n[0] || b[1] != n[1] || b[2] != n[2] );
	// (from behind the relief's normal no path came from here by a lobe: tracePath's lampOk)
	if( !sheet && !( dot( c, G ) > 0.0 && dot( c, n ) > 0.0 && ( !relief || ( dot( b, d ) < -1e-9 && dot( b, c ) > 0.0 ) ) ) ) return false;
	gmVector3 left( 1, 1, 1 );
	if( !layer && !sheet && m->isReflective() ) for( int k = 0; k < 3; k++ ) left[k] = 1.0 - std::min( 1.0, std::max( 0.0, m->getReflect()[k] ) );
	const SurfLook look = surfLook( m, settings.shadingPhong, h.rough, h.spec, h.bump );
	const gmVector3 f0 = !layer ? gmVector3() : linear ? tonemap::srgbDecode( m->getMetal()->f0 ) : m->getMetal()->f0;
	const std::optional<thinfilm::Film> film = layer ? surfFilm( s, m, p, time, f0 ) : std::nullopt;
	const LwFilm lwFilm{ film ? &*film : nullptr };
	Surf x;
	const mrt::lw::V3<double> wi = toLw( -d );
	if( h.mirror ){		// (as lampPath's sharedRough; it is no surface that collects, so it has no class and stops no fog)
		SurfMirror m1;
		m1.init( toLw( b ), toLw( c ), h.rough );
		double pc;
		const double f = m1.f( wi, pc ) * ( relief ? mrt::surf::terminator( toLw( n ), toLw( b ), mrt::surf::cosBend( toLw( n ), toLw( b ) ), wi ) : 1.0 );
		o.dens = m1.dens( wi );
		o.f = lam ? gmVector3( 1, 1, 1 ) : gmVector3( f, f, f );
		if( lam ) for( int k = 0; k < nl; k++ ) o.lane[k] = h.lane[( hero0 + k ) % spectralLanes()] * f;
		o.cls = mrt::surf::NOWHERE;
		o.foggy = true;
		o.passes = h.pts >= 0 && lampImagePasses( s );
		return f > 0.0 && o.dens > 0.0;
	}
	auto from = [&]( const SurfColours& col, double top ) -> bool {		// (false: no bounce goes from there toward the light)
		x.init( look, SurfSide{ toLw( p ), toLw( c ), toLw( b ), toLw( sheet ? b : n ), toLw( G ), relief, false, false },
			0.0, SurfMeans{ surfMean( col.kd ), surfMean( col.ks ), top }, col );
		x.weighIn( sheet ? SurfMeans{ 0.0, 0.0, 0.0 } : surfPlain( m, look, left, linear ), surfTextured( m ) );
		if( !( o.dens > 0.0 ) ) o.dens = x.dens( wi );
		return o.dens > 0.0;
	};
	const double dShare = 1.0 - ( m->hasSubsurface() ? m->getSubsurfaceStrength() : 0.0 );
	if( lam ){
		// with spectra its colours are made at the camera's wavelengths, as lampPath's own join makes them (greys, atLanes, atLane): a, b and c of
		//  them as the three channels, or under a film, whose colour is RGB, one that is drawn (layerSeen)
		const spectral::Curve* refl = m->getReflectance();
		const spectral::Fluorescence* fl = lampDyes.empty() ? nullptr : lampDye( m );
		const gmVector3 fuzz = look.sheen > 0.0 ? skin::fuzzColour( kd, m->getLayers()->sheenTint ) : gmVector3(), R = gmVector3( 1, 1, 1 ) - left;
		std::optional<thinfilm::Film> filmOne;
		LwFilm lwOne;
		auto at = [&]( int a, int b, int c ) -> SurfColours {
			const int k[3] = { a, b, c };
			gmVector3 kdL, leftL, f0L, fuzzL;
			for( int i = 0; i < 3; i++ ){
				const double l = lam[k[i]];
				leftL[i] = 1.0 - spectral::reflectance( R, l )[0];
				kdL[i] = ( refl ? refl->at( l ) : spectral::reflectance( kd, l )[0] ) * leftL[i] * ( fl ? 1.0 - fl->absorb( l ) : 1.0 );
				if( layer ) f0L[i] = spectral::reflectance( f0, l )[0];
				fuzzL[i] = fuzzAt( fuzz, l )[0];
			}
			SurfColours col = surfColours( m, look, kdL, kdL, leftL, f0L, film ? &lwOne : nullptr );
			col.fuzz = toCols( fuzzL );
			return col;
		};
		double light[PathLanes::N];
		for( int k = 0; k < nl; k++ ) light[k] = h.lane[( hero0 + k ) % spectralLanes()];
		o.f = gmVector3( 1, 1, 1 );
		if( film ){
			double all;
			const int j = mrt::lamp::laneDrawn( light, nl, randDouble(), all );
			if( j < 0 ) return false;
			filmOne = surfFilm( s, m, p, time, spectral::reflectance( f0, lam[j] ) );
			lwOne.f = filmOne ? &*filmOne : nullptr;
			const SurfColours col = at( j, j, j );
			if( !from( col, max3( fuzz ) ) ) return false;
			o.f = fromCols( x.f( wi, col, dShare ) );
			o.lane[j] = all;
		}
		else for( int k = 0; k < nl; k += 3 ){
			const SurfColours col = at( k, std::min( k + 1, nl - 1 ), std::min( k + 2, nl - 1 ) );
			if( !from( col, max3( fuzz ) ) ) return false;
			if( h.dye ){		// (what it gives out goes by the body alone, whatever colour that has)
				for( int i = 0; i < nl; i++ ) o.lane[i] = light[i] * ( x.dyed( wi, dShare ) * x.through( wi ) );
				break;
			}
			const Surf::C f = x.f( wi, col, dShare );
			for( int i = 0; i < 3 && k + i < nl; i++ ) o.lane[k + i] = light[k + i] * f.c[i];
		}
	}
	else{
		const SurfColours col = surfColours( m, look, kd, kd, left, f0, &lwFilm );
		if( !from( col, surfTop( col.fuzz ) ) ) return false;
		o.f = fromCols( x.f( wi, col, dShare ) );
	}
	o.cls = x.narrow( wi );
	o.foggy = x.fogTakes( wi );
	Surf::Pass to;
	o.passes = h.pts >= 0 && lampImageBodyOn( s ) && x.passes( wi, to );
	return max3( o.f ) > 0.0;
}

// mrt-212: what a lamp path joined to the eye at x1 keeps beside the join to its last vertex. seen: the camera's density across its ray at x1 x what
//  the fog lets by; p1: its bounce's toward that vertex; rest: the weight's sum without that join
double Scene::nearLeaves( const NearPlace& w, const gmVector3& x1, double seen, double p1, double rest ){
	const double a = w.on ? merges.nearChance( seen ) : 0.0;
	if( !( a > 0.0 ) ) return 1.0;
	gmVector3 c = w.p - x1;
	c.normalize();
	const double at = nearAt( x1, w.p, w.med == merge::Place::NONE ? -dot( c, w.n ) : M_PI * fogPhase( -dot( c, w.n ), w.g ) );
	return mrt::nearjoin::leaves( rest, mrt::nearjoin::ratio( a, merges.K[w.list], w.kF, p1, at ) );
}

bool Scene::lampReaches( ray_t& sr, double dist, int v, double time, gmVector3& tr, const double* at, int n, double* trAt ){
	int panes;
	return shadowThrough( sr, gmEPSILON, dist - gmEPSILON, time, tr, at, n, trAt, &panes ) && ( !panes || ( panes > 0 && v + panes < settings.vertexLimit() ) );
}

// the light scattered at p toward the camera, as at a surface (lampPath): its weight is r / ( 1 + sX + r ), r with lamp::fogSeen
// a lamp path's light joined to the camera at a surface (or point) of the kind `here` (finds.h)
static inline void landed( LampPicture& out, size_t pixel, const double rgb[3], double unit, int here ){
	out.add( pixel, rgb, unit );
	if( learn::here ) learn::hit( learn::path, pixel, ( rgb[0] + rgb[1] + rgb[2] ) / 3.0 * learn::perPath, learn::weight );
	if( !finds::on ) return;
	finds::mark( finds::Way().with( here ).to( (uint32_t)finds::lampWay.bits ), finds::JOINED, true );
	finds::count( ( rgb[0] + rgb[1] + rgb[2] ) / 3.0, pixel );
}

//  (reflects: a spectral scene's albedo at each lane. mrt-212, eye_fog.h: r / ( 1 + sX + r ( 1 + gain ) ), the path's own point's and lampEyePoint's alike)
void Scene::lampFogJoin( const LampWalk& w, const gmVector3& p, int med, double g, const gmVector3& albedo, const double* reflects, bool own, double by, LampPicture& out ){
	LampCam moved;
	const LampCam& cam = camMotion.camAt( lamp.cam, w.time, moved );		// mrt-209: where it is at this path's time
	gmVector3 q = toG( cam.eye );
	if( cam.lens ){
		const double u = randDouble(), v = randDouble();
		q = toG( mrt::lamp::lensPoint( cam, u, v ) );
	}
	gmVector3 c = q - p;
	double dist = c.length(), fx, fy, gain = 1.0;
	if( !( dist > gmEPSILON ) ) return;
	c = c / dist;
	double Pc = cam.lens ? mrt::lamp::lensDensity( cam, toD( q ), toD( p ), toD( c ) ) : mrt::lamp::pixelDensity( cam, toD( p ), toD( c ), fx, fy );
	mrt::lamp::joinGain( cam, toD( q ), toD( p - q ), Pc, gain );
	if( !( Pc > 0.0 ) ) return;
	LampSeen at;
	lampSees( cam, camMotion.glassAt( lamp.lens, w.time ), p, q, c, at, dist, w.time, nullptr, &lamp.glare, w.lanes.n ? w.lanes.lam : nullptr, w.lanes.lane, w.lanes.seen );
	if( !at.n ) return;
	ray_t sr;
	sr.set_origin( p );
	sr.set_dir( c );
	gmVector3 tr( 1, 1, 1 );		// mrt-211: through panes
	const LampLight& L = w.lanes;
	double seenPane[PathLanes::N] = { 1, 1, 1, 1 };
	if( !( L.n ? lampReaches( sr, dist, w.v, w.time, tr, L.lam, L.seen, seenPane ) : lampReaches( sr, dist, w.v, w.time, tr ) ) ) return;
	const double f = fogPhase( dot( c, w.ray.get_dir_norm() ), g ), through = mediaTr( p, c, dist );
	if( !( through > 0.0 ) ) return;
	const double toEye = lampTr( p, c, dist );
	const double r = mrt::lamp::ratio( lamp.paths(), w.pA, w.pw, w.cosL, mrt::lamp::fogSeen( Pc, f, toEye ) * w.F );
	gmVector3 col = albedo;
	if( L.n ){		// mrt-202: the lanes' light as the camera sees it, each times the albedo there
		col = gmVector3();
		for( int k = 0; k < L.seen; k++ ) col += L.eye[k] * ( L.lane[k] * reflects[k] * seenPane[k] * at.eye[k] * ( w.inside.n ? beer( w.inside.top(), dist, L.lam[k] )[0] : 1.0 ) );
	}
	else if( w.inside.n ) at.dim( beer( w.inside.top(), dist, 0.0 ) );		// mrt-203: an eye in the same glass (no solid glass is between)
	if( w.lambda > 0.0 ) at.dim( w.colour );
	const double made = med < 0 ? 1.0 + eyeFogGain( cam, p, w.ray.get_dir_norm() ) : 1.0, rAll = r * made;		// mrt-212
	const gmVector3 lit = mul( w.beta, col ) * ( f * Pc * through * by ), all = thinShells && !L.n ? mul( lit, tr ) : lit, e = all * ( ( w.one > 0.0 ? gain * rAll / ( 1.0 + w.sX + rAll ) : gain * mrt::lamp::share( rAll, w.sX ) ) / made );
	if( !( r > 0.0 ) ) return;
	if( lampCheck.on && own && w.kind() >= 0 ) LampCheck::add( lampCheck.lamp[w.kind()], mul( all, at.sum() ) * gain );
	if( learn::here ) learn::weight = rAll / ( w.one + w.sX + rAll );
	const double left = inTinted( w.inside ) ? 1.0 : nearLeaves( w.near, p, Pc * toEye, f, w.one + w.sX + rAll );		// mrt-212
	for( int k = 0; k < at.n; k++ ){
		const double rgb[3] = { e[0] * left * at.c[k][0], e[1] * left * at.c[k][1], e[2] * left * at.c[k][2] };
		landed( out, (size_t)at.fx[k] + (size_t)at.fy[k] * cam.w, rgb, lamp.unit, finds::Way::V );
	}
}

// Lamp path number `index` of the seed's picture, its light added to `out`
void Scene::lampPath( uint64_t seed, uint64_t index, LampPicture& out ){
	if( spectralOn ) lampPathAs<true>( seed, index, out );
	else lampPathAs<false>( seed, index, out );
}

// mrt-201, SPEC: a spectral scene's. The path carries the camera's lanes (scene.h PathLanes): `beta` is what
//  all of them share, RGB (the lamp's `color`), and lane[k] a number for each, the
//  lamp's spectrum over the reference white, `absorption` and the surfaces' reflectances, which are grey at one
//  wavelength (spectral.h). Every pick is made once for all lanes, with chances that do not depend
//  on the lane (the lanes' mean colour), so each lane's weight is its own f over them, as path.cc has it.
//  The densities in the weights (pA, pw, the lobe's pick by the material's own colour) hold no wavelength
//  on either side
template<bool SPEC> void Scene::lampPathAs( uint64_t seed, uint64_t index, LampPicture& out ){
	rngSeed( seed ^ 0x1A3B5C7D9E0F2143ULL, index );
	const double inf = std::numeric_limits<double>::infinity();
	const int maxVertices = settings.vertexLimit();	// tracePath's
	const bool linear = settings.tonemap != TONEMAP_NONE;

	// a point on a lamp, by power; its radiance; the direction into a glass object's sphere
	gmVector3 y, ny, Le;
	Light* fromLight = nullptr;
	surface_t* fromSurf = nullptr;
	const double pick = randDouble() * lamp.total, a = randDouble(), b = randDouble();
	const double bareAt = lamp.total * ( 1.0 - lamp.bareShare );
	const bool fromBare = lamp.bareShare > 0.0 && pick >= bareAt;		// mrt-203: a sun or a point
	const bool fromGas = lamp.gasShare > 0.0 && !fromBare && pick >= lamp.total * ( 1.0 - lamp.bareShare - lamp.gasShare );	// a glowing volume
	const Volume* gasVol = nullptr;		// (a spectral scene's path)
	double gasT = 0.0;
	const bool fromEnv = lamp.envShare > 0.0 && !fromBare && !fromGas && !( pick < ( lamp.lights.empty() ? lamp.emitPower : lamp.lightPower.back() ) );
	double pe = 0.0;		// mrt-202: the map's density of the direction
	double when = NO_TIME;	// its time in the shutter, where the start needs it
	gmVector3 d;
	if( fromEnv ){
		Le = env->sample( a, b, d, pe );
		if( !( pe > 0.0 ) ) return;
		d.normalize();
		pe = env->pdf( d );		// (as the camera's paths read it)
		d = -d;
		ny = d;
	}
	else if( fromBare ){
		const double x = ( pick - bareAt ) / ( lamp.total - bareAt );
		const size_t i = std::min( lamp.bare.size() - 1,
			(size_t)( std::upper_bound( lamp.bareUpTo.begin(), lamp.bareUpTo.end(), x ) - lamp.bareUpTo.begin() ) );
		fromLight = lamp.bare[i];
		Le = lampRadiance( fromLight );
		if( fromLight->far() ){ d = -fromLight->getVector();  d.normalize(); }
		else y = fromLight->getVector();
	}
	else if( fromGas ){		// (glow_grid.h start; Le: its light per unit volume, sigma_t Le of the camera's paths)
		const double x = ( pick / lamp.total - ( 1.0 - lamp.bareShare - lamp.gasShare ) ) / lamp.gasShare;
		double at[3];
		mrt::glow::start( lamp.gas.data(), (int)lamp.gas.size(), x, a, b, randDouble(), at );
		y = gmVector3( at[0], at[1], at[2] );
		if constexpr( SPEC ){		// mrt-201: one of the volumes that glow at y, by its density there: each has its own spectrum
			double all = 0.0;
			for( const Volume& V : volumes ) if( V.emits && !V.lightProxy ){
				gmVector3 e;
				double T;
				const double sigma = V.sigmaGlow( y, e, T );
				if( !( sigma > 0.0 ) ) continue;
				all += sigma;
				if( gasVol && randDouble() * all >= sigma ) continue;
				gasVol = &V;  gasT = T;  Le = e;
			}
			if( gasVol ) Le = Le * all;		// (its density over the chance it was taken by, its share of all)
		}
		else for( const Volume& V : volumes ) if( V.emits && !V.lightProxy ){
			gmVector3 e;
			const double sigma = V.sigmaGlow( y, e );
			if( sigma > 0.0 ) Le += e * sigma;
		}
		if( !( max3( Le ) > 0.0 ) ) return;
	}
	else if( pick < lamp.emitPower ){
		double unused;
		surface_t* s = nullptr;
		if( material::lampMovers && emitters.back().moves ) when = passTime >= 0.0 ? passTime : randDouble();		// mrt-206: where it is hangs on its time
		Le = sampleEmitter( gmVector3(), pick / lamp.emitPower, a, b, y, ny, unused, &s, when );
		if( !starSampled( s, when ) ) return;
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
	const bool spot = fromLight && fromLight->getIsSpot();		// mrt-203
	const bool fromFar = fromEnv || ( fromBare && fromLight->far() );
	const double yAt[3] = { y[0], y[1], y[2] };
	double pA = fromGas ? lamp.gasShare * mrt::glow::startPdf( lamp.gas.data(), (int)lamp.gas.size(), yAt ) : fromEnv ? lamp.envShare * pe : fromLight ? lampDensity( fromLight ) : lampDensity( fromSurf, when );
	const bool fromSun = fromBare && fromLight->far();
	const std::vector<LampTarget>& targets = fromSun ? lamp.sunTargets : lamp.targets;
	const double aimShare = fromSun ? lamp.sunAim : lamp.aimShare;
	const LampAims& byKind = lamp.aims[fromEnv ? learn::SKY : fromSun ? learn::SUN : learn::NEAR];
	const LampAims* const learned = byKind.on ? &byKind : nullptr;		// mrt-203: by the learned places (lamp_learn.h), not by the lists
	bool aimed = learned ? randDouble() < learned->share : !lamp.everywhere || ( aimShare > 0.0 && randDouble() < aimShare );
	const int K = (int)targets.size(), j = aimed && !learned ? mrt::lamp::pickTarget( targets.data(), K, randDouble() ) : 0;
	LampTarget to = { lamp.envC, lamp.envR, 1.0 };
	if( aimed && learned ){ const LampAim& a = learned->tree[mrt::lamp::pickAim( learned->tree.data(), randDouble() )];  to = { a.c, a.r, 1.0 }; }
	else if( aimed ) to = targets[j];
	if( aimed && !fromFar && ( learned || j >= K - lamp.balls ) && mrt::lamp::ballHolds( to, toD( y ) ) ) aimed = false;		// mrt-206 (lamp.h aimPdf)
	const double ua = randDouble(), ph = 2.0 * M_PI * randDouble();
	const double drawn = randDouble();		// its time in the shutter
	const double time = passTime >= 0.0 ? passTime : when >= 0.0 ? when : drawn;		// mrt-206: or the pass's (merge.h passTimes)
	if( fromFar ) y = toG( mrt::lamp::acrossFrom( to.c, to.r, lamp.envC, lamp.envR, toD( d ), ua, sin( ph ), cos( ph ) ) );
	else if( aimed ) d = toG( mrt::lamp::aim( to, toD( y ), ua, sin( ph ), cos( ph ) ) );
	else if( fromGas ) d = toG( mrt::lamp::beamDir( mrt::mnee::d3( 0, 0, 1 ), -1.0, ua, sin( ph ), cos( ph ) ) );		// evenly all round
	else if( spot || fromBare ) d = toG( mrt::lamp::beamDir( toD( fromLight->getSpotDir() ), fromLight->getSpotCosOuter(), ua, sin( ph ), cos( ph ) ) );
	else{		// by the cosine about ny
		gmVector3 a1 = cross( fabs( ny[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ), ny );
		a1.normalize();
		const double st = sqrt( ua );
		d = a1 * ( st * cos( ph ) ) + cross( ny, a1 ) * ( st * sin( ph ) ) + ny * sqrt( 1.0 - ua );
	}
	d.normalize();
	const double cosL = fromEnv || fromBare || fromGas ? 1.0 : dot( ny, d );
	if( !( cosL > 0.0 && pA > 0.0 ) ) return;
	double pw = fromGas ? lamp.gasPdf( toD( y ), toD( d ) ) : fromEnv ? lamp.pdfAcross( toD( y ), toD( d ) ) : lamp.pdfW( toD( y ), toD( d ), cosL, fromLight );
	if( !( pw > 0.0 ) ) return;
	gmVector3 beta = Le * ( cosL / ( pA * pw ) );
	// mrt-201: the lanes; eye[k]: the camera's throughput at lam[k] (its curves), over their number
	const int lanes = SPEC ? spectralLanes() : 0;
	// mrt-202: and as many more, srcs, where there are dyes: light at wavelengths that a dye may take in, drawn by lampDyes, not the
	//  camera's. lane: over their density, their number and DYE_NM. All surfaces, glass and air take from them as from the others; a dye
	//  turns them into light at the camera's wavelengths. eye: 0
	const int srcs = SPEC && !lampDyes.empty() ? lanes : 0, every = lanes + srcs;
	enum { MOST = 2 * PathLanes::N };
	double lam[MOST] = {}, lane[MOST] = { 1, 1, 1, 1, 1, 1, 1, 1 };
	gmVector3 eye[MOST];
	auto srcDraw = [&]( double u, double& l ) -> double {
		const float* t = lampDyes.data();
		double f;
		l = mrt::lampdraw::draw<double>( t, u, spectral::LMAX );
		const double q = l > 0.0 ? t[mrt::lampdraw::stepOf( l, f )] * mrt::lampdraw::lineAt( t, l ) / t[3 * mrt::lampdraw::N] : 0.0;
		return q > 0.0 ? 1.0 / ( q * srcs * DYE_NM ) : 0.0;
	};
	if constexpr( SPEC ){
		const double u = passU >= 0.0 ? passU : randDouble();
		const spectral::Curve* S = fromLight ? fromLight->getSpectrum() : nullptr;
		for( int k = 0; k < lanes; k++ ){
			lam[k] = cameraWavelength( optics::heroU( u, k ), eye[k] );
			eye[k] = eye[k] / (double)lanes;
			if( S ) lane[k] = S->at( lam[k] ) / spectral::white( lam[k] );		// (path.cc lightAt)
			if( gasVol && gasVol->bySpectrum() ) lane[k] = gasVol->overWhite( lam[k], gasT );
		}
		if( srcs ){
			const double us = randDouble();
			for( int k = lanes; k < every; k++ ){
				lane[k] = srcDraw( optics::heroU( us, k - lanes ), lam[k] );
				if( S && lane[k] > 0.0 ) lane[k] *= S->at( lam[k] ) / spectral::white( lam[k] );
				if( gasVol && gasVol->bySpectrum() && lane[k] > 0.0 ) lane[k] *= gasVol->overWhite( lam[k], gasT );
			}
		}
		if( gasVol ){		// (cool gas is dim at every lane: that belongs to what they share)
			double m = 0.0;
			for( int k = 0; k < every; k++ ) m += lane[k] / every;
			if( !( m > 0.0 ) ) return;
			for( int k = 0; k < every; k++ ) lane[k] /= m;
			beta = beta * m;
		}
		if( S ) beta = fromLight->getBase() * ( M_PI * ( fromBare ? fromLight->strength() : 1.0 / ( fromLight->standsIn() ? fromLight->nominalAngle() : fromLight->solidAngle( y ) ) ) * cosL / ( pA * pw ) );		// (lampRadiance)
	}
	// the mean of a number for each lane over the light they carry
	auto laneMean = [&]( const double* x ) -> double {
		double a = 0.0, b = 0.0;
		for( int k = 0; k < every; k++ ){ a += lane[k] * x[k];  b += lane[k]; }
		return b > 0.0 ? a / b : 0.0;
	};
	// how much more than their mean the strongest lane takes (`--top-lane`): by it the path goes on
	auto laneTop = [&]( const double* x, double mean ) -> double { return SPEC && spectral::topLane ? mrt::lamp::lanesTop( lane, x, every, mean ) : 1.0; };
	// has the camera's own wavelengths any light left? (Past layers the one may be a source's)
	auto eyeLit = [&]() -> bool {
		for( int k = 0; k < lanes; k++ ) if( lane[k] > 0.0 ) return true;
		return !SPEC; };
	// a surface's body at the lanes: rho[k], its reflectance for the colour c x left[k], what a mirror share
	//  leaves it; their mean, as a grey
	auto greys = [&]( material* m, const gmVector3& c, double* rho, const double* left ) -> gmVector3 {
		const spectral::Curve* refl = m->getReflectance();
		for( int k = 0; k < every; k++ ) rho[k] = ( refl ? refl->at( lam[k] ) : spectral::reflectance( c, lam[k] )[0] ) * left[k];
		const double g = laneMean( rho );
		return gmVector3( g, g, g );
	};
	// the lanes' light as the camera sees it, each times rho[k] (null: 1); seenPane[k]: what the panes before the camera let
	//  through; toEye[k] (mrt-203): of a join, what the glass that the eye stands in with it does
	double seenPane[PathLanes::N] = { 1, 1, 1, 1 }, toEye[PathLanes::N] = { 1, 1, 1, 1 }, byLens[PathLanes::N] = { 1, 1, 1, 1 };		// (byLens: LampSeen::eye, in toEye too)
	auto seenAs = [&]( const double* rho ) -> gmVector3 {
		gmVector3 c;
		for( int k = 0; k < lanes; k++ ) c += eye[k] * ( ( rho ? lane[k] * rho[k] : lane[k] ) * seenPane[k] * toEye[k] );
		return c;
	};
	// the share of the light that a pane, or a film on glass, sends on: Rp the reflectance (a film's has a colour), chance: of this way, mirrored or not
	//  bands: Rp in the bands' shares (rough glass, path.cc frostBands)
	auto byPane = [&]( const gmVector3& Rp, bool mirrored, double chance, bool bands = false ) -> bool {
		if constexpr( SPEC ){		// (the camera's byLane, path.cc; the lanes' mean goes to beta, as at a mirror share)
			double t[MOST];
			for( int k = 0; k < every; k++ ){
				t[k] = bands ? spectral::byBands( Rp, lam[k] ) : spectral::reflectance( Rp, lam[k] )[0];
				if( !mirrored ) t[k] = 1.0 - t[k];
			}
			const double g = laneMean( t );
			if( !( g > 0.0 ) ) return false;
			for( int k = 0; k < every; k++ ) lane[k] *= t[k] / g;
			beta = beta * ( g / chance );
		}
		else beta = mul( beta, mirrored ? Rp : gmVector3( 1, 1, 1 ) - Rp ) / chance;
		return max3( beta ) > 0.0;
	};
	// mrt-203, Beer's law (scene.h GlassList), as tracePath: over a stretch of length t in glass g (null: none), sheets on the way or not
	auto beerIn = [&]( surface_t* g, double t ){
		if( !g ) return;
		if constexpr( SPEC ) for( int k = 0; k < every; k++ ) lane[k] *= beer( g, t, lam[k] )[0];		// (grey at one wavelength)
		else beta = mul( beta, beer( g, t, 0.0 ) );
	};
	// mrt-203: its wavelength (nm) from its first dispersive glass on, else 0, and that one's colour weight. `beta` is without it: a
	//  join gives it to what the camera sees (beerJoin), a merge as merge_grid.h owesColour says
	double lambda = 0.0;
	gmVector3 colour( 1, 1, 1 );
	GlassList inside;
	// one that does not end at a glass's face from inside
	auto beerAll = [&]( double t ){ beerIn( inside.top(), t ); };
	// a join's, to an eye in the same glass (no solid glass is between), before seenAs; and the colour of its wavelength
	auto beerJoin = [&]( surface_t* g, double t, LampSeen& at ){
		if constexpr( SPEC ) for( int k = 0; k < lanes; k++ ) toEye[k] = ( g ? beer( g, t, lam[k] )[0] : 1.0 ) * ( byLens[k] = at.eye[k] );
		else if( g ) at.dim( beer( g, t, 0.0 ) );
		if( lambda > 0.0 ) at.dim( colour );
	};
	if( spot ){
		const double sp = fromLight->spotToward( d );
		if( !( sp > 0.0 ) ) return;
		beta = beta * sp;
	}

	ray_t ray;
	ray.set_origin( y );
	ray.set_dir( d );
	// mrt-180: lamp::sampledRatio at the path's first surface x, 0 where that is glass or a mirror;
	//  xI, xPl: |cos| there against its shading normal, the light samples' density at x
	double sX = 0.0, xI = 0.0, xPl = 0.0;
	bool inFog = false;		// mrt-203: its first vertex is a scattering in fog or a volume
	const double one = fromBare ? 0.0 : 1.0;		// mrt-203: the camera's bounce into the lamp (lamp.h pointPdf)
	bool open = false;
	// the weight of a path that r (lamp::ratio) says is shared; r = 0: none
	auto part = [&]( double r ){
		const double w = fromBare ? r > 0.0 ? mrt::lamp::share( r, sX ) : 0.0 : lamp.everywhere ? r / ( 1.0 + sX + r ) : r / ( 1.0 + r );
		if( learn::here ) learn::weight = w;
		return w; };
	// the density of the camera's light sample at p of the lamp this path has come from straight, way back
	auto straightPl = [&]( const gmVector3& p, double way ) -> double {
		const double pl = fromGas ? glowGrids.empty() ? 0.0 : glowPdf( glowGrids, p, -d ) : fromEnv ? pe : fromLight ? fromLight->samplePdf( p, -d, way ) : emitterPdfArea( fromSurf, time ) * way * way / cosL;
		return fogOn && !fromGas ? pl / lampTr( p, -d, fromFar ? inf : way ) : pl;		// mrt-203 (tracePath's lampSampledAt)
	};
	// (LampCheck's kind of this path's light)
	auto checkKind = [&]() -> int { return fromBare ? 3 : fromGas ? open ? 4 : 1 : inFog ? 2 : sX > 0.0 ? 0 : 1; };
	gmVector3 lit( 1, 1, 1 );	// what the media and the lens let by of it to the camera
	// (--lamp-check) light e of weight part( r ), before it
	auto check = [&]( const gmVector3& e, double r ){
		if( lampCheck.on && r > 0.0 && ( !fromBare || sX > 0.0 ) )
			LampCheck::add( lampCheck.lamp[checkKind()], mul( e, lit ) * ( ( one + sX + r ) / r ) ); };
	double F = 1.0;			// mrt-180: the product of lamp::tilt so far; Fx: with this surface's own
	// mrt-212 (surface.h narrowness): the lowest class of the surfaces the path has left. One of a higher class does not collect it
	const bool classes = lamp.everywhere && merges.classes();
	int past = mrt::surf::NOWHERE;
	// ... and it scattered in the fog or a volume, and every surface since lets that collect it (fogTakes): so does the one it comes to, or not
	const bool fogRays = classes && lamp.fogRays;
	bool fogged = false;
	int matt = 0;			// matt vertices the path has bounced off
	// all from the lamp to here are surfaces that the lamp images' points go on by too: so many bounces of theirs (under 0: not so). Where
	//  the camera's side of the path is so as well, by a narrow lobe at the surface it is joined to or merged at, and the picture's cell is
	//  marked, its light is the points', the camera's bounce's and its light samples', and no lamp path brings it
	int pts = !lampImages.bodies ? -1 : fromLight ? ( fromLight->isTraced() ? 0 : -1 ) : fromSurf ? ( lampImages.glow && lampImageGlow( fromSurf ) ? 0 : -1 ) : fromEnv && lampImages.sky ? 0 : -1;
	bool onlyGlass = true;	// (mrt-193, the tags) nothing but glass between the lamp and here
	int most = settings.bounceLimit();		// and may have: tracePath stops at a mirror once they are used up
	// mrt-211: thin-walled sheets passed straight on (path.cc tShell, shellRun, the other way)
	bool first = true;		// nothing but such between the lamp and here
	double since = 0.0;		// through them since the last vertex; panes: how many
	int panes = 0;
	NearPlace near;			// mrt-212
	// mrt-203: the path as lampMedium takes it on in fog and volumes
	LampWalk walk = { fromLight, fromSurf, fromEnv, fromFar, pA, pw, cosL, pe, time, fromGas, open, one, ray, beta, F, sX, inFog, onlyGlass, matt, most, first, since, inside, 0, nullptr, gmVector3(), -1, false, lambda, colour, near, SPEC ? LampLight{ every, lanes, lam, lane, eye } : LampLight(), past, 0.0,
		fromFar ? 0.0 : fromGas ? mrt::lamp::pointPdf( 0.0, -1.0 ) : lamp.freePdf( toD( d ), cosL, fromLight ), y };
	// a light without a size is met by no bounce, only by light samples and the caustics solver, and a `geometry off` light
	//  stops neither: so it stops no path from one either, until the path has scattered (smooth glass, panes and sharp mirrors do not count)
	bool free = fromBare;
	bool flat = false;		// from a lamp by one flat mirror to here (lampChainAt)
	// the second look (merge.h). bare: the lamp shone straight onto its first surface, and that was no glass or sharp mirror
	//  behind: its last matt surface may be an x2, and how far back that is
	bool bare = fromBare || fromFar || fromGas, onX2 = false;
	double behind = 0.0;
	struct SkipReset{ ~SkipReset(){ hairSkip::clear(); } } skipReset;
	if( finds::on ) finds::lampWay = finds::Way();
	int leaves = finds::Way::END;		// (finds.h) the kind of the surface that the path has just left
	// vertex v: the camera's path to it and on to the lamp has v + 1, tracePath's limit maxVertices
	for( int v = 1; v < maxVertices; v++ ){
		const bool was = free;
		free = false;
		bool chained = flat;
		flat = false;
		if( finds::on && leaves ) finds::lampWay.add( leaves );
		leaves = finds::Way::END;
		hit_t hit;
		surface_t* s = checkIntersections( ray, gmEPSILON, inf, hit, time );
		hairSkip::clear();		// (mrt-206: it left a hair)
		// mrt-203: the glasses that a lamp or the gas is in, asked a little way on, for y may lie on a glass's face: at most halfway to the first
		//  face of anything this ray meets, so in the same glasses, however thin they are (1: any length does where it meets nothing)
		if( beerOn && v == 1 && !fromFar ) glassAround( y + ray.get_dir_norm() * std::min( 1.0, 0.5 * ( s ? hit.getT() : inf ) ), time, inside );
		if( mediaOn ){
			walk.v = v;
			walk.free = was;
			const int went = lampMedium( walk, s ? hit.getT() : inf, out );
			if( went == LampWalk::ENDS ) return;
			if( went == LampWalk::SCATTERS ){ pts = -1;  first = false;  since = 0.0;  panes = 0;  fogged = fogRays;  continue; }
		}
		if( !s ) return;
		d = ray.get_dir_norm();
		const double tHit = hit.getT();
		// (from the map: what stands in the way may be farther out than the path's start)
		const double back = fromFar && v == 1 ? inf : tHit;
		double tl;
		bool front;
		if( !tracedLights.empty() && ( back > tHit ? nearestLight( ray.get_p(), -d, gmEPSILON, inf, tl, front )
				: nearestLight( ray.get_origin(), d, gmEPSILON, tHit, tl, front ) ) ) return;
		material* m = s->getMaterial();
		const bool hair = m->isHair() && !strcmp( s->name(), "hair" );
		if( hair ? !( lamp.everywhere && lampHair( s ) ) : whittedShades( m ) ) return;
		const gmVector3 p = ray.get_p();
		// a `geometry off` light stops a bounce (not a shadow ray): tracePath, going the other way
		for( Light* l : lightsInScene )
			if( !was && !( first && l == fromLight ) && l->stops() && l->hitBy( p, -d, tl ) && tl < back && l->emitsToward( p ) ) return;
		gmVector3 n = hit.getNormal();
		n.normalize();
		// mrt-211: a pane: straight on or mirrored, picked as tracePath's glass picks, by the mean of its reflectance. Neither
		//  chance is in a weight: each maker of a path has its own, over which its light is
		gmVector3 Rp, np;		// (np: its normal, with relief)
		double mirrored = 0.0;		// (0: no pane)
		if( lampPane( s ) ){
			np = sheetNormal( s, ray, hit, time );
			Rp = shellReflectance( s, m, p, std::min( 1.0, fabs( dot( d, np ) ) ), time );
			mirrored = mrt::split::pickChance( mean3( Rp ) );
		}
		if( mirrored > 0.0 && !( randDouble() < mirrored ) ){
			if( ++panes > LAMP_PANES ) return;
			pts = -1;		// (no point goes by a pane)
			if( !byPane( Rp, false, 1.0 - mirrored ) ) return;
			beerAll( tHit );
			since += tHit;
			free = was;
			ray.set_origin( p );
			continue;
		}
		// a vertex: how far from the last one, and is it the first?
		double way = since + tHit;
		const bool firstHere = first;
		if( first && fromLight && fromLight->standsIn() ){		// mrt-206: it is a `geometry off` lamp's light
			if( SPEC ? !standInLit( fromLight, p, d, way, v, time, inside.top(), beta, lam, lane, every ) : !standInLit( fromLight, p, d, way, v, time, inside.top(), beta ) ) return;
		}
		chained = chained && lampChainAt( s );
		first = false;  since = 0.0;  panes = 0;
		const NearPlace nearWas = near;		// mrt-212
		near.on = false;
		if( onX2 ) behind += way;
		if( hair ){ onX2 = false;  bare = bare || firstHere; }
		if( walk.owed ) walk.arrive( *this, p );
		if( fromGas && firstHere ) gasLeft( walk, p, d );
		if( firstHere ) walk.teach( p, d );
		if( hair ){		// mrt-206 (gpu/shared/strand.h): the light goes through the fibre: the path stands at both crossings of its line
			struct Crossing { hit_t hit;  gmVector3 p, n;  double cosIn, on; } x[2] = { { hit, p, hairSurface::face( hit ), 0.0, 0.0 }, {} };
			hairSurface* const strand = static_cast<hairSurface*>( s );
			const gmVector3 wi = -d;
			x[0].cosIn = -dot( d, x[0].n );
			const bool straight = firstHere;
			const double least = mrt::strand::least<double>();
			onlyGlass = false;
			pts = -1;
			beerAll( tHit );
			if( straight ) open = true;
			int count = 1;
			if( strand->leaves( hit, p, d, time, x[1].hit ) ){
				Crossing& b = x[1];
				b.on = b.hit.getT();  b.p = p + d * b.on;  b.n = hairSurface::face( b.hit );  b.cosIn = -dot( d, b.n );
				ray_t back;
				back.set_origin( b.p );
				back.set_dir( wi );
				gmVector3 tr( 1, 1, 1 );
				hairSkip::set( s, b.hit.getHitFaceIndex() );
				if( lampReaches( back, b.on, v, time, tr ) ) count = 2;
			}
			// joined to the camera
			if( !straight && matt < most ) for( Crossing* at = x; at < x + count; at++ ) [&](){
				LampCam moved;
				const LampCam& cam = camMotion.camAt( lamp.cam, time, moved );
				gmVector3 q = toG( cam.eye );
				if( cam.lens ){
					const double u = randDouble(), w = randDouble();
					q = toG( mrt::lamp::lensPoint( cam, u, w ) );
				}
				gmVector3 c = q - at->p;
				double dist = c.length(), fx, fy, gain = 1.0;
				if( !( dist > gmEPSILON ) ) return;
				c = c / dist;
				if( !( dot( c, at->n ) > least && fabs( at->cosIn ) > least ) ) return;
				double Pc = cam.lens ? mrt::lamp::lensDensity( cam, toD( q ), toD( at->p ), toD( at->n ) ) : mrt::lamp::pixelDensity( cam, toD( at->p ), toD( at->n ), fx, fy );
				mrt::lamp::joinGain( cam, toD( q ), toD( at->p - q ), Pc, gain );
				if( !( Pc > 0.0 ) ) return;
				LampSeen eyes;
				lampSees( cam, camMotion.glassAt( lamp.lens, time ), at->p, q, c, eyes, dist, time, nullptr, &lamp.glare, SPEC ? lam : nullptr, lane, lanes );
				if( !eyes.n ) return;
				ray_t sr;
				sr.set_origin( at->p );
				sr.set_dir( c );
				gmVector3 tr( 1, 1, 1 );
				hairSkip::set( s, at->hit.getHitFaceIndex() );
				if( !lampReaches( sr, dist, v, time, tr, lam, lanes, seenPane ) ) return;
				if( mediaOn ) gain *= mediaTr( at->p, c, dist );
				beerJoin( inside.top(), dist, eyes );
				const hairbsdf::At seen = strand->at( at->hit, c );
				gmVector3 f = seen.evalCos( wi );
				if constexpr( SPEC ) f = mul( f, seenAs( nullptr ) );		// (the hair's own colour is RGB there too, path.cc)
				const double r = mrt::lamp::ratio( lamp.paths(), pA, pw, cosL, mrt::strand::seen( Pc, at->cosIn, seen.pdf( wi ) ) * F * lampTr( at->p, c, dist ) );
				gmVector3 e = mul( beta, f ) * ( Pc * part( r ) / fabs( at->cosIn ) );
				if( lampCheck.on ) lit = SPEC ? eyes.sum() * gain : mul( eyes.sum(), tr ) * gain;
				check( e, r );
				if( thinShells && !SPEC ) e = mul( e, tr );
				for( int k = 0; k < eyes.n; k++ ){
					const double rgb[3] = { e[0] * eyes.c[k][0] * gain, e[1] * eyes.c[k][1] * gain, e[2] * eyes.c[k][2] * gain };
					landed( out, (size_t)eyes.fx[k] + (size_t)eyes.fy[k] * cam.w, rgb, lamp.unit, finds::Way::H );
				}
			}();
			// and on. (`past` stays: a hair collects no lamp path, nor keeps a wider surface behind it from that, path.cc lt.cls)
			if( ++matt >= most + lamp.spare ) return;
			gmVector3 o, unused;
			const double c1 = randDouble(), u1 = randDouble(), v1 = randDouble(), q = strand->at( hit, wi ).sample( c1, u1, v1, o, unused );
			if( !( q > 0.0 ) ) return;
			Crossing* at = nullptr;
			int faces = 0;
			for( int k = 0; k < count; k++ ) if( dot( x[k].n, o ) > least && fabs( x[k].cosIn ) > least ){ at = x + k;  faces++; }
			if( !faces ) return;
			if( faces == 2 ) at = x + ( randDouble() < 0.5 ? 0 : 1 );
			const hairbsdf::At seen = strand->at( at->hit, o );		// (as the camera's path comes to it)
			const double cosOut = dot( at->n, o ), pdf = seen.pdf( wi );
			if( straight ) sX = mrt::lamp::sampledRatio( straightPl( at->p, way + at->on ), 1.0, mrt::strand::dens( pdf ) );
			F *= mrt::strand::onFactor( pdf, cosOut, at->cosIn, mrt::strand::pick( toLw( seen.along() ), toLw( at->n ), toLw( wi ), toLw( o ) ) * seen.seenFrom( wi ).pdf( o ) );
			const gmVector3 kept = seen.evalCos( wi ), w = kept * ( cosOut * faces / ( fabs( at->cosIn ) * q ) );
			const double live = mrt::strand::lives( max3( kept ), pdf );
			if( !( live > 0.0 ) || randDouble() >= live ) return;
			beta = mul( beta, w ) / live;
			ray.set_origin( at->p );
			ray.set_dir( o );
			hairSkip::set( s, at->hit.getHitFaceIndex() );
			fogged = false;		// (path.cc lt.foggy: no fog collects behind a hair)
			leaves = finds::Way::H;
			continue;
		}
		gmVector3 face;
		if( !lampFace( s, hit, n, face ) ) return;
		const double gi = fabs( dot( d, face ) ), si = fabs( dot( d, n ) );
		if( !( gi > 1e-9 && si > 1e-9 ) ) return;
		double Fx = F * lamp.tilt( si, gi );

		if( mirrored > 0.0 ){		// mrt-211: a pane's mirrored light: a vertex, as the reflection off glass below
			gmVector3 gface;
			const bool blended = glassFace( hit, np, n, gface );
			const double inG = dot( d, gface ), sp = fabs( dot( d, np ) );
			d = d + ( dot( d, np ) < 0.0 ? np : -np ) * ( 2.0 * std::min( 1.0, sp ) );
			d.normalize();
			if( blended && !mrt::lamp::glassWay( true, inG, dot( d, gface ) ) ) return;
			const double so = fabs( dot( d, np ) );
			if( !( so > 1e-9 && sp > 1e-9 ) ) return;
			Fx = F * lamp.tilt( sp, gi );
			if( !byPane( Rp, true, mirrored ) ) return;
			pts = -1;
			beerAll( tHit );
			free = was;
			leaves = finds::Way::M;
			beta = beta * ( fabs( dot( d, face ) ) * sp / ( so * gi ) );
			F = Fx * lamp.tilt( dot( d, face ), so );
			ray.set_origin( p );
			ray.set_dir( d );
			continue;
		}
		// the camera's ray to a point x, dist along c from it, with its pixel's differentials
		auto eyeRay = [&]( const LampCam& cam, const gmVector3& q, const gmVector3& x, const gmVector3& c, double dist, double fx, double fy ) -> ray_t {
			ray_t cr;
			cr.set_origin( cam.lens == mrt::lamp::LENS_TRACED ? x + c * dist : q );
			cr.set_dir( -c );
			cr.set_p( dist );
			mrt::mnee::D3 dx, dy;
			if( cam.lens ) mrt::lamp::lensRays( cam, fx, fy, toD( cr.get_origin() ), toD( -c ), dx, dy );
			else mrt::lamp::pixelRays( cam, fx, fy, dx, dy );
			cr.diff.ox = cr.diff.oy = cr.get_origin();
			cr.diff.dx = toG( dx );
			cr.diff.dy = toG( dy );
			cr.diff.valid = true;
			return cr;
		};
		if( m->isDielectric() && m->getRefractIndex() > 0.0 ){
			if( !lamp.passes( s ) || ( firstHere && !lamp.startsAt( s ) ) ) return;
			leaves = finds::Way::S;
			if( !lampGlass( s ) ) pts = -1;
			free = was && !( m->getBlur() > 0.0 );		// (frosted glass scatters)
			// mrt-207: the way goes by the relief's normal, read at the point itself, as a camera path reads it after a matt
			//  bounce (it has no footprint then). At one point Snell about ng keeps |cos to ng| n^2 dw, however the relief
			//  changes beside it, so the cosines below are all that is owed, as for a blended normal
			gmVector3 ng = n;
			double sg = si;
			if( !reliefFree( m ) ){
				hit_t at = hit;
				surfaceAlbedo( s, ray, at, time );
				ng = at.getNormal();
				ng.normalize();
				sg = fabs( dot( d, ng ) );
				if( !( sg > 1e-9 ) ) return;
				Fx = F * lamp.tilt( sg, gi );
			}
			// mrt-193: the side by the true face, the way by the normal turned to the light (lamp::glassWay, as tracePath)
			gmVector3 gface;
			const bool blended = glassFace( hit, ng, n, gface );
			const bool entering = dot( d, gface ) < 0.0;
			if( !entering ) beerIn( s, tHit );
			else beerAll( tHit );		// (a glass in another)
			// kept for the camera's paths that see this rough glass through clear glass (path.cc frostSeen), as at a surface below
			const double keptF = reliefFree( m ) ? Fx : F;		// (relief: without this surface's own lamp::tilt, whose normal is the look's)
			if( merge::sink && lamp.everywhere && ( !firstHere || fromBare ) && matt <= most && keptF > 0.0 && ( !srcs || eyeLit() ) && lampFrostKept( s, settings.glossCone ) ){
				merge::Hit h;
				for( int c = 0; c < 3; c++ ){ h.p[c] = p[c];  h.wi[c] = (float)-d[c];  h.power[c] = (float)( beta[c] / gi ); }
				if constexpr( SPEC ) for( int k = 0; k < PathLanes::N; k++ ) h.lane[k] = (float)lane[k];
				h.kF = (float)( ( fromBare ? -pA : pA ) * pw * M_PI / ( cosL * keptF ) );
				h.sX = (float)sX;
				h.s = s;
				h.v = (uint16_t)std::min( v, 65535 );
				h.glass = onlyGlass;
				h.more = (uint8_t)std::min( 255, most - matt + 1 );		// (glass costs no bounce)
				h.past = (uint8_t)past;
				h.fogged = fogged;
				h.pts = -1;
				h.chained = false;		// (no light sample here goes by a mirror)
				h.deep = false;  h.back = 0.0f;		// (the second look is for matt surfaces)
				h.outer = dot( d, face ) < 0.0;
				h.coloured = lambda > 0.0;
				h.tell = learn::here ? learn::path : (uint32_t)finds::lampWay.bits;
				h.kind = (uint8_t)( fromBare && !( sX > 0.0 ) ? (int)merge::Hit::NONE : checkKind() );
				h.dye = false;
				merge::sink->push_back( h );
			}
			double at = lambda;		// (nm)
			if constexpr( SPEC ){		// mrt-202: at one of its wavelengths from here on (behind a dye it has more again)
				if( m->isDispersive() ){
					const int one = mrt::lamp::laneEven( lane, every, randDouble() );
					if( one < 0 ) return;
					at = lam[one];
					lampLaneCounts.rainbow.fetch_add( 1, std::memory_order_relaxed );
				}
			}
			else if( m->isDispersive() && !( lambda > 0.0 ) ) at = lambda = disperse( passU >= 0.0 ? 0.0 : randDouble(), colour );
			const double ior = m->getRefractIndexAt( at ), eta = entering ? 1.0 / ior : ior;
			const gmVector3 nn = dot( d, ng ) < 0.0 ? ng : -ng;
			const double inG = dot( d, gface );
			// mrt-207: joined to the camera, where that sees it first and from outside (path.cc frostJoin). A path straight from the lamp too:
			//  mrt-212: the camera's light samples there have their part (frostLit), so sX, as at a matt surface: sampledRatio, by the
			//  one density of all three. It costs no bounce, so none need be left (lamp.spare)
			const bool sampled = firstHere && !fromBare && !fromGas && m->getBlur() > 0.0 && !settings.glossCone;
			if( sampled ) xPl = straightPl( p, way );
			if( lamp.everywhere && lampFrostWide( s, settings.glossCone ) ) [&](){
				LampCam moved;
				const LampCam& cam = camMotion.camAt( lamp.cam, time, moved );
				gmVector3 q = toG( cam.eye );
				if( cam.lens ){
					const double u = randDouble(), w = randDouble();
					q = toG( mrt::lamp::lensPoint( cam, u, w ) );
				}
				gmVector3 c = q - p;
				double dist = c.length(), fx, fy, gain = 1.0;
				if( !( dist > gmEPSILON ) ) return;
				c = c / dist;
				if( !( dot( c, gface ) > 0.0 ) ) return;
				// its pixel, and what the camera's side of the glass shows of itself there
				double Pc = 0.0;
				LampSeen at;
				auto meets = [&]() -> bool {
					Pc = cam.lens ? mrt::lamp::lensDensity( cam, toD( q ), toD( p ), toD( face ) ) : mrt::lamp::pixelDensity( cam, toD( p ), toD( face ), fx, fy );
					mrt::lamp::joinGain( cam, toD( q ), toD( p - q ), Pc, gain );
					if( Pc > 0.0 ) lampSees( cam, camMotion.glassAt( lamp.lens, time ), p, q, c, at, dist, time, nullptr, &lamp.glare, SPEC ? lam : nullptr, lane, lanes );
					return at.n > 0; };
				// the normal it has there: relief, filtered over the pixel, as at a surface below
				const bool carved = !reliefFree( m );
				gmVector3 ns = ng;
				double Fs = Fx;
				if( carved ){
					if( !meets() ) return;
					if( texfilter::enabled ){
						ray_t cr = eyeRay( cam, q, p, c, dist, at.ux, at.uy );
						hit_t seen = hit;
						surfaceAlbedo( s, cr, seen, time );
						ns = seen.getNormal();
						ns.normalize();
						Fs = F * lamp.tilt( dot( d, ns ), gi );
					}
				}
				const GlassFilm film( s, m, p, time, ior, true, SPEC );
				const gmVector3 nc = dot( c, ns ) > 0.0 ? ns : -ns;
				SurfGlass x;
				x.init( toLw( nc ), toLw( c ), ggx::blurAlpha( m->getBlur(), ior ), 1.0 / ior, film.get() );
				const bool facetsOn = material::blurFacets;		// (off: one facet, the lines of before; they go with the switch)
				bool mirrors = dot( nc, d ) < 0.0;
				double pb, chance = 1.0, f1, cosM = 0.0;		// pb: the camera's density that way (off: over its chance)
				gmVector3 carried;		// (a film's has a colour)
				if( facetsOn ){
					carried = fromLw( x.f( toLw( -d ), pb ) );
					f1 = max3( carried );
				}
				else f1 = x.one( toLw( -d ), pb, mirrors, cosM );
				if( !( f1 > 0.0 ) || ( ( blended || carved ) && !mrt::lamp::glassWay( mirrors, -dot( c, gface ), -inG ) ) ) return;
				if( classes && x.narrow( toLw( -d ) ) > past ) return;		// (mrt-212: a wider surface behind this one collects it)
				if( fogged && x.fogTakes( toLw( -d ) ) ) return;		// (... or the fog)
				gmVector3 Rm;
				bool filmed = false;
				if( !facetsOn ){
					chance = x.fresnel( cosM );
					Rm = gmVector3( chance, chance, chance );
					filmed = m->hasThinFilm() && chance < 1.0;
					if( filmed ){
						Rm = filmAt( s, m, p, time, 1.0, gmVector3( ior, ior, ior ), gmVector3( 0, 0, 0 ) ).R( cosM );
						chance = mrt::split::pickChance( mean3( Rm ) );
					}
					if( !mirrors ) chance = 1.0 - chance;
					carried = mirrors ? Rm : gmVector3( 1, 1, 1 ) - Rm;
				}
				if( sampled ) sX = mrt::lamp::sampledRatio( xPl, 1.0, M_PI * pb * chance );
				if( !carved && !meets() ) return;
				ray_t sr;
				sr.set_origin( p );
				sr.set_dir( c );
				gmVector3 tr( 1, 1, 1 );
				if( !lampReaches( sr, dist, v, time, tr, lam, lanes, seenPane ) ) return;
				if( mediaOn ) gain *= mediaTr( p, c, dist );
				GlassList eyeIn = inside;		// mrt-203: this glass may stand in another, with the eye
				eyeIn.leave( s );
				beerJoin( eyeIn.top(), dist, at );
				if constexpr( SPEC ){
					double share[PathLanes::N];
					for( int k = 0; k < lanes; k++ ){
						if( facetsOn ) share[k] = film.get() ? spectral::byBands( carried, lam[k] ) : f1;
						else{
							share[k] = filmed ? spectral::reflectance( Rm, lam[k] )[0] : Rm[0];
							if( !mirrors ) share[k] = 1.0 - share[k];
						}
					}
					carried = seenAs( share );
				}
				const double r = mrt::lamp::ratio( lamp.paths(), pA, pw, cosL, Pc * x.dens( toLw( -d ), pb, chance ) * Fs * lampTr( p, c, dist ) );
				gmVector3 e = mul( beta, carried ) * ( ( facetsOn ? 1.0 : f1 ) * Pc * part( r ) / gi );
				if( lampCheck.on ) lit = SPEC ? at.sum() * gain : mul( at.sum(), tr ) * gain;
				check( e, r );
				if( thinShells && !SPEC ) e = mul( e, tr );
				for( int k = 0; k < at.n; k++ ){
					const double rgb[3] = { e[0] * at.c[k][0] * gain, e[1] * at.c[k][1] * gain, e[2] * at.c[k][2] * gain };
					landed( out, (size_t)at.fx[k] + (size_t)at.fy[k] * cam.w, rgb, lamp.unit, finds::Way::S );
				}
			}();
			// rough: a visible microfacet normal, seen from where the light comes, in the place of nn, as tracePath draws its own
			const double roughA = m->getBlur() > 0.0 ? ggx::blurAlpha( m->getBlur(), ior ) : 0.0;
			if( roughA > 0.0 ){ onX2 = false;  bare = bare || firstHere; }
			gmVector3 nm = nn;
			if( roughA > 0.0 ){
				const double u = randDouble(), w = randDouble();
				nm = ggx::sampleRoughNormal( d, nn, roughA, u, w );
				if( !( dot( d, nm ) < 0.0 ) ) return;
			}
			const double cosI = std::min( 1.0, roughA > 0.0 ? -dot( d, nm ) : sg ), sin2T = eta * eta * std::max( 0.0, 1.0 - cosI * cosI );
			double fresnel = 1.0, cosT = 0.0;
			if( sin2T < 1.0 ){
				cosT = sqrt( 1.0 - sin2T );
				const double rs = ( eta * cosI - cosT ) / ( eta * cosI + cosT ), rp = ( cosI - eta * cosT ) / ( cosI + eta * cosT );
				fresnel = 0.5 * ( rs * rs + rp * rp );
			}
			// a film on it: its reflectance has a colour, the pick goes by the mean, as tracePath's. Nothing is lost in a film, so
			//  it reflects the same share of a path's light run either way (at the angle the path has on that side)
			const bool facetsOn = material::blurFacets;		// (off: one facet, the lines of before; they go with the switch)
			const bool filmed = m->hasThinFilm() && sin2T < 1.0, bands = SPEC && roughA > 0.0 && facetsOn;
			gmVector3 Fc;
			if( filmed ){
				const double n1 = entering ? 1.0 : ior, n3 = entering ? ior : 1.0;
				Fc = filmAt( s, m, p, time, n1, gmVector3( n3, n3, n3 ), gmVector3( 0, 0, 0 ) ).R( cosI );
				if( bands ) Fc = spectral::bandShares( Fc );
				fresnel = mrt::split::pickChance( mean3( Fc ) );
			}
			double through = 1.0;
			bool reflected = randDouble() < fresnel;
			if( filmed && !byPane( Fc, reflected, reflected ? fresnel : 1.0 - fresnel, bands ) ) return;
			const gmVector3 in = d;
			d = reflected ? d + nm * ( 2.0 * cosI ) : d * eta + nm * ( eta * cosI - cosT );
			if( roughA > 0.0 && facetsOn ){		// (what does not leave there goes on to other facets, as tracePath's)
				const GlassFilm film( s, m, p, time, ior, entering, bands );
				SurfGlass x;
				x.init( toLw( nn ), toLw( -in ), roughA, eta, film.get() );
				mrt::lw::V3<double> way = toLw( d ), took;
				int facets;
				if( !x.onward( way, reflected, took, facets ) ) return;
				d = fromLw( way );
				if( film.get() && facets > 1 ){		// (a colour that may pass 1: over its strongest part)
					const gmVector3 c = fromLw( took );
					const double most = max3( c );
					if( !( most > 0.0 ) || !byPane( c / most, true, 1.0 / most, bands ) ) return;
				}
			}
			if( !reflected ){
				through = eta * eta;
				// the path tracer carries radiance through glass without its eta^2; the same here,
				//  or a lamp or a camera inside the glass would be off by it
				beta = beta * ( eta * eta );
			}
			d.normalize();
			if( roughA > 0.0 && !facetsOn ){		// (Fresnel's pick cancels, as in the smooth; the masking does not)
				const double w = ggx::roughWeight( in, d, nn, roughA, !reflected );
				if( !( w > 0.0 ) ) return;
				beta = beta * w;
				through *= ggx::roughWay( d, -in, nn, roughA );
			}
			if( sampled && !facetsOn ){
				SurfGlass x;
				x.init( toLw( dot( d, nn ) > 0.0 ? nn : -nn ), toLw( d ), roughA, reflected ? eta : 1.0 / eta, nullptr );
				double p1, cosM;
				bool mirrors;
				x.one( toLw( -in ), p1, mirrors, cosM );
				sX = mirrors == reflected ? mrt::lamp::sampledRatio( xPl, 1.0, M_PI * p1 * ( reflected ? fresnel : 1.0 - fresnel ) ) : 0.0;
			}
			if( roughA > 0.0 && facetsOn ){		// the camera comes from where the path goes now, and samples the lamp the path came from
				const GlassFilm film( s, m, p, time, ior, entering == reflected, bands );
				SurfGlass x;
				x.init( toLw( reflected ? nn : -nn ), toLw( d ), roughA, reflected ? eta : 1.0 / eta, film.get() );
				through = x.way( toLw( -in ) );
				if( sampled ) sX = mrt::lamp::sampledRatio( xPl, 1.0, M_PI * x.pdf( toLw( -in ) ) );
			}
			if( blended && !mrt::lamp::glassWay( reflected, inG, dot( d, gface ) ) ) return;
			// light's own direction of travel at an interpolated normal (Veach 1997, 5.3.2)
			const double so = fabs( dot( d, ng ) );
			if( !( so > 1e-9 ) ) return;
			beta = beta * ( fabs( dot( d, face ) ) * sg / ( so * gi ) );
			if( beerOn && !reflected ){ if( entering ) inside.enter( s );  else inside.leave( s ); }		// mrt-203
			if( lamp.everywhere ) F = Fx * lamp.tilt( dot( d, face ), so ) * through;
			ray.set_origin( p );
			ray.set_dir( d );
			continue;
		}
		if( firstHere && !lamp.everywhere ) return;
		beerAll( tHit );
		if( SPEC && lampSpectralEnd( m ) ) return;
		// mrt-180: lit by the lamp itself: joined straight to the camera it would be the path the
		//  light samples at the first surface are good at: not shared
		const bool straight = firstHere;
		if( straight ){
			xI = si;
			open = true;
			xPl = straightPl( p, way );
		}
		// mrt-169: a metal or layered surface is joined to the camera with its own f; mrt-202: and the path goes on from it
		// mrt-207: thin cloth (surface.h SHEET), lit and seen from either side: the face says which, no cosine is refused
		const bool sheet = m->isCloth(), layer = !sheet && ( m->isMetal() || m->isLayered() );
		if( layer && m->isLayered() && settings.layersWeighted ) return;		// (`layers weighted`: the path tracer's alone)

		// matt and mirror, as tracePath picks between them
		hit_t seen = hit;
		auto look = [&]( ray_t& from, hit_t& at, gmVector3& albedo ) -> gmVector3 {		// the normal seen from there: relief may tilt it
			albedo = surfaceAlbedo( s, from, at, time );
			if( linear ) albedo = tonemap::srgbDecode( albedo );
			gmVector3 nb = at.getNormal();
			nb.normalize();
			return nb;
		};
		auto differ = []( const gmVector3& a, const gmVector3& b ){ return a[0] != b[0] || a[1] != b[1] || a[2] != b[2]; };
		gmVector3 albedo;
		const gmVector3 nb = look( ray, hit, albedo );
		// mrt-207, relief (bump, normal_map; carved: the material has it, even: none at this point). As tracePath has it:
		//  the sides light comes from and goes to are the smooth normal's and the face's, never the relief's; f has the
		//  shadow terminator (surface.h Side), which is in no density and no chance; what a direction is drawn about, the
		//  highlight's density and lamp::tilt take the relief's normal: at the point itself, as a camera path far along has
		//  it, and where joined to the camera, filtered over its pixel
		const bool carved = !reliefFree( m ), even = !differ( nb, n );
		double rho[MOST];		// (mrt-201)
		const gmVector3 seenRGB = albedo;
		gmVector3 R = !layer && !sheet && m->isReflective() ? m->getReflect() : gmVector3();		// (path.cc: none on a metal, layers or cloth)
		for( int c = 0; c < 3; c++ ) R[c] = std::min( 1.0, std::max( 0.0, R[c] ) );
		// at the lanes: the mirror's rhoR[k], and what it leaves; rho[k]: the body's, x that; kd: their mean, a grey
		double rhoR[MOST], left[MOST];
		// mrt-202, a dye (spectral.h Fluorescence): the body gives back 1 - a( l ) of the light, and the dye gives out light at a wavelength lo
		//  for what the source lanes bring at shorter ones, dyeAt( lo ), x what the mirror leaves there; glow[k]: at the camera's. All over
		//  `beta`, as a lane is
		const spectral::Fluorescence* const fl = srcs ? lampDye( m ) : nullptr;
		double glow[PathLanes::N] = { 0, 0, 0, 0 }, glows = 0.0;
		auto dyeAt = [&]( double lo ) -> double {
			double in = 0.0;
			for( int k = lanes; k < every; k++ ) if( lam[k] > 0.0 && lam[k] < lo ) in += lane[k] * fl->absorb( lam[k] ) * lam[k] * spectral::white( lam[k] );
			return in > 0.0 ? in * fl->yield * fl->e.at( lo ) / ( lo * spectral::white( lo ) ) * DYE_NM : 0.0;
		};
		auto underDye = [&]( double* body ) -> gmVector3 {
			for( int k = 0; k < every; k++ ) body[k] *= 1.0 - fl->absorb( lam[k] );
			const double g = laneMean( body );
			return gmVector3( g, g, g );
		};
		if constexpr( SPEC ){
			for( int k = 0; k < every; k++ ) left[k] = 1.0 - ( rhoR[k] = spectral::reflectance( R, lam[k] )[0] );
			albedo = greys( m, seenRGB, rho, left );
			if( fl ){
				albedo = underDye( rho );
				double sum = 0.0;
				for( int k = 0; k < lanes; k++ ) glows += glow[k] = left[k] * dyeAt( lam[k] );
				for( int k = 0; k < every; k++ ) sum += lane[k];
				glows = sum > 0.0 ? glows / sum : 0.0;		// (over the light that came, as aD is)
				if( glows > 0.0 ) lampLaneCounts.dye.fetch_add( 1, std::memory_order_relaxed );
			}
		}
		const gmVector3 kd = SPEC ? albedo : mul( albedo, gmVector3( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] ) );
		const double aD = mean3( kd ) + glows, aR = mean3( R );
		const double pMirror = aR <= 0.0 ? 0.0 : aD <= 0.0 && !fl ? 1.0 : std::min( 0.95, std::max( 0.05, aR / ( aR + aD ) ) );
		const bool lobed = !layer && m->hasLobes() && !settings.shadingPhong;		// mrt-194 (skin_lamp.h): never matt, its fuzz is no cosine
		const bool matte = !layer && !sheet && !lobed && m->getSpecularStrength() <= 0.0 && !m->hasSubsurface();
		// mrt-169: glossy or waxy, joined to the camera with its whole f (the path tracer's
		//  evalF: the GGX highlight over the coupled diffuse, a random walk's share left out of
		//  the diffuse; the walk's light comes below); a path does not go on from it as
		//  matt. Not the profile's subsurface (path.cc lampGloss)
		const bool gloss = !layer && !sheet && !matte && ( !m->hasSubsurface() || m->subsurfaceWalk() );
		// (Where there is relief: B is its normal, N the one without it, for the terminator)
		const gmVector3 G = dot( d, face ) < 0.0 ? face : -face, N = ( sheet ? dot( n, G ) > 0.0 : dot( d, n ) < 0.0 ) ? n : -n;
		if( dot( N, G ) <= 0.0 ) return;		// lit on one side by the face, on the other by its smooth normal
		const gmVector3 B = dot( N, n ) > 0.0 ? nb : -nb;
		if( !even ) Fx = F * lamp.tilt( sheet ? dot( B, d ) : std::max( 0.0, -dot( B, d ) ), gi );
		// what it does with light is gpu/shared/surface.h's, as the camera has it: seen from along c with the normals Nc, for
		//  the colours col (the walk's exit x, of another place and face, too); or, toLight, what the path itself draws by
		//  (mrt-207: with what roughness_map, specular_map and bump_roughness say, hit.h: here, as a camera path far along reads them;
		//  where the camera sees a point, filtered over its pixel: lookSeen)
		const bool maps = m->getRoughMap() || m->getSpecMap() || m->getSlopeMap();
		auto lookAt = [&]( const hit_t& at ){ return surfLook( m, settings.shadingPhong, at.mapRough, at.mapSpec, at.bumpVar ); };
		const SurfLook about = lookAt( hit );
		const gmVector3 leftRGB( 1.0 - R[0], 1.0 - R[1], 1.0 - R[2] );		// (for the picks; left: the lanes')
		const gmVector3 f0 = !layer ? gmVector3() : linear ? tonemap::srgbDecode( m->getMetal()->f0 ) : m->getMetal()->f0;
		// a thin film over it, as thick as it is at this point: the camera's paths have the same one
		const std::optional<thinfilm::Film> film = layer ? surfFilm( s, m, p, time, f0 ) : std::nullopt;
		const LwFilm lwFilm{ film ? &*film : nullptr };
		auto plainOf = [&]( const SurfLook& k ){ return gloss || layer ? surfPlain( m, k, leftRGB, linear ) : SurfMeans{ 0.0, 0.0, 0.0 }; };
		const SurfMeans plain = plainOf( about );
		const double dShare = 1.0 - ( m->hasSubsurface() ? m->getSubsurfaceStrength() : 0.0 );
		// the normals a camera path has there: with the relief, and without
		struct Normals { gmVector3 n, bare; bool relief; };
		// (mrt-202: in a spectral scene how much the fuzz takes is still its RGB's, one number for all lanes, as in tracePath)
		const auto fuzzRGB = [&]( const gmVector3& c ){ return about.sheen > 0.0 ? skin::fuzzColour( c, m->getLayers()->sheenTint ) : gmVector3(); };
		//  (rgb: the colour, where it is not this point's own: filtered over the camera's pixel)
		auto topOf = [&]( const SurfColours& col, const gmVector3* rgb = nullptr ){ return SPEC ? max3( fuzzRGB( rgb ? *rgb : seenRGB ) ) : surfTop( col.fuzz ); };
		auto seenFrom = [&]( Surf& x, const SurfLook& k, const gmVector3& at, const gmVector3& c, const Normals& Nc, const gmVector3& Gc, const SurfColours& col, const gmVector3* rgb = nullptr ){
			x.init( k, SurfSide{ toLw( at ), toLw( c ), toLw( Nc.n ), toLw( Nc.bare ), toLw( Gc ), Nc.relief, false, false },
				0.0, SurfMeans{ surfMean( col.kd ), surfMean( col.ks ), topOf( col, rgb ) }, col );
			x.weighIn( &k == &about ? plain : plainOf( k ), surfTextured( m ) );
		};
		// x, seen from along c: is the way from there on toward the light by a narrow lobe, as a point goes (lamp_image.cc bodyOn)?
		auto ptsBy = [&]( const Surf& x, const gmVector3& c ) -> bool {
			Surf::Pass to;
			return lampImageBodyOn( s ) && x.passes( toLw( -d ), to ) && !( hit.hasTrueNormal() && dot( d, hit.getTrueNormal() ) * dot( c, hit.getTrueNormal() ) >= 0.0 ); };
		bool ptsSeen = false, ptsTheirs = false;		// (seen so it can be a point's way; it is one: in a marked cell no lamp path's)
		auto toLight = [&]( Surf& x, const SurfMeans& means, const SurfColours& col ){
			x.init( about, SurfSide{ toLw( p ), toLw( -d ), toLw( B ), toLw( N ), toLw( G ), !even, false, true }, 0.0, means, col ); };
		// mrt-202: a metal's or the layers' colours at three of the lanes, a, b and c, as the three channels: they are apart in all that
		//  has no film. (body: its reflectance at the lanes; rgb: its colour, for the fuzz)
		auto atLanes = [&]( const SurfLook& k, int a, int b, int c, const double* body, const gmVector3& rgb, const LwFilm* under ) -> SurfColours {
			const int at[3] = { a, b, c };
			const gmVector3 fuzz = fuzzRGB( rgb );
			gmVector3 kdL, f0L, fuzzL;
			for( int i = 0; i < 3; i++ ){
				kdL[i] = body[at[i]];
				f0L[i] = spectral::reflectance( f0, lam[at[i]] )[0];
				fuzzL[i] = fuzzAt( fuzz, lam[at[i]] )[0];
			}
			SurfColours col = surfColours( m, k, kdL, kdL, leftRGB, f0L, under );
			col.fuzz = toCols( fuzzL );
			return col;
		};
		auto fuzzLanes = [&]( const gmVector3& rgb ) -> std::array<double, MOST> {
			const gmVector3 fuzz = fuzzRGB( rgb );
			std::array<double, MOST> z{};
			for( int k = 0; k < every; k++ ) z[k] = fuzzAt( fuzz, lam[k] )[0];
			return z;
		};
		// ... with a film, whose colour is RGB: at one lane j, a grey one (tracePath's filmK)
		std::optional<thinfilm::Film> filmOne;
		LwFilm lwOne;
		auto atLane = [&]( const SurfLook& k, int j, const double* body, const gmVector3& rgb ) -> SurfColours {
			if( film ){
				filmOne = surfFilm( s, m, p, time, spectral::reflectance( f0, lam[j] ) );
				lwOne.f = filmOne ? &*filmOne : nullptr;
			}
			return atLanes( k, j, j, j, body, rgb, film ? &lwOne : nullptr );
		};
		// ... its f cos toward c as the camera sees the light in the lanes (seenAs)
		auto layerSeen = [&]( const SurfLook& k, const gmVector3& c, const Normals& Nc, const double* body, const gmVector3& rgb ) -> gmVector3 {
			Surf x;
			if( film ){
				double all, here[PathLanes::N];
				for( int k = 0; k < lanes; k++ ) here[k] = lane[k] * byLens[k];		// (of those that this join has)
				const int j = mrt::lamp::laneDrawn( here, lanes, randDouble(), all );
				if( j < 0 ) return gmVector3();
				const SurfColours col = atLane( k, j, body, rgb );
				seenFrom( x, k, p, c, Nc, G, col, &rgb );
				return mul( eye[j], fromCols( x.f( toLw( -d ), col, dShare ) ) ) * ( all / byLens[j] * seenPane[j] * toEye[j] );
			}
			double f[PathLanes::N + 2];
			for( int k0 = 0; k0 < lanes; k0 += 3 ){
				const SurfColours col = atLanes( k, k0, std::min( k0 + 1, lanes - 1 ), std::min( k0 + 2, lanes - 1 ), body, rgb, nullptr );
				seenFrom( x, k, p, c, Nc, G, col, &rgb );
				const Surf::C three = x.f( toLw( -d ), col, dShare );
				for( int i = 0; i < 3; i++ ) f[k0 + i] = three.c[i];
			}
			return seenAs( f );
		};
		// the normals a camera path from along c has there, b with the relief as it sees it. False: it sees no light of this path
		auto normalFrom = [&]( const gmVector3& c, const gmVector3& b, Normals& Nc ) -> bool {
			Nc.n = b;
			Nc.bare = N;
			Nc.relief = differ( b, N );
			if( sheet ){ Nc.bare = b;  Nc.relief = false;  return true; }		// (no terminator)
			return dot( c, G ) > 0.0 && dot( c, N ) > 0.0 && ( !Nc.relief || dot( Nc.n, d ) < -1e-9 );
		};
		// what the terminator leaves there of this path's light: a factor of what it carries, never of a chance or a density
		auto softened = [&]( const Normals& Nc ) -> double {
			return Nc.relief ? mrt::surf::terminator( toLw( Nc.bare ), toLw( Nc.n ), mrt::surf::cosBend( toLw( Nc.bare ), toLw( Nc.n ) ), toLw( -d ) ) : 1.0; };

		// joined to the camera
		// its light toward c there, seen with density Pc; kdS: the albedo as the camera sees it
		//  Nc: the normal seen from there; Fc: F with its tilt by that normal, as the camera's bounce has it (by the point's own the weights miss 1
		//  where the relief is finer than a pixel: mrt-209, measured .6 to .8 % too dark); through (mrt-203): what the fog lets by to the camera, for the weight alone
		int joinedBy = finds::Way::G;		// (finds.h: a rough mirror share's, or the body's as `shared` says)
		//  body, rgb: of a metal or layers at the lanes (layerSeen)
		auto shared = [&]( const SurfLook& k, const gmVector3& c, const Normals& Nc, double Fc, double Pc, const gmVector3& kdS, const double* body, const gmVector3& rgb, double through, gmVector3& e ){
			// (mrt-201: kdS holds the lanes and the eye's curves already, seenAs)
			SurfColours col = surfColours( m, k, kdS, kdS, leftRGB, f0, &lwFilm );
			if constexpr( SPEC ){
				col.ks = toCols( seenAs( left ) * k.ks );		// (the highlight is grey: the lanes, and what the mirror leaves of each)
				if( k.sheen > 0.0 && !layer ) col.fuzz = toCols( seenAs( fuzzLanes( rgb ).data() ) );
			}
			Surf x;
			seenFrom( x, k, p, c, Nc, G, col, &rgb );
			e = gmVector3();
			if( classes && x.narrow( toLw( -d ) ) > past ) return;		// (a wider surface behind this one collects it)
			if( fogged && x.fogTakes( toLw( -d ) ) ) return;		// (... or the fog)
			if( chained && x.narrow( toLw( -d ) ) == 0 ) return;		// (the chain's)
			if( finds::on ) joinedBy = x.narrow( toLw( -d ) ) > 0 ? finds::Way::G : finds::Way::D;
			ptsTheirs = ptsSeen && ptsBy( x, c );
			gmVector3 fc = SPEC && layer ? layerSeen( k, c, Nc, body, rgb ) : fromCols( x.f( toLw( -d ), col, dShare ) );
			if( fl ){		// mrt-202: and the dye's (path.cc evalFl)
				gmVector3 g;
				for( int j = 0; j < lanes; j++ ) g += eye[j] * ( glow[j] * seenPane[j] * toEye[j] );
				fc += g * ( x.dyed( toLw( -d ), dShare ) * x.through( toLw( -d ) ) );
			}
			const double dens = x.dens( toLw( -d ) );
			const double r = mrt::lamp::ratio( lamp.paths(), pA, pw, cosL, Pc * dens * Fc * through );
			e = mul( beta, fc ) * ( Pc * part( r ) / gi );
			check( e, r );
			// mrt-212: the camera's join to the last vertex has its part (mrt-202: none at a dye, path.cc)
			if( !fl && ( matte || merges.nearAll ) && nearWas.on && !inTinted( inside ) && r > 0.0 )
				e = e * nearLeaves( nearWas, p, Pc / fabs( dot( c, face ) ) * through, dens * ( sheet ? fabs( dot( Nc.n, d ) ) : std::max( 0.0, -dot( Nc.n, d ) ) ) / M_PI, one + sX + r );
		};
		// mrt-207: a rough mirror share (surface.h RoughMirror), weighed apart from the body; roughJoins: a wide one, joined to the
		//  camera as the body is (a narrow one the camera passes, path.cc)
		const double roughA = lamp.everywhere && pMirror > 0.0 && lampRough( s, settings.glossCone ) ? ggx::glossAlpha( m->getGloss() ) : 0.0;
		const bool roughJoins = roughA > 0.0 && !mrt::surf::looksPast( roughA );
		//  (under relief: about the normal seen from there, Nc, with what its terminator leaves; Fc: F with its tilt, as in `shared`)
		auto sharedRough = [&]( const gmVector3& c, const Normals& Nc, double Fc, double Pc, double through ) -> gmVector3 {
			SurfMirror x;
			x.init( toLw( carved ? Nc.n : N ), toLw( c ), roughA );
			if( ( classes && x.narrow( toLw( -d ) ) > past ) || ( fogged && x.fogTakes( toLw( -d ) ) ) ) return gmVector3();		// (as the body)
			double pc;
			const double fc = x.f( toLw( -d ), pc ), dens = x.dens( toLw( -d ) );
			const double r = mrt::lamp::ratio( lamp.paths(), pA, pw, cosL, Pc * dens * Fc * through );
			gmVector3 Rs = R;
			if constexpr( SPEC ) Rs = seenAs( rhoR );
			gmVector3 e = mul( beta, Rs ) * ( fc * softened( Nc ) * Pc * part( r ) / gi );
			check( e, r );
			if( !fl && merges.nearAll && nearWas.on && !inTinted( inside ) && r > 0.0 )		// (as the body)
				e = e * nearLeaves( nearWas, p, Pc / fabs( dot( c, face ) ) * through, dens * std::max( 0.0, -dot( carved ? Nc.n : N, d ) ) / M_PI, one + sX + r );
			return e;
		};
		const bool joins = matte || gloss || layer || sheet;
		const bool seenLit = !srcs || eyeLit() || glows > 0.0;
		if( !straight && seenLit && ( joins || roughJoins ) && matt < most ){
			LampCam moved;
			const LampCam& cam = camMotion.camAt( lamp.cam, time, moved );		// mrt-209
			gmVector3 q = toG( cam.eye );		// mrt-171: or a point on the lens
			if( cam.lens ){
				const double u = randDouble(), w = randDouble();
				q = toG( mrt::lamp::lensPoint( cam, u, w ) );
			}
			gmVector3 c = q - p;
			double dist = c.length();
			c = c / dist;
			double fx, fy;
			Normals Nc;
			if( carved ? sheet || dot( c, G ) > 0.0 : normalFrom( c, B, Nc ) ){		// (relief: as filtered over the pixel, below)
				// Pc: the camera's density, for the weight; gain: a pixel's light over it (1 but for a traced lens)
				double Pc = cam.lens ? mrt::lamp::lensDensity( cam, toD( q ), toD( p ), toD( face ) )
					: mrt::lamp::pixelDensity( cam, toD( p ), toD( face ), fx, fy );
				double gain = 1.0;
				mrt::lamp::joinGain( cam, toD( q ), toD( p - q ), Pc, gain );
				LampSeen at;
				// mrt-212: refused by its class (`shared`): known before the lens and the shadow ray, where no map changes the lobe over the pixel
				if( classes && ( past < mrt::surf::NOWHERE || fogged ) && !roughJoins && !maps && !carved ){
					Surf x;
					seenFrom( x, about, p, c, Nc, G, surfColours( m, about, kd, kd, leftRGB, f0, &lwFilm ) );
					if( x.narrow( toLw( -d ) ) > past || ( fogged && x.fogTakes( toLw( -d ) ) ) ) Pc = 0.0;
				}
				double lights[PathLanes::N] = {};		// (the dye's too)
				for( int k = 0; k < lanes; k++ ) lights[k] = lane[k] + glow[k];
				if( Pc > 0.0 ) lampSees( cam, camMotion.glassAt( lamp.lens, time ), p, q, c, at, dist, time, nullptr, &lamp.glare, SPEC ? lam : nullptr, lights, lanes );
				if( at.n > 0 ){
					fx = at.ux;  fy = at.uy;
					ray_t sr;
					sr.set_origin( p );
					sr.set_dir( c );
					// the colour as the camera's path sees it: filtered over its pixel, and so the relief
					gmVector3 kdSeen = kd, rgbSeen = seenRGB;
					double rhoSeen[MOST];
					if constexpr( SPEC ) std::copy( rho, rho + every, rhoSeen );
					gmVector3 nbSeen = nb;
					SurfLook lookSeen = about;
					if( texfilter::enabled ){
						ray_t cr = eyeRay( cam, q, p, c, dist, fx, fy );
						gmVector3 al;
						nbSeen = look( cr, seen, al );
						if( maps ) lookSeen = lookAt( seen );
						if constexpr( SPEC ){
							kdSeen = greys( m, al, rhoSeen, left );
							rgbSeen = al;
							if( fl ) kdSeen = underDye( rhoSeen );
						}
						else kdSeen = mul( al, leftRGB );
					}
					// (a glossy surface with no diffuse: path.cc keeps all its light, aD > 0)
					const bool body = joins && ( matte || layer || mean3( kdSeen ) > 0.0 || ( SPEC && lampAnyBody( m ) ) );
					gmVector3 tr( 1, 1, 1 );		// mrt-211: through panes; at the lanes: seenPane, in seenAs
					if( ( !carved || normalFrom( c, dot( N, n ) > 0.0 ? nbSeen : -nbSeen, Nc ) ) && ( body || roughJoins ) && lampReaches( sr, dist, v, time, tr, lam, lanes, seenPane ) ){
						gmVector3 e, eR;		// (the body's, the rough mirror share's)
						beerJoin( inside.top(), dist, at );		// mrt-203
						if constexpr( SPEC ) kdSeen = seenAs( rhoSeen );
						if( mediaOn ) gain *= mediaTr( p, c, dist );
						if( lampCheck.on ) lit = SPEC ? at.sum() * gain : mul( at.sum(), tr ) * gain;
						// (seen through a pane it is no point's way)
						ptsSeen = pts >= 0 && pts < lampimage::LOBES && v <= lampimage::FAR && !( tr[0] != 1.0 || tr[1] != 1.0 || tr[2] != 1.0 );
						const double Fc = carved ? F * lamp.tilt( dot( Nc.n, d ), gi ) : Fx;
						if( body ) shared( maps ? lookSeen : about, c, Nc, Fc, Pc, kdSeen, rhoSeen, rgbSeen, lampTr( p, c, dist ), e );
						if( roughJoins ) eR = sharedRough( c, Nc, Fc, Pc, lampTr( p, c, dist ) );
						e += eR;
						if( thinShells && !SPEC ) e = mul( e, tr );
						const bool turned = ( cam.turn & mrt::lamp::TURN_GLARE ) != 0;
						for( int k = 0; k < at.n; k++ ){
							// (the cell that a camera path has which brings this: where it lands, but for the glare, lampImageMarked)
							if( ptsTheirs && ( turned ? at.own ? lampImageCell( at.ux, at.uy ) : 0.0 : lampImageCell( at.fx[k], at.fy[k] ) ) > 0.0 ){
								if( !roughJoins ) continue;
								const double rgb[3] = { eR[0] * at.c[k][0] * gain, eR[1] * at.c[k][1] * gain, eR[2] * at.c[k][2] * gain };
								landed( out, (size_t)at.fx[k] + (size_t)at.fy[k] * cam.w, rgb, lamp.unit, finds::Way::G );
								continue;
							}
							const double rgb[3] = { e[0] * at.c[k][0] * gain, e[1] * at.c[k][1] * gain, e[2] * at.c[k][2] * gain };
							landed( out, (size_t)at.fx[k] + (size_t)at.fy[k] * cam.w, rgb, lamp.unit, joinedBy );
						}
					}
				}
			}
		}

		// mrt-212: a place for the camera's first point (near_join.h), one that the lamp itself lights too: any surface from whose body
		//  the path may go on. What a matt one sends is the same every way, and known here; of the others the place keeps what
		//  placeSeen() needs, and near.kF gets the density toward the lamp once the way on is drawn (nearOn)
		if( ( matte ? aD > 0.0 && !chained : merges.nearAll && ( layer || ( aD > 0.0 && ( sheet || ( gloss && lamp.gloss ) ) ) ) )
				&& merges.on && merges.ask > 0.0 && !inTinted( inside ) && Fx > 0.0 && most - matt > 1 ){
			near = NearPlace{ true, p, G, pA * pw * M_PI / ( cosL * Fx ), 0.0, merge::Place::NONE, matte ? mrt::nearjoin::EVEN : mrt::nearjoin::OTHER };
			Normals No;
			if( merge::places && ( !matte || normalFrom( G, B, No ) ) ){
				gmVector3 lit = lambda > 0.0 ? mul( beta, colour ) : beta;		// (the colour: as in the fog, lampMedium)
				if( matte ){
					const gmVector3 whole = SPEC ? gmVector3( 1, 1, 1 ) : kd;		// (its colour is in Place::lane)
					const SurfColours col = surfColours( m, about, whole, whole, leftRGB, f0, &lwFilm );
					Surf x;
					seenFrom( x, about, p, G, No, G, col );
					lit = mul( lit, fromCols( x.f( toLw( -d ), col, dShare ) ) );
				}
				lit = lit / gi;
				merge::Place h = {};
				for( int c = 0; c < 3; c++ ){ h.p[c] = p[c];  h.n[c] = (float)N[c];  h.face[c] = (float)G[c];  h.out[c] = (float)lit[c]; }
				if constexpr( SPEC ) for( int k = 0; k < lanes; k++ ) h.lane[k] = (float)( matte ? lane[k] * rho[k] + glow[k] : lane[k] );		// (and what a dye gives out)
				h.kF = (float)( fromBare ? -near.kF : near.kF );
				h.sX = (float)( straight ? mrt::lamp::sampledRatio( xPl, even ? xI : sheet ? fabs( dot( B, d ) ) : -dot( B, d ), 1.0 ) : sX );
				h.med = merge::Place::NONE;
				h.v = (uint16_t)std::min( v, 65535 );
				h.more = (uint8_t)std::min( 255, most - matt );
				h.lit = straight;
				h.past = (uint8_t)past;
				h.fogged = fogged;
				h.pts = -1;
				if( !matte ){
					h.s = s;
					h.chained = chained;
					h.pts = (int16_t)std::min( pts, 32767 );
					for( int c = 0; c < 3; c++ ){ h.d[c] = (float)d[c];  h.b[c] = (float)B[c];  h.kd[c] = (float)( SPEC ? seenRGB : kd )[c]; }
					h.rough = (float)hit.mapRough;  h.spec = (float)hit.mapSpec;  h.bump = (float)hit.bumpVar;
				}
				merge::places->push_back( h );
				if( !matte && glows > 0.0 ){		// (as its hits, below)
					h.dye = true;
					h.pts = -1;
					for( int k = 0; k < PathLanes::N; k++ ) h.lane[k] = (float)glow[k];
					merge::places->push_back( h );
				}
			}
		}
		// ... and one of a rough mirror share here, whose light goes apart from the body's: mirrorKF is near.kF for the way on by it
		double mirrorKF = 0.0;
		if( merges.nearMirror && roughA > 0.0 && merges.on && merges.ask > 0.0 && !inTinted( inside ) && Fx > 0.0 && most - matt > 1 ){
			mirrorKF = pA * pw * M_PI / ( cosL * Fx );
			if( merge::places ){
				gmVector3 lit = ( lambda > 0.0 ? mul( beta, colour ) : beta ) / gi;
				if constexpr( !SPEC ) lit = mul( lit, R );
				const gmVector3& M = carved ? B : N;
				merge::Place h = {};
				for( int c = 0; c < 3; c++ ){
					h.p[c] = p[c];  h.n[c] = (float)N[c];  h.face[c] = (float)G[c];  h.out[c] = (float)lit[c];  h.d[c] = (float)d[c];  h.b[c] = (float)M[c];
				}
				if constexpr( SPEC ) for( int k = 0; k < lanes; k++ ) h.lane[k] = (float)( lane[k] * rhoR[k] );
				h.kF = (float)( fromBare ? -mirrorKF : mirrorKF );
				// (straight: the samples that the camera's bounce takes for this share, as where the path goes on by it)
				h.sX = (float)( !straight ? sX : settings.glossLightSamples && !fromGas
					? mrt::lamp::sampledRatio( xPl * ( fromLight && fromLight->isArea() ? roughLightSamples( 1 ) : 1 ), carved ? -dot( d, B ) : si, 1.0 ) : 0.0 );
				h.med = merge::Place::NONE;
				h.v = (uint16_t)std::min( v, 65535 );
				h.more = (uint8_t)std::min( 255, most - matt );
				h.lit = straight;
				h.past = (uint8_t)past;
				h.fogged = fogged;
				h.pts = (int16_t)( straight ? -1 : std::min( pts, 32767 ) );
				h.mirror = true;
				h.s = s;
				h.rough = (float)roughA;
				merge::places->push_back( h );
			}
		}
		// ... x: this surface, seen from along o, the way on
		auto nearOn = [&]( const Surf& x, const gmVector3& o ){
			const double dens = near.on ? x.dens( toLw( -d ) ) : 0.0;
			if( !( dens > 0.0 ) ){ near.on = false;  return; }		// (no such join is made)
			near.kF /= dens;
			if( dot( o, G ) < 0.0 ) near.n = -G;
		};

		// mrt-193: kept for the camera's paths that see this point through glass (merge.h): what the
		//  joins to the camera above cannot reach. The same hits the camera is joined to, with what their weight needs.
		//  (Not their `aD > 0`: the camera takes the surface's colour at its own point, not at the hit)
		if( merge::sink && !straight && seenLit && ( joins || roughJoins ) && matt < most && ( carved ? F : Fx ) > 0.0 ){
			merge::Hit h;
			for( int c = 0; c < 3; c++ ){ h.p[c] = p[c];  h.wi[c] = (float)-d[c];  h.power[c] = (float)( beta[c] / gi ); }
			if constexpr( SPEC ) for( int k = 0; k < PathLanes::N; k++ ) h.lane[k] = (float)lane[k];
			h.kF = (float)( ( fromBare ? -pA : pA ) * pw * M_PI / ( cosL * ( carved ? F : Fx ) ) );		// (carved: without this surface's own lamp::tilt, whose normal is the look's: path.cc)
			h.sX = (float)sX;
			h.s = s;
			h.deep = !bare && !( sX > 0.0 );
			h.back = onX2 ? (float)behind : 0.0f;
			h.v = (uint16_t)std::min( v, 65535 );
			h.glass = onlyGlass;
			h.more = (uint8_t)std::min( 255, most - matt );
			h.past = (uint8_t)past;
			h.fogged = fogged;
			h.pts = (int16_t)std::min( pts, 32767 );
			h.chained = chained;
			h.outer = true;
			h.coloured = lambda > 0.0;
			h.tell = learn::here ? learn::path : (uint32_t)finds::lampWay.bits;
			h.kind = (uint8_t)( fromBare && !( sX > 0.0 ) ? (int)merge::Hit::NONE : checkKind() );
			h.dye = false;
			if( !srcs || eyeLit() ) merge::sink->push_back( h );
			if( glows > 0.0 ){		// mrt-202: the dye's light apart: it goes by the body alone, whatever colour that has
				h.dye = true;
				for( int k = 0; k < PathLanes::N; k++ ) h.lane[k] = (float)glow[k];
				merge::sink->push_back( h );
			}
		}

		if constexpr( SPEC ) if( layer || lobed || m->hasSubsurface() ) ( layer ? lampLaneCounts.layer : lampLaneCounts.body ).fetch_add( 1, std::memory_order_relaxed );
		// what goes on from a dye (mrt-202): of each lane's light the body takes rho x inBody, the highlight left x inLobe, the fuzz z x inFuzz; and the
		//  dye gives out its own x ofDye. The camera's lanes get both. A source lane is at one wavelength, so either it stays, or it is drawn
		//  anew with the light the dye gives out there (for another dye): picked by how much they bring. Returned: their mean, for beta. 0: none is left
		auto dyeOn = [&]( double inBody, double inLobe, double inFuzz, const std::array<double, MOST>* z, double ofDye ) -> double {
			double out[MOST], fresh[MOST], to[MOST], was = 0.0, all = 0.0, stays = 0.0, turns = 0.0;
			const double u = randDouble(), pick = randDouble();
			for( int k = 0; k < every; k++ ){
				was += lane[k];
				out[k] = lane[k] * ( rho[k] * inBody + left[k] * inLobe + ( z ? ( *z )[k] * inFuzz : 0.0 ) );
				if( k < lanes ){ out[k] += glow[k] * ofDye;  continue; }
				stays += out[k];
				fresh[k] = srcDraw( optics::heroU( u, k - lanes ), to[k] );
				if( fresh[k] > 0.0 ) fresh[k] *= dyeAt( to[k] ) * ( 1.0 - spectral::reflectance( R, to[k] )[0] ) * ofDye;
				turns += fresh[k];
			}
			if( turns > 0.0 ){
				const bool stay = pick * ( stays + turns ) < stays;
				for( int k = lanes; k < every; k++ ){
					if( stay ) out[k] *= ( stays + turns ) / stays;
					else{ out[k] = fresh[k] * ( ( stays + turns ) / turns );  lam[k] = to[k]; }
				}
			}
			for( int k = 0; k < every; k++ ) all += out[k];
			if( !( was > 0.0 && all > 0.0 ) ) return 0.0;
			const double g = all / was;
			for( int k = 0; k < every; k++ ) lane[k] = out[k] / g;
			return g;
		};

		// on
		onlyGlass = false;
		const int ptsWas = pts;
		const bool x2Was = onX2, bareWas = bare;
		onX2 = false;
		bare = bare || straight;
		pts = -1;
		leaves = layer ? finds::Way::G : finds::Way::D;
		if( layer ){
			// mrt-202: by its own lobes. What a camera path finds the other way, a matt surface, the metal, the lamp, is
			//  the bounce's and the metal's light samples' too, each good where the other is not; where neither is (a
			//  round metal pole beside a small lamp, seen from a wall) the light was in rare bright dots
			if( ++matt >= most + lamp.spare ) return;
			// (mrt-202: a metal's way has no colour in it, so all lanes go by it; through layers and from a film one goes on, as the camera's)
			const int alone = SPEC && ( about.kind == mrt::surf::LAYERS || film ) ? mrt::lamp::laneAlone( lane, every, randDouble() ) : -1;
			if( SPEC && alone < 0 && ( about.kind == mrt::surf::LAYERS || film ) ) return;
			const SurfColours col = !SPEC ? surfColours( m, about, albedo, albedo, leftRGB, f0, &lwFilm )
				: alone >= 0 ? atLane( about, alone, rho, seenRGB ) : atLanes( about, 0, std::min( 1, every - 1 ), std::min( 2, every - 1 ), rho, seenRGB, nullptr );
			Surf from;
			toLight( from, SurfMeans{ aD, 0.0, topOf( col ) }, col );
			Surf::Onward on;
			double drawn[3];		// (what onward() asks for here, for the lanes after the third)
			int asked = 0;
			auto draw = [&](){ const double u = randDouble();  if( asked < 3 ) drawn[asked++] = u;  return u; };
			if( !from.onward( draw, col, on ) ) return;
			const gmVector3 o = fromLw( on.o );
			Normals No;
			if( !normalFrom( o, B, No ) ) return;
			gmVector3 w = fromCols( on.w );
			double top = 1.0;
			if( SPEC && alone < 0 ){
				double wk[MOST + 2];
				for( int i = 0; i < 3; i++ ) wk[i] = w[i];
				for( int k0 = 3; k0 < every; k0 += 3 ){
					const SurfColours more = atLanes( about, k0, std::min( k0 + 1, every - 1 ), std::min( k0 + 2, every - 1 ), rho, seenRGB, nullptr );
					int at = 0;
					auto again = [&](){ return drawn[at++]; };
					Surf same;
					Surf::Onward too;
					toLight( same, SurfMeans{ aD, 0.0, topOf( more ) }, more );
					if( !same.onward( again, more, too ) ) return;
					for( int i = 0; i < 3; i++ ) wk[k0 + i] = too.w.c[i];
				}
				const double all = laneMean( wk );
				if( !( all > 0.0 ) ) return;
				top = laneTop( wk, all );
				const double g = mrt::lamp::lanesTake( lane, wk, every );
				w = gmVector3( g, g, g );
			}
			if( straight || ptsWas >= 0 || near.on ){		// the density of the camera's bounce at x toward the lamp
				Surf x;
				seenFrom( x, about, p, o, No, G, col );
				nearOn( x, o );
				if( ptsWas >= 0 && ptsBy( x, o ) ) pts = ptsWas + 1;
				if( straight ) sX = mrt::lamp::sampledRatio( xPl, even ? xI : -dot( B, d ), x.dens( toLw( -d ) ) );
			}
			const double live = std::min( 1.0, max3( w ) * top );
			if( !( live > 0.0 ) || randDouble() >= live ) return;
			beta = mul( beta, w ) / live;
			if( !even ) beta = beta * softened( No );
			F = Fx;
			if( classes ) past = std::min( past, from.narrow( on.o ) );
			if( fogged ) fogged = from.fogTakes( on.o );
			d = o;
			ray.set_origin( p );
			ray.set_dir( d );
			continue;
		}
		if( randDouble() < pMirror ){
			// (under relief it mirrors about B, read at the point itself; at one point that keeps |cos to B| dw, however the relief changes beside it)
			if( m->getGloss() > 0.0 ? !( roughA > 0.0 ) : !lampReliefMirror( s ) && ( carved || photonFallbackCaster( m, settings.glossCone ) ) ) return;
			leaves = roughA > 0.0 ? finds::Way::G : finds::Way::M;
			const gmVector3& M = carved ? B : N;
			const double sM = carved ? -dot( d, B ) : si;
			if( !( sM > 1e-9 ) ) return;		// (from behind the relief's normal: no camera path goes there)
			const gmVector3 wi = -d;
			double way = 1.0, carries = 1.0, back = 0.0;		// (a rough one's: of F, and of the light; the density of the camera's bounce toward the lamp)
			if( ptsWas >= 0 && lampImagePasses( s ) ) pts = !( roughA > 0.0 ) ? std::max( 1, ptsWas ) : straight ? -1 : ptsWas + 1;		// (straight from a rough one a lamp is no point's find. A sharp one costs no bounce, but a point must have one left there)
			if( roughA > 0.0 ){
				if( ++matt >= most + lamp.spare ) return;		// (a counted bounce, as tracePath's)
				SurfMirror from, x;
				from.init( toLw( M ), toLw( wi ), roughA );
				const double u = randDouble(), w = randDouble();
				mrt::lw::V3<double> o;
				carries = from.sample( u, w, o );
				if( !( carries > 0.0 ) ) return;
				d = fromLw( o );
				x.init( toLw( M ), o, roughA );
				way = x.way( toLw( wi ) );
				if( mirrorKF > 0.0 ) back = x.dens( toLw( wi ) );
				// the lamp straight onto it: the camera's light samples there count too, if it takes any for this share
				//  (path.cc fm: none of the gas)
				if( straight && settings.glossLightSamples && !fromGas )
					sX = mrt::lamp::sampledRatio( xPl * ( fromLight && fromLight->isArea() ? roughLightSamples( 1 ) : 1 ), sM, x.dens( toLw( wi ) ) );
			}
			else{
				if( matt == 0 ) most = settings.bounceLimit() - 1;
				d = d - M * ( 2.0 * dot( d, M ) );
				flat = firstHere && fromLight && !fromLight->far() && flatMirror( s );		// (the chains take no sun)
				onX2 = x2Was;  bare = bareWas;
			}
			d.normalize();
			const double so = roughA > 0.0 ? dot( d, M ) : sM;		// |d.n| is the same after a sharp one
			if( !( so > 1e-9 ) || dot( d, G ) <= 0.0 ) return;
			if( !even ){		// (what the terminator leaves of it, as at any other lobe: `softened`, but d is turned already)
				if( dot( d, N ) <= 0.0 ) return;
				beta = beta * mrt::surf::terminator( toLw( N ), toLw( B ), mrt::surf::cosBend( toLw( N ), toLw( B ) ), toLw( wi ) );
			}
			gmVector3 Rs = R;
			if constexpr( SPEC ){		// (their mean goes to beta, as below)
				const double g = laneMean( rhoR );
				if( !( g > 0.0 ) ) return;
				for( int k = 0; k < every; k++ ) lane[k] *= rhoR[k] / g;
				Rs = gmVector3( g, g, g );
			}
			beta = mul( beta, Rs ) * ( fabs( dot( d, face ) ) * sM / ( gi * so * pMirror ) * carries );
			if( straight ) open = false;
			free = was && !( roughA > 0.0 );		// (a rough one scatters)
			F = Fx * lamp.tilt( dot( d, face ), so ) * way;
			near.on = false;		// mrt-212: a join to the body's place brings no light of its mirror's
			if( back > 0.0 ) near = NearPlace{ true, p, G, mirrorKF / back, 0.0, merge::Place::NONE, mrt::nearjoin::OTHER };
		}
		else{
			if( chained && matte ) return;		// (all that goes on from here is the chain's, by the camera's paths)
			const double wax = gloss && lamp.wax && aD > 0.0 && lampWax( s ) ? m->getSubsurfaceStrength() : 0.0;
			// mrt-176: from a glossy or waxy surface by the highlight's lobe (pS), the diffuse, or
			//  through the wax (pWalk), about as the light divides
			double pWalk = 1.0;
			const SurfColours col = surfColours( m, about, kd, kd, leftRGB, f0 );
			Surf from;
			if( lamp.gloss && gloss ){
				if( !( aD > 0.0 ) && !( SPEC && lampAnyBody( m ) ) ) return;		// (path.cc: shared only with a diffuse)
				toLight( from, SurfMeans{ aD, surfMean( col.ks ), 0.0 }, col );		// (by the texture's colour, not the material's)
				pWalk = wax > 0.0 ? std::min( 0.85, wax * from.wD / ( from.wS + from.wD ) ) : 0.0;
			}
			if( wax > 0.0 && ( !lamp.gloss || randDouble() < pWalk ) ){
				near.on = false;		// (mrt-212: it comes out elsewhere)
				// mrt-173: through the wax, and where the light comes out joined to the camera. The
				//  camera's path has two bounces here (into the wax, and the white matt one at p) and
				//  one vertex more
				if( matt + 1 >= most || v + 1 >= maxVertices ) return;
				SssEnds e;
				gmVector3 x, nx, T;
				if( straight ) sX = mrt::lamp::sampledRatio( xPl, xI, 1.0 );		// (the camera's walk comes out here: matt)
				// (mrt-202: at one lane, as the camera's walk; its reflectance, and what the mirror leaves there)
				gmVector3 inner = albedo, over = leftRGB;
				if constexpr( SPEC ){
					const int j = mrt::lamp::laneAlone( lane, every, randDouble() );
					if( j < 0 ) return;
					const spectral::Curve* refl = m->getReflectance();
					inner = refl ? gmVector3( 1, 1, 1 ) * refl->at( lam[j] ) : spectral::reflectance( seenRGB, lam[j] );
					over = gmVector3( 1, 1, 1 ) * ( fl ? left[j] * ( 1.0 - fl->absorb( lam[j] ) ) : left[j] );
				}
				if( !sssWalk( s, p, G, inner, m->getSubsurfaceRadius(), beta, time, x, nx, T, &e ) ) return;
				// (N: the camera's walk would leave at p with its normal turned inward)
				if( !e.ok || dot( N, e.in ) >= 0.0 ) return;
				if( beerOn ) glassAround( x, time, inside );		// mrt-203: (the wax may stand half in a glass)
				const auto join = [&](){
				LampCam moved;
				const LampCam& cam = camMotion.camAt( lamp.cam, time, moved );		// mrt-209
				gmVector3 q = toG( cam.eye );		// mrt-171: or a point on the lens, as above
				if( cam.lens ){
					const double u1 = randDouble(), u2 = randDouble();
					q = toG( mrt::lamp::lensPoint( cam, u1, u2 ) );
				}
				gmVector3 c = q - x;
				double dist = c.length();
				c = c / dist;
				if( !( dot( c, e.face ) > 0.0 && dot( c, nx ) > 0.0 ) ) return;
				double fx, fy, gain = 1.0;
				double Pc = cam.lens ? mrt::lamp::lensDensity( cam, toD( q ), toD( x ), toD( e.face ) )
					: mrt::lamp::pixelDensity( cam, toD( x ), toD( e.face ), fx, fy );
				mrt::lamp::joinGain( cam, toD( q ), toD( x - q ), Pc, gain );
				if( !( Pc > 0.0 ) ) return;
				LampSeen at;
				lampSees( cam, camMotion.glassAt( lamp.lens, time ), x, q, c, at, dist, time, nullptr, &lamp.glare, SPEC ? lam : nullptr, lane, lanes );
				if( !at.n ) return;
				const double k = m->getSubsurfaceStrength();
				Surf in;		// where the camera's walk goes in
				SurfLook lookIn = about;
				if( maps ){		// (the highlight that dims the walk, by the maps where the camera sees it go in)
					hit_t h = e.hit;
					gmVector3 al;
					ray_t cr = eyeRay( cam, q, x, c, dist, at.ux, at.uy );
					if( !texfilter::enabled ) cr.diff.valid = false;
					look( cr, h, al );
					lookIn = lookAt( h );
				}
				seenFrom( in, maps ? lookIn : about, x, c, Normals{ nx, nx, false }, e.face, surfColours( m, lookIn, albedo, kd, leftRGB, f0 ) );
				const double cosS = dot( e.out, nx ), cosG = dot( e.out, e.face );
				const double seenW = mrt::lamp::walkSeen( Pc, k * ( 1.0 - in.pOwnAll ), cosS, cosG );
				if( !( seenW > 0.0 ) ) return;
				ray_t sr;
				sr.set_origin( x );
				sr.set_dir( c );
				gmVector3 tr( 1, 1, 1 );		// mrt-211: through panes (v + 1: the camera's walk has a vertex more, above)
				if( !lampReaches( sr, dist, v + 1, time, tr, lam, lanes, seenPane ) ) return;
				const double r = mrt::lamp::ratio( lamp.paths(), pA, pw, cosL, seenW * Fx * lampTr( x, c, dist ) );
				// 1 / pi: the matt bounce at p; the highlight dims the walk where the camera's goes in, as in tracePath
				gmVector3 e1 = mul( mul( beta, T ), over )
					* ( si / ( gi * M_PI * ( 1.0 - pMirror ) ) * k * in.under() * cosS / cosG * Pc * part( r ) );
				if( mediaOn ) gain *= mediaTr( x, c, dist );
				beerJoin( inside.top(), dist, at );		// mrt-203
				if constexpr( SPEC ) e1 = mul( e1, seenAs( nullptr ) );
				if( lampCheck.on ) lit = SPEC ? at.sum() * gain : mul( at.sum(), tr ) * gain;
				check( e1 / pWalk, r );
				if( thinShells && !SPEC ) e1 = mul( e1, tr );
				for( int j = 0; j < at.n; j++ ){
					const double rgb[3] = { e1[0] / pWalk * at.c[j][0] * gain, e1[1] / pWalk * at.c[j][1] * gain, e1[2] / pWalk * at.c[j][2] * gain };
					landed( out, (size_t)at.fx[j] + (size_t)at.fy[j] * cam.w, rgb, lamp.unit, finds::Way::W );
				}
				};
				if( !srcs || eyeLit() ) join();
				if( !lamp.gloss ) return;
				// mrt-176: and on from there, evenly about the true face as from a matt surface
				matt += 2;
				v++;
				const double cosS = dot( e.out, nx ), cosG = dot( e.out, e.face );
				if( matt >= most + lamp.spare || !( cosS > 0.0 && cosG > 0.0 ) ) return;
				d = cosineAbout( e.face );
				if( dot( d, nx ) <= 0.0 ) return;
				Surf in;
				SurfLook lookIn = about;
				if( maps ){
					hit_t h = e.hit;
					gmVector3 al;
					ray_t from;
					from.set_origin( x );
					from.set_dir( d );
					from.set_p( 0.0 );
					look( from, h, al );
					lookIn = lookAt( h );
				}
				seenFrom( in, maps ? lookIn : about, x, d, Normals{ nx, nx, false }, e.face, surfColours( m, lookIn, albedo, kd, leftRGB, f0 ) );
				const gmVector3 w = mul( T, over )
					* ( si / ( gi * ( 1.0 - pMirror ) * pWalk ) * wax * in.under() * cosS / cosG );
				const double live = std::min( 1.0, max3( w ) );
				if( !( live > 0.0 ) || randDouble() >= live ) return;
				beta = mul( beta, w ) / live;
				F = Fx * lamp.tilt( cosS, cosG );
				fogged = false;
				leaves = finds::Way::W;
				ray.set_origin( x );
				ray.set_dir( d );
				continue;
			}
			if( lamp.gloss && gloss ){		// mrt-176
				if( ++matt >= most + lamp.spare ) return;
				Surf::Onward on;
				auto draw = [](){ return randDouble(); };
				if( !from.onward( draw, col, on ) ) return;
				const gmVector3 o = fromLw( on.o );
				Normals No;
				if( !normalFrom( o, B, No ) ) return;
				if( chained && from.narrow( on.o ) == 0 ) return;
				if( finds::on && from.narrow( on.o ) > 0 ) leaves = finds::Way::G;
				// (seen from behind the relief's normal: the highlight's lobe is there, but never drawn from this side. tracePath: the same)
				if( No.relief && dot( No.n, o ) <= 0.0 ) return;
				const double pdf = ( 1.0 - pMirror ) * ( 1.0 - pWalk ) * on.q;
				if( !( pdf > 0.0 ) ) return;
				Surf x;
				seenFrom( x, about, p, o, No, G, col );
				if( ptsWas >= 0 && ptsBy( x, o ) ) pts = ptsWas + 1;
				const double dens = x.dens( toLw( -d ) );		// of the camera's bounce at x toward the lamp
				gmVector3 w;
				double top = 1.0;
				if constexpr( SPEC ){		// w for each lane: rho[k] x the diffuse's part + what the mirror leaves x the highlight's
					SurfColours one = col;
					one.kd = toCols( gmVector3( 1, 0, 0 ) );
					one.ks = toCols( gmVector3( 0, about.ks, 0 ) );
					one.fuzz = toCols( gmVector3( 0, 0, 1 ) );
					const Surf::C part = x.plainF( toLw( -d ), one, dShare );
					double wk[MOST];
					for( int k = 0; k < every; k++ ) wk[k] = rho[k] * part.c[0] + left[k] * part.c[1];
					const auto z = fuzzLanes( seenRGB );
					if( about.sheen > 0.0 ) for( int k = 0; k < every; k++ ) wk[k] += z[k] * part.c[2];		// mrt-202: ... + the fuzz's
					const double g = fl ? dyeOn( part.c[0], part.c[1], part.c[2], &z, x.dyed( toLw( -d ), dShare ) ) : laneMean( wk );
					if( !( g > 0.0 ) ) return;
					w = gmVector3( 1, 1, 1 ) * ( g * dot( o, G ) / ( gi * pdf ) );
					// (the lanes only by how they differ from their mean, which stays in beta: their sum never changes, and
					//  neither runs out of a float's range, as a merge::Hit and the card keep them)
					if( !fl ){ top = laneTop( wk, g );  for( int k = 0; k < every; k++ ) lane[k] *= wk[k] / g; }
				}
				else w = fromCols( x.plainF( toLw( -d ), col, dShare ) ) * ( dot( o, G ) / ( gi * pdf ) );
				if( straight ) sX = mrt::lamp::sampledRatio( xPl, even ? xI : -dot( B, d ), dens );
				nearOn( x, o );
				const double live = std::min( 1.0, max3( w ) * top );
				if( !( live > 0.0 ) || randDouble() >= live ) return;
				beta = mul( beta, w ) / live;
				if( !even ) beta = beta * softened( No );
				F = Fx;
				if( classes ) past = std::min( past, from.narrow( on.o ) );
				if( fogged ) fogged = from.fogTakes( on.o );
				d = o;
				ray.set_origin( p );
				ray.set_dir( d );
				continue;
			}
			if( sheet ){
				if( !( aD > 0.0 || fl ) || ++matt >= most + lamp.spare ) return;
				toLight( from, SurfMeans{ aD, 0.0, 0.0 }, col );
				Surf::Onward on;
				auto draw = [](){ return randDouble(); };
				const double dyed = fl ? dyeOn( 1.0, 0.0, 0.0, nullptr, 1.0 ) : 0.0;
				if( fl && !( dyed > 0.0 ) ) return;
				SurfColours own = col;
				if( fl ) own.kd = toCols( gmVector3( dyed, dyed, dyed ) );
				if( !from.onward( draw, own, on ) ) return;
				if( straight ) sX = mrt::lamp::sampledRatio( xPl, fabs( dot( B, d ) ), from.dens( on.o ) );		// (known only now: the side it leaves by)
				if( near.on ){
					Surf x;
					seenFrom( x, about, p, fromLw( on.o ), Normals{ B, B, false }, G, col );
					nearOn( x, fromLw( on.o ) );
				}
				const gmVector3 w = fromCols( on.w );
				const double live = std::min( 1.0, max3( w ) * ( fl ? 1.0 : laneTop( rho, albedo[0] ) ) );
				if( !( live > 0.0 ) || randDouble() >= live ) return;
				if constexpr( SPEC ) if( !fl ) for( int k = 0; k < every; k++ ) lane[k] *= rho[k] / albedo[0];		// (as below)
				beta = mul( beta, w ) / live;
				d = fromLw( on.o );
				F = Fx;
				past = 0;
				fogged = false;
				ray.set_origin( p );
				ray.set_dir( d );
				continue;
			}
			if( !matte || !( aD > 0.0 || fl ) || ++matt >= most + lamp.spare ) return;
			if( straight ) sX = mrt::lamp::sampledRatio( xPl, even ? xI : -dot( B, d ), 1.0 );
			gmVector3 kdOn = kd;
			if( fl ){
				const double g = dyeOn( 1.0, 0.0, 0.0, nullptr, 1.0 );
				kdOn = gmVector3( g, g, g );
			}
			const double brings = max3( kdOn ) * ( fl ? 1.0 : laneTop( rho, albedo[0] ) );
			// mrt-206: the pick between mirror and body is over the chance ( 1 - pMirror ), which the balance weight does not see: the camera's
			//  path has it too. So it belongs into the chance to go on, or each such vertex makes the paths that live brighter by 1 / ( 1 - pMirror )
			const double live = std::min( 1.0, material::mattLives ? brings / ( 1.0 - pMirror ) : brings );
			if( randDouble() >= live ) return;
			const gmVector3 o = cosineAbout( G );
			Normals No;
			if( !normalFrom( o, B, No ) ) return;
			if constexpr( SPEC ) if( !fl ) for( int k = 0; k < every; k++ ) lane[k] *= rho[k] / albedo[0];		// (> 0: aD is; their mean stays in beta)
			beta = mul( beta, kdOn ) * ( ( even ? si : -dot( B, d ) ) / ( gi * live * ( 1.0 - pMirror ) ) );
			if( !even ) beta = beta * softened( No );
			onX2 = merges.second && !bare && !( sX > 0.0 );  behind = 0.0;
			d = o;
			F = Fx;
			past = 0;
			fogged = false;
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
	if( settings.integrator != INTEGRATOR_PATH || !cam.lens ) return;
	if( !settings.lensLamps ){
		cerr << "lens lamps: off (`lens_lamps off`)" << endl;
		return;
	}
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
		if( !lampLensSetup( *lens, cam.ru * cam.rv * cam.filmScale * cam.filmScale, r, lensLamps.cam.gain, lensLamps.cam.dens, lensLamps.cam.least ) ){
			cerr << "lens lamps: off (no light gets through the lens)" << endl;
			return;
		}
		for( const optics::LensSystem& L : camMotion.lenses ){		// mrt-209, as in buildLampPaths
			double rk, g, d;
			if( !lampLensSetup( L, 1.0, rk, g, d, lensLamps.cam.least ) ){ cerr << "lens lamps: off (no light gets through the lens)" << endl;  return; }
			r = std::max( r, rk );
		}
		lensLamps.cam.radius = r / lens->mmPerUnit;
		if( lensLamps.cam.least > cam.least ) sayLampLeast( "lens lamps" );
	}
	double sum = 0.0;
	for( LensLamps::Lamp& l : all ){
		// mrt-209: a moving camera: the mean over these times. It is only the chance of a pick, one number for the
		//  whole shutter on both sides of the weight (lensLampShare and lensLampJoin take the densities at the path's own
		//  time). A lamp that shows only between these times gets no joins at all, and lensLampShare then leaves
		//  its light to the camera's paths at weight 1: a pick's chance of 0 loses no light
		const int times = camMotion.on() ? 17 : 1;
		if( max3( l.Le ) > 0.0 && l.r > 0.0 ) for( int k = 0; k < times; k++ ){
			LampCam moved;
			const double t = times > 1 ? (double)k / ( times - 1 ) : 0.0;
			l.p += mrt::lenslamps::covers( camMotion.camAt( lensLamps.cam, t, moved ), toD( l.c ), l.r, camMotion.on() ? camMotion.at( t ).focus : focus ) / times;
		}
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

double Scene::lensLampShare( int i, const gmVector3& o, const gmVector3& w, const gmVector3& y, const gmVector3& ny, double time ) const {
	namespace ll = mrt::lenslamps;
	mrt::mnee::D3 q;
	if( i < 0 ) return 1.0;
	LampCam moved;
	const LampCam& cam = camMotion.camAt( lensLamps.cam, time, moved );		// mrt-209
	if( !ll::lensPointOf( cam, toD( o ), toD( w ), q ) ) return 1.0;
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
	const double g = ll::dirDensity( cam, -dot( w, toG( cam.W ) ) ) * mrt::lamp::bentShare( cam, q, toD( w ) );
	return 1.0 / ( 1.0 + ll::ratio( lensLamps.perPixel, lensLamps.pixels(), l.p, pw, g ) );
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
	const double time = u[6];
	LampCam moved;
	const LampCam& cam = camMotion.camAt( lensLamps.cam, time, moved );		// mrt-209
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
	const double bent = mrt::lamp::bentShare( cam, toD( q ), toD( w ) ), g = ll::dirDensity( cam, -dot( w, toG( cam.W ) ) ) * bent;
	if( !( g > 0.0 ) ) return;
	LampSeen at;
	double dist = far;
	lampSees( cam, camMotion.glassAt( lensLamps.lens, time ), q + w * far, q, -w, at, dist, time, &u[5] );
	if( !at.n ) return;
	// what the camera's ray along w meets must be this lamp, at this point, by its front
	const gmVector3 o = q + w * ( far - dist );
	ray_t ray;
	ray.set_origin( o );
	ray.set_dir( w );
	hit_t hit;
	const double inf = std::numeric_limits<double>::infinity();
	surface_t* s = checkIntersections( ray, 0.0, inf, hit, time );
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
	const double r = ll::ratio( lensLamps.perPixel, lensLamps.pixels(), l.p, pw, g );
	const double gain = cam.lens == mrt::lamp::LENS_TRACED ? cam.gain / cam.dens : 1.0 / bent;		// (lamp.h joinGain)
	gmVector3 e = l.Le * ( g * gain / ( l.p * pw ) * r / ( 1.0 + r ) );
	if( beerOn ) e = mul( e, beerFromEye( o, met ? tl : tHit, 0.0, time ) );		// mrt-203, as the camera's path (no spectral scene has these joins)
	for( int k = 0; k < at.n; k++ ){
		const double rgb[3] = { e[0] * at.c[k][0], e[1] * at.c[k][1], e[2] * at.c[k][2] };
		out.add( (size_t)at.fx[k] + (size_t)at.fy[k] * cam.w, rgb, lensLamps.unit );
	}
}
