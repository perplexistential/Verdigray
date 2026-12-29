// *****************************************************************************
//    file: metal.cc
// purpose: Shading for `metal` materials: the GGX microfacet BRDF of
//          microfacet.h, lit by the scene's lights and reflecting the scene
//          through importance-sampled (VNDF) rays. Only metal materials come
//          here (Scene::calcPointColor), so every other scene renders as before.
//
// Light units. mray's lights have no falloff: a light of colour C gives a
// white Lambertian surface C cos(theta), i.e. pi * (1/pi) * C cos. A metal is
// lit the same way: pi * f * C * cos. An area light is the average of that
// over its surface, which is radiance Le = pi C / Omega(p) spread over the
// solid angle Omega(p) it covers. Light samples (stratified, as for shadows)
// and VNDF rays that hit the light are combined with multiple importance
// sampling, balance heuristic (Veach 1997; pbrt-v4 section 13.4), so a
// near-mirror still shows the light's shape instead of sparse fireflies.
// *****************************************************************************

#include "scene.h"
#include "functions.h"
#include "microfacet.h"
#include <cmath>
#include <limits>

static inline gmVector3 mul( const gmVector3& a, const gmVector3& b ){
	return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] );
}

static const int METAL_MAX_DEPTH = 5;	// metal-to-metal bounces

///////////// Light: what the metal BRDF needs to know about an area light /////

// area of the shape samplePoint() draws from (a sphere light is its disc)
double Light::sampleArea( void ){
	return shape == RECT ? width * height : M_PI * radius * radius;
}

// facing direction of that shape, seen from p
gmVector3 Light::sampleNormal( const gmVector3& p ){
	if( shape == RECT )
		return normal;
	gmVector3 w = position - p;
	double len = w.length();
	return len > gmEPSILON ? w / len : gmVector3( 0, 1, 0 );
}

// solid-angle density of a direction wi from p to a uniform point on the
// light 'dist' away (both faces emit, as the shadow code assumes). A traced
// sphere: pointAt's cone (pbrt-v4 Sphere::PDF), or from inside, uniform area
double Light::pdfToward( const gmVector3& p, const gmVector3& wi, double dist ){
	if( traced && shape == SPHERE ){
		gmVector3 w = position - p;
		double d2 = dot( w, w ), r2 = radius * radius;
		if( d2 <= r2 ){
			gmVector3 n = p + wi * dist - position;
			double c = fabs( dot( n, wi ) ) / radius;
			if( c <= 1e-9 ) return 0.0;
			return dist * dist / ( 4.0 * M_PI * r2 * c );
		}
		double sin2Max = r2 / d2;
		double oneMinusCos = sin2Max < 0.00068523 ? 0.5 * sin2Max
			: 1.0 - sqrt( std::max( 0.0, 1.0 - sin2Max ) );
		return 1.0 / ( 2.0 * M_PI * oneMinusCos );
	}
	double a = sampleArea(), c = fabs( dot( sampleNormal( p ), wi ) );
	if( a <= 1e-12 || c <= 1e-9 ) return 0.0;
	return dist * dist / ( a * c );
}

gmVector3 Light::normalAt( const gmVector3& p, const gmVector3& y ){
	const gmVector3 n = isRect() ? sampleNormal( p ) : y - position;
	const double len = n.length();
	return len > 0.0 ? n / len : n;
}

bool Light::seenAt( const gmVector3& p, const gmVector3& y, LightSample& s ){
	s.l = this;
	s.y = y;
	s.wi = y - p;
	s.dist = s.wi.length();
	if( s.dist <= gmEPSILON ) return false;
	s.wi = s.wi / s.dist;
	s.reach = s.dist - gmEPSILON;
	s.pdf = pdfToward( p, s.wi, s.dist );
	return s.pdf > 0.0;
}

// does the ray p + t wi (wi unit) hit the light's shape? t > 0 on a hit
bool Light::hitBy( const gmVector3& p, const gmVector3& wi, double& t ){
	// traced (only Whitted metal asks; path.cc skips them): a sphere's outside, and both
	//  sides of a rectangle, which Whitted lights and shows from both sides (castRay, the
	//  NEE above). The back left to castRay was counted twice: there at weight 1 as well
	//  as by the MIS-weighted NEE (t-7c2182)
	if( traced ){
		bool front;
		return intersect( p, wi, gmEPSILON, std::numeric_limits<double>::infinity(), t, front )
			&& ( front || shape == RECT );
	}
	if( !isArea() || sampleArea() <= 1e-12 ) return false;
	gmVector3 nrm = sampleNormal( p );
	double denom = dot( wi, nrm );
	if( fabs( denom ) < 1e-12 ) return false;
	t = dot( position - p, nrm ) / denom;
	if( t <= gmEPSILON ) return false;
	gmVector3 q = p + wi * t - position;
	if( shape == RECT )
		return fabs( dot( q, rectU ) ) <= 0.5 * width && fabs( dot( q, rectV ) ) <= 0.5 * height;
	return q.length() <= radius;
}

// solid angle the light covers from p (its centre's projected area / d^2); the
//  light's radiance is getColor() pi / solidAngle(p): the same light from any distance
//  A traced light (mrt-86): the fixed A / Dref^2, so Le = pi C Dref^2 / A everywhere
double Light::solidAngle( const gmVector3& p ){
	if( traced ) return sampleArea() / refD2;
	gmVector3 w = position - p;
	double d2 = dot( w, w );
	if( d2 <= 1e-12 ) return 2.0 * M_PI;
	double c = fabs( dot( sampleNormal( p ), w ) ) / sqrt( d2 );
	// `falloff D`: the solid angle it would cover from D away, so its radiance is
	//  fixed and the light it gives falls off as 1 / d^2 (a fire's glow on the ground)
	if( falloffDist > 0.0 ) d2 = falloffDist * falloffDist;
	return std::min( 2.0 * M_PI, std::max( 1e-6, sampleArea() * c / d2 ) );
}

void Light::lampLeaves( const gmVector3& p, const gmVector3& wi, gmVector3& y, gmVector3& ny ){
	if( shape != SPHERE || !standsIn() ) return;
	ny = gmVector3();
	const gmVector3 o = p - position;
	const double b = dot( o, wi ), c = dot( o, o ) - radius * radius, disc = b * b - c;
	if( !( c > 0.0 && b < 0.0 && disc > 0.0 ) ) return;
	const double t = -b - sqrt( disc );
	y = p + wi * t;
	ny = ( o + wi * t ) / radius;
}

///////////// Scene::calcMetalColor /////////////////////////////////////////

gmVector3 Scene::calcMetalColor(surface_t* surface, material* surfaceMat,
		ray_t& ray, hit_t& hit, int recDepth, double time){

	metal_params* m = surfaceMat->getMetal();
	const gmVector3 f0 = m->f0;
	const double ax = m->ax, ay = m->ay;
	const double inf = std::numeric_limits<double>::infinity();

	gmVector3 p = ray.get_p();
	gmVector3 wo = -ray.get_dir_norm();
	gmVector3 n = hit.getNormal();
	n.normalize();
	if( dot( n, wo ) < 0.0 )
		n = -n;			// the side we see (a disc seen from below)

	// shading frame: t is the brushing direction (roughness_u)
	gmVector3 t = metalTangent( *m, p, n );
	gmVector3 b = cross( n, t );

	auto toLocal = [&]( const gmVector3& v ){
		return gmVector3( dot( v, t ), dot( v, b ), dot( v, n ) ); };
	auto toWorld = [&]( const gmVector3& v ){
		return t * v[0] + b * v[1] + n * v[2]; };

	gmVector3 woL = toLocal( wo );
	if( woL[2] < 1e-4 ){ woL[2] = 1e-4; woL.normalize(); }

	// reflection rays here: many at the first hit, fewer in reflections
	int nB = recDepth >= METAL_MAX_DEPTH ? 0
	       : recDepth == 0 ? m->samples
	       : recDepth == 1 ? std::max( 1, m->samples / 4 ) : 1;

	// ambient, as the Phong materials have it
	gmVector3 color = mul( surfaceMat->getAmbient(), f0 );

	ray_t shadowRay;
	shadowRay.set_origin( p );

	//////// direct light ////////
	for( list<Light*>::iterator it = lightsInScene.begin(); it != lightsInScene.end(); it++ ){
		Light* light = *it;
		gmVector3 C = light->getColor();

		if( !light->isArea() ){
			gmVector3 wi = light->getIdentity() == DIR_LIGHT
				? light->getVector() : light->getVector() - p;
			if( wi.length() <= gmEPSILON ) continue;
			wi.normalize();
			gmVector3 fc = ggx::evalCos( f0, woL, toLocal( wi ), ax, ay );
			if( fc[0] + fc[1] + fc[2] <= 0.0 ) continue;
			shadowRay.set_dir( wi );
			if( occluded( shadowRay, gmEPSILON, inf, time ) ) continue;
			color += mul( fc, C ) * M_PI;
			continue;
		}

		// area light: stratified points on it, MIS-weighted against VNDF rays
		int nL = light->gridN() * light->gridN();
		gmVector3 Le = C * ( M_PI / light->solidAngle( p ) );
		gmVector3 sum;
		for( int k = 0; k < nL; k++ ){
			LightSample s;
			if( !light->seenAt( p, light->samplePoint( p, k ), s ) ) continue;
			gmVector3 wiL = toLocal( s.wi );
			gmVector3 fc = ggx::evalCos( f0, woL, wiL, ax, ay );
			if( fc[0] + fc[1] + fc[2] <= 0.0 ) continue;
			shadowRay.set_dir( s.wi );
			if( occluded( shadowRay, gmEPSILON, s.reach, time ) ) continue;
			double w = nB > 0 ? mrt::lamp::share( nL * s.pdf, nB * ggx::pdfVNDF( woL, wiL, ax, ay ) ) : 1.0;
			sum += mul( fc, Le ) * ( w / s.pdf );
		}
		color += sum / (double)nL;
	}

	//////// reflection: VNDF-sampled rays ////////
	gmVector3 refl;
	for( int j = 0; j < nB; j++ ){
		double u1 = ( j + randDouble() ) / nB, u2 = randDouble();
		gmVector3 wm = ggx::sampleVNDF( woL, ax, ay, u1, u2 );
		gmVector3 wiL = wm * ( 2.0 * dot( woL, wm ) ) - woL;
		if( wiL[2] <= 0.0 ) continue;		// scattered below the surface: lost
		gmVector3 weight = ggx::schlick( f0, dot( woL, wm ) )
			* ( ggx::G2( woL, wiL, ax, ay ) / ggx::G1( woL, ax, ay ) );
		gmVector3 wi = toWorld( wiL );
		wi.normalize();

		// the nearest area light on the ray, if nothing is in front of it
		Light* hitLight = NULL;
		double tLight = inf;
		for( list<Light*>::iterator it = lightsInScene.begin(); it != lightsInScene.end(); it++ ){
			double tl;
			if( !(*it)->isTraced() ) continue;		// (below)
			if( (*it)->hitBy( p, wi, tl ) && tl < tLight ){ tLight = tl; hitLight = *it; }
		}
		shadowRay.set_dir( wi );
		auto lit = [&]( Light* l, double t ){
			int nL = l->gridN() * l->gridN();
			double pl = l->pdfToward( p, wi, t ),
			       pb = ggx::pdfVNDF( woL, wiL, ax, ay );
			double w = mrt::lamp::share( nB * pb, nL * pl );
			gmVector3 Le = l->getColor() * ( M_PI / l->solidAngle( p ) );
			refl += mul( weight, Le ) * w;
		};
		// mrt-206: it takes the light of each `geometry off` lamp on its way and goes on, as in tracePath
		for( Light* l : lightsInScene ){
			double t;
			if( !l->isTraced() && l->hitBy( p, wi, t ) && t < tLight && !occluded( shadowRay, gmEPSILON, t - gmEPSILON, time ) ) lit( l, t );
		}
		if( hitLight && !occluded( shadowRay, gmEPSILON, tLight - gmEPSILON, time ) ){
			lit( hitLight, tLight );
			continue;
		}

		ray_t next;
		next.set_origin( p );
		next.set_dir( wi );
		refl += mul( weight, castRay( next, gmEPSILON, inf, time, recDepth + 1 ) );
	}
	if( nB > 0 )
		color += refl / (double)nB;

	return color;
}
