// *****************************************************************************
//    file: gpu/shared/lights.h
// purpose: Light sampling on the GPU: scene.h / metal.cc's Light helpers (pointAt,
//          pdfToward, hitBy, solidAngle, spot, emitsToward), path.cc's emitter
//          sampling by power, and env.cc's environment lookup and importance
//          sampling (pbrt's piecewise-constant 2D distribution), ported to floats.
// *****************************************************************************

#ifndef MRT_GPU_LIGHTS_H
#define MRT_GPU_LIGHTS_H

#include "hd.h"
#include "types.h"

namespace mrt {

//////////// Light (scene.h, metal.cc) ////////////

MRT_HD bool lightIsArea( const GpuLight& L ){ return !L.directional && L.shape != LIGHT_POINT; }

MRT_HD float3 lightVector( const GpuLight& L ){ return L.directional ? L.direction : L.position; }

MRT_HD bool lightEmitsToward( const GpuLight& L, float3 p ){
	if( L.shape == LIGHT_RECT ) return dot( L.normal, p - L.position ) > 0.0f;
	if( L.traced ){
		const float3 w = p - L.position;
		return dot( w, w ) > L.radius * L.radius;
	}
	return true;
}

// a traced light (scene.cc Light::intersect): o + t d (d unit) in (t0, t1), and
//  whether the emitting side faces o
//  (one called copy, MRT_HD_CALL: inlining it at every call changed the megakernel's
//  code for scenes without traced lights, and their images by a level here and there)
MRT_HD_CALL bool lightIntersect( const GpuLight& L, float3 o, float3 d, float t0, float t1, float& t, bool& front ){
	if( !L.traced ) return false;
	if( L.shape == LIGHT_RECT ){
		const float denom = dot( d, L.normal );
		if( fabsf( denom ) < 1e-6f ) return false;		// in the panel's plane (scene.cc)
		t = dot( L.position - o, L.normal ) / denom;
		if( !( t > t0 && t < t1 ) ) return false;
		const float3 q = o + d * t - L.position;
		if( fabsf( dot( q, L.rectU ) ) > 0.5f * L.width || fabsf( dot( q, L.rectV ) ) > 0.5f * L.height )
			return false;
		front = denom < 0.0f;
		return true;
	}
	// sphere: b and c about the centre; the robust discriminant of pbrt-v4
	//  (Sphere::BasicIntersect, after Haines et al., Ray Tracing Gems ch. 7) for floats
	const float3 oc = o - L.position;
	const float b = dot( oc, d ), c = dot( oc, oc ) - L.radius * L.radius;
	const float3 perp = oc - d * b;
	const float disc = L.radius * L.radius - dot( perp, perp );
	if( disc < 0.0f ) return false;
	const float sq = sqrtf( disc );
	const float q = b > 0.0f ? -( b + sq ) : -( b - sq );
	float tn = q, tf = c / q;
	if( q == 0.0f ){ tn = -sq;  tf = sq; }
	if( tn > tf ){ const float x = tn;  tn = tf;  tf = x; }
	if( tn > t0 && tn < t1 ) t = tn;
	else if( tf > t0 && tf < t1 ) t = tf;
	else return false;
	front = c > 0.0f;
	return true;
}

MRT_HD float lightSpot( const GpuLight& L, float3 p ){
	if( !L.spot ) return 1.0f;
	float3 v = p - L.position;
	float len = length( v );
	if( len <= 0.0f ) return 1.0f;
	float c = dot( v, L.spotDir ) / len;
	if( c >= L.spotCosInner ) return 1.0f;
	if( c <= L.spotCosOuter ) return 0.0f;
	float x = ( c - L.spotCosOuter ) / ( L.spotCosInner - L.spotCosOuter );
	return x * x * ( 3.0f - 2.0f * x );
}

// Light::spotToward: the spot's share along direction d (any length) leaving the light.
//  An area spot's light leaving y toward p is spotToward(p - y) (t-f04f26)
MRT_HD float lightSpotToward( const GpuLight& L, float3 d ){ return lightSpot( L, L.position + d ); }

// the point at (u, v) on the light, seen from p (a sphere: the disc facing p)
MRT_HD float3 lightPointAt( const GpuLight& L, float3 p, float u, float v ){
	if( L.shape == LIGHT_RECT )
		return L.position + L.rectU * ( ( u - 0.5f ) * L.width ) + L.rectV * ( ( v - 0.5f ) * L.height );
	float3 w = L.position - p;
	float len = length( w );
	if( len <= 1e-10f ) return L.position;
	w = w / len;
	float3 a, b;
	frameAround( w, a, b );
	if( L.traced ){
		if( len <= L.radius ){		// inside: uniform on the sphere
			const float z = 1.0f - 2.0f * u, rr = sqrtf( fmaxf_( 0.0f, 1.0f - z * z ) ), ph = 2.0f * PI * v;
			return L.position + f3( rr * cosf( ph ), rr * sinf( ph ), z ) * L.radius;
		}
		// the cone of directions to the sphere (pbrt-v4 Sphere::Sample(ctx, u))
		const float sin2Max = L.radius * L.radius / ( len * len ), sinMax = sqrtf( sin2Max );
		const float cosMax = sqrtf( fmaxf_( 0.0f, 1.0f - sin2Max ) );
		float cosT = ( cosMax - 1.0f ) * u + 1.0f, sin2T = 1.0f - cosT * cosT;
		if( sin2Max < 0.00068523f ){ sin2T = sin2Max * u;  cosT = sqrtf( 1.0f - sin2T ); }
		const float cosA = sin2T / sinMax + cosT * sqrtf( fmaxf_( 0.0f, 1.0f - sin2T / sin2Max ) );
		const float sinA = sqrtf( fmaxf_( 0.0f, 1.0f - cosA * cosA ) ), ph = 2.0f * PI * v;
		const float3 nrm = a * ( sinA * cosf( ph ) ) + b * ( sinA * sinf( ph ) ) - w * cosA;
		return L.position + nrm * L.radius;
	}
	float r = L.radius * sqrtf( u ), th = 2.0f * PI * v;
	return L.position + a * ( r * cosf( th ) ) + b * ( r * sinf( th ) );
}

MRT_HD float lightSampleArea( const GpuLight& L ){
	return L.shape == LIGHT_RECT ? L.width * L.height : PI * L.radius * L.radius;
}
MRT_HD float3 lightSampleNormal( const GpuLight& L, float3 p ){
	if( L.shape == LIGHT_RECT ) return L.normal;
	float3 w = L.position - p;
	float len = length( w );
	return len > 1e-10f ? w / len : f3( 0, 1, 0 );
}
MRT_HD float lightPdfToward( const GpuLight& L, float3 p, float3 wi, float dist ){
	if( L.traced && L.shape == LIGHT_SPHERE ){
		const float3 w = L.position - p;
		const float d2 = dot( w, w ), r2 = L.radius * L.radius;
		if( d2 <= r2 ){
			const float c = fabsf( dot( p + wi * dist - L.position, wi ) ) / L.radius;
			if( c <= 1e-9f ) return 0.0f;
			return dist * dist / ( 4.0f * PI * r2 * c );
		}
		const float sin2Max = r2 / d2;
		const float oneMinusCos = sin2Max < 0.00068523f ? 0.5f * sin2Max : 1.0f - sqrtf( fmaxf_( 0.0f, 1.0f - sin2Max ) );
		return 1.0f / ( 2.0f * PI * oneMinusCos );
	}
	float a = lightSampleArea( L ), c = fabsf( dot( lightSampleNormal( L, p ), wi ) );
	if( a <= 1e-12f || c <= 1e-9f ) return 0.0f;
	return dist * dist / ( a * c );
}
// Light::samplePdf (mrt-203): a light sample's density in the lamp paths' weights, of a light without a size too
MRT_HD float lightSamplePdf( const GpuLight& L, float3 p, float3 wi, float dist ){
	return lightIsArea( L ) ? lightPdfToward( L, p, wi, dist ) : L.directional ? 1.0f : dist * dist;
}
// Light::normalAt: at its point y, on the side that sends light
MRT_HD float3 lightNormalAt( const GpuLight& L, float3 y ){ return L.shape == LIGHT_RECT ? L.normal : normalize( y - L.position ); }
// scene.h LightSample (mrt-203): a point of light as the place p sees it. All light samples are made of it, whoever asks: a surface,
//  rough glass, the fog, metal, the camera's glare (programs.cu sampleLamp, sampleGlow, sampleSky)
struct LightSample {
	int    li, on;		// the lamp, or the glowing surface (LaunchParams::emitters) it is on; both under 0: the environment
	float3 wi, y, ny;	// the direction to it (unit), the point, the normal there. The environment's: y = p, ny = wi; a sun's: y = p
	float  dist, reach;	// how far away (INF: the environment, a sun), and how far a shadow ray from p itself goes (one from beside a surface: shadowTo)
	float  pdf;			// its density over directions; of a lamp without a size: lightSamplePdf
	float  pA;			// a glowing surface's: its density over the area
	float  spot, sa;	// a lamp's: the share its cone sends to p; with a size: its colour times sa is its radiance
	float3 E;			// the radiance of a glowing surface or the environment (a lamp's is each wavelength's: lightAt)
};
// Light::seenAt: the point y of a lamp with a size, as p sees it; false: p is on it, or sees it edge-on
MRT_HD bool lightSeenAt( const GpuLight& L, float3 p, float3 y, LightSample& s ){
	s.y = y;
	s.wi = y - p;
	s.dist = length( s.wi );
	if( s.dist <= 1e-10f ) return false;
	s.wi = s.wi / s.dist;
	s.reach = s.dist * ( 1.0f - 1e-4f );
	s.pdf = lightPdfToward( L, p, s.wi, s.dist );
	return s.pdf > 0.0f;
}
MRT_HD bool lightHitBy( const GpuLight& L, float3 p, float3 wi, float& t ){
	if( L.traced ){		// a sphere's outside, both sides of a rectangle (Light::hitBy; t-7c2182)
		bool front;
		return lightIntersect( L, p, wi, 1e-6f, INF, t, front ) && ( front || L.shape == LIGHT_RECT );
	}
	if( !lightIsArea( L ) || lightSampleArea( L ) <= 1e-12f ) return false;
	float3 nrm = lightSampleNormal( L, p );
	float denom = dot( wi, nrm );
	if( fabsf( denom ) < 1e-12f ) return false;
	t = dot( L.position - p, nrm ) / denom;
	if( t <= 1e-6f ) return false;
	float3 q = p + wi * t - L.position;
	if( L.shape == LIGHT_RECT )
		return fabsf( dot( q, L.rectU ) ) <= 0.5f * L.width && fabsf( dot( q, L.rectV ) ) <= 0.5f * L.height;
	return length( q ) <= L.radius;
}
MRT_HD float lightSolidAngle( const GpuLight& L, float3 p ){
	if( L.traced ) return lightSampleArea( L ) / L.refD2;
	float3 w = L.position - p;
	float d2 = dot( w, w );
	if( d2 <= 1e-12f ) return 2.0f * PI;
	float c = fabsf( dot( lightSampleNormal( L, p ), w ) ) / sqrtf( d2 );
	if( L.falloffDist > 0.0f ) d2 = L.falloffDist * L.falloffDist;
	return fminf_( 2.0f * PI, fmaxf_( 1e-6f, lightSampleArea( L ) * c / d2 ) );
}

// mrt-206 (scene.h standsIn): Light::nominalAngle, seenFrom, lampLeaves
MRT_HD float lightNominalAngle( const GpuLight& L ){ return lightSampleArea( L ) / L.refD2; }
MRT_HD float lightSeenFrom( const GpuLight& L, float3 p ){ return lightNominalAngle( L ) / lightSolidAngle( L, p ); }
MRT_HD void lightLeaves( const GpuLight& L, float3 p, float3 wi, float3& y, float3& ny ){
	if( L.shape != LIGHT_SPHERE || !L.stands ) return;
	ny = f3( 0 );
	const float3 o = p - L.position;
	// (the root by what is square to the way, as in lightIntersect's kind of float: a far lamp's c and b^2 are large)
	const float b = dot( o, wi ), r2 = L.radius * L.radius;
	const float3 h = o - wi * b;
	const float disc = r2 - dot( h, h );
	if( !( dot( o, o ) > r2 && b < 0.0f && disc > 0.0f ) ) return;
	const float3 at = h - wi * sqrtf( disc );		// (from the centre)
	y = L.position + at;
	ny = at / L.radius;
}

// Light::fade (path tracing): a point light's, dist away
MRT_HD float lightFade( const GpuLight& L, float dist ){ return L.refD2 / ( dist * dist ); }
// Light::strength: a light without a size, its light over pi C: a point's intensity, a sun's irradiance
MRT_HD float lightStrength( const GpuLight& L ){ return L.directional ? 1.0f : L.refD2; }

// Light::holds: q on the traced shape within tol (a shadow ray's end on its own light)
MRT_HD bool lightHolds( const GpuLight& L, float3 q, float tol ){
	const float3 w = q - L.position;
	if( L.shape == LIGHT_RECT )
		return fabsf( dot( w, L.normal ) ) <= tol && fabsf( dot( w, L.rectU ) ) <= 0.5f * L.width + tol
			&& fabsf( dot( w, L.rectV ) ) <= 0.5f * L.height + tol;
	return fabsf( length( w ) - L.radius ) <= tol;
}

// Light::colorScale: 1 untraced; Le / (pi pdf C) for a traced light
MRT_HD float lightColorScale( const GpuLight& L, float3 p, float3 wi, float dist ){
	if( !L.traced ) return 1.0f;
	const float pl = lightPdfToward( L, p, wi, dist );
	return pl > 0.0f ? 1.0f / ( lightSolidAngle( L, p ) * pl ) : 0.0f;
}

// Light::surfacePoint: uniform on the whole traced shape, its normal and area
MRT_HD float3 lightSurfacePoint( const GpuLight& L, float u, float v, float3& n, float& area ){
	if( L.shape == LIGHT_RECT ){
		n = L.normal;
		area = L.width * L.height;
		return L.position + L.rectU * ( ( u - 0.5f ) * L.width ) + L.rectV * ( ( v - 0.5f ) * L.height );
	}
	const float z = 1.0f - 2.0f * u, rr = sqrtf( fmaxf_( 0.0f, 1.0f - z * z ) ), ph = 2.0f * PI * v;
	n = f3( rr * cosf( ph ), rr * sinf( ph ), z );
	area = 4.0f * PI * L.radius * L.radius;
	return L.position + n * L.radius;
}

// Scene::nearestLight: the first traced light on o + t d in (t0, t1); -1: none
MRT_HD int nearestTracedLight( const LaunchParams& P, float3 o, float3 d, float t0, float t1, float& t, bool& front ){
	int hit = -1;
	for( int i = 0; i < P.numLights; i++ ){
		float tl;
		bool fl;
		if( lightIntersect( P.lights[i], o, d, t0, t1, tl, fl ) ){ t1 = tl;  t = tl;  front = fl;  hit = i; }
	}
	return hit;
}

//////////// emissive surfaces (path.cc sampleEmitter) ////////////

#ifdef MRT_MESH_KEYS
// a moving sphere (centre c, radius r at t = 0) at time, by its keys [s I | T c - s c] (GpuMotion; programs.cu
//  motionAt's blend): c and r become what they are then. Returns r's square at t = 0 over the one then, what
//  a point's density takes (path.cc areaRatio; 0: it has no size then)
MRT_HD float movedSphere( const LaunchParams& P, int mo, float time, float3& c, float& r ){
	if( !( time > 0.0f ) ) return r > 0.0f ? 1.0f : 0.0f;
	const GpuMotion& g = P.motions[mo];
	const int seg = g.nKeys - 1;
	const float s = time * seg;
	int i = (int)s;
	if( i > seg - 1 ) i = seg - 1;
	if( i < 0 ) i = 0;
	const float f = s - i;
	const float* A = P.motionKeys + 12 * ( g.first + i );
	auto at = [&]( int k ){ return f * A[12 + k] + ( 1.0f - f ) * A[k]; };
	const float k = fabsf( at( 0 ) );
	c = f3( at( 0 ) * c.x + at( 3 ), at( 0 ) * c.y + at( 7 ), at( 0 ) * c.z + at( 11 ) );
	r *= k;
	return r > 0.0f && k > 1e-15f ? 1.0f / ( k * k ) : 0.0f;
}
// Scene::emitterPdfArea( s, time ) for a sphere that moves (GpuMaterial::emitPdfA is 0 for it: only what has a
//  time samples it); r0: its radius at t = 0
MRT_HD float movedPdfA( const LaunchParams& P, int mo, float pdfA0, float r0, float time ){
	if( P.numEmitters <= 0 || !( r0 > 0.0f ) ) return 0.0f;
	float3 c = f3( 0 );
	return pdfA0 * movedSphere( P, mo, time, c, r0 );
}
#endif

// a point y (normal ny) on the emitters, chosen by power then uniformly by area;
//  returns its emission, pdfA its density per unit area
//  (picked: which emitter, if wanted). The motion IRs: time, the path's; none given: an emitter that moves is
//  not for the caller, and pdfA is 0 (Scene::NO_TIME)
MRT_HD float3 sampleEmitter( const LaunchParams& P, float u0, float u1, float u2,
		float3& y, float3& ny, float& pdfA, int* picked = nullptr
#ifdef MRT_MESH_KEYS
		, float time = -1.0f
#endif
		){
	const float target = u0 * P.emitterPower;
	int lo = 0, hi = P.numEmitters;		// first cdf >= target (std::lower_bound)
	while( lo < hi ){
		int mid = ( lo + hi ) >> 1;
		if( P.emitterCdf[mid] < target ) lo = mid + 1; else hi = mid;
	}
	int i = lo < P.numEmitters ? lo : P.numEmitters - 1;
	if( picked ) *picked = i;
	const GpuEmitter& e = P.emitters[i];
	if( e.sphere ){
		float z = 1.0f - 2.0f * u1, r = sqrtf( fmaxf_( 0.0f, 1.0f - z * z ) ), phi = 2.0f * PI * u2;
		ny = f3( r * cosf( phi ), r * sinf( phi ), z );
#ifdef MRT_MESH_KEYS
		if( e.b.y > 0.0f ){
			float3 c = e.a;
			float r = e.b.x;
			const float k = time < 0.0f ? 0.0f : movedSphere( P, (int)e.b.y - 1, time, c, r );
			y = c + ny * r;
			pdfA = e.pdfA * k;
			if( time < 0.0f || k > 0.0f ) return e.emission;
			pdfA = 1.0f;		// no size at that time: no light from it, and a density to divide by
			return f3( 0 );
		}
#endif
		y = e.a + ny * e.b.x;
	}
	else{
		float su = sqrtf( u1 );
		y = e.a * ( 1.0f - su ) + e.b * ( su * ( 1.0f - u2 ) ) + e.c * ( su * u2 );
		ny = normalize( cross( e.b - e.a, e.c - e.a ) );
	}
	pdfA = e.pdfA;
	return e.emission;
}

//////////// the environment (env.cc) ////////////

MRT_HD float3 envTexel( const GpuEnv& E, int x, int y ){
	const float* c = &E.rgb[3 * ( (size_t)y * E.w + x )];
	return f3( c[0], c[1], c[2] );
}
MRT_HD void envToUV( const GpuEnv& E, float3 dir, float& u, float& v ){
	const float x = E.cosR * dir.x - E.sinR * dir.z;
	const float z = E.sinR * dir.x + E.cosR * dir.z;
	u = 0.5f + atan2f( z, x ) / ( 2.0f * PI );
	v = acosf( clampf( dir.y, -1.0f, 1.0f ) ) / PI;
}
MRT_HD float3 envLe( const GpuEnv& E, float3 dir ){
	if( E.w == 0 ) return f3( 0 );
	float u, v;
	envToUV( E, dir, u, v );
	const float fx = u * E.w - 0.5f, fy = v * E.h - 0.5f;
	const int x0 = (int)floorf( fx ), y0 = (int)floorf( fy );
	const float tx = fx - x0, ty = fy - y0;
	const int xa = ( ( x0 % E.w ) + E.w ) % E.w, xb = ( xa + 1 ) % E.w;
	const int ya = y0 < 0 ? 0 : y0 > E.h - 1 ? E.h - 1 : y0;
	const int yb = y0 + 1 < 0 ? 0 : y0 + 1 > E.h - 1 ? E.h - 1 : y0 + 1;
	float3 c = ( envTexel( E, xa, ya ) * ( 1.0f - tx ) + envTexel( E, xb, ya ) * tx ) * ( 1.0f - ty )
		+ ( envTexel( E, xa, yb ) * ( 1.0f - tx ) + envTexel( E, xb, yb ) * tx ) * ty;
	return c * E.intensity;
}
// pbrt-v4 PiecewiseConstant1D::Sample over n cells (cdf has n + 1 entries)
MRT_HD float envSampleCdf( const float* cdf, int n, float u, int& cell ){
	int lo = 0, hi = n + 1;		// first entry > u (std::upper_bound), minus one
	while( lo < hi ){
		int mid = ( lo + hi ) >> 1;
		if( cdf[mid] <= u ) lo = mid + 1; else hi = mid;
	}
	int o = lo - 1;
	o = o < 0 ? 0 : o > n - 1 ? n - 1 : o;
	float du = u - cdf[o], span = cdf[o + 1] - cdf[o];
	if( span > 0.0f ) du /= span;
	du = clampf( du, 0.0f, 1.0f - 1e-6f );
	cell = o;
	return ( o + du ) / n;
}
MRT_HD float3 envSample( const GpuEnv& E, float u0, float u1, float3& wi, float& pdf ){
	pdf = 0.0f;
	if( E.w == 0 ) return f3( 0 );
	int row, col;
	const float v = envSampleCdf( E.margCdf, E.h, u1, row );
	const float u = envSampleCdf( &E.condCdf[(size_t)row * ( E.w + 1 )], E.w, u0, col );
	const float theta = v * PI, phi = ( u - 0.5f ) * 2.0f * PI;
	const float sinT = sinf( theta );
	if( sinT <= 0.0f ) return f3( 0 );
	pdf = ( E.func[(size_t)row * E.w + col] / E.funcInt ) / ( 2.0f * PI * PI * sinT );
	if( !( pdf > 0.0f ) ){ pdf = 0.0f;  return f3( 0 ); }
	const float x = sinT * cosf( phi ), z = sinT * sinf( phi );
	wi = f3( E.cosR * x + E.sinR * z, cosf( theta ), -E.sinR * x + E.cosR * z );
	return envLe( E, wi );
}
MRT_HD float envPdf( const GpuEnv& E, float3 dir ){
	if( E.w == 0 ) return 0.0f;
	const float sinT = sqrtf( fmaxf_( 0.0f, 1.0f - dir.y * dir.y ) );
	if( sinT <= 0.0f ) return 0.0f;
	float u, v;
	envToUV( E, dir, u, v );
	int x = (int)( u * E.w ), y = (int)( v * E.h );
	x = x < 0 ? 0 : x > E.w - 1 ? E.w - 1 : x;
	y = y < 0 ? 0 : y > E.h - 1 ? E.h - 1 : y;
	return ( E.func[(size_t)y * E.w + x] / E.funcInt ) / ( 2.0f * PI * PI * sinT );
}

} // namespace mrt

#endif
