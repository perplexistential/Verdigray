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
	return L.shape != LIGHT_RECT || dot( L.normal, p - L.position ) > 0.0f;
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
	float a = lightSampleArea( L ), c = fabsf( dot( lightSampleNormal( L, p ), wi ) );
	if( a <= 1e-12f || c <= 1e-9f ) return 0.0f;
	return dist * dist / ( a * c );
}
MRT_HD bool lightHitBy( const GpuLight& L, float3 p, float3 wi, float& t ){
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
	float3 w = L.position - p;
	float d2 = dot( w, w );
	if( d2 <= 1e-12f ) return 2.0f * PI;
	float c = fabsf( dot( lightSampleNormal( L, p ), w ) ) / sqrtf( d2 );
	if( L.falloffDist > 0.0f ) d2 = L.falloffDist * L.falloffDist;
	return fminf_( 2.0f * PI, fmaxf_( 1e-6f, lightSampleArea( L ) * c / d2 ) );
}

//////////// emissive surfaces (path.cc sampleEmitter) ////////////

// a point y (normal ny) on the emitters, chosen by power then uniformly by area;
//  returns its emission, pdfA its density per unit area
//  (picked: which emitter, if wanted)
MRT_HD float3 sampleEmitter( const LaunchParams& P, float u0, float u1, float u2,
		float3& y, float3& ny, float& pdfA, int* picked = nullptr ){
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
		y = e.a + ny * e.b.x;
	}
	else{
		float su = sqrtf( u1 );
		y = e.a * ( 1.0f - su ) + e.b * ( su * ( 1.0f - u2 ) ) + e.c * ( su * u2 );
		ny = normalize( cross( e.b - e.a, e.c - e.a ) );
	}
	pdfA = mean3( e.emission ) / P.emitterPower;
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
