// *****************************************************************************
//    file: gpu/shared/volume_gpu.h
// purpose: The fog and begin_volume media on the GPU (feature group C): volume.cc's
//          bounds and density field (Perlin fBm, flame sheets, teardrops, the fire's
//          temperature and blackbody glow), path.cc's Henyey-Greenstein phase
//          function, the fog's box, and the two trackers: delta tracking for where a
//          ray first scatters, ratio tracking for how much light gets through
//          (Scene::volumesTr). Same formulas as the CPU, in floats; the trackers
//          draw from the sample's own random stream, as the CPU's randDouble().
// *****************************************************************************

#ifndef MRT_GPU_VOLUME_H
#define MRT_GPU_VOLUME_H

#include "hd.h"
#include "types.h"
#include "sampling.h"		// Rng
#include "spectral_gpu.h"	// a glow by wavelength
#include "texture.h"		// perlin::noise (procedural_texture.cc's)

namespace mrt {

//////////// path.cc: Henyey-Greenstein ////////////

// cosT = d . wi (the direction light travels on, before and after), normalised over the sphere
MRT_HD float phaseHG( float cosT, float g ){
	const float denom = 1.0f + g * g - 2.0f * g * cosT;
	return ( 1.0f - g * g ) / ( 4.0f * PI * denom * sqrtf( fmaxf_( denom, 1e-12f ) ) );
}
// a direction from HG around d; pdf = phaseHG
MRT_HD float3 sampleHG( float3 d, float g, float u, float v ){
	float cosT;
	if( fabsf( g ) < 1e-3f )
		cosT = 1.0f - 2.0f * u;
	else{
		const float sq = ( 1.0f - g * g ) / ( 1.0f + g - 2.0f * g * u );
		cosT = ( 1.0f + g * g - sq * sq ) / ( 2.0f * g );
	}
	cosT = clampf( cosT, -1.0f, 1.0f );
	const float sinT = sqrtf( fmaxf_( 0.0f, 1.0f - cosT * cosT ) ), phi = 2.0f * PI * v;
	float3 a, b;
	frameAround( d, a, b );
	return a * ( sinT * cosf( phi ) ) + b * ( sinT * sinf( phi ) ) + d * cosT;
}

// the part [t0, t1] of o + t d, 0 <= t <= tMax, inside the box lo..hi (slab test)
MRT_HD bool boxSpan( float3 lo, float3 hi, float3 o, float3 d, float tMax, float& t0, float& t1 ){
	t0 = 0.0f;  t1 = tMax;
	for( int k = 0; k < 3; k++ ){
		const float dk = comp( d, k ), ok = comp( o, k ), l = comp( lo, k ), h = comp( hi, k );
		if( fabsf( dk ) < 1e-15f ){
			if( ok < l || ok > h ) return false;
			continue;
		}
		const float inv = 1.0f / dk;
		float a = ( l - ok ) * inv, b = ( h - ok ) * inv;
		if( a > b ){ const float s = a;  a = b;  b = s; }
		t0 = fmaxf_( t0, a );
		t1 = fminf_( t1, b );
		if( !( t0 <= t1 ) ) return false;	// also a NaN direction (the trackers would never end)
	}
	return true;
}

//////////// volume.cc ////////////

MRT_HD float volSmooth01( float x ){
	x = x < 0.0f ? 0.0f : x > 1.0f ? 1.0f : x;
	return x * x * ( 3.0f - 2.0f * x );
}

// procedural_texture.cc perlinFbm
MRT_HD float perlinFbm( float3 q, int octaves ){
	float sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < octaves; i++ ){
		sum += amp * perlin::noise( q * f );
		norm += amp;
		amp *= 0.5f;  f *= 2.0f;
	}
	return norm > 0 ? sum / norm : 0;
}

// a teardrop's half-width (0..1) at height h (0..1)
MRT_HD float dropWidth( float h ){
	const float widest = 0.26f;
	if( h <= 0.0f || h >= 1.0f ) return 0.0f;
	if( h < widest ){
		const float s = 1.0f - h / widest;
		return sqrtf( fmaxf_( 0.0f, 1.0f - s * s ) );
	}
	const float s = ( h - widest ) / ( 1.0f - widest );
	return powf( fmaxf_( 0.0f, 1.0f - s * s ), 1.15f );
}

// Volume::span
MRT_HD bool volSpan( const GpuVolume& V, float3 o, float3 d, float tMax, float& t0, float& t1 ){
	if( V.shape == VOL_SPHERE ){
		t0 = 0.0f;  t1 = tMax;
		const float3 oc = o - V.centre;
		const float b = dot( oc, d ), c = dot( oc, oc ) - V.radius * V.radius;
		const float disc = b * b - c;
		if( disc <= 0.0f ) return false;
		const float s = sqrtf( disc );
		t0 = fmaxf_( t0, -b - s );
		t1 = fminf_( t1, -b + s );
		return t0 < t1;		// false for NaN
	}
	return boxSpan( V.lo, V.hi, o, d, tMax, t0, t1 );
}

// Volume::field: sigma_t at p, and the height h, the noise n (before the edges and
//  threshold) and the edge fade e
MRT_HD float volField( const GpuVolume& V, float3 p, float& h, float& nRaw, float& edgeOut ){
	nRaw = 0.5f;  edgeOut = 0.0f;
	h = clampf( ( p.y - V.lo.y ) / ( V.hi.y - V.lo.y ), 0.0f, 1.0f );
	float e = 1.0f;
	if( V.shape == VOL_TEARDROP ){
		h = clampf( ( p.y - V.centre.y ) / V.height, 0.0f, 1.0f );
		const float w = V.radius * dropWidth( ( p.y - V.centre.y ) / V.height );
		const float dx = p.x - V.centre.x - V.swayX * h * h, dz = p.z - V.centre.z - V.swayZ * h * h;
		const float r = sqrtf( dx * dx + dz * dz );
		if( r >= w ) return 0.0f;
		const float q = r / w;
		if( V.edge > 0.0f ) e = volSmooth01( ( 1.0f - q ) / V.edge );
		if( V.shell > 0.0f ){
			const float dd = ( q - ( 1.0f - V.shell ) ) / ( 0.7f * V.shell );
			e *= expf( -dd * dd );
		}
		if( V.coneDim > 0.0f && V.coneH > 0.0f ){
			const float wi = V.radius * V.coneR * dropWidth( h / V.coneH );
			if( r < wi ) e *= 1.0f - V.coneDim * volSmooth01( ( 1.0f - r / wi ) / 0.5f );
		}
	}
	else if( V.shape == VOL_SPHERE ){
		const float r = length( p - V.centre );
		if( r >= V.radius ) return 0.0f;
		if( V.edge > 0.0f ) e = volSmooth01( ( V.radius - r ) / ( V.edge * V.radius ) );
	}
	else{
		const float fade = V.edge * 0.5f * fminf_( V.hi.x - V.lo.x, fminf_( V.hi.y - V.lo.y, V.hi.z - V.lo.z ) );
		const float narrow = ( 1.0f - V.taper * ( 1.0f - h ) ) * ( 1.0f - V.taperTop * h );
		for( int k = 0; k < 3; k++ ){
			const float lo = comp( V.lo, k ), hi = comp( V.hi, k );
			const float c = 0.5f * ( lo + hi );
			float half = 0.5f * ( hi - lo );
			if( k != 1 ) half *= narrow;
			const float inside = half - fabsf( comp( p, k ) - c );
			if( inside <= 0.0f ) return 0.0f;
			if( fade > 0.0f ) e = fminf_( e, volSmooth01( inside / ( fade * ( k != 1 ? narrow : 1.0f ) ) ) );
		}
	}
	if( e <= 0.0f ) return 0.0f;
	edgeOut = e;
	if( V.heightFalloff > 0.0f ) e *= expf( -V.heightFalloff * h );
	if( !V.noise )
		return V.density * e;
	float3 q = p * V.noiseScale;
	q = mul( q, V.stretch );
	q += V.offset;
	if( V.turbulence > 0.0f ){
		const float3 w = f3( perlinFbm( q + f3( 17.3f, 0, 0 ), 2 ),
		                     perlinFbm( q + f3( 0, 31.7f, 0 ), 2 ),
		                     perlinFbm( q + f3( 0, 0, 47.1f ), 2 ) );
		q += w * V.turbulence;
	}
	float n = clampf( 0.5f + 0.75f * perlinFbm( q, V.octaves ), 0.0f, 1.0f );
	nRaw = n;
	if( V.sheetW > 0.0f ){
		const float m = clampf( 0.5f + 0.75f * perlinFbm( q * 0.5f + f3( 41.7f, 5.3f, 23.9f ), 2 ), 0.0f, 1.0f );
		nRaw = m;
		const float gate = volSmooth01( ( e + 0.8f * ( 2.0f * m - 1.0f ) - V.threshold ) / 0.25f ) * volSmooth01( 4.0f * e );
		const float dd = ( n - V.sheetT ) / V.sheetW;
		return V.density * fminf_( 1.0f, gate * ( expf( -dd * dd ) + V.sheetFill ) );
	}
	n *= e;
	if( V.threshold > 0.0f )
		n = fmaxf_( 0.0f, n - V.threshold ) / ( 1.0f - V.threshold );
	return V.density * n;
}

MRT_HD float volSigmaT( const GpuVolume& V, float3 p ){
	float h, n, e;
	return volField( V, p, h, n, e );
}

// spectrum.h blackbodyRGB: the table every 10 K, interpolated, clamped at its ends
MRT_HD float3 blackbodyRGB( const float* tab, float T ){
	float x = ( T - BLACKBODY_T0 ) / BLACKBODY_DT;
	x = clampf( x, 0.0f, (float)( BLACKBODY_N - 1 ) );
	int i = (int)x;
	i = i < BLACKBODY_N - 2 ? i : BLACKBODY_N - 2;
	const float f = x - i;
	const float* a = tab + 4 * i;
	return f3( a[0] * ( 1 - f ) + a[4] * f, a[1] * ( 1 - f ) + a[5] * f, a[2] * ( 1 - f ) + a[6] * f );
}
// spectrum.h blackbodyRelative's ln: the brightest channel at T, before rgb's scaling
MRT_HD float blackbodyLn( const float* tab, float T ){
	const float x = clampf( ( T - BLACKBODY_T0 ) / BLACKBODY_DT, 0.0f, (float)( BLACKBODY_N - 1 ) );
	int i = (int)x;
	i = i < BLACKBODY_N - 2 ? i : BLACKBODY_N - 2;
	const float* a = tab + 4 * i + 3;
	return a[0] + ( a[4] - a[0] ) * ( x - i );
}

// Volume::temperatureOf: a fire's, from volField's h, n and e
MRT_HD float volTemperatureOf( const GpuVolume& V, float h, float n, float e ){
	const float heat = clampf( e * ( 1.0f - h ) + V.tNoise * ( 2.0f * n - 1.0f ), 0.0f, 1.0f );
	return V.tTop + ( V.tBase - V.tTop ) * heat;
}

// Volume::emissionAt: the glow at p per unit of sigma_t (known > 0: a fire's temperature there)
MRT_HD float3 volEmissionAt( const GpuVolume& V, const float* blackbody, float3 p, float known = 0.0f ){
	if( V.tBase <= 0.0f ){
		if( V.shape != VOL_TEARDROP )
			return V.emission;
		const float h = clampf( ( p.y - V.centre.y ) / V.height, 0.0f, 1.0f );
		float3 k = f3( 1 );
		if( V.nGlow > 0 ){
			int i = 0;
			while( i < V.nGlow && V.glow[i].t <= h ) i++;
			if( i == 0 )				k = V.glow[0].c;
			else if( i == V.nGlow )		k = V.glow[V.nGlow - 1].c;
			else{
				const float a = ( h - V.glow[i - 1].t ) / ( V.glow[i].t - V.glow[i - 1].t );
				k = V.glow[i - 1].c * ( 1.0f - a ) + V.glow[i].c * a;
			}
		}
		const float w = V.radius * dropWidth( h );
		const float dx = p.x - V.centre.x - V.swayX * h * h, dz = p.z - V.centre.z - V.swayZ * h * h;
		const float q = w > 0.0f ? volSmooth01( sqrtf( dx * dx + dz * dz ) / w ) : 1.0f;
		const float3 tint = f3( 1 ) * ( 1.0f - q ) + V.rim * q;
		return mul( mul( V.emission, k ), tint );
	}
	float T = known;
	if( !( T > 0.0f ) ){
		float h, n, e;
		volField( V, p, h, n, e );
		T = volTemperatureOf( V, h, n, e );
	}
	if( V.planck ) return mul( V.emission, blackbodyRGB( blackbody, T ) * expf( blackbodyLn( blackbody, T ) - blackbodyLn( blackbody, V.tBase ) ) );
	const float glow = volSmooth01( ( T - 700.0f ) / 300.0f );
	if( glow <= 0.0f )
		return f3( 0 );
	const float r = T / V.tBase;
	return mul( V.emission, blackbodyRGB( blackbody, T ) * ( r * r * r * r * glow ) );
}

//////////// the trackers ////////////

// Scene::fogTr: what gets through the fog from o to o + tMax d
MRT_HD float fogTr( const GpuMedia& M, float3 o, float3 d, float tMax ){
	float t0, t1;
	if( !M.fog || !boxSpan( M.fogLo, M.fogHi, o, d, tMax, t0, t1 ) )
		return 1.0f;
	return expf( -M.fogDensity * ( t1 - t0 ) );
}

// Scene::volumesTr: ratio tracking through every volume, Russian roulette below 0.05
MRT_HD float volumesTr( const GpuMedia& M, float3 o, float3 d, float tMax, Rng& rng ){
	float tr = 1.0f;
	for( int vi = 0; vi < M.numVolumes; vi++ ){
		const GpuVolume& V = M.volumes[vi];
		float t0, t1;
		if( !volSpan( V, o, d, tMax, t0, t1 ) ) continue;
		const float inv = 1.0f / V.density;
		float t = t0;
		for( ;; ){
			t -= logf( 1.0f - rng.uniform() ) * inv;
			if( !( t < t1 ) ) break;		// NaN-safe
			tr *= 1.0f - volSigmaT( V, o + d * t ) * inv;
			if( tr <= 0.0f ) return 0.0f;
			if( tr < 0.05f ){
				if( rng.uniform() < 0.75f ) return 0.0f;
				tr /= 0.25f;
			}
		}
	}
	return tr;
}

// Scene::mediaTr: fog x volumes
MRT_HD float mediaTr( const GpuMedia& M, float3 o, float3 d, float tMax, Rng& rng ){
	float tr = M.fog ? fogTr( M, o, d, tMax ) : 1.0f;
	if( M.numVolumes > 0 && tr > 0.0f ) tr *= volumesTr( M, o, d, tMax, rng );
	return tr;
}

// Volume::sigmaGlow: sigma_t, and the glow Le where it is not 0
MRT_HD float volSigmaGlow( const GpuVolume& V, const float* blackbody, float3 p, float3& Le ){
	float h, n, e;
	const float s = volField( V, p, h, n, e );
	if( s > 0.0f ) Le = volEmissionAt( V, blackbody, p, V.tBase > 0.0f ? volTemperatureOf( V, h, n, e ) : 0.0f );
	return s;
}

// mrt-201: ... of a spectral scene (its second one): Le without a fire's temperature, that in T
MRT_HD float volSigmaGlowT( const GpuVolume& V, const float* blackbody, float3 p, float3& Le, float& T ){
	float h, n, e;
	const float s = volField( V, p, h, n, e );
	T = 0.0f;
	if( s > 0.0f ){
		if( V.tBase > 0.0f ) T = volTemperatureOf( V, h, n, e );
		Le = V.planck ? V.emission : volEmissionAt( V, blackbody, p, T );
	}
	return s;
}
// Volume::overWhite: the glow's light at l over the reference white. A fire's from its curve at tBase, by
//  Planck's law's ratio of T to that
MRT_HD float volOverWhite( const GpuVolume& V, const GpuSpectral& S, float l, float T ){
	const float W = specWhite( S, l );
	if( !( W > 0.0f ) ) return 0.0f;
	const float c = curveAt( S.pool + V.spd, l ) / W;
	if( !V.planck ) return c;
	if( !( T > 0.0f ) ) return 0.0f;
	const float x = 1.4387769e7f / l, x0 = x / V.tBase, x1 = x / T;
	return c * expf( x0 - x1 ) * ( 1.0f - expf( -x0 ) ) / ( 1.0f - expf( -x1 ) );
}
// ... and what the camera gets of a glow Le there by all the lanes, `to` far through glass that takes by.ext
MRT_HD float3 volGlowSeen( const GpuVolume& V, const GpuSpectral& S, const GpuGlowLanes& by, float3 Le, float T, float to ){
	float3 w = f3( 0 );
	for( int k = 0; k < by.n; k++ ) w += by.w[k] * ( ( V.spd >= 0 ? volOverWhite( V, S, by.lam[k], T ) : 1.0f ) * ( by.ext[k] > 0.0f ? expf( -by.ext[k] * to ) : 1.0f ) );
	return mul( w, Le );
}

// Volume::glowStep
MRT_HD float volGlowStep( const GpuVolume& V, float length ){
	float step = length / 32.0f;
	if( V.noise && V.sheetW > 0.0f )
		step = fminf_( step, 1.77f * V.sheetW / ( V.noiseScale * fmaxf_( 1e-6f, max3( V.stretch ) ) ) );
	return step;
}

// what gets through [a, a + len] of the ray (path.cc volumeGlow's `through`); X: a guess of
//  its optical depth, q: the most that can be
MRT_HD float volThrough( const GpuMedia& M, float3 o, float3 d, float a, float len, float X, float q, Rng& rng ){
	float sum = 1.0f, term = 1.0f;
	for( int i = 1; rng.uniform() * i < q; i++ ){
		const float3 p = o + d * ( a + rng.uniform() * len );
		float s = 0.0f;
		for( int vi = 0; vi < M.numVolumes; vi++ ) s += volSigmaT( M.volumes[vi], p );
		term *= ( X - s * len ) / q;
		sum += term;
	}
	return expf( -X ) * sum;
}

// Scene::volumeGlow (path.cc, with the explanation): the volumes' glow from o to o + tMax d,
//  as it reaches o; proxied: also of those with a light_proxy. ext: Beer's law on the way, inside
//  glass (mrt-203; programs.cu glowSeen; 0: none). by (with S; its own ext): each lane's, as the camera gets it: the sum of
//  them, each times its w
MRT_HD float3 volumeGlow( const GpuMedia& M, float3 o, float3 d, float tMax, bool proxied, Rng& rng, float3 ext, const GpuGlowLanes* by = nullptr, const GpuSpectral* S = nullptr ){
	float3 G = f3( 0 );
	float end = 0.0f;
	for( int vi = 0; vi < M.numVolumes; vi++ ){
		const GpuVolume& V = M.volumes[vi];
		float v0, v1;
		if( V.emits && ( proxied || !V.lightProxy ) && volSpan( V, o, d, tMax, v0, v1 ) ) end = fmaxf_( end, v1 );
	}
	float P = 1.0f;
	for( float a = 0.0f; a < end; ){
		float b = end, mu = 0.0f, step = end;
		for( int vi = 0; vi < M.numVolumes; vi++ ){
			const GpuVolume& V = M.volumes[vi];
			float v0, v1;
			if( !volSpan( V, o, d, tMax, v0, v1 ) || v1 <= a ) continue;
			if( v0 > a ){ b = fminf_( b, v0 );  continue; }
			b = fminf_( b, v1 );
			mu += V.density;
			if( V.emits && ( proxied || !V.lightProxy ) ) step = fminf_( step, volGlowStep( V, v1 - v0 ) );
		}
		if( mu > 0.0f ){
			step = fminf_( step, 0.5f / mu );
			const int n = (int)fminf_( 1e7f, fmaxf_( 1.0f, ceilf( ( b - a ) / step ) ) );
			const float len = ( b - a ) / n, q = mu * len;
			for( int i = 0; i < n; i++ ){
				const float t = a + i * len, u = rng.uniform();
				const float3 p = o + d * ( t + u * len );
				float s = 0.0f;
				float3 g = f3( 0 );
				for( int vi = 0; vi < M.numVolumes; vi++ ){
					const GpuVolume& V = M.volumes[vi];
					float3 Le = f3( 0 );
					float T = 0.0f;
					const float sv = by ? volSigmaGlowT( V, M.blackbody, p, Le, T ) : volSigmaGlow( V, M.blackbody, p, Le );
					if( sv <= 0.0f ) continue;
					s += sv;
					if( V.emits && ( proxied || !V.lightProxy ) ) g += ( by ? volGlowSeen( V, *S, *by, Le, T, t + u * len ) : Le ) * sv;
				}
				if( ext.x + ext.y + ext.z > 0.0f ){
					const float to = t + u * len;
					g = f3( g.x * expf( -ext.x * to ), g.y * expf( -ext.y * to ), g.z * expf( -ext.z * to ) );
				}
				if( g.x != 0.0f || g.y != 0.0f || g.z != 0.0f )		// (by: w holds the wavelengths' colours, which have channels below 0: all of them, where the light lacks a colour)
					G += g * ( len * P * volThrough( M, o, d, t, u * len, u * s * len, u * q, rng ) * fogTr( M, o, d, t + u * len ) );
				P *= volThrough( M, o, d, t, len, s * len, q, rng );
				if( fabsf( P ) < 0.05f ){
					if( rng.uniform() < 0.75f ) return G;
					P /= 0.25f;
				}
			}
		}
		a = b;
	}
	return G;
}

// delta (Woodcock) tracking in volume V along o + t d for t in its span below tMax:
//  the first real collision, if any
MRT_HD bool volCollide( const GpuVolume& V, float3 o, float3 d, float tMax, Rng& rng, float& tc ){
	float v0, v1;
	if( !volSpan( V, o, d, tMax, v0, v1 ) ) return false;
	const float inv = 1.0f / V.density;
	float t = v0;
	for( ;; ){
		t -= logf( 1.0f - rng.uniform() ) * inv;
		if( !( t < v1 ) ) return false;	// NaN-safe
		if( rng.uniform() * V.density < volSigmaT( V, o + d * t ) ){ tc = t;  return true; }
	}
}

// mrt-203, lamps in the volumes (scene.h mediaPd, with the paper). volCollide with the same draws, and: sigma, where it
//  collides; all: times 1 - sigma / density of the points it skips before upTo; far: the farthest of them
MRT_HD bool volCollideSkips( const GpuVolume& V, float3 o, float3 d, float tMax, Rng& rng, float& tc, float& sigma, float upTo, float& all, float& far ){
	float v0, v1;
	if( !volSpan( V, o, d, tMax, v0, v1 ) ) return false;
	const float inv = 1.0f / V.density;
	float t = v0;
	for( ;; ){
		t -= logf( 1.0f - rng.uniform() ) * inv;
		if( !( t < v1 ) ) return false;	// NaN-safe
		const float u = rng.uniform(), here = volSigmaT( V, o + d * t );
		if( u * V.density < here ){ tc = t;  sigma = here;  return true; }
		if( t < upTo ) all *= 1.0f - here * inv;
		if( t > far ) far = t;
	}
}
// the first collision with any of them before tl and tc (the fog's), as tracePath finds it: tc and med change if there is one.
//  pd: Scene::mediaPd there. (path.cc keeps the skipped points; here the product, and where a nearer volume cut the way short
//  after an earlier one had skipped points beyond, the same draws once more)
MRT_HD void volumesCollide( const GpuMedia& M, float3 o, float3 d, float tl, Rng& rng, float& tc, int& med, float& pd ){
	const Rng was = rng;
	const float fog = tc;
	float all = 1.0f, far = 0.0f, sigma = 0.0f, t, s;
	for( int vi = 0; vi < M.numVolumes; vi++ )
		if( volCollideSkips( M.volumes[vi], o, d, fminf_( tl, tc ), rng, t, s, INFINITY, all, far ) ){ tc = t;  med = vi;  sigma = s; }
	if( med < 0 ) return;
	if( far > tc ){
		Rng again = was;
		float to = fog;
		all = 1.0f;
		for( int vi = 0; vi < M.numVolumes; vi++ )
			if( volCollideSkips( M.volumes[vi], o, d, fminf_( tl, to ), again, t, s, tc, all, far ) ) to = t;
	}
	pd = sigma * fogTr( M, o, d, tc ) * all;
}
// Scene::volumesSkipped: ratio tracking as volumesTr, but it may not end early: the weights read the product
MRT_HD float volumesSkipped( const GpuMedia& M, float3 o, float3 d, float tMax, Rng& rng ){
	float all = 1.0f;
	for( int vi = 0; vi < M.numVolumes; vi++ ){
		const GpuVolume& V = M.volumes[vi];
		float t0, t1;
		if( !volSpan( V, o, d, tMax, t0, t1 ) ) continue;
		const float inv = 1.0f / V.density;
		for( float t = t0; ; ){
			t -= logf( 1.0f - rng.uniform() ) * inv;
			if( !( t < t1 ) ) break;		// NaN-safe
			all *= 1.0f - volSigmaT( V, o + d * t ) * inv;
			if( all <= 0.0f ) return 0.0f;
		}
	}
	return all;
}

} // namespace mrt

#endif
