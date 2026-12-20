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

// Volume::emissionAt: the glow at p per unit of sigma_t
MRT_HD float3 volEmissionAt( const GpuVolume& V, const float* blackbody, float3 p ){
	if( V.tBase <= 0.0f ){
		if( V.shape != VOL_TEARDROP )
			return V.emission;
		const float h = clampf( ( p.y - V.centre.y ) / V.height, 0.0f, 1.0f );
		float3 k = f3( 1 );
		if( V.nGlow > 0 ){
			int i = 0;
			while( i < V.nGlow && V.glowT[i] <= h ) i++;
			if( i == 0 )				k = V.glowC[0];
			else if( i == V.nGlow )		k = V.glowC[V.nGlow - 1];
			else{
				const float a = ( h - V.glowT[i - 1] ) / ( V.glowT[i] - V.glowT[i - 1] );
				k = V.glowC[i - 1] * ( 1.0f - a ) + V.glowC[i] * a;
			}
		}
		const float w = V.radius * dropWidth( h );
		const float dx = p.x - V.centre.x - V.swayX * h * h, dz = p.z - V.centre.z - V.swayZ * h * h;
		const float q = w > 0.0f ? volSmooth01( sqrtf( dx * dx + dz * dz ) / w ) : 1.0f;
		const float3 tint = f3( 1 ) * ( 1.0f - q ) + V.rim * q;
		return mul( mul( V.emission, k ), tint );
	}
	float h, n, e;
	volField( V, p, h, n, e );
	const float heat = clampf( e * ( 1.0f - h ) + V.tNoise * ( 2.0f * n - 1.0f ), 0.0f, 1.0f );
	const float T = V.tTop + ( V.tBase - V.tTop ) * heat;
	return mul( V.emission, blackbodyRGB( blackbody, T )
		* expf( blackbodyLn( blackbody, T ) - blackbodyLn( blackbody, V.tBase ) ) );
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

} // namespace mrt

#endif
