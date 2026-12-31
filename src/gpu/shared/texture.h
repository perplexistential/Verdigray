// *****************************************************************************
//    file: gpu/shared/texture.h
// purpose: Textures and surface relief on the GPU (feature group A): the colour and
//          the shading normal at a hit, as Scene::surfaceAlbedo (scene.cc) works
//          them out on the CPU:
//            1. `texture FILE` (the 2007 PPM textures): sphere or quad mapping,
//               nearest texel, Scene::calcTexColor + material::getColor(u, v);
//            2. UV images on meshes: `texture_map` (bilinear, wrapping:
//               image_texture.cc) and `normal_map` (tangent space, OpenGL);
//            3. `begin_texture` solid textures (procedural_texture.cc): Perlin's
//               improved noise, fBm / turbulence, marble, wood, checker, the colour
//               ramp, and the bump (central differences in the object's frame).
//          Displacement (`displace`) is geometry, tessellated when the mesh loads,
//          so the GPU gets it with the triangles.
// *****************************************************************************

#ifndef MRT_GPU_TEXTURE_H
#define MRT_GPU_TEXTURE_H

#include "hd.h"
#include "types.h"

namespace mrt {

//////////// Perlin's improved noise (procedural_texture.cc, after Perlin 2002) ////////////

#define MRT_PERLIN_PERM { 151,160,137,91,90,15, \
	131,13,201,95,96,53,194,233,7,225,140,36,103,30,69,142,8,99,37,240,21,10,23, \
	190, 6,148,247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,57,177,33, \
	88,237,149,56,87,174,20,125,136,171,168, 68,175,74,165,71,134,139,48,27,166, \
	77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,55,46,245,40,244, \
	102,143,54, 65,25,63,161, 1,216,80,73,209,76,132,187,208, 89,18,169,200,196, \
	135,130,116,188,159,86,164,100,109,198,173,186, 3,64,52,217,226,250,124,123, \
	5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,189,28,42, \
	223,183,170,213,119,248,152, 2,44,154,163, 70,221,153,101,155,167, 43,172,9, \
	129,22,39,253, 19,98,108,110,79,113,224,232,178,185, 112,104,218,246,97,228, \
	251,34,242,193,238,210,144,12,191,179,162,241, 81,51,145,235,249,14,239,107, \
	49,192,214, 31,181,199,106,157,184, 84,204,176,115,121,50,45,127, 4,150,254, \
	138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180 }

#if defined( __CUDACC__ )
static __constant__ unsigned char perlinPermD[256] = MRT_PERLIN_PERM;
#endif
static const unsigned char perlinPermH[256] = MRT_PERLIN_PERM;

// p[i] of the CPU's doubled table (p[256 + i] = p[i])
MRT_HD int perlinP( int i ){
#if defined( __CUDA_ARCH__ )
	return perlinPermD[i & 255];
#else
	return perlinPermH[i & 255];
#endif
}

namespace perlin {
MRT_HD float fade( float t ){ return t * t * t * ( t * ( t * 6.0f - 15.0f ) + 10.0f ); }
MRT_HD float lerp( float t, float a, float b ){ return a + t * ( b - a ); }
MRT_HD float grad( int hash, float x, float y, float z ){
	const int h = hash & 15;
	const float u = h < 8 ? x : y, v = h < 4 ? y : h == 12 || h == 14 ? x : z;
	return ( ( h & 1 ) == 0 ? u : -u ) + ( ( h & 2 ) == 0 ? v : -v );
}
MRT_HD float noise( float x, float y, float z ){
	const float fx = floorf( x ), fy = floorf( y ), fz = floorf( z );
	const int X = (int)fx & 255, Y = (int)fy & 255, Z = (int)fz & 255;
	x -= fx;  y -= fy;  z -= fz;
	const float u = fade( x ), v = fade( y ), w = fade( z );
	const int A = perlinP( X ) + Y, AA = perlinP( A ) + Z, AB = perlinP( A + 1 ) + Z,
	          B = perlinP( X + 1 ) + Y, BA = perlinP( B ) + Z, BB = perlinP( B + 1 ) + Z;
	return lerp( w, lerp( v, lerp( u, grad( perlinP( AA ), x, y, z ),
	                                  grad( perlinP( BA ), x - 1, y, z ) ),
	                         lerp( u, grad( perlinP( AB ), x, y - 1, z ),
	                                  grad( perlinP( BB ), x - 1, y - 1, z ) ) ),
	                lerp( v, lerp( u, grad( perlinP( AA + 1 ), x, y, z - 1 ),
	                                  grad( perlinP( BA + 1 ), x - 1, y, z - 1 ) ),
	                         lerp( u, grad( perlinP( AB + 1 ), x, y - 1, z - 1 ),
	                                  grad( perlinP( BB + 1 ), x - 1, y - 1, z - 1 ) ) ) );
}
MRT_HD float noise( float3 q ){ return noise( q.x, q.y, q.z ); }
} // namespace perlin

//////////// begin_texture (procedural_texture.cc) ////////////

enum { PROC_NOISE = 0, PROC_TURBULENCE = 1, PROC_MARBLE = 2, PROC_WOOD = 3, PROC_CHECKER = 4 };

MRT_HD float procFbm( const GpuProcTex& T, float3 q ){
	float sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < T.octaves; i++ ){
		sum += amp * perlin::noise( q * f );
		norm += amp;
		amp *= 0.5f;  f *= 2.0f;
	}
	return norm > 0 ? sum / norm : 0;
}
MRT_HD float procTurb( const GpuProcTex& T, float3 q ){
	float sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < T.octaves; i++ ){
		sum += amp * fabsf( perlin::noise( q * f ) );
		norm += amp;
		amp *= 0.5f;  f *= 2.0f;
	}
	return norm > 0 ? sum / norm : 0;
}
MRT_HD float procValue( const GpuProcTex& T, float3 objPt ){
	const float3 q = objPt * T.scale + T.offset;
	switch( T.kind ){
	case PROC_NOISE:		return clampf( 0.5f + 0.75f * procFbm( T, q ), 0, 1 );
	case PROC_TURBULENCE:	return clampf( 1.6f * procTurb( T, q ), 0, 1 );
	case PROC_MARBLE:{
		const int a = T.axis < 0 ? 0 : T.axis;
		const float k = T.turbulence < 0 ? 4.0f : T.turbulence;
		return fabsf( sinf( PI * comp( q, a ) + k * procTurb( T, q ) ) );
	}
	case PROC_WOOD:{
		const int a = T.axis < 0 ? 1 : T.axis, b = ( a + 1 ) % 3, c = ( a + 2 ) % 3;
		const float k = T.turbulence < 0 ? 0.6f : T.turbulence;
		float3 g = q;
		if( a == 0 ) g.x *= 0.15f; else if( a == 1 ) g.y *= 0.15f; else g.z *= 0.15f;
		const float qb = comp( q, b ), qc = comp( q, c );
		const float r = sqrtf( qb * qb + qc * qc ) + k * procFbm( T, g );
		const float w = r * T.rings;
		return w - floorf( w );
	}
	case PROC_CHECKER:{
		const long long s = (long long)floorf( q.x + 1e-6f ) + (long long)floorf( q.y + 1e-6f )
		                  + (long long)floorf( q.z + 1e-6f );
		return ( s & 1 ) ? 1.0f : 0.0f;
	}
	}
	return 0;
}
MRT_HD float3 procRamp( const GpuProcTex& T, float t ){
	if( t <= T.stops[0].t ) return T.stops[0].c;
	for( int i = 1; i < T.nStops; i++ )
		if( t <= T.stops[i].t ){
			const float span = T.stops[i].t - T.stops[i - 1].t;
			const float u = span > 0 ? ( t - T.stops[i - 1].t ) / span : 1.0f;
			return T.stops[i - 1].c * ( 1.0f - u ) + T.stops[i].c * u;
		}
	return T.stops[T.nStops - 1].c;
}
MRT_HD float3 procColor( const GpuProcTex& T, float3 objPt ){ return procRamp( T, procValue( T, objPt ) ); }

// texture filtering (texfilter.h; procedural_texture::valueFiltered): the pattern
//  filtered over the object-space footprint ox, oy
MRT_HD float smoothstepF( float a, float b, float x ){
	const float t = clampf( ( x - a ) / ( b - a ), 0.0f, 1.0f );
	return t * t * ( 3.0f - 2.0f * t );
}
MRT_HD float bumpIntF( float x ){
	const float h = floorf( x / 2 );
	return h + 2 * fmaxf_( x / 2 - h - 0.5f, 0.0f );
}
MRT_HD float procFbmF( const GpuProcTex& T, float3 q, float nOct ){
	if( nOct >= (float)T.octaves ) return procFbm( T, q );
	const int nInt = (int)floorf( nOct );
	const float part = smoothstepF( 0.3f, 0.7f, nOct - nInt );
	float sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < T.octaves; i++ ){
		if( i < nInt )			sum += amp * perlin::noise( q * f );
		else if( i == nInt )	sum += amp * part * perlin::noise( q * f );
		norm += amp;
		amp *= 0.5f;  f *= 2.0f;
	}
	return norm > 0 ? sum / norm : 0;
}
MRT_HD float procTurbF( const GpuProcTex& T, float3 q, float nOct ){
	if( nOct >= (float)T.octaves ) return procTurb( T, q );
	const float MEAN_ABS = 0.22f;
	const int nInt = (int)floorf( nOct );
	const float part = smoothstepF( 0.3f, 0.7f, nOct - nInt );
	float sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < T.octaves; i++ ){
		if( i < nInt )			sum += amp * fabsf( perlin::noise( q * f ) );
		else if( i == nInt )	sum += amp * ( MEAN_ABS + part * ( fabsf( perlin::noise( q * f ) ) - MEAN_ABS ) );
		else					sum += amp * MEAN_ABS;
		norm += amp;
		amp *= 0.5f;  f *= 2.0f;
	}
	return norm > 0 ? sum / norm : 0;
}
MRT_HD float procValueF( const GpuProcTex& T, float3 objPt, float3 ox, float3 oy ){
	const float3 dx = ox * T.scale, dy = oy * T.scale;
	const float len = sqrtf( fmaxf_( dot( dx, dx ), dot( dy, dy ) ) );
	if( !( len > 0.0f ) || !( len < 1e30f ) ) return procValue( T, objPt );
	const float nOct = clampf( -1.0f - log2f( len ), 0.0f, (float)T.octaves );
	const float3 q = objPt * T.scale + T.offset;
	switch( T.kind ){
	case PROC_NOISE:		return clampf( 0.5f + 0.75f * procFbmF( T, q, nOct ), 0, 1 );
	case PROC_TURBULENCE:	return clampf( 1.6f * procTurbF( T, q, nOct ), 0, 1 );
	case PROC_MARBLE:{
		const int a = T.axis < 0 ? 0 : T.axis;
		const float k = T.turbulence < 0 ? 4.0f : T.turbulence;
		const float v = fabsf( sinf( PI * comp( q, a ) + k * procTurbF( T, q, nOct ) ) );
		return v + smoothstepF( 0.25f, 0.5f, len ) * ( 2.0f / PI - v );
	}
	case PROC_WOOD:{
		const int a = T.axis < 0 ? 1 : T.axis, b = ( a + 1 ) % 3, c = ( a + 2 ) % 3;
		const float k = T.turbulence < 0 ? 0.6f : T.turbulence;
		float3 g = q;
		if( a == 0 ) g.x *= 0.15f; else if( a == 1 ) g.y *= 0.15f; else g.z *= 0.15f;
		const float qb = comp( q, b ), qc = comp( q, c );
		const float r = sqrtf( qb * qb + qc * qc ) + k * procFbmF( T, g, nOct );
		const float w = r * T.rings;
		const float v = w - floorf( w );
		return v + smoothstepF( 0.25f, 0.5f, len * T.rings ) * ( 0.5f - v );
	}
	case PROC_CHECKER:{
		float e = 1.0f;
		for( int i = 0; i < 3; i++ ){
			const float x = comp( q, i ) + 1e-6f;
			const float d = fmaxf_( fabsf( comp( dx, i ) ), fabsf( comp( dy, i ) ) );
			float odd;
			if( d >= 1.0f )		odd = 0.5f;
			else if( d > 0.0f )	odd = ( bumpIntF( x + d ) - bumpIntF( x - d ) ) / ( 2 * d );
			else				odd = ( (long long)floorf( x ) & 1 ) ? 1.0f : 0.0f;
			e *= 1.0f - 2.0f * odd;
		}
		return clampf( 0.5f * ( 1.0f - e ), 0, 1 );
	}
	}
	return 0;
}

// surface_t::objectPoint at t = 0: the object frame's 3 x 4 rows
MRT_HD float3 objectPoint( const float* M, float3 p ){
	return f3( M[0] * p.x + M[1] * p.y + M[2] * p.z + M[3],
	           M[4] * p.x + M[5] * p.y + M[6] * p.z + M[7],
	           M[8] * p.x + M[9] * p.y + M[10] * p.z + M[11] );
}

// procedural_texture::bumpNormal: n tilted by the pattern's slope at world point p, along the world's axes: what a step along each is at p,
//  which a moving thing has at t = 0 (TexHit::atRest)
struct AxisSteps { float3 u0, u1, u2; };
MRT_HD float3 procBumpNormal( const GpuProcTex& T, const float* M, float3 n, float3 p, const AxisSteps& a ){
	n = normalize( n );
	const float h = 0.25f / ( T.scale * (float)( 1 << T.octaves ) );
	float3 g;
	g.x = ( procValue( T, objectPoint( M, p + a.u0 * h ) ) - procValue( T, objectPoint( M, p - a.u0 * h ) ) ) / ( 2 * h );
	g.y = ( procValue( T, objectPoint( M, p + a.u1 * h ) ) - procValue( T, objectPoint( M, p - a.u1 * h ) ) ) / ( 2 * h );
	g.z = ( procValue( T, objectPoint( M, p + a.u2 * h ) ) - procValue( T, objectPoint( M, p - a.u2 * h ) ) ) / ( 2 * h );
	g = g / T.scale;
	const float3 gt = g - n * dot( g, n );
	float3 tilt = gt * T.bump;
	const float tl = length( tilt );
	if( tl > 2.0f ) tilt = tilt * ( 2.0f / tl );
	const float3 nb = n - tilt;
	const float len = length( nb );
	return len > 1e-12f ? nb / len : n;
}

// procedural_texture::bumpNormalFiltered: the step widened to the footprint (fpWorld)
MRT_HD float3 procBumpNormalF( const GpuProcTex& T, const float* M, float3 n, float3 p, const AxisSteps& a,
		float fpWorld, float3 ox, float3 oy ){
	n = normalize( n );
	float h = 0.25f / ( T.scale * (float)( 1 << T.octaves ) );
	if( fpWorld > h ) h = fpWorld;
	float3 g;
	g.x = ( procValueF( T, objectPoint( M, p + a.u0 * h ), ox, oy ) - procValueF( T, objectPoint( M, p - a.u0 * h ), ox, oy ) ) / ( 2 * h );
	g.y = ( procValueF( T, objectPoint( M, p + a.u1 * h ), ox, oy ) - procValueF( T, objectPoint( M, p - a.u1 * h ), ox, oy ) ) / ( 2 * h );
	g.z = ( procValueF( T, objectPoint( M, p + a.u2 * h ), ox, oy ) - procValueF( T, objectPoint( M, p - a.u2 * h ), ox, oy ) ) / ( 2 * h );
	g = g / T.scale;
	const float3 gt = g - n * dot( g, n );
	float3 tilt = gt * T.bump;
	const float tl = length( tilt );
	if( tl > 2.0f ) tilt = tilt * ( 2.0f / tl );
	const float3 nb = n - tilt;
	const float len = length( nb );
	return len > 1e-12f ? nb / len : n;
}

//////////// images ////////////

// v / most for a whole v of 0..most, most 255 or 65535, to the last bit as the processor's
//  division (image_texture.cc `unit`): the product with 1 / most, and one step by what it is
//  off. (The programs are built with -use_fast_math, whose own division is not exact.)
MRT_HD float texelUnit( float v, float most, float inv ){
#if defined( __CUDA_ARCH__ )
	const float q = __fmul_rn( v, inv );
	return __fmaf_rn( __fmaf_rn( -q, most, v ), inv, q );
#else
	const float q = v * inv;
	return fmaf( fmaf( -q, most, v ), inv, q );
#endif
}
// texel i of values kept that way
MRT_HD float3 texelOf( const unsigned char* px, TexelForm form, size_t i ){
	if( form == TEXEL_FLOAT ){
		const float* c = (const float*)px + 3 * i;
		return f3( c[0], c[1], c[2] );
	}
	const bool byte = form == TEXEL_BYTE;
	const unsigned char* b = px + 3 * i;
	const unsigned short* s = (const unsigned short*)px + 3 * i;
	const float most = byte ? 255.0f : 65535.0f, inv = byte ? 1.0f / 255.0f : 1.0f / 65535.0f;
	return f3( texelUnit( byte ? b[0] : s[0], most, inv ), texelUnit( byte ? b[1] : s[1], most, inv ),
		texelUnit( byte ? b[2] : s[2], most, inv ) );
}
MRT_HD float3 imageTexelL( const GpuImage& I, int l, int x, int y ){
	const int w = I.lw[l], h = I.lh[l];
	x %= w;  if( x < 0 ) x += w;
	y %= h;  if( y < 0 ) y += h;
	return texelOf( I.px + I.off[l], l == 0 ? I.form : I.formSmall, (size_t)y * w + x );
}
MRT_HD float3 imageTexel( const GpuImage& I, int x, int y ){ return imageTexelL( I, 0, x, y ); }
// image_texture::sample: bilinear, wrapping; texel centres at (i + 0.5) / w, v up
MRT_HD float3 imageSample( const GpuImage& I, float u, float v ){
	const float x = u * I.w - 0.5f, y = ( 1.0f - v ) * I.h - 0.5f;
	if( !( x == x ) || !( y == y ) || fabsf( x ) > 1e30f || fabsf( y ) > 1e30f ) return imageTexel( I, 0, 0 );
	const float fx = floorf( x ), fy = floorf( y );
	const float tx = x - fx, ty = y - fy;
	const int x0 = (int)( (long long)fx % I.w ), y0 = (int)( (long long)fy % I.h );
	const float3 a = imageTexel( I, x0, y0 ), b = imageTexel( I, x0 + 1, y0 ),
	             c = imageTexel( I, x0, y0 + 1 ), d = imageTexel( I, x0 + 1, y0 + 1 );
	return ( a * ( 1 - tx ) + b * tx ) * ( 1 - ty ) + ( c * ( 1 - tx ) + d * tx ) * ty;
}
// image_texture::filter: pbrt-v4's EWA over the mip pyramid (see image_texture.h)
MRT_HD float3 imageEwa( const GpuImage& I, int level, float s, float t, float ds0, float dt0, float ds1, float dt1 ){
	if( level >= I.levels ) return imageTexelL( I, I.levels - 1, 0, 0 );
	const int lw = I.lw[level], lh = I.lh[level];
	s = s * lw - 0.5f;  t = t * lh - 0.5f;
	ds0 *= lw;  dt0 *= lh;  ds1 *= lw;  dt1 *= lh;
	float A = dt0 * dt0 + dt1 * dt1 + 1;
	float B = -2 * ( ds0 * dt0 + ds1 * dt1 );
	float C = ds0 * ds0 + ds1 * ds1 + 1;
	const float invF = 1 / ( A * C - B * B * 0.25f );
	A *= invF;  B *= invF;  C *= invF;
	const float det = -B * B + 4 * A * C, invDet = 1 / det;
	const float uSqrt = sqrtf( fmaxf_( 0.0f, det * C ) ), vSqrt = sqrtf( fmaxf_( 0.0f, A * det ) );
	const int s0 = (int)ceilf( s - 2 * invDet * uSqrt ), s1 = (int)floorf( s + 2 * invDet * uSqrt );
	const int t0 = (int)ceilf( t - 2 * invDet * vSqrt ), t1 = (int)floorf( t + 2 * invDet * vSqrt );
	const float e2 = expf( -2.0f );
	float3 sum = f3( 0 );
	float sumW = 0;
	for( int it = t0; it <= t1; it++ ){
		const float tt = it - t;
		for( int is = s0; is <= s1; is++ ){
			const float ss = is - s;
			const float r2 = A * ss * ss + B * ss * tt + C * tt * tt;
			if( r2 < 1 ){
				const float wgt = expf( -2.0f * r2 ) - e2;
				sum += imageTexelL( I, level, is, it ) * wgt;
				sumW += wgt;
			}
		}
	}
	return sumW > 0 ? sum / sumW : imageTexelL( I, level, (int)floorf( s + 0.5f ), (int)floorf( t + 0.5f ) );
}
MRT_HD float3 imageFilter( const GpuImage& I, float u, float v, float dudx, float dvdx, float dudy, float dvdy ){
	auto sane = []( float d ){ return d == d ? clampf( d, -1e8f, 1e8f ) : 0.0f; };
	float ds0 = sane( dudx ), dt0 = -sane( dvdx ), ds1 = sane( dudy ), dt1 = -sane( dvdy );
	if( ds0 * ds0 + dt0 * dt0 < ds1 * ds1 + dt1 * dt1 ){
		float a = ds0; ds0 = ds1; ds1 = a;
		a = dt0; dt0 = dt1; dt1 = a;
	}
	const float major = sqrtf( ds0 * ds0 + dt0 * dt0 );
	float minor = sqrtf( ds1 * ds1 + dt1 * dt1 );
	const float MAX_ANISO = 8.0f;
	if( minor * MAX_ANISO < major && minor > 0 ){
		const float sc = major / ( minor * MAX_ANISO );
		ds1 *= sc;  dt1 *= sc;  minor *= sc;
	}
	if( minor == 0 || I.levels < 1 || !( u == u ) || !( v == v ) || fabsf( u ) > 1e30f || fabsf( v ) > 1e30f )
		return imageSample( I, u, v );
	const float s = u - floorf( u ), t = ( 1.0f - v ) - floorf( 1.0f - v );
	const float lod = fmaxf_( 0.0f, log2f( minor * (float)( I.w > I.h ? I.w : I.h ) ) );
	const int il = (int)floorf( lod );
	const float f = lod - il;
	const float3 a = imageEwa( I, il, s, t, ds0, dt0, ds1, dt1 );
	if( f == 0 ) return a;
	return a * ( 1 - f ) + imageEwa( I, il + 1, s, t, ds0, dt0, ds1, dt1 ) * f;
}

// material::getColor(x, y): the 2007 lookup, the nearest texel floor(x w), floor(y h),
//  row-major as read from the PPM; x wraps (a sphere's u runs 0.5 .. 1.5), y clamps
MRT_HD float3 legacyTexel( const GpuImage& I, float x, float y ){
	x -= floorf( x );
	int mx = (int)floorf( x * I.w ), my = (int)floorf( y * I.h );
	mx = mx < 0 ? 0 : mx > I.w - 1 ? I.w - 1 : mx;
	my = my < 0 ? 0 : my > I.h - 1 ? I.h - 1 : my;
	return texelOf( I.px, I.form, (size_t)my * I.w + mx );
}

// what a hit needs for its textures (programs.cu fills it)
struct TexHit {
	float3 p;					// the world point, atRest: moved back to where it was at t = 0
	float3 n;					// the hit's normal (smooth if the mesh is), before relief
	bool   sphere;  float3 center;  float radius;	// a sphere hit
	const GpuTriTex* tri;		// a triangle hit's texture data (or NULL)
	float  b1, b2;				// its barycentrics (corners 1, 2)
	const GpuTriangle* T;		// a triangle hit (texture filtering's corners), or NULL
	bool   moved;				// moved by its motion (time > 0): no UV derivatives (the CPU's doTransform)
	bool   atRest;				// ... by a matrix; a mesh with vertex keys has none, and its solid texture stays in the world (surface_t::objectPoint)
	float3 fc;  float fr;		// a sphere's centre and radius where it is (moved), for filtering
	float3 u0, u1, u2;			// moved: the motion's inverse, linear part (columns), world -> t = 0
	// texture filtering (texfilter.h): the footprint here (valid 0: point samples)
	int    fpValid;  float3 dpdx, dpdy;
};

//////////// texture filtering: ray differentials and footprints (texfilter.h / .cc) ////////////

MRT_HD RayDiffG noDiff( void ){ RayDiffG r;  r.valid = 0;  r.ox = r.dx = r.oy = r.dy = f3( 0 );  return r; }

// texfilter::planeNormal: the face's, the sphere's, else the hit's
MRT_HD float3 tfPlaneNormal( const TexHit& h, float3 pw ){
	if( h.T && !h.moved ) return h.T->n;
	if( h.sphere && h.fr > 0 ) return normalize( pw - h.fc );
	return h.n;
}
// texfilter::footprint into h (pw: the world point)
MRT_HD void tfFootprint( TexHit& h, const RayDiffG& d, float3 pw ){
	h.fpValid = 0;
	if( !d.valid ) return;
	const float3 n = tfPlaneNormal( h, pw );
	const float nx = dot( n, d.dx ), ny = dot( n, d.dy );
	if( nx == 0 || ny == 0 ) return;
	const float tx = dot( n, pw - d.ox ) / nx, ty = dot( n, pw - d.oy ) / ny;
	if( !( fabsf( tx ) < 1e30f ) || !( fabsf( ty ) < 1e30f ) ) return;
	h.dpdx = d.ox + d.dx * tx - pw;
	h.dpdy = d.oy + d.dy * ty - pw;
	h.fpValid = finite3( h.dpdx ) && finite3( h.dpdy );
}
MRT_HD bool tfBaryGradients( const GpuTriangle& T, float3& g1, float3& g2 ){
	const float3 e1 = T.v1 - T.v0, e2 = T.v2 - T.v0;
	const float d11 = dot( e1, e1 ), d12 = dot( e1, e2 ), d22 = dot( e2, e2 ), den = d11 * d22 - d12 * d12;
	if( !( fabsf( den ) > 1e-30f ) ) return false;
	g1 = ( e1 * d22 - e2 * d12 ) / den;
	g2 = ( e2 * d11 - e1 * d12 ) / den;
	return true;
}
// texfilter::uvDerivs
MRT_HD bool tfUvDerivs( const TexHit& h, float& dudx, float& dvdx, float& dudy, float& dvdy ){
	if( !h.fpValid || !h.T || h.moved || !h.tri || !( h.tri->has & TRI_UV ) ) return false;
	float3 g1, g2;
	if( !tfBaryGradients( *h.T, g1, g2 ) ) return false;
	const GpuTriTex& t = *h.tri;
	const float3 gu = g1 * ( t.uv1.x - t.uv0.x ) + g2 * ( t.uv2.x - t.uv0.x ),
	             gv = g1 * ( t.uv1.y - t.uv0.y ) + g2 * ( t.uv2.y - t.uv0.y );
	dudx = dot( gu, h.dpdx );  dvdx = dot( gv, h.dpdx );
	dudy = dot( gu, h.dpdy );  dvdy = dot( gv, h.dpdy );
	return true;
}
// texfilter::normalDerivs (pw: the world point)
MRT_HD void tfNormalDerivs( const TexHit& h, float3 pw, float3& dndx, float3& dndy ){
	dndx = dndy = f3( 0 );
	if( !h.fpValid ) return;
	if( h.sphere && h.fr > 0 ){
		dndx = h.dpdx / h.fr;  dndy = h.dpdy / h.fr;
		return;
	}
	if( !h.T || h.moved || !h.T->smooth ) return;
	const GpuTriangle& T = *h.T;
	float3 g1, g2;
	if( !tfBaryGradients( T, g1, g2 ) ) return;
	const float w1 = dot( pw - T.v0, g1 ), w2 = dot( pw - T.v0, g2 ), w0 = 1.0f - w1 - w2;
	const float3 sn = T.n0 * w0 + T.n1 * w1 + T.n2 * w2;
	const float len = length( sn );
	if( !( len > 1e-12f ) ) return;
	const float3 nn = sn / len;
	const float s = dot( sn, T.n ) < 0.0f ? -1.0f : 1.0f;
	const float3 dsx = ( T.n1 - T.n0 ) * dot( g1, h.dpdx ) + ( T.n2 - T.n0 ) * dot( g2, h.dpdx );
	const float3 dsy = ( T.n1 - T.n0 ) * dot( g1, h.dpdy ) + ( T.n2 - T.n0 ) * dot( g2, h.dpdy );
	dndx = ( dsx - nn * dot( nn, dsx ) ) * ( s / len );
	dndy = ( dsy - nn * dot( nn, dsy ) ) * ( s / len );
}
// texfilter::transfer: a mirror / glass bounce's differentials (rule( d, n, out ))
template<class Rule>
MRT_HD RayDiffG tfTransfer( const RayDiffG& in, const TexHit& h, float3 pw, float3 N, float sgn, Rule rule ){
	RayDiffG out = noDiff();
	if( !in.valid || !h.fpValid ) return out;
	float3 dndx, dndy;
	tfNormalDerivs( h, pw, dndx, dndy );
	const float3 nx = N + dndx * sgn, ny = N + dndy * sgn;
	if( !( length( in.dx ) > 0 ) || !( length( in.dy ) > 0 ) || !( length( nx ) > 0 ) || !( length( ny ) > 0 ) ) return out;
	if( !rule( normalize( in.dx ), normalize( nx ), out.dx ) || !rule( normalize( in.dy ), normalize( ny ), out.dy ) )
		return noDiff();
	out.ox = pw + h.dpdx;
	out.oy = pw + h.dpdy;
	if( dot( out.dx, out.dx ) > 1e16f || dot( out.dy, out.dy ) > 1e16f
			|| dot( out.ox, out.ox ) > 1e16f || dot( out.oy, out.oy ) > 1e16f )
		return noDiff();
	out.valid = 1;
	return out;
}

// ... on from a mirror share, or (eta over 0: the index before over the one after) into or out of glass
struct TfMirror { MRT_HD bool operator()( float3 d, float3 n, float3& out ) const { out = d - n * ( 2.0f * dot( d, n ) );  return true; } };
struct TfInto {
	float eta;
	MRT_HD bool operator()( float3 d, float3 n, float3& out ) const {
		const float ci = fminf_( 1.0f, -dot( d, n ) );
		const float s2 = eta * eta * fmaxf_( 0.0f, 1.0f - ci * ci );
		if( s2 >= 1.0f ) return false;
		out = d * eta + n * ( eta * ci - sqrtf( 1.0f - s2 ) );
		return true;
	}
};

// Scene::surfaceAlbedo: the colour (as written: sRGB when tone mapped), and n
//  tilted by the normal map and the bump
// mrt-194 (hit.h's mapRough, mapSpec, bumpVar): what the highlight's maps say at the hit
struct MapOut { float rough, spec, bumpVar; };
// one image there, filtered over the footprint or not. Its own function, not inlined: the
//  highlight's three maps would else put three more copies of the filter into every copy
//  of tracePath (topics/verdigray-light-method, the trap of OptiX's first compile)
MRT_HD_CALL float3 imageLook( const GpuImage& I, float u, float v, float dudx, float dvdx, float dudy, float dvdy, bool filt ){
	return filt ? imageFilter( I, u, v, dudx, dvdx, dudy, dvdy ) : imageSample( I, u, v );
}

MRT_HD float3 surfaceAlbedo( const GpuMaterial& m, const GpuImage* images, const GpuProcTex* procs,
		const TexHit& h, float3& n, MapOut* mo = nullptr ){
	const GpuSurfTex& T = m.tex;
	float3 c = m.color;
	if( mo ){ mo->rough = -1.0f;  mo->spec = 1.0f;  mo->bumpVar = 0.0f; }
	if( T.legacy >= 0 ){
		const GpuImage& I = images[T.legacy];
		if( h.sphere ){
			const float3 q = h.p - h.center;
			float theta = acosf( clampf( q.z / h.radius, -1.0f, 1.0f ) );
			float phi = atan2f( q.y, q.x );
			theta = clampf( theta, 0.0f, PI );
			phi = clampf( phi, -PI, PI );
			if( phi < 0 ) phi += 2 * PI;
			c = legacyTexel( I, ( phi + PI ) / ( 2 * PI ), ( PI - theta ) / PI );
		}
		else if( h.tri && ( h.tri->has & TRI_QUAD ) ){
			const float3 M = h.p - h.tri->t0, U = h.tri->t1, V = h.tri->t2;
			c = legacyTexel( I, dot( M, U ) / dot( U, U ), dot( M, V ) / dot( V, V ) );
		}
		// a face that is not a quad keeps its colour, as on the CPU
	}
	if( ( T.colorMap >= 0 || T.normalMap >= 0 || T.roughMap >= 0 || T.specMap >= 0 ) && h.tri && ( h.tri->has & TRI_UV ) ){
		const GpuTriTex& t = *h.tri;
		const float b0 = 1.0f - h.b1 - h.b2;
		const float u = ( t.uv0.x * b0 + t.uv1.x * h.b1 + t.uv2.x * h.b2 ) * T.uScale;
		const float v = ( t.uv0.y * b0 + t.uv1.y * h.b1 + t.uv2.y * h.b2 ) * T.vScale;
		float dudx = 0, dvdx = 0, dudy = 0, dvdy = 0;
		const bool filt = tfUvDerivs( h, dudx, dvdx, dudy, dvdy );
		if( filt ){
			dudx *= T.uScale;  dudy *= T.uScale;  dvdx *= T.vScale;  dvdy *= T.vScale;
		}
		if( T.colorMap >= 0 )
			c = filt ? imageFilter( images[T.colorMap], u, v, dudx, dvdx, dudy, dvdy ) : imageSample( images[T.colorMap], u, v );
		if( mo ){
			if( T.roughMap >= 0 )
				mo->rough = clampf( imageLook( images[T.roughMap], u, v, dudx, dvdx, dudy, dvdy, filt ).x, 0.0f, 1.0f );
			if( T.specMap >= 0 )
				mo->spec = clampf( imageLook( images[T.specMap], u, v, dudx, dvdx, dudy, dvdy, filt ).x, 0.0f, 1.0f );
			if( T.slopeMap >= 0 && filt && ( t.has & TRI_TANGENT ) ){
				const float3 s2 = imageLook( images[T.slopeMap], u, v, dudx, dvdx, dudy, dvdy, true );
				mo->bumpVar = 0.5f * T.normalStrength * T.normalStrength * fmaxf_( 0.0f, s2.z - s2.x * s2.x - s2.y * s2.y );
			}
		}
		if( T.normalMap >= 0 && ( t.has & TRI_TANGENT ) ){
			float3 nn = n;
			const float nl = length( nn );
			float3 tg = t.t0 * b0 + t.t1 * h.b1 + t.t2 * h.b2;
#ifdef MRT_MESH_KEYS
			// mrt-135: a moved face's tangent moves with it: u0..u2 map world -> rest, so the
			//  inverse (cofactors / det) takes the rest tangent to where the face is
			//  (surfaces.cc intersectAt: a motion's 3 x 3 part, or faceMap for keys)
			if( h.moved ){
				const float3 c0 = cross( h.u1, h.u2 ), c1 = cross( h.u2, h.u0 ), c2 = cross( h.u0, h.u1 );
				const float det = dot( h.u0, c0 );
				if( fabsf( det ) > 0.0f ) tg = f3( dot( c0, tg ), dot( c1, tg ), dot( c2, tg ) ) / det;
			}
#endif
			if( nl > 1e-12f ){
				nn = nn / nl;
				tg = tg - nn * dot( tg, nn );
				const float tl = length( tg );
				if( tl > 1e-12f ){
					tg = tg / tl;
					const float3 bt = cross( nn, tg ) * t.tSign;
					const float3 s = filt ? imageFilter( images[T.normalMap], u, v, dudx, dvdx, dudy, dvdy )
					                      : imageSample( images[T.normalMap], u, v );
					const float S = T.normalStrength;
					const float3 nb = tg * ( ( 2 * s.x - 1 ) * S ) + bt * ( ( 2 * s.y - 1 ) * S )
						+ nn * fmaxf_( 0.1f, 2 * s.z - 1 );
					const float bl = length( nb );
					if( bl > 1e-12f ) n = nb / bl;
				}
			}
		}
	}
	if( T.proc >= 0 ){
		const GpuProcTex& P = procs[T.proc];
		const AxisSteps steps = { h.atRest ? h.u0 : f3( 1, 0, 0 ), h.atRest ? h.u1 : f3( 0, 1, 0 ), h.atRest ? h.u2 : f3( 0, 0, 1 ) };
		if( h.fpValid ){
			// the object-space footprint: objectPoint (and a motion's inverse) is affine, so
			//  its linear part
			const float* M = T.objFrame;
			float3 wx = h.dpdx, wy = h.dpdy;
			if( h.atRest ){
				wx = h.u0 * wx.x + h.u1 * wx.y + h.u2 * wx.z;
				wy = h.u0 * wy.x + h.u1 * wy.y + h.u2 * wy.z;
			}
			const float3 ox = f3( M[0] * wx.x + M[1] * wx.y + M[2] * wx.z,
			                      M[4] * wx.x + M[5] * wx.y + M[6] * wx.z,
			                      M[8] * wx.x + M[9] * wx.y + M[10] * wx.z );
			const float3 oy = f3( M[0] * wy.x + M[1] * wy.y + M[2] * wy.z,
			                      M[4] * wy.x + M[5] * wy.y + M[6] * wy.z,
			                      M[8] * wy.x + M[9] * wy.y + M[10] * wy.z );
			c = procRamp( P, procValueF( P, objectPoint( M, h.p ), ox, oy ) );
			if( P.bump != 0.0f )
				n = procBumpNormalF( P, M, n, h.p, steps, 0.5f * ( length( h.dpdx ) + length( h.dpdy ) ), ox, oy );
		}
		else{
			c = procColor( P, objectPoint( T.objFrame, h.p ) );
			if( P.bump != 0.0f )
				n = procBumpNormal( P, T.objFrame, n, h.p, steps );
		}
	}
	return c;
}

} // namespace mrt

#endif
