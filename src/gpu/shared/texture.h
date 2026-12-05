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
MRT_HD float3 procColor( const GpuProcTex& T, float3 objPt ){
	const float t = procValue( T, objPt );
	if( t <= T.stopT[0] ) return T.stopC[0];
	for( int i = 1; i < T.nStops; i++ )
		if( t <= T.stopT[i] ){
			const float span = T.stopT[i] - T.stopT[i - 1];
			const float u = span > 0 ? ( t - T.stopT[i - 1] ) / span : 1.0f;
			return T.stopC[i - 1] * ( 1.0f - u ) + T.stopC[i] * u;
		}
	return T.stopC[T.nStops - 1];
}

// surface_t::objectPoint at t = 0: the object frame's 3 x 4 rows
MRT_HD float3 objectPoint( const float* M, float3 p ){
	return f3( M[0] * p.x + M[1] * p.y + M[2] * p.z + M[3],
	           M[4] * p.x + M[5] * p.y + M[6] * p.z + M[7],
	           M[8] * p.x + M[9] * p.y + M[10] * p.z + M[11] );
}

// procedural_texture::bumpNormal: n tilted by the pattern's slope at world point p
MRT_HD float3 procBumpNormal( const GpuProcTex& T, const float* M, float3 n, float3 p ){
	n = normalize( n );
	const float h = 0.25f / ( T.scale * (float)( 1 << T.octaves ) );
	float3 g;
	g.x = ( procValue( T, objectPoint( M, p + f3( h, 0, 0 ) ) ) - procValue( T, objectPoint( M, p - f3( h, 0, 0 ) ) ) ) / ( 2 * h );
	g.y = ( procValue( T, objectPoint( M, p + f3( 0, h, 0 ) ) ) - procValue( T, objectPoint( M, p - f3( 0, h, 0 ) ) ) ) / ( 2 * h );
	g.z = ( procValue( T, objectPoint( M, p + f3( 0, 0, h ) ) ) - procValue( T, objectPoint( M, p - f3( 0, 0, h ) ) ) ) / ( 2 * h );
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

MRT_HD float3 imageTexel( const GpuImage& I, int x, int y ){
	x %= I.w;  if( x < 0 ) x += I.w;
	y %= I.h;  if( y < 0 ) y += I.h;
	const float* c = &I.rgb[3 * ( (size_t)y * I.w + x )];
	return f3( c[0], c[1], c[2] );
}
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
// material::getColor(x, y): the 2007 lookup, texel (int)(x (w - 1)), (int)(y (h - 1)),
//  row-major as read from the PPM. Out-of-range (u, v) read past the row on the CPU
//  (a sphere's u runs 0.5 .. 1.5); the same linear index is kept, clamped to the image
MRT_HD float3 legacyTexel( const GpuImage& I, float x, float y ){
	const int mx = (int)( x * ( I.w - 1 ) ), my = (int)( y * ( I.h - 1 ) );
	long long i = (long long)mx + (long long)my * I.w;
	const long long last = (long long)I.w * I.h - 1;
	i = i < 0 ? 0 : i > last ? last : i;
	const float* c = &I.rgb[3 * i];
	return f3( c[0], c[1], c[2] );
}

// what a hit needs for its textures (programs.cu fills it)
struct TexHit {
	float3 p;					// the world point
	float3 n;					// the hit's normal (smooth if the mesh is), before relief
	bool   sphere;  float3 center;  float radius;	// a sphere hit
	const GpuTriTex* tri;		// a triangle hit's texture data (or NULL)
	float  b1, b2;				// its barycentrics (corners 1, 2)
};

// Scene::surfaceAlbedo: the colour (as written: sRGB when tone mapped), and n
//  tilted by the normal map and the bump
MRT_HD float3 surfaceAlbedo( const GpuMaterial& m, const GpuImage* images, const GpuProcTex* procs,
		const TexHit& h, float3& n ){
	const GpuSurfTex& T = m.tex;
	float3 c = m.color;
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
		else if( h.tri && h.tri->quad ){
			const float3 M = h.p - h.tri->q0, U = h.tri->qU, V = h.tri->qV;
			c = legacyTexel( I, dot( M, U ) / dot( U, U ), dot( M, V ) / dot( V, V ) );
		}
		// a face that is not a quad keeps its colour, as on the CPU
	}
	if( ( T.colorMap >= 0 || T.normalMap >= 0 ) && h.tri && h.tri->hasUV ){
		const GpuTriTex& t = *h.tri;
		const float b0 = 1.0f - h.b1 - h.b2;
		const float u = ( t.uv0.x * b0 + t.uv1.x * h.b1 + t.uv2.x * h.b2 ) * T.uScale;
		const float v = ( t.uv0.y * b0 + t.uv1.y * h.b1 + t.uv2.y * h.b2 ) * T.vScale;
		if( T.colorMap >= 0 )
			c = imageSample( images[T.colorMap], u, v );
		if( T.normalMap >= 0 && t.hasTangent ){
			float3 nn = n;
			const float nl = length( nn );
			float3 tg = t.t0 * b0 + t.t1 * h.b1 + t.t2 * h.b2;
			if( nl > 1e-12f ){
				nn = nn / nl;
				tg = tg - nn * dot( tg, nn );
				const float tl = length( tg );
				if( tl > 1e-12f ){
					tg = tg / tl;
					const float3 bt = cross( nn, tg ) * t.tSign;
					const float3 s = imageSample( images[T.normalMap], u, v );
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
		c = procColor( P, objectPoint( T.objFrame, h.p ) );
		if( P.bump != 0.0f )
			n = procBumpNormal( P, T.objFrame, n, h.p );
	}
	return c;
}

// path.cc's relief terminator (Chiang, Li & Burley 2019): ngs the true normal and
//  ns the relief's, both on the viewer's side; 1 without relief
MRT_HD float reliefTerminator( float3 ngs, float3 ns, float cosNgNs, float3 wi ){
	const float cg = dot( ngs, wi ), cs = dot( ns, wi );
	if( cg <= 0.0f || cs <= 0.0f ) return 0.0f;
	const float g = fminf_( 1.0f, cg / ( cs * cosNgNs ) );
	return g * ( 1.0f + g - g * g );
}

} // namespace mrt

#endif
