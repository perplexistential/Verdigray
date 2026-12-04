// *****************************************************************************
//    file: gpu/shared/thin_film.h
// purpose: Thin-film iridescence on the GPU: thin_film.h (Belcour & Barla 2017,
//          the Airy sum against Gaussian fits of the colour matching functions,
//          white-balanced to linear sRGB) ported to floats, line for line; and
//          the swirled Perlin fBm (procedural_texture.cc's noise, perlinFbm and
//          thin_film_params::thicknessAt) that varies a film's thickness.
//
// The complex Fresnel of a conductor base (std::complex on the CPU) is written
// out with a two-float complex type here; nothing else differs but precision.
// *****************************************************************************

#ifndef MRT_GPU_THIN_FILM_H
#define MRT_GPU_THIN_FILM_H

#include "hd.h"

namespace mrt {

//////////// procedural_texture.cc's Perlin noise and perlinFbm ////////////
// (named apart from texture.h's perlin: the same noise, its table passed in here)
namespace filmperlin {

MRT_HD float fade( float t ){ return t * t * t * ( t * ( t * 6 - 15 ) + 10 ); }
MRT_HD float lerp( float t, float a, float b ){ return a + t * ( b - a ); }
MRT_HD float grad( int hash, float x, float y, float z ){
	const int h = hash & 15;
	const float u = h < 8 ? x : y,
	            v = h < 4 ? y : h == 12 || h == 14 ? x : z;
	return ( ( h & 1 ) == 0 ? u : -u ) + ( ( h & 2 ) == 0 ? v : -v );
}
// p: the 512-entry permutation table (procedural_texture.cc's, uploaded by the host)
MRT_HD float noise( const int* p, float x, float y, float z ){
	const float fx = floorf( x ), fy = floorf( y ), fz = floorf( z );
	const int X = (int)(long long)fx & 255, Y = (int)(long long)fy & 255, Z = (int)(long long)fz & 255;
	x -= fx;  y -= fy;  z -= fz;
	const float u = fade( x ), v = fade( y ), w = fade( z );
	const int A = p[X] + Y, AA = p[A] + Z, AB = p[A + 1] + Z,
	          B = p[X + 1] + Y, BA = p[B] + Z, BB = p[B + 1] + Z;
	return lerp( w, lerp( v, lerp( u, grad( p[AA    ], x    , y    , z     ),
	                                  grad( p[BA    ], x - 1, y    , z     ) ),
	                         lerp( u, grad( p[AB    ], x    , y - 1, z     ),
	                                  grad( p[BB    ], x - 1, y - 1, z     ) ) ),
	                lerp( v, lerp( u, grad( p[AA + 1], x    , y    , z - 1 ),
	                                  grad( p[BA + 1], x - 1, y    , z - 1 ) ),
	                         lerp( u, grad( p[AB + 1], x    , y - 1, z - 1 ),
	                                  grad( p[BB + 1], x - 1, y - 1, z - 1 ) ) ) );
}
MRT_HD float fbm( const int* p, float3 q, int octaves ){
	float sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < octaves; i++ ){
		sum += amp * noise( p, q.x * f, q.y * f, q.z * f );
		norm += amp;
		amp *= 0.5f;  f *= 2.0f;
	}
	return norm > 0 ? sum / norm : 0;
}

} // namespace filmperlin

namespace thinfilm {

MRT_HD float sqr( float x ){ return x * x; }

// thin_film_params::thicknessAt: D (1 + A w), w a domain-warped fBm of the object point
MRT_HD float thicknessAt( const int* perm, float3 objPt, float d, float noiseScale, float noiseAmount ){
	if( noiseAmount <= 0.0f || noiseScale <= 0.0f ) return d;
	const float3 q = objPt * noiseScale;
	const float3 warp = f3( filmperlin::fbm( perm, q + f3( 5.2f, 1.3f, 7.7f ), 3 ),
	                        filmperlin::fbm( perm, q + f3( 1.7f, 9.2f, 3.4f ), 3 ),
	                        filmperlin::fbm( perm, q + f3( 8.3f, 2.8f, 4.1f ), 3 ) );
	const float w = clampf( 1.6f * filmperlin::fbm( perm, q + warp * 2.5f, 4 ), -1.0f, 1.0f );
	return fmaxf_( 0.0f, d * ( 1.0f + noiseAmount * w ) );
}

// one interface, s and p: reflectance and phase ([0] = p, [1] = s)
MRT_HD void fresnelDielectric( float ct1, float n1, float n2, float R[2], float phi[2] ){
	const float st1 = 1.0f - ct1 * ct1;
	const float nr = n1 / n2;
	if( sqr( nr ) * st1 > 1.0f ){
		R[0] = R[1] = 1.0f;
		const float s = sqrtf( st1 - 1.0f / sqr( nr ) );
		phi[0] = 2.0f * atanf( -sqr( nr ) * s / ct1 );
		phi[1] = 2.0f * atanf( -s / ct1 );
		return;
	}
	const float ct2 = sqrtf( 1.0f - sqr( nr ) * st1 );
	const float rp = ( n2 * ct1 - n1 * ct2 ) / ( n2 * ct1 + n1 * ct2 );
	const float rs = ( n1 * ct1 - n2 * ct2 ) / ( n1 * ct1 + n2 * ct2 );
	phi[0] = rp < 0.0f ? PI : 0.0f;
	phi[1] = rs < 0.0f ? PI : 0.0f;
	R[0] = sqr( rp );
	R[1] = sqr( rs );
}

// a complex number, enough for pbrt-v4's FrComplex (its own namespace, so its
//  operators, found by argument-dependent lookup, don't hide the float3 ones)
namespace cx {
struct cplx {
	float re, im;
	MRT_HD cplx( float r = 0, float i = 0 ) : re( r ), im( i ) {}
};
MRT_HD cplx operator+( cplx a, cplx b ){ return cplx( a.re + b.re, a.im + b.im ); }
MRT_HD cplx operator-( cplx a, cplx b ){ return cplx( a.re - b.re, a.im - b.im ); }
MRT_HD cplx operator*( cplx a, cplx b ){ return cplx( a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re ); }
MRT_HD cplx operator/( cplx a, cplx b ){
	const float d = b.re * b.re + b.im * b.im;
	return cplx( ( a.re * b.re + a.im * b.im ) / d, ( a.im * b.re - a.re * b.im ) / d );
}
MRT_HD float cnorm( cplx a ){ return a.re * a.re + a.im * a.im; }
MRT_HD float carg( cplx a ){ return atan2f( a.im, a.re ); }
// the principal square root (std::sqrt of a complex)
MRT_HD cplx csqrt( cplx a ){
	const float m = sqrtf( a.re * a.re + a.im * a.im );
	const float re = sqrtf( fmaxf_( 0.0f, 0.5f * ( m + a.re ) ) );
	float im = sqrtf( fmaxf_( 0.0f, 0.5f * ( m - a.re ) ) );
	if( a.im < 0.0f ) im = -im;		// (the -0 case never arises here: Im >= 0 in fresnelConductor)
	return cplx( re, im );
}

} // namespace cx

// dielectric n1 -> conductor n2 + i k (the phase sign as thin_film.h's)
MRT_HD void fresnelConductor( float ct1, float n1, float n2, float k, float R[2], float phi[2] ){
	if( k <= 0.0f ){
		fresnelDielectric( ct1, n1, n2, R, phi );
		return;
	}
	using cx::cplx;
	const cplx N( n2, k );
	const float st1 = fmaxf_( 0.0f, 1.0f - ct1 * ct1 );
	cplx ct2 = csqrt( cplx( 1.0f ) - cplx( n1 * n1 * st1 ) / ( N * N ) );
	if( ( N * ct2 ).im < 0.0f ) ct2 = cplx( -ct2.re, -ct2.im );
	const cplx c1( ct1 ), m1( n1 );
	const cplx rp = ( N * c1 - m1 * ct2 ) / ( N * c1 + m1 * ct2 );
	const cplx rs = ( m1 * c1 - N * ct2 ) / ( m1 * c1 + N * ct2 );
	R[0] = cnorm( rp );  phi[0] = carg( rp );
	R[1] = cnorm( rs );  phi[1] = carg( rs );
}

// the colour matching functions' Fourier transform at the OPD (nm), linear sRGB
MRT_HD float3 sensitivityRaw( float opdNm, float shift ){
	const float phase = 2.0f * PI * opdNm * 1.0e-9f;
	const float val[3] = { 5.4856e-13f, 4.4201e-13f, 5.2481e-13f };
	const float pos[3] = { 1.6810e+06f, 1.7953e+06f, 2.2084e+06f };
	const float var[3] = { 4.3278e+09f, 9.3046e+09f, 6.6121e+09f };
	float xyz[3];
	for( int i = 0; i < 3; i++ )
		xyz[i] = val[i] * sqrtf( 2.0f * PI * var[i] ) * cosf( pos[i] * phase + shift )
		       * expf( -var[i] * phase * phase );
	xyz[0] += 9.7470e-14f * sqrtf( 2.0f * PI * 4.5282e+09f ) * cosf( 2.2399e+06f * phase + shift )
	        * expf( -4.5282e+09f * phase * phase );
	for( int i = 0; i < 3; i++ ) xyz[i] /= 1.0685e-7f;
	return f3(  3.2406f * xyz[0] - 1.5372f * xyz[1] - 0.4986f * xyz[2],
	           -0.9689f * xyz[0] + 1.8758f * xyz[1] + 0.0415f * xyz[2],
	            0.0557f * xyz[0] - 0.2040f * xyz[1] + 1.0570f * xyz[2] );
}
// white-balanced: sensitivity(0, 0) = (1, 1, 1)
MRT_HD float3 sensitivity( float opdNm, float shift ){
	const float3 white = sensitivityRaw( 0.0f, 0.0f );
	const float3 s = sensitivityRaw( opdNm, shift );
	return f3( s.x / white.x, s.y / white.y, s.z / white.z );
}

// the film's reflectance, RGB (thin_film.h reflectance)
MRT_HD_CALL float3 reflectance( float cosTheta1, float n1, float nf, float dNm, float3 n3, float3 k3 ){
	cosTheta1 = clampf( cosTheta1, 1e-6f, 1.0f );
	dNm = fmaxf_( 0.0f, dNm );
	const float t = fminf_( 1.0f, dNm / 30.0f ), sm = t * t * ( 3.0f - 2.0f * t );
	const float n2 = n1 + ( nf - n1 ) * sm;
	const float sin2T2 = sqr( n1 / n2 ) * ( 1.0f - sqr( cosTheta1 ) );
	if( sin2T2 >= 1.0f )
		return f3( 1 );
	const float cosTheta2 = sqrtf( 1.0f - sin2T2 );

	float R12[2], phi12[2];
	fresnelDielectric( cosTheta1, n1, n2, R12, phi12 );
	float T121[2], phi21[2];
	for( int q = 0; q < 2; q++ ){
		T121[q] = 1.0f - R12[q];
		phi21[q] = PI - phi12[q];
	}
	const float OPD = 2.0f * n2 * dNm * cosTheta2;

	float out[3] = { 0, 0, 0 };
	const bool sameBase = n3.x == n3.y && n3.y == n3.z && k3.x == k3.y && k3.y == k3.z;
	for( int c = 0; c < 3; c++ ){
		float R23[2], phi23[2];
		fresnelConductor( cosTheta2, n2, comp( n3, c ), comp( k3, c ), R23, phi23 );
		float3 I = f3( 0 );
		for( int q = 0; q < 2; q++ ){
			const float R123 = fminf_( 0.9999f, R12[q] * R23[q] );
			const float r123 = sqrtf( R123 );
			const float Rs = sqr( T121[q] ) * R23[q] / ( 1.0f - R123 );
			const float C0 = R12[q] + Rs;
			I += f3( C0 );
			float Cm = Rs - T121[q];
			const float phi2 = phi21[q] + phi23[q];
			for( int m = 1; m <= 3; m++ ){
				Cm *= r123;
				I += sensitivity( m * OPD, m * phi2 ) * ( 2.0f * Cm );
			}
		}
		I = I * 0.5f;
		if( sameBase )
			return clamp01( I );
		out[c] = clampf( comp( I, c ), 0.0f, 1.0f );
	}
	return f3( out[0], out[1], out[2] );
}

// thin_film.h's Film: one shading point's film, but the angle
struct Film {
	float n1, nf, d;
	float3 n3, k3;
	MRT_HD float3 R( float cosTheta1 ) const { return reflectance( cosTheta1, n1, nf, d, n3, k3 ); }
};

// thin_film.h metalIndex: a metal's F0 -> n + i k (Gulbrandsen 2014, edge tint = F0)
MRT_HD void metalIndex( float3 f0, float3& n, float3& k ){
	float nn[3], kk[3];
	for( int c = 0; c < 3; c++ ){
		const float r = clampf( comp( f0, c ), 0.0f, 0.99f ), g = r;
		const float sr = sqrtf( r );
		const float nMin = ( 1.0f - r ) / ( 1.0f + r ), nMax = ( 1.0f + sr ) / ( 1.0f - sr );
		nn[c] = g * nMin + ( 1.0f - g ) * nMax;
		kk[c] = sqrtf( fmaxf_( 0.0f, ( r * sqr( nn[c] + 1.0f ) - sqr( nn[c] - 1.0f ) ) / ( 1.0f - r ) ) );
	}
	n = f3( nn[0], nn[1], nn[2] );
	k = f3( kk[0], kk[1], kk[2] );
}

} // namespace thinfilm
} // namespace mrt

#endif
