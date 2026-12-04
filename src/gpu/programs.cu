// *****************************************************************************
//    file: gpu/programs.cu
// purpose: The OptiX programs of mray --gpu: one camera sample per pixel per launch,
//          path-traced by a port of Scene::tracePath (path.cc) in the ray-generation
//          program (a "megakernel"). Closest-hit programs only report what was hit;
//          shadow rays end at their first hit and run no closest-hit.
//
// The path loop follows path.cc line for line in what it does: next-event
// estimation at every vertex (each light, with its shadow_samples grid at the
// first hit; one emitter point; one environment direction), MIS by the balance
// heuristic with the bounce, Russian roulette after bounce 3, clamp_indirect, and
// the same sample dimensions. What is not on the GPU yet (gpu/README.md: glass,
// fog and volumes, thin sheets, spectra, caustics, hair, textures and relief,
// subsurface, motion, the lens) is not here; gpu_host.cc warns about it.
//
// Compiled by nvcc to OptiX-IR, embedded in mray (Makefile, GPU=1).
// *****************************************************************************

#include <optix.h>
#include "shared/hd.h"
#include "shared/sampling.h"
#include "shared/types.h"
#include "shared/bsdf.h"
#include "shared/lights.h"
#include "shared/glass.h"
#include "shared/texture.h"
#include "shared/photon.h"
#include "shared/spectral_gpu.h"
#include "shared/volume_gpu.h"

using namespace mrt;

extern "C" { __constant__ LaunchParams params; }

enum { HIT_TRIANGLE = 0, HIT_SPHERE = 1, HIT_MISS = 0xffffffffu };

struct Hit {
	unsigned kind, prim;
	float t, b1, b2;
};

static __forceinline__ __device__ Hit traceClosest( float3 o, float3 d, float tmin, float tmax ){
	unsigned p0 = 0, p1 = 0, p2 = HIT_MISS, p3 = 0, p4 = 0;
	optixTrace( params.handle, o, d, tmin, tmax, 0.0f, OptixVisibilityMask( 255 ),
		OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, p0, p1, p2, p3, p4 );
	Hit h;
	h.t = __uint_as_float( p0 );  h.prim = p1;  h.kind = p2;
	h.b1 = __uint_as_float( p3 );  h.b2 = __uint_as_float( p4 );
	return h;
}

// true if nothing blocks o + t d for t in (0, tmax)
static __forceinline__ __device__ bool visible( float3 o, float3 d, float tmax ){
	unsigned occluded = 1;
	optixTrace( params.handle, o, d, 0.0f, tmax, 0.0f, OptixVisibilityMask( 255 ),
		OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT,
		0, 1, 1, occluded );
	return occluded == 0;
}

extern "C" __global__ void __closesthit__triangle(){
	const float2 b = optixGetTriangleBarycentrics();
	optixSetPayload_0( __float_as_uint( optixGetRayTmax() ) );
	optixSetPayload_1( optixGetPrimitiveIndex() );
	optixSetPayload_2( HIT_TRIANGLE );
	optixSetPayload_3( __float_as_uint( b.x ) );
	optixSetPayload_4( __float_as_uint( b.y ) );
}

extern "C" __global__ void __closesthit__sphere(){
	optixSetPayload_0( __float_as_uint( optixGetRayTmax() ) );
	optixSetPayload_1( optixGetPrimitiveIndex() );
	optixSetPayload_2( HIT_SPHERE );
}

extern "C" __global__ void __miss__radiance(){ optixSetPayload_2( HIT_MISS ); }
extern "C" __global__ void __miss__shadow(){ optixSetPayload_0( 0 ); }

// path.cc addRadiance: NaN dropped; past the first vertex, clamped to clampIndirect
static __forceinline__ __device__ void addRadiance( float3& L, float3 c, int depth ){
	if( !finite3( c ) ) return;
	if( depth > 0 && params.clampIndirect > 0.0f ){
		float m = max3( c );
		if( m > params.clampIndirect ) c = c * ( params.clampIndirect / m );
	}
	L += c;
}

static __forceinline__ __device__ float3 toLinear( float3 c ){ return params.linear ? srgbDecode( c ) : c; }

// Scene::backgroundToward (path): bottom colour at -y to top colour at +y
static __forceinline__ __device__ float3 background( float3 d ){
	float t = 0.5f * ( 1.0f + d.y );
	return params.bgBottom * ( 1.0f - t ) + params.bgTop * t;
}

// the side of the true surface a ray toward w leaves from
static __forceinline__ __device__ float3 leave( float3 p, float3 gn, float3 w ){
	return offsetRay( p, dot( gn, w ) >= 0.0f ? gn : -gn );
}

struct Aov { float3 albedo, normal; };

// a hit, decoded: its point, the true (geometric) normal gn, the hit's normal n
//  (smooth on a smooth mesh, on the face's side) and its surface
struct Shade {
	float3 p, gn, n;
	int surf;
	TexHit th;
};
static __forceinline__ __device__ Shade decodeHit( const Hit& h, float3 o, float3 d ){
	Shade s;
	s.p = o + d * h.t;
	s.th.sphere = false;  s.th.tri = nullptr;  s.th.b1 = h.b1;  s.th.b2 = h.b2;
	if( h.kind == HIT_TRIANGLE ){
		const GpuTriangle& T = params.triangles[h.prim];
		s.gn = T.n;
		s.n = T.n;
		if( T.smooth ){
			const float b0 = 1.0f - h.b1 - h.b2;
			float3 sn = T.n0 * b0 + T.n1 * h.b1 + T.n2 * h.b2;
			if( length( sn ) > 1e-12f ){
				sn = normalize( sn );
				s.n = dot( sn, T.n ) < 0.0f ? -sn : sn;	// keep the face's side
			}
		}
		s.surf = T.surface;
		if( params.triTex ) s.th.tri = &params.triTex[h.prim];
	}
	else{
		const GpuSphere& S = params.spheres[h.prim];
		s.gn = s.n = normalize( s.p - S.center );
		s.surf = S.surface;
		s.th.sphere = true;  s.th.center = S.center;  s.th.radius = S.radius;
	}
	s.th.p = s.p;
	s.th.n = s.n;
	return s;
}
static __forceinline__ __device__ bool hasTexture( const GpuMaterial& m ){
	return m.tex.legacy >= 0 || m.tex.colorMap >= 0 || m.tex.normalMap >= 0 || m.tex.proc >= 0;
}

//////////// group C: the fog and volumes (path.cc) ////////////

// Scene::fogInScatter: at a point p in a medium, the ray having come along d, the
//  light of the lights, emitters and environment scattered toward -d (phase x Le x Tr),
//  before the albedo and the throughput. MIS with the phase-sampled bounce
static __device__ float3 fogInScatter( float3 p, float3 d, float g, int depth, float lambda, PixelSampler& ps ){
	float3 direct = f3( 0 );
	for( int li = 0; li < params.numLights; li++ ){
		const GpuLight& Lt = params.lights[li];
		float3 C = lightAt( params.spectral, Lt, li, lambda, lambda );
		if( Lt.spot ){
			const float sp = lightSpot( Lt, p );
			if( sp <= 0.0f ) continue;
			C = C * sp;
		}
		if( !lightIsArea( Lt ) ){
			// point and directional lights: no falloff (irradiance pi C), as on surfaces
			float3 wi = Lt.directional ? Lt.direction : Lt.position - p;
			float dist = length( wi );
			if( dist <= 1e-10f ) continue;
			wi = wi / dist;
			if( Lt.directional ) dist = INF;
			if( !visible( p, wi, Lt.directional ? INF : dist * ( 1.0f - 1e-4f ) ) ) continue;
			direct += C * ( PI * phaseHG( dot( d, wi ), g ) * mediaTr( params.media, p, wi, dist, ps.rng ) );
			continue;
		}
		// area light: one point, MIS with the phase function
		if( !lightEmitsToward( Lt, p ) ) continue;
		float u, v;
		ps.sample2D( depth, PSLOT_LIGHT + li, u, v );
		float3 wi = lightPointAt( Lt, p, u, v ) - p;
		const float dist = length( wi );
		if( dist <= 1e-10f ) continue;
		wi = wi / dist;
		const float pl = lightPdfToward( Lt, p, wi, dist );
		if( pl <= 0.0f ) continue;
		if( !visible( p, wi, dist * ( 1.0f - 1e-4f ) ) ) continue;
		const float3 Le = C * ( PI / lightSolidAngle( Lt, p ) );
		const float f = phaseHG( dot( d, wi ), g );
		const float w = pl / ( pl + f );
		direct += Le * ( f * mediaTr( params.media, p, wi, dist, ps.rng ) * w / pl );
	}
	// one point on the emissive surfaces
	if( params.numEmitters > 0 ){
		float u0, u1, u2, unused;
		ps.sample2D( depth, PSLOT_EMIT_A, u1, u2 );
		ps.sample2D( depth, PSLOT_EMIT_B, u0, unused );
		float3 y, ny;
		float pA;
		const float3 E = sampleEmitter( params, u0, u1, u2, y, ny, pA );
		float3 wi = y - p;
		const float dist = length( wi );
		if( dist > 1e-10f ){
			wi = wi / dist;
			const float cosY = -dot( ny, wi );		// one-sided: p must be in front
			if( cosY > 1e-6f && visible( p, wi, dist * ( 1.0f - 1e-4f ) ) ){
				const float pe = pA * dist * dist / cosY;
				const float f = phaseHG( dot( d, wi ), g );
				const float w = pe / ( pe + f );
				direct += E * ( f * mediaTr( params.media, p, wi, dist, ps.rng ) * w / pe );
			}
		}
	}
	// one direction on the environment, MIS with the phase function
	if( params.env.w > 0 ){
		float u, v, pe;
		ps.sample2D( depth, PSLOT_ENV, u, v );
		float3 wi;
		const float3 Le = envSample( params.env, u, v, wi, pe );
		if( pe > 0.0f && visible( p, wi, INF ) ){
			const float f = phaseHG( dot( d, wi ), g );
			const float w = pe / ( pe + f );
			direct += Le * ( f * mediaTr( params.media, p, wi, INF, ps.rng ) * w / pe );
		}
	}
	return direct;
}

// the light a shadow ray from p toward wi keeps through the media (1 with none)
static __forceinline__ __device__ float shadowMedia( float3 p, float3 wi, float dist, PixelSampler& ps ){
	return params.media.on ? mediaTr( params.media, p, wi, dist, ps.rng ) : 1.0f;
}

// Scene::tracePath, the GPU's part of it (see the top)
static __device__ float3 tracePath( float3 o, float3 d, PixelSampler& ps, Aov& aov ){
	const int maxBounces = params.maxBounces, maxVertices = params.maxBounces + 8;
	float3 L = f3( 0 ), beta = f3( 1 );
	int bounces = 0;
	bool specular = true;		// the last bounce was a mirror (the camera counts)
	float pdfPrev = 0.0f;
	float3 pPrev = o;
	// caustic photon map: looked up at the first diffuse vertex; from a diffuse
	//  bounce there, light reached through glass or a mirror is the map's
	bool causticLooked = false, causticCovered = false;
	// dispersion: the path's wavelength (nm), picked at its first dispersive glass; 0 = RGB.
	//  A spectral scene (spectral.h) picks it at the camera, and the throughput starts
	//  as w(lambda) / pdf x k x W(lambda)
	float lambda = 0.0f;
	const GpuSpectral& S = params.spectral;
	if( S.on ){
		float ul, unused;
		ps.sample2D( 0, PSLOT_LAMBDA, ul, unused );
		lambda = cameraWavelength( S, params.lambdaW, params.lambdaCdf, ul, beta );
	}
	const GpuMedia& M = params.media;
	bool prevFog = false;		// the last vertex was a scattering in a medium

	for( int depth = 0; ; depth++ ){
		const Hit h = traceClosest( o, d, 0.0f, INF );
		const bool miss = h.kind == HIT_MISS;
		const float tHit = miss ? INF : h.t;

		// a light on the way (invisible to the camera ray itself, as in Whitted)
		int hl = -1;
		float tl = tHit;
		if( depth > 0 ){
			for( int i = 0; i < params.numLights; i++ ){
				float t;
				const GpuLight& Lt = params.lights[i];
				if( lightHitBy( Lt, pPrev, d, t ) && t < tl && lightEmitsToward( Lt, pPrev ) ){ tl = t;  hl = i; }
			}
		}

		////////// the fog and volumes: does the ray scatter before what it reaches? //////////
		if( M.on ){
			float tc = INF;
			int med = -2;		// -1: the fog; 0..: that volume
			if( M.fog ){
				float f0, f1, uf, unused;
				ps.sample2D( depth, PSLOT_FOG, uf, unused );
				const float tf = -logf( 1.0f - fminf_( uf, 0.99999994f ) ) / M.fogDensity;
				if( boxSpan( M.fogLo, M.fogHi, o, d, tl, f0, f1 ) && f0 + tf < f1 ){ tc = f0 + tf;  med = -1; }
			}
			// each volume: delta tracking for its first real collision; the nearest of
			//  them is the first collision in their sum
			for( int vi = 0; vi < M.numVolumes; vi++ ){
				float t;
				if( volCollide( M.volumes[vi], o, d, fminf_( tl, tc ), ps.rng, t ) ){ tc = t;  med = vi; }
			}
			if( med > -2 ){
				const float3 pm = o + d * tc;
				const float g = med < 0 ? M.fogG : M.volumes[med].g;
				const float3 albRGB = toLinear( med < 0 ? M.fogColor : M.volumes[med].albedo );
				const float3 alb = ( S.on && lambda > 0.0f ) ? f3( specReflectance( S, albRGB, lambda ) ) : albRGB;
				// a glowing volume: the collision estimator of its emission (per unit sigma_t);
				//  with a light_proxy only where its light cannot stand in (volume.h)
				if( med >= 0 && M.volumes[med].emits && ( specular || !M.volumes[med].lightProxy ) )
					addRadiance( L, mul( beta, volEmissionAt( M.volumes[med], M.blackbody, pm ) ), depth );
				beta = mul( beta, alb );		// sigma_s / sigma_t; Tr / pdf = 1
				if( depth == 0 ){				// the medium is what the denoiser sees here
					aov.albedo = albRGB;
					aov.normal = f3( 0 );
				}
				addRadiance( L, mul( beta, fogInScatter( pm, d, g, depth, lambda, ps ) ), depth );
				if( bounces >= maxBounces || depth + 1 >= maxVertices || max3( beta ) <= 0.0f )
					break;
				float u, v, c, c2;
				ps.sample2D( depth, PSLOT_BSDF, u, v );
				ps.sample2D( depth, PSLOT_CHOICE, c, c2 );
				const float3 wi = sampleHG( d, g, u, v );		// f / pdf = 1
				pdfPrev = phaseHG( dot( d, wi ), g );
				specular = false;
				prevFog = true;
				causticCovered = false;
				bounces++;
				pPrev = pm;
				o = pm;
				d = normalize( wi );
				if( depth >= 3 ){
					const float q = fmaxf_( 0.05f, 1.0f - max3( beta ) );
					if( c2 < q ) break;
					beta = beta / ( 1.0f - q );
				}
				continue;
			}
		}

		if( hl >= 0 ){
			if( causticCovered && specular )
				break;		// in the caustic map already
			const GpuLight& Lt = params.lights[hl];
			float3 Le = lightAt( S, Lt, hl, lambda, lambda ) * ( PI / lightSolidAngle( Lt, pPrev ) ) * lightSpot( Lt, pPrev );
			float w = 1.0f;
			if( !specular ){
				// the previous vertex took nL samples of this light (a medium vertex: 1)
				const int nL = ( depth == 1 && !prevFog ) ? Lt.grid * Lt.grid : 1;
				const float pl = lightPdfToward( Lt, pPrev, d, tl );
				w = pdfPrev / ( nL * pl + pdfPrev );
			}
			addRadiance( L, mul( beta, Le ) * w, depth );
			break;
		}

		if( miss ){
			if( params.env.w > 0 && ( depth > 0 || params.envVisible ) ){
				const float3 Le = envLe( params.env, d );
				float w = 1.0f;
				if( !specular ){
					const float pe = envPdf( params.env, d );
					w = pdfPrev / ( pdfPrev + pe );
				}
				if( depth == 0 ) aov.albedo = clamp01( Le );
				addRadiance( L, mul( beta, Le ) * w, depth );
				break;
			}
			const float3 bg = toLinear( background( d ) );
			if( depth == 0 ) aov.albedo = bg;
			addRadiance( L, mul( beta, bg ), depth );
			break;
		}

		// the hit: its point, the true (geometric) normal and the shading normal
		const Shade sh = decodeHit( h, o, d );
		const float3 p = sh.p, gn = sh.gn;
		const int surf = sh.surf;
		const GpuMaterial& m = params.materials[surf];
		const float3 wo = -d;
		// the colour and the normal, with textures and relief (Scene::surfaceAlbedo);
		//  ng: path.cc's normal before any bump or normal map
		const float3 ng = sh.n;
		float3 n = sh.n;
		const float3 color = hasTexture( m ) ? surfaceAlbedo( m, params.images, params.procTex, sh.th, n ) : m.color;

		// the camera ray's first hit: the denoiser's guides
		if( depth == 0 ){
			aov.normal = n;
			// path.cc: the metal's F0 (also under a layered coat); glass 1; calcPointColor: the flat colour as is
			aov.albedo = m.metal ? toLinear( m.f0 ) : m.kind == MAT_FLAT ? color
				: m.glass.on ? f3( 1 ) : toLinear( color );
		}

		// no shading: its colour, and the path ends (path.cc's Whitted branch)
		if( m.kind == MAT_FLAT ){
			addRadiance( L, mul( beta, toLinear( clamp01( color ) ) ), depth );
			break;
		}

		// a glowing surface (its front only)
		if( m.emits && dot( n, wo ) > 0.0f && !( causticCovered && specular && m.emitPdfA > 0.0f ) ){
			float w = 1.0f;
			if( !specular && depth > 0 && m.emitPdfA > 0.0f ){
				const float cosY = fmaxf_( fabsf( dot( n, d ) ), 1e-9f );
				const float pe = m.emitPdfA * tHit * tHit / cosY;
				w = pdfPrev / ( pdfPrev + pe );
			}
			addRadiance( L, mul( beta, m.emission ) * w, depth );
		}

		////////// glass: Fresnel picks reflection or refraction (path.cc) //////////
		if( m.glass.on ){
			const bool entering = dot( d, n ) < 0.0f;
			if( !entering ){	// Beer: the ray crossed the inside
				beta = mul( beta, beer( m.glass.ext, tHit ) );
				// `absorption` (spectral.h): Beer at the path's wavelength
				if( S.on && lambda > 0.0f && S.mat[surf].absorb >= 0 )
					beta = beta * expf( -curveAt( S.pool + S.mat[surf].absorb, lambda ) * tHit );
			}
			if( depth + 1 >= maxVertices )
				break;
			float ior = m.glass.ior;
			if( m.glass.abbe > 0.0f ){
				// the first dispersive surface picks the path's wavelength (stratified over
				//  the pixel's samples); its RGB weight / pdf goes into the throughput
				if( lambda <= 0.0f ){
					float ul, unused;
					ps.sample2D( depth, PSLOT_LAMBDA, ul, unused );
					float3 fac;
					lambda = sampleWavelength( params.lambdaW, params.lambdaCdf, ul, fac );
					beta = mul( beta, fac );
				}
				ior = cauchyIOR( m.glass.ior, m.glass.abbe, lambda );
			}
			float u, v, c, c2;
			ps.sample2D( depth, PSLOT_BSDF, u, v );
			ps.sample2D( depth, PSLOT_CHOICE, c, c2 );
			float3 wi;
			bool reflected;
			if( !glassScatter( d, n, ior, m.glass.blur, u, v, c, wi, reflected ) )
				break;
			if( causticCovered && !m.causticCaster )
				causticCovered = false;		// photons don't come this way
			specular = true;
			pdfPrev = 0.0f;
			pPrev = p;
			prevFog = false;
			d = normalize( wi );
			o = leave( p, gn, d );
			// Russian roulette after bounce 3
			if( depth >= 3 ){
				const float q = fmaxf_( 0.05f, 1.0f - max3( beta ) );
				if( c2 < q ) break;
				beta = beta / ( 1.0f - q );
			}
			continue;
		}

		// the side the ray arrived on, read from the surface, not the relief's normal
		const bool ngFront = dot( ng, wo ) >= 0.0f;
		const float3 ns = ngFront ? n : -n;
		const float3 ngs = ngFront ? ng : -ng;
		// relief (bump, normal map): light from below the true surface is dropped and the
		//  shadow terminator softened (path.cc); no relief: 1
		const bool relief = n.x != ng.x || n.y != ng.y || n.z != ng.z;
		const float cosNgNs = fmaxf_( 1e-6f, dot( ngs, ns ) );
		// a spectral scene: the colour's and F0's reflectance at the path's wavelength (spectral.h)
		const bool spec = S.on && lambda > 0.0f;
		float3 albedo = toLinear( color ), f0Lin = toLinear( m.f0 );
		if( spec ){
			const int refl = S.mat[surf].refl;		// `reflectance` / `pigment`
			albedo = f3( refl >= 0 ? curveAt( S.pool + refl, lambda ) : specReflectance( S, albedo, lambda ) );
			f0Lin = f3( specReflectance( S, f0Lin, lambda ) );
		}
		Bsdf bs;
		bs.init( m, albedo, f0Lin, p, ns, wo );
		// a fluorescent dye on a diffuse surface (spectral.h): the base reflects 1 - a(lambda)
		//  of the light (kd), and the dye gives out F(lambda) (kfl) of the light at shorter
		//  wavelengths, read at lamS (one wavelength drawn for the light samples here)
		const GpuFluor* fl = ( spec && m.kind == MAT_PHONG && S.mat[surf].fluor >= 0 ) ? &S.fluors[S.mat[surf].fluor] : nullptr;
		float3 kfl = f3( 0 );
		float lamS = 0.0f, flRatio = 0.0f;		// flRatio: an RGB source at lamS, W(lamS) / W(lambda)
		if( fl ){
			bs.kd = bs.kd * ( 1.0f - fluorAbsorb( S, *fl, lambda ) );
			float u1, u2;
			ps.sample2D( depth, PSLOT_FLUOR, u1, u2 );
			lamS = fluorSampleSource( S, *fl, u1, lambda );
			if( lamS > 0.0f ){
				kfl = ( f3( 1 ) - bs.R ) * fluorReemission( S, *fl, lambda );
				flRatio = specWhite( S, lamS ) / specWhite( S, lambda );
			}
			const float aR = mean3( bs.R );
			bs.aD = mean3( bs.kd + kfl );
			bs.pMirror = aR <= 0.0f ? 0.0f : bs.aD <= 0.0f ? 1.0f : clampf( aR / ( aR + bs.aD ), 0.05f, 0.95f );
		}
		auto evalFl = [&]( float3 wi ) -> float3 {
			const float c = dot( ns, wi );
			if( c <= 0.0f ) return f3( 0 );
			const float3 f = kfl * ( c * INV_PI );
			return relief ? f * reliefTerminator( ngs, ns, cosNgNs, wi ) : f;
		};
		auto evalF = [&]( float3 wi ) -> float3 {
			const float3 f = bs.evalF( wi );
			return relief ? f * reliefTerminator( ngs, ns, cosNgNs, wi ) : f;
		};
		auto highlight = [&]( float3 wi ) -> float {
			if( relief && reliefTerminator( ngs, ns, cosNgNs, wi ) <= 0.0f ) return 0.0f;
			return bs.highlight( wi );
		};

		////////// direct light //////////
		float3 direct = f3( 0 );
		for( int li = 0; li < params.numLights; li++ ){
			const GpuLight& Lt = params.lights[li];
			float3 C = lightAt( S, Lt, li, lambda, lambda );
			float sp = 1.0f;
			if( Lt.spot ){
				sp = lightSpot( Lt, p );
				if( sp <= 0.0f ) continue;
				C = C * sp;
			}
			// the dye's share: this light at lamS
			const float3 Cs = fl ? lightAt( S, Lt, li, lamS, lambda ) * sp : f3( 0 );
			if( !lightIsArea( Lt ) ){
				float3 wi = Lt.directional ? Lt.direction : Lt.position - p;
				const float len = length( wi );
				if( len <= 1e-10f ) continue;
				wi = wi / len;
				const float3 f = evalF( wi );
				const float hl = highlight( wi );
				const float3 ffl = fl ? evalFl( wi ) : f3( 0 );
				if( sum3( f ) + hl <= 0.0f && sum3( ffl ) <= 0.0f ) continue;
				// path.cc tests the whole ray (t up to inf) for a point light too: what
				//  stands beyond the light also shadows it. Kept, so the images match
				if( !visible( leave( p, gn, wi ), wi, INF ) ) continue;
				// through the fog and volumes to the light (or the fog's side)
				direct += ( mul( f, C ) * PI + C * hl + mul( ffl, Cs ) * PI )
					* shadowMedia( p, wi, Lt.directional ? INF : len, ps );
				continue;
			}
			// area light: nL points (its shadow_samples at the first hit), MIS with the bounce
			const int nL = depth == 0 ? Lt.grid * Lt.grid : 1;
			if( !lightEmitsToward( Lt, p ) ) continue;
			const float3 Le = C * ( PI / lightSolidAngle( Lt, p ) );
			const float3 LeS = Cs * ( PI / lightSolidAngle( Lt, p ) );
			float3 sum = f3( 0 );
			for( int k = 0; k < nL; k++ ){
				float u, v;
				if( depth == 0 && ps.stratify ) ps.stratified2D( DIM_LIGHT + li, k, nL, u, v );
				else                            ps.sample2D( depth, PSLOT_LIGHT + li, u, v );
				float3 wi = lightPointAt( Lt, p, u, v ) - p;
				const float dist = length( wi );
				if( dist <= 1e-10f ) continue;
				wi = wi / dist;
				const float3 f = evalF( wi );
				const float hl = highlight( wi );
				const float3 ffl = fl ? evalFl( wi ) : f3( 0 );
				if( sum3( f ) + hl <= 0.0f && sum3( ffl ) <= 0.0f ) continue;
				const float pl = lightPdfToward( Lt, p, wi, dist );
				if( pl <= 0.0f ) continue;
				if( !visible( leave( p, gn, wi ), wi, dist * ( 1.0f - 1e-4f ) ) ) continue;
				const float w = nL * pl / ( nL * pl + bs.pdf( wi ) );
				const float3 cl = mul( f, Le ) * ( w / pl ) + C * hl + mul( ffl, LeS ) * ( w / pl );
				sum += cl * shadowMedia( p, wi, dist, ps );
			}
			direct += sum / (float)nL;
		}
		// one point on the emissive surfaces
		if( params.numEmitters > 0 ){
			float u0, u1, u2, unused;
			ps.sample2D( depth, PSLOT_EMIT_A, u1, u2 );
			ps.sample2D( depth, PSLOT_EMIT_B, u0, unused );
			float3 y, ny;
			float pA;
			const float3 E = sampleEmitter( params, u0, u1, u2, y, ny, pA );
			float3 wi = y - p;
			const float dist = length( wi );
			if( dist > 1e-10f ){
				wi = wi / dist;
				const float cosY = -dot( ny, wi );		// one-sided: p must be in front
				float3 f = evalF( wi );
				if( fl ) f += evalFl( wi ) * flRatio;		// RGB emission at lamS
				if( cosY > 1e-6f && sum3( f ) > 0.0f
						&& visible( leave( p, gn, wi ), wi, dist * ( 1.0f - 1e-4f ) ) ){
					const float pe = pA * dist * dist / cosY;
					const float w = pe / ( pe + bs.pdf( wi ) );
					direct += mul( f, E ) * ( w / pe * shadowMedia( p, wi, dist, ps ) );
				}
			}
		}
		// one direction on the environment, MIS with the bounce
		if( params.env.w > 0 ){
			float u, v, pe;
			ps.sample2D( depth, PSLOT_ENV, u, v );
			float3 wi;
			const float3 Le = envSample( params.env, u, v, wi, pe );
			if( pe > 0.0f ){
				float3 f = evalF( wi );
				if( fl ) f += evalFl( wi ) * flRatio;		// the sky at lamS
				const float hl = highlight( wi );
				if( sum3( f ) + hl > 0.0f && visible( leave( p, gn, wi ), wi, INF ) ){
					const float w = pe / ( pe + bs.pdf( wi ) );
					direct += ( mul( f, Le ) * ( w / pe ) + Le * ( hl / ( PI * pe ) ) ) * shadowMedia( p, wi, INF, ps );
				}
			}
		}
		addRadiance( L, mul( beta, direct ), depth );

		// the caustic map, at the path's first diffuse vertex (not clamped: it is smooth)
		bool causticHere = false;
		if( params.caustics.n > 0 && !causticLooked && m.kind == MAT_PHONG && bs.aD > 0.0f ){
			causticLooked = causticHere = true;
			const float3 E = causticIrradiance( params.caustics, p, ns );
			if( sum3( E ) > 0.0f )
				addRadiance( L, mul( beta, mul( bs.kd, E ) ) * INV_PI, 0 );
		}

		////////// the bounce //////////
		if( bounces >= maxBounces || depth + 1 >= maxVertices )
			break;
		float u, v, c, c2;
		ps.sample2D( depth, PSLOT_BSDF, u, v );
		ps.sample2D( depth, PSLOT_CHOICE, c, c2 );
		const BounceSample b = bs.sample( d, u, v, c );
		if( !b.ok ) break;
		if( fl && !b.specular ){
			// the diffuse bounce: the base's reflection or the dye's light, picked by their
			//  albedos; the dye's comes from a shorter wavelength, where the path goes on
			float ul, uw;
			ps.sample2D( depth, PSLOT_FLUOR_B, ul, uw );
			const float pE = mean3( bs.kd ) / ( mean3( bs.kd ) + mean3( kfl ) );
			if( ul < pE )
				beta = mul( beta, bs.kd ) / ( pE * ( 1.0f - bs.pMirror ) );
			else{
				const float ls = fluorSampleSource( S, *fl, uw, lambda );
				if( ls <= 0.0f ) break;
				beta = mul( beta, kfl ) * ( specWhite( S, ls ) / specWhite( S, lambda )
					/ ( ( 1.0f - pE ) * ( 1.0f - bs.pMirror ) ) );
				lambda = ls;
			}
		}
		else
			beta = mul( beta, b.weight );
		prevFog = false;
		pdfPrev = b.pdf;
		specular = b.specular;
		if( b.countsBounce ) bounces++;
		if( m.kind != MAT_PHONG )
			causticCovered = false;
		else if( b.specular ){
			if( causticCovered && !m.causticCaster ) causticCovered = false;	// photons don't come this way
		}
		else
			causticCovered = causticHere;
		if( relief ){
			const float g = reliefTerminator( ngs, ns, cosNgNs, b.wi );
			if( g <= 0.0f ) break;		// into the surface: lost
			beta = beta * g;
		}
		if( max3( beta ) <= 0.0f ) break;
		pPrev = p;
		o = leave( p, gn, b.wi );
		d = b.wi;
		// Russian roulette after bounce 3
		if( depth >= 3 ){
			const float q = fmaxf_( 0.05f, 1.0f - max3( beta ) );
			if( c2 < q ) break;
			beta = beta / ( 1.0f - q );
		}
	}
	return L;
}

extern "C" __global__ void __raygen__render(){
	const uint3 idx = optixGetLaunchIndex();
	const GpuCamera& cam = params.cam;
	const unsigned px = idx.x, py = params.rowStart + idx.y;
	if( px >= cam.numX || py >= cam.numY ) return;
	const unsigned long long pixel = (unsigned long long)py * cam.numX + px;

	// mray.cc samplePixel: this sample's own stream and Sobol points
	PixelSampler ps;
	ps.stratify = params.stratify != 0;
	ps.seed = params.seed;  ps.pixel = pixel;
	ps.k = params.sampleIndex;  ps.count = params.sampleCount;
	ps.rng.seed( params.seed, pixel, (uint64_t)params.sampleIndex + 1 );

	float su, sv;
	if( ps.stratify ) ps.stratified2D( DIM_PIXEL, 0, 1, su, sv );
	else{ su = ps.rng.uniform();  sv = ps.rng.uniform(); }
	float ur = cam.llu + ( px + su ) * cam.ru, vr = cam.llv + ( py + sv ) * cam.rv;
	if( cam.distortion != 0.0f ){
		const float fx = ur / cam.halfDiag, fy = vr / cam.halfDiag;
		const float s = 1.0f + cam.distortion * ( fx * fx + fy * fy );
		ur *= s;  vr *= s;
	}
	const float3 dir = normalize( cam.U * ur + cam.V * vr + cam.W * cam.wr );

	Aov aov;
	aov.albedo = params.bgBottom;  aov.normal = f3( 0 );
	const float3 c = tracePath( cam.eye, dir, ps, aov );

	float4& a = params.accum[pixel];
	a = make_float4( a.x + c.x, a.y + c.y, a.z + c.z, a.w + 1.0f );
	if( params.wantAov ){
		float4& al = params.aovAlbedo[pixel];
		al = make_float4( al.x + aov.albedo.x, al.y + aov.albedo.y, al.z + aov.albedo.z, 0.0f );
		float4& nn = params.aovNormal[pixel];
		nn = make_float4( nn.x + aov.normal.x, nn.y + aov.normal.y, nn.z + aov.normal.z, 0.0f );
	}
}

//////////// caustic photons (photon.cc, on the GPU) ////////////

// a direction uniform in the cone of half-angle acos(cosMax) around axis
static __forceinline__ __device__ float3 sampleCone( float3 axis, float cosMax, float u, float v ){
	const float c = 1.0f - u * ( 1.0f - cosMax ), s = sqrtf( fmaxf_( 0.0f, 1.0f - c * c ) ), phi = 2.0f * PI * v;
	float3 a, b;
	frameAround( axis, a, b );
	return a * ( s * cosf( phi ) ) + b * ( s * sinf( phi ) ) + axis * c;
}

// Scene::tracePhoton: one photon from o along d with flux phi; unfold: times the squared
//  path length when stored (lights without falloff). Stored at the first diffuse surface
//  after a specular one; on along that surface's mirror lobe if it is a caustic mirror
static __device__ void tracePhoton( float3 o, float3 d, float3 phi, bool unfold, Rng& rng ){
	int specularCount = 0;
	float pathLen = 0.0f, lambda = 0.0f;
	d = normalize( d );
	for( int depth = 0; depth < 24; depth++ ){
		const Hit h = traceClosest( o, d, 0.0f, INF );
		if( h.kind == HIT_MISS ) return;
		pathLen += h.t;
		const Shade sh = decodeHit( h, o, d );
		const float3 p = sh.p, n = sh.n;
		const GpuMaterial& m = params.materials[sh.surf];
		// as tracePath: Whitted-shaded (NPR, unshaded) surfaces end the path
		if( m.photonStops ) return;
		if( m.glass.on ){
			const bool entering = dot( d, n ) < 0.0f;
			if( !entering ) phi = mul( phi, beer( m.glass.ext, h.t ) );
			float ior = m.glass.ior;
			if( m.glass.abbe > 0.0f ){		// one wavelength from here on
				if( lambda <= 0.0f ){
					float3 fac;
					lambda = sampleWavelength( params.lambdaW, params.lambdaCdf, rng.uniform(), fac );
					phi = mul( phi, fac );
				}
				ior = cauchyIOR( m.glass.ior, m.glass.abbe, lambda );
			}
			const float c = rng.uniform(), u = rng.uniform(), v = rng.uniform();
			float3 wi;
			bool reflected;
			if( !glassScatter( d, n, ior, m.glass.blur, u, v, c, wi, reflected ) ) return;
			specularCount++;
			d = normalize( wi );
			o = leave( p, sh.gn, d );
			continue;
		}
		if( m.metal ) return;		// not a Lambertian surface: ends unstored
		// a diffuse surface: store, if light got here through glass or a mirror
		if( specularCount > 0 ){
			const unsigned slot = atomicAdd( params.emit.count, 1u );
			if( slot < params.emit.capacity ){
				const float3 P = unfold ? phi * ( pathLen * pathLen ) : phi;
				GpuPhoton& ph = params.emit.out[slot];
				ph.pos[0] = p.x;  ph.pos[1] = p.y;  ph.pos[2] = p.z;
				ph.power[0] = P.x;  ph.power[1] = P.y;  ph.power[2] = P.z;
				ph.dir[0] = d.x;  ph.dir[1] = d.y;  ph.dir[2] = d.z;
				ph.axis = 0;
			}
		}
		if( !m.causticCaster ) return;
		// on along the mirror lobe, as path.cc picks it
		const float3 R = clamp01( m.reflect );
		float3 nUnused = n;
		const float3 color = hasTexture( m ) ? surfaceAlbedo( m, params.images, params.procTex, sh.th, nUnused ) : m.color;
		const float3 kd = mul( toLinear( color ), f3( 1.0f - R.x, 1.0f - R.y, 1.0f - R.z ) );
		const float aR = mean3( R ), aD = mean3( kd );
		const float pMirror = aR <= 0.0f ? 0.0f : aD <= 0.0f ? 1.0f : clampf( aR / ( aR + aD ), 0.05f, 0.95f );
		if( rng.uniform() >= pMirror ) return;
		const float3 ns = dot( n, d ) < 0.0f ? n : -n;
		float3 wi = d - ns * ( 2.0f * dot( d, ns ) );
		if( m.gloss > 0.0f ){
			float3 a, b;
			frameAround( wi, a, b );
			const float u = rng.uniform(), v = rng.uniform();
			wi = normalize( wi + a * ( m.gloss * ( u - 0.5f ) ) + b * ( m.gloss * ( v - 0.5f ) ) );
		}
		if( dot( wi, ns ) <= 0.0f ) return;
		phi = mul( phi, R ) / pMirror;
		if( max3( phi ) <= 0.0f ) return;
		specularCount++;
		d = wi;
		o = leave( p, sh.gn, d );
	}
}

// Scene::buildCausticMap's emit: photon first + x of source params.emit.source, its own
//  random stream; photons aimed at the casters' bounding sphere (a cone per light)
extern "C" __global__ void __raygen__photons(){
	const GpuPhotonEmit& E = params.emit;
	const unsigned long long i = E.first + optixGetLaunchIndex().x;
	if( i >= E.perSource ) return;
	const int src = E.source;
	Rng rng;
	rng.seed( params.seed ^ 0xC0571C5ULL, (uint64_t)src + 1, i + 1 );
	const float u = rng.uniform(), v = rng.uniform();
	const float perSource = (float)E.perSource;
	if( src < params.numLights ){
		const GpuLight& Lt = params.lights[src];
		const float3 C = Lt.color;
		if( Lt.directional ){
			// parallel photons over a disc covering the target, from outside the scene
			const float3 w = normalize( Lt.direction );
			float3 a, b;
			frameAround( w, a, b );
			const float r = E.tr * sqrtf( u ), ph = 2.0f * PI * v;
			const float3 o = E.tc + w * ( 2.0f * E.sceneR + E.tr ) + a * ( r * cosf( ph ) ) + b * ( r * sinf( ph ) );
			tracePhoton( o, -w, C * ( PI * PI * E.tr * E.tr / perSource ), false, rng );
			return;
		}
		// point or area light: a point on it, then a direction in the cone to the target
		float3 o = Lt.position;
		if( lightIsArea( Lt ) ){
			const float a = rng.uniform(), b = rng.uniform();
			o = lightPointAt( Lt, E.tc, a, b );
		}
		float3 axis = E.tc - o;
		const float dist = length( axis );
		float cosMax = -1.0f;
		if( dist > E.tr ){
			axis = axis / dist;
			cosMax = sqrtf( fmaxf_( 0.0f, 1.0f - ( E.tr / dist ) * ( E.tr / dist ) ) );
		}
		else
			axis = f3( 0, 1, 0 );
		const float3 d = sampleCone( axis, cosMax, u, v );
		if( !lightEmitsToward( Lt, o + d ) ) return;		// a rectangle light's back
		const float pdf = 1.0f / ( 2.0f * PI * ( 1.0f - cosMax ) );
		tracePhoton( o, d, C * ( PI / ( pdf * perSource ) ), true, rng );
		return;
	}
	// the emissive surfaces: a point by power, then a direction in the cone
	const float u0 = rng.uniform(), u1 = rng.uniform(), u2 = rng.uniform();
	float3 y, ny;
	float pA;
	const float3 Le = sampleEmitter( params, u0, u1, u2, y, ny, pA );
	float3 axis = E.tc - y;
	const float dist = length( axis );
	float cosMax = -1.0f;
	if( dist > E.tr ){
		axis = axis / dist;
		cosMax = sqrtf( fmaxf_( 0.0f, 1.0f - ( E.tr / dist ) * ( E.tr / dist ) ) );
	}
	else
		axis = ny;
	const float3 d = sampleCone( axis, cosMax, u, v );
	const float c = dot( ny, d );
	if( c <= 0.0f || pA <= 0.0f ) return;		// emitted on the back
	const float pdf = 1.0f / ( 2.0f * PI * ( 1.0f - cosMax ) );
	tracePhoton( offsetRay( y, ny ), d, Le * ( c / ( pA * pdf * perSource ) ), false, rng );
}
