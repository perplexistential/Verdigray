// cam_now.cuh: the camera at a ray's time (mrt-209; gpu/shared/cam_motion.h). programs.cu includes it.
//  Only the motion programs (MRT_MESH_KEYS) know of a camera that moves. In all the others each macro below is the text
//  that stood in its place before, so those programs are the same.

#ifdef MRT_MESH_KEYS

static __forceinline__ __device__ const GpuLensNow& lensNow( float time ){
	const int k = (int)( time * (float)LENS_TIMES );
	return params.camMotion.lenses[k < 0 ? 0 : k > LENS_TIMES - 1 ? LENS_TIMES - 1 : k];
}
static __device__ GpuCamPose poseNow( float time ){
	const GpuCamMotion& M = params.camMotion;
	GpuCamPose p = cammotion::poseAt( M.keys, M.n, time );
	if( M.lenses ){
		const GpuLensNow& L = lensNow( time );
		p.llu = L.llu;  p.llv = L.llv;  p.ru = L.ru;  p.rv = L.rv;  p.wr = L.wr;
		p.halfDiag = L.halfDiag;  p.filmScale = L.filmScale;  p.kPsf = L.kPsf;
	}
	return p;
}
static __forceinline__ __device__ const optics::LensSystem& lensAtNow( float time ){
	return params.camMotion.n > 1 && params.camMotion.lenses ? lensNow( time ).lens : params.cam.lens;
}

// types.h GpuCamera's members as they are at a time (its glare table and the glare's switches do not move)
struct CamNow {
	unsigned numX, numY;
	float    ru, rv, llu, llv, wr;
	float3   eye, U, V, W;
	float    halfDiag, distortion, aperture, focusDist, bladeRot, catEye;
	int      blades, traced, diffract, pickLambda;
	float    filmScale;
	int      hero, stars;
	float    kPsf;
	const optics::LensSystem& lens;
	const float* psfRow;
	const float* psfCol;
	int      psfN;
	float    psfPerUnit, glareF;
	int      glareNee;
	const float* glCdf;
};
static __device__ CamNow camNow( float time ){
	const GpuCamera& c = params.cam;
	CamNow r = { c.numX, c.numY, c.ru, c.rv, c.llu, c.llv, c.wr, c.eye, c.U, c.V, c.W, c.halfDiag, c.distortion, c.aperture, c.focusDist, c.bladeRot, c.catEye,
		c.blades, c.traced, c.diffract, c.pickLambda, c.filmScale, c.hero, c.stars, c.kPsf, lensAtNow( time ), c.psfRow, c.psfCol, c.psfN, c.psfPerUnit, c.glareF,
		c.glareNee, c.glCdf };
	if( params.camMotion.n < 2 ) return r;
	const GpuCamPose p = poseNow( time );
	r.eye = p.eye;  r.U = p.U;  r.V = p.Vv;  r.W = p.W;
	r.llu = p.llu;  r.llv = p.llv;  r.ru = p.ru;  r.rv = p.rv;  r.wr = p.wr;
	r.halfDiag = p.halfDiag;  r.filmScale = p.filmScale;  r.kPsf = p.kPsf;
	if( !c.traced ){ r.aperture = p.aperture;  r.focusDist = p.focus; }
	return r;
}
// lamp.h's camera, for the lamp paths' joins and their densities (CamMotion::camAt)
static __device__ lamp::Cam<float3, float> lampPinNow( float time ){
	lamp::Cam<float3, float> c = params.lamp.cam;
	if( params.camMotion.n < 2 ) return c;
	const GpuCamPose p = poseNow( time );
	c.eye = p.eye;  c.U = p.U;  c.Vv = p.Vv;  c.W = p.W;
	c.llu = p.llu;  c.llv = p.llv;  c.ru = p.ru;  c.rv = p.rv;  c.wr = p.wr;
	return c;
}
static __device__ lamp::LensCam<float3, float> lampCamNow( float time ){
	lamp::LensCam<float3, float> c = params.lampCam;
	if( params.camMotion.n < 2 ) return c;
	const GpuCamPose p = poseNow( time );
	c.eye = p.eye;  c.U = p.U;  c.Vv = p.Vv;  c.W = p.W;
	c.llu = p.llu;  c.llv = p.llv;  c.ru = p.ru;  c.rv = p.rv;  c.wr = p.wr;
	if( c.halfDiag > 0.0f ) c.halfDiag = p.halfDiag;		// mrt-211
	if( c.lens == lamp::LENS_THIN && c.radius > 0.0f ){ c.radius = p.aperture;  c.focus = p.focus; }
	if( c.lens == lamp::LENS_TRACED ){
		c.filmScale = p.filmScale;
		if( params.camMotion.lenses ){ const GpuLensNow& L = lensNow( time );  c.gain = L.gain;  c.dens = L.dens; }
	}
	return c;
}
static __device__ float kPsfNow( float time ){ return params.camMotion.n < 2 ? params.cam.kPsf : poseNow( time ).kPsf; }
static __device__ float3 eyeNow( float time ){ return params.camMotion.n < 2 ? params.eyeN : normalize( poseNow( time ).eye ); }

#define CAM_AT( c, t )			const CamNow c = camNow( t )
#define LAMP_CAM_AT( c, t )		const lamp::LensCam<float3, float> c = lampCamNow( t )
#define LAMP_PIN_AT( c, t )		const lamp::Cam<float3, float> c = lampPinNow( t )
#define LAMP_CAM( t )			lampCamNow( t )
#define CAM_LENS( t )			lensAtNow( t )
#define CAM_KPSF( t )			kPsfNow( t )
#define CAM_EYE_N( t )			eyeNow( t )
#define TIME_PARAM				, float time
#define TIME_ARG( t )			, t

#else

#define CAM_AT( c, t )			const GpuCamera& c = params.cam
#define LAMP_CAM_AT( c, t )		const lamp::LensCam<float3, float>& c = params.lampCam
#define LAMP_PIN_AT( c, t )		const lamp::Cam<float3, float>& c = params.lamp.cam
#define LAMP_CAM( t )			params.lampCam
#define CAM_LENS( t )			params.cam.lens
#define CAM_KPSF( t )			params.cam.kPsf
#define CAM_EYE_N( t )			params.eyeN
#define TIME_PARAM
#define TIME_ARG( t )

#endif
