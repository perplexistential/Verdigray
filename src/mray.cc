//*****************************************************************************
//    file: mray.cc
// created: 1-29-2005
//  author: J. Edward Swan II
// purpose: Highest level ray tracer routines.
//*****************************************************************************
// edited by: Alex Morais
// 		 for: Adv. Computer Graphics
// 		 	: This is a side project to make this program multi-threaded
//*****************************************************************************

#include <iostream>
#include <math.h>
#include <gm.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <new>
#include <sstream>
#include <thread>
#include <unistd.h>
#include <chrono>
#include <string>
#include <list>
#include <vector>
#include <unordered_map>
#include <climits>

using namespace std;

//#include "functions.h"
#include "file_stamp.h"
#include "scene_text.h"
#include "view.h"
#include "scene.h"
#include "mesh.h"
#include "functions.h"
#include "input_line.h"
#include "sampler.h"
#include "denoise.h"
#include "texfilter.h"
#include "tonemap.h"
#include "bloom.h"
#include "lens.h"
#include "traced_camera.h"
#include "glare_aim.h"
#include "film_grains.h"
#include "film_psf.h"
#include "gpu/shared/pixel_plan.h"
#include "acoustics.h"
#include "displace.h"
#include <random>
#include <memory>
#ifdef MRAY_HAVE_GPU
#include "gpu/gpu_render.h"
#endif

// pixel isolating bool
bool testPixel = false;

// Indicate frame construct in input file
#define FRAME_TAG1 "begin_frame"
#define FRAME_TAG2 "end_frame"

view_t view;       // Hold the view
Scene scene;

// ---------------------------------------------------------------------------
// Rendering is split into TILE x TILE pixel tiles. Worker threads take the next
// tile from an atomic counter until none are left, so every core stays busy even
// when some tiles (reflections, hatching) cost far more than others. Each thread
// writes only to the pixels of its own tile, so no lock is needed.
// ---------------------------------------------------------------------------
static const int TILE = 16;
static const int MAX_N = 256;			// n x n samples per pixel, n <= MAX_N (an error above it)

static std::vector<gmVector3> finalImage;
static int                 n = 4;			// the scene's n: n x n samples per pixel (the cap)
static int                 nSqrd = 16;
static double              sampling_size = 0.25;
static uint64_t            seed = 1;		// --seed: same seed, same image, any thread count

// Adaptive supersampling (see renderTile). The scene's n x n is the cap: a pilot of
// BASE_SAMPLES samples spread over each pixel's cell grid decides; the pixel then takes
// the full n x n where those, or the neighbouring pixels' pilots, disagree, and
// BASE_SAMPLES where they do not. The pilot never enters the image (unbiased, mrt-104).
// Off by default since mrt-156: a pixel whose few pilot samples agree by luck keeps 4
// samples whatever n is, which left black specks in the shade (1158 pure black pixels in a
// 960 px film frame at n 16, none with fixed) and 3.3x the variance per sample traced.
static bool                adaptive = false;		// --sampling adaptive turns it on
static double              thrSample = 0.06;	// samples of one pixel differ by more than this
static double              thrNeighbour = 0.06;	// pixel differs from a neighbour by more than this
static const int           BASE_SAMPLES = 4;
static int                 baseCount = 16;		// pilot samples, and an unrefined pixel's (= nSqrd when not adaptive)
static std::vector<gmVector3> baseMean;			// pilot means, read in the second pass
static std::vector<gmVector3> baseVar;			// pilot sample variances (pilotNoise)
static std::vector<uint8_t>   refineFlag;		// the pixel's pilot samples disagreed
static std::atomic<long>   refinedPixels(0);

// --stratify on (default): lens, area-light and SSS samples stratified over each
// pixel's samples (sampler.h). --denoise (or `denoise on` in the scene): Open Image
// Denoise on the float image, guided by the first-hit albedo and normal averaged
// over each pixel's samples; pixels whose first hit is ink (hatching, stippling,
// edges) keep their own colour (see denoise.cc).
static bool                stratify = true;
// --gpu: the path-traced image on an NVIDIA GPU (gpu/gpu_render.h; make GPU=1)
static bool                useGpu = false;
static int                 denoiseOpt = -1;		// -1: as the scene says; 0 off; 1 on
static const char* const   DENOISE_BUILD_HELP =
	"To build it in: install Open Image Denoise 2 (Fedora: sudo dnf install oidn-devel; elsewhere a release from"
	" openimagedenoise.org, its include/ on CPATH and lib/ on LIBRARY_PATH and LD_LIBRARY_PATH), then run make again.";
static bool                printMean = false;	// --print-mean
static std::string         linearOut;			// --linear-out F.pfm: the linear image before denoise (mrt-102)
static std::vector<int>    meanRects;			// --mean-rect X0 Y0 X1 Y1 (repeatable)
static int                 cliTexFilter = -1;	// --texture-filter: -1 as the scene says; 0 off; 1 on
static int                 cliFilmDiffraction = -1;	// --film-diffraction: -1 as the scene says; 0 off; 1 on (mrt-198)
static std::string         developIn;		// --develop F.pfm: a --linear-out picture through the output step, no render (mrt-198)
static bool                sceneDenoise = false;	// `denoise on` in the frame
static bool                wantAov = false;
static std::vector<gmVector3> aovAlbedo, aovNormal;	// per-pixel means
static std::vector<float>     aovInk;				// share of samples whose first hit is ink

// the camera, worked out once instead of for every sample
struct Camera {
	unsigned  numX, numY;
	double    ru, rv, llu, llv, wr;
	gmVector3 eye, U, V, W;
	// thin lens: aperture radius, distance of the focus plane, polygon blades (0 = round)
	double    aperture, focusDist, bladeRot;
	int       blades;
	LensSettings lens;
	double    halfDiag;		// of the viewport, at the focal length
	// mrt-76 (traced_camera.h): the traced lens; the camera picks each ray's
	//  wavelength (traced lens or diffraction); diffraction's pupil diameter (mm)
	bool      traced = false, diffract = false, pickLambda = false;
	double    filmScale = 1;	// film mm per viewport unit (image inverted: negated)
	double    diffD = 0;
	// mrt-85: the PSF's scale on the film, film units (traced: mm; else viewport units)
	//  per (lambda / D) per nm of wavelength; four wavelengths per camera ray unless the
	//  scene is spectral (path.cc follows one)
	double    kPsf = 0;
	bool      hero = false;
	// the stars (camera_optics.h starNee): the camera samples the emitters through the
	//  PSF's tail, beyond STAR_CORE lambda / D
	bool      stars = false;
	// mrt-92: veiling glare (camera_optics.h glareScatter): the share of camera samples
	//  the optics scatter into the PSF's wings (0 = off); glareNee: the emitters seen
	//  through the wings are also sampled (next-event estimation, balance heuristic)
	double    glareF = 0;
	bool      glareNee = false;
	// mrt-198 (film_psf.h): the lens's diffraction on the finished picture, lambda N in
	//  pixels per nm of lambda (the view's pixels: --develop keeps it for a crop), the
	//  f-number it is at and where that came from
	double    filmPxPerNm = 0, filmN = 0;
	const char* filmFrom = "";
};
static const double STAR_CORE = optics::STAR_CORE;
static Camera cam;
static TracedLens tracedLens;	// cam.traced
static PsfTable   psfTable;		// cam.diffract
// mrt-186 `glare_wavelengths`: its running sums (psfPixelDensity); empty: off
static std::vector<double> psfSums;
static int        psfBlades = -1;	// the table's blades and rotation, kept from frame to frame
static double     psfRot = 0;
static GlareTable glareTable;	// cam.glareF > 0, built once
// mrt-186 `glare_aimed` (glare_aim.h): the light by direction, from glareFirstPass; empty: off
static AimMap aimMap;
static uint64_t aimMaps = 0;			// how many were made: a thread keeps numbers of the last (samplePixel)
// a first pass's camera ray: where it went and what it found (samplePixel); null: a picture's sample
struct AimRay { bool outside = false, found = false; gmVector3 w; double light = 0.0, own = 0.0; };
static thread_local AimRay* aimRay = nullptr;

// mrt-76 noise-target sampling (see renderNoiseTarget): `noise_target T` in the frame
//  or --noise-target T; up to `max_samples` / --max-samples (default 1024)
// mrt-109: --lens-model thin|traced (-1: as the view says, `lens_model`)
static int        cliLensModel = -1;
static double     noiseTarget = 0.0;
static int        noiseMax = 1024;
static bool       noiseMode = false;

static double tracedFocus = 0.0;		// what the traced lens is focused at (<= 0: infinity)
static void cameraInit( void ){
	cam.numX = view.getNumXPixels();   cam.numY = view.getNumYPixels();
	cam.ru  = view.getVPu() / cam.numX;
	cam.rv  = view.getVPv() / cam.numY;
	// the viewport's lower-left corner: film point (x, y) in pixel units, pixel px
	//  covering [px, px + 1), aims at llu + x ru. (Until mrt-105 this was pixel 0's
	//  centre, so every sample landed half a pixel up and right; audit #29, t-dd4cb4)
	cam.llu = -(double)0.5 * view.getVPu();
	cam.llv = -(double)0.5 * view.getVPv();
	cam.wr  = -view.getFocalLength();
	cam.eye = view.getEye();
	cam.U = view.getVectorU();   cam.V = view.getVectorV();   cam.W = view.getVectorW();
	cam.aperture = view.getAperture();   cam.focusDist = view.getFocusDistance();
	cam.lens = view.getLens();
	cam.halfDiag = 0.5 * sqrt( view.getVPu() * view.getVPu() + view.getVPv() * view.getVPv() );
	cam.blades = view.getApertureBlades();   cam.bladeRot = view.getApertureRotation() * M_PI / 180.0;

	// mrt-76: the traced lens and diffraction
	TracedCameraSettings ts = view.getTraced();
	cam.traced = cam.diffract = cam.pickLambda = false;
	cam.filmScale = 1;  cam.diffD = 0;  cam.kPsf = 0;
	// mrt-109: the film fits the view's horizontal field (when no lens_film)
	ts.fitTanX = 0.5 * view.getVPu() / view.getFocalLength();
	// mrt-109: lens_model traced (the default): the thin lens and the image-space lens
	//  words become a traced lens chosen for the view (traced_camera.h autoTracedLens);
	//  lens_model thin / --lens-model thin keeps them as they were
	const int lensModel = cliLensModel >= 0 ? cliLensModel : ts.model;
	const bool autoLens = ts.lens.empty() && lensModel == 0 && ( cam.aperture > 0.0
		|| cam.lens.chromatic != 0.0 || cam.lens.vignette > 0.0 || cam.lens.naturalVignette > 0.0
		|| cam.lens.distortion != 0.0 || cam.lens.catEye > 0.0 );
	double focusDist = view.getFocusDistance();
	if( autoLens ){
		autoTracedLens( ts.fitTanX, view.getAspectRatio(), cam.aperture, ts );
		// a pinhole (only the image-space words): focused on the centre of interest
		if( cam.aperture <= 0.0 && focusDist <= 0.0 ) focusDist = ( view.getCoi() - view.getEye() ).length();
	}
	tracedFocus = focusDist;
	if( !ts.lens.empty() ){
		std::string err;
		auto t0 = std::chrono::steady_clock::now();
		if( !buildTracedLens( ts, focusDist, view.getAspectRatio(), cam.blades, cam.bladeRot, tracedLens, err ) )
			cerr << err << "; rendering without the lens" << endl;
		else{
			cam.traced = true;
			const optics::LensSystem& L = tracedLens.L;
			// the viewport (at the focal length) the lens's paraxial field fills: the
			//  pinhole directions ink lines and texture footprints aim by
			const double f = tracedLens.focalLength, vf = -cam.wr;
			const double vpu = 2.0 * vf * L.filmHalfX / f, vpv = 2.0 * vf * L.filmHalfY / f;
			cam.ru = vpu / cam.numX;   cam.rv = vpv / cam.numY;
			cam.llu = -0.5 * vpu;   cam.llv = -0.5 * vpv;	// the corner, as cameraInit
			cam.halfDiag = 0.5 * sqrt( vpu * vpu + vpv * vpv );
			cam.filmScale = f / vf;
			if( autoLens ){
				// the glass makes the colour, the falloff and the distortion: the amounts go
				if( cam.lens.chromatic != 0.0 || cam.lens.vignette > 0.0 || cam.lens.naturalVignette > 0.0
						|| cam.lens.distortion != 0.0 || cam.lens.catEye > 0.0 )
					cerr << "lens: traced by default; the amounts of chromatic_aberration, vignette, natural_vignette,"
						" lens_distortion and bokeh_cat_eye are ignored (the glass makes them; `lens_model thin`"
						" or --lens-model thin keeps the image-space versions)" << endl;
				cam.lens.chromatic = 0.0;   cam.lens.vignette = 0.0;   cam.lens.naturalVignette = 0.0;
			}
			else if( cam.lens.distortion != 0.0 || cam.lens.catEye > 0.0 || cam.aperture > 0.0 )
				cerr << "lens: lens_distortion, bokeh_cat_eye and aperture are ignored (the glass does them)" << endl;
			cam.lens.distortion = 0.0;   cam.lens.catEye = 0.0;   cam.aperture = 0.0;
			cam.pickLambda = true;
			cam.diffD = tracedLens.pupilDiameter;
			cerr << "lens: " << ts.lens << ( autoLens ? " (traced default for the thin lens; x" : "" );
			if( autoLens ) cerr << tracedLens.scale << ")";
			cerr << ", f " << f << " mm, f/" << tracedLens.fNumber << ", pupil " << tracedLens.pupilDiameter
				<< " mm, film " << 2.0 * L.filmHalfX << " x " << 2.0 * L.filmHalfY << " mm, field "
				<< tracedLens.fovX << " deg (view " << 2.0 * atan( ts.fitTanX ) * 180.0 / M_PI << "), focus "
				<< ( focusDist > 0.0 ? focusDist : INFINITY ) << " (" << ts.mmPerUnit
				<< " mm per unit; best focus, the film " << tracedLens.focusShift << " mm from the paraxial); set up in " << std::chrono::duration<double, std::milli>(
					std::chrono::steady_clock::now() - t0 ).count() << " ms" << endl;
		}
	}
	// mrt-92: `glare S` is the traced stars, i.e. diffraction (glare_image on: image-space)
	const BloomSettings& post = scene.settings.post;
	const bool tracedStars = post.glare > 0.0 && !post.glareImage;
	psfSums.clear();
	if( ts.diffraction || tracedStars ){
		if( !cam.traced && cam.aperture > 0.0 ) cam.diffD = 2.0 * cam.aperture * ts.mmPerUnit;
		if( cam.diffD <= 0.0 )
			cerr << ( ts.diffraction ? "diffraction: needs `lens` or an `aperture`; ignored"
				: "glare: the traced stars need `lens` or an `aperture` (or `glare_image on`); ignored" ) << endl;
		else{
			cam.diffract = cam.pickLambda = true;
			const int b = cam.blades >= 3 ? cam.blades : 0;
			if( b != psfBlades || cam.bladeRot != psfRot ){
				auto t0 = std::chrono::steady_clock::now();
				buildPsfTable( b, cam.bladeRot, psfTable );
				psfBlades = b;   psfRot = cam.bladeRot;
				cerr << "diffraction: the aperture's PSF in " << std::chrono::duration<double, std::milli>(
					std::chrono::steady_clock::now() - t0 ).count() << " ms" << endl;
			}
			// mrt-85: the PSF is drawn on the film (Goodman ch. 6: the image of a point is
			//  the pupil's Fraunhofer pattern, lambda / D wide in angle, so lambda / D x the
			//  film's distance per radian on the film)
			if( cam.traced ){
				// film mm per radian at the centre, from a ray 0.5 mm off the axis through the
				//  middle of its exit pupil bounds, at 550 nm
				optics::V3<double> o, d;
				double w;
				cam.kPsf = 0.0;
				if( optics::generateRay<double>( tracedLens.L, 0.5, 0.0, 0.5, 0.5, 550.0, o, d, w ) && d.z != 0.0 )
					cam.kPsf = 1e-6 / cam.diffD * 0.5 / fabs( atan2( d.x, -d.z ) );
				if( !( cam.kPsf > 0.0 ) || !std::isfinite( cam.kPsf ) ) cam.kPsf = 1e-6 / cam.diffD * tracedLens.focalLength;
			}
			else cam.kPsf = 1e-6 / cam.diffD * -cam.wr;
			// mrt-186: the point drawn in the pixel is averaged away, so nothing else may use it
			if( scene.settings.glareWavelengths ){
				const char* user = view.getFilmGrains().on() && !view.getFilmGrains().fromImage ? "film_grains"
					: cam.lens.distortion != 0.0 ? "lens_distortion" : cam.lens.catEye > 0.0 ? "bokeh_cat_eye" : nullptr;
				if( user ) cerr << "glare_wavelengths: ignored (" << user << " uses the sample's own point in the pixel)" << endl;
				else buildPsfSums( psfTable, psfSums );
			}
			cerr << "diffraction: pupil " << cam.diffD << " mm; lambda / D at 550 nm = "
				<< 550e-6 / cam.diffD << " rad, " << 550.0 * cam.kPsf << ( cam.traced ? " mm" : " units" )
				<< " on the film" << ( ts.diffraction ? "" : " (glare: traced stars)" ) << endl;
		}
	}
	// mrt-198 (film_psf.h): the lens's diffraction pattern for the finished picture, its
	//  size lambda N over the pixel's width. A lens: lambda / D on the film by the film's
	//  mm per radian at the focus (as kPsf above), so a close focus counts; the thin
	//  lens: D its pupil, the viewport at the focal length; a pinhole: f/8 (the lead's
	//  choice, mrt-198) or lens_fstop, on a 36 mm (or lens_film) wide film
	cam.filmPxPerNm = cam.filmN = 0.0;
	if( cam.traced ){
		const optics::LensSystem& L = tracedLens.L;
		optics::V3<double> o, d;
		double w, mmPerRad = 0.0;
		if( optics::generateRay<double>( L, 0.5, 0.0, 0.5, 0.5, 550.0, o, d, w ) && d.z != 0.0 )
			mmPerRad = 0.5 / fabs( atan2( d.x, -d.z ) );
		if( !( mmPerRad > 0.0 ) || !std::isfinite( mmPerRad ) ) mmPerRad = tracedLens.focalLength;
		cam.filmN = mmPerRad / tracedLens.pupilDiameter;
		cam.filmPxPerNm = 1e-6 * cam.filmN / ( 2.0 * L.filmHalfX / cam.numX );
		cam.filmFrom = "the lens";
	}
	else if( cam.aperture > 0.0 ){
		const double D = 2.0 * cam.aperture * ts.mmPerUnit;		// mm
		cam.filmPxPerNm = 1e-6 / D * -cam.wr / cam.ru;
		cam.filmN = cam.filmPxPerNm * 1e6 * 36.0 / cam.numX;	// as on a 36 mm film
		cam.filmFrom = "the thin lens's aperture (as on a 36 mm film)";
	}
	else{
		cam.filmN = ts.fstop > 0.0 ? ts.fstop : 8.0;
		cam.filmPxPerNm = 1e-6 * cam.filmN * cam.numX / ( ts.filmWidth > 0.0 ? ts.filmWidth : 36.0 );
		cam.filmFrom = ts.fstop > 0.0 ? "lens_fstop (a pinhole view)" : "a pinhole view: f/8";
	}

	// mrt-92: veiling glare, the optics' scatter PSF on each camera ray (bloom.h)
	cam.glareF = 0.0;
	if( post.bloom > 0.0 && !post.image ){
		if( glareTable.n == 0 ){
			buildGlareTable( glareTable );
			cerr << "bloom: the eye's scatter PSF (Vos 1984), wings " << glareTable.wingMass
				<< " of the light" << endl;
		}
		cam.glareF = std::min( post.bloomEye ? glareTable.wingMass : post.bloom, 1.0 );
		cerr << "bloom: traced veiling glare, " << cam.glareF << " of each pixel's light scattered"
			" by the eye's PSF wings (bloom_radius and bloom_threshold are image-space only)" << endl;
	}
}

// mrt-85, after the integrator, the emitters and the fog are set up: four wavelengths
//  per camera ray (hero-wavelength sampling; a spectral scene's path tracer follows
//  one, so there the camera keeps the one), and the stars' sampling
static void cameraSpectralInit( void ){
	cam.hero = cam.pickLambda && !( scene.isSpectralOn() && scene.settings.integrator == INTEGRATOR_PATH );
	cam.stars = cam.hero && cam.traced && cam.diffract && scene.settings.integrator == INTEGRATOR_PATH
		&& scene.starsSampled();
	cam.glareNee = cam.glareF > 0.0 && scene.settings.integrator == INTEGRATOR_PATH && scene.glareSampled()
		&& !scene.isSpectralOn();
	if( cam.glareF > 0.0 )
		cerr << "bloom: " << ( cam.glareNee ? "the lamps are also sampled through the wings (NEE + MIS)"
			: "camera rays only (not path, a spectral scene, fog or volumes, or no lamps to sample)" ) << endl;
	if( cam.diffract && cam.traced && !cam.stars && scene.settings.integrator == INTEGRATOR_PATH )
		cerr << "diffraction: the lamps are not sampled through the PSF (a spectral scene, fog or volumes, or no"
			" emissive surfaces): only camera rays find the stars" << endl;
}

// mrt-85: the stars (camera_optics.h starNee): one point on the emitters, the rear-plane
//  point uniform in the pixel point's exit pupil bounds, and for each wavelength the film
//  point whose ray reaches it; its PSF density in the tail over the draw's density
static gmVector3 starNee( const double* rect, double fx0, double fy0, const double* lams, const double* lbs, double u, double v, double time ){
	double e0, e1, e2, unused;
	if( pixSamp.stratify ){ stratified2D( DIM_STAR_A, 0, 1, e1, e2 );  stratified2D( DIM_STAR_B, 0, 1, e0, unused ); }
	else{ e0 = randDouble();  e1 = randDouble();  e2 = randDouble(); }
	gmVector3 y, ny, E;
	double pA;
	if( !scene.starEmitter( e0, e1, e2, y, ny, pA, E ) || !( pA > 0.0 ) ) return gmVector3();
	const optics::LensSystem& L = tracedLens.L;
	double area0;
	// mrt-186: with the pixel's averages, from the bounds of the pixel's middle (heroLens's wSkip)
	const bool box = !psfSums.empty();
	const optics::V3<double> pr = optics::sampleExitPupil<double>( L, box ? 0.5 * ( rect[0] + rect[2] ) : fx0,
		box ? 0.5 * ( rect[1] + rect[3] ) : fy0, u, v, area0 );
	auto V = []( const gmVector3& a ){ return optics::v3<double>( a[0], a[1], a[2] ); };
	optics::LensFrame<double> F;
	// relative to the eye (the GPU's float Newton keeps its precision far from the origin)
	F.eye = optics::v3<double>( 0, 0, 0 );  F.U = V( cam.U );  F.V = V( cam.V );  F.W = V( cam.W );
	F.unitsPerMm = 1.0 / L.mmPerUnit;  F.pupilZ = L.pupilZ;
	const optics::PsfView P = { psfTable.rowCdf.data(), psfTable.colCdf.data(), psfTable.n, psfTable.perUnit };
	gmVector3 out;
	for( int k = 0; k < optics::HERO_N; k++ ){
		double fx, fy, jac;
		optics::V3<double> ow, dw, o2, d2;
		if( !optics::solveFilmFor<double>( L, F, V( y - cam.eye ), V( ny ), pr.x, pr.y, lams[k], fx0, fy0, fx, fy, ow, dw, jac ) )
			continue;
		const double pd = optics::psfTail<double>( P, cam.kPsf, lams[k], STAR_CORE, fx0, fy0, fx, fy, box );
		if( !( pd > 0.0 ) ) continue;
		const optics::V3<double> pf = optics::v3<double>( fx, fy, 0.0 );
		if( !optics::traceFromFilm<double>( L, pf, optics::normalized( pr - pf ), lams[k], o2, d2 ) ) continue;
		const gmVector3 o = cam.eye + gmVector3( ow.x, ow.y, ow.z );
		gmVector3 wi = y - o;
		const double dist = wi.length();
		wi = wi / dist;
		if( !( -dot( ny, wi ) > 0.0 ) ) continue;		// the emitter's front only, as the camera ray sees it
		ray_t sr;
		sr.set_origin( o );   sr.set_dir( wi );
		if( scene.occluded( sr, 0.0, dist * ( 1.0 - 1e-6 ), time ) ) continue;
		const double w = pd * optics::filmWeight<double>( L, fx, fy, pr.x, pr.y ) * area0 / ( pA * jac ) / optics::HERO_N;
		out += gmVector3( E[0] * lbs[3 * k] * w, E[1] * lbs[3 * k + 1] * w, E[2] * lbs[3 * k + 2] * w );
	}
	return out;
}

static inline gmVector3 mul( const gmVector3& a, const gmVector3& b ){
	return gmVector3( a[0] * b[0], a[1] * b[1], a[2] * b[2] );
}

static inline optics::V3<double> v3d( const gmVector3& a ){ return optics::v3<double>( a[0], a[1], a[2] ); }

// mrt-186: the share of a pixel's samples that are far scattered rays (glare_aim.h aimFarShare)
static double aimShareOf( unsigned px, unsigned py, double Ff ){
	gmVector3 mid = ( cam.llu + ( px + 0.5 ) * cam.ru ) * cam.U + ( cam.llv + ( py + 0.5 ) * cam.rv ) * cam.V + cam.wr * cam.W;
	mid.normalize();
	return optics::aimFarShare<double>( aimMap.view(), glareTable.view(), v3d( mid ), Ff );
}

// mrt-92: the veiling glare's direct light. The glare is F x the PSF wings' integral of
//  the radiance about the camera ray's unscattered direction w0; its lamps are taken here,
//  on every sample, by two techniques under the balance heuristic (Veach's multi-sample
//  form): GLARE_RAYS directions from the wings (density g each) that find a lamp
//  (Scene::glareLampSeen), and one point on the lamps seen from o (Scene::glareLamp,
//  pNee per steradian). Each lamp found adds F g Le / ( GLARE_RAYS g + pNee ). A
//  scattered camera ray leaves the lamps it hits directly (tracePath's camDirect) to this.
static gmVector3 glareDirect( const gmVector3& o, const gmVector3& w0, double lambda, double time ){
	const optics::GlareView G = glareTable.view();
	const optics::V3<double> w0d = v3d( w0 );
	const double M = optics::GLARE_RAYS;
	gmVector3 sum;
	// one point on the lamps
	double e0, e1, e2, unused;
	if( pixSamp.stratify ){ stratified2D( DIM_GLARE_A, 0, 1, e1, e2 );  stratified2D( DIM_GLARE_B, 0, 1, e0, unused ); }
	else{ e0 = randDouble();  e1 = randDouble();  e2 = randDouble(); }
	gmVector3 y, Le;
	double pNee;
	if( scene.glareLamp( o, lambda, e0, e1, e2, y, pNee, Le ) && pNee > 0.0 ){
		gmVector3 wi = y - o;
		const double dist = wi.length();
		wi = wi / dist;
		const double g = optics::glarePdf<double>( G, optics::glareHav<double>( w0d, v3d( wi ) ) );
		if( g > 0.0 ){
			ray_t sr;
			sr.set_origin( o );   sr.set_dir( wi );
			if( !scene.occluded( sr, 0.0, dist * ( 1.0 - 1e-6 ), time ) )
				sum += Le * ( cam.glareF * g / ( M * g + pNee ) );
		}
	}
	// the lamp rays
	for( int j = 0; j < optics::GLARE_RAYS; j++ ){
		double u, v, g;
		// mrt-186, with glare_aimed: spread evenly over all of the pixel's lamp rays
		if( pixSamp.stratify && aimMap.on() ) stratified2D( DIM_GLARE_RAYS, j, optics::GLARE_RAYS, u, v );
		else{ u = randDouble();  v = randDouble(); }
		const optics::V3<double> w = optics::glareScatter<double>( G, w0d, u, v, g );
		if( !( g > 0.0 ) ) continue;
		double pW;
		if( scene.glareLampSeen( o, gmVector3( w.x, w.y, w.z ), lambda, time, Le, pW ) )
			sum += Le * ( cam.glareF * g / ( M * g + pW ) );
	}
	return sum;
}

// A point on the lens, as (right, up) offsets in units of the aperture radius: uniform
// over the disc, or over a regular polygon with `blades` sides (a random triangle of
// the fan around the centre, then a uniform point in it).
static void lensPoint( double& lx, double& ly ){
	if( cam.blades >= 3 ){
		const double a = 2.0 * M_PI / cam.blades;
		int k = std::min( (int)( randDouble() * cam.blades ), cam.blades - 1 );
		double a0 = cam.bladeRot + k * a, a1 = a0 + a;
		double r1 = sqrt( randDouble() ), r2 = randDouble();
		double w0 = r1 * ( 1.0 - r2 ), w1 = r1 * r2;		// weights of the two corners; the centre has the rest
		lx = w0 * cos( a0 ) + w1 * cos( a1 );
		ly = w0 * sin( a0 ) + w1 * sin( a1 );
	}else{
		double r = sqrt( randDouble() ), th = 2.0 * M_PI * randDouble();
		lx = r * cos( th );   ly = r * sin( th );
	}
}

// The same, from this sample's stratified point (sampler.h): the pixel's samples
// cover the lens evenly. A polygon takes the fan triangle from the first coordinate
// and stretches what is left of it back over [0,1).
static void lensPointStratified( double& lx, double& ly ){
	double u, v;
	stratified2D( DIM_LENS, 0, 1, u, v );
	if( cam.blades >= 3 ){
		const double a = 2.0 * M_PI / cam.blades;
		double fu = u * cam.blades;
		int k = std::min( (int)fu, cam.blades - 1 );
		u = fu - k;
		double a0 = cam.bladeRot + k * a, a1 = a0 + a;
		double r1 = sqrt( u ), r2 = v;
		double w0 = r1 * ( 1.0 - r2 ), w1 = r1 * r2;
		lx = w0 * cos( a0 ) + w1 * cos( a1 );
		ly = w0 * sin( a0 ) + w1 * sin( a1 );
	}else
		concentricDisc( u, v, lx, ly );
}

static double sceneNoiseTarget = 0.0;	// the frame's `noise_target`
static int    sceneNoiseMax = 0;		// the frame's `max_samples`

/*****************************************************************************/
/*****************************************************************************/
static void frame_read( istream& ins )
{
    string cmd;    // Buffer to hold each command

    // Loop and read until we reach the end of the frame construct
    while( !ins.eof() ) {
		ins >> cmd;
		
		// Skip a comment line; ignore input until end-of-line
		if( cmd == "#" ) { ins.ignore( numeric_limits<int>::max(), '\n' ); }
		// Skip a beginning frame tag
		else if( cmd == FRAME_TAG1 ) { }
		// Read in a view block
	    else if( cmd == view.begin_tag() )  { view.read( ins ); }
		// Read in the scene block
		else if( cmd == scene.begin_tag() ) { scene.read(ins); }
		// `denoise on|off`: denoise this image (--denoise / --no-denoise win)
		else if( cmd == "denoise" ) {
			string v;  ins >> v;
			if( v == "on" || v == "1" )			sceneDenoise = true;
			else if( v == "off" || v == "0" )	sceneDenoise = false;
			else cerr << "denoise: on or off, not '" << v << "'" << endl;
		}
		// `noise_target T` and `max_samples M` (mrt-76): sample each pixel until its noise is under T
		else if( cmd == "noise_target" ) { ins >> sceneNoiseTarget; }
		else if( cmd == "max_samples" )  { ins >> sceneNoiseMax; }
		// integrator / max_bounces / tonemap / exposure, also allowed in the frame
		else if( readRenderSetting( cmd, ins, scene.settings ) ) {}
		// Read in the thread options
		else if( cmd == "") {

		}
	}
}


// frame_read through a line counter, so parse warnings name the scene line
static void readCounted( istream& in ){
	LineCountingBuf lineCounter( in.rdbuf() );
	std::streambuf* original = in.rdbuf( &lineCounter );
	sceneLineCounter() = &lineCounter;
	frame_read( in );
	sceneLineCounter() = nullptr;
	in.rdbuf( original );
}
static void readPicture( std::istringstream& in, const std::string& text ){
	in.clear();
	in.str( text );
	readCounted( in );
}

// mray --sequence: the last picture's surfaces, out of the scene while the next one is
//  read, with what tells whether that one has the same: their part of the scene file
//  (scene_text.h), the files they were read from (file_stamp.h), and whether bumps were
//  made into relief. accel (CPU): the tree over them.
struct KeptSurfaces {
	bool valid = false;
	std::string text;
	filestamp::Stamps files;
	bool reliefBump = false;
	std::list<surface_t*> surfaces;
	std::vector<surface_t*> replaced;
	Accel* accel = NULL;
	void free( void ){
		delete accel;
		accel = NULL;
		for( surface_t* s : surfaces ) delete s;
		for( surface_t* s : replaced ) delete s;
		surfaces.clear();
		replaced.clear();
		valid = false;
	}
};

// Each pixel takes nSqrd samples: one in each cell of an n x n grid (jittered
// inside the cell), and each at its own slice of the shutter time. The slices are
// a random permutation of 0..nSqrd-1 per pixel, so that the samples together cover the
// whole shutter interval. When adaptive, the first baseCount samples are in one random
// cell from each quadrant of the grid (gpu/shared/pixel_plan.h, the GPU's too), so that
// they differ from pixel to pixel (neighbours must not all miss the same thin feature).
// All of it comes from the stream of sd (the pixel's seed; the adaptive pilot's is
// pilotSeed), so a plan is repeatable.
static void samplePlan( unsigned px, unsigned py, int k, int& cell, int& slice, uint64_t sd = seed ){
	rngSeed( sd, (uint64_t)py * cam.numX + px, 0 );
	mrt::pixelPlan( n, k, adaptive, []{ return rngNext(); }, cell, slice );
}

// Ink lines (mrt-72, `edge_pixels W` in a material): after Choudhury & Parker,
// "Ray Tracing NPR-Style Feature Lines" (NPAR 2009). A camera sample whose first hit
// is on such a material also sends a stencil of 8 rays from the same lens point at
// the same time, aimed W pixels away on a ring around the sample's image point. The
// sample is ink (the material's `edge_color`) if a stencil ray
//   - misses (a silhouette against the background);
//   - hits any surface behind the sample's tangent plane by more than `edge_depth`
//     x the sample's distance (a silhouette over something farther, the object's
//     own body included: drawn on the near side);
//   - hits another object that draws no ink lines and lies in front by more than
//     that gap (it covers this one; a decal lying on the surface gets no line);
//   - hits another ink object where the two meet (neither behind the other: an
//     intersection or contact line), drawn by the one listed first in the scene;
//   - with `edge_crease DEG`: hits the same object where the normals differ by more
//     than DEG, and the sample's side faces the eye less (one side of the crease).
// The width is the ring's radius, constant on screen; each sample decides alone,
// so the pixel's samples antialias the line. Both integrators; the GPU does the
// same in programs.cu (inkSample). No such material: none of this runs.
static bool inkAny = false;		// this frame has a material with `edge_pixels`
static std::unordered_map<const surface_t*, int> inkOrder;	// the scene's surface order
static int inkIndex( const surface_t* s ){
	auto it = inkOrder.find( s );
	return it == inkOrder.end() ? INT_MAX : it->second;
}

// the pinhole direction through image point (xx, yy), as samplePixel aims its ray
static gmVector3 pinholeDirAt( double xx, double yy ){
	double u2 = cam.llu + xx * cam.ru, v2 = cam.llv + yy * cam.rv;
	if( cam.lens.distortion != 0.0 ){
		const double gx = u2 / cam.halfDiag,  gy = v2 / cam.halfDiag;
		const double s = 1.0 + cam.lens.distortion * ( gx*gx + gy*gy );
		u2 *= s;   v2 *= s;
	}
	return u2*cam.U + v2*cam.V + cam.wr*cam.W;
}

// true if the camera sample at image point (x, y), leaving o along d at `time`, is
//  ink; c is then its colour (decoded from sRGB when path traced and tone mapped)
static bool inkSample( double x, double y, const gmVector3& o, gmVector3 d, double time, gmVector3& c ){
	const double inf = std::numeric_limits<double>::infinity();
	d.normalize();
	ray_t r;
	r.set_origin( o );   r.set_dir( d );
	hit_t h;
	surface_t* s = scene.checkIntersections( r, 0, inf, h, time );
	if( !s ) return false;
	material* m = s->getMaterial();
	if( !m->hasInkLines() ) return false;
	const double tc = h.getT();
	const gmVector3 pc = o + d * tc;
	gmVector3 nc = h.getNormal();
	if( nc.length() > 0.0 ) nc.normalize();
	if( dot( nc, d ) > 0.0 ) nc = -nc;
	const double w = m->getInkPixels(), creaseCos = m->getInkCreaseCos(), gap = m->getInkDepth() * tc;
	bool edge = false;
	for( int i = 0; i < 8 && !edge; i++ ){
		const double a = i * ( M_PI / 4.0 );
		gmVector3 di = pinholeDirAt( x + w * cos( a ), y + w * sin( a ) );
		if( cam.traced ){			// the traced lens: the sample's ray, turned as the pinhole's would be
			gmVector3 p0 = pinholeDirAt( x, y );
			p0.normalize();   di.normalize();
			di = d + di - p0;
		}
		else if( cam.aperture > 0 )	// thin lens: through the same focus-plane point's ring
			di = ( cam.eye + di * ( cam.focusDist / cam.wr * -1.0 ) ) - o;
		di.normalize();
		ray_t ri;
		ri.set_origin( o );   ri.set_dir( di );
		hit_t hi;
		surface_t* si = scene.checkIntersections( ri, 0, inf, hi, time );
		if( !si ){ edge = true;  break; }
		const gmVector3 pi = o + di * hi.getT();
		const double above = dot( nc, pi - pc );	// < 0: behind the tangent plane
		if( above < -gap ){ edge = true;  break; }
		if( si != s ){
			if( !si->getMaterial()->hasInkLines() ? above > gap : above <= gap && inkIndex( s ) < inkIndex( si ) )
				edge = true;
			continue;
		}
		if( creaseCos >= -1.0 ){
			gmVector3 ni = hi.getNormal();
			if( ni.length() > 0.0 ) ni.normalize();
			if( dot( ni, di ) > 0.0 ) ni = -ni;
			if( dot( nc, ni ) < creaseCos && fabs( dot( nc, d ) ) < fabs( dot( ni, di ) ) ) edge = true;
		}
	}
	if( !edge ) return false;
	c = m->getEdgeColor();
	c.clamp( 0.0, 1.0 );
	pixSamp.hit = true;   pixSamp.ink = true;
	pixSamp.albedo = c;   pixSamp.normal = nc;
	if( scene.settings.integrator == INTEGRATOR_PATH && scene.settings.tonemap != TONEMAP_NONE )
		c = tonemap::srgbDecode( c );
	return true;
}

// mrt-186: a first pass's ray, from the lens as a picture's sample leaves it. Outside: turned by
//  a draw from the pattern, and only if that is out of the frame. Its light is what a scattered
//  ray would bring there: without the lamps it hits, where glareDirect has them.
static void aimSample( ray_t& r, double time, double lambda, const gmVector3& lbeta ){
	gmVector3 w = r.get_dir();
	w.normalize();
	if( aimRay->outside ){
		double g;
		const double u = randDouble(), v = randDouble();
		const optics::V3<double> d = optics::glareScatter<double>( glareTable.view(), v3d( w ), u, v, g );
		w = gmVector3( d.x, d.y, d.z );
		const double z = dot( w, cam.W ) / cam.wr;
		if( z > 0.0 ){
			const double x = ( dot( w, cam.U ) / z - cam.llu ) / cam.ru, y = ( dot( w, cam.V ) / z - cam.llv ) / cam.rv;
			if( x >= 0.0 && x < cam.numX && y >= 0.0 && y < cam.numY ) return;
		}
		r.set_dir( w );
		r.diff.valid = false;
	}
	const gmVector3 one( 1, 1, 1 );
	gmVector3 pre, direct;
	double dPdf = 0.0;
	gmVector3 c = !cam.pickLambda ? scene.tracePath( r, time, 0.0, nullptr, nullptr, &direct, &dPdf )
		: cam.hero ? scene.tracePath( r, time, lambda, &one, &pre, &direct, &dPdf )
		: scene.tracePath( r, time, lambda, &lbeta );
	aimRay->own = std::max( c[0], std::max( c[1], c[2] ) );
	if( cam.glareNee ) c = c - direct;
	aimRay->w = w;
	aimRay->light = std::max( c[0], std::max( c[1], c[2] ) );
	aimRay->found = true;
}

// Sample number k of a pixel: cell `cell` of the n x n grid, shutter slice `slice`.
static gmVector3 samplePixel( unsigned px, unsigned py, int cell, int slice, int k, uint64_t sd = seed ){
	// every sample draws from its own stream, so the image does not depend on
	// which thread rendered it, or in what order
	rngSeed( sd, (uint64_t)py * cam.numX + px, (uint64_t)k + 1 );

	// the camera ray's first hit: stratified across the pixel, AOVs noted
	pixSamp.stratify = stratify;
	pixSamp.even = scene.settings.evenLightSamples;
	pixSamp.primary = true;
	pixSamp.seed = sd;   pixSamp.pixel = (uint64_t)py * cam.numX + px;
	// mrt-197 (blocks.h): where counts differ by block the pixel has `own` samples, not n x n: no grid of cells
	//  fits them, so its points on the film and in time are the noise target's, of a sequence of any length
	const int own = scene.byBlock.on ? scene.byBlock.at( pixSamp.pixel ) : 0;
	pixSamp.k = k;   pixSamp.count = noiseMode ? noiseMax : own ? own : nSqrd;
	pixSamp.hit = false;   pixSamp.ink = false;
	pixSamp.albedo = scene.getBGColor();   pixSamp.normal = gmVector3();

	double x, y;
	if( noiseMode || own ){		// noise-target sampling: the sub-pixel point from its own Sobol dimension
		double u, v;
		if( stratify ) stratified2D( DIM_PIXEL, 0, 1, u, v );
		else{ u = randDouble();  v = randDouble(); }
		x = px + u;   y = py + v;
	}
	else{
		int ui = cell / n, vi = cell % n;
		x = (double)px + ui * sampling_size + randDouble() * sampling_size;
		y = (double)py + vi * sampling_size + randDouble() * sampling_size;
	}

	pixSamp.filmX = x;   pixSamp.filmY = y;
	double ur = cam.llu + x * cam.ru,
		   vr = cam.llv + y * cam.rv;

	// where this pixel is in the frame (length 1 at the corners)
	const double fx = ur / cam.halfDiag,  fy = vr / cam.halfDiag;
	if( cam.lens.distortion != 0.0 ){
		const double s = 1.0 + cam.lens.distortion * ( fx*fx + fy*fy );
		ur *= s;   vr *= s;
	}

	ray_t thisRay;
	thisRay.set_origin( cam.eye );
	thisRay.set_dir( ur*cam.U + vr*cam.V + cam.wr*cam.W );

	// the time at which to render a surface hit by this ray
	const double jitter = randDouble();
	double time = ( jitter + slice ) / nSqrd;
	// path mode: the shutter time from the Sobol sampler, so any 2^m samples from a
	// multiple of 2^m (the adaptive pass's first 4 too) cover the whole shutter
	if( stratify && scene.settings.integrator == INTEGRATOR_PATH && nSqrd > 1 )
		time = shutterTimeStratified( jitter );
	if( noiseMode || own ) time = stratify ? shutterTimeStratified( jitter ) : jitter;

	// mrt-76: the camera picks the ray's wavelength (traced lens, diffraction).
	//  mrt-85: four of them, the hero's u rotated by quarters (camera_optics.h)
	double lambda = 0.0, camWeight = 1.0;
	gmVector3 lbeta( 1, 1, 1 ), wHero( 1, 1, 1 ), wMis( 1, 1, 1 ), wSkip, stars;
	double lams[optics::HERO_N], lbs[3 * optics::HERO_N];
	// mrt-102: a spectral scene's path lanes, each wavelength's share of wMis (heroLens's
	//  wLane); used only with spectral lanes, else the hero alone as before
	const bool camLanes = cam.pickLambda && !cam.hero && scene.spectralLanes() > 1;
	double wLane[optics::HERO_N] = { 0, 0, 0, 0 };
	if( cam.pickLambda ){
		double u, v;
		if( stratify ){
			stratified2D( DIM_CAMLAMBDA, 0, 1, u, v );
			// mrt-106: the path lanes' offset stratified (camera_optics.h heroStratU)
			if( camLanes ) u = optics::heroStratU( u, v );
		}
		else u = randDouble();
		lambda = scene.cameraWavelength( u, lbeta );
		for( int k = 0; k < optics::HERO_N; k++ ){
			gmVector3 f = lbeta;
			lams[k] = k == 0 ? lambda : scene.cameraWavelength( optics::heroU( u, k ), f );
			for( int c = 0; c < 3; c++ ) lbs[3 * k + c] = f[c];
		}
	}
	// mrt-92: veiling glare (bloom.h): is this sample scattered by the optics (with
	//  probability glareF), and if so the wings' angle and azimuth. Drawn only with
	//  glare, so other scenes draw exactly the numbers they did.
	bool glScat = false;
	double glU = 0.0, glV = 0.0;
	bool glFar = false;
	double glW = 1.0, aimM = 0.0;		// glare_aimed: this sample's weight
	int aimBin = 0;
	if( cam.glareF > 0.0 && !aimRay ){
		double uSel;
		if( stratify ) stratified2D( DIM_GLARE, 0, 1, uSel, glV );
		else{ uSel = randDouble();  glV = randDouble(); }
		if( !aimMap.on() ){
			glScat = uSel < cam.glareF;
			if( glScat ) glU = uSel / cam.glareF;
		}
		else{			// mrt-186 (glare_aim.h): far with chance Pf, else near or not at all
			aimBin = optics::aimNearBin( glareTable.view() );
			aimM = glareTable.cdf[aimBin];
			const double Ff = cam.glareF * ( 1.0 - aimM );
			static thread_local uint64_t ofMap = 0, ofPixel = 0;		// the share kept from the pixel's last sample
			static thread_local double Pf = 0.0;
			if( ofMap != aimMaps || ofPixel != pixSamp.pixel ){
				Pf = aimShareOf( px, py, Ff );
				ofMap = aimMaps;  ofPixel = pixSamp.pixel;
			}
			glFar = uSel < Pf;
			glW = glFar ? Ff / Pf : ( 1.0 - Ff ) / ( 1.0 - Pf );
			if( glFar ) glU = uSel / Pf;
			else glU = ( uSel - Pf ) / ( 1.0 - Pf ) * ( 1.0 - Ff ) / cam.glareF;		// [0, m): near, by the pattern's own table
			glScat = glFar || glU < aimM;
		}
	}
	// the stars' camera-side sampling is for unscattered samples only (a scattered
	//  sample's camera ray takes the whole PSF itself)
	const bool starsHere = cam.stars && !glScat && !aimRay;
	double su = 0.0, sv = 0.0;		// the diffraction draw
	if( cam.diffract ){
		if( stratify ) stratified2D( DIM_DIFFRACT, 0, 1, su, sv );
		else{ su = randDouble();  sv = randDouble(); }
	}
	const optics::PsfView psfView = { psfTable.rowCdf.data(), psfTable.colCdf.data(), psfTable.n, psfTable.perUnit };
	// the traced lens: from the film point through the glass (camera_optics.h heroLens)
	if( cam.traced ){
		double u, v;
		if( stratify ) pupilStratified( u, v );
		else{ u = randDouble();  v = randDouble(); }
		// the pixel on the film (mm; the film is the image turned over)
		const double ur0 = cam.llu + px * cam.ru, vr0 = cam.llv + py * cam.rv;
		const double rect[4] = { -( ur0 + cam.ru ) * cam.filmScale, -( vr0 + cam.rv ) * cam.filmScale,
			-ur0 * cam.filmScale, -vr0 * cam.filmScale };
		optics::V3<double> lo, ld;
		double wh[3], wm[3], ws[3];
		const double fx0 = -ur * cam.filmScale, fy0 = -vr * cam.filmScale;
		// the stars first: they don't depend on the camera ray getting through
		if( starsHere ) stars = starNee( rect, fx0, fy0, lams, lbs, u, v, time );
		if( !optics::heroLens<double>( tracedLens.L, cam.diffract ? &psfView : nullptr, cam.kPsf,
				fx0, fy0, rect, lams, lbs, u, v, su, sv, lo, ld, camWeight, wh, wm, starsHere ? STAR_CORE : 0.0, ws,
				camLanes ? wLane : nullptr, psfSums.empty() ? nullptr : psfSums.data() ) )
			return stars * glW;	// the lens blocks it: vignetting
		wHero = gmVector3( wh[0], wh[1], wh[2] );   wMis = gmVector3( wm[0], wm[1], wm[2] );
		if( starsHere ) wSkip = gmVector3( ws[0], ws[1], ws[2] );
		const double s = 1.0 / tracedLens.L.mmPerUnit, zp = tracedLens.L.pupilZ;
		// lens space: x, y as U, V; -z is forward (-W); the entrance pupil is the eye
		thisRay.set_origin( cam.eye + ( cam.U * lo.x + cam.V * lo.y + cam.W * ( lo.z - zp ) ) * s );
		thisRay.set_dir( cam.U * ld.x + cam.V * ld.y + cam.W * ld.z );
	}
	// diffraction with the thin lens (mrt-76, mrt-85): the image point moves by a draw from
	//  the aperture's pattern on the film, before the lens
	else if( cam.diffract ){
		double dx, dy, wh[3], wm[3];
		const double ur0 = cam.llu + px * cam.ru, vr0 = cam.llv + py * cam.rv;
		const double rect[4] = { ur0, vr0, ur0 + cam.ru, vr0 + cam.rv };
		optics::heroPsf<double>( psfView, cam.kPsf, lams, lbs, su, sv, dx, dy, wh, wm, camLanes ? wLane : nullptr,
			psfSums.empty() ? nullptr : psfSums.data(), rect, ur, vr );
		wHero = gmVector3( wh[0], wh[1], wh[2] );   wMis = gmVector3( wm[0], wm[1], wm[2] );
		thisRay.set_dir( ( ur + dx )*cam.U + ( vr + dy )*cam.V + cam.wr*cam.W );
	}
	else if( cam.pickLambda ) wHero = wMis = lbeta;

	// thin lens: leave from a random point of the lens, aimed at where the pinhole ray
	// meets the focus plane, so that plane stays sharp and everything else blurs. Drawn
	// after the time, so scenes without an aperture draw exactly the numbers they always did.
	if( !cam.traced && cam.aperture > 0 ){
		double lx, ly;
		if( stratify ) lensPointStratified( lx, ly );
		else           lensPoint( lx, ly );
		// cat's eye: the point must also pass the barrel, a circle shifted toward the
		// pixel's side; redrawn until it does (shape only: darkening is `vignette`'s)
		if( cam.lens.catEye > 0.0 ){
			const double ox = cam.lens.catEye * fx,  oy = cam.lens.catEye * fy;
			int tries = 0;
			while( ( lx-ox )*( lx-ox ) + ( ly-oy )*( ly-oy ) > 1.0 ){
				if( ++tries > 32 ){ lx = 0.5 * ox;  ly = 0.5 * oy;  break; }
				lensPoint( lx, ly );
			}
		}
		gmVector3 focusPt = cam.eye + thisRay.get_dir() * ( cam.focusDist / cam.wr * -1.0 );
		gmVector3 o = cam.eye + ( lx * cam.aperture ) * cam.U + ( ly * cam.aperture ) * cam.V;
		thisRay.set_origin( o );
		thisRay.set_dir( focusPt - o );
	}

	// texture filtering (texfilter.h): the rays max(1/8, 1/n) pixel over in x and y
	//  (pbrt-v4's camera ray differentials, scaled by max(1/8, 1/sqrt(spp))), from
	//  the same lens point, aimed as this pixel position's ray is
	if( texfilter::enabled ){
		const double ds = std::max( 0.125, sampling_size );
		auto pinholeDir = [&]( double xx, double yy ){
			double u2 = cam.llu + xx * cam.ru, v2 = cam.llv + yy * cam.rv;
			if( cam.lens.distortion != 0.0 ){
				const double gx = u2 / cam.halfDiag,  gy = v2 / cam.halfDiag;
				const double s = 1.0 + cam.lens.distortion * ( gx*gx + gy*gy );
				u2 *= s;   v2 *= s;
			}
			return u2*cam.U + v2*cam.V + cam.wr*cam.W;
		};
		const gmVector3 o = thisRay.get_origin();
		gmVector3 dUnit = thisRay.get_dir(), p0 = pinholeDir( x, y );
		dUnit.normalize();   p0.normalize();
		auto aimed = [&]( gmVector3 pd ){
			if( cam.traced ){ pd.normalize();  return dUnit + pd - p0; }
			if( cam.aperture <= 0 ) return pd;
			return ( cam.eye + pd * ( cam.focusDist / cam.wr * -1.0 ) ) - o;
		};
		thisRay.diff.ox = thisRay.diff.oy = o;
		thisRay.diff.dx = aimed( pinholeDir( x + ds, y ) );
		thisRay.diff.dy = aimed( pinholeDir( x, y + ds ) );
		thisRay.diff.valid = true;
	}

	// mrt-186, the first pass of `glare_aimed`: only how bright the scene is that way
	if( aimRay ){
		aimSample( thisRay, time, lambda, lbeta );
		return gmVector3();
	}

	// ink lines (mrt-72): an ink sample is the line's colour, nothing else
	if( inkAny ){
		gmVector3 c;
		if( inkSample( x, y, thisRay.get_origin(), thisRay.get_dir(), time, c ) ) return c;
	}

	// mrt-92: veiling glare. The ray leaving the optics into the scene turns by a draw
	//  from the scatter PSF's wings (camera_optics.h glareScatter), its differentials
	//  with it; and the lamps seen through the wings are taken from w0 (glareDirect)
	gmVector3 glNee;
	if( cam.glareF > 0.0 ){
		gmVector3 w0 = thisRay.get_dir();
		w0.normalize();
		if( cam.glareNee ) glNee = glareDirect( thisRay.get_origin(), w0, cam.hero ? lambda : 0.0, time );
		if( glScat ){
			double pg;
			optics::V3<double> w;
			if( glFar ){
				double wa;
				w = optics::aimScatter<double>( aimMap.view(), glareTable.view(), v3d( w0 ), glU, glV, aimBin, aimM, wa );
				glW *= wa;
				if( !( glW > 0.0 ) ) return mul( wMis, glNee );
			}
			else w = optics::glareScatter<double>( glareTable.view(), v3d( w0 ), glU, glV, pg );
			const gmVector3 wg( w.x, w.y, w.z );
			thisRay.set_dir( wg );
			if( thisRay.diff.valid ){
				auto turn = [&]( const gmVector3& a ){
					const optics::V3<double> r = optics::glareTurn<double>( v3d( w0 ), w, v3d( a ) );
					return gmVector3( r.x, r.y, r.z );
				};
				thisRay.diff.dx = turn( thisRay.diff.dx );
				thisRay.diff.dy = turn( thisRay.diff.dy );
			}
		}
	}
	// a scattered camera ray leaves the lamps it hits directly to glareDirect
	const bool glMis = glScat && cam.glareNee;

	if( cam.pickLambda ){
		const bool path = scene.settings.integrator == INTEGRATOR_PATH;
		if( !cam.hero ){		// a spectral scene: the hero alone, its throughput spectral.h's
			// mrt-102: or its four wavelengths as path lanes, lane k's contribution weight
			//  wLane[k] / camWeight (camWeight stays outside), so the lanes' sum is wMis's
			//  estimator, and after a lane-ending event the hero alone (weight 1) is wHero's
			if( camLanes && camWeight > 0.0 && ( wLane[1] > 0.0 || wLane[2] > 0.0 || wLane[3] > 0.0 ) ){
				PathLanes pl;
				pl.n = optics::HERO_N;
				for( int k = 0; k < pl.n; k++ ){
					pl.lam[k] = lams[k];
					pl.beta[k] = gmVector3( lbs[3 * k], lbs[3 * k + 1], lbs[3 * k + 2] );
					pl.cw[k] = wLane[k] / camWeight;
				}
				return scene.tracePath( thisRay, time, lambda, &lbeta, nullptr, nullptr, nullptr, &pl ) * ( camWeight * glW );
			}
			return scene.tracePath( thisRay, time, lambda, &lbeta ) * ( camWeight * glW );
		}
		// mrt-85: radiance the four wavelengths share takes wMis, what only the hero's
		//  path could carry (after a dispersive glass) wHero
		if( path ){
			const gmVector3 one( 1, 1, 1 );
			gmVector3 pre, direct;
			double dPdf = 0.0;
			const gmVector3 c = scene.tracePath( thisRay, time, lambda, &one, &pre,
					starsHere || glMis ? &direct : nullptr, glMis ? &dPdf : nullptr );
			if( glMis )		// (a non-null dPdf has tracePath report the traced lights too)
				return mul( wMis, ( pre - direct ) * glW + glNee ) + mul( wHero, c - pre ) * glW;
			return mul( wMis, pre * glW + glNee ) - mul( wSkip, direct ) * glW + mul( wHero, c - pre ) * glW + stars * glW;
		}
		return mul( wMis, castRay( thisRay, 0, std::numeric_limits<double>::infinity(), time, 0 ) );
	}
	if( scene.settings.integrator == INTEGRATOR_PATH ){
		if( glMis ){
			gmVector3 direct;
			double dPdf = 0.0;
			const gmVector3 c = scene.tracePath( thisRay, time, 0.0, nullptr, nullptr, &direct, &dPdf );
			return ( c - direct ) * glW + glNee;
		}
		return scene.tracePath( thisRay, time ) * glW + glNee;
	}
	return castRay( thisRay, 0, std::numeric_limits<double>::infinity(), time, 0 );
}

// Adaptive needs n >= 3 (for n <= 2 there are no more than BASE_SAMPLES samples to save).
static void initBaseCount( void ){
	adaptive = adaptive && nSqrd > BASE_SAMPLES;
	baseCount = adaptive ? BASE_SAMPLES : nSqrd;
}

// film_grains (mrt-96, film_grains.h): every camera sample is also kept by where it
//  hit the film, for the grains it lands on
static FilmSamples filmSamples;
// mrt-121: the guiding passes' per-pixel sums and samples, kept in the frame (trainGuide)
static std::vector<gmVector3> guideSum;
static int guideN = 0;
static gmVector3 filmSample( unsigned px, unsigned py, int cell, int slice, int k ){
	const gmVector3 c = samplePixel( px, py, cell, slice, k );
	if( filmSamples.on() )
		filmSamples.add( cam.numX, px, py, pixSamp.filmX, pixSamp.filmY, c );
	return c;
}

static inline double maxDiff( const gmVector3& a, const gmVector3& b ){
	return std::max( { fabs( a[0]-b[0] ), fabs( a[1]-b[1] ), fabs( a[2]-b[2] ) } );
}

// Adaptive sampling is unbiased (mrt-104): the samples that decide whether a pixel
// is refined never enter its colour. "If a set of samples is both used to decide if
// more samples should be taken and is also added to the image, the end result is
// biased" (pbrt-v3 7.11 Further Reading, after Kirk and Arvo, "Unbiased Sampling
// Techniques for Image Synthesis", SIGGRAPH 1991). Before, a pixel whose first 4
// samples all missed a rare light (all 0, so they agreed) kept 0, and spectral
// metamers read 0.43x of fixed sampling (audit #7). Now pass 1 takes BASE_SAMPLES
// pilot samples from an independent stream (pilotSeed: its own cells, jitter and
// Sobol scramble) and only decides; pass 2 takes the pixel's estimate from its own
// stream: all n x n samples where refined, else the first BASE_SAMPLES of its plan
// (one per quadrant of the cell grid, weighted by the quadrant's area, which differs
// for an odd n). The estimate is independent of the decision, so either way its
// mean is the pixel's. The cost is BASE_SAMPLES more samples per pixel.
static inline uint64_t pilotSeed( void ){ return seed ^ 0xA5A1C0DE5EEDF00DULL; }

// the share of the pixel that quadrant k (samplePlan's order: qx = k&1, qy = k>>1) covers,
// times 4: 1 for an even n
static inline double quadrantWeight( int k ){
	const int qx = k & 1, qy = k >> 1;
	const int sx = ( qx + 1 ) * n / 2 - qx * n / 2,  sy = ( qy + 1 ) * n / 2 - qy * n / 2;
	return 4.0 * sx * sy / (double)nSqrd;
}

// Pass 1: fixed sampling: every pixel takes all its nSqrd samples, done. Adaptive: the
// pilot, BASE_SAMPLES samples spread over the pixel; it is flagged if they disagree,
// and its pilot mean is kept for the neighbour test. Nothing of it reaches the image.
static void renderTile( int tile ){
	const int tilesX = ( cam.numX + TILE - 1 ) / TILE;
	const unsigned x0 = ( tile % tilesX ) * TILE,   y0 = ( tile / tilesX ) * TILE;
	const unsigned x1 = std::min( x0 + TILE, cam.numX ),   y1 = std::min( y0 + TILE, cam.numY );

	for( unsigned py = y0; py < y1; py++ ){
		for( unsigned px = x0; px < x1; px++ ){
			const size_t i = px + (size_t)py*cam.numX;
			if( adaptive ){
				const uint64_t ps = pilotSeed();
				gmVector3 sum, sq, lo, hi;
				for( int k = 0; k < baseCount; k++ ){
					int cell, slice;
					samplePlan( px, py, k, cell, slice, ps );
					const gmVector3 c = samplePixel( px, py, cell, slice, k, ps );
					sum += c;
					for( int ch = 0; ch < 3; ch++ ) sq[ch] += c[ch] * c[ch];
					if( k == 0 ){ lo = c; hi = c; }
					else for( int ch = 0; ch < 3; ch++ ){
						lo[ch] = std::min( lo[ch], c[ch] );
						hi[ch] = std::max( hi[ch], c[ch] );
					}
				}
				baseMean[i] = sum / (double)baseCount;
				for( int ch = 0; ch < 3; ch++ )
					baseVar[i][ch] = std::max( 0.0, ( sq[ch] - sum[ch] * sum[ch] / baseCount ) / ( baseCount - 1 ) );
				refineFlag[i] = maxDiff( lo, hi ) > thrSample;
				continue;
			}

			gmVector3 sum, alb, nor;
			float ink = 0.0f;
			for( int k = 0; k < nSqrd; k++ ){
				int cell, slice;
				samplePlan( px, py, k, cell, slice );
				sum += filmSample( px, py, cell, slice, k );
				if( wantAov ){ alb += pixSamp.albedo;  nor += pixSamp.normal;  ink += pixSamp.ink; }
			}
			// mrt-121: with guiding, the training passes' samples too (see trainGuide)
			finalImage[i] = guideN ? ( sum + guideSum[i] ) / (double)( nSqrd + guideN ) : sum / (double)nSqrd;
			if( wantAov ){
				aovAlbedo[i] = alb / (double)nSqrd;
				aovNormal[i] = nor / (double)nSqrd;
				aovInk[i] = ink / nSqrd;
			}
		}
	}
}

// The window test (mrt-106, t-9bc082): the noise an unrefined pixel would show,
// estimated from the pilot over the (2 WINDOW_R + 1)^2 pixels around it (clipped at
// the frame): the pilot's per-pixel sample variances (baseVar), averaged over the
// window, divided by the BASE_SAMPLES samples an unrefined pixel takes; its square
// root (largest channel) is compared with the threshold. Where light is rare
// (spectral_meta_sodium: the camera's wavelength must land on the sodium line) a
// pixel's 4 pilot samples and its 4 neighbours' often all miss, so the other tests
// see no difference; the window's 324 pilot samples do not all miss. Within-pixel
// variances, not the spread of the means, so an edge a few pixels away does not
// count (only its own pixels' variance does, a 1/9 share). Estimating the error over
// a block of pixels rather than per pixel is Dammertz et al.'s (WSCG 2010, see
// renderNoiseTarget). It reads only the pilot, so the image stays unbiased
// (renderTile's header). (For an odd n the quadrant weights make the true noise a
// little larger; the test ignores that.)
static const int WINDOW_R = 4;
static double pilotNoise( unsigned px, unsigned py ){
	const int x0 = std::max( 0, (int)px - WINDOW_R ), x1 = std::min( (int)cam.numX - 1, (int)px + WINDOW_R ),
			  y0 = std::max( 0, (int)py - WINDOW_R ), y1 = std::min( (int)cam.numY - 1, (int)py + WINDOW_R );
	gmVector3 v;
	for( int y = y0; y <= y1; y++ )
		for( int x = x0; x <= x1; x++ )
			v += baseVar[x + (size_t)y*cam.numX];
	const double k = ( x1 - x0 + 1 ) * ( y1 - y0 + 1 );
	return sqrt( std::max( { v[0], v[1], v[2] } ) / ( k * BASE_SAMPLES ) );
}

// Pass 2 (adaptive only): a pixel is refined to the full n x n samples if its pilot
// samples disagreed, or its pilot mean differs from a neighbour's, or the pilot says an
// unrefined pixel here would be noisier than the threshold (pilotNoise). The neighbour
// test is what catches an edge that all of a pixel's few samples happened to miss; the
// window test, a light so rare that they all did. It reads only baseMean and baseVar,
// which this pass never writes, so tiles do not interact. Every pixel then takes its estimate (see
// renderTile's header).
static void refineTile( int tile ){
	const int tilesX = ( cam.numX + TILE - 1 ) / TILE;
	const unsigned x0 = ( tile % tilesX ) * TILE,   y0 = ( tile / tilesX ) * TILE;
	const unsigned x1 = std::min( x0 + TILE, cam.numX ),   y1 = std::min( y0 + TILE, cam.numY );

	long refined = 0;

	for( unsigned py = y0; py < y1; py++ ){
		for( unsigned px = x0; px < x1; px++ ){
			const size_t i = px + (size_t)py*cam.numX;

			bool refine = refineFlag[i];
			if( !refine ){
				if( px > 0 )            refine = maxDiff( baseMean[i], baseMean[i-1] ) > thrNeighbour;
				if( !refine && px+1 < cam.numX ) refine = maxDiff( baseMean[i], baseMean[i+1] ) > thrNeighbour;
				if( !refine && py > 0 )	refine = maxDiff( baseMean[i], baseMean[i-cam.numX] ) > thrNeighbour;
				if( !refine && py+1 < cam.numY ) refine = maxDiff( baseMean[i], baseMean[i+cam.numX] ) > thrNeighbour;
				if( !refine ) refine = pilotNoise( px, py ) > thrNeighbour;
			}

			// the pixel's own samples, with the same cells and time slices whether
			// refined or not
			const int count = refine ? nSqrd : baseCount;
			gmVector3 sum, alb, nor;
			float ink = 0.0f;
			for( int k = 0; k < count; k++ ){
				const double w = refine ? 1.0 : quadrantWeight( k );
				int cell, slice;
				samplePlan( px, py, k, cell, slice );
				sum += filmSample( px, py, cell, slice, k ) * w;
				if( wantAov ){ alb += pixSamp.albedo * w;  nor += pixSamp.normal * w;  ink += (float)( pixSamp.ink * w ); }
			}
			finalImage[i] = sum / (double)count;
			if( wantAov ){
				aovAlbedo[i] = alb / (double)count;
				aovNormal[i] = nor / (double)count;
				aovInk[i] = ink / count;
			}
			refined += refine;
		}
	}
	refinedPixels += refined;
}

// ---------------------------------------------------------------------------
// Noise-target sampling (mrt-76): `noise_target T` / --noise-target T. Every pixel
// takes samples in rounds (16, then doubling: 32, 64, ... up to max_samples) until
// its noise estimate is under T; then it stops. The estimate is Cycles' (Blender),
// after Dammertz, Hanika, Keller and Lensch, "A Hierarchical Automatic Stopping
// Condition for Monte Carlo Global Illumination" (WSCG 2010): with I the mean of
// all the pixel's samples and A the mean of its even-numbered half,
//     error = ( |I_r - A_r| + |I_g - A_g| + |I_b - A_b| ) / ( 0.0001 + sqrt( I_r + I_g + I_b ) )
// (|I - A| is half the difference of the two halves' means: a noise estimate; the
// square root makes it relative, as the eye sees noise). A pixel goes on while it,
// or any of its 8 neighbours, is over T (Cycles too widens the unconverged region
// by a pixel), so a lone pixel that converged by luck on a noisy edge does not stop.
// The sub-pixel point and the shutter time come from their own Sobol dimensions, so
// any round's samples, and their halves, are evenly spread.
//
// The test reads a second, independent buffer, never the image's samples (mrt-106,
// t-132199; the rule as for adaptive sampling, renderTile's header: Kirk and Arvo
// 1991). Each round every active pixel takes as many decision samples, numbers
// k0 .. k1-1 from pilotSeed's stream, as image samples; I and A above are the
// decision buffer's. Before, the image's own samples decided: a rare-light pixel
// whose first 16 all missed the light had error 0 and stopped dark (spectral
// metamers read 3-7% low at --noise-target 0.5). The stop is now independent of
// the image's samples, so every pixel's mean is unbiased. The cost: twice the samples.
// ---------------------------------------------------------------------------
static std::vector<gmVector3> nzSum, nzDec, nzDecA;
static std::vector<int>       nzCount;
static std::vector<uint8_t>   nzActive;
static int nzK0 = 0, nzK1 = 0;

static void noiseTile( int tile ){
	const int tilesX = ( cam.numX + TILE - 1 ) / TILE;
	const unsigned x0 = ( tile % tilesX ) * TILE,   y0 = ( tile / tilesX ) * TILE;
	const unsigned x1 = std::min( x0 + TILE, cam.numX ),   y1 = std::min( y0 + TILE, cam.numY );
	for( unsigned py = y0; py < y1; py++ )
		for( unsigned px = x0; px < x1; px++ ){
			const size_t i = px + (size_t)py*cam.numX;
			if( !nzActive[i] ) continue;
			for( int k = nzK0; k < nzK1; k++ ){
				nzSum[i] += filmSample( px, py, 0, 0, k );
				if( wantAov ){ aovAlbedo[i] += pixSamp.albedo;  aovNormal[i] += pixSamp.normal;  aovInk[i] += pixSamp.ink; }
			}
			// the decision buffer: its own stream, never in the image (nor its AOVs or film)
			for( int k = nzK0; k < nzK1; k++ ){
				const gmVector3 c = samplePixel( px, py, 0, 0, k, pilotSeed() );
				nzDec[i] += c;
				if( !( k & 1 ) ) nzDecA[i] += c;
			}
			nzCount[i] += nzK1 - nzK0;
		}
}

// the error test between rounds, on the decision buffer; returns how many pixels go on
static size_t noiseRound( double target ){
	const size_t N = (size_t)cam.numX * cam.numY;
	std::vector<uint8_t> over( N, 0 );
	for( size_t i = 0; i < N; i++ ){
		if( !nzActive[i] ) continue;
		const double n = nzCount[i], nA = ( n + 1 ) / 2;		// even-numbered samples of 0 .. n-1
		const gmVector3 I = nzDec[i] / n, A = nzDecA[i] / std::floor( nA );
		const double err = ( fabs( I[0] - A[0] ) + fabs( I[1] - A[1] ) + fabs( I[2] - A[2] ) )
			/ ( 0.0001 + sqrt( std::max( 0.0, I[0] + I[1] + I[2] ) ) );
		over[i] = err > target;
	}
	size_t active = 0;
	for( unsigned py = 0; py < cam.numY; py++ )
		for( unsigned px = 0; px < cam.numX; px++ ){
			const size_t i = px + (size_t)py*cam.numX;
			bool on = false;
			for( int dy = -1; dy <= 1 && !on; dy++ )
				for( int dx = -1; dx <= 1 && !on; dx++ ){
					const int qx = (int)px + dx, qy = (int)py + dy;
					if( qx < 0 || qy < 0 || qx >= (int)cam.numX || qy >= (int)cam.numY ) continue;
					on = over[qx + (size_t)qy*cam.numX];
				}
			nzActive[i] = nzActive[i] && on;
			active += nzActive[i];
		}
	return active;
}

static void runTiles( int numThreads, int numTiles, const char* what, void (*work)( int ) );
static bool tilesQuiet = false;		// no progress lines (mrt-193: a picture of many short passes)

// mrt-118 path guiding (guiding.h): the training passes before the frame. Pass k takes
//  2^k samples per pixel from its own seed (never the image's, nor the pilot's); tracePath
//  records their bounces into the SD-tree.
//
// mrt-121: guideSum keeps each pixel's sum of the passes' samples (guideN of them), and
//  with fixed sampling the frame is (its samples + these) / (nSqrd + guideN): every pass
//  is an unbiased estimate of the pixel (pass k's samples given the tree the earlier
//  passes built, whatever it is), so a sum with fixed weights is too. Otherwise (adaptive,
//  noise target, film grains) they are thrown away.
//  The weights are the sample counts. Mueller et al. 2017 weigh the passes by their
//  inverse variance, but a variance estimated from the same samples correlates the
//  weights with the values (a small bias), and an unguided first pass is only 1 spp of
//  T anyway. Between passes guidePixelEst (3 x 3 box of the mean, mean of RGB) becomes
//  scene.guidePixel for the next pass's and the frame's adjoint-driven roulette.
static int guideK0 = 0, guideK1 = 0;
static uint64_t guideSeed = 0;
static std::vector<float> guidePixelEst;
static void guideTile( int tile ){
	const int tilesX = ( cam.numX + TILE - 1 ) / TILE;
	const unsigned x0 = ( tile % tilesX ) * TILE,   y0 = ( tile / tilesX ) * TILE;
	const unsigned x1 = std::min( x0 + TILE, cam.numX ),   y1 = std::min( y0 + TILE, cam.numY );
	// these samples are kept in the frame and there are fewer of them than strata, so
	//  each takes a random one (two of samplePlan's permutations, for the sub-pixel cell and the
	//  shutter slice): cell k would cover only the pixel's left edge and bias the frame
	for( unsigned py = y0; py < y1; py++ )
		for( unsigned px = x0; px < x1; px++ )
			for( int k = guideK0; k < guideK1; k++ ){
				int row, cell, slice;
				samplePlan( px, py, k % nSqrd, row, cell, guideSeed );
				samplePlan( px, py, k % nSqrd, row, slice, ~guideSeed );
				guideSum[px + (size_t)py*cam.numX] += samplePixel( px, py, cell, slice, k, guideSeed );
			}
}
static void guideEstimate( void ){
	const int W = cam.numX, H = cam.numY;
	guidePixelEst.assign( (size_t)W * H, 0.0f );
	for( int y = 0; y < H; y++ )
		for( int x = 0; x < W; x++ ){
			double s = 0.0;
			int c = 0;
			for( int dy = -1; dy <= 1; dy++ )
				for( int dx = -1; dx <= 1; dx++ ){
					const int qx = x + dx, qy = y + dy;
					if( qx < 0 || qy < 0 || qx >= W || qy >= H ) continue;
					const gmVector3& g = guideSum[qx + (size_t)qy*W];
					const double m = ( g[0] + g[1] + g[2] ) / 3.0;
					if( std::isfinite( m ) ) s += m;
					c++;
				}
			guidePixelEst[x + (size_t)y*W] = (float)( s / ( (double)c * guideN ) );
		}
	scene.guidePixel = guidePixelEst.data();
	scene.guidePixels = guidePixelEst.size();
}

// train the scene's guide: passes of 1, 2, 4, ... samples per pixel, T in all (the
//  scene's guiding_train, else a quarter of the frame's samples, at least 3)
static void trainGuide( guiding::SDTree& tree, int numThreads, int numTiles ){
	double lo[3], hi[3];
	scene.sceneBox( lo, hi );
	tree.init( lo, hi );
	if( scene.settings.guidingSpatial > 0.0 ) tree.setSpatialC( scene.settings.guidingSpatial );
	const int perPixel = noiseMode ? noiseMax : nSqrd;
	const int T = scene.settings.guidingTrain > 0 ? scene.settings.guidingTrain : std::max( 3, perPixel / 4 );
	scene.guide = &tree;
	scene.guideRecord = true;
	guideSum.assign( (size_t)cam.numX * cam.numY, gmVector3() );
	guideN = 0;
	int done = 0;
	for( int k = 0; done + ( 1 << k ) <= T; k++ ){
		guideK0 = done;  guideK1 = done + ( 1 << k );
		guideSeed = seed ^ 0x6D72742D313138ULL ^ (uint64_t)k;
		char what[64];
		snprintf( what, sizeof( what ), "guiding pass %d (%d spp)", k + 1, 1 << k );
		runTiles( numThreads, numTiles, what, guideTile );
		tree.refine();
		done = guideK1;
		guideN = done;
		guideEstimate();
	}
	scene.guideRecord = false;
	// the frame takes the passes' samples with fixed sampling only (adaptive and the noise
	//  target decide per pixel how many samples it takes; film grains keep each sample)
	if( adaptive || noiseMode || filmSamples.on() ) guideN = 0;
	cerr << "guiding: " << tree.passes() << " training passes, " << done << " samples per pixel"
		<< ( guideN ? " (kept in the frame)" : "" ) << "; "
		<< tree.leaves() << " spatial leaves (C " << tree.spatialCValue() << "), " << tree.sampleNodes() << " directional nodes" << endl;
}

// mrt-186, `glare_aimed`: the first pass. Its rays have their own seed and only make the map
//  (glare_aim.h): none is added to the picture, so the picture's mean does not depend on it.
static std::vector<std::vector<optics::AimHit>> aimHits;		// a tile's
static int aimPerPixel = 0;
static void aimTile( int tile ){
	const int tilesX = ( cam.numX + TILE - 1 ) / TILE;
	const unsigned x0 = ( tile % tilesX ) * TILE,   y0 = ( tile / tilesX ) * TILE;
	const unsigned x1 = std::min( x0 + TILE, cam.numX ),   y1 = std::min( y0 + TILE, cam.numY );
	const uint64_t sd = seed ^ AIM_SEED;
	for( unsigned py = y0; py < y1; py++ )
		for( unsigned px = x0; px < x1; px++ )
			for( int k = 0; k < aimPerPixel; k++ ){
				int row, cell, slice;		// as guideTile: a random stratum each
				samplePlan( px, py, k % nSqrd, row, cell, sd );
				samplePlan( px, py, k % nSqrd, row, slice, ~sd );
				AimRay r;
				r.outside = optics::aimOutside( k );
				aimRay = &r;
				samplePixel( px, py, cell, slice, k, sd );
				aimRay = nullptr;
				if( r.found ) aimHits[tile].push_back( { optics::aimCell<double>( v3d( r.w ) ), (float)r.light, (float)r.own } );
			}
}
static void glareFirstPass( int numThreads, int numTiles ){
	aimMap.sum.clear();		// samplePixel: off until the new one is made
	if( !scene.settings.glareAimed ) return;
	if( !( cam.glareF > 0.0 ) || scene.settings.integrator != INTEGRATOR_PATH ){
		cerr << "glare_aimed: ignored (it needs a traced `bloom` and `integrator path`)" << endl;
		return;
	}
	const auto t0 = std::chrono::steady_clock::now();
	aimPerPixel = optics::aimPassSamples( noiseMode ? noiseMax : nSqrd );
	aimHits.assign( numTiles, {} );
	runTiles( numThreads, numTiles, "glare's first pass", aimTile );
	AimMap map;
	map.start();
	for( const std::vector<optics::AimHit>& t : aimHits ) map.add( t.data(), t.size() );
	aimHits.clear();
	map.build();
	aimMap = std::move( map );
	aimMaps++;
	cerr << "glare_aimed: a first pass of " << aimPerPixel << " samples per pixel, " << aimMap.rays << " rays kept, "
		<< std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;
}

// The lamp paths' picture (mrt-160, lamp_paths.h): as many paths as the picture has camera
//  samples, added to it
static inline mrt::mnee::D3 toLampD( const gmVector3& v ){ return mrt::mnee::d3( v[0], v[1], v[2] ); }
static LampPicture lampPicture;
static const uint64_t LAMP_CHUNK = 4096;
static uint64_t lampCount = 0;		// its paths
static double lampUnit = 0.0;
static void lampChunk( int chunk ){
	const uint64_t from = chunk * LAMP_CHUNK;
	for( uint64_t i = from; i < std::min( lampCount, from + LAMP_CHUNK ); i++ ) scene.lampPath( seed, i, lampPicture );
}
// `count` paths a pixel, into lampPicture
static void traceLampPaths( int count, int numThreads ){
	const uint64_t size = finalImage.size();
	lampPicture.reset( size );
	lampCount = count * size * scene.lampPathsEach();
	lampUnit = scene.lampUnit( (double)lampCount );
	const int chunks = (int)( ( lampCount + LAMP_CHUNK - 1 ) / LAMP_CHUNK );
	runTiles( std::min( numThreads, chunks ), chunks, "lamp paths", lampChunk );
}
// mrt-179, lamp aim: passes of 1, 2, 4 .. million lamp paths teach the tree before the picture. Always the
//  same paths, whatever the picture's seed: the same scene gets the same tree
static const int AIM_PASSES = 5;
static const double AIM_LEAF = 500.0;		// the tree's C: a place is halved while over C sqrt(2^k) paths land there in pass k
static uint64_t aimFrom = 0;
static void aimChunk( int chunk ){
	static LampPicture none;
	const uint64_t from = aimFrom + chunk * LAMP_CHUNK;
	for( uint64_t i = from; i < from + LAMP_CHUNK; i++ ) scene.lampPath( 0x6D72742D313739ULL, i, none );
}
static void teachLampAim( guiding::SDTree& tree, int numThreads ){
	const auto t0 = std::chrono::steady_clock::now();
	double lo[3], hi[3];
	scene.sceneBox( lo, hi );
	tree.init( lo, hi );
	tree.setSpatialC( AIM_LEAF );
	scene.lampAim = &tree;
	scene.lampAimLearns = true;
	const bool own = scene.ownAccel();		// (--gpu)
	aimFrom = 0;
	for( int k = 0; k < AIM_PASSES; k++ ){
		const int chunks = 256 << k;
		runTiles( numThreads, chunks, "lamp aim", aimChunk );
		aimFrom += chunks * LAMP_CHUNK;
		tree.refine();
	}
	scene.lampAimLearns = false;
	if( own ) scene.dropAccel();
	cerr << "lamp aim: " << aimFrom << " lamp paths, " << tree.leaves() << " places, " << tree.sampleNodes() << " nodes of directions, "
		<< std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << endl;
}
// mrt-193 (merge.h): the picture a pass at a time. A pass: its share of the lamp paths, whose hits
//  are kept; then one camera sample of every pixel, which merges with them where it sees a surface
//  through glass. The same lamp paths and camera samples as without, in another order
static double mergeStart = 0.0;		// --merge X: rad at the first pass, in pixel widths (0: off)
static std::string mergeTagsOut;	// --merge-tags F: a pixel's light of merge::TAGS kinds, floats, rows top to bottom
static int mergePass = 0;
static int mergePasses = 0;			// of the picture being made (mrt-197: the pilot's pictures have fewer)
static uint64_t mergeEach = 0;		// lamp paths a pass
static void mergeLampChunk( int chunk ){
	merge::sink = scene.merges.on ? &scene.merges.byChunk[chunk] : nullptr;
	const uint64_t first = (uint64_t)mergePass * mergeEach, from = first + chunk * LAMP_CHUNK;
	for( uint64_t i = from; i < std::min( first + mergeEach, from + LAMP_CHUNK ); i++ ) scene.lampPath( seed, i, lampPicture );
	merge::sink = nullptr;
}
static void mergeTile( int tile ){
	const int tilesX = ( cam.numX + TILE - 1 ) / TILE;
	const unsigned x0 = ( tile % tilesX ) * TILE,   y0 = ( tile / tilesX ) * TILE;
	const unsigned x1 = std::min( x0 + TILE, cam.numX ),   y1 = std::min( y0 + TILE, cam.numY );
	for( unsigned py = y0; py < y1; py++ ){
		for( unsigned px = x0; px < x1; px++ ){
			const size_t i = px + (size_t)py*cam.numX;
			if( scene.byBlock.on ){		// mrt-197: this pass's share of the pixel's own count (gpu/shared/blocks.h)
				const int nb = scene.byBlock.at( i );
				for( int k = mrt::blocks::firstOf( mergePass, nb, mergePasses ); k < mrt::blocks::firstOf( mergePass + 1, nb, mergePasses ); k++ ){
					finalImage[i] += filmSample( px, py, 0, 0, k );
					if( wantAov ){ aovAlbedo[i] += pixSamp.albedo;  aovNormal[i] += pixSamp.normal;  aovInk[i] += pixSamp.ink; }
				}
				continue;
			}
			int cell, slice;
			samplePlan( px, py, mergePass, cell, slice );
			finalImage[i] += filmSample( px, py, cell, slice, mergePass );
			if( wantAov ){ aovAlbedo[i] += pixSamp.albedo;  aovNormal[i] += pixSamp.normal;  aovInk[i] += pixSamp.ink; }
		}
	}
}
// the camera's samples and the lamp paths of a picture of `passes` passes (nSqrd: the picture; fewer: one of the
//  pilot's two, mrt-197, which reports nothing and leaves the store on); lampPixel() is added after.
//  A pass: `passes` x pixels x each lamp paths in all, and of every pixel one camera sample, or where counts differ
//  by block (scene.byBlock) its own count's share
static void renderMerged( int numThreads, int numTiles, int passes ){
	const bool pilot = passes != nSqrd;
	mergePasses = passes;
	const uint64_t size = finalImage.size();
	lampPicture.reset( size );
	mergeEach = size * scene.lampPathsEach();
	lampCount = (uint64_t)passes * mergeEach;
	lampUnit = scene.lampUnit( (double)lampCount );
	const int chunks = (int)( ( mergeEach + LAMP_CHUNK - 1 ) / LAMP_CHUNK );
	finalImage.assign( size, gmVector3() );
	scene.merges.kept = scene.merges.asked = scene.merges.taken = scene.merges.cells = scene.merges.tried = scene.merges.limited = 0;
	scene.merges.byBounce = scene.merges.byBounceW = scene.merges.byMerge = 0.0;
	scene.merges.byBounceM = scene.merges.byBounceWM = scene.merges.byMergeM = 0.0;
	scene.merges.byBounceX = scene.merges.byBounceWX = scene.merges.byMergeX = 0.0;
	tilesQuiet = true;
	const auto t0 = std::chrono::steady_clock::now();
	double tLamp = 0.0, tGrid = 0.0;
	for( mergePass = 0; mergePass < passes; mergePass++ ){
		const auto a = std::chrono::steady_clock::now();
		scene.merges.begin( mergePass, chunks, (double)mergeEach );
		runTiles( std::min( numThreads, chunks ), chunks, "lamp paths", mergeLampChunk );
		const auto b = std::chrono::steady_clock::now();
		scene.merges.build();
		const auto c = std::chrono::steady_clock::now();
		runTiles( numThreads, numTiles, "render", mergeTile );
		tLamp += std::chrono::duration<double>( b - a ).count();
		tGrid += std::chrono::duration<double>( c - b ).count();
		if( !pilot && ( mergePass + 1 ) * 4 / nSqrd != mergePass * 4 / nSqrd ) cerr << "merge: pass " << mergePass + 1 << " of " << nSqrd << endl;
	}
	tilesQuiet = false;
	for( size_t i = 0; i < size; i++ ){
		const double cnt = scene.byBlock.on ? (double)scene.byBlock.at( i ) : (double)passes;		// the pixel's own samples
		finalImage[i] = guideN ? ( finalImage[i] + guideSum[i] ) / ( cnt + guideN ) : finalImage[i] / cnt;
		if( wantAov ){ aovAlbedo[i] = aovAlbedo[i] / cnt;  aovNormal[i] = aovNormal[i] / cnt;  aovInk[i] = (float)( aovInk[i] / cnt ); }
	}
	if( pilot ) return;
	const merge::Store& m = scene.merges;
	const double all = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count(),
		n = scene.byBlock.on ? (double)scene.byBlock.samples() : (double)size * nSqrd;
	cerr << "merge: rad " << mergeStart << " pixel widths at the first pass, " << mergeStart * std::pow( (double)nSqrd, -1.0 / 6.0 ) << " at the last; "
		<< (double)m.kept / nSqrd << " lamp hits kept a pass, " << (double)m.asked / n << " of the camera's samples looked, "
		<< ( m.asked ? (double)m.taken / (double)m.asked : 0.0 ) << " hits taken a look, of "
		<< ( m.asked ? (double)m.tried / (double)m.asked : 0.0 ) << " in " << ( m.asked ? (double)m.cells / (double)m.asked : 0.0 ) << " cells; "
		<< ( m.asked ? (double)m.limited / (double)m.asked : 0.0 ) << " of the looks with the radius at its limit" << endl;
	cerr << "merge: " << all << " s: lamp paths " << tLamp << ", grid " << tGrid << ", camera " << all - tLamp - tGrid << endl;
	cerr << "merge: eye, glass, first surface, glass, lamp, unweighted, mean of a pixel: by the camera's bounce " << m.byBounce / n << " (" << m.byBounceW / n << " of it with a weight under 1), merged " << m.byMerge / n << endl;
	cerr << "merge: the same with a sharp mirror share before the first surface" << ( m.mirror ? "" : " (MRT_MERGE_MIRROR=0: not looked for)" ) << ": by the camera's bounce " << m.byBounceM / n << " (" << m.byBounceWM / n << " of it with a weight under 1), merged " << m.byMergeM / n << endl;
	cerr << "merge: eye, glass, wax, its walk's exit, glass, lamp" << ( m.wax ? "" : " (MRT_MERGE_WAX=0: not looked for)" ) << ", unweighted, mean of a pixel: by the camera's bounce " << m.byBounceX / n << " (" << m.byBounceWX / n << " of it with a weight under 1), merged at the exit " << m.byMergeX / n << endl;
	scene.merges.on = false;
}
static gmVector3 lampPixel( size_t i ){
	return gmVector3( lampPicture.at( i, 0 ), lampPicture.at( i, 1 ), lampPicture.at( i, 2 ) )
		* ( lampUnit / (double)lampCount );
}

// mrt-197 (blocks.h): before a picture made by passes, the pilot: two pictures of a few passes each, of seeds of their
//  own, lamp paths and all (not the points of lamp_image.h and not the lens joins: their number does not go by the
//  camera's samples). They are thrown away; what is kept is scene.byBlock, every block's count for the picture.
//  Environment, for the checks: MRT_BLOCKS=0: no pilot, every pixel the picture's count, as before mrt-197; the others
//  at blocks.h fromPilot and evenByEnv
static void blockPilot( int numThreads, int numTiles ){
	scene.byBlock.on = false;
	if( blocks::offByEnv() ){ cerr << "blocks: off (MRT_BLOCKS=0): every pixel takes " << nSqrd << " samples" << endl;  return; }
	const int half = blocks::halfOf( nSqrd ), W = (int)cam.numX, H = (int)cam.numY;
	if( blocks::evenByEnv( scene.byBlock, W, H, nSqrd, "blocks" ) ) return;
	if( half < 1 ) return;
	const auto t0 = std::chrono::steady_clock::now();
	const uint64_t own = seed;
	const size_t tagPixels = scene.merges.tagPixels;
	const bool aov = wantAov, check = lampCheck.on;
	scene.merges.tagPixels = 0;  wantAov = false;  lampCheck.on = false;		// nothing of the pilot is counted
	scene.byBlock.even( W, H, half, half );
	scene.byBlock.weighAs = nSqrd;
	std::vector<gmVector3> pic[2], byCam[2], byLamp[2];
	for( int a = 0; a < 2; a++ ){
		seed = blocks::pilotSeed( a, own );
		renderMerged( numThreads, numTiles, half );
		byCam[a] = finalImage;
		byLamp[a].resize( finalImage.size() );
		for( size_t i = 0; i < finalImage.size(); i++ ){ byLamp[a][i] = lampPixel( i );  finalImage[i] += byLamp[a][i]; }
		pic[a] = finalImage;
	}
	seed = own;  scene.merges.tagPixels = tagPixels;  wantAov = aov;  lampCheck.on = check;
	finalImage.assign( finalImage.size(), gmVector3() );
	if( filmSamples.on() ) std::fill( filmSamples.cells.begin(), filmSamples.cells.end(), 0.0f );		// (film_grains: the pilot's samples went in)
	lampimage::counts.byCamera = 0.0;  lampimage::counts.missed = 0.0;
	lampimage::counts.finds = 0;  lampimage::counts.misses = 0;  lampimage::counts.strong = 0;
	const ToneMap tm = scene.settings.tonemap;
	const double ev = scene.settings.exposure;
	blocks::fromPilot( scene.byBlock, W, H, nSqrd, half, pic, byCam, byLamp, [&]( const gmVector3& c ){ return tonemap::apply( c, tm, ev ) * 255.0; }, "blocks",
		std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() );
}

// Lamps seen through glass alone (mrt-182, lamp_image.h): what the pixels' own points bring, a row at a time
static void lampImageRow( int y ){
	for( size_t i = (size_t)y * cam.numX; i < (size_t)( y + 1 ) * cam.numX; i++ ) finalImage[i] += scene.lampImagePixel( seed, i );
}
// The lamps seen through the lens (mrt-181, lamp_paths.h LensLamps): their joins' picture
static LampPicture lensLampPicture;
static uint64_t lensLampCount = 0;
static double lensLampUnit = 0.0;
static void lensLampChunk( int chunk ){
	const uint64_t from = chunk * LAMP_CHUNK;
	for( uint64_t i = from; i < std::min( lensLampCount, from + LAMP_CHUNK ); i++ ) scene.lensLampJoin( seed, i, lensLampPicture );
}
// for a picture of `count` samples a pixel, added to finalImage
static void joinLensLamps( int count, int numThreads ){
	const uint64_t size = finalImage.size();
	lensLampPicture.reset( size );
	lensLampCount = scene.lensLampJoins( count * size );
	lensLampUnit = scene.lensLampUnit( (double)lensLampCount );
	const int chunks = (int)( ( lensLampCount + LAMP_CHUNK - 1 ) / LAMP_CHUNK );
	runTiles( std::min( numThreads, chunks ), chunks, "lens lamps", lensLampChunk );
	const double k = lensLampUnit / (double)lensLampCount;
	for( size_t i = 0; i < size; i++ )
		finalImage[i] += gmVector3( lensLampPicture.at( i, 0 ), lensLampPicture.at( i, 1 ), lensLampPicture.at( i, 2 ) ) * k;
}

static void renderNoiseTarget( int numThreads, int numTiles ){
	const size_t N = (size_t)cam.numX * cam.numY;
	nzSum.assign( N, gmVector3() );   nzDec.assign( N, gmVector3() );   nzDecA.assign( N, gmVector3() );
	nzCount.assign( N, 0 );   nzActive.assign( N, 1 );
	size_t active = N;
	nzK0 = 0;
	double total = 0.0;
	while( active > 0 && nzK0 < noiseMax ){
		nzK1 = std::min( noiseMax, nzK0 == 0 ? 16 : 2 * nzK0 );
		char what[64];
		snprintf( what, sizeof( what ), "samples %d-%d (%zu pixels)", nzK0, nzK1 - 1, active );
		runTiles( numThreads, numTiles, what, noiseTile );
		total += (double)active * ( nzK1 - nzK0 );
		nzK0 = nzK1;
		if( nzK0 < noiseMax ) active = noiseRound( noiseTarget );
	}
	size_t atMax = 0;
	for( size_t i = 0; i < N; i++ ){
		const double n = std::max( 1, nzCount[i] );
		finalImage[i] = nzSum[i] / n;
		if( wantAov ){ aovAlbedo[i] = aovAlbedo[i] / n;  aovNormal[i] = aovNormal[i] / n;  aovInk[i] = (float)( aovInk[i] / n ); }
		atMax += nzCount[i] >= noiseMax;
	}
	cerr << "noise target " << noiseTarget << ": " << total / N << " samples per pixel on average (and as many decision samples); "
		<< atMax << " pixels (" << 100.0 * atMax / N << "%) took all " << noiseMax << endl;
}

// Run work(tile) for every tile on numThreads threads; the calling thread reports
// progress meanwhile, and wakes the moment the last tile is finished.
static void runTiles( int numThreads, int numTiles, const char* what, void (*work)( int ) ){
	std::atomic<int> nextTile(0);
	std::mutex mtx;
	std::condition_variable tileFinished;
	int tilesDone = 0;						// guarded by mtx

	auto worker = [&]( void ){
		for( int t = nextTile++; t < numTiles; t = nextTile++ ){
			work( t );
			{ std::lock_guard<std::mutex> lock( mtx ); tilesDone++; }
			tileFinished.notify_one();
		}
	};

	std::vector<std::thread> workers;
	for( int t = 0; t < numThreads; t++ )
		workers.emplace_back( worker );

	const bool tty = isatty( 2 );
	int lastShown = -1;
	std::unique_lock<std::mutex> lock( mtx );
	while( tilesDone < numTiles ){
		tileFinished.wait( lock );
		int pct = 100 * tilesDone / numTiles;
		if( tilesQuiet ) continue;
		if( tty ? pct != lastShown : ( pct / 25 != lastShown / 25 ) ){
			cerr << ( tty ? "\r" : "" ) << what << ": " << pct << "%" << ( tty ? "  " : "\n" ) << flush;
			lastShown = pct;
		}
	}
	lock.unlock();
	for( auto& w : workers )
		w.join();
	if( !tilesQuiet ) cerr << ( tty ? "\r" : "" ) << what << ": 100%" << endl;
}

/*****************************************************************************/
// mrt-198: a material drawn rather than lit, or nullptr (film_diffraction's default)
static const char* drawnBy( void ){
	for( surface_t* s : *scene.getSurfaceList() ){
		material* m = s->getMaterial();
		if( m->hasInkLines() ) return "ink lines";
		if( m->hasNprEdges() ) return "edges";
		if( m->hasHatches() ) return "hatching";
		if( m->hasStipple() ) return "stipple";
		if( m->hasToneShadingOn() || m->getToneBands() > 0 ) return "tone shading";
	}
	return nullptr;
}

// mrt-198 (film_psf.h, traced_camera.h `film_diffraction`): the lens's diffraction
//  pattern over the finished linear picture. On for the path tracer unless the scene
//  is drawn; never where the camera traces it already
static void filmDiffraction( RenderSettings& rs, int numThreads ){
	const int asked = cliFilmDiffraction >= 0 ? cliFilmDiffraction : view.getTraced().filmDiffraction;
	const char* off = nullptr;
	if( asked == 0 ) off = cliFilmDiffraction == 0 ? "--film-diffraction off" : "`film_diffraction off`";
	else if( cam.diffract ) off = "the camera traces it (`diffraction on` or `glare`)";
	else if( rs.post.glareImage && rs.post.glare > 0.0 ) off = "`glare_image` draws the aperture's stars";
	else if( asked < 0 && rs.integrator != INTEGRATOR_PATH ) off = "Whitted, a drawing (`film_diffraction on` for it)";
	else if( asked < 0 && drawnBy() ) off = drawnBy();
	if( off || !( cam.filmPxPerNm > 0.0 ) ){
		cerr << "film diffraction: off (" << ( off ? off : "no f-number" ) << ")" << endl;
		return;
	}
	// The path tracer's picture is linear light whatever the tone map (`tonemap none`
	//  only shows it unencoded, clamped): the lens works on it as it is. Whitted's
	//  colours are display values (at most 1): with a tone map they were decoded above;
	//  without one, to linear light (exposure x value, as the output shows it) and back
	//  by the sRGB curve, not clamped
	const bool enc = rs.tonemap == TONEMAP_NONE && rs.integrator == INTEGRATOR_WHITTED;
	const double gain = std::pow( 2.0, rs.exposure );
	auto decode = []( double v ){ v = std::max( 0.0, v );  return v <= 0.04045 ? v / 12.92 : std::pow( ( v + 0.055 ) / 1.055, 2.4 ); };
	auto encode = []( double v ){ v = std::max( 0.0, v );  return v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow( v, 1.0 / 2.4 ) - 0.055; };
	if( enc ) for( gmVector3& c : finalImage )
		for( int ch = 0; ch < 3; ch++ ) c[ch] = decode( c[ch] * gain );
	filmpsf::Report rep;
	if( !filmpsf::apply( finalImage, cam.numX, cam.numY, cam.filmPxPerNm, numThreads, rep ) )
		cerr << "film diffraction: not enough memory for the FFT planes; written without it" << endl;
	else{
		cerr.precision( 4 );
		cerr << "film diffraction: f/" << cam.filmN << " (" << cam.filmFrom << "); lambda N in pixels, red green blue "
			<< rep.s[0] << " " << rep.s[1] << " " << rep.s[2] << "; a pixel keeps " << rep.centre[0] << " "
			<< rep.centre[1] << " " << rep.centre[2] << " of its light; FFT " << rep.nx << " x " << rep.ny << ", "
			<< rep.ms << " ms" << endl;
		cerr.precision( 6 );
	}
	if( enc ) for( gmVector3& c : finalImage )
		for( int ch = 0; ch < 3; ch++ ) c[ch] = encode( c[ch] ) / gain;
	if( rep.nonFinite )
		cerr << "film diffraction: " << rep.nonFinite << " pixel(s) not a finite number: left out of the lens, kept as they were" << endl;
}

// The output step (moved here by mrt-198 for --develop; it was main's): the linear
//  picture in finalImage (after the denoiser) through the lens's image-space parts,
//  bloom, the vignette, the film, the tone map and the 8 bits, written to frameOut
static void developPicture( RenderSettings& rs, FILE* frameOut, int numThreads, uint64_t grainFrame ){
	//  Whitted's colours are display values: decoded to linear before a tone map
	//  (and before bloom, which adds light)
	if( rs.integrator == INTEGRATOR_WHITTED && rs.tonemap != TONEMAP_NONE )
		for( gmVector3& c : finalImage )
			c = tonemap::srgbDecode( c );

	// lateral chromatic aberration (lens.h): in the lens, so before bloom
	if( cam.lens.chromatic != 0.0 ){
		auto t0 = std::chrono::steady_clock::now();
		applyChromaticAberration( finalImage, cam.numX, cam.numY, cam.lens.chromatic, numThreads );
		cerr << "chromatic aberration: " << std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - t0 ).count() << " ms" << endl;
	}

	// mrt-198: the lens's diffraction on the film (film_psf.h), on linear light: in the
	//  lens, so with the chromatic aberration, before bloom (the eye or a filter after it)
	filmDiffraction( rs, numThreads );

	// bloom and glare (bloom.h): after the denoiser, before the tone map
	//  only when asked for (bloom_image, glare_image): mrt-92 traces them in the camera
	if( rs.post.imageSpace().on() ){
		auto t0 = std::chrono::steady_clock::now();
		applyBloomGlare( finalImage, cam.numX, cam.numY, rs.post.imageSpace(), rs.exposure, numThreads );
		cerr << "bloom/glare: " << std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - t0 ).count() << " ms" << endl;
	}

	if( cam.lens.vignette > 0.0 || cam.lens.naturalVignette > 0.0 )
		applyVignette( finalImage, cam.numX, cam.numY, cam.lens, cam.halfDiag / -cam.wr );

	// the film's grains (mrt-76, mrt-85, mrt-96; film_grains.h): the film-plane exposure
	//  (linear, before any tone map; the camera samples by where they hit the film,
	//  scaled to the finished pixels) develops the grains; the film is the tone map
	if( view.getFilmGrains().on() ){
		auto t0 = std::chrono::steady_clock::now();
		// without a tone map the image holds display values (both integrators): to linear and back
		const bool enc = rs.tonemap == TONEMAP_NONE;
		if( enc ) for( gmVector3& c : finalImage ) c = tonemap::srgbDecode( c );
		developFilm( finalImage, cam.numX, cam.numY, view.getFilmGrains(), rs.exposure, seed, grainFrame, numThreads,
			filmSamples.on() ? &filmSamples : nullptr );
		if( enc ) for( gmVector3& c : finalImage )
			for( int ch = 0; ch < 3; ch++ ) c[ch] = tonemap::srgbOetf( std::max( 0.0, c[ch] ) );
		cerr << "film grains: " << std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - t0 ).count() << " ms" << endl;
	}

	std::unique_ptr<FilmGrain> grain;
	if( cam.lens.grain > 0.0 )
		grain.reset( new FilmGrain( cam.numX, cam.numY, cam.lens.grain, cam.lens.grainSize, seed, grainFrame ) );

	// .ppm header, then the pixels in order
	std::string out;
	out.reserve( 32 + (size_t)cam.numX * cam.numY * 12 );
	out += "P3\n" + std::to_string( cam.numX ) + " " + std::to_string( cam.numY ) + "\n255\n";
	// tone map (tonemap.h): with the defaults (none, exposure 0) this is a clamp
	//  to [0,1] that Whitted's colours (clamped per sample) never needed
	for( size_t i = 0; i < finalImage.size(); i++ ){
		gmVector3 c = tonemap::apply( finalImage[i], rs.tonemap, rs.exposure );
		if( grain ) c = grain->apply( c, i % cam.numX, i / cam.numX );
		for( int ch = 0; ch < 3; ch++ ){
			out += std::to_string( (int)( 255 * c[ch] ) );
			out += ' ';
		}
	}
	fwrite( out.data(), 1, out.size(), frameOut );
}

// usage:  mray [--threads N] [--seed S] [--sampling fixed|adaptive] [--threshold T]
//              [--accel brute|bvh|embree] < scene.ray > image.ppm
//   --threads N    worker threads (default: one per hardware thread)
//   --seed S       random seed; the same seed gives the same image for any N
//   --sampling     fixed (default): n x n samples in every pixel;
//                  adaptive: n x n only where 4 pilot samples disagree, 4 elsewhere: quicker
//                  on flat pictures, but it can leave dark specks where light is rare
//   --threshold T  adaptive: the colour difference (0..1) that triggers full sampling
//   --accel A      ray queries: brute (every object), bvh (ours), embree
//                  (default: embree, or bvh when built without Embree)
//   --stratify     on (default): lens, area-light and SSS samples stratified over
//                  each pixel's samples; off: independent samples, as before
//   --denoise      Open Image Denoise the image (also `denoise on` in the scene);
//                  --no-denoise overrides the scene. If mray was built without it,
//                  --denoise is an error, and a scene's `denoise on` a warning (the
//                  image is written as rendered)
//   --integrator   path (default): path tracing (path.cc), or whitted; overrides
//                  the scene's `integrator`. --max-bounces N: its `max_bounces`;
//                  --clamp-indirect X: its `clamp_indirect` (0 = off, the default);
//                  --spectral-lanes 1|4: its `spectral_lanes` (wavelengths per path)
//   --tonemap      none (default), aces or agx; --exposure EV (tonemap.h);
//                  override the scene's `tonemap` / `exposure`
//   --bloom S|eye  veiling glare traced in the camera (0 = off, the default; eye:
//                  the eye's scattered share). --glare S: traced aperture stars
//                  (diffraction). --bloom-image / --glare-image: the image-space
//                  post-process instead, with --bloom-radius R, --bloom-threshold
//                  T, --glare-streaks 4|6|8 (bloom.h); override the scene
//   --lens-model traced|thin  traced (default): a view with the thin-lens or
//                  image-space lens words and no `lens` gets a traced lens
//                  (autoTracedLens, traced_camera.h); thin: the old shortcuts, the
//                  same image byte for byte. Overrides the view's `lens_model`
//   --film-diffraction on|off  the lens's diffraction pattern over the finished
//                  picture (film_psf.h; the view's `film_diffraction`, traced_camera.h):
//                  default on for the path tracer, off for Whitted and drawn scenes
//   --develop F.pfm  no render: the --linear-out picture F (any size; a crop keeps
//                  the view's pixel size for the lens) through the output step as the
//                  scene would have it (lens, bloom, vignette, tone map, 8 bits).
//                  The scene still gives the settings; its surfaces are read, not used.
//                  A crop's vignette, chromatic aberration and grain are laid out as if
//                  it were the frame. No denoiser: --linear-out is written before it
//   --gpu          render on an NVIDIA GPU with OptiX (built with make GPU=1;
//                  src/gpu/README.md), either integrator, the same samples as the
//                  CPU. Denoise and post-processing run on the CPU as before
//   --sequence LIST  render several frames in one process: each line of LIST is
//                  `scene.ray image.ppm [grain-frame] [seed=N] [linear=F.pfm]` (instead
//                  of stdin/stdout); seed and linear are that picture's --seed and
//                  --linear-out. While the surfaces (spheres, polygons, meshes, hair) are
//                  the same as the last picture's and no file they came from has changed
//                  on disk, they are kept with their tree, and only the rest is read: the
//                  view, size, samples, lights, sky and settings may all differ. With
//                  --gpu the CUDA/OptiX context and compiled pipelines stay warm from
//                  frame to frame, and so does the scene on the device: geometry and
//                  data the same as the last frame's are not built or sent again, a
//                  `deforming` mesh (mesh.h) is rebuilt alone. OBJ files are parsed
//                  once (CPU and GPU). movie.py --gpu uses it
//   --texture-filter on|off  filter textures over each pixel's footprint (default
//                  on; texfilter.h); off: point samples, the old images byte for byte.
//                  Overrides the scene's `texture_filter`
//   --grain-frame N  the frame number the film grain is hashed from (with --seed);
//                  movie.py passes it (lens.h, film_grains.h)
//   --noise-target T  sample each pixel until its noise estimate is under T (e.g.
//                  0.01; 0 = off), up to --max-samples M (default 1024); overrides
//                  the frame's `noise_target` / `max_samples` (renderNoiseTarget)
//   --relief bump|displace  a procedural texture's `bump`: displace (default) makes
//                  it geometry at load, bump keeps the shading-only tilt (displace.h);
//                  overrides the scene's `relief`
//   --relief-check  for each displaced surface that was one flat plane: cast 10000
//                  rays straight down onto it and compare the hit's height with the
//                  height field (max and RMS error), then exit (no image)
//         (a bare number as the first argument is the thread count, as before)
int main( int argc, char* argv[] )
{
	int numThreads = (int)std::thread::hardware_concurrency();
	// command-line overrides of the scene's RenderSettings (-1 / NAN: as the scene says)
	acoustics::IROptions ir;
	int cliLampEach = 0;
	int cliIntegrator = -1, cliMaxBounces = -2, cliTonemap = -1, cliCaustics = -1, cliLampPaths = -1, cliLampLens = -1, cliGlareLampPaths = -1, cliLensLamps = -1, cliWaxLampPaths = -1, cliGlossLampPaths = -1, cliLampEverywhere = -1, cliGlowAlongRay = -1, cliAimAtGlow = -1, cliGlassSplit = -1, cliGlossLightSamples = -1, cliEvenLightSamples = -1, cliGlareAimed = -1, cliGlareWavelengths = -1, cliGlassJoin = -1, cliMeshJoin = -1, cliMeshJoinFill = -1, cliLampAim = -1, cliLampImages = -1;
	double cliMeshJoinOften = 0.0;		// --mesh-join X: on, X times as many joined paths
	int cliGuiding = -1, cliGuidingTrain = -1;	// --guiding on|off, --guiding-train T (mrt-118)
	double cliGuidingSpatial = -1.0;			// --guiding-spatial C
	int cliRelief = -1;			// --relief: -1 as the scene says; 0 displace; 1 bump
	bool reliefCheck = false;	// --relief-check
	double cliExposure = NAN, cliClamp = NAN;
	int cliLanes = 0;		// --spectral-lanes (0: the scene's)
	int cliLampWavelengths = -1;	// --lamp-wavelengths (-1: the scene's)
	double cliBloom = NAN, cliBloomRadius = NAN, cliBloomThreshold = NAN, cliGlare = NAN;
	int cliGlareStreaks = 0, cliBloomImage = -1, cliGlareImage = -1;
	bool cliBloomEye = false;
	uint64_t grainFrame = 0;		// film grain differs from frame to frame of a movie
	double cliNoiseTarget = -1.0;	// --noise-target (-1: as the frame says)
	int cliNoiseMax = 0;
	std::string sequencePath;		// --sequence: frames listed in a file, one process
	std::string accelName = defaultAccelName();
	for( int i = 1; i < argc; i++ ){
		string a = argv[i];
		if( a == "--threads" && i+1 < argc )	numThreads = atoi( argv[++i] );
		else if( a == "--seed" && i+1 < argc )	seed = strtoull( argv[++i], NULL, 10 );
		else if( a == "--sampling" && i+1 < argc ){
			string m = argv[++i];
			if( m == "fixed" )			adaptive = false;
			else if( m == "adaptive" )	adaptive = true;
			else { cerr << "--sampling: fixed or adaptive" << endl; return 1; }
		}
		else if( a == "--threshold" && i+1 < argc )	thrSample = thrNeighbour = atof( argv[++i] );
		else if( a == "--denoise" )		denoiseOpt = 1;
		else if( a == "--gpu" ){
#ifdef MRAY_HAVE_GPU
			useGpu = true;
#else
			cerr << "--gpu: this mray was built without GPU support (make GPU=1 OPTIX_DIR=...; src/gpu/README.md)" << endl;
			return 1;
#endif
		}
		else if( a == "--no-denoise" )	denoiseOpt = 0;
		else if( a == "--film-diffraction" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliFilmDiffraction = 1;
			else if( m == "off" )	cliFilmDiffraction = 0;
			else { cerr << "--film-diffraction: on or off" << endl; return 1; }
		}
		else if( a == "--develop" && i+1 < argc )	developIn = argv[++i];
		else if( a == "--print-mean" )						printMean = true;
		else if( a == "--linear-out" && i+1 < argc )		linearOut = argv[++i];
		else if( a == "--mean-rect" && i+4 < argc ){
			for( int k = 0; k < 4; k++ ) meanRects.push_back( atoi( argv[++i] ) );
		}
		else if( a == "--relief" && i+1 < argc ){
			string m = argv[++i];
			if( m == "bump" )			cliRelief = 1;
			else if( m == "displace" )	cliRelief = 0;
			else { cerr << "--relief: bump or displace" << endl; return 1; }
		}
		else if( a == "--relief-check" )	reliefCheck = true;
		else if( a == "--texture-filter" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliTexFilter = 1;
			else if( m == "off" )	cliTexFilter = 0;
			else { cerr << "--texture-filter: on or off" << endl; return 1; }
		}
		else if( a == "--stratify" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			stratify = true;
			else if( m == "off" )	stratify = false;
			else { cerr << "--stratify: on or off" << endl; return 1; }
		}
		else if( a == "--integrator" && i+1 < argc ){
			string m = argv[++i];
			if( m == "path" )			cliIntegrator = INTEGRATOR_PATH;
			else if( m == "whitted" )	cliIntegrator = INTEGRATOR_WHITTED;
			else { cerr << "--integrator: whitted or path" << endl; return 1; }
		}
		else if( a == "--caustics" && i+1 < argc ){
			string m = argv[++i];
			if( m == "traced" )			cliCaustics = CAUSTICS_TRACED;
			else if( m == "photons" )	cliCaustics = CAUSTICS_PHOTONS;
			else { cerr << "--caustics: traced or photons" << endl; return 1; }
		}
		else if( a == "--lamp-paths" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliLampPaths = 1;
			else if( m == "off" )	cliLampPaths = 0;
			else { cerr << "--lamp-paths: on or off" << endl; return 1; }
		}
		else if( a == "--mesh-join" && i+1 < argc ){
			string m = argv[++i];
			const double often = atof( m.c_str() );
			if( m == "on" )			cliMeshJoin = 1;
			else if( m == "off" )	cliMeshJoin = 0;
			else if( often > 0.0 ){ cliMeshJoin = 1;  cliMeshJoinOften = often; }
			else { cerr << "--mesh-join: on, off, or how many times the default number of joined paths" << endl; return 1; }
		}
		else if( a == "--lamp-aim" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliLampAim = 1;
			else if( m == "off" )	cliLampAim = 0;
			else { cerr << "--lamp-aim: on or off" << endl; return 1; }
		}
		else if( a == "--mesh-join-fill" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliMeshJoinFill = 1;
			else if( m == "off" )	cliMeshJoinFill = 0;
			else { cerr << "--mesh-join-fill: on or off" << endl; return 1; }
		}
		else if( a == "--merge" && i+1 < argc ){		// mrt-193: X: rad at the first pass, in pixel widths; off
			string m = argv[++i];
			mergeStart = m == "off" ? 0.0 : atof( m.c_str() );
			if( !( mergeStart >= 0.0 ) || ( mergeStart == 0.0 && m != "off" && m != "0" ) ){ cerr << "--merge: off, or the first pass's radius in pixel widths" << endl; return 1; }
		}
		else if( a == "--merge-tags" && i+1 < argc ) mergeTagsOut = argv[++i];
		else if( a == "--lamp-images" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliLampImages = 1;
			else if( m == "off" )	cliLampImages = 0;
			else { cerr << "--lamp-images: on or off" << endl; return 1; }
		}
		else if( a == "--lamp-lens" && i+1 < argc ){		// mrt-171
			string m = argv[++i];
			if( m == "on" )			cliLampLens = 1;
			else if( m == "off" )	cliLampLens = 0;
			else { cerr << "--lamp-lens: on or off" << endl; return 1; }
		}
		else if( a == "--lens-lamps" && i+1 < argc ){		// mrt-181
			string m = argv[++i];
			if( m == "on" )			cliLensLamps = 1;
			else if( m == "off" )	cliLensLamps = 0;
			else { cerr << "--lens-lamps: on or off" << endl; return 1; }
		}
		else if( a == "--glass-split" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliGlassSplit = 1;
			else if( m == "off" )	cliGlassSplit = 0;
			else { cerr << "--glass-split: on or off" << endl; return 1; }
		}
		else if( a == "--gloss-light-samples" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliGlossLightSamples = 1;
			else if( m == "off" )	cliGlossLightSamples = 0;
			else { cerr << "--gloss-light-samples: on or off" << endl; return 1; }
		}
		else if( a == "--glare-wavelengths" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliGlareWavelengths = 1;
			else if( m == "off" )	cliGlareWavelengths = 0;
			else { cerr << "--glare-wavelengths: on or off" << endl; return 1; }
		}
		else if( a == "--glare-lamp-paths" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliGlareLampPaths = 1;
			else if( m == "off" )	cliGlareLampPaths = 0;
			else { cerr << "--glare-lamp-paths: on or off" << endl; return 1; }
		}
		else if( a == "--glare-aimed" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliGlareAimed = 1;
			else if( m == "off" )	cliGlareAimed = 0;
			else { cerr << "--glare-aimed: on or off" << endl; return 1; }
		}
		else if( a == "--even-light-samples" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliEvenLightSamples = 1;
			else if( m == "off" )	cliEvenLightSamples = 0;
			else { cerr << "--even-light-samples: on or off" << endl; return 1; }
		}
		else if( a == "--wax-lamp-paths" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliWaxLampPaths = 1;
			else if( m == "off" )	cliWaxLampPaths = 0;
			else { cerr << "--wax-lamp-paths: on or off" << endl; return 1; }
		}
		else if( a == "--glass-join" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliGlassJoin = 1;
			else if( m == "off" )	cliGlassJoin = 0;
			else { cerr << "--glass-join: on or off" << endl; return 1; }
		}
		else if( a == "--glow-along-ray" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliGlowAlongRay = 1;
			else if( m == "off" )	cliGlowAlongRay = 0;
			else { cerr << "--glow-along-ray: on or off" << endl; return 1; }
		}
		else if( a == "--aim-at-glow" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliAimAtGlow = 1;
			else if( m == "off" )	cliAimAtGlow = 0;
			else { cerr << "--aim-at-glow: on or off" << endl; return 1; }
		}
		else if( a == "--lamp-paths-everywhere" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliLampEverywhere = 1;
			else if( m == "off" )	cliLampEverywhere = 0;
			else { cerr << "--lamp-paths-everywhere: on or off" << endl; return 1; }
		}
		else if( a == "--lamp-wavelengths" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliLampWavelengths = 1;
			else if( m == "off" )	cliLampWavelengths = 0;
			else { cerr << "--lamp-wavelengths: on or off" << endl; return 1; }
		}
		else if( a == "--lamp-paths-each" && i+1 < argc ) cliLampEach = std::max( 0, atoi( argv[++i] ) );		// lamp paths a camera sample
		else if( a == "--lamp-check" ) lampCheck.on = true;		// (CPU) the shared light by each of its makers alone
		else if( a == "--gloss-lamp-paths" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliGlossLampPaths = 1;
			else if( m == "off" )	cliGlossLampPaths = 0;
			else { cerr << "--gloss-lamp-paths: on or off" << endl; return 1; }
		}
		else if( a == "--guiding" && i+1 < argc ){
			string m = argv[++i];
			if( m == "on" )			cliGuiding = 1;
			else if( m == "off" )	cliGuiding = 0;
			else { cerr << "--guiding: on or off" << endl; return 1; }
		}
		else if( a == "--guiding-train" && i+1 < argc )	cliGuidingTrain = std::max( 0, atoi( argv[++i] ) );
		else if( a == "--guiding-spatial" && i+1 < argc )	cliGuidingSpatial = std::max( 0.0, atof( argv[++i] ) );
		else if( a == "--max-bounces" && i+1 < argc )	cliMaxBounces = std::max( -1, std::min( atoi( argv[++i] ), RenderSettings::PATH_SAFETY ) );
		else if( a == "--tonemap" && i+1 < argc ){
			string m = argv[++i];
			if( m == "none" )		cliTonemap = TONEMAP_NONE;
			else if( m == "aces" )	cliTonemap = TONEMAP_ACES;
			else if( m == "agx" )	cliTonemap = TONEMAP_AGX;
			else { cerr << "--tonemap: none, aces or agx" << endl; return 1; }
		}
		else if( a == "--exposure" && i+1 < argc )	cliExposure = atof( argv[++i] );
		else if( a == "--bloom" && i+1 < argc ){
			const std::string w = argv[++i];
			cliBloomEye = w == "eye";
			cliBloom = cliBloomEye ? 1.0 : std::max( 0.0, atof( w.c_str() ) );
		}
		else if( a == "--bloom-image" )						cliBloomImage = 1;
		else if( a == "--lens-model" && i+1 < argc ){
			const std::string m = argv[++i];
			if( m == "traced" )		cliLensModel = 0;
			else if( m == "thin" )	cliLensModel = 1;
			else { cerr << "--lens-model: traced or thin" << endl; return 1; }
		}
		else if( a == "--glare-image" )						cliGlareImage = 1;
		else if( a == "--bloom-radius" && i+1 < argc )		cliBloomRadius = std::max( 0.0, std::min( atof( argv[++i] ), 1.0 ) );
		else if( a == "--bloom-threshold" && i+1 < argc )	cliBloomThreshold = std::max( 0.0, atof( argv[++i] ) );
		else if( a == "--glare" && i+1 < argc )				cliGlare = std::max( 0.0, atof( argv[++i] ) );
		else if( a == "--glare-streaks" && i+1 < argc ){
			cliGlareStreaks = atoi( argv[++i] );
			if( cliGlareStreaks != 4 && cliGlareStreaks != 6 && cliGlareStreaks != 8 ){
				cerr << "--glare-streaks: 4, 6 or 8" << endl; return 1; }
		}
		else if( a == "--grain-frame" && i+1 < argc )	grainFrame = strtoull( argv[++i], NULL, 10 );
		else if( a == "--noise-target" && i+1 < argc )	cliNoiseTarget = std::max( 0.0, atof( argv[++i] ) );
		else if( a == "--max-samples" && i+1 < argc )	cliNoiseMax = std::max( 1, atoi( argv[++i] ) );
		else if( a == "--sequence" && i+1 < argc )	sequencePath = argv[++i];
		else if( a == "--clamp-indirect" && i+1 < argc )	cliClamp = std::max( 0.0, atof( argv[++i] ) );
		else if( a == "--spectral-lanes" && i+1 < argc ){
			cliLanes = atoi( argv[++i] );
			if( cliLanes != 1 && cliLanes != 4 ){ cerr << "--spectral-lanes: 1 or 4" << endl; return 1; }
		}
		else if( a == "--accel" && i+1 < argc )	accelName = argv[++i];
		else if( a.compare( 0, 8, "--accel=" ) == 0 )	accelName = a.substr( 8 );
		// sound instead of an image (acoustics.h)
		else if( a == "--impulse-response" && i+1 < argc )	ir.path = argv[++i];
		else if( a == "--ir-rays" && i+1 < argc )		ir.rays = std::max( 1L, atol( argv[++i] ) );
		else if( a == "--ir-seconds" && i+1 < argc )	ir.seconds = std::max( 0.0, atof( argv[++i] ) );
		else if( a == "--ir-order" && i+1 < argc )		ir.order = std::max( 0, std::min( atoi( argv[++i] ), 8 ) );
		else if( a == "--ir-radius" && i+1 < argc )		ir.receiverRadius = std::max( 0.0, atof( argv[++i] ) );
		else if( i == 1 && atoi( argv[i] ) > 0 )	numThreads = atoi( argv[i] );
		else {
			cerr << "usage: mray [--threads N] [--seed S] [--sampling fixed|adaptive] [--threshold T]\n"
				"            [--accel " << availableAccelNames() << "] [--stratify on|off] [--denoise|--no-denoise]\n"
				"            [--integrator whitted|path] [--max-bounces N] [--clamp-indirect X] [--caustics traced|photons] [--lamp-paths on|off] [--lamp-lens on|off] [--glare-lamp-paths on|off] [--lens-lamps on|off] [--wax-lamp-paths on|off] [--gloss-lamp-paths on|off] [--lamp-paths-everywhere on|off] [--glow-along-ray on|off] [--aim-at-glow on|off] [--lamp-paths-each N] [--lamp-check] [--glass-split on|off] [--gloss-light-samples on|off] [--even-light-samples on|off] [--glare-aimed on|off] [--glare-wavelengths on|off] [--glass-join on|off] [--mesh-join on|off|X] [--mesh-join-fill on|off] [--lamp-aim on|off] [--lamp-images on|off]\n"
				"            [--spectral-lanes 1|4] [--lamp-wavelengths on|off] [--guiding on|off] [--guiding-train T] [--guiding-spatial C]\n"
				"            [--tonemap none|aces|agx] [--exposure EV]\n"
				"            [--bloom S|eye] [--bloom-radius R] [--bloom-threshold T] [--glare S] [--glare-streaks 4|6|8]\n"
				"            [--lens-model traced|thin] [--film-diffraction on|off] [--develop F.pfm]\n"
				"            [--bloom-image] [--glare-image] [--print-mean] [--mean-rect X0 Y0 X1 Y1] [--linear-out F.pfm]\n"
				"            [--texture-filter on|off] [--grain-frame N] [--gpu] [--sequence LIST]\n"
				"            [--relief bump|displace] [--relief-check]\n"
				"            [--noise-target T [--max-samples M]]\n"
				"            [--impulse-response OUT.wav [--ir-rays N] [--ir-seconds S] [--ir-order K] [--ir-radius M]]\n"
				"            < scene.ray > image.ppm" << endl;
			return 1;
		}
	}

	// asked for on the command line and not there: stop before rendering anything
	if( denoiseOpt == 1 && !denoiseAvailable() ){
		cerr << "error: --denoise: this mray was built without Open Image Denoise. " << DENOISE_BUILD_HELP
			<< " Or leave out --denoise (--no-denoise renders any scene without it)." << endl;
		return 1;
	}
	int undenoised = 0;		// images whose scene says `denoise on`, written without it

	// one frame from stdin to stdout, or with --sequence each frame its LIST names
	std::ifstream seqList;
	if( !developIn.empty() && !sequencePath.empty() ){ cerr << "--develop: one picture, not with --sequence" << endl;  return 1; }
	if( !sequencePath.empty() ){
		seqList.open( sequencePath );
		if( !seqList ){ cerr << "--sequence: cannot read '" << sequencePath << "'" << endl;  return 1; }
		meshSurface::cacheFiles = true;		// static OBJ files parsed once (mesh.h)
		filestamp::on = true;
	}
	const bool cliAdaptive = adaptive;		// initBaseCount turns it off for a small n
	const uint64_t cliSeed = seed;			// a line of the list may have its own
	const std::string cliLinearOut = linearOut;
	KeptSurfaces kept;						// --sequence: the last picture's surfaces
	const int cliThreads = numThreads;		// capped per frame by its tile count
	const uint64_t cliGrainFrame = grainFrame;
	for( int frameNo = 0; ; frameNo++ ){
		numThreads = cliThreads;
		grainFrame = cliGrainFrame;
		seed = cliSeed;
		linearOut = cliLinearOut;
		std::istringstream frameIn;
		bool reused = false;			// this picture has the last one's surfaces
		FILE* frameOut = stdout;
		if( seqList.is_open() ){
			std::string line, inPath, outPath;
			while( std::getline( seqList, line ) && line.find_first_not_of( " \t\r" ) == std::string::npos ) {}
			std::istringstream ls( line );
			if( !( ls >> inPath >> outPath ) )
				break;
			for( std::string word; ls >> word; ){
				char* end = nullptr;
				const bool named = word.compare( 0, 5, "seed=" ) == 0;
				if( word.compare( 0, 7, "linear=" ) == 0 ){ linearOut = word.substr( 7 );  continue; }
				const char* digits = word.c_str() + ( named ? 5 : 0 );
				const uint64_t v = strtoull( digits, &end, 10 );
				if( !isdigit( (unsigned char)*digits ) || *end ){
					cerr << "--sequence: '" << word << "' is not a grain frame, seed=N or linear=F.pfm" << endl;
					return 1;
				}
				( named ? seed : grainFrame ) = v;
			}
			std::ifstream file( inPath );
			frameOut = fopen( outPath.c_str(), "wb" );
			if( !file || !frameOut ){
				cerr << "--sequence: cannot read '" << inPath << "' or write '" << outPath << "'" << endl;
				return 1;
			}
			const std::string text( ( std::istreambuf_iterator<char>( file ) ), std::istreambuf_iterator<char>() );
			cerr << "sequence: frame " << frameNo << ": " << inPath << " -> " << outPath << endl;
			// a fresh scene, as a new process would start with (globals are zeroed, then built)
			auto fresh = [&]( void ){
				scene.freeContents();
				scene.~Scene();  std::memset( (void*)&scene, 0, sizeof( scene ) );  new( &scene ) Scene();
				view.~view_t();  std::memset( (void*)&view, 0, sizeof( view ) );  new( &view ) view_t();
				sceneDenoise = false;
				sceneNoiseTarget = 0.0;  sceneNoiseMax = 0;
				refinedPixels = 0;
				adaptive = cliAdaptive;
			};
			if( frameNo > 0 ){
				scene.swapSurfaces( kept.surfaces, kept.replaced );		// out of it, so fresh() leaves them
				fresh();
			}
			std::string surfaces, rest;
			const bool split = splitSceneText( text, surfaces, rest );
			if( split && kept.valid && surfaces == kept.text && filestamp::unchanged( kept.files ) ){
				scene.swapSurfaces( kept.surfaces, kept.replaced );
				readPicture( frameIn, rest );
				reused = kept.reliefBump == ( cliRelief >= 0 ? cliRelief == 1 : scene.settings.reliefBump );
				if( !reused ){		// the relief is part of the surfaces
					scene.swapSurfaces( kept.surfaces, kept.replaced );
					fresh();
				}
				else cerr << "sequence: the surfaces are the last picture's: kept" << endl;
			}
			if( !reused ){
				kept.free();
				filestamp::seen.clear();
				readPicture( frameIn, text );
				meshSurface::endFrame();
				image_texture::endFrame();
				kept.valid = split;
				kept.text.swap( surfaces );
				kept.files = filestamp::seen;
				kept.reliefBump = cliRelief >= 0 ? cliRelief == 1 : scene.settings.reliefBump;
			}
		}
		else readCounted( cin );
		// relief: bumped surfaces become displaced triangles (displace.h)
		if( cliRelief >= 0 ) scene.settings.reliefBump = cliRelief == 1;
		if( !reused ) scene.applyRelief();
		// sized lights become traced geometry, their radiance set from the coi (mrt-86)
		scene.prepareLights( view.getCoi(), view.getEye() );
		RenderSettings& rs = scene.settings;
		if( cliIntegrator >= 0 )	rs.integrator = (Integrator)cliIntegrator;
		if( cliMaxBounces >= -1 )	rs.maxBounces = cliMaxBounces;		// -1: no limit
		if( cliTonemap >= 0 )		rs.tonemap = (ToneMap)cliTonemap;
		if( cliCaustics >= 0 )		rs.causticsMode = cliCaustics;
		if( cliLampPaths >= 0 )		rs.lampPaths = cliLampPaths == 1;
		if( cliLampLens >= 0 )		rs.lampLens = cliLampLens == 1;
		if( cliLensLamps >= 0 )		rs.lensLamps = cliLensLamps == 1;
		if( cliWaxLampPaths >= 0 )	rs.waxLampPaths = cliWaxLampPaths == 1;
		if( cliGlossLampPaths >= 0 )	rs.glossLampPaths = cliGlossLampPaths == 1;
		if( cliLampEverywhere >= 0 )	rs.lampPathsEverywhere = cliLampEverywhere == 1;
		if( cliGlowAlongRay >= 0 )	rs.glowAlongRay = cliGlowAlongRay == 1;
		if( cliAimAtGlow >= 0 )		rs.aimAtGlow = cliAimAtGlow == 1;
		if( cliLampEach > 0 )	rs.lampPathsEach = cliLampEach;
		if( cliGlassSplit >= 0 )	rs.glassSplit = cliGlassSplit == 1;
		if( cliGlossLightSamples >= 0 )	rs.glossLightSamples = cliGlossLightSamples == 1;
		if( cliEvenLightSamples >= 0 )	rs.evenLightSamples = cliEvenLightSamples == 1;
		if( cliGlareLampPaths >= 0 )	rs.glareLampPaths = cliGlareLampPaths == 1;
		if( cliGlareAimed >= 0 )	rs.glareAimed = cliGlareAimed == 1;
		if( cliGlareWavelengths >= 0 )	rs.glareWavelengths = cliGlareWavelengths == 1;
		if( cliGlassJoin >= 0 )		rs.glassJoin = cliGlassJoin == 1;
		if( cliMeshJoin >= 0 )		rs.meshJoin = cliMeshJoin == 1;
		if( cliLampAim >= 0 )		rs.lampAim = cliLampAim == 1;
		if( mergeStart > 0.0 ) rs.meshJoin = rs.glassJoin = false;		// mrt-193: merging has their paths
		if( cliMeshJoinFill >= 0 )	rs.meshJoinFill = cliMeshJoinFill == 1;
		if( cliMeshJoinOften > 0.0 )	rs.meshJoinOften = cliMeshJoinOften;
		if( cliLampImages >= 0 )	rs.lampImages = cliLampImages > 0;
		if( cliGuiding >= 0 )		rs.guiding = cliGuiding == 1;
		if( cliGuidingTrain >= 0 )	rs.guidingTrain = cliGuidingTrain;
		if( cliGuidingSpatial >= 0 )	rs.guidingSpatial = cliGuidingSpatial;
		if( !std::isnan( cliExposure ) )	rs.exposure = cliExposure;
		if( !std::isnan( cliClamp ) )		rs.clampIndirect = cliClamp;
		if( cliLanes > 0 )					rs.spectralLanes = cliLanes;
		if( cliLampWavelengths >= 0 )		rs.lampWavelengths = cliLampWavelengths == 1;
		if( !std::isnan( cliBloom ) ){			rs.post.bloom = cliBloom;  rs.post.bloomEye = cliBloomEye; }
		if( cliBloomImage >= 0 )				rs.post.image = cliBloomImage == 1;
		if( cliGlareImage >= 0 )				rs.post.glareImage = cliGlareImage == 1;
		if( !std::isnan( cliBloomRadius ) )		rs.post.bloomRadius = cliBloomRadius;
		if( !std::isnan( cliBloomThreshold ) )	rs.post.bloomThreshold = cliBloomThreshold;
		if( !std::isnan( cliGlare ) )			rs.post.glare = cliGlare;
		if( cliGlareStreaks )					rs.post.glareStreaks = cliGlareStreaks;
		// mrt-92: after the overrides, which decide the traced glare and bloom
		cameraInit();
		if( cliTexFilter >= 0 )					rs.textureFilter = cliTexFilter == 1;
		texfilter::enabled = rs.textureFilter;
		if( !rs.textureFilter )
			cerr << "texture_filter: off (point samples, as before)" << endl;
		if( rs.integrator == INTEGRATOR_PATH ){
			cerr << "integrator: path, max_bounces " << ( rs.maxBounces < 0 ? string( "none (roulette)" ) : to_string( rs.maxBounces ) ) << ", clamp_indirect " << rs.clampIndirect << endl;
			if( rs.clampIndirect > 0.0 )
				cerr << "warning: clamp_indirect " << rs.clampIndirect
					<< " removes light: whatever is found brighter than that after the first hit is cut (0 = off, the default)" << endl;
			scene.buildEmitters();
			scene.buildFog();
			scene.buildGlowGrids();
			scene.buildEnvironment();
			scene.buildLampDraw();
		}
		else{
			if( rs.fogDensity > 0.0 )
				cerr << "fog: ignored (it needs `integrator path`)" << endl;
			if( scene.numVolumes() > 0 )
				cerr << "begin_volume: ignored (it needs `integrator path`)" << endl;
			for( Light* l : *scene.getLightList() )
				if( l->getIsSpot() ){ cerr << "spot_angle: ignored (it needs `integrator path`)" << endl;  break; }
			if( !rs.envPath.empty() )
				cerr << "environment: ignored (it needs `integrator path`)" << endl;
		}
		cameraSpectralInit();

		// ink lines (mrt-72): does any material draw them?
		inkAny = false;
		inkOrder.clear();
		for( surface_t* s : *scene.getSurfaceList() )
			if( s->getMaterial()->hasInkLines() ){ inkAny = true;  break; }
		if( inkAny ){
			int i = 0;
			for( surface_t* s : *scene.getSurfaceList() ) inkOrder[s] = i++;
		}

		// --develop (mrt-198): a linear picture through the output step instead of a render;
		//  the lens keeps the view's pixel size (cameraInit), so a crop is shown as in the frame
		if( !developIn.empty() ){
			FILE* f = fopen( developIn.c_str(), "rb" );
			char tag[3] = { 0, 0, 0 };
			unsigned w = 0, h = 0;
			double sc = 0.0;
			if( !f || fscanf( f, "%2s %u %u %lf", tag, &w, &h, &sc ) != 4 || std::string( tag ) != "PF" || !( sc < 0.0 ) || fgetc( f ) != '\n'
					|| w < 1 || h < 1 || w > 65536 || h > 65536 || (uint64_t)w * h > ( 1ull << 28 ) ){
				cerr << "--develop: " << developIn << " is not a little-endian colour PFM (as --linear-out writes) of 1 to 2^28 pixels" << endl;
				return 1;
			}
			finalImage.assign( (size_t)w * h, gmVector3( 0, 0, 0 ) );
			for( gmVector3& c : finalImage ){
				float v[3];
				if( fread( v, sizeof v, 1, f ) != 1 ){ cerr << "--develop: " << developIn << " is short" << endl;  return 1; }
				c = gmVector3( v[0], v[1], v[2] );
			}
			fclose( f );
			cerr << "develop: " << developIn << ", " << w << " x " << h << " (the view's " << cam.numX << " x " << cam.numY << ")" << endl;
			cam.numX = w;  cam.numY = h;
			developPicture( rs, frameOut, std::max( 1, numThreads ), grainFrame );
			return 0;
		}

		// --gpu renders the image on the GPU, which builds its own accelerator
		const bool gpuImage = useGpu && ir.path.empty();
		bool merged = false;		// mrt-193: this picture is made a pass at a time (renderMerged)

		// build the ray-query accelerator over the scene's surfaces
		Accel* accel = NULL;
		if( !gpuImage ){
			auto buildStart = std::chrono::steady_clock::now();
			accel = kept.accel ? kept.accel : makeAccel( accelName, *scene.getSurfaceList() );
			if( !accel ){
				cerr << "unknown or unavailable --accel '" << accelName << "'; use "
					<< availableAccelNames() << endl;
				return 2;
			}
			scene.setAccel( accel );
			if( kept.accel ) cerr << "accel: " << accel->name() << ", kept" << endl;
			else cerr << "accel: " << accel->name() << ", built in "
				<< std::chrono::duration<double, std::milli>(
						std::chrono::steady_clock::now() - buildStart ).count()
				<< " ms" << endl;
		}

		// --relief-check: the displaced planes' heights against the height field
		if( reliefCheck ){
			if( !accel ){ cerr << "--relief-check: runs on the CPU (drop --gpu)" << endl;  return 1; }
			int checked = 0;
			std::mt19937_64 rng( seed );
			std::uniform_real_distribution<double> U( 0.0, 1.0 );
			for( surface_t* s : *scene.getSurfaceList() ){
				displacedSurface* d = dynamic_cast<displacedSurface*>( s );
				if( !d || !d->isFlatSource() ) continue;
				checked++;
				const std::vector<gmVector3>& T = d->baseTriangles();
				const gmVector3 n = d->baseNormal();
				const double amp = d->amplitude();
				std::vector<double> cdf;
				double total = 0;
				for( size_t k = 0; k + 2 < T.size(); k += 3 ){
					total += 0.5 * cross( T[k+1] - T[k], T[k+2] - T[k] ).length();
					cdf.push_back( total );
				}
				const int N = 10000;
				int misses = 0;
				double maxErr = 0, sumErr2 = 0, sumH2 = 0, lo = 1e300, hi = -1e300;
				for( int i = 0; i < N; i++ ){
					size_t k = std::lower_bound( cdf.begin(), cdf.end(), U( rng ) * total ) - cdf.begin();
					if( k >= cdf.size() ) k = cdf.size() - 1;
					double u = U( rng ), v = U( rng );
					if( u + v > 1 ){ u = 1 - u;  v = 1 - v; }
					const gmVector3 q = T[3*k] + ( T[3*k+1] - T[3*k] ) * u + ( T[3*k+2] - T[3*k] ) * v;
					const double above = 2.0 * amp + 1e-3;
					ray_t r;
					r.set_origin( q + n * above );
					r.set_dir( -n );
					hit_t h;
					if( !scene.checkIntersectionsOn( s, r, 1e-9, 4.0 * above, h, 0.0 ) ){ misses++;  continue; }
					const double got = above - h.getT(), want = d->heightAt( q );
					const double e = got - want;
					maxErr = std::max( maxErr, fabs( e ) );
					sumErr2 += e * e;  sumH2 += want * want;
					lo = std::min( lo, got );  hi = std::max( hi, got );
				}
				const int hits = N - misses;
				const double rms = hits ? sqrt( sumErr2 / hits ) : 0, rmsH = hits ? sqrt( sumH2 / hits ) : 0;
				cerr << "relief-check: plane " << checked << ": " << hits << "/" << N << " rays hit; edge "
					 << d->edgeLength() << ", amplitude (bump/scale x displace_scale) " << amp
					 << "; hit heights " << lo << " .. " << hi << "\n"
					 << "relief-check:   error max " << maxErr << " (" << ( amp > 0 ? maxErr / amp : 0 )
					 << " of the amplitude), RMS " << rms << " (" << ( amp > 0 ? rms / amp : 0 )
					 << "); an undisplaced plane would give RMS " << rmsH << endl;
			}
			if( !checked ) cerr << "relief-check: no displaced flat surface in the scene" << endl;
			delete accel;
			return checked ? 0 : 1;
		}

		// --impulse-response: trace the scene's sound and write a WAV, no image
		if( !ir.path.empty() ){
			ir.threads = std::max( 1, numThreads );
			ir.seed = seed;
			int rc = acoustics::writeImpulseResponse( scene, ir );
			delete accel;
			return rc;
		}
		// the caustic photon map traces photons through the accelerator
		//  (`caustics photons`); `caustics traced` (the default) finds them by MNEE instead
		if( rs.integrator == INTEGRATOR_PATH && rs.causticsMode == CAUSTICS_PHOTONS && !gpuImage )
			scene.buildCausticMap( std::max( 1, numThreads ), seed );
		else if( rs.integrator == INTEGRATOR_PATH && rs.causticsMode == CAUSTICS_TRACED ){
			scene.buildMnee();
			// mrt-108: casters the manifold chains can't solve fall back to the photon
			//  map, for their light only (the GPU traces its own, gpu_host.cc)
			if( scene.causticFallbackOn() ){
				if( !gpuImage ) scene.buildCausticMap( std::max( 1, numThreads ), seed );
			}
			else if( rs.causticPhotons > 0 )
				cerr << "caustics: caustic_photons ignored (caustics traced; `caustics photons` for the map)" << endl;
		}
		else if( rs.causticPhotons > 0 && rs.integrator != INTEGRATOR_PATH )
			cerr << "caustics: ignored (they need `integrator path`)" << endl;

		if( numThreads < 1 )
			numThreads = 1;

		// set some globals
		n = view.getSamplingSize();
		if( n < 1 )
			n = 1;
		// noise-target sampling (mrt-76) does not use the scene's n
		noiseTarget = cliNoiseTarget >= 0.0 ? cliNoiseTarget : sceneNoiseTarget;
		noiseMode = noiseTarget > 0.0;
		if( noiseMode )
			n = std::min( n, MAX_N );
		if( n > MAX_N ){
			cerr << "n " << n << ": at most " << MAX_N << " (n x n = " << MAX_N * MAX_N << " samples per pixel)" << endl;
			return 1;
		}
		nSqrd = n*n;
		sampling_size = 1.0/n;

		// paths from the lamps through glass (mrt-160): joined to a pinhole camera or (mrt-171) a lens
		LampCam lampCam = { { toLampD( cam.eye ), toLampD( cam.U ), toLampD( cam.V ), toLampD( cam.W ),
			cam.llu, cam.llv, cam.ru, cam.rv, cam.wr, (int)cam.numX, (int)cam.numY,
			std::max( 0.125, sampling_size ) }, mrt::lamp::LENS_NONE, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
		const char* lensWhyNot = nullptr;
		if( cam.traced ){
			lampCam.lens = mrt::lamp::LENS_TRACED;
			lampCam.filmScale = cam.filmScale;
			if( !rs.lampLens ) lensWhyNot = "a traced lens";		// (radius, gain, dens: buildLampPaths)
		}
		else if( cam.aperture > 0.0 ){
			lampCam.lens = mrt::lamp::LENS_THIN;
			lampCam.radius = cam.aperture;  lampCam.focus = cam.focusDist;
			lampCam.blades = cam.blades;  lampCam.bladeRot = cam.bladeRot;
			lensWhyNot = !rs.lampLens ? "an aperture" : cam.lens.catEye > 0.0 ? "`bokeh_cat_eye`" : nullptr;
		}
		// mrt-189: and spread by the camera's glare. A pinhole then is a thin lens of no size
		LampGlare lampGlare = { glareTable.view(), cam.glareF, { psfTable.rowCdf.data(), psfTable.colCdf.data(), psfTable.n, psfTable.perUnit }, cam.kPsf };
		LampCam turnCam = lampCam;
		if( rs.glareLampPaths ) turnCam.turn = ( cam.glareF > 0.0 ? mrt::lamp::TURN_GLARE : 0 ) | ( cam.diffract ? mrt::lamp::TURN_DIFFRACT : 0 );
		if( turnCam.turn && !turnCam.lens ){ turnCam.lens = mrt::lamp::LENS_THIN;  turnCam.focus = 1.0; }
		// (light turned so far may come from behind the rim of the front glass, where no lamp path arrives)
		if( turnCam.turn & mrt::lamp::TURN_GLARE && cam.traced ) turnCam.least = 0.4;
		// (gpu_host.cc: the lens's programs go on from glossy surfaces)
		if( turnCam.lens && !lensWhyNot && gpuImage && !rs.glossLampPaths && !rs.lampPathsEverywhere ) lensWhyNot = "a lens, --gpu and `gloss_lamp_paths off` together";
		scene.buildLampPaths( turnCam, cam.traced ? &tracedLens.L : nullptr, lampGlare, ( cliNoiseTarget >= 0.0 ? cliNoiseTarget : sceneNoiseTarget ) > 0.0 ? "a noise target" : lensWhyNot ? lensWhyNot
			: !( turnCam.turn & mrt::lamp::TURN_DIFFRACT ) && ( cam.diffract || ( cam.pickLambda && !cam.traced ) ) ? "diffraction" : cam.lens.distortion != 0.0 ? "lens distortion"
			: cam.glareF > 0.0 && !turnCam.turn ? "traced glare or bloom" : inkAny ? "ink lines" : view.getFilmGrains().on() ? "film grains" : nullptr );
		// the lamps seen through the lens (mrt-181)
		scene.buildLensLamps( lampCam, cam.traced ? &tracedLens.L : nullptr, cam.traced ? tracedFocus : cam.focusDist, ( cliNoiseTarget >= 0.0 ? cliNoiseTarget : sceneNoiseTarget ) > 0.0 ? "a noise target"
			: !cam.traced && cam.lens.catEye > 0.0 ? "`bokeh_cat_eye`" : cam.diffract || ( cam.pickLambda && !cam.traced ) ? "diffraction" : cam.lens.distortion != 0.0 ? "lens distortion"
			: cam.glareF > 0.0 ? "traced glare or bloom" : inkAny ? "ink lines" : view.getFilmGrains().on() ? "film grains" : nullptr );
		if( scene.settings.meshJoin && gpuImage && !scene.settings.glassSplit ) cerr << "mesh join: off (with --gpu it needs glass_split on)" << endl;
		else scene.buildMeshJoin( numThreads );
		if( scene.settings.lampImages && gpuImage && !scene.settings.glassSplit ) cerr << "lamp images: off (with --gpu they need glass_split on)" << endl;
		else scene.buildLampImages( nSqrd, numThreads, true );		// (mrt-193: by sharp mirror shares too, CPU and card)
		// mrt-193: the marking points, now: the camera's weight reads their marks from its first sample on (the card makes its own)
		if( !gpuImage ) scene.markLampImages( seed, numThreads );

		const int numTiles = (int)( ( cam.numX + TILE - 1 ) / TILE ) * (int)( ( cam.numY + TILE - 1 ) / TILE );
		if( numThreads > numTiles )		// more threads than tiles would idle
			numThreads = numTiles;

		initBaseCount();
		// noise-target sampling: rounds of doubling sample counts, so a power of 2
		if( noiseMode ){
			const int m = cliNoiseMax > 0 ? cliNoiseMax : sceneNoiseMax > 0 ? sceneNoiseMax : 1024;
			noiseMax = (int)nextPow2( (uint32_t)std::max( 16, std::min( m, 1 << 16 ) ) );
			adaptive = false;
		}
		scene.lampAim = nullptr;
		static guiding::SDTree aimTree;
		if( rs.lampAim && scene.lampPathsOn() ) teachLampAim( aimTree, numThreads );

		finalImage.assign( (size_t)cam.numX * cam.numY, gmVector3() );
		const bool denoise = denoiseOpt >= 0 ? denoiseOpt == 1 : sceneDenoise;
		if( denoise && !denoiseAvailable() ){
			cerr << "warning: the scene says `denoise on`, but this mray was built without Open Image Denoise:"
				" the image will not be denoised. " << DENOISE_BUILD_HELP << endl;
			undenoised++;
		}
		wantAov = denoise && denoiseAvailable();
		if( wantAov ){
			aovAlbedo.assign( finalImage.size(), gmVector3() );
			aovNormal.assign( finalImage.size(), gmVector3() );
			aovInk.assign( finalImage.size(), 0.0f );
		}
		if( adaptive ){
			baseMean.assign( finalImage.size(), gmVector3() );
			baseVar.assign( finalImage.size(), gmVector3() );
			refineFlag.assign( finalImage.size(), 0 );
		}
		if( cam.pickLambda )
			cerr << "lens/diffraction: " << ( cam.hero ? "four wavelengths per camera ray (hero-wavelength sampling)"
				: scene.spectralLanes() > 1 ? "four wavelengths per camera ray, the spectral scene's path lanes (mrt-102)"
				: "one wavelength per camera ray (the spectral scene's path follows one)" ) << endl;

		// film_grains (mrt-96): keep the camera samples by film position, K x K cells a
		//  pixel (the sample grid's n; noise-target sampling has no grid); display: the
		//  samples are display values, as the image is (see the tone map below)
		if( view.getFilmGrains().on() && !view.getFilmGrains().fromImage )
			filmSamples.reset( finalImage.size(), noiseMode ? FILM_CELLS : std::min( n, FILM_CELLS ),
				!( rs.integrator == INTEGRATOR_PATH && rs.tonemap != TONEMAP_NONE ) );
		else
			filmSamples = FilmSamples();

		// mrt-193: merged (merge.h): the picture a pass at a time, the lamp paths with it
		merged = mergeStart > 0.0 && scene.lampPathsOn() && !adaptive && !noiseMode && rs.integrator == INTEGRATOR_PATH;
		scene.byBlock.on = false;		// mrt-197: until this frame's pilot (blockPilot)
		// (--merge has turned the joins through glass off: a picture without either would be neither's)
		if( mergeStart > 0.0 && !merged ){ cerr << "--merge: it needs lamp paths, `integrator path` and fixed sampling" << endl;  return 1; }
		if( merged && gpuImage && !scene.lampPathsEverywhere() ){ cerr << "--merge: with --gpu it needs `lamp_paths_everywhere on`" << endl;  return 1; }
		if( merged ){
			// a pixel's width at distance 1 (the film's middle); the grid's levels: from the eye, by the distance looked at
			scene.merges.c0 = mergeStart;
			scene.merges.pix = sqrt( cam.ru * cam.rv ) / fabs( cam.wr );
			scene.merges.ref = ( view.getCoi() - view.getEye() ).length();
			if( !( scene.merges.ref > 0.0 ) ) scene.merges.ref = 1.0;
			for( int k = 0; k < 3; k++ ) scene.merges.eye[k] = cam.eye[k];
			scene.merges.on = true;
			{ const char* e = getenv( "MRT_MERGE_MIRROR" );  scene.merges.mirror = !( e && e[0] == '0' ); }		// (a check's switch: merge.h)
			{ const char* e = getenv( "MRT_MERGE_WAX" );  scene.merges.wax = !( e && e[0] == '0' ); }		// (likewise)
		}

	#ifdef MRAY_HAVE_GPU
		if( gpuImage ){
			cerr << "Rendering " << cam.numX << "x" << cam.numY << " with " << nSqrd << " samples per pixel on the GPU." << endl;
			GpuCameraIn gc;
			gc.numX = cam.numX;  gc.numY = cam.numY;
			gc.ru = cam.ru;  gc.rv = cam.rv;  gc.llu = cam.llu;  gc.llv = cam.llv;  gc.wr = cam.wr;
			gc.halfDiag = cam.halfDiag;  gc.distortion = cam.lens.distortion;
			gc.eye = cam.eye;  gc.U = cam.U;  gc.V = cam.V;  gc.W = cam.W;
			gc.aperture = cam.aperture;  gc.catEye = cam.lens.catEye;
			gc.focusDist = cam.focusDist;  gc.bladeRot = cam.bladeRot;  gc.blades = cam.blades;
			gc.traced = cam.traced;  gc.diffract = cam.diffract;  gc.pickLambda = cam.pickLambda;
			gc.filmScale = cam.filmScale;  gc.diffD = cam.diffD;
			gc.hero = cam.hero;  gc.stars = cam.stars;  gc.kPsf = cam.kPsf;
			gc.lens = &tracedLens.L;  gc.psf = &psfTable;
			gc.glareF = cam.glareF;  gc.glareNee = cam.glareNee;  gc.glare = &glareTable;
			gc.glareAimed = scene.settings.glareAimed && cam.glareF > 0.0 && scene.settings.integrator == INTEGRATOR_PATH;
			gc.psfSums = psfSums.empty() ? nullptr : &psfSums;
			GpuRenderOptions go;
			go.samples = nSqrd;  go.seed = seed;  go.stratify = stratify;  go.wantAov = wantAov;
			go.adaptive = adaptive;  go.pilotSeed = pilotSeed();  go.threshold = thrSample;  go.warm = seqList.is_open();
			go.noiseTarget = noiseMode ? noiseTarget : 0.0;  go.noiseMax = noiseMax;
			go.filmSamples = filmSamples.on() ? &filmSamples : nullptr;
			const bool drawn = gpuRender( scene, gc, go, finalImage, aovAlbedo, aovNormal, aovInk );
			scene.merges.on = false;
			if( !drawn ){
				cerr << "gpu: no image (see above)" << endl;
				return 2;
			}
		}
		else
	#endif
		{
		cerr << "Rendering " << cam.numX << "x" << cam.numY << " with up to " << ( noiseMode ? noiseMax : nSqrd )
			<< " samples per pixel (" << ( noiseMode ? "noise target" : adaptive ? "adaptive" : "fixed" ) << ") on "
			<< numThreads << " threads (" << numTiles << " tiles)." << endl;

		// path guiding (mrt-118; CPU, path only): train the guide first. Off: no guide
		static guiding::SDTree guideTree;
		scene.guide = nullptr;
		scene.guideRecord = false;
		scene.guidePixel = nullptr;
		scene.guidePixels = 0;
		guideN = 0;
		glareFirstPass( numThreads, numTiles );		// mrt-186 (before the guide's passes, which scatter too)
		if( !mergeTagsOut.empty() ){
			scene.merges.tagPixels = finalImage.size();
			scene.merges.tags = std::vector<std::atomic<double> >( finalImage.size() * merge::TAGS );
			for( std::atomic<double>& v : scene.merges.tags ) v = 0.0;
		}
		if( rs.guiding ){
			if( rs.integrator == INTEGRATOR_PATH ) trainGuide( guideTree, numThreads, numTiles );
			else cerr << "guiding: ignored (it needs `integrator path`)" << endl;
		}

		if( merged ){
			blockPilot( numThreads, numTiles );		// mrt-197: the counts by block, then the picture
			renderMerged( numThreads, numTiles, nSqrd );
		}
		else
		if( noiseMode )
			renderNoiseTarget( numThreads, numTiles );
		else
		runTiles( numThreads, numTiles, adaptive ? "pass 1" : "render", renderTile );
		if( adaptive ){
			runTiles( numThreads, numTiles, "pass 2", refineTile );
			size_t total = finalImage.size();
			// the pilot's samples, then each pixel's own (baseCount, or nSqrd where refined)
			double perPixel = ( (double)total * 2 * baseCount + (double)refinedPixels * ( nSqrd - baseCount ) ) / total;
			cerr << refinedPixels << " of " << total << " pixels (" << ( 100.0 * refinedPixels / total )
				<< "%) took all " << nSqrd << " samples; " << perPixel << " samples per pixel on average." << endl;
		}
		}
		if( scene.lampPathsOn() && !gpuImage ){
			if( !merged ) traceLampPaths( nSqrd, numThreads );
			for( size_t i = 0; i < finalImage.size(); i++ ) finalImage[i] += lampPixel( i );
			if( lampCheck.on ){
				const double c = 1.0 / (double)lampCount, n = scene.lampPathsEach();		// a pixel's mean
				const char* what[2] = { "lit by the lamp past the first surface", "lit through glass or off a mirror" };
				for( int k = 0; k < 2; k++ )
					cerr << "lamp check: " << what[k] << ", unweighted, mean of a pixel: bounces " << lampCheck.bounce[k] * c * n
						<< ", light samples " << lampCheck.sample[k] * c * n << ", lamp paths " << lampCheck.lamp[k] * c / (double)finalImage.size() << endl;
			}
		}
		if( scene.lampImagesOn() && !gpuImage )
			runTiles( std::min( numThreads, (int)cam.numY ), (int)cam.numY, "lamp images", lampImageRow );
		if( scene.lensLampsOn() && !gpuImage ) joinLensLamps( nSqrd, numThreads );
		scene.mneeReport();
		if( !gpuImage ){ scene.meshJoinReport();  scene.lampImageReport(); }
		scene.pathReport();
		// --merge-tags (mrt-193): each pixel's light of merge::TAGS kinds
		if( !mergeTagsOut.empty() && !gpuImage ){
			std::vector<float> t( finalImage.size() * merge::TAGS );
			for( size_t i = 0; i < t.size(); i++ )
				t[i] = (float)( scene.merges.tags[i] / ( i % merge::TAGS == merge::TAG_MESH ? (double)std::max<uint64_t>( 1, lampCount ) : scene.byBlock.count( i / merge::TAGS, (double)nSqrd ) ) );
			FILE* f = fopen( mergeTagsOut.c_str(), "wb" );
			if( !f || fwrite( t.data(), sizeof( float ), t.size(), f ) != t.size() ) cerr << "--merge-tags: cannot write " << mergeTagsOut << endl;
			if( f ) fclose( f );
		}
		// --print-mean (mrt-92): the rendered image's linear mean, before the denoiser and
		//  post-processing (energy checks: glare must only move light)
		if( printMean ){
			double m[3] = { 0, 0, 0 };
			for( const gmVector3& c : finalImage ) for( int k = 0; k < 3; k++ ) m[k] += c[k];
			for( double& v : m ) v /= std::max<size_t>( 1, finalImage.size() );
			cerr.precision( 9 );
			cerr << "mean (linear): " << m[0] << " " << m[1] << " " << m[2] << endl;
			cerr.precision( 6 );
		}
		// --linear-out (mrt-102): the same linear image as a PFM (float RGB, rows top to bottom
		//  as finalImage stores them, so scale -1 and no flip), for bias/noise checks and exact compares
		if( !linearOut.empty() ){
			FILE* f = fopen( linearOut.c_str(), "wb" );
			if( !f ) cerr << "--linear-out: cannot open " << linearOut << endl;
			else {
				fprintf( f, "PF\n%u %u\n-1.0\n", cam.numX, cam.numY );
				for( const gmVector3& c : finalImage ){ float v[3] = { (float)c[0], (float)c[1], (float)c[2] }; fwrite( v, sizeof v, 1, f ); }
				fclose( f );
			}
		}
		// --mean-rect (mrt-104): the linear mean of pixels X0 <= x < X1, Y0 <= y < Y1
		//  (y = 0 is the image's bottom row, as in the .ppm file) and its standard error
		//  over those pixels (each pixel's samples are independent of its neighbours'):
		//  unbiasedness checks that the 8-bit output's clipping would spoil
		for( size_t r = 0; r + 4 <= meanRects.size(); r += 4 ){
			const int x0 = std::max( 0, meanRects[r] ), y0 = std::max( 0, meanRects[r+1] ),
				x1 = std::min( (int)cam.numX, meanRects[r+2] ), y1 = std::min( (int)cam.numY, meanRects[r+3] );
			double s = 0.0, s2 = 0.0, m[3] = { 0, 0, 0 };
			long cnt = 0;
			for( int y = y0; y < y1; y++ )
				for( int x = x0; x < x1; x++ ){
					const gmVector3& c = finalImage[x + (size_t)y * cam.numX];
					const double g = ( c[0] + c[1] + c[2] ) / 3.0;
					s += g;  s2 += g * g;  cnt++;
					for( int k = 0; k < 3; k++ ) m[k] += c[k];
				}
			if( cnt < 2 ){ cerr << "--mean-rect: fewer than 2 pixels in " << x0 << " " << y0 << " " << x1 << " " << y1 << endl;  continue; }
			const double mean = s / cnt, se = std::sqrt( std::max( 0.0, ( s2 - s * mean ) / ( cnt - 1 ) ) / cnt );
			cerr.precision( 6 );
			cerr << "mean-rect " << x0 << " " << y0 << " " << x1 << " " << y1 << " (" << cnt << " px, linear): grey "
				<< mean << " +- " << se << " (1 s.e.); rgb " << m[0] / cnt << " " << m[1] / cnt << " " << m[2] / cnt << endl;
		}

		if( wantAov ){
			auto t0 = std::chrono::steady_clock::now();
			// path tracing is HDR: keep values over 1 for the tone map
			const bool hdr = rs.integrator == INTEGRATOR_PATH || rs.tonemap != TONEMAP_NONE;
			if( denoiseImage( finalImage, aovAlbedo, aovNormal, aovInk, cam.numX, cam.numY, numThreads, hdr ) )
				cerr << "denoised in " << std::chrono::duration<double, std::milli>(
						std::chrono::steady_clock::now() - t0 ).count() << " ms" << endl;
		}

		developPicture( rs, frameOut, numThreads, grainFrame );

		if( seqList.is_open() ) kept.accel = accel;		// freed with the surfaces it is over
		else delete accel;
		if( frameOut != stdout ) fclose( frameOut );
		if( !seqList.is_open() ) break;
	}
	// again as the last line, where it is seen after a long render
	if( undenoised )
		cerr << "warning: " << undenoised << " image(s) NOT denoised, though the scene says `denoise on`:"
			" this mray was built without Open Image Denoise" << endl;
	return( 0 );
}
