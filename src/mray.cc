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
#include <vector>
#include <unordered_map>
#include <climits>

using namespace std;

//#include "functions.h"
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
#include "film_grains.h"
#include "acoustics.h"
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
static const int MAX_N = 32;			// n x n samples per pixel, n <= MAX_N

static std::vector<gmVector3> finalImage;
static int                 n = 4;			// the scene's n: n x n samples per pixel (the cap)
static int                 nSqrd = 16;
static double              sampling_size = 0.25;
static uint64_t            seed = 1;		// --seed: same seed, same image, any thread count

// Adaptive supersampling (see renderTile). The scene's n x n is the cap: every
// pixel first takes BASE_SAMPLES samples spread over its cell grid, and only goes
// on to the full n x n where those samples, or the neighbouring pixels, disagree.
static bool                adaptive = true;		// --sampling fixed turns it off
static double              thrSample = 0.06;	// samples of one pixel differ by more than this
static double              thrNeighbour = 0.06;	// pixel differs from a neighbour by more than this
static const int           BASE_SAMPLES = 4;
static int                 baseCount = 16;		// samples in the first pass (= nSqrd when not adaptive)
static std::vector<gmVector3> baseMean;			// first-pass colours, read in the second pass
static std::vector<uint8_t>   refineFlag;		// the pixel's own samples disagreed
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
static int                 cliTexFilter = -1;	// --texture-filter: -1 as the scene says; 0 off; 1 on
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
};
static Camera cam;
static TracedLens tracedLens;	// cam.traced
static PsfTable   psfTable;		// cam.diffract
static int        psfBlades = -1;	// the table's blades and rotation, kept from frame to frame
static double     psfRot = 0;

// mrt-76 noise-target sampling (see renderNoiseTarget): `noise_target T` in the frame
//  or --noise-target T; up to `max_samples` / --max-samples (default 1024)
static double     noiseTarget = 0.0;
static int        noiseMax = 1024;
static bool       noiseMode = false;

static void cameraInit( void ){
	cam.numX = view.getNumXPixels();   cam.numY = view.getNumYPixels();
	cam.ru  = view.getVPu() / cam.numX;
	cam.rv  = view.getVPv() / cam.numY;
	cam.llu = -(double)0.5 * view.getVPu() + (double)0.5 * cam.ru;
	cam.llv = -(double)0.5 * view.getVPv() + (double)0.5 * cam.rv;
	cam.wr  = -view.getFocalLength();
	cam.eye = view.getEye();
	cam.U = view.getVectorU();   cam.V = view.getVectorV();   cam.W = view.getVectorW();
	cam.aperture = view.getAperture();   cam.focusDist = view.getFocusDistance();
	cam.lens = view.getLens();
	cam.halfDiag = 0.5 * sqrt( view.getVPu() * view.getVPu() + view.getVPv() * view.getVPv() );
	cam.blades = view.getApertureBlades();   cam.bladeRot = view.getApertureRotation() * M_PI / 180.0;

	// mrt-76: the traced lens and diffraction
	const TracedCameraSettings& ts = view.getTraced();
	cam.traced = cam.diffract = cam.pickLambda = false;
	cam.filmScale = 1;  cam.diffD = 0;
	if( !ts.lens.empty() ){
		std::string err;
		auto t0 = std::chrono::steady_clock::now();
		if( !buildTracedLens( ts, view.getFocusDistance(), view.getAspectRatio(), cam.blades, cam.bladeRot, tracedLens, err ) )
			cerr << err << "; rendering without the lens" << endl;
		else{
			cam.traced = true;
			const optics::LensSystem& L = tracedLens.L;
			// the viewport (at the focal length) the lens's paraxial field fills: the
			//  pinhole directions ink lines and texture footprints aim by
			const double f = tracedLens.focalLength, vf = -cam.wr;
			const double vpu = 2.0 * vf * L.filmHalfX / f, vpv = 2.0 * vf * L.filmHalfY / f;
			cam.ru = vpu / cam.numX;   cam.rv = vpv / cam.numY;
			cam.llu = -0.5 * vpu + 0.5 * cam.ru;   cam.llv = -0.5 * vpv + 0.5 * cam.rv;
			cam.halfDiag = 0.5 * sqrt( vpu * vpu + vpv * vpv );
			cam.filmScale = f / vf;
			if( cam.lens.distortion != 0.0 || cam.lens.catEye > 0.0 || cam.aperture > 0.0 )
				cerr << "lens: lens_distortion, bokeh_cat_eye and aperture are ignored (the glass does them)" << endl;
			cam.lens.distortion = 0.0;   cam.lens.catEye = 0.0;   cam.aperture = 0.0;
			cam.pickLambda = true;
			cam.diffD = tracedLens.pupilDiameter;
			cerr << "lens: " << ts.lens << ", f " << f << " mm, f/" << tracedLens.fNumber << ", film "
				<< 2.0 * L.filmHalfX << " x " << 2.0 * L.filmHalfY << " mm, focus "
				<< ( view.getFocusDistance() > 0.0 ? view.getFocusDistance() : INFINITY ) << " (" << ts.mmPerUnit
				<< " mm per unit); set up in " << std::chrono::duration<double, std::milli>(
					std::chrono::steady_clock::now() - t0 ).count() << " ms" << endl;
		}
	}
	if( ts.diffraction ){
		if( !cam.traced && cam.aperture > 0.0 ) cam.diffD = 2.0 * cam.aperture * ts.mmPerUnit;
		if( cam.diffD <= 0.0 )
			cerr << "diffraction: needs `lens` or an `aperture`; ignored" << endl;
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
			cerr << "diffraction: pupil " << cam.diffD << " mm; lambda / D at 550 nm = "
				<< 550e-6 / cam.diffD << " rad" << endl;
		}
	}
}

// mrt-76: bend a camera ray by a draw from the aperture's diffraction pattern at
//  wavelength lambda (nm): (sx, sy) lambda / D radians across the ray, U and V's way
static gmVector3 diffractDir( gmVector3 d, double lambda ){
	double u, v;
	if( pixSamp.stratify ) stratified2D( DIM_DIFFRACT, 0, 1, u, v );
	else{ u = randDouble();  v = randDouble(); }
	double sx, sy;
	optics::samplePsf<double>( psfTable.rowCdf.data(), psfTable.colCdf.data(), psfTable.n, psfTable.perUnit, u, v, sx, sy );
	const double a = lambda * 1e-6 / cam.diffD;
	d.normalize();
	gmVector3 e1 = cam.U - d * dot( cam.U, d );
	e1.normalize();
	const gmVector3 e2 = cross( e1, d );
	return d + e1 * ( sx * a ) + e2 * ( sy * a );
}

// mrt-76: the traced lens's ray for image point (ur, vr) (viewport units), lens sample
//  (u, v), wavelength lambda; false if the glass blocks it. weight: pbrt's, normalised
static bool tracedRay( double ur, double vr, double u, double v, double lambda, gmVector3& o, gmVector3& d, double& weight ){
	optics::V3<double> lo, ld;
	if( !optics::generateRay<double>( tracedLens.L, -ur * cam.filmScale, -vr * cam.filmScale, u, v, lambda, lo, ld, weight ) )
		return false;
	const double s = 1.0 / tracedLens.L.mmPerUnit, zp = tracedLens.L.pupilZ;
	// lens space: x, y as U, V; -z is forward (-W); the entrance pupil is the eye
	o = cam.eye + ( cam.U * lo.x + cam.V * lo.y + cam.W * ( lo.z - zp ) ) * s;
	d = cam.U * ld.x + cam.V * ld.y + cam.W * ld.z;
	return true;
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


// Each pixel takes nSqrd samples: one in each cell of an n x n grid (jittered
// inside the cell), and each at its own slice of the shutter time. The slices are
// a random permutation of 0..nSqrd-1 per pixel (Fisher-Yates), so that the samples
// together cover the whole shutter interval.
//
// The cells are visited in a per-pixel order whose first baseCount entries (when
// adaptive) are one random cell from each quadrant of the grid, so the early samples
// are spread over the pixel, unbiased on average, and differ from pixel to pixel
// (neighbours must not all miss the same thin feature). The rest follow row by row.
// All of it comes from the pixel's own stream, so both passes see the same order.
static void pixelPlan( unsigned px, unsigned py, uint16_t* perm, uint16_t* order ){
	rngSeed( seed, (uint64_t)py * cam.numX + px, 0 );
	for( int i = 0; i < nSqrd; i++ )
		perm[i] = i;
	for( int i = nSqrd - 1; i > 0; i-- )
		std::swap( perm[i], perm[ randInt( 0, i + 1 ) ] );

	bool used[MAX_N*MAX_N] = {};
	int count = 0;
	if( adaptive ){
		for( int qy = 0; qy < 2; qy++ )
			for( int qx = 0; qx < 2; qx++ ){
				int x0 = qx * n / 2,  x1 = ( qx + 1 ) * n / 2,
					y0 = qy * n / 2,  y1 = ( qy + 1 ) * n / 2;
				int c = randInt( x0, x1 ) * n + randInt( y0, y1 );
				used[c] = true;
				order[count++] = c;
			}
	}
	for( int c = 0; c < nSqrd; c++ )
		if( !used[c] )
			order[count++] = c;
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

// Sample number k of a pixel: cell `cell` of the n x n grid, shutter slice `slice`.
static gmVector3 samplePixel( unsigned px, unsigned py, int cell, int slice, int k ){
	// every sample draws from its own stream, so the image does not depend on
	// which thread rendered it, or in what order
	rngSeed( seed, (uint64_t)py * cam.numX + px, (uint64_t)k + 1 );

	// the camera ray's first hit: stratified across the pixel, AOVs noted
	pixSamp.stratify = stratify;
	pixSamp.primary = true;
	pixSamp.seed = seed;   pixSamp.pixel = (uint64_t)py * cam.numX + px;
	pixSamp.k = k;   pixSamp.count = noiseMode ? noiseMax : nSqrd;
	pixSamp.hit = false;   pixSamp.ink = false;
	pixSamp.albedo = scene.getBGColor();   pixSamp.normal = gmVector3();

	double x, y;
	if( noiseMode ){		// noise-target sampling: the sub-pixel point from its own Sobol dimension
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
	if( noiseMode ) time = stratify ? shutterTimeStratified( jitter ) : jitter;

	// mrt-76: the camera picks the ray's wavelength (traced lens, diffraction)
	double lambda = 0.0, camWeight = 1.0;
	gmVector3 lbeta( 1, 1, 1 );
	if( cam.pickLambda ){
		double u, unused;
		if( stratify ) stratified2D( DIM_CAMLAMBDA, 0, 1, u, unused );
		else u = randDouble();
		lambda = scene.cameraWavelength( u, lbeta );
	}
	// the traced lens: from the film point through the glass (camera_optics.h)
	if( cam.traced ){
		double u, v;
		if( stratify ) stratified2D( DIM_LENS, 0, 1, u, v );
		else{ u = randDouble();  v = randDouble(); }
		gmVector3 o, d;
		if( !tracedRay( ur, vr, u, v, lambda, o, d, camWeight ) )
			return gmVector3();		// the lens blocks it: vignetting
		thisRay.set_origin( o );
		thisRay.set_dir( d );
	}

	// thin lens: leave from a random point of the lens, aimed at where the pinhole ray
	// meets the focus plane, so that plane stays sharp and everything else blurs. Drawn
	// after the time, so scenes without an aperture draw exactly the numbers they always did.
	else if( cam.aperture > 0 ){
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

	// diffraction (mrt-76): the ray bends by a draw from the aperture's pattern
	if( cam.diffract )
		thisRay.set_dir( diffractDir( thisRay.get_dir(), lambda ) );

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

	// ink lines (mrt-72): an ink sample is the line's colour, nothing else
	if( inkAny ){
		gmVector3 c;
		if( inkSample( x, y, thisRay.get_origin(), thisRay.get_dir(), time, c ) ) return c;
	}

	if( cam.pickLambda ){
		if( scene.settings.integrator == INTEGRATOR_PATH )
			return scene.tracePath( thisRay, time, lambda, &lbeta ) * camWeight;
		const gmVector3 c = castRay( thisRay, 0, std::numeric_limits<double>::infinity(), time, 0 );
		return gmVector3( c[0] * lbeta[0], c[1] * lbeta[1], c[2] * lbeta[2] ) * camWeight;
	}
	if( scene.settings.integrator == INTEGRATOR_PATH )
		return scene.tracePath( thisRay, time );
	return castRay( thisRay, 0, std::numeric_limits<double>::infinity(), time, 0 );
}

// Adaptive needs n >= 3 (for n <= 2 there are no more than BASE_SAMPLES samples to save).
static void initBaseCount( void ){
	adaptive = adaptive && nSqrd > BASE_SAMPLES;
	baseCount = adaptive ? BASE_SAMPLES : nSqrd;
}

static inline double maxDiff( const gmVector3& a, const gmVector3& b ){
	return std::max( { fabs( a[0]-b[0] ), fabs( a[1]-b[1] ), fabs( a[2]-b[2] ) } );
}

// Pass 1: every pixel takes baseCount samples. When adaptive, this is a few spread
// samples; the pixel is flagged if they disagree. Otherwise it is all nSqrd, done.
static void renderTile( int tile ){
	const int tilesX = ( cam.numX + TILE - 1 ) / TILE;
	const unsigned x0 = ( tile % tilesX ) * TILE,   y0 = ( tile / tilesX ) * TILE;
	const unsigned x1 = std::min( x0 + TILE, cam.numX ),   y1 = std::min( y0 + TILE, cam.numY );

	uint16_t perm[MAX_N*MAX_N], order[MAX_N*MAX_N];

	for( unsigned py = y0; py < y1; py++ ){
		for( unsigned px = x0; px < x1; px++ ){
			pixelPlan( px, py, perm, order );

			gmVector3 sum, lo, hi, alb, nor;
			float ink = 0.0f;
			for( int k = 0; k < baseCount; k++ ){
				gmVector3 c = samplePixel( px, py, order[k], perm[k], k );
				sum += c;
				if( wantAov ){ alb += pixSamp.albedo;  nor += pixSamp.normal;  ink += pixSamp.ink; }
				if( k == 0 ){ lo = c; hi = c; }
				else for( int ch = 0; ch < 3; ch++ ){
					lo[ch] = std::min( lo[ch], c[ch] );
					hi[ch] = std::max( hi[ch], c[ch] );
				}
			}

			const size_t i = px + (size_t)py*cam.numX;
			finalImage[i] = sum / (double)baseCount;
			if( wantAov ){
				aovAlbedo[i] = alb / (double)baseCount;
				aovNormal[i] = nor / (double)baseCount;
				aovInk[i] = ink / baseCount;
			}
			if( adaptive ){
				baseMean[i] = finalImage[i];
				refineFlag[i] = maxDiff( lo, hi ) > thrSample;
			}
		}
	}
}

// Pass 2 (adaptive only): a pixel is refined to the full n x n samples if its own
// samples disagreed, or its mean differs from a neighbour's. The neighbour test is
// what catches an edge that all of a pixel's few samples happened to miss. It reads
// only baseMean, which this pass never writes, so tiles do not interact.
static void refineTile( int tile ){
	const int tilesX = ( cam.numX + TILE - 1 ) / TILE;
	const unsigned x0 = ( tile % tilesX ) * TILE,   y0 = ( tile / tilesX ) * TILE;
	const unsigned x1 = std::min( x0 + TILE, cam.numX ),   y1 = std::min( y0 + TILE, cam.numY );

	uint16_t perm[MAX_N*MAX_N], order[MAX_N*MAX_N];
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
			}
			if( !refine )
				continue;

			// the remaining samples, with the same cells and time slices they would
			// have had in a fixed run
			pixelPlan( px, py, perm, order );
			gmVector3 sum = baseMean[i] * (double)baseCount;
			gmVector3 alb, nor;
			float ink = 0.0f;
			if( wantAov ){
				alb = aovAlbedo[i] * (double)baseCount;
				nor = aovNormal[i] * (double)baseCount;
				ink = aovInk[i] * baseCount;
			}
			for( int k = baseCount; k < nSqrd; k++ ){
				sum += samplePixel( px, py, order[k], perm[k], k );
				if( wantAov ){ alb += pixSamp.albedo;  nor += pixSamp.normal;  ink += pixSamp.ink; }
			}
			finalImage[i] = sum / (double)nSqrd;
			if( wantAov ){
				aovAlbedo[i] = alb / (double)nSqrd;
				aovNormal[i] = nor / (double)nSqrd;
				aovInk[i] = ink / nSqrd;
			}
			refined++;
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
// ---------------------------------------------------------------------------
static std::vector<gmVector3> nzSum, nzSumA;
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
				const gmVector3 c = samplePixel( px, py, 0, 0, k );
				nzSum[i] += c;
				if( !( k & 1 ) ) nzSumA[i] += c;
				if( wantAov ){ aovAlbedo[i] += pixSamp.albedo;  aovNormal[i] += pixSamp.normal;  aovInk[i] += pixSamp.ink; }
			}
			nzCount[i] += nzK1 - nzK0;
		}
}

// the error test between rounds; returns how many pixels go on
static size_t noiseRound( double target ){
	const size_t N = (size_t)cam.numX * cam.numY;
	std::vector<uint8_t> over( N, 0 );
	for( size_t i = 0; i < N; i++ ){
		if( !nzActive[i] ) continue;
		const double n = nzCount[i], nA = ( n + 1 ) / 2;		// even-numbered samples of 0 .. n-1
		const gmVector3 I = nzSum[i] / n, A = nzSumA[i] / std::floor( nA );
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

static void renderNoiseTarget( int numThreads, int numTiles ){
	const size_t N = (size_t)cam.numX * cam.numY;
	nzSum.assign( N, gmVector3() );   nzSumA.assign( N, gmVector3() );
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
	cerr << "noise target " << noiseTarget << ": " << total / N << " samples per pixel on average; "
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
		if( tty ? pct != lastShown : ( pct / 25 != lastShown / 25 ) ){
			cerr << ( tty ? "\r" : "" ) << what << ": " << pct << "%" << ( tty ? "  " : "\n" ) << flush;
			lastShown = pct;
		}
	}
	lock.unlock();
	for( auto& w : workers )
		w.join();
	cerr << ( tty ? "\r" : "" ) << what << ": 100%" << endl;
}

/*****************************************************************************/
// usage:  mray [--threads N] [--seed S] [--sampling fixed|adaptive] [--threshold T]
//              [--accel brute|bvh|embree] < scene.ray > image.ppm
//   --threads N    worker threads (default: one per hardware thread)
//   --seed S       random seed; the same seed gives the same image for any N
//   --sampling     adaptive (default): n x n samples only where the image needs them;
//                  fixed: n x n samples in every pixel, as the original did
//   --threshold T  adaptive: the colour difference (0..1) that triggers full sampling
//   --accel A      ray queries: brute (every object), bvh (ours), embree
//                  (default: embree, or bvh when built without Embree)
//   --stratify     on (default): lens, area-light and SSS samples stratified over
//                  each pixel's samples; off: independent samples, as before
//   --denoise      Open Image Denoise the image (also `denoise on` in the scene);
//                  --no-denoise overrides the scene
//   --integrator   whitted (default) or path: path tracing (path.cc); overrides
//                  the scene's `integrator`. --max-bounces N: its `max_bounces`;
//                  --clamp-indirect X: its `clamp_indirect` (0 = off)
//   --tonemap      none (default), aces or agx; --exposure EV (tonemap.h);
//                  override the scene's `tonemap` / `exposure`
//   --bloom S      glow around bright pixels (0 = off, the default);
//                  --bloom-radius R, --bloom-threshold T. --glare S: aperture
//                  spikes, --glare-streaks 4|6|8 (bloom.h); override the scene
//   --gpu          render on an NVIDIA GPU with OptiX (built with make GPU=1;
//                  src/gpu/README.md), either integrator, the same samples as the
//                  CPU. Denoise and post-processing run on the CPU as before
//   --sequence LIST  render several frames in one process: each line of LIST is
//                  `scene.ray image.ppm [grain-frame]` (instead of stdin/stdout). With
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
//         (a bare number as the first argument is the thread count, as before)
int main( int argc, char* argv[] )
{
	int numThreads = (int)std::thread::hardware_concurrency();
	// command-line overrides of the scene's RenderSettings (-1 / NAN: as the scene says)
	acoustics::IROptions ir;
	int cliIntegrator = -1, cliMaxBounces = -1, cliTonemap = -1;
	double cliExposure = NAN, cliClamp = NAN;
	double cliBloom = NAN, cliBloomRadius = NAN, cliBloomThreshold = NAN, cliGlare = NAN;
	int cliGlareStreaks = 0;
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
		else if( a == "--max-bounces" && i+1 < argc )	cliMaxBounces = std::max( 0, std::min( atoi( argv[++i] ), 64 ) );
		else if( a == "--tonemap" && i+1 < argc ){
			string m = argv[++i];
			if( m == "none" )		cliTonemap = TONEMAP_NONE;
			else if( m == "aces" )	cliTonemap = TONEMAP_ACES;
			else if( m == "agx" )	cliTonemap = TONEMAP_AGX;
			else { cerr << "--tonemap: none, aces or agx" << endl; return 1; }
		}
		else if( a == "--exposure" && i+1 < argc )	cliExposure = atof( argv[++i] );
		else if( a == "--bloom" && i+1 < argc )				cliBloom = std::max( 0.0, atof( argv[++i] ) );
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
				"            [--integrator whitted|path] [--max-bounces N] [--clamp-indirect X]\n"
				"            [--tonemap none|aces|agx] [--exposure EV]\n"
				"            [--bloom S] [--bloom-radius R] [--bloom-threshold T] [--glare S] [--glare-streaks 4|6|8]\n"
				"            [--texture-filter on|off] [--grain-frame N] [--gpu] [--sequence LIST]\n"
				"            [--noise-target T [--max-samples M]]\n"
				"            [--impulse-response OUT.wav [--ir-rays N] [--ir-seconds S] [--ir-order K] [--ir-radius M]]\n"
				"            < scene.ray > image.ppm" << endl;
			return 1;
		}
	}

	// one frame from stdin to stdout, or with --sequence each frame its LIST names
	std::ifstream seqList;
	if( !sequencePath.empty() ){
		seqList.open( sequencePath );
		if( !seqList ){ cerr << "--sequence: cannot read '" << sequencePath << "'" << endl;  return 1; }
		meshSurface::cacheFiles = true;		// static OBJ files parsed once (mesh.h)
	}
	const bool cliAdaptive = adaptive;		// initBaseCount turns it off for a small n
	const int cliThreads = numThreads;		// capped per frame by its tile count
	const uint64_t cliGrainFrame = grainFrame;
	for( int frameNo = 0; ; frameNo++ ){
		numThreads = cliThreads;
		grainFrame = cliGrainFrame;
		std::istream* in = &cin;
		std::ifstream frameIn;
		FILE* frameOut = stdout;
		if( seqList.is_open() ){
			std::string line, inPath, outPath;
			while( std::getline( seqList, line ) && line.find_first_not_of( " \t\r" ) == std::string::npos ) {}
			std::istringstream ls( line );
			if( !( ls >> inPath >> outPath ) )
				break;
			uint64_t g;
			if( ls >> g ) grainFrame = g;
			frameIn.open( inPath );
			frameOut = fopen( outPath.c_str(), "wb" );
			if( !frameIn || !frameOut ){
				cerr << "--sequence: cannot read '" << inPath << "' or write '" << outPath << "'" << endl;
				return 1;
			}
			in = &frameIn;
			// a fresh scene, as a new process would start with (globals are zeroed, then built)
			if( frameNo > 0 ){
				scene.freeContents();
				scene.~Scene();  std::memset( (void*)&scene, 0, sizeof( scene ) );  new( &scene ) Scene();
				view.~view_t();  std::memset( (void*)&view, 0, sizeof( view ) );  new( &view ) view_t();
				sceneDenoise = false;
				sceneNoiseTarget = 0.0;  sceneNoiseMax = 0;
				refinedPixels = 0;
				adaptive = cliAdaptive;
			}
			cerr << "sequence: frame " << frameNo << ": " << inPath << " -> " << outPath << endl;
		}
		// Read in the data (through a line counter, so parse warnings name the scene line)
		{
			LineCountingBuf lineCounter( in->rdbuf() );
			std::streambuf* original = in->rdbuf( &lineCounter );
			sceneLineCounter() = &lineCounter;
			frame_read( *in );
			if( meshSurface::cacheFiles ) meshSurface::endFrame();
			sceneLineCounter() = nullptr;
			in->rdbuf( original );
		}
		cameraInit();
		RenderSettings& rs = scene.settings;
		if( cliIntegrator >= 0 )	rs.integrator = (Integrator)cliIntegrator;
		if( cliMaxBounces >= 0 )	rs.maxBounces = cliMaxBounces;
		if( cliTonemap >= 0 )		rs.tonemap = (ToneMap)cliTonemap;
		if( !std::isnan( cliExposure ) )	rs.exposure = cliExposure;
		if( !std::isnan( cliClamp ) )		rs.clampIndirect = cliClamp;
		if( !std::isnan( cliBloom ) )			rs.post.bloom = cliBloom;
		if( !std::isnan( cliBloomRadius ) )		rs.post.bloomRadius = cliBloomRadius;
		if( !std::isnan( cliBloomThreshold ) )	rs.post.bloomThreshold = cliBloomThreshold;
		if( !std::isnan( cliGlare ) )			rs.post.glare = cliGlare;
		if( cliGlareStreaks )					rs.post.glareStreaks = cliGlareStreaks;
		if( cliTexFilter >= 0 )					rs.textureFilter = cliTexFilter == 1;
		texfilter::enabled = rs.textureFilter;
		if( !rs.textureFilter )
			cerr << "texture_filter: off (point samples, as before)" << endl;
		if( rs.integrator == INTEGRATOR_PATH ){
			cerr << "integrator: path, max_bounces " << rs.maxBounces << ", clamp_indirect " << rs.clampIndirect << endl;
			scene.buildEmitters();
			scene.buildFog();
			scene.buildEnvironment();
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

		// ink lines (mrt-72): does any material draw them?
		inkAny = false;
		inkOrder.clear();
		for( surface_t* s : *scene.getSurfaceList() )
			if( s->getMaterial()->hasInkLines() ){ inkAny = true;  break; }
		if( inkAny ){
			int i = 0;
			for( surface_t* s : *scene.getSurfaceList() ) inkOrder[s] = i++;
		}

		// --gpu renders the image on the GPU, which builds its own accelerator
		const bool gpuImage = useGpu && ir.path.empty();

		// build the ray-query accelerator over the scene's surfaces
		Accel* accel = NULL;
		if( !gpuImage ){
			auto buildStart = std::chrono::steady_clock::now();
			accel = makeAccel( accelName, *scene.getSurfaceList() );
			if( !accel ){
				cerr << "unknown or unavailable --accel '" << accelName << "'; use "
					<< availableAccelNames() << endl;
				return 2;
			}
			scene.setAccel( accel );
			cerr << "accel: " << accel->name() << ", built in "
				<< std::chrono::duration<double, std::milli>(
						std::chrono::steady_clock::now() - buildStart ).count()
				<< " ms" << endl;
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
		if( rs.integrator == INTEGRATOR_PATH && !gpuImage )
			scene.buildCausticMap( std::max( 1, numThreads ), seed );
		else if( rs.causticPhotons > 0 && rs.integrator != INTEGRATOR_PATH )
			cerr << "caustics: ignored (they need `integrator path`)" << endl;

		if( numThreads < 1 )
			numThreads = 1;

		// set some globals
		n = view.getSamplingSize();
		if( n < 1 )
			n = 1;
		if( n > MAX_N )
			n = MAX_N;
		nSqrd = n*n;
		sampling_size = 1.0/n;

		const int numTiles = (int)( ( cam.numX + TILE - 1 ) / TILE ) * (int)( ( cam.numY + TILE - 1 ) / TILE );
		if( numThreads > numTiles )		// more threads than tiles would idle
			numThreads = numTiles;

		initBaseCount();
		// noise-target sampling (mrt-76): rounds of doubling sample counts, so a power of 2
		noiseTarget = cliNoiseTarget >= 0.0 ? cliNoiseTarget : sceneNoiseTarget;
		noiseMode = noiseTarget > 0.0;
		if( noiseMode ){
			const int m = cliNoiseMax > 0 ? cliNoiseMax : sceneNoiseMax > 0 ? sceneNoiseMax : 1024;
			noiseMax = (int)nextPow2( (uint32_t)std::max( 16, std::min( m, 1 << 16 ) ) );
			adaptive = false;
		}
		finalImage.assign( (size_t)cam.numX * cam.numY, gmVector3() );
		const bool denoise = denoiseOpt >= 0 ? denoiseOpt == 1 : sceneDenoise;
		if( denoise && !denoiseAvailable() )
			cerr << "denoise: mray was built without Open Image Denoise (Fedora: sudo dnf install oidn-devel,"
				" then make); writing the image without denoising" << endl;
		wantAov = denoise && denoiseAvailable();
		if( wantAov ){
			aovAlbedo.assign( finalImage.size(), gmVector3() );
			aovNormal.assign( finalImage.size(), gmVector3() );
			aovInk.assign( finalImage.size(), 0.0f );
		}
		if( adaptive ){
			baseMean.assign( finalImage.size(), gmVector3() );
			refineFlag.assign( finalImage.size(), 0 );
		}
		if( cam.pickLambda && rs.integrator == INTEGRATOR_PATH && !scene.isSpectralOn() )
			cerr << "lens/diffraction: each camera ray carries one wavelength (RGB weights of its colour)" << endl;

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
			gc.lens = &tracedLens.L;  gc.psf = &psfTable;
			GpuRenderOptions go;
			go.samples = nSqrd;  go.seed = seed;  go.stratify = stratify;  go.wantAov = wantAov;
			go.adaptive = adaptive;  go.threshold = thrSample;  go.warm = seqList.is_open();
			go.noiseTarget = noiseMode ? noiseTarget : 0.0;  go.noiseMax = noiseMax;
			if( !gpuRender( scene, gc, go, finalImage, aovAlbedo, aovNormal, aovInk ) ){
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

		if( noiseMode )
			renderNoiseTarget( numThreads, numTiles );
		else
		runTiles( numThreads, numTiles, adaptive ? "pass 1" : "render", renderTile );
		if( adaptive ){
			runTiles( numThreads, numTiles, "pass 2", refineTile );
			size_t total = finalImage.size();
			double perPixel = ( (double)total * baseCount + (double)refinedPixels * ( nSqrd - baseCount ) ) / total;
			cerr << refinedPixels << " of " << total << " pixels (" << ( 100.0 * refinedPixels / total )
				<< "%) took all " << nSqrd << " samples; " << perPixel << " samples per pixel on average." << endl;
		}
		}

		if( wantAov ){
			auto t0 = std::chrono::steady_clock::now();
			// path tracing is HDR: keep values over 1 for the tone map
			const bool hdr = rs.integrator == INTEGRATOR_PATH || rs.tonemap != TONEMAP_NONE;
			if( denoiseImage( finalImage, aovAlbedo, aovNormal, aovInk, cam.numX, cam.numY, numThreads, hdr ) )
				cerr << "denoised in " << std::chrono::duration<double, std::milli>(
						std::chrono::steady_clock::now() - t0 ).count() << " ms" << endl;
		}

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

		// bloom and glare (bloom.h): after the denoiser, before the tone map
		if( rs.post.on() ){
			auto t0 = std::chrono::steady_clock::now();
			applyBloomGlare( finalImage, cam.numX, cam.numY, rs.post, rs.exposure, numThreads );
			cerr << "bloom/glare: " << std::chrono::duration<double, std::milli>(
					std::chrono::steady_clock::now() - t0 ).count() << " ms" << endl;
		}

		if( cam.lens.vignette > 0.0 || cam.lens.naturalVignette > 0.0 )
			applyVignette( finalImage, cam.numX, cam.numY, cam.lens, cam.halfDiag / -cam.wr );

		// the film's grains (mrt-76, film_grains.h): the tone-mapped image developed on grains
		std::vector<gmVector3> developed;
		if( view.getFilmGrains().on() ){
			auto t0 = std::chrono::steady_clock::now();
			developed.resize( finalImage.size() );
			for( size_t i = 0; i < finalImage.size(); i++ )
				developed[i] = tonemap::apply( finalImage[i], rs.tonemap, rs.exposure );
			developFilm( developed, cam.numX, cam.numY, view.getFilmGrains(), seed, grainFrame, numThreads );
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
			gmVector3 c = developed.empty() ? tonemap::apply( finalImage[i], rs.tonemap, rs.exposure ) : developed[i];
			if( grain ) c = grain->apply( c, i % cam.numX, i / cam.numX );
			for( int ch = 0; ch < 3; ch++ ){
				out += std::to_string( (int)( 255 * c[ch] ) );
				out += ' ';
			}
		}
		fwrite( out.data(), 1, out.size(), frameOut );

		delete accel;
		if( frameOut != stdout ) fclose( frameOut );
		if( !seqList.is_open() ) break;
	}
	return( 0 );
}
