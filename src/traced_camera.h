// *****************************************************************************
//    file: traced_camera.h
// purpose: The traced camera's set-up on the host (mrt-76): view-block words, the
//          lens prescription, focusing, the exit pupil, the f-number, and the
//          aperture's diffraction table. The per-ray part is camera_optics.h.
//
//   lens NAME|FILE     trace every camera ray through a real lens (Kolb et al. 1995,
//                      pbrt-v4 RealisticCamera), at its own wavelength: dgauss50
//                      (double Gauss 50 mm f/2), wide22 (22 mm wide angle), tele250
//                      (250 mm f/5.6 telephoto), wide14 (14.2 mm f/2.8 rectilinear
//                      ultra-wide, 114 degree field, one asphere; mrt-111),
//                      fisheye10 (10 mm f/4 fisheye, 156 degree field; mrt-111), or
//                      a file of lines `radius thickness n_d V_d aperture_diameter
//                      [A B C D E]` (mm, front first; n_d 1 for air; a line `0
//                      thickness 0 0 diameter` is the stop; A..E an even asphere,
//                      X = R(1 - sqrt(1 - H^2/R^2)) + A H^2 + B H^4 + ... + E H^10). Chromatic aberration (lateral and longitudinal),
//                      optical and natural vignetting, distortion and the bokeh's
//                      shape all come from the glass. The view's eye is the lens's
//                      entrance pupil; `focus_distance` focuses it by moving the
//                      lens (pbrt-v4 FocusThickLens; 0 or absent: infinity).
//   lens_fstop N       the aperture (default: wide open); `aperture_blades`,
//                      `aperture_rotation` shape the stop
//   lens_film W        film width in mm. Absent, the film is as wide as the lens's
//                      chief ray at the view's horizontal half-angle (focused, so
//                      focus breathing and the edge's distortion included) lands,
//                      so the frame is the view's horizontal field (mrt-109; until
//                      then 35 mm full frame, which framed tighter, t-4258e5)
//   lens_units MM      millimetres per scene unit (default 1000: the scene is in metres)
//   lens_model M       mrt-109: `traced` (default) or `thin`. With traced, a view that
//                      uses the thin lens or the image-space lens words (`aperture`,
//                      `chromatic_aberration`, `vignette`, `natural_vignette`,
//                      `lens_distortion`, `bokeh_cat_eye`) and no `lens` gets a traced
//                      lens chosen for it (autoTracedLens below); `thin` keeps those
//                      shortcuts as they were. CLI: --lens-model thin|traced.
//   diffraction on     every camera ray bends by a draw from the aperture's
//                      Fraunhofer diffraction pattern at its wavelength: the PSF
//                      |FT(aperture)|^2 (Goodman, Introduction to Fourier Optics,
//                      ch. 4), angle = (lambda / D) x the draw, D the entrance
//                      pupil's diameter (the thin lens: 2 x aperture x lens_units).
//                      Stars around bright lights and the halo come from the light.
//                      Needs `lens` or an `aperture`.
//   film_diffraction on|off  mrt-198 (film_psf.h): the lens's diffraction pattern
//                      spread over the finished linear picture, each pixel's light
//                      to its neighbours (the glow a real lens gives a reflection far
//                      over white, in place of a clipped stair-step edge), at the
//                      view's f-number: a `lens` (or the traced stand-in for the thin
//                      lens) its own; `lens_model thin` with an `aperture` f / D; a
//                      pinhole `lens_fstop`, else f/8 on a `lens_film` (else 36 mm)
//                      wide film (a pinhole with image-space lens words gets the
//                      traced stand-in lens, autoTracedLens: f/16 unless lens_fstop). Default: off, for
//                      every scene (a step over the finished
//                      picture may hide what the tracer gets wrong). Never with `diffraction on` or traced `glare`,
//                      which trace the same pattern, nor with `glare_image`. CLI: --film-diffraction on|off.
//                      Off: the picture is the same, byte for byte, as without it.
// *****************************************************************************

#ifndef TRACED_CAMERA_H
#define TRACED_CAMERA_H

#include <string>
#include <vector>
#include "camera_optics.h"
#include "glare_aim.h"

struct TracedCameraSettings {
	std::string lens;			// "" = off
	double fstop = 0.0;			// 0 = wide open
	double filmWidth = 0.0;		// mm; 0 = from the view
	double mmPerUnit = 1000.0;
	bool   diffraction = false;
	int    filmDiffraction = -1;	// film_diffraction: 1 on, 0 off, -1 not said (off, mray.cc)
	int    model = 0;			// lens_model: 0 traced (default), 1 thin; the CLI's wins
	// set by mray.cc, not by words:
	double fitTanX = 0.0;		// tan of the view's horizontal half-angle: the film's fit (filmWidth 0)
	double scaleToF = 0.0;		// > 0: the prescription scaled to this focal length (mm)...
	double pupilMm = 0.0;		// ...and further up if this entrance pupil (mm) needs it; the f-number = f / it
};

// mrt-109: the traced lens that stands in for the thin lens and the image-space lens
//  words (lens_model traced, the default). In: the view's tan of its horizontal
//  half-angle and aspect, the thin lens's radius (scene units; 0 = pinhole), the
//  user's settings (lens_units, lens_fstop, lens_film, diffraction kept). Out: the
//  settings for buildTracedLens:
//   - the design by the half-diagonal field's 35 mm-equivalent focal length f_eq =
//     21.63 mm / tan(half-diagonal): under 33 mm wide22, under 112 mm dgauss50, else
//     tele250 (the geometric means of 22, 50 and 250); past wide22's 38 degree
//     design half field (half-diagonal), wide14 (mrt-111; fisheye10 only by name);
//   - scaled to f_eq (full-frame film), then further up if the thin lens's pupil
//     D = 2 x radius x lens_units mm is wider than the design opens (f_eq / N_open):
//     D is kept exactly, so the depth of field (blur angle D |1/z - 1/z_focus|) and
//     the diffraction (lambda / D) are the thin lens's; the f-number is f / D;
//   - a pinhole (radius 0, the other words only): f/16 (lens_fstop if given).
void autoTracedLens( double tanHalfX, double aspect, double apertureUnits, TracedCameraSettings& s );

// What mray.cc and the GPU need, besides the LensSystem.
struct TracedLens {
	optics::LensSystem L = optics::defaultLensSystem();
	double focalLength = 0;		// effective, mm
	double pupilDiameter = 0;	// entrance pupil, mm
	double fNumber = 0;
	double scale = 1;			// the prescription's scale (mrt-109 auto lens)
	double fovX = 0;			// the traced horizontal field, degrees (the chief ray at the film's edge)
	double focusShift = 0;		// mm the best focus moved the film from the paraxial focus (mrt-113)
};

// notes a lens that is neither built in nor a readable file (file_stamp.h miss)
void lookForLens( const std::string& lens );

// Builds the lens: prescription, aperture, film (at the view's aspect), focus at
//  focusDist scene units (<= 0: infinity), exit pupil bounds and the exposure
//  normalisation. false + a message on error.
bool buildTracedLens( const TracedCameraSettings& s, double focusDist,
		double aspect, int blades, double bladeRot, TracedLens& out, std::string& err );

// For the lamp paths (gpu/shared/lamp_lens.h): the disc on the entrance pupil's plane that the
//  lens's rays cross (radius, mm), and for film points spread over pixelMm2 the light a pixel
//  gets (gain) and the camera's density at the film's centre (dens), both over cos / area.
//  A very wide lens has rays that run nearly along the plane, and no disc holds those: they are left out, and
//  `least` (lamp.h LensCam) is raised to LAMP_LEAST, so that such light stays the camera's (mrt-211). Else it is
//  not touched. false: nothing gets through
const double LAMP_LEAST = 0.1;		// a cosine to the axis: 84 degrees
bool lampLensSetup( const optics::LensSystem& L, double pixelMm2, double& radius, double& gain, double& dens, double& least );

// The aperture's Fraunhofer PSF as a sampling table (camera_optics.h samplePsf).
struct PsfTable {
	int   n = 0;				// n x n cells
	float perUnit = 0;			// cells per lambda / D
	std::vector<float> rowCdf, colCdf;
};
// blades < 3: a round aperture
void buildPsfTable( int blades, double bladeRot, PsfTable& t );
// mrt-186: its running sums over rows and columns, (n + 1)^2, for psfPixelDensity
void buildPsfSums( const PsfTable& t, std::vector<double>& sums );

// mrt-92: the veiling glare's scatter PSF as a sampling table (camera_optics.h
//  GlareView, glareScatter, glarePdf): the wings of the eye's PSF (Vos 1984, as
//  Spencer et al. 1995 use it), n bins uniform in s = ln(1 + theta / a) out to 90
//  degrees, edges as h = sin^2(theta / 2)
struct GlareTable {
	int   n = 0;
	float a = 0, ds = 0;		// a: radians; ds: the bins' width in s
	std::vector<float> cdf, h;	// n + 1 each
	std::vector<float> dens;	// n: density per steradian (the wings normalised to 1)
	double wingMass = 0;		// the wings' share of the whole PSF (core + wings)
	optics::GlareView view( void ) const { return { cdf.data(), h.data(), dens.data(), n, a, ds }; }
};
void buildGlareTable( GlareTable& t );

// mrt-186: glare_aim.h's map, from the first pass's rays: start, add them, build
struct AimMap {
	std::vector<float> sum, own;		// AimView's; empty: off
	size_t rays = 0;
	bool on( void ) const { return !sum.empty(); }
	optics::AimView view( void ) const { return { sum.data(), own.data() }; }
	void start( void );
	void add( const optics::AimHit* h, size_t n );
	void build( void );
private:
	std::vector<double> cnt, sq, sqOwn;	// per node: rays, and the sums of their squares
};

#endif
