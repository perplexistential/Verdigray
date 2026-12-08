// *****************************************************************************
//    file: traced_camera.h
// purpose: The traced camera's set-up on the host (mrt-76): view-block words, the
//          lens prescription, focusing, the exit pupil, the f-number, and the
//          aperture's diffraction table. The per-ray part is camera_optics.h.
//
//   lens NAME|FILE     trace every camera ray through a real lens (Kolb et al. 1995,
//                      pbrt-v4 RealisticCamera), at its own wavelength: dgauss50
//                      (double Gauss 50 mm f/2), wide22 (22 mm wide angle), tele250
//                      (250 mm f/5.6 telephoto), or a file of lines
//                      `radius thickness n_d V_d aperture_diameter` (mm, front
//                      first; n_d 1 for air; a line `0 thickness 0 0 diameter` is
//                      the stop). Chromatic aberration (lateral and longitudinal),
//                      optical and natural vignetting, distortion and the bokeh's
//                      shape all come from the glass. The view's eye is the lens's
//                      entrance pupil; `focus_distance` focuses it by moving the
//                      lens (pbrt-v4 FocusThickLens; 0 or absent: infinity).
//   lens_fstop N       the aperture (default: wide open); `aperture_blades`,
//                      `aperture_rotation` shape the stop
//   lens_film W        film width in mm (default: 35 mm full frame, a 43.27 mm
//                      diagonal, at the view's aspect). With `lens`, the lens and
//                      the film decide the field of view: `vwidth` and `focal` don't
//   lens_units MM      millimetres per scene unit (default 1000: the scene is in metres)
//   diffraction on     every camera ray bends by a draw from the aperture's
//                      Fraunhofer diffraction pattern at its wavelength: the PSF
//                      |FT(aperture)|^2 (Goodman, Introduction to Fourier Optics,
//                      ch. 4), angle = (lambda / D) x the draw, D the entrance
//                      pupil's diameter (the thin lens: 2 x aperture x lens_units).
//                      Stars around bright lights and the halo come from the light.
//                      Needs `lens` or an `aperture`.
// *****************************************************************************

#ifndef TRACED_CAMERA_H
#define TRACED_CAMERA_H

#include <string>
#include <vector>
#include "camera_optics.h"

struct TracedCameraSettings {
	std::string lens;			// "" = off
	double fstop = 0.0;			// 0 = wide open
	double filmWidth = 0.0;		// mm; 0 = from the view
	double mmPerUnit = 1000.0;
	bool   diffraction = false;
};

// What mray.cc and the GPU need, besides the LensSystem.
struct TracedLens {
	optics::LensSystem L = optics::defaultLensSystem();
	double focalLength = 0;		// effective, mm
	double pupilDiameter = 0;	// entrance pupil, mm
	double fNumber = 0;
};

// Builds the lens: prescription, aperture, film (at the view's aspect), focus at
//  focusDist scene units (<= 0: infinity), exit pupil bounds and the exposure
//  normalisation. false + a message on error.
bool buildTracedLens( const TracedCameraSettings& s, double focusDist,
		double aspect, int blades, double bladeRot, TracedLens& out, std::string& err );

// The aperture's Fraunhofer PSF as a sampling table (camera_optics.h samplePsf).
struct PsfTable {
	int   n = 0;				// n x n cells
	float perUnit = 0;			// cells per lambda / D
	std::vector<float> rowCdf, colCdf;
};
// blades < 3: a round aperture
void buildPsfTable( int blades, double bladeRot, PsfTable& t );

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

#endif
