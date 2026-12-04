// *****************************************************************************
//    file: lens.h
// purpose: Lens character, set in the view block; every word is off by default.
//
//   bokeh_cat_eye C       optical vignetting of the aperture: toward the frame's
//                         edges it is clipped by a second circle, the lens barrel,
//                         shifted by C x (distance from centre / half diagonal), so
//                         out-of-focus highlights become cat's eyes (mray.cc).
//   lens_distortion K     in the camera ray: the pinhole ray at radius r (1 at the
//                         corner) looks where r (1 + K r^2) would: K > 0 barrel,
//                         K < 0 pincushion.
//   chromatic_aberration S  lateral colour: the red image is magnified by 1 + S, the
//                         blue by 1 - S. Done on the finished linear image: a
//                         wavelength-dependent magnification is exactly an image-space
//                         scale, while tracing it would cost three rays a sample or
//                         colour noise. Taps spread across the spectrum, so fringes
//                         are continuous. No longitudinal (focus) colour.
//   vignette S            artistic: 1 - S + S cos^4(atan r), r = 1 at the corner
//                         (S = 1 leaves the corners 25% of the light)
//   natural_vignette S    physical: the cos^4 law at the view's own field angle,
//                         blended by S (1 = all of it)
//   film_grain S [size]   after the tone map: monochrome Gaussian grain, standard
//                         deviation S in display values at mid grey, less toward
//                         black and white; size = grain pitch in pixels (default 1.5).
//                         Hashed from --seed and --grain-frame.
//
// Order: denoise, chromatic aberration, bloom, vignette, tone map, grain.
// *****************************************************************************
#ifndef LENS_H
#define LENS_H

#include <gm.h>
#include <cstdint>
#include <vector>

struct LensSettings {
	double catEye = 0.0;
	double distortion = 0.0;
	double chromatic = 0.0;
	double vignette = 0.0;
	double naturalVignette = 0.0;
	double grain = 0.0;
	double grainSize = 1.5;
};

// lateral chromatic aberration of img (w x h, linear), in place
void applyChromaticAberration( std::vector<gmVector3>& img, int w, int h, double s, int numThreads );

// vignetting of img in place; halfDiagTan: tangent of the field angle at the corner
void applyVignette( std::vector<gmVector3>& img, int w, int h, const LensSettings& s, double halfDiagTan );

class FilmGrain {
public:
	FilmGrain( int w, int h, double strength, double size, uint64_t seed, uint64_t frame );
	// pixel (x, y)'s display colour with grain added, clamped to [0,1]
	gmVector3 apply( const gmVector3& c, int x, int y ) const;
private:
	double strength, size;
	int cols;
	std::vector<float> lattice;		// unit Gaussians, one per grain
};

#endif
