// *****************************************************************************
//    file: film_grains.h
// purpose: `film_grains R [spread]` in the view block (mrt-76): the picture is
//          developed on a film made of grains, after Newson, Delon and Galerne,
//          "A Stochastic Film Grain Model for Resolution-Independent Rendering"
//          (Computer Graphics Forum 36(8), 2017) and Newson et al., "Realistic Film
//          Grain Rendering" (Image Processing On Line 7, 2017), their pixel-wise
//          algorithm.
//
// Film is silver halide grains, scattered at random (a Poisson process) over the
// emulsion. A grain that caught light develops into an opaque speck of silver; the
// rest wash out. A pixel is the share of its area covered by developed grains, seen
// through the enlarger's (or scanner's) blur. As in Newson's Boolean model the grains
// are discs of radius r (mean R pixels, log-normal with `spread` = std / mean); the
// developed ones are rasterised on an 8 x 8 grid per pixel, which the enlarger's
// Gaussian (sigma 0.8 pixel, Newson's default for zoom 1) averages into the pixel;
// grains come cell by cell from a hash of the cell, the colour layer and --seed /
// --grain-frame, so the grain is fixed in the film, and colour film's three layers
// (red-, green- and blue-sensitive) have their own grains.
//
// mrt-85: what develops a grain is the light that reached the film, not a picture.
// The ray tracer's film-plane exposure (the camera samples' radiance at the film,
// linear, before any tone map: lens vignetting, the stars and all) is read at each
// grain's centre, and the grain develops with the probability of catching at least
// one photon (the one-hit theory of the latent image, Silberstein 1922; Nutting 1913):
//     P = 1 - exp( -H r^2 / E[r^2] ),
// H the exposure in units of the film's speed (FILM_SPEED, with the frame's `exposure`),
// so a bigger grain is faster. The grains sit at the density that would cover
// FILM_DMAX of the film if all developed. Out of this comes the film's characteristic
// curve C(H), the mean covered share at an even exposure H. Then the film is scanned
// as a negative is: the covered share is read back through C^-1 to the exposure it
// means (the scanner's linearisation), and that goes on to the frame's tone map like
// any rendered image. So the grain's size, clumping and its noise rising in the
// shadows (few grains caught light there) come from the exposure, and a scene keeps
// its look. Past the shoulder (C near FILM_DMAX) the film is full and clips. Known: the
// scan reads a grainy field's mean a little high (C^-1 is convex: +3% at R 0.1, +8% at
// R 0.3, +30% at R 0.6 on a flat field); a lab calibrates that out with a step wedge. In
// Newson's model the grain density follows a finished image's value; here the
// exposure develops the grains (`film_grain S` is the old image-space option:
// Gaussian noise after the tone map, fast).

#ifndef FILM_GRAINS_H
#define FILM_GRAINS_H

#include <gm.h>
#include <cstdint>
#include <vector>

struct FilmGrainSettings {
	double radius = 0.0;		// mean grain radius in pixels; 0 = off
	double spread = 0.0;		// log-normal: std / mean of the radius
	bool on( void ) const { return radius > 0.0; }
};

constexpr double FILM_DMAX = 0.99;		// the covered share with every grain developed
constexpr double FILM_SPEED = 1.2718;	// exposure units: linear 0.18 x 2^exposure sits mid-curve

// img: in, the film-plane exposure (linear radiance, before the tone map), w x h;
//  out, the developed film scanned back to linear (the same units), for the tone map.
//  exposureEV: the frame's `exposure`
void developFilm( std::vector<gmVector3>& img, int w, int h, const FilmGrainSettings& s, double exposureEV,
		uint64_t seed, uint64_t frame, int numThreads );

#endif
