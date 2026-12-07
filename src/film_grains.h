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
// emulsion. Where the light developed a grain, the film is opaque; elsewhere it is
// clear. A pixel is the share of its area covered by developed grains, seen
// through the enlarger's (or scanner's) blur. In the Boolean model the developed
// grains are discs of radius r (mean R pixels, log-normal with `spread` = std /
// mean), centred at a Poisson process of density
//     lambda(x) = 1 / (pi E[r^2]) log( 1 / (1 - u(x)) ),
// which makes the expected covered share exactly u(x): the image's value there.
// u is the film's developed density for the exposure that reached it, i.e. the
// light the ray tracer computed passed through the film's characteristic curve
// (`tonemap`, which plays the H&D curve; with `tonemap none`, the exposure clamped).
// Each output pixel takes `samples` points of the film plane spread by a Gaussian
// (sigma 0.8 pixel, Newson's default for zoom 1) and counts the ones covered by a
// grain; grains are generated cell by cell from a hash of the cell, the colour
// layer and --seed / --grain-frame, so the grain is fixed in the film, and colour
// film's three layers have their own grains.
//
// This replaces the image's values by the developed film: the grain IS the image,
// not noise added to it. (`film_grain S` is the old image-space option: Gaussian
// noise after the tone map, fast.)
// *****************************************************************************

#ifndef FILM_GRAINS_H
#define FILM_GRAINS_H

#include <gm.h>
#include <cstdint>
#include <vector>

struct FilmGrainSettings {
	double radius = 0.0;		// mean grain radius in pixels; 0 = off
	double spread = 0.0;		// log-normal: std / mean of the radius
	int    samples = 64;		// film-plane points per pixel per colour layer
	bool on( void ) const { return radius > 0.0; }
};

// img: display values (after the tone map), w x h; replaced by the developed film
void developFilm( std::vector<gmVector3>& img, int w, int h, const FilmGrainSettings& s,
		uint64_t seed, uint64_t frame, int numThreads );

#endif
