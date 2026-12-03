// *****************************************************************************
//    file: bloom.h
// purpose: Bloom and glare, a post-process on the linear image, after the
//          denoiser and before the tone map (tonemap.h): `bloom S`,
//          `bloom_radius R`, `bloom_threshold T`, `glare S`, `glare_streaks N`.
//
//   bright  what glows: each pixel's excess over the luminance T (as seen, i.e.
//           after `exposure`), with a quadratic soft knee from T/2 to 3T/2 so
//           nothing pops in at the threshold. The pixel keeps its hue.
//   bloom   image + S x (the mean of five Gaussian blurs of `bright`, sigmas
//           R/16, R/8, R/4, R/2 and R of the image width): a tight core and a
//           wide soft skirt, round around a square lamp. (A sum of blurs at
//           doubling widths, as in Jimenez, "Next Generation Post Processing in
//           Call of Duty: Advanced Warfare", SIGGRAPH 2014.) Each Gaussian
//           keeps the energy it is given. The wide ones are blurred on a box-
//           reduced copy and scaled back up, so the cost hardly grows with R.
//   glare   image + S x star: N spikes (4, 6 or 8), as a camera aperture's
//           blades diffract. Each spike is `bright` smeared one way with an
//           exponential tail, in a few passes of four taps whose step grows four-
//           fold (Kawase's light streaks, "Frame Buffer Postprocessing Effects
//           in DOUBLE-S.T.E.A.L", GDC 2003), on a reduced copy when the image is
//           wide; the N spikes share the energy.
//
// Light that spreads past the frame's edge is gone, and nothing outside the
// frame glows into it. Written by hand: third_party holds no blur, and a
// separable Gaussian is short.
// *****************************************************************************
#ifndef BLOOM_H
#define BLOOM_H

#include <gm.h>
#include <vector>

struct BloomSettings {
	double bloom = 0.0;				// strength (0 = off)
	double bloomRadius = 0.08;		// the widest blur's sigma, as a fraction of the width
	double bloomThreshold = 1.0;	// luminance above which pixels glow (bloom and glare)
	double glare = 0.0;				// strength (0 = off)
	int    glareStreaks = 6;		// 4, 6 or 8

	bool on( void ) const { return bloom > 0.0 || glare > 0.0; }
};

// Adds bloom and glare to img (w x h, linear) in place. exposure: the EV the tone
// map will apply, so the threshold is in the luminance as it will be shown.
void applyBloomGlare( std::vector<gmVector3>& img, int w, int h, const BloomSettings& s,
		double exposure, int numThreads );

#endif
