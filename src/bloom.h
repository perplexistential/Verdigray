// *****************************************************************************
//    file: bloom.h
// purpose: Bloom and glare. mrt-92: by default both are TRACED in the camera
//          (mray.cc samplePixel, camera_optics.h glareScatter; the GPU the same):
//
//   bloom S          veiling glare: with probability S each camera sample is
//                    scattered by the eye's PSF wings (Vos 1984, as in Spencer et
//                    al., "Physically-Based Glare Effects for Digital Images",
//                    SIGGRAPH 1995; the default and only scatter model), so bright
//                    lamps glow and veil what is near them, and the light the glow
//                    takes comes out of the rest of the image (energy is kept).
//                    The wings reach 90 degrees, so what they carry past the
//                    frame's edge is lost, as in a real eye: a lamp at the centre
//                    of a ~45 degree frame loses ~2.35% with `bloom eye`, lamps
//                    near the edge more; a uniform scene keeps its mean exactly.
//   bloom eye        S = the eye's own scattered share (the wings' mass, ~0.6)
//   glare S          traced stars: turns on `diffraction on` (traced_camera.h), the
//                    aperture's Fraunhofer PSF on every camera ray (needs `lens` or
//                    an `aperture`); S and glare_streaks only matter image-space
//
//          The image-space fast options, a post-process on the linear image, after
//          the denoiser and before the tone map (tonemap.h), only when asked for:
//
//   bloom_image on   `bloom S` as below (with `bloom_radius R`, `bloom_threshold T`)
//   glare_image on   `glare S` as below (with `glare_streaks N`)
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
	// mrt-92: bloom and glare are traced in the camera unless these ask for the
	//  image-space versions; bloomEye: `bloom eye` (bloom = the eye's wing mass)
	bool   image = false, glareImage = false, bloomEye = false;

	// the image-space post-process's share: what applyBloomGlare does
	BloomSettings imageSpace( void ) const {
		BloomSettings s = *this;
		if( !image ) s.bloom = 0.0;
		else if( bloomEye ) s.bloom = 0.616;	// `bloom eye` image-space: the Vos wings' mass to 90 degrees
												//  (buildGlareTable logs it as 0.616195), not 1.0
		if( !glareImage ) s.glare = 0.0;
		return s;
	}
	bool on( void ) const { return bloom > 0.0 || glare > 0.0; }
};

// Adds bloom and glare to img (w x h, linear) in place. exposure: the EV the tone
// map will apply, so the threshold is in the luminance as it will be shown.
void applyBloomGlare( std::vector<gmVector3>& img, int w, int h, const BloomSettings& s,
		double exposure, int numThreads );

#endif
