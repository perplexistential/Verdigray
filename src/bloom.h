// *****************************************************************************
//    file: bloom.h
// purpose: Bloom and glare, both traced in the camera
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
//                    an `aperture`); S only says that there are some
// *****************************************************************************
#ifndef BLOOM_H
#define BLOOM_H

struct BloomSettings {
	double bloom = 0.0;				// strength (0 = off)
	bool   bloomEye = false;		// `bloom eye`: the eye's wing mass
	double glare = 0.0;				// over 0: traced stars
};

#endif
