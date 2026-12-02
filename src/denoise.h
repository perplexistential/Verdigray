// *****************************************************************************
//    file: denoise.h
// purpose: Open Image Denoise (Intel OIDN 2.x, optional, like Embree) on the
//          rendered float image, before it is written as 8 bits.
// *****************************************************************************

#ifndef DENOISE_H
#define DENOISE_H

#include <vector>
#include <gm.h>

// was mray built with OIDN?
bool denoiseAvailable( void );

// Denoise img (w x h, row 0 first) in place, guided by the first-hit albedo and
// normal (per-pixel means over its samples). ink[i] is the share of pixel i's
// samples whose first hit is NPR ink: that share of the pixel keeps its own colour.
// hdr: keep denoised values above 1 (for the tone map); otherwise clamp to [0,1].
// Returns false (image untouched) if OIDN is missing or fails; says why on stderr.
bool denoiseImage( std::vector<gmVector3>& img, const std::vector<gmVector3>& albedo,
		const std::vector<gmVector3>& normal, const std::vector<float>& ink,
		int w, int h, int numThreads, bool hdr = false );

#endif
