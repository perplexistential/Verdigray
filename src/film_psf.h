// *****************************************************************************
//    file: film_psf.h
// purpose: mrt-198: the lens's diffraction on the film. A perfect lens still spreads
//          every point into its round aperture's Fraunhofer pattern, the Airy
//          pattern (Goodman, Introduction to Fourier Optics, ch. 4 and 6): per unit
//          area of film
//              A(r) = (pi / (4 s^2)) (2 J1(q) / q)^2,   q = pi r / s,
//          s = lambda N in pixels (N the working f-number), its integral 1. Far out it
//          falls as s / (pi^3 r^3) on average, so beside a light 20 times over white
//          the spill still shows a few pixels away: the stepped edges of a clipped
//          reflection (mrt-198, folio topics/verdigray-bright-edges) become the glow
//          a real lens gives them.
//
//          The finished linear picture (each pixel the mean light over its square)
//          is convolved with the pattern summed over the pixel that holds the light
//          and the pixel that gets it (a tent of half-width 1 pixel in x and in y):
//          the light of a pixel spread evenly over it, the pixel it falls on taking
//          what lands on its square. The kernel's values over the whole lattice sum
//          to exactly 1 (Poisson: the tent's transform is 0 at every non-zero
//          integer frequency), so the light is kept; what falls off the frame is
//          lost, as off a sensor. The whole skirt is drawn, frame wide (an FFT):
//          near the centre (r <= R0) by quadrature, beyond by the tent-averaged
//          asymptote s / pi^3 (r^-3 + 3/4 r^-5) (J1's large-argument form, the
//          oscillation averaged by the tent; within 0.3% of the quadrature at R0 = 12, measured).
//
//          Each colour channel is the pattern mixed over wavelength by that
//          channel's own response to white light: spectrum.h's clipped CIE 1931 to
//          linear sRGB weights times spectral.h's reference white (6504 K), in 10 nm
//          bands, so the channel blurs as a sensor channel does under white light.
//
//          Outside the frame nothing is known: each pixel's light is what it gets
//          from the frame over the share of its kernel the frame covers (normalised
//          convolution), so a uniform picture stays uniform to its edges and a
//          highlight on the border is not multiplied by made-up copies.
//          A pixel that is not a finite number is left out of the convolution and put
//          back in its own pixel (Report.nonFinite counts them).
//
// Limits: a perfect round lens (no aberrations, ghosts or blades; the traced `lens`
//          and `diffraction on` draw those); the pattern is the in-focus one, added
//          after the depth of field, not traced with it; light from outside the
//          frame cannot glow in (the edge pixels' cover stands in for it).
// *****************************************************************************
#ifndef FILM_PSF_H
#define FILM_PSF_H

#include <gm.h>
#include <string>
#include <vector>

namespace filmpsf {

// The channel kernels' sizes for a lens of pxPerNm pixels per nm of lambda N
//  (s = lambda_nm x pxPerNm): each channel's mean s (its far skirt is s / pi^3 r^-3),
//  and the centre's own share (what a pixel keeps)
struct Report { double s[3], centre[3], centreDirect[3], ms; int nx, ny; size_t nonFinite; };

// The kernel of one wavelength's s at offset (dx, dy) pixels by Cartesian quadrature,
//  n points a pixel (slow): the reference the near kernel and the far form are checked by
double kernelQuad( double s, int dx, int dy, int n );
double kernelFar( double s, double r );
// The near kernel for offsets dx >= dy >= 0 within R0 (out[k][dy (R0 + 1) + dx]) of
//  the patterns of s[i] mixed by wt[k][i] (each channel's weights sum to 1)
void nearKernel( const std::vector<double>& s, const std::vector<double> wt[3], int R0, std::vector<double> out[3], int numThreads );

// Convolves img (w x h, linear light) in place. false (img untouched) if it cannot
//  get the memory. normalise false: the plain convolution, no cover (for checks)
bool apply( std::vector<gmVector3>& img, int w, int h, double pxPerNm, int numThreads, Report& rep, bool normalise = true );

}

#endif
