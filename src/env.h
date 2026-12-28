// *****************************************************************************
//    file: env.h
// purpose: an HDR environment map (image-based lighting) for `integrator path`:
//          the light from everything far away, read from an equirectangular
//          Radiance .hdr (third_party/stb/stb_image.h), looked up by the rays that
//          leave the scene and importance-sampled for next-event estimation.
//
// Scene tokens (RenderSettings, scene.h; scene block or frame):
//   environment path/to/file.hdr   the map (relative to the directory mray runs in;
//                                  render.sh runs in scenes/). `environment off`: none
//   environment_rotate DEG         turn the map DEG degrees about +y (default 0)
//   environment_intensity S        scale its radiance (default 1)
//   environment_visible on|off     whether camera rays see it as the background
//                                  (default on); off: they see `background` as
//                                  before, while bounces, reflections and refraction
//                                  still see (and are lit by) the map
//
// Mapping (the Blender / Poly Haven convention, so a map looks the same way round):
// y is up; the image's top row is straight up, its middle row the horizon, and the
// middle column looks along +x, with +z to the right of it. In the map's own frame
// a direction (x, y, z) is at  u = 1/2 + atan2(z, x) / 2pi,  v = acos(y) / pi.
//
// Sampling: pbrt's image infinite light. pbrt-v4 (Pharr, Jakob, Humphreys,
// "Physically Based Rendering", 4th ed., section 12.5.3, ImageInfiniteLight) builds
// a piecewise-constant 2D distribution (its PiecewiseConstant2D, section A.5.6)
// over the image and samples a texel in proportion to its brightness. pbrt-v4
// stores the map in an equal-area octahedral square; ours stays equirectangular
// (what Poly Haven ships), so, as pbrt-v3 section 14.2.4 (InfiniteAreaLight) does,
// each row is weighted by sin(theta) and the pdf per solid angle is
// p(u, v) / (2 pi^2 sin(theta)). Lookups are bilinear, so a texel's weight is its
// luminance plus a quarter of its brightest neighbour's: the pdf is never zero where
// the bilinear radiance is not. (pbrt-v4's MIS-compensated distribution is not done.)
// Caustic photons are not emitted from the environment (photon.cc): the map lights
// glass and liquids by path tracing, and (mrt-202) by the lamp paths (lamp_paths.h).
// *****************************************************************************

#ifndef ENV_H
#define ENV_H

#include <gm.h>
#include <string>
#include <vector>
#include "lamp_thin.h"

class EnvMap {
	public:
		// reads the map and builds the distribution; false (and a message) on error
		bool load( const std::string& path );
		static void look( const std::string& path );	// notes it if it cannot be read (file_stamp.h miss)
		void setRotation( double degrees );
		void setIntensity( double s ){ intensity = s; }

		// the radiance arriving from (unit) direction dir: bilinear, x intensity
		gmVector3 Le( const gmVector3& dir ) const;
		// a direction wi drawn in proportion to the map's brightness from the 2D
		//  sample (u0, u1); pdf: its density per solid angle (0: no sample).
		//  Returns Le(wi)
		gmVector3 sample( double u0, double u1, gmVector3& wi, double& pdf ) const;
		// the density per solid angle with which sample() picks dir
		double pdf( const gmVector3& dir ) const;

		// the brightest radiance it can give, in any channel
		double top( void ) const;

		// mrt-202 (lamp_thin.h): its small bright lights, added to `out`: about each texel over `least`, the brightest first, what is
		//  joined to it and over a 50th of it. Not those wider than `wide` (radius, radians): their number is returned
		int brightSpots( double least, double wide, std::vector<lampthin::Light>& out ) const;

		int width( void ) const { return w; }
		int height( void ) const { return h; }

		// mray --gpu copies the scene from here (gpu/gpu_host.cc); reads only
		friend class GpuSceneBuilder;

	private:
		int w = 0, h = 0;
		std::vector<float>  rgb;		// w x h x 3, top row first, linear radiance
		std::vector<double> func;		// w x h: the sampling weight of each texel
		std::vector<double> condCdf;	// h rows of w + 1: each row's CDF over columns
		std::vector<double> rowInt;		// h: each row's mean weight
		std::vector<double> margCdf;	// h + 1: the CDF over rows
		double funcInt = 0.0;			// the mean weight over the whole map
		double intensity = 1.0;
		double cosR = 1.0, sinR = 0.0;	// the rotation about +y

		gmVector3 texel( int x, int y ) const;
		// world direction <-> map (u, v) in [0,1]^2
		void toUV( const gmVector3& dir, double& u, double& v ) const;
		double texelPdfUV( double u, double v ) const;
};

#endif
