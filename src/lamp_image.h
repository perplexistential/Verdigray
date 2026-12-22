// *****************************************************************************
//    file: lamp_image.h
// purpose: A lamp seen through glass alone, found on purpose (mrt-182, `lamp_images`, on by
//          default): eye, glass, lamp. A camera path finds it only when it happens to come out at
//          the lamp. Where the lamp's image fills a share q of a pixel, a find is 1 / q times
//          the light there, and at the rim of any glass q goes to 0: bright dots. No lamp path
//          helps, as there is no matt surface to join (lamp_paths.h). And light led round inside
//          a glass by total reflection comes out by ways of dozens of surfaces, each seen in
//          slivers that no search for the images is sure to meet.
//
// So nothing is searched for. Every pixel that shows glass, and those beside it, gets `points`
// film points of its own, spread evenly over it. Each goes through the glass both ways at every
// surface and meets a lamp by whatever way it is seen. With n camera samples a pixel, k the
// expected number of camera branches that keep to a way (glass_split.h), T the light it lets
// through and Le the lamp's radiance, the finds at a film point have the density
//   S = n k + points x share( T ),  share( T ) = min( 1, T / FAINT )
// per pixel of film, and each of them, the camera's or a point's, adds T Le / S: the balance
// heuristic, whose weights add to 1 (Veach 1997, 9.2). share() is the chance a point's branch has
// to go on, so that faint ways need few rays and none is cut off. One find is then
// at most Le x max( T, FAINT ) / points, by any way, however small the image: `points` is the
// count that makes this LIMIT of white, and the camera's samples are not needed for it.
//
// Left to the camera alone: glass so small that no ray of the first pass meets it in the pixel
// or beside it, and ways of over FAR surfaces.
// *****************************************************************************

#ifndef LAMP_IMAGE_H
#define LAMP_IMAGE_H

#include <atomic>
#include <cstdint>
#include <vector>
#include <gmVec3.h>

namespace lampimage {

const double LIMIT = 0.02;		// the most one find brings its pixel, of white at the picture's exposure
const double FAINT = 0.1;		// (sets the cost and the noise, not the limit; at 1, with 2.3 times fewer rays, a faint dot was left)
const int MOST = 1 << 20;		// points a pixel; a lamp too bright for them has a higher limit, which the report gives
const int FAR = 1000;			// surfaces (RenderSettings::PATH_SAFETY ends paths at 1024)
const int GRID = 4;				// rays a pixel's side that look for glass

inline double share( double T ){ return T < FAINT ? T / FAINT : 1.0; }

// a way through glass alone from a film point to a lamp (LampPaths::lights)
struct Way { int lamp;  gmVector3 T;  double k; };	// k: camera branches that keep to it, expected

struct Table {
	bool on = false;
	double n = 0.0;				// camera samples a pixel
	int points = 0;				// an open pixel's own
	double limit = 0.0;			// the most one find brings, linear
	std::vector<char> open;		// by pixel
	std::vector<int> pixels;	// the open ones
};

// for the report: the light found, unweighted
struct Counts {
	std::atomic<double> byCamera{ 0.0 }, byPoints{ 0.0 }, missed{ 0.0 };	// missed: by the camera, in other pixels
	std::atomic<uint64_t> finds{ 0 }, misses{ 0 }, strong{ 0 }, hits{ 0 };	// strong: misses that brought their pixel over the limit
};
extern Counts counts;

}

#endif
