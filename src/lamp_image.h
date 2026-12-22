// *****************************************************************************
//    file: lamp_image.h
// purpose: A lamp seen through glass alone, found on purpose (mrt-182, `lamp_images`, on by
//          default): eye, glass, lamp. A camera path finds it only when it happens to come out at
//          the lamp. Where the lamp's image fills a share q of a pixel, a find is 1 / q times
//          the light there, and at the rim of any glass q goes to 0: bright dots. No lamp path
//          helps, as there is no matt surface to join (lamp_paths.h).
//
// Before the picture the images are looked for: rays of a grid over the film go through the
// glass, both ways at each surface; where one comes out near a lamp, Newton's method on the
// film point leads it there. Round the part of an image that lies in one pixel a rectangle of
// film is put, with the chain of surfaces it was found by (mesh_join.h) and its lamp: a box.
// From there the image is followed into the pixels around.
//
// The picture: `count` evenly spread film points in each box are followed through its chain,
// with no choice made on the way. With n camera samples a pixel, k(x) the expected number of
// camera branches that keep to the chain, T the light it lets through and Le the lamp's
// radiance, the finds at film point x have the density
//   S(x) = n k(x) + the sum of count / area over the pixel's boxes of this chain and lamp that hold x
// per pixel of film, and each of them, the camera's or a box's, adds T Le / S(x): the balance
// heuristic, whose weights add to 1 (Veach 1997, 9.2). So one find in a box is never more than
// 1 / (count x the share of the box the image fills) of the light of its own image, however
// small that is. The derivatives and Newton's steps only place the boxes, they are in no
// density: a bad box, or an image not found, costs noise and never light.
// *****************************************************************************

#ifndef LAMP_IMAGE_H
#define LAMP_IMAGE_H

#include <atomic>
#include <cstdint>
#include <vector>
#include <gmVec3.h>
#include "hit.h"

class Light;
class surface_t;

namespace lampimage {

enum { FINDS = 40, MOST = 256, RASTER = 8, COMBS = 8, TEETH = 500000 };	// finds wanted in a box; its most points; the fit looks at RASTER^2 points; the search for strips: lines each way in a pixel, points on one over the whole film's width
const double SEEN = 0.01;	// of white, exposed: one find may add this much to a pixel by the camera alone, no box for less
const double DOT = 0.05;	// ... and this much is a dot. Where a chain that could make one lives in strips, thinner than any search is sure to
							//  find, one box over all of the pixel has so many points that no find in it can bring half of this
const int SURE = 1 << 16;	//  ... at most
const double WHOLE = 0.75;	// an image that fills this much of a pixel is the camera's alone

// how a chain (mesh_join.h) comes out of the glass: the ray, its derivatives by the film point,
//  and what it meets
struct Exit {
	gmVector3 from, d, df[2], dd[2];
	double scale = 1.0;			// (meshChain's, to go on from here)
	surface_t* s = nullptr;		// the glass it goes on into, where and how
	hit_t hit;
	gmVector3 p;
	Light* lamp = nullptr;		// a traced light's front, with nothing before it
};

// film points c + s e[0] + t e[1], s and t in [-1, 1], in pixel `pixel`
struct Box {
	int pixel, lamp;			// lamp: LampTracer::lights' number
	uint64_t key;
	uint32_t bits;
	int len, count;				// count 0: the image fills the pixel, and has no box
	double c[2], e[2][2];
	double at[2];				// a film point where the chain meets the lamp
	double density( void ) const { return count / ( 4.0 * fabs( e[0][0] * e[1][1] - e[0][1] * e[1][0] ) ); }
	bool holds( double x, double y ) const {
		const double det = e[0][0] * e[1][1] - e[0][1] * e[1][0], dx = x - c[0], dy = y - c[1];
		return fabs( dx * e[1][1] - dy * e[1][0] ) <= fabs( det ) && fabs( dy * e[0][0] - dx * e[0][1] ) <= fabs( det );
	}
};

struct Table {
	bool on = false;
	double n = 0.0;				// camera samples a pixel
	std::vector<Box> boxes;		// by pixel: pixel p's are first[p] .. first[p + 1] - 1
	std::vector<int> first;
};

// for the report: the light of this kind without its weights, where a box holds the film point, by the camera's paths and
//  by the boxes (two estimates of one number: a gap over the noise is a fault in a density);
//  and the light the camera found with no box: the image fills the pixel, or the search missed it
struct Counts { std::atomic<double> byCamera{ 0.0 }, byBoxes{ 0.0 }, whole{ 0.0 }, missed{ 0.0 };  std::atomic<uint64_t> points{ 0 }, hits{ 0 }, finds{ 0 }, misses{ 0 }; };
extern Counts counts;

}	// namespace lampimage

#endif
