// *****************************************************************************
//    file: lamp_thin.h
// purpose: A small bright light (the sun of an environment map, a lamp) seen by way of thin-walled sheets and films:
//          soap bubbles, coated glass. Points of their own, as lamp_image.h has them for clear glass (mrt-202)
//
// lamp_image.h stops at a sheet and at a film. In a soap bubble the sun is mirrored in every wall, and between the walls over
// and over: images of a ten thousandth of a pixel, each with a few hundredths of the sun. A camera path in thousands meets
// one, and brings all of its light: a dot, in one pixel and not in the next. The points of lamp_image.h are spread by cells of
// a sixteenth of a pixel, and every point goes both ways at every surface: at such images both are too coarse by far.
//
// So here the marks look for the images. From each of BASE x BASE cells of a pixel one ray goes by all ways with a light of at
// least LEAST, with its ray differentials (Igehy 1999). At the end of a way they say how far from there, on the film, the
// middle of a light is seen by the same way, and how large (as the light's cone through the inverse of the 2 x 2 matrix). An
// image that lies in the cell cuts it in 16, which look again, each by that way alone, until the image fills a good part of
// one: a mark, thin::Leaf, for that one way. Its points follow only the way of the mark: they are few and cheap.
//
// A film point and a way's name (thin_leaf.h) have one end, so the two makers are weighed at them: N camera samples of
// which k branches each keep to the way, against P points, per pixel of film (the balance heuristic, Veach 1997, 9.2). P and k
// are the mark's own numbers and both makers read them there, so the weights add to 1 for any marks, good or bad: a mark that is
// missed leaves the light with the camera, whole, and a dot may be left. None is lost and none counted twice. The marks are
// whole before the first camera sample and made by random numbers of their own (Kirk and Arvo 1991, as in lamp_image.h).
// Fog and volumes: as there, a point ends where it would scatter, and the chance is in both densities.
//
// An image missed. The way of a cell may exist in a part of it only (the rim of a bubble, the edge of a film before it), and
// one ray may fall beside that part. So (1) an image that a cell sees beside itself, up to REACH pixels off, is looked for where it
// is said to lie, by that way, from there on as from a cell of its own; (2) a cell looks at the point in it nearest the
// image, then at another; (3) if both fall beside the way but the image as the larger cell saw it reaches in, the cell is
// marked by the larger one's numbers; (4) the cells next to a mark are looked at too: near a rim an image is a bent arc, and the
// matrix, a straight guess, says its place well only close by. Calculated for 49 dots of scenes/iridescence_bubbles.ray, 256 samples:
// what is still missed gives the camera .0004 bright finds a pixel (.02 if a cell looks once and none of (1) to (4) is done), .013 in the worst one.
//
// The CPU traces the marks and the points for both renderers, before the camera's samples: the card's camera paths carry the
// way's name and read the marks (mesh_join.cuh thinWeight).
//
// With a lens of some width, or with motion (mrt-202, `--thin-moves`): an image is still so small, but it moves over the film with the point
// of the lens and the time, so a mark on the film for all of them would be nearly empty. So a point picks these two first, evenly as the
// camera's samples do, and the marks are made for that view alone, by random numbers that only the pixel sets: they are one function of
// pixel, lens point and time. Nothing is kept: where the camera finds such a light it makes the marks of its own view again (seldom:
// the images are small), and both makers read the same numbers, N k against views x P. A pixel looks for itself alone then (AWAY 0), and the
// points and the camera share the lights that are looked for, no others: no find of another lamp has to make marks.
// A traced lens (and diffraction) is met from the scene's side: a view is a point of the entrance pupil's disc, a ray through it has a name on
// the film (that of a thin lens), and its light goes through the glass to the film as a lamp path's does. The share is a function
// of that ray alone, so it does not matter by which wavelength or turn of the glare the camera came to it.
//
// The camera's alone, as before: a way with any other surface in it (a sharp mirror, dispersive or rough glass, relief); the
// lights straight through sheets, which are as large as without them; lights wider than WIDE; glowing surfaces, which nothing looks for
// (a mark's points do find one that lies on their way); spectral scenes. With clamp_indirect on the camera's finds are cut and the points are not, as in lamp_image.h: the mean is then
// nearer the true one, not the same. MRT_POINT_THIN=0 in the environment: all of it off.
// *****************************************************************************

#ifndef LAMP_THIN_H
#define LAMP_THIN_H

#include <atomic>
#include <cstdint>
#include <vector>
#include <gmVec3.h>
#include "gpu/shared/thin_leaf.h"

namespace lampthin {

const int BASE = 4;				// first looks a pixel's side
const int LEVELS = 7;			// cuts, each in 4 x 4: 1 / 4^7 of a pixel at the least
const double LEAST = 1e-4;		// the light a way must let through to be followed
const double DIM = 1.0 / 256.0;	// of lampimage::LIMIT: an image that brings its pixel less is let be
const double FILL = 1.0 / 6.0;	// a cell is cut until the image fills so much of it
const double MARGIN = 1.0;		// an image is looked for so many half cells round a cell
const double REACH = 1.5;		// pixels: how far off a cell's image is followed
const int HOPS = 3;				//  and how many times
const int HOPS_FINE = 8;		//  from a cut cell
const int AWAY = 2;				// pixels from the one that looks: no mark is made further off
const int FEW = 4, MANY = 4096;	// points of a mark
const size_t MOST = (size_t)1 << 26;	// marks of a picture (2 GB, for a moment twice): over it, all of this is off
const double WIDE = 0.1;		// radians (a lamp's: radius over distance does not matter, its image is measured where it is)
const int LIGHTS = 64;			// that are looked for, the strongest
const int BASE_VIEW = 2;		// first looks of one of Table::views: others follow (bubbles behind a lens that move: the same dots as with 4, in 3/5 of the time)
const double VIEWS = 1.0 / 16.0;	// Table::views, of a pixel's samples
const int VIEWS_LEAST = 2;

// a light to look for: far (the map's): `at` is the direction to its middle, r its radius as an angle; else its middle and radius
struct Light { bool far;  gmVector3 at;  double r, Le;  const void* lamp = nullptr; };		// lamp: its ::Light

struct Table {
	bool on = false;
	bool turn = false;			// glare turns the camera's rays, and the finds (lamp_image.h)
	double n = 0.0;				// camera samples a pixel
	double white = 0.0;			// lampimage::LIMIT, linear
	std::vector<Light> lights;
	std::vector<mrt::thin::Leaf> leaves;		// by pixel, then by code
	std::vector<unsigned> at;					// by pixel: its first; one more at the end
	std::vector<gmVector3> picture;				// what the points bring
	int w = 0, h = 0;
	int views = 0;				// over 0: a lens or motion (below): so many views a pixel, and no marks are kept
	uint64_t seed = 0;			// ... the marks' random numbers
	int threads = 1;
	double focus = 1.0;			// a traced lens's: its film points are named as a thin lens's of that focus would be, by the camera and the points alike
	bool sees = false;			// a traced lens or diffraction: what a point brings goes where Scene::lampSees says, as a lamp path's does
	std::vector<uint16_t> cover;	// ... the pixels that have views (lamp_paths.h filmCover): in any other the light is the camera's, whole
};
// for the report: of the light at marks, unweighted, means over the picture's sums; both makers must agree
struct Counts {
	std::atomic<double> byCamera{ 0.0 }, byPoints{ 0.0 };
	std::atomic<uint64_t> again{ 0 };		// views whose marks a find of the camera's made again
	std::atomic<uint64_t> finds{ 0 }, hits{ 0 }, markRays{ 0 }, pointRays{ 0 }, points{ 0 }, followed{ 0 }, guessed{ 0 };
};
extern Counts counts;

}

#endif
