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
// mrt-193: the points go where the images are. On the wine two of three such pixels hold no image
// at all, and a third of the rays went into them. So a pixel is cut into CELLS x CELLS cells and
// the points come in two passes. The marking points first, 1 / MARK of a pixel's, spread evenly
// over it: the cell in which one of them finds a lamp, by any way, is marked, and then every cell
// that touches a marked one, in the next pixel too. They add nothing to the picture. Then the
// points that count: a marked cell gets its part of the pixel's, points / CELLS^2, any other cell
// SHARE of that and at least 1, spread evenly over the cell. With P the cell's points as a pixel's
// (its count x CELLS^2), the finds at a film point in it have the density
//   S = n k + P x share( T )
// and each adds T Le / S as before, a point's or a camera sample's that falls into the cell: the
// camera's weight looks its cell up. The marks are whole before the first camera sample, and made
// by random numbers of their own. With the marks given, P is a fixed function of the film point
// and the two makers' weights add to 1 at every one of them, so the picture is exact for any
// marks, and so is its mean over them. It would not be had the points that count, or the camera's
// samples, said where more of them go: sampling by what the same samples found bends the mean
// (Kirk and Arvo 1991, "Unbiased sampling techniques for image synthesis"). One find in a cell
// without a mark is at most LIMIT / SHARE: an image that no marking point met is not lost, and
// not dropped, only coarser.
// (Past a body's narrow lobe the image is a blur: such a find has a mark of its own, MARK_BODY.)
//
// mrt-193: the points behind a sharp mirror share. A grape is wax under a sharp mirror of 7%, which
// the camera takes with a chance p of the material's (path.cc pMirror) and counts as no bounce. A
// lamp's own image in it was the camera's alone, at full weight: bright dots. So a way goes on by
// such a share too, by the reflection only, before glass, after it or by several: T takes the
// mirror's reflectance R, as the camera's throughput does with R / p, and k takes p and the chance
// the camera has to go on after it (alongMirror), so that n k is still the camera's finds. A pixel
// that shows such a surface gets points as one that shows glass. The body under the mirror ends
// the way: its light is found by other means. Only where p is the same for a point as for the
// camera (lamp_paths.h lampImageMirror); by any other mirror share the camera's find keeps its
// whole weight. MRT_POINT_MIRROR=0, for the check: no way by a mirror share.
//
// A narrow rough mirror share (`gloss`, up to an alpha of .1: surface.h looksPast) is such a share with a lobe. A glossy table that
// mirrors a wine glass showed bright dots: light samples do not get through the glass, and lamp paths are not joined at so narrow a
// share. So a point goes on by it too and draws its direction from the lobe as the camera does (RoughMirror::sample). The lobe's
// density is then the same factor in both sides' densities and cancels, T takes what the lobe's masking leaves, and S stays as it is.
// Such a share costs a bounce, and after a bounce the camera takes one way at glass: k goes by alongOne from there, on both sides. A lamp
// met straight from the lobe is no find of the points: it is the camera's, shared with light samples where the mirror takes them
// (`gloss_light_samples`, on by default; without them the camera's alone, and noisy). MRT_POINT_LOBES=0, for the check: no way by such a share.
//
// mrt-202: the environment map behind the glass. Its bright spots (a studio's lights, a window) are such lamps
// too, and a camera path that came out at one brought it whole: the wine glass's last bright dots. So a way that
// leaves the scene is a find as well, with Le the map's radiance along it and the same S: T and k are the way's,
// whatever it ends on. The map is behind every glass, so a find of it marks its cell only if it is so bright that one
// like it, in a cell without a mark, would bring more than the LIMIT. A lamp marks it always, as before.
//
// mrt-211: a point follows both ways at glass, the weaker first, and keeps the other in a list (WAITING). A way with n
// others waiting has at most 2^-n of the light, and one under FAINT = 0.1 goes on by one way alone (the two chances then
// add to 1 and are drawn by one number): no more than 4 wait beside the way followed. That way's stronger side is put
// in the list too before it is taken out again to be followed, so the list needs 5 places: with 4, light would be lost.
//
// mrt-211: the camera carries T beside k (path.cc eyeT), multiplied by the same share, absorption and reflectance as the
// point's, and both have the throughput that k's chances ask for from the two: T / k. Its own throughput is that only
// while its list of branches (glass_split.h MAX_WAITING) has room: with none it picks one way by its share, which leaves
// the throughput whole, and T and k read off it were the camera's alone: the two weights then did not add to 1.
//
// mrt-211: a spot is such a lamp too. Its radiance along a way is its own times the cone's share there (spotToward of
// the way back), as the camera's paths have it; where that is 0 there is no find and no mark. S knows nothing of it.
//
// mrt-211: in fog and volumes a point draws on every stretch what the camera draws there (lampImageScatters: a free
// flight, delta tracking), inside glass as well, and ends where it would scatter. What gets by takes no factor, for the
// camera's throughput as for T, and the chance to get by is in both sides' densities alike: S = Tr ( n k + P share ), a
// find brings Tr T Le / S, and Tr cancels. So S stays as it is and Tr is never worked out. The glow of a volume on the
// way is the camera's, and so is all light that scatters.
//
// mrt-211: a glowing surface (`emission`) is found too, if Scene::lampImageGlow says so: in the emitters' list, and with
// no relief that could turn the normal its front goes by. A way that meets its front after glass or a mirror is a find,
// with Le its emission, and goes on as from any such surface if it is glass or a sharp mirror itself. The camera's paths
// ask the same function where they add the emission. A glow may be dim and wide, so it marks its cell by the map's rule.
//
// mrt-211: under veiling glare (`bloom`, a pinhole camera). The camera sends a ray along w0 and, with the chance F, turns it
// to w by the glare's pattern g, a density that hangs on the angle between the two alone (camera_optics.h glareScatter).
// What lies along w does not know w0. So the points trace w, as without glare, and the weights stay functions of w: S is
// that of w's film point, for the points and for a camera ray that was turned (tracePath gets the turned ray), and past the
// frame, or in a pixel without points, the camera's find keeps its whole weight. Only what a point's find v = T Le / S
// is worth to which pixel changes: (1 - F) v to its own, and F v to the pixels of directions w0 drawn from g about w. g is the
// same both ways, so it cancels against that draw, and a pixel's measure is that of w0 and not of w:
//   J = cos^3( w ) / cos^3( w0 ), cosines to the camera's axis (gpu/shared/lamp_glare.h; the film is flat)
// The camera's own turned rays may be aimed (`glare_aimed`): their weight stays outside, as it is one for whatever lies along w.
// F v is given out in M equal parts, each at most TURN_STEP of white x J, or a dark halo would show specks of F x LIMIT. That
// takes no rays, only sums (turned.add), in integers, so that the picture is the same for any number of threads. What lands
// outside the frame is lost, as a camera ray from there would never have been sent. Lamps seen directly through the wings are
// glareDirect's (mray.cc), and none of the points': glass or a mirror lies before all of theirs.
//
// mrt-212: a camera with a lens, thin or traced, and diffraction. A blurred highlight is a lamp's image that a small part of the
// lens sees, so the camera found it once or twice in 256 samples: a disc of dots. A point now starts as a camera ray does: at its
// film point, with a lens point, a wavelength and a diffraction draw of its own, by the camera's own code and with its colour
// weights (CamRay; mray.cc imageCamRay). All of that has one density for both makers, so it cancels, and S stays as it is, a
// function of the film point and the way. The camera's sample brings its film point along (pixSamp), as it cannot be read off a ray
// that a lens has turned. A traced lens sends a ray's four wavelengths to film points of their own: a point's find goes there in
// parts, as the camera's does. Under glare a thin lens keeps its point: the turn is about it, and J is the pinhole's.
//
// Left to the camera alone: glare with a traced lens or with diffraction; glass so small that no ray of the first pass meets it in the pixel
// or beside it (with `diffraction` also a pixel that only the far tail of its pattern brings glass to), ways of over FAR surfaces, a mirror share over a texture, and glowing surfaces that
// move, are hair, have relief or are not plainly shaded.
// *****************************************************************************

#ifndef LAMP_IMAGE_H
#define LAMP_IMAGE_H

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>
#include <gmVec3.h>
#include "gpu/shared/glass_split.h"
#include "ray.h"

namespace lampimage {

// a += v, for the report's sums (mrt-193: from mesh_join.h, gone)
inline void addTo( std::atomic<double>& a, double v ){ double o = a.load( std::memory_order_relaxed );  while( !a.compare_exchange_weak( o, o + v, std::memory_order_relaxed ) ); }

const double LIMIT = 0.02;		// the most one find brings its pixel, of white at the picture's exposure
const double FAINT = 0.1;		// (sets the cost and the noise, not the limit; at 1, with 2.3 times fewer rays, a faint dot was left)
const int MOST = 1 << 20;		// points a pixel; a lamp too bright for them has a higher limit, which the report gives
const int FAR = 1000;			// surfaces (RenderSettings::PATH_SAFETY ends paths at 2048), or as many as `max_bounces` leaves the camera (vertexLimit)
const int LOBES = 255;			// ... and rough mirror shares among them (a byte on the card)
const double BODY_EACH = 32.0;	// points a camera sample, at most, in a pixel that shows narrow lobes of bodies alone (GUESSED, to be swept): such
								//  things may fill the frame, where glass seldom does
const int BODY_SPREAD = 16;		// pixels, about one that a marking point found such a light in
const int LOBE_LOOKS = 4;		// mirror shares that a ray which looks for glass is followed by, where rough ones are passed
const int GRID = 4;				// rays a pixel's side that look for glass
const double EDGE = 1e-9;			// mrt-212: a point stays so far inside its pixel, whose number its start reads from it (the sums may round up to the next)
const int LENS_LOOKS = 8;		// mrt-212: with a lens so many times as many, each by a lens point of its own
const int WAITING = 5;			// ways of one point in the list: 4 and a passing one (above; the card's IMAGE_WAITING); fewer lose light
// mrt-193: how a pixel's points are shared out between its cells. They move time and noise, never the light on average.
//  NONE OF THE THREE HAS A SOURCE YET: they were picked by hand on one scene, the wine. For the sweep that is still to be made the
//  environment gives others (buildLampImages): MRT_POINT_CELLS, MRT_POINT_MARK, MRT_POINT_SHARE
const int CELLS = 4;			// cells a pixel's side (1, 2, 4 or 8). A lamp found fills its cell and those beside it: more cells fit the lamp's
								//  image closer and cost fewer rays, but each gets fewer marking points, so a small lamp is missed sooner
const int MARK = 16;			// of so many of a pixel's points, one is a marking point, traced first to find the lamps. Fewer (a larger number)
								//  cost less and miss more
const double SHARE = 1.0 / 16.0;	// of a marked cell's points, what a cell without a mark gets (1: every cell is full). A smaller one costs fewer
								//  rays; a lamp the marking points missed then brings up to 1 / SHARE times as much in one find: a dot

// mrt-211: glare. TURN_STEP: of white, the most one turned part of a find brings (x J), a hundredth of LIMIT: under one step
//  of 8 bits even in the dark, where sRGB is steepest (12.92 x 0.0002 < 1 / 255). TURN_MOST: parts of one find, for a lamp so
//  bright that LIMIT does not hold (MOST): then a part is larger, and the light the same
const double TURN_STEP = LIMIT / 100.0;
const int TURN_MOST = 1024;
//  TURN_FAR: cos 5 degrees: the report counts what was turned by more by itself. Nine tenths of the turned light stay nearer, where J
//  is close to 1 (cos^3 changes by 10% in 5 degrees at 20 from the axis), so a wrong J would drown in the noise of all of it. (It weighs nothing: any angle would do)
const double TURN_FAR = 0.99619469809174555;
// ... what the turned parts of one thread's finds did, for the report
struct Turned { double light = 0.0, far = 0.0;  uint64_t parts = 0, lost = 0, cut = 0; };	// light: unweighted, landed, turned past TURN_FAR; lost: outside the frame; cut: finds at TURN_MOST
	// far: the last find's share that landed past TURN_FAR

inline double share( double T ){ return T < FAINT ? T / FAINT : 1.0; }

// mrt-193: k past a sharp mirror share at vertex number depth (glass_split.h along, for glass): the camera
//  takes the share with the chance p and then, with throughput w, goes on as path.cc's ends() says. split:
//  it has come to glass before, so the floor; else the roulette from vertex 3 on
inline double alongMirror( double k, double p, double w, int depth, bool split ){
	return mrt::split::alongMirror( k, p, w, depth, split );		// (glass_split.h: the card's too)
}

// what a way ends on (mrt-211): a lamp, the environment map, a glowing surface
enum class Kind { LAMP, SKY, GLOW };

// a way through glass alone from a film point to a lamp (LampPaths::lights)
struct Way { Kind kind;  gmVector3 Le, T;  double k;  bool mirror;  double p;  double e = 0.0;  bool body = false;
	double lane[4] = {};  gmVector3 LeK[4];  int lanes = 0; };
	// mrt-202: lane: what each wavelength of a point in a spectral scene is let through; LeK: a lamp with a spectrum, for each (lanes 0: Le for all).
	//  T, k, p stay plain RGB's: the weights and the marks read them, and the camera's own (path.cc eyeT) is so too
	// Le: what it sends along this way (mrt-211: a spot's cone is in it)
	// k: camera branches that keep to it, expected; mirror: or by a sharp mirror share (mrt-193)
	// p: the chance the points kept it with, share() of its light at the last surface (mrt-203: the lamp may stand in
	//  absorbing glass, which takes from T after that; else it is share( T ))
	// e: beside k, the camera's light samples of this end, where the last surface was a body's narrow lobe; body: such a lobe is on the way

// mrt-212: a point's start behind a lens: the camera's ray for a film point, and what its light is worth to which pixel
struct CamRay {
	gmVector3 o, d;				// d: unit
	RayDiff diff;				// the camera ray's differentials there (with material.h reliefPoints; Scene::lampImageStart)
	int n = 1;					// parts: 1 (its own pixel), or with a traced lens's colours up to 4
	int pixel[4] = {};
	gmVector3 w[4];
};

// a surface where a point goes on, as path.cc has it: its normal and the one without relief on the side the point came to, and its colour there
struct PointSide {
	gmVector3 n, bare, albedo;
	bool relief, front;		// front: that is the side its own normal points to
};

// a cell's mark, one bit each. BODY: by a way past a body's narrow lobe, whose image is a blur, wider than a cell, that few marking points
//  meet: it marks every pixel up to BODY_SPREAD about its own, or most of a glint's edge had no mark, and dots. FULL: any other way
enum { MARK_BODY = 1, MARK_FULL = 2 };
struct Table {
	bool on = false;
	// mrt-212: makes that start (false: the lens stops it); empty: a pinhole's, which needs none
	std::function<bool( double fx, double fy, double time, CamRay& r )> camRay;
	bool sky = false;			// mrt-202: they collect the environment map too
	bool glow = false;			// mrt-211: and glowing surfaces (Scene::lampImageGlow)
	double white = 0.0;			// LIMIT, linear: a find of the map or of a glowing surface marks its cell if it would bring more without a mark
	bool mirror = false;		// mrt-193: the points go by sharp mirror shares too (MRT_POINT_MIRROR=0, a check's switch: not)
	bool bodies = false;		// and by the narrow lobes of metals, coats, plastics and highlights (lamp_paths.h lampImageBody)
	bool lobes = false;			// and by narrow rough ones (lamp_paths.h lampImageLobe; MRT_POINT_LOBES=0: not)
	double n = 0.0;				// camera samples a pixel
	int points = 0;				// an open pixel's own, if all its cells are marked: full x cells^2
	double limit = 0.0;			// the most one find brings, linear (in a cell without a mark: x full / few)
	std::vector<char> open;		// by pixel: 1, or 2: it shows such bodies alone, and has fewer points (BODY_EACH)
	std::vector<int> pixels;	// the open ones
	// mrt-193: the cells. marked: by cell, cells x the picture's width in a row; whole, the cells beside a
	//  marked one too, before the first camera sample (the CPU's: Scene::markLampImages; the card keeps its own)
	int cells = CELLS;			// a pixel's side
	int full = 0, few = 0;		// the points of a marked cell, and of any other
	int markEach = 0;			// marking points a pixel
	int fullB = 0, markEachB = 0;		// the same in a pixel of bodies alone (few: 0, for by a body no point counts in a cell without a mark)
	int spreadB = 0;			// BODY_SPREAD (MRT_POINT_SPREAD, for the check)
	std::vector<unsigned char> marked;
	std::vector<gmVector3> Le;	// each lamp's radiance (LampPaths::lights; a spot's: in the middle of its cone)
	bool turn = false;			// mrt-211: glare turns the camera's rays, and the finds
	bool parts = false;			// mrt-212: a traced lens may send parts of a find to other pixels (CamRay)
	double turnUnit = 0.0;		// one step of the integers they are summed in (LampPicture)
	// a cell's points as a pixel's: the P of the header
	int inCell( int mark, char o ) const { return o == 2 ? ( mark ? fullB : 0 ) : mark & MARK_FULL ? full : mark ? std::max( few, fullB ) : few; }
	int marking( char o ) const { return o == 2 ? markEachB : markEach; }
	double perPixel( int mark, char o = 1 ) const { return (double)inCell( mark, o ) * cells * cells; }
};

// the marks, spread: FULL to every cell that touches such a one (the 8 around it), BODY to all cells of the pixels up to spreadB away; w x h pixels
inline void spread( const Table& t, std::vector<unsigned char>& m, size_t w, size_t h ){
	const size_t c = t.cells, cw = w * c, ch = h * c;
	std::vector<unsigned char> row( m.size() );
	for( size_t y = 0; y < ch; y++ ) for( size_t x = 0; x < cw; x++ )
		row[y * cw + x] = ( m[y * cw + x] | ( x ? m[y * cw + x - 1] : 0 ) | ( x + 1 < cw ? m[y * cw + x + 1] : 0 ) ) & MARK_FULL;
	// (along a line of n pixels: is there one within spreadB?)
	auto line = [&]( std::vector<unsigned char>& a, size_t from, size_t step, size_t n ){
		std::vector<unsigned char> b( n, 0 );
		for( int back = 0; back < 2; back++ ){
			int left = 0;
			for( size_t i = 0; i < n; i++ ){
				const size_t k = back ? n - 1 - i : i;
				if( a[from + k * step] ) left = t.spreadB + 1;
				if( left > 0 ){ b[k] = 1;  left--; }
			}
		}
		for( size_t k = 0; k < n; k++ ) a[from + k * step] = b[k];
	};
	std::vector<unsigned char> body( w * h, 0 );
	for( size_t y = 0; y < ch; y++ ) for( size_t x = 0; x < cw; x++ ) if( m[y * cw + x] & MARK_BODY ) body[y / c * w + x / c] = 1;
	for( size_t y = 0; y < h; y++ ) line( body, y * w, 1, w );
	for( size_t x = 0; x < w; x++ ) line( body, x, w, h );
	for( size_t y = 0; y < ch; y++ ) for( size_t x = 0; x < cw; x++ )
		m[y * cw + x] = row[y * cw + x] | ( y ? row[( y - 1 ) * cw + x] : 0 ) | ( y + 1 < ch ? row[( y + 1 ) * cw + x] : 0 ) | ( body[y / c * w + x / c] ? MARK_BODY : 0 );
}
// of the open pixels' cells, how many are marked (m: Table::marked's layout, w: the picture's width in pixels)
inline uint64_t markedCells( const Table& t, const std::vector<unsigned char>& m, size_t w ){
	uint64_t n = 0;
	for( int pixel : t.pixels ) for( int c = 0; c < t.cells * t.cells; c++ )
		n += m[( pixel % w * t.cells + c % t.cells ) + ( pixel / w * t.cells + c / t.cells ) * ( w * t.cells )] != 0;
	return n;
}

// for the report: the light found, unweighted
struct Counts {
	std::atomic<double> byCamera{ 0.0 }, byPoints{ 0.0 }, missed{ 0.0 };	// missed: by the camera, in other pixels
	// mrt-193: the same finds with their weights, as they are in the picture. Their sum is the light whatever the marks, if both
	//  sides read the same mark at a film point. A sample that reads another cell's adds too much where the images are (its own
	//  cell marked, the other not) and too little only where there is no light: with few points in a cell without a mark the sum rises
	std::atomic<double> camWeighed{ 0.0 }, pointsWeighed{ 0.0 };
	std::atomic<uint64_t> finds{ 0 }, misses{ 0 }, strong{ 0 }, hits{ 0 };	// strong: misses that brought their pixel over the limit
	// mrt-193: the points traced and their rays, marking and counting; the open pixels' cells with a mark
	std::atomic<uint64_t> markPoints{ 0 }, markRays{ 0 }, points{ 0 }, rays{ 0 }, cellsMarked{ 0 };
	// mrt-193: byCamera, byPoints, finds and hits of the ways that hold a sharp mirror share (the others': glass alone)
	std::atomic<double> byCameraM{ 0.0 }, byPointsM{ 0.0 };
	std::atomic<uint64_t> findsM{ 0 }, hitsM{ 0 };
	std::atomic<double> byPointsB{ 0.0 }, pointsWeighedB{ 0.0 };		// by a body's narrow lobe, in marked cells
	std::atomic<uint64_t> hitsB{ 0 };
	std::atomic<double> byCameraS{ 0.0 }, byPointsS{ 0.0 };		// mrt-202: of the environment map, by any way
	std::atomic<uint64_t> findsS{ 0 }, hitsS{ 0 };
	std::atomic<double> byCameraG{ 0.0 }, byPointsG{ 0.0 };		// mrt-211: of glowing surfaces, by any way
	std::atomic<uint64_t> findsG{ 0 }, hitsG{ 0 };
	// mrt-211: under glare, of all of those: what rays turned past TURN_FAR found, and what landed so far off of the points' parts. With glare a find of
	//  either side counts above as far as its light is in the picture, so every pair of sums must agree as before
	std::atomic<double> byCameraT{ 0.0 }, byPointsT{ 0.0 };
	std::atomic<uint64_t> parts{ 0 }, partsLost{ 0 }, partsCut{ 0 };		// (Turned)
	// before the picture's own samples: what the glare's first pass found is not in the picture
	void forgetLight( void ){
		for( std::atomic<double>* d : { &byPointsB, &pointsWeighedB, &byCamera, &byPoints, &missed, &camWeighed, &pointsWeighed, &byCameraM, &byPointsM, &byCameraS, &byPointsS, &byCameraG, &byPointsG, &byCameraT, &byPointsT } ) *d = 0.0;
		for( std::atomic<uint64_t>* c : { &hitsB, &finds, &misses, &strong, &hits, &findsM, &hitsM, &findsS, &hitsS, &findsG, &hitsG, &parts, &partsLost, &partsCut } ) *c = 0;
	}
};
extern Counts counts;

}

#endif
