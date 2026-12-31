// *****************************************************************************
//    file: lamp_learn.h
// purpose: where the lamp paths are sent, learned from the picture itself (mrt-203; `--lamp-learn all`:
//          from the lamps, spots and glowing gas in the scene too; with --gpu the passes run on the processor first). In the place of the lists for them: the glass and the mirrors, the bright highlights, the
//          small things (Scene::buildLampPaths), and the balls about what the camera sees (lamp_reach.cc).
//
// A white dot is a path that none of its makers was likely to make. For light from far away the lamp paths' start decides:
//  spread over a whole scene they meet a window pane that throws the sun on a wall once in 10^4 or 10^5. So a few passes run
//  first whose light is thrown away (mray.cc learnAims). Each find in them that a lamp path can make, whoever made it (a lamp path, a bounce
//  that met the sky, a light sample), names its PLACE, the first surface from the light, and says how much it was worth.
//  Then the table is made, one tree of balls, and from then on fixed: read alike by every weight it moves noise and no light, and one seed gives one picture.
//
// How many paths a place gets. The variance, the integral of f^2 / T over the paths, T the density of all makers together, is least for a given
//  number of lamp paths where the mean square of what a path brings, those that bring nothing counted too, is the same L^2 everywhere (Lagrange): the
//  integral of f^2 / T^2 x ( its density given its place ) is L^2. f is over B^(2/3), B the brightness of the
//  pixel it goes to: what the eye sees is lightness, and that goes by the cube root of the light ( CIE 1976 L* ), so an error of e in B is one of e / B^(2/3) to it. A find of value v = f / T, of
//  which the lamp paths' share is w, stands for 1 / T of the integral, and its density given its place is w T / rho, rho that of its place. So for a ball
//  of radius r, which has one chance, its learned density d ( paths an area ) solves
//    sum over its finds of v^2 ( w / rho ) / ( 1 - w + w fixed / rho + d w / rho )^2 = L^2 pi r^2 passes,      fixed: the paths there that are not learned (below)
//  the bracket is what T will be over what it was. No find is judged by itself: a smooth caustic is thousands of small ones. Light that a light sample
//  does well has a small w, and wants none. L is what makes all balls together the share of the paths that is to be learned.
// The balls: the finds halved again and again ( 32 cuts along each axis are tried ) while both halves have FEWEST finds of different lamp paths or
//  bounces; then, from below, a cut is taken back where one ball costs less: the variance + L^2 x the paths, half of the finds with the paths that the other
//  half would give them, and the other way round, so that chance alone cuts nothing; and it must be worth the time that one ball more takes. A sparse place shares a wider ball. A ball about n finds is
//  1 + 1 / sqrt( n ) wider than they are: the place goes on a little past them (mrt-206: at 8 finds 24 % of it).
// Not learned: the rest of the paths, at each thing in the scene that is not large ( its disc at most half of the scene's ), whatever its surface, by its use to the picture ( Learner::used() ), at the places that the camera's paths have met (balls the same way, by their throughput) and
//  evenly over the scene's disc, as 2 : 1 : 2. The first pass has these alone. So nothing has
//  chance 0, and what the passes do not happen to find is still found by the lists or by the even paths (mrt-206's dice: a tiny strong spot).
// A thing's use (mrt-225): light that it throws on a place at the distance d falls with ( r / d )^2, so by meets()'s rule, r x sqrt( what it is worth ), its chance is
//  r x sqrt( the mean of 1 / max( d^2, r^2 ) over the places that the camera's paths have met ), a KEPT of it as it was in the list. With the same chance for each of 1575 things over 50 km a window
//  pane 3 m beside what the camera sees got 2e-5 paths a square metre, and the one light sample that met the sun in it weighed 1535 (MEASURED)
//
// How many paths there are: at most as many as do WORK times the camera's work, counted in rays (not in seconds: a picture must not hang on the machine's load).
//  A path that falls past everything costs one ray and one that lands five or ten, so a fixed number of them would make a table that aims well a slow one.
//  Of those only as many as are worth it (mrt-223, Worth below): with s times the paths, a find of value v = f / T, of which the lamp paths' share is w,
//  adds v^2 / ( 1 - w + w s ) to the picture's variance: 1 - w + w s is what T will be over what it was.
//  With k shadow rays for the R light samples of a camera path's first surface (gpu/shared/one_shadow.h) in the place of all, it has U ( 1 / k - 1 / R )
//  more, U what one ray alone leaves. n paths a sample and k are chosen together, each at most what it was without this rule, where N( n, k ) x C( n, k ) is least:
//  N the sum of these two, C the time, in rays of a lamp path: EYE_RAY for one of the camera's, SHADOW_RAY for one of the k, and where k is not all, CHOICE for each of the R, which are worked out twice then.
//  What else the picture scatters by, A, is not in N. ( A + N ) C is no more than it was wherever N C is not and C is not: so what A is need not be known. It was
//  taken from neighbouring pixels at first, and had their edges and patterns in it and what the many samples even out: it hid what fewer paths cost
//  (MEASURED, the glass of caustics_wine: foretold 1.2 times the variance with 3 paths for 8, found 2.2; by N alone 2.1). Light that
//  only lamp paths find has w = 1 and doubles its variance with half of them; light that light samples and bounces find as well has a small w and does not mind.
//
// After Vorba, Karlik, Sik, Ritschel and Krivanek 2014, "On-line Learning of Parametric Mixture Models for Light Transport Simulation", and Grittmann et al. 2018,
//  "Efficient Caustic Rendering with Lightweight Photon Mapping" (5.1, 5.2: lamp paths by their weighted contribution): theirs is that lamp paths learn;
//  that every maker's finds teach, and the rule above, are ours.
// *****************************************************************************

#ifndef LAMP_LEARN_H
#define LAMP_LEARN_H

#include <cstdint>
#include <gm.h>
#include <map>
#include <vector>
#include "gpu/shared/lamp.h"
#include "gpu/shared/mnee.h"

typedef mrt::lamp::Aim<mrt::mnee::D3, double> LampAim;

// where the paths of one kind are sent. on: made (else the lists)
struct LampAims {
	bool on = false;
	std::vector<LampAim> tree;
	double share = 0.0;		// of the paths, at a ball; the rest evenly
	int found = 0, seen = 0, listed = 0;		// (for the report) balls of each kind, and the finds' share
	double learned = 0.0, give[3] = { 0.0, 0.0, 0.0 };	// give: of those that are not learned: to the lists' things, where the camera's paths went, evenly
	std::vector<LampAim> places;	// the learned balls alone, p against each other: with `learned` and `give` all that is of use to another picture (Learner::again)
	double across( const mrt::mnee::D3& p, const mrt::mnee::D3& w, double sceneR ) const {		// lamp.h acrossPdf
		const double f = tree.empty() ? 0.0 : mrt::lamp::acrossAims( tree.data(), 0, (int)tree.size(), p, w );
		return ( share * f + ( 1.0 - share ) / ( sceneR * sceneR ) ) * 0.3183098861837907;
	}
	// from a point y on a lamp or in glowing gas, per steradian. The rest, and a path whose ball holds y, leave by `base`, their density of w
	double toward( const mrt::mnee::D3& y, const mrt::mnee::D3& w, double base ) const {
		double in = 0.0;
		const double f = tree.empty() ? 0.0 : mrt::lamp::towardAims( tree.data(), (int)tree.size(), y, w, in );
		return share * f * 0.15915494309189535 + ( 1.0 - share * ( 1.0 - in ) ) * base;
	}
};

namespace learn {

enum From { SKY, SUN, NEAR, KINDS };		// three tables: the suns' paths are all parallel, and those of everything that is in the scene (lamps, spots, points, glowing gas) leave from a point
const double LEARNED = 0.5, FEWEST = 8;
const double LISTED = 2.0, MET = 1.0, EVEN = 2.0;	// of the rest, against each other
const double KEPT = 0.25;		// what each of the three keeps of that, whatever the finds say (Learner::share), and each listed thing of its chance (Learner::used)
const size_t LOOKS = 4096;		// places that a listed thing's use is asked of, about
const size_t SOME = 1 << 15;	// finds that are asked for it, about
const double WORK = 2.0;		// the lamp paths' rays against the camera's
const int FEW = 2;				// by that rule never fewer paths a camera sample, nor more than without a table
const double EYE_RAY = 2.0, SHADOW_RAY = 0.25, CHOICE = 0.1;		// what a ray costs, a lamp path's 1 (MEASURED, with all that is done for it: 1 to 3 and .1 to .6 by the processor in four scenes, 2.1 and .7 by the card in a large one; and what each light sample costs that a choice is made among, .1: the glass)
const double NEARLY = 0.03;		// as many more as cost no more than this of noise x time: what the few passes did not meet is mostly the lamp paths' to find
const double PIXELS = 262144;	// the passes that teach have at most about so many camera samples each
const double WEAK = 0.1;		// a find of the camera's own of which the lamp paths' share is under this is kept by chance, and counts for as many
const size_t MOST = 1 << 18;	// and of all of one kind about so many are kept, the strong ones surely

// what a pass leaves: by its parts (a chunk of lamp paths, a tile), so that the threads' order changes nothing
// a lamp path's: its place, its way there, and how dense the paths of its kind are at the place, an area across it: across() of it, or toward() / away^2,
//  away: how far off it began (0: beyond everything), base: toward()'s; of under 0: none
struct Start { float at[3], along[3];  float pw = 0.0f, away = 0.0f, base = 0.0f;  int8_t of = -1; };
struct Hit { uint32_t path, pixel;  float v, w; };		// a lamp path's find: its light in that pixel, the lamp paths' share of the weight
struct Own { Start at;  uint32_t pixel;  float v, w, count; };	// a find of the camera's own, and how many it stands for
struct Seen { float at[3];  float v; };					// a place that a camera path has met, and its throughput
struct Shade { uint64_t pixel;  int samples;  float v2; };	// a camera path's first surface: its light samples, and the variance that a shadow ray for one of them alone leaves
struct Part { std::vector<Shade> shades;  std::vector<Hit> hits;  std::vector<Own> own;  std::vector<Seen> seen;  uint64_t rays = 0; };

extern bool near;						// `--lamp-learn all`: NEAR's table too, still under proof
extern thread_local Part* here;			// this thread's part of a pass that teaches; null: none is running
extern thread_local uint32_t path;		// the lamp path it is on
extern thread_local double weight;		// the weight of the last join of it
extern std::vector<Start> starts;		// by path, of this pass
extern thread_local uint64_t rays;		// that this thread has sent through the scene
extern double perPath;					// a lamp path's light x this: what it adds to the pixel, of a pass

inline void hit( uint32_t of, uint64_t pixel, double v, double w ){
	if( v > 0.0 && w > 0.0 ) here->hits.push_back( { of, (uint32_t)pixel, (float)v, (float)w } );
}
// pw: across() or, from `away`, toward()
inline Start startAt( const gmVector3& p, const gmVector3& along, double pw, From of, double away = 0.0, double base = 0.0 ){
	Start s;
	for( int c = 0; c < 3; c++ ){ s.at[c] = (float)p[c];  s.along[c] = (float)along[c]; }
	s.pw = (float)( of == NEAR ? pw / ( away * away ) : pw );  s.of = (int8_t)of;  s.away = (float)away;  s.base = (float)base;
	return s;
}
inline void own( const Start& at, uint64_t pixel, double v, double w, double count ){
	if( v > 0.0 && w > 0.0 ) here->own.push_back( { at, (uint32_t)pixel, (float)v, (float)w, (float)count } );
}
inline void seen( const gmVector3& p, double v ){ if( v > 0.0 ) here->seen.push_back( { { (float)p[0], (float)p[1], (float)p[2] }, (float)v } ); }

// what the lamp paths are worth to the picture, by the passes that teach
class Worth {
	struct Find { float v2, w; };		// v^2 x how many it stands for
	std::vector<Find> finds;
	struct Shades { double n = 0.0, v2 = 0.0; };
	std::map<int, Shades> shades;		// by R
	double samples = 0.0;		// the camera's
public:
	// a pass is over (before Learner::add, which empties the parts). size: the camera samples; bright: as there
	void add( const std::vector<Part>& parts, size_t size, const std::vector<float>& bright );
	// the variance that hangs on them, with `more` times the lamp paths and k shadow rays (0: one for each light sample)
	double noise( double more, int k ) const;
	// the shadow rays of a camera sample's first surfaces, with k (0: all) for them
	double shadowRays( int k ) const;
	// the best numbers: of lamp paths from 1 to `most`, now `was`, and of shadow rays. rays: a camera sample's (with two shadow rays at its first surface) and a lamp path's
	struct Best { int each, shadows;  double noise, time; };		// noise, time: over those with `most` and all
	Best best( int most, int was, double eyeRays, double lampRays ) const;
	size_t count( void ) const { return finds.size(); }
};

class Learner {
	struct Item { Start at;  float v, w, count; };		// a find, or a lamp path's finds together; how many it stands for
	std::vector<Item> items[KINDS];
	std::vector<Seen> places;
	std::vector<LampAim> listed;
	int passes = 0;
	std::vector<LampAim> meets( double sceneR ) const;		// the balls about `places`
	std::vector<LampAim> used( double sceneR ) const;		// `listed`, each by its use to the picture
	void share( From of, double* give, const std::vector<LampAim>& things, const std::vector<LampAim>& met, double paths, double sceneR, double more ) const;
public:
	// before the first pass: what a look through the camera has met, and the things there are, with their chances against each other
	void start( const std::vector<gmVector3>& looked, const std::vector<LampAim>& things );
	// a pass is over. bright: each pixel's light, of a pass, as far as it is known. The next settle() goes by all passes
	void add( std::vector<Part>& parts, const std::vector<float>& bright );
	// paths: a pass's of that kind, `more` times as many as when it was taught
	LampAims settle( From of, double paths, double sceneR, double more = 1.0 ) const;
	// mrt-212 (lamp_table.h): the places and shares that another picture has learned, with this one's own things and look ( start() ) beside them
	LampAims again( const LampAims& taught, double sceneR ) const;
	size_t finds( From of ) const { return items[of].size(); }
};

}

#endif
