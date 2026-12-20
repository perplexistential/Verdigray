// *****************************************************************************
//    file: stop_rule.h
// purpose: When a pixel has had enough samples (mrt-159): `quality good|fine|finest`,
//          mray's default. The CPU (mray.cc renderQuality) and the GPU (gpu_host.cc)
//          trace the samples; this class alone decides which pixels take more.
//
// Samples come in batches of BATCH. After each round a pixel takes more while either
// of these would show on the screen, in display values (0 to 1) after the scene's own
// exposure and tone curve:
//   - grain: the expected error of its mean is over the quality's `grain`. The variance
//     between batches is averaged over the 5 x 5 pixels around it, and the brightness
//     the tone curve is read at is those pixels' harmonic mean (an ordinary mean beside
//     a lamp is the lamp's, and hides the grain of the dark pixels);
//   - a dot: the largest batch within 4 pixels, minus its own pixel's mean, would still
//     lift this pixel by more than the quality's `dot`. A rare bright path met by one
//     pixel so sends its neighbours on too, until it is averaged away.
// A pixel that stopped starts again when a neighbour finds something. The neighbours
// only ever decide: the picture's pixel is the plain mean of its own samples.
//
// Judging an area, not a pixel, is Dammertz, Hanika, Keller and Lensch, "A Hierarchical
// Automatic Stopping Condition for Monte Carlo Global Illumination" (WSCG 2010); letting
// finished areas start again is Jeffery's (MoonRay, SIGGRAPH 2019). The test reads the
// picture's own samples, so it is not strictly unbiased (Kirk and Arvo 1991): the mean
// light was off by 0.04% on a Cornell box; on a candle and a film frame no shift showed
// (measured to about 0.04%). A test on separate samples has no such error, but cannot see a
// dot that is in the picture.
//
// Every pixel gets START batches first; then N grows by a half or a third a round (2, 3,
// 4, 6, 8, 12 ... batches), all pixels together, so a picture stopped early is even.
//
// Light traced from the lamps (lamp_paths.h) makes a second picture of its own, a batch of it
// BATCH paths a pixel over the whole frame. It is part of every pixel here, its brightness,
// grain and dots. It goes on when that costs less time than the camera samples it saves, or
// when a pixel cannot get clean without it; a pixel that only waits for it takes no samples.
//
//   StopRule rule( ... );
//   while( rule.plan() ){                   // judge, and list the next round's pixels
//       while( rule.lampPass() ){ ... trace a batch of lamp paths, addLamp() every pixel ...; rule.lampDone(); }
//       while( size_t c = rule.pass() ){    // the first c of list() take passBatches() batches each
//           ... trace them, add() their batches ...
//           rule.passDone( c );
//       }
//   }
//   bool clean = rule.report();
// *****************************************************************************

#ifndef STOP_RULE_H
#define STOP_RULE_H

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <gm.h>

struct StopQuality {
	const char* name;
	double grain, dot;			// display units, 1 = white
	static const StopQuality* find( const std::string& name );	// NULL: no such name
};

class StopRule {
public:
	enum { BATCH = 16, START = 2,			// samples a batch; batches before the first test
		DEFAULT_MAX = 1 << 16, LIMIT_MAX = 1 << 20 };	// the safety limit, samples a pixel, and its ceiling
	typedef std::function<gmVector3( const gmVector3& )> Display;	// linear colour -> display value

	// exposure: 2^EV, the scale `display` applies (near-black is judged relative to it);
	//  timeLimit: seconds from now, 0 = none
	StopRule( unsigned w, unsigned h, const StopQuality& q, int maxSamples, double timeLimit,
		double exposure, Display display, int threads );
	static int roundMax( int samples );		// a safety limit the rounds can reach

	bool plan( void );
	const std::vector<uint32_t>& list( void ) const { return pixels; }	// near pixels near each other
	size_t pass( void );
	int passBatches( void ) const { return passN; }	// more than one when few pixels are left
	void passDone( size_t count );
	int batches( size_t i ) const { return px[i].n; }
	void add( size_t i, const gmVector3& mean );	// one batch's mean. One thread per pixel
	bool oneBatch = false;					// passBatches() is always 1

	void useLamp( void ){ lampPx.resize( px.size() ); }	// before the first plan()
	bool lampPass( void );					// another batch of lamp paths now?
	void addLamp( size_t i, const gmVector3& mean );	// that batch's picture. One thread per pixel
	void lampDone( void );
	int lampBatches( void ) const { return lampN; }

	bool report( void );						// the last word, to stderr; true: clean
	double samples( void ) const { return (double)traced * BATCH; }

private:
	struct Pixel { float sum[3] = { 0, 0, 0 }, sq[3] = { 0, 0, 0 }, top[3] = { 0, 0, 0 };  int n = 0; };
	// what a pixel is judged by: brightness; one batch's variance and its largest excess, of
	//  camera samples and of lamp paths
	struct Seen { gmVector3 m, var, x, lampVar, lampX; };

	double left( const Seen& s, double n, double lamp ) const;	// what shows after n batches and `lamp` of lamp paths, 1 = just allowed
	int enough( const Seen& s, int n, double lamp ) const;	// the fewest camera batches from n on that would do; maxN: none
	bool look( int x, int y, Seen& s ) const;		// false: a value here is not finite
	void judge( void );
	void progress( bool roundOver );
	int next( int n ) const;
	double seconds( void ) const;

	const int W, H;
	const StopQuality Q;
	const int maxN, threads;
	const double limit, scale;
	const Display display;
	const std::chrono::steady_clock::time_point t0;

	std::vector<Pixel> px;
	std::vector<float> shows;			// left() of each pixel, kept while nothing near it changes
	std::vector<int> want;				// batches each pixel takes this round
	std::vector<Pixel> lampPx;			// the lamp paths' picture (n not used); empty: none
	std::vector<uint8_t> lampDoes;		// over, but not once the lamp paths' next batches are in
	int lampN = 0, lampTo = 0;			// its batches, and how many it is to have this round
	double lampSeconds = 0, lampStart = 0;
	bool lampPays = false, lampNew = false;
	std::vector<uint32_t> order, pixels;	// all pixels, tile by tile; this round's, most batches first
	int round = 0, passNo = 0, passN = 1, levelN = 0;
	bool timeUp = false;
	long long traced = 0;				// batches, all pixels
	size_t over = 0, notFinite = 0;

	double speedFor( size_t count ) const;
	double passStart = 0, speeds[33] = {};	// batches a second of the last pass of 2^k pixels and up
	double estAt = 0, estLeft = -1, estOver = 0;	// the estimate: when made, seconds left, share that will not finish
	double lastSaid = 0;
	int saidN = 0;
};

#endif
