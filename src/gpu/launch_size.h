// *************************************************************************
//    file: launch_size.h
// purpose: how much of a pass one launch on the card takes (mrt-212): rows of the
//          camera's pixels, or lamp paths. By samples a second, with a limit on a
//          launch's time.
//
// Every launch waits for its longest path. Where a few paths are very long (mirrors that
// face each other) nearly all of a launch may be that wait: twice the pixels then take no
// longer, and half of them are no shorter. The rule before halved a launch whenever one
// was over the limit, and so made such pictures slower without a shorter launch.
//
// Here whole passes are compared, for each has the same work:
//  - a size is judged after two passes. Its launch time is the longest of its places in
//    the pass, each place by the shorter of its times: so one path that is rarely met
//    does not count, rows that always cost much do.
//  - it doubles while the time foreseen for the double (a straight line through the last
//    two sizes) is within the limit, or hardly longer than now. A launch may be flat up to
//    some size and then grow with it, which no line foresees: so no step is so large that
//    LONGEST would be passed if the time grew with the size.
//  - a double that brings no more samples a second, or that is over the limit and longer
//    than its half, is taken back.
//  - over the limit it halves, and goes back up if the half was no shorter.
//  - once found it stays, unless the passes come to take over twice, or under half, the time.
// The first pass begins small and grows launch by launch.
// Where passes are not alike (the noisy pixels' lists, pixels that are finished early) a launch is judged
// by itself, as all were before: over the limit half, under `few` double.
//
// The picture does not depend on it: a launch's place is added to the pixel's or the
// path's number, and all random numbers come from those.
// *************************************************************************

#ifndef GPU_LAUNCH_SIZE_H
#define GPU_LAUNCH_SIZE_H

#include <algorithm>
#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

struct LaunchSize {
	static constexpr double HARDLY = 1.1;		// a launch hardly longer than another
	static constexpr double LONGEST = 1200.0;	// ms: no larger launch is tried that could take longer, whatever the limit
	static constexpr double STEP = 1.15;		// a smaller step up is not worth its trial
	static constexpr int CHANGED = 4;			// so many passes in a row of another cost: judged anew
	static constexpr int TRIAL_LEFT = 32;		// passes that must be left for a smaller size to be tried only to learn from it

	struct Tried {
		size_t size = 0;
		int passes = 0;
		double items = 0.0, ms = 0.0;	// over all its passes (the log's)
		std::vector<double> least;		// by place in the pass: the shortest time there
		bool ready( void ) const { return passes >= 2 && !least.empty(); }
		double launch( void ) const { double t = 0.0;  for( double p : least ) t = std::max( t, p );  return t; }
		double pass( void ) const { double t = 0.0;  for( double p : least ) t += p;  return t; }
		double rate( void ) const { return ms > 0.0 ? items / ms : 0.0; }
	};
	double most = 250.0;			// the limit, ms
	size_t least = 1, greatest = 1, now = 1;
	bool starting = true, settled = false, flat = false;		// flat: a smaller launch is known to be no shorter
	double few = 0.0;				// over 0: launch by launch, and under this many ms it doubles
	std::vector<Tried> tried;		// by size, rising
	double usual = 0.0;				// how long a launch takes, by the last size that was known; 0: none yet

	void start( double limit, double before, size_t from, size_t lo, size_t hi ){
		*this = LaunchSize();
		most = limit;  few = before;
		least = std::max<size_t>( 1, std::min( lo, hi ) );  greatest = std::max( least, hi );
		now = std::min( greatest, std::max( least, from ) );
	}
	void begin( size_t items ){
		all = items;  done = 0;  place = 0;  passMs = 0.0;
		if( !starting ){ now = equal( now );  at( now ); }
	}
	// no launch over `hi` from now on: there is no room on the card for more (gpu_host.cc launchRows)
	void limit( size_t hi ){ greatest = std::max( least, hi );  now = std::min( now, greatest ); }
	size_t next( void ) const { return std::min( now, all - done ); }
	bool more( void ) const { return done < all; }
	void took( double ms ){
		const size_t size = next();
		done += size;  passMs += ms;
		if( few > 0.0 ){
			if( ms > most && now > least ) now = std::max( least, now / 2 );
			else if( ms < few && size == now && now < greatest ) now = std::min( greatest, now * 2 );
			return;
		}
		if( starting ){ grow( size, ms );  return; }
		Tried& t = at( now );
		if( place >= t.least.size() ) t.least.push_back( ms );
		else t.least[place] = std::min( t.least[place], ms );
		place++;
	}
	// a pass is done; left: how many are still to come
	void end( int left ){
		if( done < all || all == 0 || few > 0.0 ) return;
		if( starting ){ starting = false;  return; }
		Tried& t = at( now );
		if( settled && t.ready() ){
			if( !( found > 0.0 ) ) found = t.ms / t.passes;		// (their mean: as the passes are that it is held against)
			odd = passMs > 2.0 * found || 2.0 * passMs < found ? odd + 1 : 0;
			if( odd >= CHANGED ){
				if( passMs > found && t.launch() * passMs / found > most ) now = smaller( now );
				tried.clear();  settled = flat = false;  odd = 0;  found = 0.0;
				return;
			}
		}
		t.passes++;  t.items += (double)all;  t.ms += passMs;
		if( t.ready() ) usual = t.launch();
		if( settled || !t.ready() ) return;
		const size_t was = now;
		const double T = t.launch();
		judge( t, T, left );
		if( settled || now == was ) return;
		const Tried& o = at( now );		// (a size judged before is not judged again: no swinging)
		if( !o.ready() ) return;
		settled = true;
		if( o.launch() > most && o.launch() > HARDLY * T ) now = was;
	}
	// for the log: items a unit is `each` samples
	std::string say( double each, const char* what ) const {
		std::ostringstream o;
		const Tried* n = nullptr;
		for( const Tried& t : tried ) if( t.size == now && t.passes > 0 ) n = &t;
		o << now << " " << what;
		if( few > 0.0 ) o << ", each launch judged by itself";
		if( n && !n->least.empty() ) o << ", " << n->rate() * each / 1000.0 << " M samples a second, " << (int)n->launch() << " ms a launch";
		o << " (the limit " << (int)most << " ms" << ( flat ? "; smaller ones were no shorter" : "" ) << ")";
		const char* sep = "; tried: ";
		for( const Tried& t : tried ) if( t.passes > 0 && t.size != now ){
			o << sep << t.size << ": " << t.rate() * each / 1000.0 << " M, " << (int)t.launch() << " ms";
			sep = ", ";
		}
		return o.str();
	}

private:
	// the size to go on with, after two passes of t (its launch time T)
	void judge( const Tried& t, double T, int left ){
		const Tried* S = nullptr;		// the next smaller one tried, and the next larger
		const Tried* L = nullptr;
		for( const Tried& o : tried ) if( o.ready() ){
			if( o.size < now ) S = &o;
			if( o.size > now && !L ) L = &o;
		}
		if( L ){		// (it came down, to be shorter or to learn)
			const bool same = L->launch() <= HARDLY * T;
			flat |= same;
			if( same || L->launch() <= most ){
				const size_t up = bigger( L->size, L->launch() );
				const bool on = larger( L->size, up, L->launch(), line( *L, t, up ) );
				now = on ? up : L->size;
				settled = !on;
			}
			else if( T > most && smaller( now ) < now ) now = smaller( now );
			else settled = true;
			return;
		}
		if( S && ( t.pass() > 1.03 * S->pass() || ( T > most && T > HARDLY * S->launch() ) ) ){
			now = S->size;  settled = true;
			return;
		}
		if( S && T <= HARDLY * S->launch() ) flat = true;
		const size_t up = bigger( now, T );
		const bool top = up <= now;
		if( !S && !flat && ( T > most || ( !top && 2.0 * T > 1.5 * most && left >= TRIAL_LEFT ) ) ){		// is a smaller one shorter at all?
			if( smaller( now ) < now ) now = smaller( now );
			else if( !top ) now = up;
			else settled = true;
			return;
		}
		if( top || ( !S && !flat && 2.0 * T > 1.5 * most ) ){ settled = true;  return; }
		if( ( !S && !flat ) || larger( now, up, T, S ? line( t, *S, up ) : T ) ) now = up;
		else settled = true;
	}
	size_t all = 0, done = 0, place = 0;
	double passMs = 0.0;
	double overMs = 0.0;		// the first pass: the first launch over the limit of a row of them
	size_t overSize = 0;
	int overs = 0;
	double found = 0.0;			// settled: a pass's time when it was
	int odd = 0;				//  and passes in a row of another cost

	// equal launches: no pass ends with a small one that waits as long as the others
	size_t equal( size_t size ) const {
		if( all == 0 ) return size;
		if( size >= all ) return std::min( all, greatest );
		size_t n = ( all + size - 1 ) / size;
		if( ( all + n - 1 ) / n < least && n > 1 ) n--;
		return std::min( greatest, ( all + n - 1 ) / n );
	}
	// T: the size's launch time. The same size: no step is left
	size_t bigger( size_t size, double T ) const {
		const double by = T > 0.0 ? std::min( 2.0, LONGEST / T ) : 2.0;
		if( by < STEP ) return size;
		return std::max( size, equal( std::min( greatest, (size_t)( (double)size * by ) ) ) );
	}
	size_t smaller( size_t size ) const { return equal( std::max( least, ( size + 1 ) / 2 ) ); }
	Tried& at( size_t size ){
		size_t i = 0;
		while( i < tried.size() && tried[i].size < size ) i++;
		if( i == tried.size() || tried[i].size != size ){ tried.insert( tried.begin() + (std::ptrdiff_t)i, Tried() );  tried[i].size = size; }
		return tried[i];
	}
	// a launch of `size`, by the line through two sizes, b the smaller; not under a's time, nor over its share by size
	static double line( const Tried& a, const Tried& b, size_t size ){
		const double T = a.launch(), slope = ( T - b.launch() ) / (double)( a.size - b.size );
		return std::min( T * (double)size / (double)a.size, std::max( T, T + slope * (double)( size - a.size ) ) );
	}
	bool larger( size_t size, size_t up, double T, double foreseen ) const { return up > size && ( foreseen <= most || foreseen <= HARDLY * T ); }
	// the first pass, launch by launch: its launches are not of the same rows, so only rough
	void grow( size_t size, double ms ){
		if( ms > most ){
			if( overs++ == 0 ){ overMs = ms;  overSize = now; }
			if( overs >= 3 && ms >= 0.6 * overMs ) now = overSize;		// (a quarter as large and no shorter: back)
			else if( overs < 3 ) now = std::max( least, now / 2 );
			else { overs = 1;  overMs = ms;  overSize = now;  now = std::max( least, now / 2 ); }
			return;
		}
		overs = 0;
		if( 2.0 * ms <= most && size == now ) now = bigger( now, ms );
	}
};

#endif
