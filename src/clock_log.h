// *************************************************************************
//    file: clock_log.h
// purpose: where a picture's time goes, in the log (mrt-195). mark( what ) prints
//          a line `clock: 14:07:17 +12.34 s WHAT`: the time of day, and the seconds
//          since the last mark, so the marks add up to the whole run and nothing is
//          left without a name. Sum collects a kind of work that is spread over a
//          stage (meshes, pictures, strands); mark() names those of its stage, then
//          sets them to 0.
// *************************************************************************

#ifndef CLOCK_LOG_H
#define CLOCK_LOG_H

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <string>

namespace clocklog {

typedef std::chrono::steady_clock Clock;

struct Sum {
	const char* what;
	std::atomic<long long> ns{ 0 };
	std::atomic<int> count{ 0 };
	explicit Sum( const char* w ) : what( w ) {}
};
inline Sum filesRead{ "mesh files read" }, meshesMade{ "meshes made, their files' reading in it" }, pictures{ "pictures" }, strands{ "hair blocks" };

// adds the time from its making to its end to a Sum
struct In {
	Sum& sum;
	const Clock::time_point from = Clock::now();
	explicit In( Sum& s ) : sum( s ) {}
	~In(){ sum.ns += std::chrono::duration_cast<std::chrono::nanoseconds>( Clock::now() - from ).count();  sum.count++; }
	In( const In& ) = delete;
	In& operator=( const In& ) = delete;
};

inline Clock::time_point last = Clock::now();		// (the program's start)
inline std::string who;								// said after each mark (ahead.h: two processes write one log)

inline void mark( const std::string& what ){
	const Clock::time_point now = Clock::now();
	const time_t t = time( nullptr );
	struct tm day;
	localtime_r( &t, &day );
	char head[64];
	snprintf( head, sizeof( head ), "clock: %02d:%02d:%02d +%.2f s ", day.tm_hour, day.tm_min, day.tm_sec, std::chrono::duration<double>( now - last ).count() );
	std::string line = head + what;
	const char* sep = ": ";
	for( Sum* s : { &filesRead, &meshesMade, &pictures, &strands } ){
		const int n = s->count.exchange( 0 );
		const double secs = s->ns.exchange( 0 ) * 1e-9;
		if( !n ) continue;
		char part[96];
		snprintf( part, sizeof( part ), "%s%d %s %.2f s", sep, n, s->what, secs );
		line += part;
		sep = ", ";
	}
	std::cerr << line << who << std::endl;
	last = now;
}

}

#endif
