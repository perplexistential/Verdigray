// *************************************************************************
//    file: parallel.h
// purpose: a loop over [0, n) in threads, a stretch each (mrt-195). fn( from, to, part ): the parts
//          are numbered 0 .. parts( n ) - 1 and lie in order, so what each finds can be put together
//          as one thread would have. Short loops run as they are.
// *************************************************************************

#ifndef PARALLEL_H
#define PARALLEL_H

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace parallel {

inline int threads = 0;			// at most (mray --threads); 0: the machine's

inline int parts( size_t n, size_t least = 16384 ){
	const size_t most = threads > 0 ? (size_t)threads : std::max( 1u, std::thread::hardware_concurrency() );
	return (int)std::max<size_t>( 1, std::min( most, n / least ) );
}
template<class Fn> inline void loop( size_t n, Fn fn, size_t least = 16384 ){
	const int P = parts( n, least );
	std::vector<std::thread> others;
	for( int p = 1; p < P; p++ ) others.emplace_back( [=, &fn]{ fn( n * p / P, n * ( p + 1 ) / P, p ); } );
	fn( 0, n / P, 0 );
	for( std::thread& t : others ) t.join();
}

}

#endif
