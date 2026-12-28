// *************************************************************************
//    file: file_stamp.h
// purpose: which files a scene's surfaces were read from, and whether any of
//          them has changed on disk since (mray --sequence, mrt-158).
//
//  A stamp is the file's size and its modification and change times; a file
//  that is not there has one too, so it is noticed when it appears. Each file
//  is looked at once per picture (of()), before it is read: one that is
//  written to meanwhile then differs at the next look. Off outside --sequence.
// *************************************************************************

#ifndef FILE_STAMP_H
#define FILE_STAMP_H

#include <map>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace filestamp {

struct Stamp {
	long long size = -1, mtime = -1, ctime = -1;
	bool operator==( const Stamp& o ) const { return size == o.size && mtime == o.mtime && ctime == o.ctime; }
	bool exists( void ) const { return size >= 0; }
};
typedef std::map<std::string, Stamp> Stamps;

inline Stamp look( const std::string& path ){
	struct stat st;
	Stamp s;
	if( stat( path.c_str(), &st ) != 0 ) return s;
	s.size = (long long)st.st_size;
	s.mtime = (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
	s.ctime = (long long)st.st_ctim.tv_sec * 1000000000LL + st.st_ctim.tv_nsec;
	return s;
}

inline bool on = false;				// mray --sequence
inline Stamps seen;					// this picture's files so far
inline std::mutex seenLock;
inline Stamps* block = nullptr;		// the files of the one surface being read, too (surface_pool.h)

inline Stamp of( const std::string& path ){
	if( !on ) return Stamp();
	std::lock_guard<std::mutex> g( seenLock );
	auto it = seen.find( path );
	if( it == seen.end() ) it = seen.emplace( path, look( path ) ).first;
	if( block ) ( *block )[path] = it->second;
	return it->second;
}
inline bool unchanged( const Stamps& files ){
	for( const auto& f : files ) if( !( look( f.first ) == f.second ) ) return false;
	return true;
}

// the files the scene names that could not be read, each once, with the reason (mrt-207): mray names
//  them all, then stops; never a picture with a piece missing
struct Unread { std::string path, why; };
inline std::vector<Unread> unread;
inline void miss( const std::string& path, std::string why ){
	std::lock_guard<std::mutex> g( seenLock );
	for( const Unread& u : unread ) if( u.path == path ) return;
	while( !why.empty() && ( why.back() == '\n' || why.back() == ' ' ) ) why.pop_back();
	unread.push_back( Unread{ path, why } );
}

}

#endif
