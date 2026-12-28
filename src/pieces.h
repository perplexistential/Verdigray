// *************************************************************************
//    file: pieces.h
// purpose: mray --pieces N (mrt-195): a picture of many passes kept on disk N passes
//          at a time, so that a crash, a game or a power cut costs one piece at most.
//
//  A piece is the linear mean of passes FROM .. TO-1 of the WHOLE picture, not a small
//  picture of its own: the passes keep their numbers, so the merge radius goes on falling
//  (merge.h), every pass keeps its own wavelengths and shutter time, and the mean of all
//  pieces, each counted by its passes, is the picture. What is made once a picture, not
//  once a pass (the lamps seen through the lens and through glass alone), is a file of its
//  own, `once`, and is added once.
//
//  Beside the linear picture F.pfm:   F.s13.k0123456789abcdef.p0016-0032.of0256.pfm
//                                     F.s13.k0123456789abcdef.once.of0256.pfm
//  s: the seed. k: a key of all that makes the light (the scene's text, its files' sizes
//  and times, the options, this program): a piece of any other picture has another name
//  and is never mixed in. A file is written under a name of its own, flushed to the disk,
//  then renamed, so one that has its name is whole.
// *************************************************************************

#ifndef PIECES_H
#define PIECES_H

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>
#include <sys/stat.h>
#include <gm.h>

namespace pieces {

// FNV-1a, 64 bits; a part's length goes in first, so parts cannot run into each other
struct Key {
	uint64_t h = 14695981039346656037ULL;
	void bytes( const void* p, size_t n ){ for( size_t i = 0; i < n; i++ ){ h ^= ( (const unsigned char*)p )[i];  h *= 1099511628211ULL; } }
	void add( const std::string& s ){ const uint64_t n = s.size();  bytes( &n, sizeof n );  bytes( s.data(), s.size() ); }
	void add( long long v ){ bytes( &v, sizeof v ); }
};

// a linear picture as mray writes them: PFM, little endian, rows as finalImage has them.
//  Whole or not there at all: false, with the reason on stderr, and no file of that name.
//  (Two programs may be at the same piece: each writes under a name of its own first. A pipe or a device is written as it is)
inline bool writeLinear( const std::string& path, const std::vector<gmVector3>& image, unsigned w, unsigned h ){
	struct stat st;
	const bool file = stat( path.c_str(), &st ) != 0 || S_ISREG( st.st_mode );
	const std::string part = file ? path + ".part" + std::to_string( (long)getpid() ) : path;
	auto fail = [&]( const char* what ){
		std::cerr << "error: " << path << ": " << what << ": " << strerror( errno ) << std::endl;
		if( file ) unlink( part.c_str() );
		return false;
	};
	errno = 0;
	FILE* f = fopen( part.c_str(), "wb" );
	if( !f ) return fail( "cannot open" );
	bool good = fprintf( f, "PF\n%u %u\n-1.0\n", w, h ) > 0;
	std::vector<float> row( (size_t)w * 3 );
	for( size_t y = 0; good && y < h; y++ ){
		for( size_t x = 0; x < w; x++ ) for( int k = 0; k < 3; k++ ) row[3 * x + k] = (float)image[y * w + x][k];
		good = fwrite( row.data(), sizeof( float ), row.size(), f ) == row.size();
	}
	good = good && fflush( f ) == 0 && ( !file || fsync( fileno( f ) ) == 0 );
	if( fclose( f ) != 0 ) good = false;
	if( !good ) return fail( "cannot write it" );
	if( file && rename( part.c_str(), path.c_str() ) != 0 ) return fail( "cannot name it" );
	return true;
}

// adds `share` x the picture in the file to `sum`; false if it is not a whole picture of w x h
inline bool addLinear( const std::string& path, unsigned w, unsigned h, double share, std::vector<gmVector3>& sum ){
	FILE* f = fopen( path.c_str(), "rb" );
	if( !f ) return false;
	char tag[3] = {};
	unsigned fw = 0, fh = 0;
	double scale = 0.0;
	bool good = fscanf( f, "%2s %u %u %lf", tag, &fw, &fh, &scale ) == 4 && !strcmp( tag, "PF" ) && fw == w && fh == h && scale == -1.0 && fgetc( f ) == '\n';
	std::vector<float> all( good ? (size_t)w * h * 3 : 0 );
	good = good && fread( all.data(), sizeof( float ), all.size(), f ) == all.size() && fgetc( f ) == EOF;
	fclose( f );
	if( !good ) return false;
	for( size_t i = 0; i < (size_t)w * h; i++ ) sum[i] += gmVector3( all[3 * i], all[3 * i + 1], all[3 * i + 2] ) * share;
	return true;
}

struct Set {
	std::string stem;			// F.sSEED.kKEY
	int passes = 0, each = 0;	// of the whole picture; a piece
	unsigned w = 0, h = 0;

	int count( void ) const { return ( passes + each - 1 ) / each; }
	int from( int i ) const { return i * each; }
	int to( int i ) const { return std::min( passes, ( i + 1 ) * each ); }
	// i: a piece, or -1: what is made once a picture
	std::string path( int i ) const {
		char tail[64];
		if( i < 0 ) snprintf( tail, sizeof tail, ".once.of%04d.pfm", passes );
		else snprintf( tail, sizeof tail, ".p%04d-%04d.of%04d.pfm", from( i ), to( i ), passes );
		return stem + tail;
	}
	// there, by its name and its length (a name is only given to a whole file; a length that is wrong is a damaged disk's)
	bool have( int i ) const {
		struct stat st;
		if( stat( path( i ).c_str(), &st ) != 0 ) return false;
		char head[64];
		const int n = snprintf( head, sizeof head, "PF\n%u %u\n-1.0\n", w, h );
		if( (long long)st.st_size == n + 12LL * w * h ) return true;
		std::cerr << "warning: " << path( i ) << " is not whole: it is made again" << std::endl;
		return false;
	}
	bool save( int i, const std::vector<gmVector3>& image ) const { return writeLinear( path( i ), image, w, h ); }
	// the picture out of all its files; false (and said) if one is not there or not whole
	bool picture( std::vector<gmVector3>& image ) const {
		image.assign( (size_t)w * h, gmVector3( 0, 0, 0 ) );
		for( int i = -1; i < count(); i++ )
			if( !addLinear( path( i ), w, h, i < 0 ? 1.0 : ( to( i ) - from( i ) ) / (double)passes, image ) ){
				std::cerr << "error: " << path( i ) << " cannot be read back: no picture" << std::endl;
				return false;
			}
		return true;
	}
};

inline Set setOf( const std::string& linear, uint64_t seed, uint64_t key, int passes, int each, unsigned w, unsigned h ){
	Set s;
	const bool pfm = linear.size() > 4 && linear.compare( linear.size() - 4, 4, ".pfm" ) == 0;
	char tail[64];
	snprintf( tail, sizeof tail, ".s%llu.k%016llx", (unsigned long long)seed, (unsigned long long)key );
	s.stem = linear.substr( 0, linear.size() - ( pfm ? 4 : 0 ) ) + tail;
	s.passes = passes;  s.each = each;  s.w = w;  s.h = h;
	return s;
}

}

#endif
