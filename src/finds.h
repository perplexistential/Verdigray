// *****************************************************************************
//    file: finds.h
// purpose: `--heavy-check` (mrt-203): which kinds of path bring the picture's light in few heavy finds, the white dots.
//
// A find is one contribution to a pixel: what a camera path adds by a bounce, by the light samples of a surface, by
//  lamp paths merged or joined there, or what a lamp path adds that is joined to the camera. Its kind is the path's
//  surfaces, from the eye to the light, and who made it. Counted: the picture's heaviest finds, one for each 10^4 camera
//  samples, and the light and the number of all finds of each kind. A pixel most of whose light is one find is a dot.
//
// `shared`: could a lamp path have made it too? The heavy light of finds that none could have is what no aim of lamp paths mends.
// Only counted: no random number is drawn for it, and the picture is the same with it on and off (CPU only).
// Not in it: the lamp images', the thin images' and the lens lamps' own joins, which are pictures of their own.
// *****************************************************************************

#ifndef FINDS_H
#define FINDS_H

#include <cstdint>
#include <gm.h>
#include <vector>

namespace finds {

// who made it: the camera's bounce that met the light; its light samples; a lamp path joined to the camera; one merged where the
//  camera's path is (merge.h); one joined to a lit place (near_join.h); the caustics solver's chain; the rest (the gas, the photon map)
enum Maker : uint8_t { BOUNCE, SAMPLE, JOINED, MERGED, NEAR, CHAIN, OTHER, MAKERS };

// a path's surfaces from one end, 4 bits each: a letter, and whether more of the same follow it
//  D matt or wide, G metal, coat or highlight, M mirror share or pane, S glass, V fog or volume, H hair, W a walk through wax
struct Way {
	enum Letter { END = 0, D, G, M, S, V, H, W, MORE = 8 };
	enum { ROOM = 14 };
	uint64_t bits = 0;
	int n = 0;
	void add( int letter ){
		if( n && ( ( bits >> ( 4 * ( n - 1 ) ) ) & 7 ) == (uint64_t)letter ){ bits |= (uint64_t)MORE << ( 4 * ( n - 1 ) );  return; }
		if( n == ROOM ) return;		// (the rest is not named)
		bits |= (uint64_t)letter << ( 4 * n++ );
	}
	Way with( int letter ) const { Way w = *this;  w.add( letter );  return w; }
	// this one, then a way from the other end (its last surface next to this one's last)
	Way to( uint32_t other ) const {
		Way w = *this;
		for( int k = 7; k >= 0; k-- ) if( const uint32_t c = ( other >> ( 4 * k ) ) & 15 ){ w.add( c & 7 );  if( c & MORE ) w.add( c & 7 ); }
		return w;
	}
};

extern bool on;

// the kind of what this thread finds next
void mark( const Way& w, Maker by, bool shared );
// light v (the mean of its channels, as the camera's sample or the lamp path has it) in `pixel`
void count( double v, uint64_t pixel );
extern thread_local Way lampWay;		// the lamp path that this thread is on, from the lamp

// before a picture of `samples` camera samples; lampPart: what a lamp path's light is multiplied by to be the pixel's
void start( double samples, int perPixel, double lampPart );
void lampPart( double of );		// (learnAims, --lamp-learn: when it has chosen how many lamp paths there are)
// said after it, with the finished picture
void report( const std::vector<gmVector3>& picture );

}

#endif
