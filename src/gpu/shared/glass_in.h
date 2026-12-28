// glass_in.h: the glasses that a path is in (mrt-203, Beer's law): scene.h GlassList in one 64-bit word, as a path, each of its
//  waiting branches and each lane of the lamp images carries one. A glass is its surface's number + 1 in `bits` bits
//  (GpuMedia::beerBits), the innermost in the lowest; 0: none. As in GlassList there is room for 6, or for the 64 / bits that
//  the word holds: over 1023 surfaces 5, over 4095 4, over 65535 3. One more, and the outermost is forgotten
#ifndef MRT_GPU_GLASS_IN_H
#define MRT_GPU_GLASS_IN_H

#include "hd.h"

namespace mrt {

typedef unsigned long long GlassIn;

enum { GLASS_IN_MOST = 6 };		// GlassList::MOST

// the bits a glass takes with that many surfaces
MRT_HD int glassInBits( unsigned surfaces ){
	int b = 1;
	while( b < 32 && ( 1ull << b ) <= (unsigned long long)surfaces ) b++;
	return b;
}
// the innermost one's surface; -1: none
MRT_HD int glassTop( GlassIn in, int bits ){ return in ? (int)( in & ( ( 1ull << bits ) - 1ull ) ) - 1 : -1; }
MRT_HD GlassIn glassEnter( GlassIn in, int surf, int bits ){
	const int most = 64 / bits < GLASS_IN_MOST ? 64 / bits : GLASS_IN_MOST, all = most * bits;
	in = in << bits | (GlassIn)( surf + 1 );
	return all < 64 ? in & ( ( 1ull << all ) - 1ull ) : in;
}
MRT_HD GlassIn glassLeave( GlassIn in, int surf, int bits ){
	const GlassIn one = ( 1ull << bits ) - 1ull;
	for( int at = 0; at + bits <= 64 && in >> at; at += bits ) if( ( in >> at & one ) == (GlassIn)( surf + 1 ) ){
		const GlassIn under = in & ( ( 1ull << at ) - 1ull );
		return at + bits < 64 ? under | in >> ( at + bits ) << at : under;
	}
	return in;
}

} // namespace mrt

#endif
