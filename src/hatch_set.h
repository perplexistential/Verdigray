// *************************************************************************
//    file: hatch_set.h
//  author: Alex Morais
// purpose: a class to hold one set of hatching laminae and the parameters
// created: 1-23-2007
// *************************************************************************

#ifndef HATCH_SET_H
#define HATCH_SET_H

#include <iostream>
#include <cstring>
#include <gmVec3.h>
#include <gmVec4.h>
#include <vector>

using namespace std;

class lamina{
	public:

		gmVector4* _e;	// plane coeffs
		double _a,		// plane offset
			   _c,		// weight factor
			   _d;		// weight factor

		const char* begin_tag() { return "begin_lamina"; }
		const char* end_tag() { return "end_lamina"; }

		bool read( std::istream& ins );
};

typedef vector <lamina*> LaminaVec;

class hatch_set{
	public:

		const char* begin_tag() { return "begin_hatch"; }
		const char* end_tag() { return "end_hatch"; }

		// .ray script parsing function
		bool read( std::istream& ins );

		double get_hf( void ){ return _hf; }
		double get_hb( void ){ return _hb; }
		int numOfLamina( void ){ return _laminaVec.size(); }
		lamina* getLamina( int index ){ return _laminaVec[index]; }

		// Leister's depth-ring term r = (lambda mod a0)/a0 (Eq.2), weighted
		// by c0 (in the union) and d0 (in the sum) of Eq.5. It is OFF unless
		// the hatch block has `ring a0 c0 d0`, or `legacy_rings`, which
		// restores the pre-fix behaviour: r always on, using lamina 0's a, c, d.
		bool hasRing( void ){ return _hasRing || _legacyRings; }
		bool legacyRings( void ){ return _legacyRings; }
		double get_a0( void ){ return _legacyRings ? _laminaVec[0]->_a : _ringA; }
		double get_c0( void ){ return _legacyRings ? _laminaVec[0]->_c : _ringC; }
		double get_d0( void ){ return _legacyRings ? _laminaVec[0]->_d : _ringD; }

		// Colours of the print. ink_color: the hatch lines (default: the
		// material's edge_color, as before). paper_color: the gaps between
		// the lines (default white). paper_mix 0..1: how much of the shaded
		// colour shows through the gaps (0 = flat paper, the old look).
		bool hasInkColor( void ){ return _hasInk; }
		gmVector3 getInkColor( void ){ return _inkColor; }
		gmVector3 getPaperColor( void ){ return _paperColor; }
		double getPaperMix( void ){ return _paperMix; }

	private:
		bool _hasInk = false;
		gmVector3 _inkColor = gmVector3( 0, 0, 0 );
		gmVector3 _paperColor = gmVector3( 1, 1, 1 );
		double _paperMix = 0.0;
		LaminaVec _laminaVec;	// the first plane's coefficients
		double _hf,			// line thickness factor
			   _hb;			// line thickness term
			   // (h - hb)hf  =  line thickness modifier
		bool _hasRing = false,		// `ring a0 c0 d0` given
			 _legacyRings = false;	// `legacy_rings` given
		double _ringA = 1.0,
			   _ringC = 0.0,
			   _ringD = 0.0;
};

#endif


