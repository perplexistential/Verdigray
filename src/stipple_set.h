// *************************************************************************
//    file: stipple_set.h
// purpose: begin_stipple ... end_stipple: ray-traced stippling, the dot
//          sibling of the copperplate hatching (hatch_set.h).
//
//   begin_stipple
//     spacing 0.08        # dot spacing, world units (required)
//     hb 0.4              # tone mapping, as in begin_hatch with c 0, d 1:
//     hf 1.2              #   ink fraction = 0.5 + hf*(hb - h), clamped 0..1
//     jitter 1            # 0 = regular 3D grid (Leister's Fig. 2(3a) dots),
//                         #   1 = irregular, evenly spaced (default 1)
//     seed 0              # picks the dot layout (default 0); not --seed
//     ink_color 0 0 0     # as in begin_hatch (default: the edge_color)
//     paper_color 1 1 1
//     paper_mix 0
//   end_stipple
//
// A separate block rather than `style stipple` inside begin_hatch: the hatch
// block needs laminae and Leister's weights, none of which mean anything here.
// The dots sit in the object's own frame, so they stick to it (see
// surface_t::objectPoint and Scene::calcStippling).
// *************************************************************************

#ifndef STIPPLE_SET_H
#define STIPPLE_SET_H

#include <iostream>
#include <gmVec3.h>

class stipple_set{
	public:
		const char* begin_tag() { return "begin_stipple"; }
		const char* end_tag() { return "end_stipple"; }

		// .ray script parsing; true if the block is usable (has a spacing > 0)
		bool read( std::istream& ins );

		double getSpacing( void ){ return _spacing; }
		double get_hf( void ){ return _hf; }
		double get_hb( void ){ return _hb; }
		double getJitter( void ){ return _jitter; }
		unsigned getSeed( void ){ return _seed; }

		bool hasInkColor( void ){ return _hasInk; }
		gmVector3 getInkColor( void ){ return _inkColor; }
		gmVector3 getPaperColor( void ){ return _paperColor; }
		double getPaperMix( void ){ return _paperMix; }

	private:
		double _spacing = 0.0;
		double _hf = 1.0, _hb = 0.5;
		double _jitter = 1.0;
		unsigned _seed = 0;
		bool _hasInk = false;
		gmVector3 _inkColor = gmVector3( 0, 0, 0 );
		gmVector3 _paperColor = gmVector3( 1, 1, 1 );
		double _paperMix = 0.0;
};

#endif
