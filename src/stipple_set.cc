// *************************************************************************
//    file: stipple_set.cc
// purpose: begin_stipple parsing; see stipple_set.h
// *************************************************************************

#include <iostream>
#include <limits>
#include <string>
#include "stipple_set.h"
#include "input_line.h"

bool stipple_set::read( std::istream& ins ){
	std::string cmd;
	int startLine = sceneInputLine();

	while( true ){
		if( !( ins >> cmd ) ){
			std::cerr << "warning: scene line " << sceneInputLine() << ": begin_stipple: no "
				<< end_tag() << " before the end of the file" << std::endl;
			break;
		}
		if( cmd == "#" )
			ins.ignore( std::numeric_limits<int>::max(), '\n' );
		else if( cmd == end_tag() )
			break;
		else if( cmd == "spacing" ) ins >> _spacing;
		else if( cmd == "hf" ) ins >> _hf;
		else if( cmd == "hb" ) ins >> _hb;
		else if( cmd == "jitter" ){
			ins >> _jitter;
			if( _jitter < 0.0 ) _jitter = 0.0;
			if( _jitter > 1.0 ) _jitter = 1.0;
		}
		else if( cmd == "seed" ) ins >> _seed;
		else if( cmd == "ink_color" ){
			ins >> _inkColor;
			_inkColor.clamp( 0.0, 1.0 );
			_hasInk = true;
		}
		else if( cmd == "paper_color" ){
			ins >> _paperColor;
			_paperColor.clamp( 0.0, 1.0 );
		}
		else if( cmd == "paper_mix" ){
			ins >> _paperMix;
			if( _paperMix < 0.0 ) _paperMix = 0.0;
			if( _paperMix > 1.0 ) _paperMix = 1.0;
		}
		else
			std::cerr << "warning: scene line " << sceneInputLine()
				<< ": begin_stipple: unknown token '" << cmd << "' ignored" << std::endl;
		if( !ins ){
			std::cerr << "warning: scene line " << sceneInputLine()
				<< ": begin_stipple: bad value after '" << cmd << "'" << std::endl;
			ins.clear();
		}
	}

	if( !( _spacing > 0.0 ) ){
		std::cerr << "warning: scene line " << startLine
			<< ": stipple ignored: it needs spacing > 0" << std::endl;
		return false;
	}
	return true;
}
