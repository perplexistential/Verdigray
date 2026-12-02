// *************************************************************************
//    file: hatch_set.cc
//  author: Alex Morais
// purpose: a class to hold materials of surfaces(primitive, but under
// 			construction)
// created: 4-19-2007
// *************************************************************************

#include <iostream>
#include <fstream>
#include <cstdlib>
#include <gmVec4.h>
#include <vector>
#include <limits>
#include "hatch_set.h"
#include "input_line.h"

// Unknown words in a hatch/lamina block used to be dropped silently, so a
// typo like `#begin_lamina` (no space after '#') quietly disabled a lamina.
// One warning per line: the first unknown token stands for the rest of it.
static void warnUnknown( const char* block, const std::string& tok ){
	static int lastLine = -1;
	int line = sceneInputLine();
	if( line == lastLine && line > 0 )
		return;
	lastLine = line;
	std::cerr << "warning: scene line " << line << ": " << block
		<< ": unknown token '" << tok << "' ignored";
	if( tok.size() > 1 && tok[0] == '#' )
		std::cerr << " (a comment is '#' followed by a space)";
	std::cerr << std::endl;
}

bool hatch_set::read( std::istream& ins ){
	
	std::string cmd;
	
	bool	seen_end_tag = false;
	bool	seen_lamina = false;
	bool	seen_hf = false;
	bool	seen_hb = false;

	// hatching lines
	_hf = 1.0;
	_hb = 0.0;
	_hasRing = false;
	_legacyRings = false;
	_hasInk = false;
	_paperColor = gmVector3( 1, 1, 1 );
	_paperMix = 0.0;

	// Loop and read until we reach the end of the view construct
	while( !seen_end_tag ){
		
		//
		if( !( ins >> cmd ) ){
			std::cerr << "warning: scene line " << sceneInputLine() << ": begin_hatch: no "
				<< end_tag() << " before the end of the file" << std::endl;
			break;
		}
		//
		
		// Skip a comment line; ignore input until end-of-line		
		if( cmd == "#" ){
			ins.ignore( std::numeric_limits<int>::max(), '\n' ); 
		}
		// Detect end of the block
		else if( cmd == this->end_tag() ){
			seen_end_tag = true;
		}

		// Read in commands
		else if( cmd == "begin_lamina" ){

			// temporary holder of input
			lamina* newLamina = new lamina();

			int line = sceneInputLine();
			if( !newLamina->read(ins) ){
				std::cerr << "warning: scene line " << line << ": lamina ignored: it needs a, e, c and d" << std::endl;
				delete newLamina;
			}
			else if( newLamina->_a <= 0 ){
				std::cerr << "warning: scene line " << line << ": lamina ignored: a must be > 0" << std::endl;
				delete newLamina;
			}
			else if( numOfLamina() >= 2 ){
				std::cerr << "warning: scene line " << line << ": lamina ignored: at most 2 laminae per hatch" << std::endl;
				delete newLamina;
			}
			else{
				_laminaVec.push_back( newLamina );
				seen_lamina = true;
			}
		}
		// Leister's Eq.2 depth-ring term, with its own spacing and weights
		else if( cmd == "ring" ){
			if( !( ins >> _ringA >> _ringC >> _ringD ) ){
				std::cerr << "warning: scene line " << sceneInputLine() << ": ring ignored: it needs three numbers, a0 c0 d0" << std::endl;
				ins.clear();	// let the next word parse as a command
			}
			else if( _ringA <= 0 )
				std::cerr << "warning: scene line " << sceneInputLine() << ": ring ignored: a0 must be > 0" << std::endl;
			else
				_hasRing = true;
		}
		// old look: r always on, using lamina 0's a, c, d (see hatch_set.h)
		else if( cmd == "legacy_rings" ){
			_legacyRings = true;
		}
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
		else if( cmd == "hf" ){
			ins >> _hf;
			seen_hf = true;
		}
		else if( cmd == "hb" ){
			ins >> _hb;
			seen_hb = true;
		}
		else
			warnUnknown( "begin_hatch", cmd );
	}

	if( _hasRing && _legacyRings )
		std::cerr << "warning: begin_hatch has both ring and legacy_rings; legacy_rings wins" << std::endl;
	if( seen_lamina && !( seen_hf && seen_hb ) )
		std::cerr << "warning: scene line " << sceneInputLine() << ": hatch ignored: it needs hf and hb" << std::endl;

	// Does this material have hatching lines?
	if( seen_lamina && seen_hf && seen_hb )
		return true;
	else
		return false;
}

bool lamina::read( std::istream& ins ){
	
	std::string cmd;
	
	bool	seen_end_tag = false;
	bool	seen_e = false;
	bool	seen_c = false;
	bool	seen_d = false;
	bool	seen_a = false;

	// hatching lines
	_a = 0.4;
	_e = NULL;
	_c = 1.0;
	_d = 1.0;

	// Loop and read until we reach the end of the view construct
	while( !seen_end_tag ){

		//
		if( !( ins >> cmd ) ){
			std::cerr << "warning: scene line " << sceneInputLine() << ": begin_lamina: no "
				<< end_tag() << " before the end of the file" << std::endl;
			break;
		}
		//
		
		// Skip a comment line; ignore input until end-of-line		
		if( cmd == "#" ){
			ins.ignore( std::numeric_limits<int>::max(), '\n' ); 
		}
		// Detect end of the block
		else if( cmd == this->end_tag() ){
			seen_end_tag = true;
		}
		else if( cmd == "a" ){
			ins >> _a;
			seen_a = true;
		}
		else if( cmd == "e" ){
			gmVector4 e;
			ins >> e;
			_e = new gmVector4(e);
			seen_e = true;
		}
		else if( cmd == "c" ){
			ins >> _c;
			seen_c = true;
		}
		else if( cmd == "d" ){
			ins >> _d;
			seen_d = true;
		}
		else
			warnUnknown( "begin_lamina", cmd );
	}

	if( seen_e && seen_a && seen_c && seen_d )
		return true;
	else
		return false;
}

