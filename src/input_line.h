// *************************************************************************
//    file: input_line.h
// purpose: know which line of the scene file the parser is on, so parse
//          warnings can say where the problem is.
//
//  main() wraps cin's buffer in a LineCountingBuf while the scene is read;
//  sceneInputLine() then returns the 1-based line of the next unread
//  character (the line of the token just read, when it ended at whitespace).
//  Outside that window it returns 0 ("unknown").
// *************************************************************************

#ifndef INPUT_LINE_H
#define INPUT_LINE_H

#include <streambuf>
#include <istream>
#include <iostream>
#include <string>

class LineCountingBuf : public std::streambuf {
	public:
		explicit LineCountingBuf( std::streambuf* src ) : _src( src ) {}

		// 1-based line of the next character the reader will consume
		int line() const {
			bool nlConsumed = _loaded && gptr() == egptr() && _ch == '\n';
			return 1 + _consumedNewlines + ( nlConsumed ? 1 : 0 );
		}

	protected:
		// one character at a time: a newline counts once it has been consumed,
		// so a token that stops at (peeks) its line's '\n' reports its own line
		int_type underflow() override {
			if( _loaded && gptr() == egptr() && _ch == '\n' )
				_consumedNewlines++;
			int_type c = _src->sbumpc();
			if( traits_type::eq_int_type( c, traits_type::eof() ) ){
				_loaded = false;
				return c;
			}
			_ch = traits_type::to_char_type( c );
			_loaded = true;
			setg( &_ch, &_ch, &_ch + 1 );
			return c;
		}

	private:
		std::streambuf* _src;
		char _ch = 0;
		bool _loaded = false;
		int _consumedNewlines = 0;
};

inline LineCountingBuf*& sceneLineCounter() {
	static LineCountingBuf* counter = nullptr;
	return counter;
}

inline int sceneInputLine() {
	return sceneLineCounter() ? sceneLineCounter()->line() : 0;
}

// A word (or nothing) where a number belongs leaves the stream failed, and a
// parse loop that keeps reading `ins >> cmd` then spins forever at 100% CPU.
// Call this after a command has been handled: if the stream failed (and is not
// simply at end of input), warn with the scene line, clear the failure and
// return true. The bad token was not consumed, so the loop reads it next as an
// ordinary word (end_material ends the block, anything else is ignored); the
// value just read keeps its default.
inline bool recoverBadNumber( std::istream& ins, const char* block, const std::string& cmd ) {
	if( !ins.fail() || ins.eof() )
		return false;
	std::cerr << "warning: scene line " << sceneInputLine() << ": " << block
	          << ": missing or bad value after '" << cmd << "'; keeping the default" << std::endl;
	ins.clear();
	return true;
}

#endif
