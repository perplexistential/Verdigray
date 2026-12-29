//*****************************************************************************
//    file: options.h
// purpose: the command line as a table (mray.cc main): a row an option, with its name, what follows it and what that
//          does. Reading, what is said of a wrong value, and the usage text all come from the rows.
//*****************************************************************************

#ifndef OPTIONS_H
#define OPTIONS_H

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace options {

typedef char** Values;

struct Option {
	std::string name, takes;				// takes: the usage text's word for each value; none: ""
	std::function<bool( Values )> set;		// false: a wrong value (it has said what is right)
	int fixed = -1;							// how many values, where `takes` is no list of them
	bool gone = false;						// still read, named in a warning, no effect; not in the usage text
	int values( void ) const { return fixed >= 0 ? fixed : takes.empty() ? 0 : 1 + (int)std::count( takes.begin(), takes.end(), ' ' ); }
};

// one word of a few: `to` becomes the number beside it
template<class T> Option word( const char* name, T& to, const std::vector<std::pair<std::string, int>>& of ){
	Option o = { name, "", nullptr };
	std::string right;
	for( size_t k = 0; k < of.size(); k++ ){
		o.takes += ( k ? "|" : "" ) + of[k].first;
		right += ( !k ? "" : k + 1 < of.size() ? ", " : " or " ) + of[k].first;
	}
	o.set = [=, &to]( Values v ){
		for( const auto& w : of ) if( w.first == v[0] ){ to = (T)w.second;  return true; }
		std::cerr << name << ": " << right << std::endl;
		return false;
	};
	return o;
}
template<class T> Option onOff( const char* name, T& to ){ return word( name, to, { { "on", 1 }, { "off", 0 } } ); }

// no value: the option alone sets it
template<class T> Option flag( const char* name, T& to, int value = 1 ){ return { name, "", [=, &to]( Values ){ to = (T)value;  return true; } }; }

// a value that cannot be wrong
template<class F> Option value( const char* name, const char* takes, F set ){ return { name, takes, [=]( Values v ){ set( v );  return true; } }; }

// `now`: what is always so since the choice went ("": nothing to say it by). Is that what v asks for?
inline bool stillSo( const std::string& v, const std::string& now ){
	if( v == now ) return true;
	char *a, *b;
	const double x = strtod( v.c_str(), &a ), y = strtod( now.c_str(), &b );
	return !v.empty() && !now.empty() && !*a && !*b && x == y;		// (0.0 for 0)
}

// an option that is no more: named in a warning, unless it asks for what is now always so
inline Option gone( const char* name, const char* takes, const char* now ){
	const bool any = *takes;
	Option o = value( name, takes, [=]( Values v ){ if( !any || !stillSo( v[0], now ) ) std::cerr << "warning: " << name << " is gone; " << ( any ? v[0] : "" ) << ( any ? " " : "" ) << "ignored" << std::endl; } );
	o.gone = true;
	return o;
}

inline void usage( const std::vector<Option>& all, const char* rest ){
	std::string line = "usage: mray";
	for( const Option& o : all ) if( !o.gone ){
		const std::string one = " [" + o.name + ( o.takes.empty() ? "" : " " ) + o.takes + "]";
		if( line.size() + one.size() > 110 ){ std::cerr << line << "\n";  line = "           "; }
		line += one;
	}
	std::cerr << line << "\n            " << rest << std::endl;
}

// everything on the command line, in its order. False: said why not
inline bool read( const std::vector<Option>& all, int argc, char* argv[], const std::function<bool( int )>& other, const char* rest ){
	for( int i = 1; i < argc; i++ ){
		const auto o = std::find_if( all.begin(), all.end(), [&]( const Option& one ){ return one.name == argv[i]; } );
		if( o != all.end() && i + o->values() < argc ){
			if( !o->set( argv + i + 1 ) ) return false;
			i += o->values();
		}
		else if( !other( i ) ){ usage( all, rest );  return false; }
	}
	return true;
}

}

#endif
