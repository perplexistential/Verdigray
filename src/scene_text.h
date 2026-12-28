// *************************************************************************
//    file: scene_text.h
// purpose: a .ray file's surfaces apart from the rest of it, so that mray
//          --sequence can tell whether the next picture has the same ones
//          (mrt-158).
//
//  surfaces: the begin_sphere / begin_poly / begin_mesh / begin_hair blocks of
//  the scene, in order. rest: the file without them (their line breaks stay, so
//  a warning still names the right line). The words are told apart as
//  Scene::read does: white space between them, a lone # starts a comment.
//  False if a block has no end: such a file is always read whole.
// *************************************************************************

#ifndef SCENE_TEXT_H
#define SCENE_TEXT_H

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

inline bool splitSceneText( const std::string& t, std::string& surfaces, std::string& rest, std::vector<std::string>* blocks = nullptr ){
	if( blocks ) blocks->clear();		// (each surface's words on their own)
	surfaces.clear();
	rest.clear();
	size_t at = 0, a = 0, b = 0, copied = 0;
	auto next = [&]( void ) -> bool {		// the next word, t[a, b), comments passed over
		while( true ){
			while( at < t.size() && isspace( (unsigned char)t[at] ) ) at++;
			if( at >= t.size() ) return false;
			a = at;
			while( at < t.size() && !isspace( (unsigned char)t[at] ) ) at++;
			b = at;
			if( b - a != 1 || t[a] != '#' ) return true;
			at = std::min( t.find( '\n', b ), t.size() );
		}
	};
	auto is = [&]( const char* w ){ return t.compare( a, b - a, w ) == 0; };
	bool inScene = false;
	while( next() ){
		if( is( "begin_scene" ) ) inScene = true;
		else if( is( "end_scene" ) ) inScene = false;
		if( !inScene ) continue;
		const char* end = is( "begin_sphere" ) ? "end_sphere" : is( "begin_poly" ) ? "end_poly"
			: is( "begin_mesh" ) ? "end_mesh" : is( "begin_hair" ) ? "end_hair" : nullptr;
		if( !end ) continue;
		const size_t from = a;
		do if( !next() ) return false; while( !is( end ) );
		rest.append( t, copied, from - copied );
		rest.append( std::count( t.begin() + from, t.begin() + b, '\n' ), '\n' );
		surfaces.append( t, from, b - from );
		if( blocks ) blocks->push_back( t.substr( from, b - from ) );
		surfaces += '\n';
		copied = b;
	}
	rest.append( t, copied, std::string::npos );
	return true;
}

#endif
