// *****************************************************************************
//    file: lamp_table.h
// purpose: the places that --lamp-learn found, kept in a file for a block of a movie's frames (mrt-212, mray --sequence's
//          `learn=`): learned once, from the scene of the block's first frame, by a seed that is the block's, and read by all of
//          its frames, whichever is drawn first, alone or after a stop.
//
//  The light is right with any table: a path is sent by it, and every weight reads the same one. It names places, no lamps: which
//  lamp a path starts from is each frame's own. In it are the learned places and the shares alone; the things in the scene and what a look
//  through the camera meets are each frame's own as well (Learner::again). At least a twentieth of each kind's paths (the sky's, the suns',
//  the lamps') go by no place at all (KEPT x EVEN's part of the half that is not learned), so nothing gets the chance 0.
//  What an old table costs is noise, where the light has gone on to.
//
//  each: how many lamp paths a camera sample has is measured with the table on the block's first frame and on its last, and the larger is kept:
//  a block that begins on an empty view would else have too few of them to its end.
//
//  made: a sum of all that the learning hangs on: the text of the first and the last frame, the options, the program, the block; and beside it the size
//  and times of every file those two read. If one differs the file is refused, and the block learned anew (the same places, if only times differ).
//  settings, lamps: what a frame must have in common with the first one; else it learns for itself. So it does with light of a kind that
//  the first frame had none of. where: a sum of the lamps' places and strengths and of what glows, which may differ.
//  Written under a name of its own, flushed, then renamed (as pieces.h): one that has its name is whole. The numbers are hexadecimal, so what is
//  read is what was written, to the last bit.
// *****************************************************************************

#ifndef LAMP_TABLE_H
#define LAMP_TABLE_H

#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include "file_stamp.h"
#include "lamp_learn.h"
#include "pieces.h"

struct LampTable {
	uint64_t made = 0, where = 0;
	filestamp::Stamps files;
	std::string settings, lamps;
	int each = 0;					// lamp paths a camera sample; 0: the first frame had none
	int shadows = 0;				// mrt-223: Scene::shadowRays
	void more( int n, int k ){ each = each > n ? each : n;  shadows = !shadows || !k ? 0 : shadows > k ? shadows : k; }		// (another frame's: the larger; 0 shadow rays: all)
	LampAims aims[learn::KINDS];

	std::string text( void ) const {
		std::ostringstream o;
		char b[320];
		auto line = [&]( auto... v ){ snprintf( b, sizeof b, v... );  o << b; };
		o << "verdigray lamp table 3\n";
		line( "made %016llx\nwhere %016llx\n", (unsigned long long)made, (unsigned long long)where );
		o << "settings " << settings << "\nlamps " << lamps << "\neach " << each << " " << shadows << "\nfiles " << files.size() << "\n";
		for( const auto& f : files ) o << f.second.size << " " << f.second.mtime << " " << f.second.ctime << " " << f.first << "\n";
		for( const LampAims& a : aims ){
			line( "kind %d %a %a %a %a %zu\n", a.on ? 1 : 0, a.learned, a.give[0], a.give[1], a.give[2], a.places.size() );
			for( const LampAim& t : a.places ) line( "%a %a %a %a %a\n", t.c.x, t.c.y, t.c.z, t.r, t.p );
		}
		return o.str();
	}
	static std::string sum( const std::string& s ){
		pieces::Key k;
		k.add( s );
		char b[40];
		snprintf( b, sizeof b, "whole %016llx\n", (unsigned long long)k.h );
		return b;
	}
	bool save( const std::string& path ) const {
		const std::string t = text(), all = t + sum( t ), part = path + ".part" + std::to_string( (long)getpid() );
		errno = 0;
		FILE* f = fopen( part.c_str(), "wb" );
		bool good = f && fwrite( all.data(), 1, all.size(), f ) == all.size() && fflush( f ) == 0 && fsync( fileno( f ) ) == 0;
		if( f && fclose( f ) != 0 ) good = false;
		good = good && rename( part.c_str(), path.c_str() ) == 0;
		if( !good ){ std::cerr << "error: " << path << ": cannot write it: " << strerror( errno ) << std::endl;  unlink( part.c_str() ); }
		return good;
	}
	// null: it is this one; else why not
	const char* load( const std::string& path, uint64_t asked ){
		*this = LampTable();
		std::ifstream file( path, std::ios::binary );
		if( !file ) return "there is none yet";
		const std::string all( ( std::istreambuf_iterator<char>( file ) ), std::istreambuf_iterator<char>() );
		const size_t tail = sum( "" ).size();
		if( all.size() < tail || all.compare( all.size() - tail, tail, sum( all.substr( 0, all.size() - tail ) ) ) != 0 ) return "the file is damaged, or of another kind";
		std::istringstream in( all );
		std::string l, word;
		auto after = [&]( const char* name ){		// the line `name ...`, without the name
			const std::string n = std::string( name ) + " ";
			if( !std::getline( in, l ) || l.compare( 0, n.size(), n ) != 0 ) return false;
			l.erase( 0, n.size() );
			return true;
		};
		if( !std::getline( in, l ) || l != "verdigray lamp table 3" ) return "it is of another version";
		if( !after( "made" ) ) return "it is damaged";
		made = strtoull( l.c_str(), nullptr, 16 );
		if( made != asked ) return "it was made for another scene, with other options or by another program";
		if( !after( "where" ) ) return "it is damaged";
		where = strtoull( l.c_str(), nullptr, 16 );
		if( !after( "settings" ) ) return "it is damaged";
		settings = l;
		if( !after( "lamps" ) ) return "it is damaged";
		lamps = l;
		if( !after( "each" ) ) return "it is damaged";
		if( sscanf( l.c_str(), "%d %d", &each, &shadows ) != 2 || shadows < 0 ) return "it is damaged";
		if( !after( "files" ) || each < 0 ) return "it is damaged";
		for( size_t n = strtoull( l.c_str(), nullptr, 10 ); n > 0; n-- ){
			filestamp::Stamp s;
			int at = 0;
			if( !std::getline( in, l ) || sscanf( l.c_str(), "%lld %lld %lld %n", &s.size, &s.mtime, &s.ctime, &at ) != 3 || at < 1 ) return "it is damaged";
			files[l.substr( (size_t)at )] = s;
		}
		for( LampAims& a : aims ){
			int on = 0;
			size_t n = 0;
			if( !std::getline( in, l ) || sscanf( l.c_str(), "kind %d %la %la %la %la %zu", &on, &a.learned, &a.give[0], &a.give[1], &a.give[2], &n ) != 6 ) return "it is damaged";
			a.on = on != 0;
			for( ; n > 0; n-- ){
				LampAim t = {};
				if( !std::getline( in, l ) || sscanf( l.c_str(), "%la %la %la %la %la", &t.c.x, &t.c.y, &t.c.z, &t.r, &t.p ) != 5 ) return "it is damaged";
				a.places.push_back( t );
			}
		}
		if( !filestamp::unchanged( files ) ) return "a file that the block's first or last frame reads has changed";
		return nullptr;
	}
};

#endif
