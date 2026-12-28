// *************************************************************************
//    file: surface_pool.h
// purpose: mray --sequence: the surfaces of the last picture, one by one, for the next one (mrt-195).
//
//  A begin_sphere / begin_poly / begin_mesh / begin_hair block whose words are those of a block of the last picture,
//  and whose files have not changed on disk, is the same surface: Scene::read takes the object as it is. A mesh block
//  that is not (a moving mesh's next key files) is read into the object that stood in its place, which keeps what hangs
//  on the faces alone if the `shape` is the same (mesh.h). All others are freed before anything is read. Hair
//  may stand on the surface listed before it: it is kept only if that one is.
//  A surface that relief displaced is kept with its displaced copy.
//  MRT_KEEP=0 (environment, for comparing): no surface is taken from the last picture unless all are.
// *************************************************************************

#ifndef SURFACE_POOL_H
#define SURFACE_POOL_H

#include <cstdlib>
#include <cstring>
#include <map>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include "file_stamp.h"
#include "image_texture.h"
#include "mesh.h"
#include "surface.h"

class SurfacePool {
	public:
		static bool allowed( void ){ const char* e = getenv( "MRT_KEEP" );  return !e || strcmp( e, "0" ); }

		// a picture with these blocks is about to be read
		void begin( std::vector<std::string>& blocks ){
			std::vector<Item> old;
			old.swap( items );
			items.resize( blocks.size() );
			at = keptCount = againCount = 0;
			std::multimap<std::string, size_t> byText;
			for( size_t k = 0; k < old.size() && allowed(); k++ ) if( old[k].read ) byText.emplace( old[k].text, k );
			std::vector<char> used( old.size(), 0 );
			size_t before = none;			// the block a hair block may stand on
			for( size_t i = 0; i < blocks.size(); i++ ){
				Item& it = items[i];
				it.text.swap( blocks[i] );
				const bool hair = is( it.text, "begin_hair" );
				const auto range = byText.equal_range( it.text );
				for( auto r = range.first; r != range.second && !it.kept; ++r ){
					Item& o = old[r->second];
					if( used[r->second] ) continue;
					if( hair && !( before == none ? !o.before : items[before].kept && items[before].read == o.before ) ) continue;
					bool same = true;
					for( const auto& f : o.files ) if( !( filestamp::of( f.first ) == f.second ) || !f.second.exists() ) same = false;
					if( !same ) continue;
					used[r->second] = 1;
					it = o;
					it.kept = true;
					keptCount++;
					for( const auto& f : it.files ){ meshSurface::uses( f.first );  image_texture::uses( f.first ); }
				}
				if( !hair ) before = i;
			}
			for( size_t k = 0; k < old.size(); k++ ){
				if( used[k] ) continue;
				if( old[k].copy ) delete old[k].copy;
				if( allowed() && k < items.size() && !items[k].kept && old[k].read && is( items[k].text, "begin_mesh" ) && is( old[k].text, "begin_mesh" ) )
					items[k].again = (meshSurface*)old[k].read;
				else delete old[k].read;
			}
		}
		// Scene::read has met a surface's block: the last picture's object, the block then passed over in the stream; or NULL: read it
		surface_t* take( const std::string& tag, std::istream& ins ){
			if( at >= items.size() || !is( items[at].text, tag.c_str() ) ){ lost = true;  return NULL; }
			Item& it = items[at];
			if( !it.kept ){ filestamp::block = &it.files;  return NULL; }
			std::istringstream words( it.text );
			std::string a, b;
			for( words >> a; next( words, a ); ) if( !next( ins, b ) || a != b ){ lost = true;  break; }
			at++;
			return it.read;
		}
		// the object to read this mesh into, or NULL
		meshSurface* again( void ){
			if( at >= items.size() || !items[at].again ) return NULL;
			againCount++;
			meshSurface* m = items[at].again;
			items[at].again = NULL;
			return m;
		}
		// and it was read: s (NULL: nothing came of it), standing on `before`
		void done( surface_t* s, surface_t* before ){
			filestamp::block = NULL;
			if( at >= items.size() ) return;
			items[at].read = s;
			items[at].before = before;
			at++;
		}
		// relief: s's displaced copy, if it is still there (Scene::applyRelief); and a new one
		surface_t* copyOf( surface_t* s ){ Item* it = find( s );  return it ? it->copy : NULL; }
		void copied( surface_t* s, surface_t* copy ){ if( Item* it = find( s ) ) it->copy = copy; }
		void noCopies( void ){ for( Item& it : items ){ delete it.copy;  it.copy = NULL; } }

		// the picture is read. False: Scene::read did not meet the blocks this was given
		bool end( void ){
			for( Item& it : items ){ delete it.again;  it.again = NULL; }
			filestamp::block = NULL;
			return !lost && at == items.size();
		}
		// the surfaces are gone, or go to another owner
		void forget( void ){ items.clear();  lost = false; }
		void free( void ){
			for( Item& it : items ){ delete it.copy;  delete it.read;  delete it.again; }
			forget();
		}
		size_t size( void ) const { return items.size(); }
		size_t kept( void ) const { return keptCount; }
		size_t refilled( void ) const { return againCount; }

	private:
		struct Item {
			std::string text;
			filestamp::Stamps files;		// all that was read for it
			surface_t* read = NULL;			// as Scene::read made it
			surface_t* copy = NULL;			// displaced by relief: this one is seen
			surface_t* before = NULL;
			meshSurface* again = NULL;		// the last picture's in this place, to be read into
			bool kept = false;
		};
		static const size_t none = (size_t)-1;
		std::vector<Item> items;
		size_t at = 0, keptCount = 0, againCount = 0;
		bool lost = false;

		static bool is( const std::string& text, const char* tag ){
			const size_t n = strlen( tag );
			return text.compare( 0, n, tag ) == 0 && ( text.size() == n || isspace( (unsigned char)text[n] ) );
		}
		// the next word, comments passed over as Scene::read does
		static bool next( std::istream& in, std::string& w ){
			while( in >> w ){
				if( w != "#" ) return true;
				in.ignore( std::numeric_limits<std::streamsize>::max(), '\n' );
			}
			return false;
		}
		Item* find( surface_t* s ){ for( Item& it : items ) if( it.read == s ) return &it;  return NULL; }
};

#endif
