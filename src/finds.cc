// finds.cc: the heaviest finds by path kind (finds.h, mrt-203)
#include "finds.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

using namespace std;

namespace finds {

bool on = false;
thread_local Way lampWay;

namespace {
struct Sum { double light = 0.0;  uint64_t n = 0; };
struct Find { double v;  uint64_t pixel, kind; };
struct Mine {		// a thread's
	vector<Find> heap;		// its heaviest, the lightest of them on top
	unordered_map<uint64_t, Sum> kinds;
};
mutex making;
vector<unique_ptr<Mine>> all;
thread_local Mine* mine = nullptr;
thread_local uint64_t mineOf = 0;		// the picture that `mine` is of
thread_local uint64_t kind = 0;
uint64_t picture = 0;
size_t most = 0;
double part[2] = { 1.0, 1.0 };		// of the camera's finds, of a lamp path's

bool lighter( const Find& a, const Find& b ){ return a.v > b.v; }		// (for a heap with the lightest on top)

const char* const MADE[MAKERS] = { "bounce", "light sample", "lamp path", "merged lamp path", "near join", "solver's chain", "other" };

string name( uint64_t kind ){
	string s = "E";
	for( int k = 0; k < Way::ROOM; k++ ){
		const int c = ( kind >> ( 4 * ( k + 1 ) ) ) & 15;
		if( !c ) break;
		s += "?DGMSVHW"[c & 7];
		if( c & Way::MORE ) s += '+';
	}
	return s + "L";
}
}

void mark( const Way& w, Maker by, bool shared ){ kind = w.bits << 4 | (uint64_t)by << 1 | (uint64_t)shared; }

void count( double v, uint64_t pixel ){
	if( mineOf != picture ){
		lock_guard<mutex> g( making );
		all.emplace_back( new Mine );
		mine = all.back().get();
		mineOf = picture;
	}
	v *= part[( kind >> 1 & 7 ) == JOINED];
	if( !( v > 0.0 ) || !std::isfinite( v ) ) return;
	Sum& s = mine->kinds[kind];
	s.light += v;  s.n++;
	vector<Find>& h = mine->heap;
	if( h.size() < most ){ h.push_back( { v, pixel, kind } );  push_heap( h.begin(), h.end(), lighter ); }
	else if( v > h.front().v ){ pop_heap( h.begin(), h.end(), lighter );  h.back() = { v, pixel, kind };  push_heap( h.begin(), h.end(), lighter ); }
}

void start( double samples, int perPixel, double lampPart ){
	all.clear();
	picture++;
	most = max<size_t>( 100, (size_t)( samples * 1e-4 ) );
	part[0] = 1.0 / perPixel;
	part[1] = lampPart;
}
void lampPart( double of ){ part[1] = of; }

void report( const vector<gmVector3>& pic ){
	vector<Find> top;
	map<uint64_t, Sum> kinds;
	for( const unique_ptr<Mine>& m : all ){
		top.insert( top.end(), m->heap.begin(), m->heap.end() );
		for( const auto& k : m->kinds ){ Sum& s = kinds[k.first];  s.light += k.second.light;  s.n += k.second.n; }
	}
	all.clear();
	picture++;		// (no thread goes on with what is gone)
	sort( top.begin(), top.end(), lighter );
	if( top.size() > most ) top.resize( most );
	double light = 0.0, heavy = 0.0, mean = 0.0;
	for( const auto& k : kinds ) light += k.second.light;
	for( const gmVector3& c : pic ) mean += ( c[0] + c[1] + c[2] ) / 3.0;
	mean /= max<size_t>( 1, pic.size() );
	if( !( light > 0.0 ) || top.empty() ){ cerr << "heavy check: no light was found" << endl;  return; }
	struct Kind { double heavy = 0.0, most = 0.0;  uint64_t n = 0, dots = 0; };
	map<uint64_t, Kind> of;
	uint64_t dots = 0;
	double alone = 0.0, mostOver = 0.0;
	for( const Find& f : top ){
		const double p = f.pixel < pic.size() ? ( pic[f.pixel][0] + pic[f.pixel][1] + pic[f.pixel][2] ) / 3.0 : 0.0;
		Kind& k = of[f.kind];
		k.heavy += f.v;  k.n++;  heavy += f.v;
		if( !( f.kind & 1 ) ) alone += f.v;
		// (over what the pixel has without it, and a part of the picture's mean: a black pixel's is no measure)
		const double over = f.v / ( max( 0.0, p - f.v ) + 0.1 * mean );
		k.most = max( k.most, over );  mostOver = max( mostOver, over );
		if( over > 1.0 ){ k.dots++;  dots++; }
	}
	vector<pair<uint64_t, Kind>> list( of.begin(), of.end() );
	stable_sort( list.begin(), list.end(), []( const pair<uint64_t, Kind>& a, const pair<uint64_t, Kind>& b ){ return a.second.heavy > b.second.heavy; } );
	const ios::fmtflags was = cerr.flags();
	const streamsize digits = cerr.precision();
	cerr << fixed << setprecision( 3 ) << "heavy check: the heaviest " << top.size() << " finds (one for 10000 camera samples) bring " << 100.0 * heavy / light << "% of the light, "
		<< 100.0 * alone / light << "% that no lamp path could have brought; " << dots << " of them outshine all else in their pixel (and a tenth of the picture's mean), by "
		<< setprecision( 1 ) << mostOver << " times at most" << endl;
	cerr << "heavy check: % of the light in heavy finds, % in all of the kind, heavy finds, dots, the worst, the way from the eye, its maker" << endl;
	for( size_t i = 0; i < list.size() && i < 16; i++ ){
		const Kind& k = list[i].second;
		cerr << "heavy check: " << setprecision( 3 ) << setw( 8 ) << 100.0 * k.heavy / light << setw( 9 ) << 100.0 * kinds[list[i].first].light / light << setw( 8 ) << k.n << setw( 7 ) << k.dots
			<< setprecision( 1 ) << setw( 9 ) << k.most << "  " << name( list[i].first ) << ", " << MADE[list[i].first >> 1 & 7] << ( list[i].first & 1 ? "" : ", no lamp path's" ) << endl;
	}
	cerr.flags( was );
	cerr.precision( digits );
}

}
