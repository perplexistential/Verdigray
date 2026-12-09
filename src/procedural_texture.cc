// *************************************************************************
//    file: procedural_texture.cc
// purpose: begin_texture parsing and the patterns; see procedural_texture.h
// *************************************************************************

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include "procedural_texture.h"
#include "input_line.h"

// ---- Ken Perlin's Improved Noise (2002), from his reference Java code -------
//  https://mrl.cs.nyu.edu/~perlin/noise/  (the permutation is his, verbatim)
namespace {

const int permutation[256] = { 151,160,137,91,90,15,
	131,13,201,95,96,53,194,233,7,225,140,36,103,30,69,142,8,99,37,240,21,10,23,
	190, 6,148,247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,57,177,33,
	88,237,149,56,87,174,20,125,136,171,168, 68,175,74,165,71,134,139,48,27,166,
	77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,55,46,245,40,244,
	102,143,54, 65,25,63,161, 1,216,80,73,209,76,132,187,208, 89,18,169,200,196,
	135,130,116,188,159,86,164,100,109,198,173,186, 3,64,52,217,226,250,124,123,
	5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,189,28,42,
	223,183,170,213,119,248,152, 2,44,154,163, 70,221,153,101,155,167, 43,172,9,
	129,22,39,253, 19,98,108,110,79,113,224,232,178,185, 112,104,218,246,97,228,
	251,34,242,193,238,210,144,12,191,179,162,241, 81,51,145,235,249,14,239,107,
	49,192,214, 31,181,199,106,157,184, 84,204,176,115,121,50,45,127, 4,150,254,
	138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180 };

struct PermTable{
	int p[512];
	PermTable(){ for( int i = 0; i < 256; i++ ) p[256+i] = p[i] = permutation[i]; }
};
const PermTable P;

inline double fade( double t ){ return t * t * t * ( t * ( t * 6 - 15 ) + 10 ); }
inline double lerp( double t, double a, double b ){ return a + t * ( b - a ); }
inline double grad( int hash, double x, double y, double z ){
	int h = hash & 15;
	double u = h < 8 ? x : y,
	       v = h < 4 ? y : h == 12 || h == 14 ? x : z;
	return ( ( h & 1 ) == 0 ? u : -u ) + ( ( h & 2 ) == 0 ? v : -v );
}

double noise( double x, double y, double z ){
	const int* p = P.p;
	double fx = std::floor( x ), fy = std::floor( y ), fz = std::floor( z );
	int X = (int)(long long)fx & 255, Y = (int)(long long)fy & 255, Z = (int)(long long)fz & 255;
	x -= fx; y -= fy; z -= fz;
	double u = fade( x ), v = fade( y ), w = fade( z );
	int A = p[X  ]+Y, AA = p[A]+Z, AB = p[A+1]+Z,
	    B = p[X+1]+Y, BA = p[B]+Z, BB = p[B+1]+Z;
	return lerp( w, lerp( v, lerp( u, grad( p[AA  ], x  , y  , z   ),
	                                  grad( p[BA  ], x-1, y  , z   ) ),
	                         lerp( u, grad( p[AB  ], x  , y-1, z   ),
	                                  grad( p[BB  ], x-1, y-1, z   ) ) ),
	                lerp( v, lerp( u, grad( p[AA+1], x  , y  , z-1 ),
	                                  grad( p[BA+1], x-1, y  , z-1 ) ),
	                         lerp( u, grad( p[AB+1], x  , y-1, z-1 ),
	                                  grad( p[BB+1], x-1, y-1, z-1 ) ) ) );
}

inline double noise( const gmVector3& q ){ return noise( q[0], q[1], q[2] ); }
inline double clamp01( double x ){ return x < 0 ? 0 : x > 1 ? 1 : x; }

} // namespace
// ---------------------------------------------------------------------------

double procedural_texture::fbm( const gmVector3& q ) const {
	double sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < _octaves; i++ ){
		sum += amp * noise( q * f );
		norm += amp;
		amp *= 0.5; f *= 2.0;
	}
	return norm > 0 ? sum / norm : 0;
}

double procedural_texture::turb( const gmVector3& q ) const {
	double sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < _octaves; i++ ){
		sum += amp * std::fabs( noise( q * f ) );
		norm += amp;
		amp *= 0.5; f *= 2.0;
	}
	return norm > 0 ? sum / norm : 0;
}

namespace {
inline double smoothstep( double a, double b, double x ){
	const double t = clamp01( ( x - a ) / ( b - a ) );
	return t * t * ( 3 - 2 * t );
}
// pbrt-v3 Checkerboard's bumpInt: the length of [0, x] in odd cells (floor odd)
inline double bumpInt( double x ){
	const double h = std::floor( x / 2 );
	return h + 2 * std::max( x / 2 - h - 0.5, 0.0 );
}
}

double procedural_texture::fbmF( const gmVector3& q, double nOct ) const {
	if( nOct >= _octaves ) return fbm( q );
	const int nInt = (int)std::floor( nOct );
	const double part = smoothstep( 0.3, 0.7, nOct - nInt );
	double sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < _octaves; i++ ){
		if( i < nInt )			sum += amp * noise( q * f );
		else if( i == nInt )	sum += amp * part * noise( q * f );
		norm += amp;
		amp *= 0.5; f *= 2.0;
	}
	return norm > 0 ? sum / norm : 0;
}

double procedural_texture::turbF( const gmVector3& q, double nOct ) const {
	if( nOct >= _octaves ) return turb( q );
	const double MEAN_ABS = 0.22;		// the mean |noise| (measured over 2M points)
	const int nInt = (int)std::floor( nOct );
	const double part = smoothstep( 0.3, 0.7, nOct - nInt );
	double sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < _octaves; i++ ){
		if( i < nInt )			sum += amp * std::fabs( noise( q * f ) );
		else if( i == nInt )	sum += amp * ( MEAN_ABS + part * ( std::fabs( noise( q * f ) ) - MEAN_ABS ) );
		else					sum += amp * MEAN_ABS;
		norm += amp;
		amp *= 0.5; f *= 2.0;
	}
	return norm > 0 ? sum / norm : 0;
}

double procedural_texture::valueFiltered( const gmVector3& objPt, const gmVector3& ox, const gmVector3& oy ) const {
	const gmVector3 dx = ox * _scale, dy = oy * _scale;		// in pattern units
	const double len = std::sqrt( std::max( dx.lengthSquared(), dy.lengthSquared() ) );
	if( !( len > 0 ) || !std::isfinite( len ) ) return value( objPt );
	// pbrt-v3: octave i (period 2^-i) is kept while 2^-i > 2 len
	const double nOct = std::max( 0.0, std::min( (double)_octaves, -1.0 - std::log2( len ) ) );
	gmVector3 q = objPt * _scale + _offset;
	switch( _kind ){
		case NOISE:
			return clamp01( 0.5 + 0.75 * fbmF( q, nOct ) );
		case TURBULENCE:
			return clamp01( 1.6 * turbF( q, nOct ) );
		case MARBLE: {
			int a = _axis < 0 ? 0 : _axis;
			double k = _turbulence < 0 ? 4.0 : _turbulence;
			const double v = std::fabs( std::sin( M_PI * q[a] + k * turbF( q, nOct ) ) );
			const double fade = smoothstep( 0.25, 0.5, len );		// |sin(pi x)|: period 1
			return v + fade * ( 2.0 / M_PI - v );
		}
		case WOOD: {
			int a = _axis < 0 ? 1 : _axis;
			int b = ( a + 1 ) % 3, c = ( a + 2 ) % 3;
			double k = _turbulence < 0 ? 0.6 : _turbulence;
			gmVector3 g = q;
			g[a] *= 0.15;
			double r = std::sqrt( q[b] * q[b] + q[c] * q[c] ) + k * fbmF( g, nOct );
			double w = r * _rings;
			const double v = w - std::floor( w );
			const double fade = smoothstep( 0.25, 0.5, len * _rings );	// rings: period 1 / rings
			return v + fade * ( 0.5 - v );
		}
		case CHECKER: {
			// per axis, the share of the box [q - d, q + d] in odd cells (d the
			//  footprint's half-width on that axis); odd parity of the three
			double e = 1.0;		// E[(-1)^parity] = product of (1 - 2 share)
			for( int i = 0; i < 3; i++ ){
				const double x = q[i] + 1e-6;
				const double d = std::max( std::fabs( dx[i] ), std::fabs( dy[i] ) );
				double odd;
				if( d >= 1.0 )		odd = 0.5;
				else if( d > 0 )	odd = ( bumpInt( x + d ) - bumpInt( x - d ) ) / ( 2 * d );
				else				odd = ( (long)std::floor( x ) & 1 ) ? 1.0 : 0.0;
				e *= 1.0 - 2.0 * odd;
			}
			return clamp01( 0.5 * ( 1.0 - e ) );
		}
	}
	return 0;
}

gmVector3 procedural_texture::colorFiltered( const gmVector3& objPt, const gmVector3& ox, const gmVector3& oy ) const {
	return rampColor( valueFiltered( objPt, ox, oy ) );
}

// relief (displace.h): the longest triangle edge, in world units: displace_edge, else
//  a quarter of the pattern's finest period (the finest octave's lattice step;
//  wood's rings; a checker cell, whose walls are steps, over 2)
double procedural_texture::reliefEdge( void ) const {
	if( _dispEdge > 0 ) return _dispEdge;
	const double octave = 1.0 / ( _scale * double( 1 << ( _octaves - 1 ) ) );
	double period = octave;
	switch( _kind ){
		case NOISE: case TURBULENCE:	break;
		case MARBLE:	period = std::min( 1.0 / _scale, octave );  break;
		case WOOD:		period = std::min( 1.0 / ( _scale * std::max( _rings, 1e-6 ) ), octave );  break;
		case CHECKER:	period = 0.5 / _scale;  break;
	}
	return std::fabs( period ) / 4.0;
}

double procedural_texture::value( const gmVector3& objPt ) const {
	gmVector3 q = objPt * _scale + _offset;
	switch( _kind ){
		case NOISE:			// Perlin noise is about -0.7..0.7: stretch to 0..1
			return clamp01( 0.5 + 0.75 * fbm( q ) );
		case TURBULENCE:	// |noise| sums average about 0.25
			return clamp01( 1.6 * turb( q ) );
		case MARBLE: {		// Perlin's marble: |sin| of a turbulent ramp; veins at 0
			int a = _axis < 0 ? 0 : _axis;
			double k = _turbulence < 0 ? 4.0 : _turbulence;
			return std::fabs( std::sin( M_PI * q[a] + k * turb( q ) ) );
		}
		case WOOD: {		// rings around the axis, wobbled by grain-stretched noise
			int a = _axis < 0 ? 1 : _axis;
			int b = ( a + 1 ) % 3, c = ( a + 2 ) % 3;
			double k = _turbulence < 0 ? 0.6 : _turbulence;
			gmVector3 g = q;
			g[a] *= 0.15;		// noise stretched along the grain
			double r = std::sqrt( q[b] * q[b] + q[c] * q[c] ) + k * fbm( g );
			double w = r * _rings;
			return w - std::floor( w );
		}
		case CHECKER: {		// tiny offset: no flicker on cell walls through 0
			long s = (long)std::floor( q[0] + 1e-6 ) + (long)std::floor( q[1] + 1e-6 )
			       + (long)std::floor( q[2] + 1e-6 );
			return ( s & 1 ) ? 1.0 : 0.0;
		}
	}
	return 0;
}

gmVector3 procedural_texture::color( const gmVector3& objPt ) const {
	return rampColor( value( objPt ) );
}

gmVector3 procedural_texture::rampColor( double t ) const {
	if( t <= _ramp.front().t ) return _ramp.front().c;
	for( size_t i = 1; i < _ramp.size(); i++ ){
		if( t <= _ramp[i].t ){
			const Stop& s0 = _ramp[i-1];
			const Stop& s1 = _ramp[i];
			double span = s1.t - s0.t;
			double u = span > 0 ? ( t - s0.t ) / span : 1.0;
			return s0.c * ( 1.0 - u ) + s1.c * u;
		}
	}
	return _ramp.back().c;
}

bool procedural_texture::read( std::istream& ins ){
	std::string cmd, kind;
	int startLine = sceneInputLine();
	std::string pending;		// a word read as the kind/axis that was not one
	ins >> kind;
	if( kind == "noise" ) _kind = NOISE;
	else if( kind == "turbulence" ) _kind = TURBULENCE;
	else if( kind == "marble" ) _kind = MARBLE;
	else if( kind == "wood" ) _kind = WOOD;
	else if( kind == "checker" ) _kind = CHECKER;
	else{
		std::cerr << "warning: scene line " << startLine << ": begin_texture: unknown kind '"
			<< kind << "' (noise, turbulence, marble, wood, checker); using noise" << std::endl;
		_kind = NOISE;
		pending = kind;		// maybe 'scale' or 'end_texture': read it as a command
	}

	// a bad number keeps the old value (operator>> would store 0)
	auto num = [&]( auto& field ){
		auto v = field;
		if( ins >> v ) field = v;
	};

	bool haveA = false, haveB = false;
	gmVector3 colA, colB;
	std::vector<Stop> stops;
	unsigned seed = 0;

	while( true ){
		if( !pending.empty() ){ cmd = pending; pending.clear(); }
		else if( !( ins >> cmd ) ){
			std::cerr << "warning: scene line " << sceneInputLine() << ": begin_texture: no "
				<< end_tag() << " before the end of the file" << std::endl;
			break;
		}
		if( cmd == "#" )
			ins.ignore( std::numeric_limits<int>::max(), '\n' );
		else if( cmd == end_tag() )
			break;
		else if( cmd == "scale" ) num( _scale );
		else if( cmd == "octaves" ){
			num( _octaves );
			_octaves = std::max( 1, std::min( _octaves, 12 ) );
		}
		else if( cmd == "turbulence" ) num( _turbulence );
		else if( cmd == "rings" ) num( _rings );
		else if( cmd == "axis" ){
			std::string ax;
			ins >> ax;
			if( ax == "x" ) _axis = 0;
			else if( ax == "y" ) _axis = 1;
			else if( ax == "z" ) _axis = 2;
			else{
				std::cerr << "warning: scene line " << sceneInputLine()
					<< ": begin_texture: axis must be x, y or z, not '" << ax << "'" << std::endl;
				pending = ax;	// maybe the next command, or end_texture
			}
		}
		else if( cmd == "seed" ) num( seed );
		else if( cmd == "offset" ) ins >> _offset;
		else if( cmd == "color_a" ){ ins >> colA; colA.clamp( 0.0, 1.0 ); haveA = true; }
		else if( cmd == "color_b" ){ ins >> colB; colB.clamp( 0.0, 1.0 ); haveB = true; }
		else if( cmd == "ramp" ){
			Stop s;
			ins >> s.t >> s.c;
			s.c.clamp( 0.0, 1.0 );
			s.t = clamp01( s.t );
			if( ins ) stops.push_back( s );
		}
		else if( cmd == "bump" ) num( _bump );
		else if( cmd == "displace_scale" ) num( _dispScale );
		else if( cmd == "displace_edge" ){ num( _dispEdge );  if( !( _dispEdge > 0 ) ) _dispEdge = 0; }
		else if( cmd == "end_material" ){
			// missing end_texture: don't swallow the rest of the scene
			std::cerr << "warning: scene line " << sceneInputLine()
				<< ": begin_texture: end_material before " << end_tag() << std::endl;
			_endedMaterial = true;		// material::read ends its block too
			break;
		}
		else
			std::cerr << "warning: scene line " << sceneInputLine()
				<< ": begin_texture: unknown token '" << cmd << "' ignored" << std::endl;
		if( !ins ){
			std::cerr << "warning: scene line " << sceneInputLine()
				<< ": begin_texture: bad value after '" << cmd << "'" << std::endl;
			ins.clear();
		}
	}

	if( !( _scale > 0.0 ) ){
		std::cerr << "warning: scene line " << startLine
			<< ": begin_texture: scale must be > 0; using 1" << std::endl;
		_scale = 1.0;
	}
	// a seed moves the pattern far away: a different-looking stretch of noise
	if( seed )
		_offset += gmVector3( 37.13 * seed, -91.71 * seed, 53.29 * seed );

	// the ramp: given stops, else color_a..color_b, else the kind's default
	if( !stops.empty() ){
		std::stable_sort( stops.begin(), stops.end(),
			[]( const Stop& a, const Stop& b ){ return a.t < b.t; } );
		_ramp = stops;
	}
	else if( haveA || haveB ){
		_ramp = { { 0.0, haveA ? colA : gmVector3( 0, 0, 0 ) },
		          { 1.0, haveB ? colB : gmVector3( 1, 1, 1 ) } };
	}
	else if( _kind == MARBLE )		// dark veins at 0, white stone after
		_ramp = { { 0.0, gmVector3( .30, .29, .29 ) }, { 0.12, gmVector3( .62, .61, .60 ) },
		          { 0.35, gmVector3( .88, .87, .85 ) }, { 1.0, gmVector3( .95, .94, .92 ) } };
	else if( _kind == WOOD )		// pale earlywood to a dark ring edge
		_ramp = { { 0.0, gmVector3( .76, .56, .33 ) }, { 0.65, gmVector3( .66, .45, .24 ) },
		          { 1.0, gmVector3( .40, .24, .11 ) } };
	else
		_ramp = { { 0.0, gmVector3( 0, 0, 0 ) }, { 1.0, gmVector3( 1, 1, 1 ) } };
	return true;
}

const int* perlinPermutation( void ){ return P.p; }

double perlinFbm( const gmVector3& q, int octaves ){
	double sum = 0, amp = 1, norm = 0, f = 1;
	for( int i = 0; i < octaves; i++ ){
		sum += amp * noise( q * f );
		norm += amp;
		amp *= 0.5; f *= 2.0;
	}
	return norm > 0 ? sum / norm : 0;
}
