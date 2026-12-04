// *************************************************************************
//    file: volume.cc
// purpose: begin_volume parsing and the density field; see volume.h
// *************************************************************************
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include "volume.h"
#include "procedural_texture.h"
#include "input_line.h"
#include "spectrum.h"

using std::cerr;
using std::endl;

static void warnVolume( const std::string& what ){
	cerr << "warning: scene line " << sceneInputLine() << ": begin_volume: " << what << endl;
}

bool Volume::read( std::istream& ins ){
	std::string cmd;
	bool seenBounds = false, seenEnd = false;
	while( ins >> cmd ){
		if( cmd == "#" ){
			ins.ignore( std::numeric_limits<int>::max(), '\n' );
			continue;
		}
		if( cmd == end_tag() ){ seenEnd = true;  break; }
		if( cmd == "box" ){
			gmVector3 a, b;
			ins >> a >> b;
			for( int k = 0; k < 3; k++ ){ lo[k] = std::min( a[k], b[k] );  hi[k] = std::max( a[k], b[k] ); }
			shape = BOX;
			seenBounds = true;
		}
		else if( cmd == "sphere" ){
			ins >> centre >> radius;
			radius = std::max( 0.0, radius );
			lo = centre - gmVector3( radius, radius, radius );
			hi = centre + gmVector3( radius, radius, radius );
			shape = SPHERE;
			seenBounds = true;
		}
		else if( cmd == "density" ){ ins >> density;  density = std::max( 0.0, density ); }
		else if( cmd == "albedo" ){
			ins >> albedo;
			for( int k = 0; k < 3; k++ ) albedo[k] = std::max( 0.0, std::min( 1.0, albedo[k] ) );
		}
		else if( cmd == "g" ){ ins >> g;  g = std::max( -0.99, std::min( 0.99, g ) ); }
		else if( cmd == "emission" ){
			ins >> emission;
			emits = emission[0] > 0.0 || emission[1] > 0.0 || emission[2] > 0.0;
			haveEmission = true;
		}
		else if( cmd == "temperature" ){
			ins >> tBase >> tTop;
			tBase = std::max( 0.0, tBase );  tTop = std::max( 0.0, tTop );
		}
		else if( cmd == "temperature_noise" ){ ins >> tNoise;  tNoise = std::max( 0.0, tNoise ); }
		else if( cmd == "light_proxy" )		lightProxy = true;
		else if( cmd == "density_noise" ){
			ins >> noiseScale >> octaves >> turbulence;
			noiseScale = std::max( 1e-6, noiseScale );
			octaves = std::max( 1, std::min( 10, octaves ) );
			turbulence = std::max( 0.0, turbulence );
			noise = true;
		}
		else if( cmd == "density_threshold" ){ ins >> threshold;  threshold = std::max( 0.0, std::min( 0.99, threshold ) ); }
		else if( cmd == "offset" )			ins >> offset;
		else if( cmd == "noise_stretch" ){
			ins >> stretch;
			for( int k = 0; k < 3; k++ ) stretch[k] = std::max( 0.0, stretch[k] );
		}
		else if( cmd == "flame_sheet" ){
			ins >> sheetT >> sheetW >> sheetFill;
			sheetW = std::max( 0.0, sheetW );  sheetFill = std::max( 0.0, std::min( 1.0, sheetFill ) );
		}
		else if( cmd == "taper_top" ){ ins >> taperTop;  taperTop = std::max( 0.0, std::min( 0.95, taperTop ) ); }
		else if( cmd == "edge_falloff" ){ ins >> edge;  edge = std::max( 0.0, std::min( 1.0, edge ) ); }
		else if( cmd == "height_falloff" ){ ins >> heightFalloff;  heightFalloff = std::max( 0.0, heightFalloff ); }
		else if( cmd == "taper" ){ ins >> taper;  taper = std::max( 0.0, std::min( 0.95, taper ) ); }
		else
			warnVolume( "unknown token '" + cmd + "' ignored" );
		if( ins.fail() && !ins.eof() ){
			warnVolume( "bad number after '" + cmd + "'; rest of the volume block skipped" );
			ins.clear();
			std::string skip;
			while( ins >> skip && skip != end_tag() ) {}
			return false;
		}
	}
	if( !seenEnd ){ warnVolume( "no end_volume before the end of the file; ignored" );  return false; }
	if( !seenBounds ){ warnVolume( "no 'box' or 'sphere' bounds; ignored" );  return false; }
	for( int k = 0; k < 3; k++ )
		if( !( hi[k] > lo[k] ) ){ warnVolume( "empty bounds; ignored" );  return false; }
	if( density <= 0.0 ){ warnVolume( "density 0; ignored" );  return false; }
	if( tBase > 0.0 ){
		// fire: `emission` scales the blackbody glow, 1 1 1 unless given
		if( !haveEmission ){ emission = gmVector3( 1, 1, 1 );  emits = true; }
		if( tBase < 1000.0 ) warnVolume( "temperature: a base under 1000 K hardly glows" );
	}
	else if( lightProxy )
		warnVolume( "light_proxy without temperature or emission does nothing" );
	if( density * ( hi - lo ).length() > 1e5 )
		warnVolume( "density x size over 1e5: tracking takes that many steps per ray (slow)" );
	return true;
}

bool Volume::span( const gmVector3& o, const gmVector3& d, double tMax, double& t0, double& t1 ) const {
	t0 = 0.0;  t1 = tMax;
	if( shape == SPHERE ){
		const gmVector3 oc = o - centre;
		const double b = dot( oc, d ), c = dot( oc, oc ) - radius * radius;
		const double disc = b * b - c;
		if( disc <= 0.0 ) return false;
		const double s = sqrt( disc );
		t0 = std::max( t0, -b - s );
		t1 = std::min( t1, -b + s );
		return t0 < t1;
	}
	for( int k = 0; k < 3; k++ ){
		if( fabs( d[k] ) < 1e-15 ){
			if( o[k] < lo[k] || o[k] > hi[k] ) return false;
			continue;
		}
		const double inv = 1.0 / d[k];
		double a = ( lo[k] - o[k] ) * inv, b = ( hi[k] - o[k] ) * inv;
		if( a > b ) std::swap( a, b );
		t0 = std::max( t0, a );
		t1 = std::min( t1, b );
		if( t0 > t1 ) return false;
	}
	return true;
}

static inline double smooth01( double x ){
	x = x < 0.0 ? 0.0 : x > 1.0 ? 1.0 : x;
	return x * x * ( 3.0 - 2.0 * x );
}

double Volume::sigmaT( const gmVector3& p ) const {
	double h, n, e;
	return field( p, h, n, e );
}

double Volume::field( const gmVector3& p, double& h, double& nRaw, double& edgeOut ) const {
	nRaw = 0.5;  edgeOut = 0.0;
	// height in the bounds, 0 at the bottom, 1 at the top
	h = std::max( 0.0, std::min( 1.0, ( p[1] - lo[1] ) / ( hi[1] - lo[1] ) ) );
	// edge: fades to 0 at the bounds over `edge` of the radius / half-size
	double e = 1.0;
	if( shape == SPHERE ){
		const double r = ( p - centre ).length();
		if( r >= radius ) return 0.0;
		if( edge > 0.0 ) e = smooth01( ( radius - r ) / ( edge * radius ) );
	}
	else{
		// the fade is as wide on every side: edge x the smallest half-size (a tall
		//  plume's base would otherwise fade over a third of its height)
		const double fade = edge * 0.5 * std::min( hi[0] - lo[0], std::min( hi[1] - lo[1], hi[2] - lo[2] ) );
		// the plume: narrower at the bottom (taper), at the top (taper_top)
		const double narrow = ( 1.0 - taper * ( 1.0 - h ) ) * ( 1.0 - taperTop * h );
		for( int k = 0; k < 3; k++ ){
			const double c = 0.5 * ( lo[k] + hi[k] );
			double half = 0.5 * ( hi[k] - lo[k] );
			if( k != 1 ) half *= narrow;
			const double inside = half - fabs( p[k] - c );
			if( inside <= 0.0 ) return 0.0;
			if( fade > 0.0 ) e = std::min( e, smooth01( inside / ( fade * ( k != 1 ? narrow : 1.0 ) ) ) );
		}
	}
	if( e <= 0.0 ) return 0.0;
	edgeOut = e;
	if( heightFalloff > 0.0 ) e *= exp( -heightFalloff * h );
	if( !noise )
		return density * e;
	// Perlin fBm about 0.5, its domain bent by a coarser fBm (turbulence)
	gmVector3 q = p * noiseScale;
	for( int k = 0; k < 3; k++ ) q[k] *= stretch[k];
	q += offset;
	if( turbulence > 0.0 ){
		const gmVector3 w( perlinFbm( q + gmVector3( 17.3, 0, 0 ), 2 ),
		                   perlinFbm( q + gmVector3( 0, 31.7, 0 ), 2 ),
		                   perlinFbm( q + gmVector3( 0, 0, 47.1 ), 2 ) );
		q += w * turbulence;
	}
	double n = 0.5 + 0.75 * perlinFbm( q, octaves );		// mostly 0..1
	nRaw = n = std::max( 0.0, std::min( 1.0, n ) );
	if( sheetW > 0.0 ){
		// flame sheets (volume.h): the gas near the level set n = sheetT, torn by m
		const double m = std::max( 0.0, std::min( 1.0,
			0.5 + 0.75 * perlinFbm( q * 0.5 + gmVector3( 41.7, 5.3, 23.9 ), 2 ) ) );
		nRaw = m;
		const double gate = smooth01( ( e + 0.8 * ( 2.0 * m - 1.0 ) - threshold ) / 0.25 ) * smooth01( 4.0 * e );
		const double d = ( n - sheetT ) / sheetW;
		return density * std::min( 1.0, gate * ( exp( -d * d ) + sheetFill ) );
	}
	n *= e;
	// the threshold eats the thin parts first: the edges break up into wisps
	if( threshold > 0.0 )
		n = std::max( 0.0, n - threshold ) / ( 1.0 - threshold );
	return density * n;
}

double Volume::temperature( const gmVector3& p ) const {
	double h, n, e;
	field( p, h, n, e );
	const double heat = std::max( 0.0, std::min( 1.0, e * ( 1.0 - h ) + tNoise * ( 2.0 * n - 1.0 ) ) );
	return tTop + ( tBase - tTop ) * heat;
}

gmVector3 Volume::emissionAt( const gmVector3& p ) const {
	if( tBase <= 0.0 )
		return emission;
	const double T = temperature( p );
	const double glow = smooth01( ( T - 700.0 ) / 300.0 );		// Draper's point, about 800 K
	if( glow <= 0.0 )
		return gmVector3();
	const double r = T / tBase;
	const gmVector3 c = spectrum::blackbodyRGB( T ) * ( r * r * r * r * glow );
	return gmVector3( emission[0] * c[0], emission[1] * c[1], emission[2] * c[2] );
}
