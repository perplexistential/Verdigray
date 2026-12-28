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
#include "spectral.h"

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
		else if( cmd == "teardrop" ){
			ins >> centre >> radius >> height;
			radius = std::max( 0.0, radius );  height = std::max( 0.0, height );
			shape = TEARDROP;
			seenBounds = true;
		}
		else if( cmd == "sway" )			ins >> swayX >> swayZ;
		else if( cmd == "shell" ){ ins >> shell;  shell = std::max( 0.0, std::min( 1.0, shell ) ); }
		else if( cmd == "inner_cone" ){
			ins >> coneR >> coneH >> coneDim;
			coneDim = std::max( 0.0, std::min( 1.0, coneDim ) );
		}
		else if( cmd == "rim" )				ins >> rim;
		else if( cmd == "glow" ){
			double t;  gmVector3 k;
			ins >> t >> k;
			glowStops.push_back( std::make_pair( t, k ) );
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
		else if( cmd == "temperature_law" ){
			std::string law;
			ins >> law;
			if( law == "planck" )		planck = true;
			else if( law == "heat" )	planck = false;
			else if( !ins.fail() )		warnVolume( "temperature_law '" + law + "': planck or heat; ignored" );
		}
		else if( cmd == "light_proxy" )		lightProxy = true;
		else if( cmd == "spectrum" ){
			std::string name, err;
			double K = 0.0;
			ins >> name;
			if( name == "blackbody" ) ins >> K;
			if( name == "temperature" ) ownSpectrum = true;
			else if( !ins.fail() ){
				spd = spectral::lamp( name, K, err );
				if( !spd ) warnVolume( err + ", or temperature; ignored" );
			}
		}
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
	if( shape == TEARDROP ){		// after the loop: sway may follow teardrop
		const double rx = radius + fabs( swayX ), rz = radius + fabs( swayZ );
		lo = centre - gmVector3( rx, 0, rz );
		hi = centre + gmVector3( rx, height, rz );
	}
	for( int k = 0; k < 3; k++ )
		if( !( hi[k] > lo[k] ) ){ warnVolume( "empty bounds; ignored" );  return false; }
	if( density <= 0.0 ){ warnVolume( "density 0; ignored" );  return false; }
	if( tBase > 0.0 ){
		// fire: `emission` scales the blackbody glow, 1 1 1 unless given
		if( !haveEmission ){ emission = gmVector3( 1, 1, 1 );  emits = true; }
		if( tBase < 1000.0 ) warnVolume( "temperature: a base under 1000 K hardly glows" );
	}
	else if( lightProxy && !emits && !spd )
		warnVolume( "light_proxy without temperature or emission does nothing" );
	planck |= ownSpectrum;
	if( planck && tBase <= 0.0 ){ warnVolume( "temperature_law and spectrum temperature need `temperature BASE TOP`; ignored" );  planck = ownSpectrum = false; }
	if( tBase > 0.0 && spd ){ warnVolume( "with temperature a lamp's spectrum is ignored (`spectrum temperature`: the fire's own)" );  spd.reset(); }
	if( spd && !haveEmission ){ emission = gmVector3( 1, 1, 1 );  emits = true; }
	if( planck ){
		planckScale = 1.0;
		const gmVector3 c = spectral::rgbOf( curve() );
		const double most = std::max( c[0], std::max( c[1], c[2] ) );
		planckScale = most > 0.0 ? 1.0 / most : 0.0;
	}
	if( spd ) spdRGB = spectral::rgbOf( *spd );
	if( tBase > 0.0 && !glowStops.empty() )
		warnVolume( "glow and rim are ignored with temperature (it sets the colour)" );
	if( shape != TEARDROP && ( !glowStops.empty() || shell > 0.0 || coneDim > 0.0 ) )
		warnVolume( "glow, rim, shell and inner_cone only work on a teardrop; ignored" );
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

// a teardrop's half-width (0..1) at the height h (0..1): an elliptic bottom, then
//  a long taper to a point
static inline double dropWidth( double h ){
	const double widest = 0.26;
	if( h <= 0.0 || h >= 1.0 ) return 0.0;
	if( h < widest ){
		const double s = 1.0 - h / widest;
		return sqrt( 1.0 - s * s );
	}
	const double s = ( h - widest ) / ( 1.0 - widest );
	return pow( 1.0 - s * s, 1.15 );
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
	if( shape == TEARDROP ){
		h = std::max( 0.0, std::min( 1.0, ( p[1] - centre[1] ) / height ) );
		const double w = radius * dropWidth( ( p[1] - centre[1] ) / height );
		const double dx = p[0] - centre[0] - swayX * h * h, dz = p[2] - centre[2] - swayZ * h * h;
		const double r = sqrt( dx * dx + dz * dz );
		if( r >= w ) return 0.0;
		const double q = r / w;
		if( edge > 0.0 ) e = smooth01( ( 1.0 - q ) / edge );
		if( shell > 0.0 ){
			const double d = ( q - ( 1.0 - shell ) ) / ( 0.7 * shell );
			e *= exp( -d * d );
		}
		if( coneDim > 0.0 && coneH > 0.0 ){
			const double wi = radius * coneR * dropWidth( h / coneH );
			if( r < wi ) e *= 1.0 - coneDim * smooth01( ( 1.0 - r / wi ) / 0.5 );
		}
	}
	else if( shape == SPHERE ){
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
	return temperatureOf( h, n, e );
}

double Volume::temperatureOf( double h, double n, double e ) const {
	const double heat = std::max( 0.0, std::min( 1.0, e * ( 1.0 - h ) + tNoise * ( 2.0 * n - 1.0 ) ) );
	return tTop + ( tBase - tTop ) * heat;
}

double Volume::sigmaGlow( const gmVector3& p, gmVector3& Le ) const {
	double h, n, e;
	const double s = field( p, h, n, e );
	if( s > 0.0 ) Le = emissionAt( p, tBase > 0.0 ? temperatureOf( h, n, e ) : 0.0 );
	return s;
}

double Volume::sigmaGlow( const gmVector3& p, gmVector3& Le, double& T ) const {
	double h, n, e;
	const double s = field( p, h, n, e );
	T = 0.0;
	if( s > 0.0 ){
		if( tBase > 0.0 ) T = temperatureOf( h, n, e );
		Le = planck ? emission : emissionAt( p, T );
	}
	return s;
}

double Volume::overWhite( double l, double T ) const {
	const double W = spectral::white( l );
	if( !( W > 0.0 ) ) return 0.0;		// (past the curves' ends)
	if( planck ) return T > 0.0 ? planckScale * spectral::planck( l, T ) / W : 0.0;
	return spd ? spd->at( l ) / W : 1.0;
}

gmVector3 Volume::seenRGB( const gmVector3& Le, double T ) const {
	if( planck ) return gmVector3( Le[0] * overWhite( 610.0, T ), Le[1] * overWhite( 545.0, T ), Le[2] * overWhite( 450.0, T ) );
	return spd ? gmVector3( Le[0] * spdRGB[0], Le[1] * spdRGB[1], Le[2] * spdRGB[2] ) : Le;
}

spectral::Curve Volume::curve( void ) const {
	if( spd ) return *spd;
	spectral::Curve c;
	for( int i = 0; i < spectral::N; i++ ) c.v[i] = (float)( planckScale * spectral::planck( spectral::LMIN + i, tBase ) );
	return c;
}

// 32 steps through it; for flame sheets no step longer than a sheet is thick:
//  exp(-((n - T) / W)^2) is as wide as a slab of sqrt(pi) W, and the noise n changes by
//  about 1 over 1 / (scale x stretch)
double Volume::glowStep( double length ) const {
	double step = length / 32.0;
	if( noise && sheetW > 0.0 )
		step = std::min( step, 1.77 * sheetW / ( noiseScale * std::max( 1e-6, std::max( stretch[0], std::max( stretch[1], stretch[2] ) ) ) ) );
	return step;
}

gmVector3 Volume::emissionAt( const gmVector3& p, double known ) const {
	if( tBase <= 0.0 ){
		if( shape != TEARDROP )
			return emission;
		const double h = std::max( 0.0, std::min( 1.0, ( p[1] - centre[1] ) / height ) );
		gmVector3 k( 1, 1, 1 );
		if( !glowStops.empty() ){
			size_t i = 0;
			while( i < glowStops.size() && glowStops[i].first <= h ) i++;
			if( i == 0 )						k = glowStops.front().second;
			else if( i == glowStops.size() )	k = glowStops.back().second;
			else{
				const double a = ( h - glowStops[i-1].first ) / ( glowStops[i].first - glowStops[i-1].first );
				k = glowStops[i-1].second * ( 1.0 - a ) + glowStops[i].second * a;
			}
		}
		// the outline: how near p is to it, 0 on the axis, 1 at the edge
		const double w = radius * dropWidth( h );
		const double dx = p[0] - centre[0] - swayX * h * h, dz = p[2] - centre[2] - swayZ * h * h;
		const double q = w > 0.0 ? smooth01( sqrt( dx * dx + dz * dz ) / w ) : 1.0;
		const gmVector3 tint = gmVector3( 1, 1, 1 ) * ( 1.0 - q ) + rim * q;
		return gmVector3( emission[0] * k[0] * tint[0], emission[1] * k[1] * tint[1], emission[2] * k[2] * tint[2] );
	}
	const double T = known > 0.0 ? known : temperature( p );
	double bright;
	if( planck ) bright = spectrum::blackbodyRelative( T, tBase );
	else{
		const double glow = smooth01( ( T - 700.0 ) / 300.0 );		// Draper's point, about 800 K
		if( glow <= 0.0 )
			return gmVector3();
		const double r = T / tBase;
		bright = r * r * r * r * glow;
	}
	const gmVector3 c = spectrum::blackbodyRGB( T ) * bright;
	return gmVector3( emission[0] * c[0], emission[1] * c[1], emission[2] * c[2] );
}
