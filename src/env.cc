// *****************************************************************************
//    file: env.cc
// purpose: the HDR environment map: loading, lookup and importance sampling.
//          See env.h for the tokens, the mapping and the sources (pbrt-v4 12.5.3).
// *****************************************************************************

#include "env.h"
#include "file_stamp.h"
#include <algorithm>
#include <cmath>
#include <iostream>

// stb_image (Sean Barrett, public domain / MIT; third_party/stb): the Radiance
//  .hdr reader, and PNG and JPEG for the image textures (image_texture.cc).
//  Its own warnings are not ours.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_HDR
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_FAILURE_USERMSG
#include "stb_image.h"
#pragma GCC diagnostic pop

using std::cerr;
using std::endl;

static inline double luminance( double r, double g, double b ){
	return 0.2126 * r + 0.7152 * g + 0.0722 * b;		// Rec. 709 / sRGB primaries
}

// one row of a piecewise-constant distribution: cdf has n + 1 entries, from 0 to 1.
//  Returns the continuous sample in [0, 1) and the cell it fell in (pbrt-v4
//  PiecewiseConstant1D::Sample)
static double sampleCdf( const double* cdf, int n, double u, int& cell ){
	int o = (int)( std::upper_bound( cdf, cdf + n + 1, u ) - cdf ) - 1;
	o = std::max( 0, std::min( o, n - 1 ) );
	double du = u - cdf[o], span = cdf[o + 1] - cdf[o];
	if( span > 0.0 ) du /= span;
	du = std::max( 0.0, std::min( du, 1.0 - 1e-9 ) );
	cell = o;
	return ( o + du ) / n;
}

void EnvMap::look( const std::string& path ){
	int w = 0, h = 0, n = 0;
	if( !stbi_info( path.c_str(), &w, &h, &n ) )
		filestamp::miss( path, std::string( "environment: " ) + stbi_failure_reason() + " (a Radiance .hdr is needed; `make fetch-hdri` downloads two)" );
}

bool EnvMap::load( const std::string& path ){
	int n = 0;
	float* data = stbi_loadf( path.c_str(), &w, &h, &n, 3 );
	if( !data ){
		filestamp::miss( path, std::string( "environment: " ) + stbi_failure_reason() + " (a Radiance .hdr is needed; `make fetch-hdri` downloads two)" );
		w = h = 0;
		return false;
	}
	rgb.assign( data, data + (size_t)w * h * 3 );
	stbi_image_free( data );
	for( float& c : rgb )
		if( !( c > 0.0f ) || std::isinf( c ) ) c = 0.0f;	// NaN, negative, inf
	if( w != 2 * h )
		cerr << "environment: '" << path << "' is " << w << " x " << h
			<< ", not 2:1; read as equirectangular anyway" << endl;

	// the sampling weight: luminance (+ a quarter of the brightest of the 8
	//  neighbours, for the bilinear lookup) x sin(theta) of the row
	std::vector<double> lum( (size_t)w * h );
	for( size_t i = 0; i < lum.size(); i++ )
		lum[i] = luminance( rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2] );
	func.assign( (size_t)w * h, 0.0 );
	for( int y = 0; y < h; y++ ){
		const double sinT = sin( M_PI * ( y + 0.5 ) / h );
		for( int x = 0; x < w; x++ ){
			double nb = 0.0;
			for( int dy = -1; dy <= 1; dy++ ){
				int yy = y + dy;
				if( yy < 0 || yy >= h ) continue;
				for( int dx = -1; dx <= 1; dx++ ){
					int xx = ( x + dx + w ) % w;
					nb = std::max( nb, lum[(size_t)yy * w + xx] );
				}
			}
			func[(size_t)y * w + x] = ( lum[(size_t)y * w + x] + 0.25 * nb ) * sinT;
		}
	}
	condCdf.assign( (size_t)h * ( w + 1 ), 0.0 );
	rowInt.assign( h, 0.0 );
	for( int y = 0; y < h; y++ ){
		double* cdf = &condCdf[(size_t)y * ( w + 1 )];
		for( int x = 0; x < w; x++ )
			cdf[x + 1] = cdf[x] + func[(size_t)y * w + x] / w;
		rowInt[y] = cdf[w];
		for( int x = 1; x <= w; x++ )
			cdf[x] = rowInt[y] > 0.0 ? cdf[x] / rowInt[y] : (double)x / w;
	}
	margCdf.assign( h + 1, 0.0 );
	for( int y = 0; y < h; y++ )
		margCdf[y + 1] = margCdf[y] + rowInt[y] / h;
	funcInt = margCdf[h];
	if( !( funcInt > 0.0 ) ){
		cerr << "environment: '" << path << "' is black; no environment" << endl;
		w = h = 0;
		return false;
	}
	for( int y = 1; y <= h; y++ )
		margCdf[y] /= funcInt;

	double maxL = 0.0, sumL = 0.0;
	for( double l : lum ){ maxL = std::max( maxL, l );  sumL += l; }
	cerr << "environment: '" << path << "', " << w << " x " << h << ", mean luminance "
		<< sumL / lum.size() << ", brightest texel " << maxL << endl;
	return true;
}

void EnvMap::setRotation( double degrees ){
	cosR = cos( degrees * M_PI / 180.0 );
	sinR = sin( degrees * M_PI / 180.0 );
}

gmVector3 EnvMap::texel( int x, int y ) const {
	const float* c = &rgb[3 * ( (size_t)y * w + x )];
	return gmVector3( c[0], c[1], c[2] );
}

// the map turned by the rotation about +y: a world direction is turned back by it
void EnvMap::toUV( const gmVector3& dir, double& u, double& v ) const {
	const double x = cosR * dir[0] - sinR * dir[2];
	const double z = sinR * dir[0] + cosR * dir[2];
	u = 0.5 + atan2( z, x ) / ( 2.0 * M_PI );
	v = acos( std::max( -1.0, std::min( 1.0, dir[1] ) ) ) / M_PI;
}

gmVector3 EnvMap::Le( const gmVector3& dir ) const {
	if( w == 0 ) return gmVector3();
	double u, v;
	toUV( dir, u, v );
	const double fx = u * w - 0.5, fy = v * h - 0.5;
	const int x0 = (int)floor( fx ), y0 = (int)floor( fy );
	const double tx = fx - x0, ty = fy - y0;
	const int xa = ( ( x0 % w ) + w ) % w, xb = ( xa + 1 ) % w;
	const int ya = std::max( 0, std::min( y0, h - 1 ) ), yb = std::max( 0, std::min( y0 + 1, h - 1 ) );
	gmVector3 c = ( texel( xa, ya ) * ( 1.0 - tx ) + texel( xb, ya ) * tx ) * ( 1.0 - ty )
		+ ( texel( xa, yb ) * ( 1.0 - tx ) + texel( xb, yb ) * tx ) * ty;
	return c * intensity;
}

double EnvMap::texelPdfUV( double u, double v ) const {
	const int x = std::max( 0, std::min( (int)( u * w ), w - 1 ) );
	const int y = std::max( 0, std::min( (int)( v * h ), h - 1 ) );
	return func[(size_t)y * w + x] / funcInt;
}

gmVector3 EnvMap::sample( double u0, double u1, gmVector3& wi, double& pdf ) const {
	pdf = 0.0;
	if( w == 0 ) return gmVector3();
	int row, col;
	const double v = sampleCdf( margCdf.data(), h, u1, row );
	const double u = sampleCdf( &condCdf[(size_t)row * ( w + 1 )], w, u0, col );
	const double theta = v * M_PI, phi = ( u - 0.5 ) * 2.0 * M_PI;
	const double sinT = sin( theta );
	if( sinT <= 0.0 ) return gmVector3();
	pdf = ( func[(size_t)row * w + col] / funcInt ) / ( 2.0 * M_PI * M_PI * sinT );
	if( !( pdf > 0.0 ) ){ pdf = 0.0;  return gmVector3(); }
	// the map's frame -> world: turn by the rotation
	const double x = sinT * cos( phi ), z = sinT * sin( phi );
	wi = gmVector3( cosR * x + sinR * z, cos( theta ), -sinR * x + cosR * z );
	return Le( wi );
}

double EnvMap::top( void ) const {
	return rgb.empty() ? 0.0 : (double)*std::max_element( rgb.begin(), rgb.end() ) * intensity;
}

double EnvMap::pdf( const gmVector3& dir ) const {
	if( w == 0 ) return 0.0;
	const double sinT = sqrt( std::max( 0.0, 1.0 - dir[1] * dir[1] ) );
	if( sinT <= 0.0 ) return 0.0;
	double u, v;
	toUV( dir, u, v );
	return texelPdfUV( u, v ) / ( 2.0 * M_PI * M_PI * sinT );
}

int EnvMap::brightSpots( double least, double wide, std::vector<lampthin::Light>& out ) const {
	const double PART = 1.0 / 50.0;
	auto top = [&]( int x, int y ){ const gmVector3 c = texel( x, y );  return std::max( c[0], std::max( c[1], c[2] ) ) * intensity; };
	auto toDir = [&]( double x, double y ){		// of map place (x, y), texels: the way back of toUV
		const double theta = y / h * M_PI, phi = ( x / w - 0.5 ) * 2.0 * M_PI, a = sin( theta ) * cos( phi ), b = sin( theta ) * sin( phi );
		return gmVector3( cosR * a + sinR * b, cos( theta ), -sinR * a + cosR * b );
	};
	std::vector<std::pair<double, int>> peaks;
	for( int y = 0; y < h; y++ ) for( int x = 0; x < w; x++ ) if( top( x, y ) > least ) peaks.push_back( { -top( x, y ), y * w + x } );
	std::sort( peaks.begin(), peaks.end() );
	std::vector<char> had( peaks.empty() ? 0 : (size_t)w * h, 0 );
	std::vector<int> spot;
	int tooWide = 0;
	for( const std::pair<double, int>& p : peaks ){
		if( had[p.second] ) continue;
		const double over = std::max( least, -p.first * PART );
		spot.assign( 1, p.second );
		had[p.second] = 1;
		gmVector3 sum;
		for( size_t i = 0; i < spot.size(); i++ ){
			const int x = spot[i] % w, y = spot[i] / w;
			sum += toDir( x + 0.5, y + 0.5 ) * ( top( x, y ) * sin( ( y + 0.5 ) / h * M_PI ) );
			for( int dy = -1; dy <= 1; dy++ ) for( int dx = -1; dx <= 1; dx++ ){
				const int a = ( x + dx + w ) % w, b = y + dy;
				if( b < 0 || b >= h || had[(size_t)b * w + a] || !( top( a, b ) > over ) ) continue;
				had[(size_t)b * w + a] = 1;
				spot.push_back( b * w + a );
			}
		}
		if( !( sum.length() > 0.0 ) ) continue;
		sum.normalize();
		double r = 0.0;		// to the far corners of its texels (a lookup is bilinear: half a texel more at the edge is dim)
		for( int i : spot ) for( int q = 0; q < 4; q++ )
			r = std::max( r, acos( std::max( -1.0, std::min( 1.0, dot( sum, toDir( i % w + ( q & 1 ), i / w + ( q >> 1 ) ) ) ) ) ) );
		if( r > wide ) tooWide++;
		else out.push_back( { true, sum, r, -p.first } );
	}
	return tooWide;
}
