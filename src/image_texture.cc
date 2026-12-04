// *************************************************************************
//    file: image_texture.cc
// purpose: image textures for UV mapping; see image_texture.h
// *************************************************************************

#include "image_texture.h"
#include <cmath>
#include <iostream>
#include <map>
#include <mutex>
#include "stb_image.h"		// the implementation is compiled in env.cc

std::shared_ptr<image_texture> image_texture::load( const std::string& path ){
	static std::map<std::string, std::shared_ptr<image_texture>> cache;
	static std::mutex lock;
	std::lock_guard<std::mutex> g( lock );
	auto it = cache.find( path );
	if( it != cache.end() )
		return it->second;

	int w = 0, h = 0, comp = 0;
	// 16 bits per channel when the file has them (displacement maps do), else 8 widened
	stbi_us* px = stbi_load_16( path.c_str(), &w, &h, &comp, 3 );
	if( !px ){
		std::cerr << "image texture '" << path << "': " << stbi_failure_reason()
				  << "; not used" << std::endl;
		return nullptr;
	}
	auto t = std::make_shared<image_texture>();
	t->w = w;
	t->h = h;
	t->file = path;
	t->rgb.resize( (size_t)w * h * 3 );
	for( size_t i = 0; i < t->rgb.size(); i++ )
		t->rgb[i] = px[i] / 65535.0f;
	stbi_image_free( px );
	std::cerr << "image texture '" << path << "': " << w << " x " << h << ", "
			  << comp << " channel(s) in the file" << std::endl;
	cache[path] = t;
	return t;
}

gmVector3 image_texture::texel( int x, int y ) const {
	x %= w; if( x < 0 ) x += w;
	y %= h; if( y < 0 ) y += h;
	const float* p = &rgb[( (size_t)y * w + x ) * 3];
	return gmVector3( p[0], p[1], p[2] );
}

gmVector3 image_texture::sample( double u, double v ) const {
	// texel centres at (i + 0.5) / w; v flipped (row 0 is the top of the image)
	double x = u * w - 0.5, y = ( 1.0 - v ) * h - 0.5;
	if( !std::isfinite( x ) || !std::isfinite( y ) )
		return texel( 0, 0 );
	double fx = std::floor( x ), fy = std::floor( y );
	double tx = x - fx, ty = y - fy;
	// wrap the integer part first so huge UVs keep their precision
	long long ix = (long long)fx % w, iy = (long long)fy % h;
	int x0 = (int)ix, y0 = (int)iy;
	gmVector3 a = texel( x0, y0 ), b = texel( x0 + 1, y0 ),
			  c = texel( x0, y0 + 1 ), d = texel( x0 + 1, y0 + 1 );
	return ( a * ( 1 - tx ) + b * tx ) * ( 1 - ty ) + ( c * ( 1 - tx ) + d * tx ) * ty;
}
