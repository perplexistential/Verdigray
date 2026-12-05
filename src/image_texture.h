// *************************************************************************
//    file: image_texture.h
// purpose: an image read with stb_image (PNG or JPEG, 8 or 16 bits), looked up
//          by UV with bilinear filtering and wrap-around (the image tiles).
//          Used by `texture_map` (colour), `normal_map` (tangent-space normals)
//          and begin_mesh `displace` (height). See material.h and mesh.h.
//
// Values are the file's, 0..1, not decoded: a colour map is sRGB like a
// material's `color` (path mode decodes it, as it does `color`); a normal or
// height map is used as stored. UV (0,0) is the image's bottom-left corner,
// as in OBJ files (stb's row 0 is the top, so v is flipped on lookup).
// The same file is loaded once and shared by every material that names it.
// *************************************************************************

#ifndef IMAGE_TEXTURE_H
#define IMAGE_TEXTURE_H

#include <memory>
#include <string>
#include <vector>
#include <gmVec3.h>

class image_texture{
	public:
		// NULL (and a message on stderr) if the file can't be read
		static std::shared_ptr<image_texture> load( const std::string& path );

		// bilinear, wrapping in u and v
		gmVector3 sample( double u, double v ) const;
		// the first channel only (height maps)
		double height( double u, double v ) const { return sample( u, v )[0]; }

		int width( void ) const { return w; }
		int heightPx( void ) const { return h; }
		const std::string& path( void ) const { return file; }
		// w * h * 3 floats, row 0 at v = 1 (mray --gpu copies them)
		const float* data( void ) const { return rgb.data(); }

	private:
		int w = 0, h = 0;
		std::vector<float> rgb;		// w * h * 3, row 0 at v = 1
		std::string file;
		gmVector3 texel( int x, int y ) const;
};

#endif
