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
#include <mutex>
#include <string>
#include <vector>
#include <gmVec3.h>

class image_texture{
	public:
		// NULL (and a message on stderr) if the file can't be read
		static std::shared_ptr<image_texture> load( const std::string& path );

		// bilinear, wrapping in u and v
		gmVector3 sample( double u, double v ) const;
		// filtered over the footprint (du/dx, dv/dx) x (du/dy, dv/dy) (texture
		//  filtering, texfilter.h): pbrt-v4's MIPMap EWA (Heckbert's elliptical
		//  weighted average, Gaussian weights, the ellipse's minor axis at least
		//  1/MAX_ANISO of its major), lerped between the two pyramid levels the
		//  minor axis falls between. A zero footprint is sample(u, v) exactly.
		gmVector3 filter( double u, double v, double dudx, double dvdx, double dudy, double dvdy ) const;
		static constexpr double MAX_ANISO = 8.0;	// pbrt-v4's default maxanisotropy

		// the mip pyramid, built on first use (filter() and mray --gpu): level 0 is
		//  the image, each next level an area-weighted box resample of the one
		//  before to max(1, w/2) x max(1, h/2), down to 1 x 1
		void buildPyramid( void ) const;
		int levels( void ) const { buildPyramid(); return 1 + (int)mips.size(); }
		int levelWidth( int l ) const { return l == 0 ? w : mips[l - 1].w; }
		int levelHeight( int l ) const { return l == 0 ? h : mips[l - 1].h; }
		const float* levelData( int l ) const { return l == 0 ? rgb.data() : mips[l - 1].rgb.data(); }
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

		struct Level{ int w, h; std::vector<float> rgb; };
		mutable std::vector<Level> mips;	// levels 1.. (see buildPyramid)
		mutable std::once_flag mipsOnce;
		gmVector3 texelAt( int level, int x, int y ) const;
		gmVector3 ewa( int level, double s, double t, double ds0, double dt0, double ds1, double dt1 ) const;
};

#endif
