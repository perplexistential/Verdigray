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
// The same file is loaded once and shared by every material that names it, and
// so is the same picture under several names.
//
// Memory: the image itself (level 0) is kept as the file's own 8 or 16 bits a
// channel and converted on lookup (the same floats as converting it at load);
// the mip levels, a third as many texels, are floats. So a texel of the image
// costs 3 bytes (8-bit file) or 6 (16-bit), plus 4 for the pyramid when used.
// On the card the levels are 16 bits a channel too (packLevel).
// *************************************************************************

#ifndef IMAGE_TEXTURE_H
#define IMAGE_TEXTURE_H

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <gmVec3.h>
#include "gpu/shared/texel.h"

class image_texture{
	public:
		// NULL (and a message on stderr) if the file can't be read
		//  One copy per file, kept for the next call. mray --sequence: read again when the
		//  file has changed on disk (file_stamp.h), and endFrame() lets go of the files not
		//  asked for since the last call (a material that has one keeps its own hold)
		static std::shared_ptr<image_texture> load( const std::string& path );
		static void uses( const std::string& path );		// a surface kept from the last frame has it (surface_pool.h)
		static void endFrame( void );
		// this image's own number: never used again, as a freed image's address may be
		const uint64_t id = nextId();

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
		// n channel values of level l from value `first` on (3 a texel, row 0 at v = 1),
		//  as 0..1 floats
		void copyLevel( int l, size_t first, size_t n, float* out ) const;
		// the same values as the card keeps them (mray --gpu uploads the levels with it, a piece
		//  at a time): the image as in its file, the smaller levels in 16 bits, so at most half a
		//  step of 1/65535 off; a picture made of floats (slopeMoments) in floats throughout
		TexelForm texelForm( int l ) const;
		void packLevel( int l, size_t first, size_t n, unsigned char* out ) const;
		// the least value of the first channel, which no lookup goes below (a roughness map's: lamp_paths.cc lampImageBody). Found once
		double least( void ) const;
		// the first channel only (height maps)
		double height( double u, double v ) const { return sample( u, v )[0]; }

		// mrt-194 (skin.h, bump_roughness): from a tangent-space normal map, the map of
		//  its slopes and their squares: (sx, sy, sx^2 + sy^2), s = -n.xy / max(0.1, n.z)
		//  (the tilt Scene::surfaceAlbedo gives the normal, at strength 1). Filtered
		//  over a footprint (filter()) it gives the mean slope and the mean square, so
		//  the variance the footprint averaged away (Hery, Kass, Ling 2014; LEAN).
		//  One per normal map, kept while a material holds it
		static std::shared_ptr<image_texture> slopeMoments( const std::shared_ptr<image_texture>& normal );

		int width( void ) const { return w; }
		int heightPx( void ) const { return h; }
		const std::string& path( void ) const { return file; }

	private:
		static uint64_t nextId( void );
		int w = 0, h = 0;
		// level 0, w * h * 3 values, row 0 at v = 1: stb's own buffer (freed with
		//  stbi_image_free, image_texture.cc), one of the two set
		struct StbFree{ void operator()( void* p ) const; };
		std::unique_ptr<uint8_t[], StbFree>  px8;
		std::unique_ptr<uint16_t[], StbFree> px16;
		std::vector<float> pxf;		// or floats as they are (slopeMoments)
		std::string file;
		gmVector3 texel( int x, int y ) const;
		bool sameAs( const image_texture& o ) const;	// the same values of a file (load)

		struct Level{ int w, h; std::vector<float> rgb; };
		mutable std::vector<Level> mips;	// levels 1.. (see buildPyramid)
		mutable std::once_flag mipsOnce;
		mutable double leastValue = 0.0;
		mutable std::once_flag leastOnce;
		gmVector3 texelAt( int level, int x, int y ) const;
		gmVector3 ewa( int level, double s, double t, double ds0, double dt0, double ds1, double dt1 ) const;
};

#endif
