// *************************************************************************
//    file: procedural_texture.h
// purpose: begin_texture ... end_texture: solid (3D) procedural textures that
//          drive a material's colour, and optionally bump its normal.
//
//   begin_texture marble     # noise | turbulence | marble | wood | checker
//     scale 1.5              # features per world unit (default 1)
//     octaves 5              # noise layers, each twice as fine (default 5)
//     turbulence 4           # marble/wood: how far the noise bends the
//                            #   veins/rings (default 4 marble, 0.6 wood)
//     rings 6                # wood: rings per unit of radius (default 6)
//     axis x                 # marble: veins vary along it (default x);
//                            #   wood: the grain runs along it (default y)
//     seed 0                 # picks another pattern (default 0); not --seed
//     offset 0 0 0           # moves the pattern
//     color_a .9 .9 .88      # the colour ramp's ends (pattern value 0 and 1)
//     color_b .3 .3 .3
//     ramp 0.4 .7 .5 .3      # or stops: 'ramp t r g b', any number, t 0..1;
//                            #   given stops replace color_a/color_b
//     bump 0.3               # perturb the normal by the pattern (default 0)
//     displace_scale 1       # relief (displace.h): the surface is moved by
//                            #   displace_scale x bump / scale x (value - 0.5),
//                            #   the height field whose slope is the bump's tilt
//                            #   (default 1); `relief bump` keeps the 2007 bump
//     displace_edge 0        # relief: the longest triangle edge in world units
//                            #   (default 0: a quarter of the finest feature,
//                            #   widened to keep a surface near a million triangles)
//   end_texture
//
// Each pattern makes a value 0..1 at the point, and the ramp turns it into
// the colour that replaces the material's `color` (also the albedo seen by
// `subsurface`, so marble + subsurface = real marble). The point is taken in
// the object's own frame (surface_t::objectPoint), so the pattern sticks to
// a moving object in a movie. Checker uses color_a/color_b as its two cells.
//
// The noise is Ken Perlin's "Improved Noise" (SIGGRAPH 2002), ported from his
// reference implementation, https://mrl.cs.nyu.edu/~perlin/noise/ ; no
// random numbers are drawn, so scenes without a texture render as before.
// *************************************************************************

#ifndef PROCEDURAL_TEXTURE_H
#define PROCEDURAL_TEXTURE_H

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <gmVec3.h>

class procedural_texture{
	public:
		enum Kind{ NOISE, TURBULENCE, MARBLE, WOOD, CHECKER };

		const char* begin_tag() { return "begin_texture"; }
		const char* end_tag() { return "end_texture"; }

		// .ray script parsing, after "begin_texture"; true if usable
		bool read( std::istream& ins );

		// the pattern value 0..1 and its colour at a point in object space
		double value( const gmVector3& objPt ) const;
		gmVector3 color( const gmVector3& objPt ) const;

		double getBump( void ) const { return _bump; }
		// relief (displace.h): the bump made geometry. reliefHeight is the world-unit
		//  height the bump's tilt is the slope of, (bump / scale) (value - 0.5),
		//  times displace_scale; reliefEdge the finest feature / 4 (or displace_edge);
		//  clearBump() then turns the shading bump off (CPU and GPU)
		double reliefHeight( const gmVector3& objPt ) const {
			return _dispScale * _bump / _scale * ( value( objPt ) - 0.5 );
		}
		double reliefAmplitude( void ) const { return std::fabs( _dispScale * _bump / _scale ); }
		double reliefEdge( void ) const;
		bool reliefEdgeGiven( void ) const { return _dispEdge > 0; }
		void clearBump( void ){ _bump = 0.0; }
		// true if read() hit end_material (no end_texture): the material ends there
		bool endedMaterial( void ) const { return _endedMaterial; }

		// the normal n at world point p, bumped by the pattern's slope;
		//  toObject(world point) gives the object-space point (objectPoint).
		//  Central differences in world space, so any object transform works.
		template<class ToObject>
		gmVector3 bumpNormal( gmVector3 n, const gmVector3& p, ToObject toObject ) const {
			n.normalize();
			double h = 0.25 / ( _scale * ( 1 << _octaves ) );	// finer than the finest octave
			gmVector3 g;
			for( int i = 0; i < 3; i++ ){
				gmVector3 d( 0, 0, 0 );
				d[i] = h;
				g[i] = ( value( toObject( p + d ) ) - value( toObject( p - d ) ) ) / ( 2 * h );
			}
			g = g / _scale;					// slope per feature, not per world unit
			gmVector3 gt = g - dot( g, n ) * n;	// only the part along the surface
			gmVector3 tilt = _bump * gt;
			// at most ~63 degrees: the normal never flips side (refraction reads
			//  the side), even on checker cell walls where the slope is a spike
			double tl = tilt.length();
			if( tl > 2.0 ) tilt = tilt * ( 2.0 / tl );
			gmVector3 nb = n - tilt;
			double len = nb.length();
			return len > 1e-12 ? nb / len : n;
		}

		// Texture filtering (texfilter.h): the same, filtered over a footprint, the
		//  object-space change of the point per pixel in x (ox) and y (oy):
		//  - noise / turbulence keep the octaves finer than half the footprint
		//    out (pbrt-v3 FBm / Turbulence, after Musgrave's clamping in "Texturing
		//    & Modeling"): an octave fades out (smoothstep) as it nears that limit;
		//    turbulence counts a dropped octave at its mean |noise| (0.22, measured);
		//  - marble veins and wood rings fade to their mean (2/pi, 0.5) as their
		//    period nears twice the footprint;
		//  - the checker is box filtered in closed form (pbrt-v3 Checkerboard's
		//    bumpInt, per axis, the parities combined).
		//  A footprint finer than the finest octave and features gives value() exactly.
		double valueFiltered( const gmVector3& objPt, const gmVector3& ox, const gmVector3& oy ) const;
		gmVector3 colorFiltered( const gmVector3& objPt, const gmVector3& ox, const gmVector3& oy ) const;
		gmVector3 rampColor( double t ) const;
		// bumpNormal with the slope's step widened to the footprint (pbrt-v4
		//  BumpMap: half the footprint) and the pattern filtered by it; fpWorld is
		//  0.5 (|dp/dx| + |dp/dy|) in world units
		template<class ToObject>
		gmVector3 bumpNormalFiltered( gmVector3 n, const gmVector3& p, ToObject toObject,
				double fpWorld, const gmVector3& ox, const gmVector3& oy ) const {
			n.normalize();
			double h = 0.25 / ( _scale * ( 1 << _octaves ) );
			if( fpWorld > h ) h = fpWorld;
			gmVector3 g;
			for( int i = 0; i < 3; i++ ){
				gmVector3 d( 0, 0, 0 );
				d[i] = h;
				g[i] = ( valueFiltered( toObject( p + d ), ox, oy ) - valueFiltered( toObject( p - d ), ox, oy ) ) / ( 2 * h );
			}
			g = g / _scale;
			gmVector3 gt = g - dot( g, n ) * n;
			gmVector3 tilt = _bump * gt;
			double tl = tilt.length();
			if( tl > 2.0 ) tilt = tilt * ( 2.0 / tl );
			gmVector3 nb = n - tilt;
			double len = nb.length();
			return len > 1e-12 ? nb / len : n;
		}

	private:
		friend class GpuSceneBuilder;		// mray --gpu copies the parameters (gpu/gpu_host.cc)
		struct Stop{ double t; gmVector3 c; };

		Kind _kind = NOISE;
		double _scale = 1.0;
		int _octaves = 5;
		double _turbulence = -1.0;		// < 0: the kind's default
		double _rings = 6.0;
		int _axis = -1;					// < 0: the kind's default
		gmVector3 _offset = gmVector3( 0, 0, 0 );
		double _bump = 0.0;
		double _dispScale = 1.0;		// relief: displace_scale
		double _dispEdge = 0.0;			// relief: displace_edge (0 = from the features)
		std::vector<Stop> _ramp;
		bool _endedMaterial = false;

		double fbm( const gmVector3& q ) const;		// sum of octaves, about -1..1
		double turb( const gmVector3& q ) const;	// sum of |octaves|, 0..about 1
		// fbm / turb with only nOct octaves (fractional: the last fades in)
		double fbmF( const gmVector3& q, double nOct ) const;
		double turbF( const gmVector3& q, double nOct ) const;
};

// Perlin fBm at q: `octaves` layers, each twice as fine and half as strong,
//  about -1..1 (mostly -0.6..0.6). Used for volume densities (volume.h).
double perlinFbm( const gmVector3& q, int octaves );
// the noise's permutation table, 512 entries, read-only (mray --gpu uploads it)
const int* perlinPermutation( void );

#endif
