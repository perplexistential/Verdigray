// *************************************************************************
//    file: volume.h
// purpose: begin_volume ... end_volume: bounded, uneven participating media
//          (smoke, steam, clouds) for the path tracer (path.cc).
//
//   begin_volume
//     box -1 0 -1  1 2 1        # bounds: box LO HI, or
//     sphere 0 1 0  0.8         #   sphere CENTRE RADIUS
//     density 8                 # the largest extinction sigma_t per scene unit
//     albedo .9 .9 .9           # single-scattering albedo, an sRGB colour (default 1 1 1)
//     g 0.3                     # Henyey-Greenstein anisotropy (default 0)
//     density_noise 2 5 0.5     # scale octaves turbulence: Perlin fBm density;
//                               #   turbulence warps the noise's domain (0 = none)
//     density_threshold 0.3     # (noise x falloffs) below it is clear air; above,
//                               #   rescaled to 0..1, so the edges break into wisps
//     offset 0 {-0.4*t} 0       # moves the noise (animate it with movie.py's {expressions})
//     edge_falloff 0.4          # density fades to 0 at the bounds over this fraction
//                               #   of the radius (box: of its smallest half-size,
//                               #   the same width on every side; default 0.25)
//     height_falloff 2          # density x exp(-H h), h = 0 at the bottom, 1 at the top
//     taper 0.7                 # box: the plume is narrower at the bottom by this
//                               #   fraction (steam spreading as it rises; default 0)
//     emission 2 .8 .2          # glow per unit of extinction (fire; default none)
//     noise_stretch 1 0.3 1     # per-axis scale of the noise's domain (y < 1 draws it
//                               #   out vertically: flame tongues; default 1 1 1)
//     taper_top 0.6             # box: narrower at the top by this fraction (a flame
//                               #   coming to a point; default 0)
//     flame_sheet 0.5 0.05 0.04 # level width interior: flames as thin sheets (below)
//     temperature 1900 500      # fire: kelvin at the bottom and at the top (below)
//     temperature_noise 0.35    # how far the noise pushes the flames up and down
//     temperature_law planck    # cooler gas as dim as it looks (heat: as before; below)
//     spectrum temperature      # the glow by wavelength (below); or a lamp's: spectrum sodium
//     light_proxy               # a light at the fire's core lights the scene for it
//   end_volume
//
// A candle flame (mrt-56): a smooth surface of revolution instead of a box,
//     teardrop 0 6 0  0.4 2.6   # base point, largest half-width, height: round
//                               #   below, widest at 0.26 of the height, a point on top
//     sway 0.05 0               # the tip leans by x z (grows with h^2)
//     glow 0.3  1 .8 .4         # repeatable: a colour ramp over the height (0..1)
//                               #   that multiplies `emission` (stops in rising order)
//     rim 1 .4 .1               # tint of the glow at the outline (1 1 1 in the middle)
//     inner_cone 0.6 0.4 0.8    # a cone of unburnt gas at the base: radius and height
//                               #   (fractions of the flame's), density x (1 - 3rd)
//     shell 0.3                 # gas only near the outline, 0.3 of the radius deep
//                               #   (the blue cup round the wick)
// edge_falloff is the soft outline, as a fraction of the local half-width.
//
// Fire (`temperature BASE TOP`): the glow comes from a temperature field, driven
// by the same noise as the density. The heat falls from 1 at the bottom to 0 at
// the top, and from 1 in the middle to 0 at the sides (the edge fade, e), so the
// flame comes to a point; the noise (as it is before the threshold) moves it:
//   heat(p) = clamp( e(p) (1 - h) + temperature_noise x (2 n(p) - 1), 0, 1 )
//   T(p)    = TOP + (BASE - TOP) heat(p)
//   Le(p)   = emission x blackbody(T) x (T / BASE)^4 x glow(T)       (per sigma_t)
// so tongues of flame lick up where the noise is high and the gas above cools to
// dark smoke (the albedo); with an animated `offset` the flames rise and flicker.
// blackbody(T) is spectrum.h's colour with its largest channel 1 (Planck through
// the CIE matching functions); (T / BASE)^4 is Stefan-Boltzmann's law for the
// brightness, and glow(T) fades it out from 1000 K down to 700 K (Draper's point,
// about 800 K, is where hot things start to glow visibly). That law counts all the
// heat a body gives off. Visible light falls much faster as gas cools:
// `temperature_law planck` takes Planck's law for the brightness too,
//   Le(p)   = emission x RGB(T) / max RGB(BASE)                       (per sigma_t)
// RGB(T) the linear sRGB of a blackbody at T (spectrum.h, with the source): at BASE
// 2400 K, gas at 1800 K gives 1/25 of the light, not 1/3, at 1000 K nothing that can be
// seen. `temperature_law heat` is the first one, as without the word. `emission` defaults
// to 1 1 1 with both and scales (and may tint) it. The glow is added where delta tracking
// makes a real collision (mrt-45's estimator: Le per unit sigma_t, so the
// expected glow along a ray is the integral of T(t) sigma_t Le; the collision
// estimator of Novak et al.'s 2018 STAR). pbrt-v4's VolPathIntegrator instead
// adds beta sigma_a Le / sigma_maj at every tentative collision (pbrt-v4 chapter
// 14), lower in variance; ours costs nothing extra and needs no sigma_a.
// With `glow_along_ray on` (the default, mrt-206; mrt-187, Scene::volumeGlow in path.cc) collisions add no
// glow: every ray through the gas brings all of it, added up along the ray. A thin
// flame is then no longer found by luck.
// With `aim_at_glow on` too (mrt-167, gpu/shared/glow_grid.h) surfaces and smoke send rays at it.
//
// The glow by wavelength (mrt-201). In a scene with spectra (spectral.h) a fire with `temperature_law planck` gives Planck's law
// B(l, T) at each path's own wavelengths, T the gas's temperature there. It is scaled as `emission` says it: gas at BASE has the
// brightest channel `emission`, as the camera sees it, and cooler gas follows from Planck's law alone, as in RGB. `spectrum NAME`,
// any of begin_light's, gives a glow without a temperature that lamp's spectrum, scaled as there. `spectrum temperature` is that
// law for a fire, and makes a scene that has no other spectrum one, so that a flame alone gives its true light. A glow with none of
// these is RGB light, as a lamp's plain `color`.
//
// Flame sheets (`flame_sheet T W I`, needs density_noise): a flame's light comes
// from its thin reaction zone, which folds and twists like ribbons, not from a
// filled cloud. The gas is kept only near the level set n = T of the noise,
//   sigma_t = density x min(1, gate x (exp(-((n - T) / W)^2) + I))
// with I a faint interior. gate = the envelope (edges, height_falloff) torn by a
// second noise m at half the frequency: smoothstep over 0.25 of
// e + 0.8 (2m - 1) - density_threshold, so separate licks break off where e is
// small. For the temperature, m takes n's place (n is about T on every sheet).
// With noise_stretch y < 1 and an offset falling in y the ribbons rise.
//
// Lighting the scene: path-traced bounces find the fire on their own, but a small
// bright fire is found rarely, so surfaces near it are noisy. `light_proxy` is the
// cheap fix: the scene puts a light (`blackbody K S`, a sphere of the flame's size)
// at the fire's core, next-event estimation lights the logs, the ground and the
// smoke with it, and the volume's own glow is then counted only where the light
// cannot stand in for it: seen by the camera, or through mirrors and glass
// (counting both would light the scene twice). Sampling the volume's glow itself
// in next-event estimation (pbrt-v4 samples only lights, too) is left for later.
//
// The density at a point is
//   sigma_t(p) = density * threshold( edge(p) * height(p) * noise(p) )
// with every factor in 0..1, so `density` is a majorant (a bound) for delta and
// ratio tracking (Woodcock et al. 1965; Novak et al., "Monte Carlo methods for
// volumetric light transport simulation", Eurographics STAR 2018; pbrt-v4
// section 14.2 and its GridMedium / RGBGridMedium, whose majorant is the max of
// the grid; ours is one majorant per volume, as pbrt-v4's single-cell grid).
// The extinction is grey (the same in R, G and B), so at a real collision the
// throughput takes the albedo and nothing else (pbrt-v4's delta tracking with a
// grey sigma_t: T_maj sigma_t / p = 1). No noise: a uniform-density volume.
// *************************************************************************

#ifndef VOLUME_H
#define VOLUME_H

#include <iostream>
#include <memory>
#include <utility>
#include <vector>
#include <gmVec3.h>

namespace spectral { struct Curve; }

struct Volume {
	enum Shape { BOX, SPHERE, TEARDROP };
	Shape     shape = BOX;
	gmVector3 lo, hi;					// the bounds' box (a sphere's too)
	gmVector3 centre;  double radius = 0.0;
	double    density = 1.0;			// majorant sigma_t
	gmVector3 albedo = gmVector3( 1, 1, 1 );
	double    g = 0.0;
	gmVector3 emission;					// per unit of sigma_t
	bool      emits = false;
	bool      haveEmission = false;
	// fire: a temperature field (kelvin; tBase 0 = none)
	double    tBase = 0.0, tTop = 0.0;
	double    tNoise = 0.35;
	bool      planck = false;		// `temperature_law planck`: its brightness by Planck's law, not by all the heat
	bool      lightProxy = false;
	// by wavelength (`spectrum`): a lamp's curve, or the temperature's own light asked for (which takes planck along)
	std::shared_ptr<const spectral::Curve> spd;
	bool      ownSpectrum = false;
	// the density field
	bool      noise = false;
	double    noiseScale = 1.0;
	int       octaves = 4;
	double    turbulence = 0.0;
	double    threshold = 0.0;
	gmVector3 offset;
	gmVector3 stretch = gmVector3( 1, 1, 1 );	// per-axis scale of the noise's domain
	double    taperTop = 0.0;
	double    sheetT = 0.5, sheetW = 0.0, sheetFill = 0.0;	// flame_sheet (W 0 = off)
	double    edge = 0.25;
	double    heightFalloff = 0.0;
	double    taper = 0.0;
	// teardrop (a candle flame, above); `centre` is its base point, `radius` its half-width
	double    height = 0.0, swayX = 0.0, swayZ = 0.0, shell = 0.0;
	double    coneR = 0.0, coneH = 0.0, coneDim = 0.0;	// inner_cone
	gmVector3 rim = gmVector3( 1, 1, 1 );
	std::vector<std::pair<double, gmVector3>> glowStops;

	const char* end_tag( void ) const { return "end_volume"; }
	// .ray parsing after "begin_volume"; true if usable
	bool read( std::istream& ins );

	// the part [t0, t1] of the ray o + t d (d unit), 0 <= t <= tMax, inside the bounds
	bool span( const gmVector3& o, const gmVector3& d, double tMax, double& t0, double& t1 ) const;
	// sigma_t at p (0..density)
	double sigmaT( const gmVector3& p ) const;
	// the glow at p per unit of sigma_t: `emission`, or the fire's (above)
	//  (known > 0: a fire's temperature there, if it has been worked out)
	gmVector3 emissionAt( const gmVector3& p, double known = 0.0 ) const;
	// both at once; Le is only set where sigma_t > 0 (a fire's costs one look at the field)
	double sigmaGlow( const gmVector3& p, gmVector3& Le ) const;
	// mrt-201, by wavelength: has the glow a spectrum of its own? Then its light at l is the Le of the second sigmaGlow x
	//  overWhite( l, T ), as a lamp's color x S / W (spectral.h); if not that Le alone. T: a fire's temperature at p, else 0
	bool bySpectrum( void ) const { return planck || spd; }
	double sigmaGlow( const gmVector3& p, gmVector3& Le, double& T ) const;
	double overWhite( double l, double T ) const;
	// about the RGB the camera sees of it: for picks and grids, not light
	gmVector3 seenRGB( const gmVector3& Le, double T ) const;
	// its spectrum where it is brightest
	spectral::Curve curve( void ) const;
	// the temperature at p (kelvin; tBase > 0)
	double temperature( const gmVector3& p ) const;
	// how fine to step through the glow along a stretch of this length (Scene::volumeGlow)
	double glowStep( double length ) const;
private:
	double planckScale = 0.0;		// 1 / the brightest channel of Planck's law at tBase
	gmVector3 spdRGB;				// spd as the camera sees it
	double temperatureOf( double h, double n, double e ) const;
	// sigma_t, and the height h, the noise n (before the edges and threshold)
	//  and the edge fade e (0..1) at p
	double field( const gmVector3& p, double& h, double& n, double& e ) const;
};

#endif
