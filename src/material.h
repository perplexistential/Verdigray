// *************************************************************************
//    file: material.h
//  author: Alex Morais
// purpose: a class to hold materials of surfaces
// created: 1-23-2007
// *************************************************************************

#ifndef MATERIAL_H
#define MATERIAL_H

#include <iostream>
#include <cstring>
#include <gmVec3.h>
#include <vector>
#include "hatch_set.h"
#include "stipple_set.h"
#include "microfacet.h"
#include "principled.h"
#include "skin.h"
#include "cloth.h"
#include "hair_bsdf.h"
#include "thin_film.h"
#include "procedural_texture.h"
#include "spectrum.h"
#include "spectral.h"
#include "image_texture.h"
#include "acoustics.h"
#include <memory>

// mrt-96: the ink line width (pixels) of `edge_color`/`edge_width` edges drawn by the
//  ray stencil (the width every mrt-72 scene's `edge_pixels` uses)
constexpr double INK_PIXELS_2007 = 2.0;

class material{
	public:
		material();
		~material();
		const char* begin_tag() { return "begin_material"; }
		const char* end_tag() { return "end_material"; }

		// .ray script parsing function
		void read( std::istream& ins );
		gmVector3 getColor( void ){ return color; }
	
		// Tex Mapping
		gmVector3 getColor(double x, double y);
		// the `texture` PPM as read (row-major, 0..1) for mray --gpu; NULL = none
		const gmVector3* getTexMap( void ) const { return texMap; }
		int getTexWidth( void ) const { return texWidth; }
		int getTexHeight( void ) const { return texHeight; }

		// Phong Shading
		void setColor( gmVector3 newCol ){ color = newCol; }
		gmVector3 getAmbient( void ){ return ambient; }
		int getPhongExponent( void ){ return phongExp; }
		double getSpecularStrength( void ){ return specStrength; }
		// mrt-97: the GGX lobe a Phong highlight is by default (microfacet.h):
		//  its alpha, its directional albedo E(mu) (F0 0.04, no ks) and Eavg
		double getSpecAlpha( void ) const { return specAlpha; }
		double specAlbedo( double mu ) const { return ggx::albedoAt( specE, mu ); }
		double getSpecEavg( void ) const { return specEavg; }
		const double* getSpecE( void ) const { return specE; }
		
		// Reflection / Glossy Reflections
		gmVector3 getReflect( void ){ return reflectivity; }	
		double getGloss( void ){ return gloss; }

		// Refraction / Blurry Refractions
		gmVector3 getRefractExtinction( void ){ return refrExtinction; }
		double getRefractIndex( void ){ return refrIndex; }
		//double getLastRefrIndex( void ){ return lastRefrIndex; }
		//void setLastRefrIndex( double n ){ lastRefrIndex = n; }
		double getBlur( void ){ return blur; }
		// `dispersion ABBE` (spectrum.h): the index at a wavelength (nm); 0 = none
		bool isDispersive( void ){ return abbe > 0.0 && bIsDielectric && refrIndex > 0.0; }
		double getAbbe( void ){ return abbe; }
		double getRefractIndexAt( double lambdaNm ){
			return lambdaNm > 0.0 && abbe > 0.0 ? spectrum::cauchyIOR( refrIndex, abbe, lambdaNm ) : refrIndex; }
		
		// Tone Shading
		double getToneParam_b( void ){ return toneParam_b; }
		double getToneParam_y( void ){ return toneParam_y; }
		double getToneParam_alpha( void ){ return toneParam_alpha; }
		double getToneParam_beta( void ){ return toneParam_beta; }
		// banded (cel) tone shading, mrt-72: `tone_bands N` quantises the tone term
		//  into N flat bands (0 = the smooth 2007 tone); see calcPhongColor
		int getToneBands( void ){ return toneBands; }
		// the band edges in the tone term t = visible x (1 + L.N) / 2, N - 1 of them, rising
		const double* getToneThresholds( void ){ return toneThresh; }
		// `tone_lit` / `tone_shadow`: the top and bottom band's colours in place of
		//  the 2007 warm and cool colours (false: computed from b y alpha beta)
		bool hasToneLit( void ){ return bToneLit; }
		bool hasToneShadow( void ){ return bToneShadow; }
		gmVector3 getToneLit( void ){ return toneLit; }
		gmVector3 getToneShadow( void ){ return toneShadow; }
		// `tone_rim W [R G B]`: added where |N.V| < W (0 = none)
		double getToneRimWidth( void ){ return toneRimWidth; }
		gmVector3 getToneRimColor( void ){ return toneRimColor; }
		enum { MAX_TONE_BANDS = 8 };

		// Subsurface scattering (see Scene::calcSubsurface)
		gmVector3 getSubsurfaceRadius( void ){ return sssRadius; }
		double getSubsurfaceStrength( void ){ return sssStrength; }
		int getSubsurfaceSamples( void ){ return sssSamples; }
		// `subsurface_method random_walk` (the default: light walks inside the closed
		//  surface, gpu/shared/sss_walk.h) or `profile` (Christensen-Burley probes)
		bool subsurfaceWalk( void ){ return sssWalk; }
		// the share of a walk's light that the inside of the surface sends back (`subsurface_mirror on`; mrt-209, sss_walk.h); 0: none
		double getSubsurfaceTurn( void ){ return sssTurn; }

		// Silhouette and Contour edges
		gmVector3 getEdgeColor( void ){ return edgeColor; }
		double getEdgeThickness( void ){ return edgeWidth; }
		// ink lines, mrt-72 (`edge_pixels W`): drawn by the camera sample's stencil
		//  of rays W pixels out (mray.cc inkSample, after Choudhury & Parker 2009) on
		//  any surface, meshes too; they replace the 2007 edges for this material.
		//  mrt-96: `edge_color`/`edge_width` without `edge_pixels` draws them too, at
		//  INK_PIXELS_2007, unless `edge_style 2007`
		bool hasInkLines( void ){ return inkPixels > 0.0; }
		double getInkPixels( void ){ return inkPixels; }
		double getInkCreaseCos( void ){ return inkCreaseCos; }	// < -1: no crease lines
		double getInkDepth( void ){ return inkDepth; }

		// Hatching lines
		hatch_set* getHatches( void ){ return &hatches; }

		// Stippling (begin_stipple; see stipple_set.h)
		stipple_set* getStipple( void ){ return &stipple; }

		// Solid procedural texture (begin_texture; see procedural_texture.h)
		procedural_texture* getProcTexture( void ){ return &procTex; }
		
		// Boolean accesssors
		bool hasShadingOn( void ){ return bShadingOn; }	// uses ambient & diffuse
		bool hasToneShadingOn( void ){ return bToneShadingOn; }	// uses tone shading
		bool isTextureMapped( void ){ return bIsTextureMapped; }// is texture mapped
		bool isReflective( void ){ return bIsReflective; }		// is reflective
		bool isDielectric( void ){ return bIsDielectric; }		// is refractive
		bool hasEdges( void ){ return bHasEdges; }			// has the 2007 edges (sphere test, polygon shell)
		// NPR edges of either kind: the 2007 ones, or `edge_color`/`edge_width` drawn
		//  as ink lines (mrt-96); such a material stays NPR-shaded (Whitted in path mode)
		bool hasNprEdges( void ){ return bHasEdges || inkFrom2007; }
		bool hasHatches( void ){ return bHasHatches; }		// has hatching lines
		bool hasStipple( void ){ return bHasStipple; }		// drawn in stipple dots
		// a moving begin_mesh's (mesh.cc): not a caustic caster (photon.h isCausticCaster),
		//  so no traced chain or photon is solved on it, CPU or GPU; the path's own
		//  bounces carry the light it focuses
		void setMovingMesh( bool b ){ movingMesh = b; }
		bool isMovingMesh( void ){ return movingMesh; }
		bool hasProcTexture( void ){ return bHasProcTex; }	// solid procedural colour
		bool hasSubsurface( void ){ return bHasSubsurface; }	// light bleeds through it

		// emission R G B: radiance the surface gives off (path.cc treats it as a light)
		bool hasEmission( void ){ return bHasEmission; }
		gmVector3 getEmission( void ){ return emission; }

		// `fluorescence ABSORB EMIT [YIELD [WIDTH]]` (spectral.h): a dye on a diffuse
		//  surface takes in light shorter than ABSORB nm and gives it out at EMIT nm
		//  (path mode)
		const spectral::Fluorescence* getFluorescence( void ){ return fluor.get(); }
		// `reflectance L1 R1 L2 R2 ...` (spectral.h): a measured or designed
		//  reflectance spectrum in place of `color` (path mode); NULL = none
		const spectral::Curve* getReflectance( void ){ return refl.get(); }
		// `absorption ...` (spectral.h): sigma_a per scene unit by wavelength, inside
		//  a glass or liquid (path mode); NULL = none
		const spectral::Curve* getAbsorption( void ){ return absorb.get(); }
		// uses wavelengths (spectral.h): the scene's paths then carry one each
		bool isSpectral( void ){ return fluor || refl || absorb; }

		// physically based metal (`metal`, `roughness`...; microfacet.h)
		bool isMetal( void ){ return metal.on; }
		metal_params* getMetal( void ){ return &metal; }

		// UV-mapped images (meshes with OBJ `vt`; image_texture.h):
		//  texture_map FILE                 colour (replaces `color`)
		//  normal_map FILE [strength S]     tangent-space normals, OpenGL
		//                                   convention (green = +v); S scales
		//                                   the tilt (default 1)
		//  uv_scale SU [SV]                 the images repeat SU x SV times
		//                                   over the UV square (default 1 1)
		image_texture* getColorMap( void ){ return colorMap.get(); }
		image_texture* getNormalMap( void ){ return normalMap.get(); }
		double getNormalStrength( void ){ return normalStrength; }
		double getUScale( void ){ return uvScaleU; }
		double getVScale( void ){ return uvScaleV; }
		bool usesUVs( void ){ return colorMap || normalMap || roughMap || specMap; }
		// mrt-194: the highlight's maps (single channel: the image's first; linear, as
		//  Blender's Non-Color data), for the plain, skin, plastic and metal highlights
		//  of the path tracer (Whitted keeps the material's own values):
		//  roughness_map FILE     the roughness (alpha = R^2) at each point, in place
		//                         of `roughness` / the Phong exponent's / skin_lobes'
		//                         first lobe (skin's second keeps its ratio to the first;
		//                         so does a `roughness_uv` pair: the map gives the
		//                         two alphas' geometric mean. A clearcoat keeps its own
		//                         `clearcoat_roughness`: the map is the base's)
		//  specular_map FILE      a 0..1 factor on the highlight's strength (`specular`;
		//                         a plastic's or a metal's is not scaled: ignored there)
		//  bump_roughness on|off  (default off) the normal map's detail that a pixel
		//                         averages away widens the highlight instead of
		//                         vanishing (skin.h; needs normal_map and texture
		//                         filtering, so camera rays and their mirror images)
		image_texture* getRoughMap( void ){ return roughMap.get(); }
		image_texture* getSpecMap( void ){ return specMap.get(); }
		image_texture* getSlopeMap( void ){ return slopeMap.get(); }
		// skin (skin.h), and the table its lobes' albedo comes from: also a plain
		//  material's whose roughness changes over the surface (NULL otherwise)
		bool isSkin( void ){ return skin.on; }
		const skin_params* getSkin( void ){ return &skin; }
		const skin::Table* getLobeTable( void ){ return lobeTable; }
		bool hasLobes( void ){ return lobeTable != nullptr; }
		// what the clear skin of a coat and of a plastic over a matt body lets through (gpu/shared/layered_walk.h Through; NULL: no such skin)
		const skin::Table* getCoatThrough( void ){ return coatThrough; }
		const skin::Table* getPlasticThrough( void ){ return plasticThrough; }
		// a matt body under them is worked out (`--matt-worked`), off: walked, as before. It goes when that is proven (mrt-209)
		static bool mattWorked;
		// a rough mirror share (`gloss`) goes on from facet to facet (`--gloss-facets`), off: one facet, as before. It goes when that is proven
		static bool glossFacets;
		// ... and rough glass (`blur`; `--blur-facets`). Whitted's has one facet either way
		static bool blurFacets;
		// lamp paths join the camera at a hair and go on from it (`--hair-lamps`; gpu/shared/strand.h), off: they end there. It goes when that is proven
		static bool hairLamps;
		static bool hairTips;			// ... and `--hair-tips`: a strand's two ends are closed by flat discs, as on the card (hair.cc), off: open; card: a ray that starts inside a strand goes on through its joints and ends at those discs (programs.cu strandDepth), off: each segment is a body with round ends to it
		static bool farHair;			// ... and `--far-hair`: a ray that comes to hair from so far off that a float's step is wider than a strand looks for strands from their box's edge on (gpu/shared/hair_far.h), off: from its start, as any ray
		static bool flatFound;			// ... and `--flat-found`: card: a flat colour or a drawing is shaded at the hit the path found (whitted.cuh castRayW), off: the ray is sent again
		static bool mattLives;			// ... and `--matt-lives`: a lamp path goes on from the body under a sharp mirror share with what is left of it over the chance of its pick, off: with its colour alone (lamp_paths.cc)
		static bool longLives;			// ... and `--long-lives`: a camera path that loses no light at a surface, a hair or in fog goes on, as at glass and mirrors, off: 5% end at every such bounce (gpu/shared/glass_split.h ends)
		static bool lampMovers;			// ... and `--moving-lamps`: from glowing spheres that move (scene.h lampStarts)
		static bool lampsPass;			// ... and `--lamps-pass`: a `geometry off` lamp stops no bounce, as it stops no shadow ray: the path takes its light and goes on (path.cc), off: it ends there, and its share of what is behind is lost
		static bool fireOnce;			// ... and `--fire-once`: a way of mirrors and glass alone from the eye sees a `light_proxy` fire's own glow and not the lamp that stands for it, any other way that lamp and not the glow (scene.h Light::forFire), off: both by mirrors and glass
		static bool lampStandIns;		// mrt-206, `--stand-in-lamps`: lamp paths start from `geometry off` lamps too (scene.h standsIn)
		// lamp paths go by a mirror share under relief too (lamp_paths.h lampReliefMirror; `--relief-mirror`), off: the bounce's alone, as before
		static bool reliefMirror;
		// ... and through rough glass under relief (`--relief-glass`), off: the bounce's and the photon map's, as before
		static bool reliefGlass;
		// where a walk through wax or skin under relief comes out, the lamp paths' hits are collected too (`--relief-wax`), off: not, as before
		static bool reliefWax;
		// the lamp images' points go on where a surface has relief or maps too, read over the pixel as the camera reads them
		//  (lamp_paths.h lampImageMirror, lampImageLobe (that by `--relief-mirror` too), lampImageBody; `--relief-points`), off: they end there, as before
		static bool reliefPoints;
		// a thin-walled sheet under relief is read by that relief by every maker, shadow rays too, and lamp paths pass it (lamp_paths.h lampPane;
		//  `--relief-panes`), off: shadow rays read the smooth normal and lamp paths end there, as before
		static bool reliefPanes;
		double lobeF0( void ){ return skin.on ? skin.f0() : 0.04; }

		// a thin sheet of cloth that lets light through (`cloth F`; cloth.h)
		bool isCloth( void ){ return cloth.on; }
		const cloth_params* getCloth( void ){ return &cloth; }

		// principled layers for path mode (`plastic`, `clearcoat`, `sheen`...; principled.h)
		bool isLayered( void ){ return layers.on() && !skin.on; }	// (skin takes the sheen itself)
		layer_params* getLayers( void ){ return &layers; }

		// hair fibre BSDF for path mode (begin_hair turns it on; hair_bsdf.h)
		bool isHair( void ){ return hair.on; }
		hair_params* getHair( void ){ return &hair; }

		// thin-film iridescence and thin-walled glass for path mode (thin_film.h)
		bool hasThinFilm( void ){ return film.on; }
		bool isThinWalled( void ){ return film.thinWalled && bIsDielectric; }
		thin_film_params* getThinFilm( void ){ return &film; }

		// how the surface treats sound (`acoustic stone`...; acoustics.h).
		//  Only mray --impulse-response reads it; images ignore it
		acoustics::Absorption* getAcoustic( void ){ return &acoustic; }
	
	private:
		bool movingMesh = false;
		// the color vector
		gmVector3 color;		// the color of some surface
		gmVector3 ambient;  	// ambient light component
		int phongExp;			// k_spec
		double specStrength;	// scales the specular term (default 1; 0 = matte)
		double specAlpha = 1.0, specE[ggx::SPEC_E_N] = {}, specEavg = 0.0;	// finish()
		gmVector3 reflectivity;	// self-explanatory
		double gloss;			// this is to generate perturbed samples
		gmVector3 refrExtinction; // the extinction rate of refr color
		double refrIndex;		// the index of refraction
		//double lastRefrIndex;
		double blur;			// blur factor for refraction rays
		double abbe;			// `dispersion`: Abbe number V_d (0 = none)
		gmVector3* texMap;		// the texture map color at points (texOwner's)
		std::shared_ptr<gmVector3[]> texOwner;	// shared by the material's copies
		int texHeight;			// the height of the texture map
		int texWidth;			// the width of the texture map

		// tone shading params
		double toneParam_b,		// the blue amount
			   toneParam_y,		// the yellow amount
			   toneParam_alpha,	// the cool factor
			   toneParam_beta;	// the warm factor
		int toneBands;			// 0: smooth (2007)
		double toneThresh[MAX_TONE_BANDS - 1];
		bool bToneLit, bToneShadow;
		gmVector3 toneLit, toneShadow;
		double toneRimWidth;
		gmVector3 toneRimColor;

		// subsurface scattering: per-channel profile width d (scene units),
		//  share of the diffuse it replaces, probe samples per shading point
		gmVector3 sssRadius;
		double sssStrength;
		int sssSamples;
		bool sssWalk;		// random walk (default) or the profile
		bool sssMirror;		// `subsurface_mirror on` (default off)
		double sssIor;		// `subsurface_ior`, 0: not given
		double sssTurn;		// sss_walk.h turnShare of its index, 0 without the word

		// hatching pattern params
		hatch_set hatches;
		stipple_set stipple;
		metal_params metal;
		layer_params layers;
		hair_params hair;
		thin_film_params film;
		procedural_texture procTex;
		acoustics::Absorption acoustic;
		gmVector3 emission;		// `emission R G B` (0 = none)
		std::shared_ptr<spectral::Fluorescence> fluor;	// `fluorescence` (NULL = none)
		std::shared_ptr<spectral::Curve> refl;			// `reflectance` or `pigment`s (NULL = none)
		std::shared_ptr<spectral::Curve> absorb;		// `absorption` (NULL = none)
		std::vector<double> paintWeight;				// `pigment C R G B` so far
		std::vector<gmVector3> paintRGB;
		void setReflectance( std::shared_ptr<spectral::Curve> c );
		std::shared_ptr<image_texture> colorMap, normalMap;	// NULL = none
		std::shared_ptr<image_texture> roughMap, specMap, slopeMap;	// mrt-194 (slopeMap: bump_roughness, from normalMap)
		bool bumpRough = false;
		skin_params skin;
		cloth_params cloth;
		const skin::Table* lobeTable = nullptr, * coatThrough = nullptr, * plasticThrough = nullptr;	// finish(); kept for the run
		double normalStrength;
		double uvScaleU, uvScaleV;
		
		// edge-related
		gmVector3 edgeColor;	// the edge color of this object
		double edgeWidth;		// the edge width
		double inkPixels;		// `edge_pixels`: ink line width in pixels (0: off)
		double inkCreaseCos;	// `edge_crease DEG`: cos of the crease angle (-2: off)
		double inkDepth;		// `edge_depth F`: a gap of F x distance is a silhouette
		bool inkFrom2007;		// mrt-96: the `edge_color`/`edge_width` edges, drawn as ink lines
		bool edgeStyle2007;		// `edge_style 2007`: keep the 2007 edges (sphere test, polygon shell)

		bool bShadingOn;		// this mat has shadows
		bool bToneShadingOn;	// this mat is tone shaded
		bool bIsReflective;		// this mat is reflective
		bool bIsDielectric;		// this mat refracts rays
		bool bIsTextureMapped;	// this mat has a texture map
		bool bHasEdges;			// this object should be drawn with edges
		bool bHasHatches;		// this object is a copperplate engraving
		bool bHasStipple;		// this object is stippled
		bool bHasProcTex;		// colour from a procedural solid texture
		bool bHasSubsurface;	// this object scatters light beneath its surface
		bool bHasEmission;		// this object glows (`emission`)
};

#endif


