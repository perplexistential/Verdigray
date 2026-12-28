// *************************************************************************
//    file: material.cc
//  author: Alex Morais
// purpose: a class to hold materials of surfaces(primitive, but under
// 			construction)
// created: 1-23-2007
// *************************************************************************

#include <iostream>
#include <fstream>
#include <cstdlib>
#include <algorithm>
#include <sstream>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include "material.h"
#include "file_stamp.h"
#include "input_line.h"
#include "gpu/shared/layered_walk.h"
#include "gpu/shared/surface.h"
#include "gpu/shared/sss_walk.h"
extern bool clothDye;		// (lamp_paths.h)

// A material ends by tabulating its highlight's and its sheen's directional albedo, about
//  10 ms each. A table depends only on the numbers it is made from, so each is worked out
//  once per process and copied after that (mrt-158: a head with 15,561 hair blocks made the
//  same table 15,561 times). The key is those numbers' exact bits, nothing rounded. The
//  lock is held while a table is made, so materials may be read on any thread.
namespace {
template<class Table> class TableCache {
	public:
		template<class Make> const Table& get( double a, double b, Make make ){
			const Key k( bits( a ), bits( b ) );
			std::lock_guard<std::mutex> g( lock );
			auto it = kept.find( k );
			if( it == kept.end() ) it = kept.emplace( k, make() ).first;
			return it->second;		// a std::map entry stays where it is, and none is erased
		}
	private:
		typedef std::pair<uint64_t, uint64_t> Key;
		static uint64_t bits( double v ){ uint64_t u;  std::memcpy( &u, &v, sizeof( u ) );  return u; }
		std::mutex lock;
		std::map<Key, Table> kept;
};
struct HighlightTable { double E[ggx::SPEC_E_N], Eavg; };
}

material::material( void ){

	bShadingOn = false;
	bToneShadingOn = false;
	bIsDielectric = false;
	bIsReflective = false;
	bIsTextureMapped = false;
	bHasEdges = false;
	bHasHatches = false;
	bHasStipple = false;
	bHasProcTex = false;
	bHasSubsurface = false;

	// init the material properties
	// mat color
	color = gmVector3();
	// phong shading
	phongExp = 1;
	specStrength = 1.0;
	ambient = gmVector3();
	// edges
	edgeColor = gmVector3(0.0, 0.0, 0.0);
	edgeWidth = 0.3;
	inkPixels = 0.0;
	inkCreaseCos = -2.0;
	inkDepth = 0.02;
	inkFrom2007 = false;
	edgeStyle2007 = false;
	// reflection/gloss
	reflectivity = gmVector3();
	gloss = 0.0;
	// refraction/blue
	blur = 0.0;
	refrExtinction = gmVector3();
	refrIndex = 0.0;
	abbe = 0.0;
	// tex mapping
	texMap = NULL;
	// tone shading
	toneParam_b = 0.5;
	toneParam_y = 0.5;
	toneParam_alpha = 0.25;
	toneParam_beta = 0.25;
	toneBands = 0;
	for( int i = 0; i < MAX_TONE_BANDS - 1; i++ ) toneThresh[i] = 0.0;
	bToneLit = bToneShadow = false;
	toneRimWidth = 0.0;
	toneRimColor = gmVector3( 0.25, 0.25, 0.25 );
	// subsurface scattering (off)
	sssRadius = gmVector3();
	sssStrength = 0.0;
	sssSamples = 16;
	sssWalk = true;
	sssIor = sssTurn = 0.0;
	sssMirror = false;
	// emission (off)
	emission = gmVector3();
	bHasEmission = false;
	// UV images (off)
	colorMap = normalMap = nullptr;
	normalStrength = 1.0;
	uvScaleU = uvScaleV = 1.0;
}

material::~material( void ){}

bool material::mattWorked = false, material::glossFacets = false, material::blurFacets = false, material::hairLamps = false, material::hairTips = false, material::farHair = false, material::lampsPass = false, material::fireOnce = false, material::flatFound = false, material::mattLives = false, material::longLives = false, material::lampStandIns = false, material::lampMovers = false;
bool mrt::lw::facetsBothEnds = false;		// (gpu/shared/facets.h)
double mrt::surf::mergeLimitSet = 25.0;		// (gpu/shared/surface.h WIDE)
bool material::reliefMirror = false, material::reliefGlass = false, material::reliefWax = false, material::reliefPoints = false, material::reliefPanes = false;

// true if the next word on this line is a number (it is not read)
static bool numberNext( std::istream& ins ){
	int c;
	while( ( c = ins.peek() ) == ' ' || c == '\t' || c == '\r' ) ins.get();
	return c != EOF && ( isdigit( c ) || c == '.' || c == '-' || c == '+' );
}

void material::read( std::istream& ins ){
	
	std::string cmd;               // Buffer to hold each command
	bool   seen_end_tag  = false;  // Stop reading at end of view block
								   // all of the features to work
	// Phong bools
	bool   seen_ambient = false;
	bool   seen_phong = false;

	// refraction bools
	bool   seen_extinct = false;
	bool   seen_refr_index = false;

	// tone shading bools
	bool	seen_b = false;
	bool	seen_y = false;
	bool	seen_alpha = false;
	bool	seen_beta = false;
	bool	seen_bands = false;
	bool	seen_thresh = false;
	std::vector<double> threshRead;

	//// initialize private data ////
	// init the material booleans
	bShadingOn = false;
	bToneShadingOn = false;
	bIsDielectric = false;
	bIsReflective = false;
	bIsTextureMapped = false;
	bHasEdges = false;
	bHasHatches = false;
	bHasStipple = false;
	bHasProcTex = false;
	bHasSubsurface = false;

	// init the material properties
	// mat color
	color = gmVector3();
	// phong shading
	phongExp = 1;
	specStrength = 1.0;
	ambient = gmVector3();
	// edges
	edgeColor = gmVector3(0.0, 0.0, 0.0);
	edgeWidth = 0.3;
	inkPixels = 0.0;
	inkCreaseCos = -2.0;
	inkDepth = 0.02;
	inkFrom2007 = false;
	edgeStyle2007 = false;
	// reflection/gloss
	reflectivity = gmVector3();
	gloss = 0.0;
	// refraction/blue
	blur = 0.0;
	refrExtinction = gmVector3();
	refrIndex = 0.0;
	abbe = 0.0;
	// tex mapping
	texMap = NULL;
	// tone shading
	toneParam_b = 0.5;
	toneParam_y = 0.5;
	toneParam_alpha = 0.25;
	toneParam_beta = 0.25;
	toneBands = 0;
	for( int i = 0; i < MAX_TONE_BANDS - 1; i++ ) toneThresh[i] = 0.0;
	bToneLit = bToneShadow = false;
	toneRimWidth = 0.0;
	toneRimColor = gmVector3( 0.25, 0.25, 0.25 );
	// subsurface scattering (off)
	sssRadius = gmVector3();
	sssStrength = 0.0;
	sssSamples = 16;
	sssWalk = true;
	sssIor = sssTurn = 0.0;
	sssMirror = false;
	// metal (off)
	metal = metal_params();
	// principled layers (off)
	layers = layer_params();
	// hair (off; begin_hair turns it on)
	hair = hair_params();
	cloth = cloth_params();
	// emission (off)
	emission = gmVector3();
	bHasEmission = false;
	// UV images (off)
	colorMap = normalMap = nullptr;
	normalStrength = 1.0;
	uvScaleU = uvScaleV = 1.0;
	///////////
		
	// Loop and read until we reach the end of the view construct
	while( !ins.eof() && !seen_end_tag ){
		
		//
		ins >> cmd;
		//
		
		// Skip a comment line; ignore input until end-of-line		
		if( cmd == "#" ){
			ins.ignore( std::numeric_limits<int>::max(), '\n' ); 
		}
		// Detect end of the block
		else if( cmd == this->end_tag() ){seen_end_tag = true; 	}
		
		// Read in commands
		else if( cmd == "color" ){			// color
			ins >> color;
			color.clamp(0.0, 1.0);
		}

		// ambient
		else if( cmd == "ambient" ){
			ins >> ambient;	
			seen_ambient = true; 
		}

		// phong
		else if( cmd == "phong" ){
			ins >> phongExp;	
			seen_phong = true;	
		}
		// specular strength: scales the specular term (default 1, 0 = matte)
		else if( cmd == "specular" ){
			ins >> specStrength;
		}

		// Edges ////
		else if( cmd == "edge_width" ){
			// edge width
			ins >> edgeWidth;

			if( edgeWidth > 0 ){
				//edgeWidth += 1;
				bHasEdges = true;
			}
		}
		// ink lines (mrt-72): width in pixels, crease angle, silhouette depth gap
		else if( cmd == "edge_pixels" ){
			ins >> inkPixels;
			if( !( inkPixels >= 0.0 ) ) inkPixels = 0.0;
		}
		else if( cmd == "edge_crease" ){
			double deg;
			ins >> deg;
			inkCreaseCos = deg > 0.0 && deg < 180.0 ? cos( deg * M_PI / 180.0 ) : -2.0;
		}
		else if( cmd == "edge_depth" ){
			ins >> inkDepth;
			if( !( inkDepth > 0.0 ) ) inkDepth = 0.02;
		}
		// mrt-96: `edge_style 2007` keeps the 2007 edges; `traced` (the default) draws
		//  `edge_color`/`edge_width` as ink lines
		else if( cmd == "edge_style" ){
			std::string v;
			ins >> v;
			if( v == "2007" ) edgeStyle2007 = true;
			else if( v == "traced" ) edgeStyle2007 = false;
			else std::cerr << "edge_style: 2007 or traced, not '" << v << "'" << std::endl;
		}
		else if( cmd == "edge_color" ){
			// edge color
			// get the color
			ins >> edgeColor;
			// set the edge bool
			bHasEdges = true;
		}
		////

		// Copperplate Engraving ////
		else if( cmd == "begin_hatch" ){
			if( hatches.read( ins ) )
				bHasHatches = true;
		}
		// Stippling (stipple_set.h) ////
		else if( cmd == "begin_stipple" ){
			if( stipple.read( ins ) )
				bHasStipple = true;
		}
		// Solid procedural texture (procedural_texture.h) ////
		else if( cmd == "begin_texture" ){
			procTex = procedural_texture();
			if( procTex.read( ins ) )
				bHasProcTex = true;
			if( procTex.endedMaterial() )
				seen_end_tag = true;
		}
		////

		// Tone shading params ////
		// banded (cel) tone shading (mrt-72)
		else if( cmd == "tone_bands" ){
			ins >> toneBands;
			if( toneBands < 2 ) toneBands = 2;
			if( toneBands > MAX_TONE_BANDS ) toneBands = MAX_TONE_BANDS;
			seen_bands = true;
		}
		else if( cmd == "tone_thresholds" ){
			// N - 1 rising values in (0, 1): the numbers on this line (checked below)
			threshRead.clear();
			while( numberNext( ins ) && threshRead.size() < MAX_TONE_BANDS ){
				double x;
				ins >> x;
				threshRead.push_back( x );
			}
			seen_thresh = true;
		}
		else if( cmd == "tone_lit" ){
			ins >> toneLit;
			bToneLit = true;
		}
		else if( cmd == "tone_shadow" ){
			ins >> toneShadow;
			bToneShadow = true;
		}
		else if( cmd == "tone_rim" ){
			// W [R G B]: the colour is optional (numbers following W on its line)
			ins >> toneRimWidth;
			gmVector3 rc = toneRimColor;
			int k = 0;
			while( k < 3 && numberNext( ins ) ) ins >> rc[k++];
			if( k == 3 ) toneRimColor = rc;
			else if( k > 0 ) std::cerr << "tone_rim: W, or W R G B; the colour is ignored" << std::endl;
		}
		else if( cmd == "b" ){
			ins >> toneParam_b;
			seen_b = true;
		}
		else if( cmd == "y" ){
			ins >> toneParam_y;
			seen_y = true;
		}
		else if( cmd == "alpha" ){
			ins >> toneParam_alpha;
			seen_alpha = true;
		}
		else if( cmd == "beta" ){
			ins >> toneParam_beta;
			seen_beta = true;
		}
		////

		// Reflectivity ////
		else if( cmd == "reflectivity" ){ 
			ins >> reflectivity;
			if( reflectivity.length() != 0 )
				bIsReflective = true;
		}
		else if( cmd == "gloss" ){ ins >> gloss; }
		////

		// Emission ////
		//  emission R G B   the surface glows with this radiance (any material):
		//   a light for the path integrator (hit by bounce rays, and sampled
		//   directly: path.cc). Whitted ignores it (`ambient` is its glow), so a
		//   scene can carry both and render as before under Whitted.
		else if( cmd == "emission" ){
			ins >> emission;
			if( !ins.fail() ){
				for( int c=0; c < 3; c++ ) emission[c] = std::max( emission[c], 0.0 );
				bHasEmission = emission[0] + emission[1] + emission[2] > 0.0;
			}
		}
		//  fluorescence ABSORB EMIT [YIELD [WIDTH]]   a dye (spectral.h): takes in
		//   light shorter than ABSORB nm, gives it out as a band at EMIT nm (WIDTH nm
		//   across, default 40), YIELD photons out per photon in (default 0.9).
		//   Path mode; Whitted shows the base `color` only.
		else if( cmd == "fluorescence" ){
			std::string rest;
			std::getline( ins, rest );
			std::istringstream ls( rest.substr( 0, rest.find( '#' ) ) );
			auto f = std::make_shared<spectral::Fluorescence>();
			ls >> f->absorbNm >> f->emitNm;
			const bool ok = !ls.fail();
			double y, w;
			if( ok && ( ls >> y ) ){ f->yield = y;  if( ls >> w ) f->widthNm = w; }
			if( !ok || f->absorbNm < spectral::LMIN || f->absorbNm > spectral::LMAX
					|| f->emitNm < spectral::LMIN || f->emitNm > spectral::LMAX
					|| !( f->yield >= 0.0 && f->yield <= 1.0 ) || !( f->widthNm > 0.0 ) )
				std::cerr << "material: 'fluorescence ABSORB EMIT [YIELD [WIDTH]]' needs wavelengths from 300"
					" to 830 nm, a yield from 0 to 1 and a positive width; ignored" << std::endl;
			else{
				f->build();
				fluor = f;
			}
		}
		//  reflectance L1 R1 L2 R2 ...   a reflectance spectrum (spectral.h): pairs
		//   of wavelength (nm, increasing) and reflectance (0 to 1) on one line,
		//   linear between them and flat past the ends. It takes the place of
		//   `color` in path mode; `color` becomes its colour under daylight (sRGB
		//   encoded, as written colours are), which Whitted and the denoiser use.
		else if( cmd == "reflectance" ){
			std::string rest, err;
			std::getline( ins, rest );
			std::istringstream ls( rest.substr( 0, rest.find( '#' ) ) );
			std::vector<double> l, v;
			double a, b;
			while( ls >> a >> b ){ l.push_back( a );  v.push_back( b ); }
			auto c = spectral::fromPoints( l.data(), v.data(), (int)l.size(), err );
			if( !c )
				std::cerr << "material: 'reflectance L1 R1 L2 R2 ...' " << err << "; ignored" << std::endl;
			else
				setReflectance( c );
		}
		//  pigment C R G B   (repeat it) mix paints: concentration C of a paint whose
		//   own colour is R G B (sRGB, as written colours are), mixed by Kubelka-Munk
		//   per wavelength (spectral.h). The mix is the surface's reflectance, as
		//   with `reflectance`: blue and yellow make green.
		else if( cmd == "pigment" ){
			double c;
			gmVector3 rgb;
			ins >> c >> rgb;
			if( !ins.fail() ){
				if( !( c > 0.0 ) )
					std::cerr << "material: 'pigment C R G B' needs C > 0; ignored" << std::endl;
				else{
					for( int k = 0; k < 3; k++ ){		// sRGB -> linear
						const double v = std::min( 1.0, std::max( 0.0, rgb[k] ) );
						rgb[k] = v <= 0.04045 ? v / 12.92 : pow( ( v + 0.055 ) / 1.055, 2.4 );
					}
					paintWeight.push_back( c );
					paintRGB.push_back( rgb );
					setReflectance( spectral::mixPaints( paintWeight.data(), paintRGB.data(), (int)paintWeight.size() ) );
				}
			}
		}
		//  absorption water M | didymium D | L1 A1 L2 A2 ...   light absorbed inside
		//   a glass or liquid by wavelength (spectral.h; Beer-Lambert, per scene
		//   unit). Path mode; with refract_extinct both apply.
		else if( cmd == "absorption" ){
			std::string rest, err, name;
			std::getline( ins, rest );
			std::istringstream ls( rest.substr( 0, rest.find( '#' ) ) );
			std::shared_ptr<spectral::Curve> c;
			if( ( ls >> name ) && ( name == "water" || name == "didymium" ) ){
				double x = 0.0;
				ls >> x;
				c = spectral::absorptionPreset( name, x, err );
			}
			else{
				std::istringstream ls2( rest.substr( 0, rest.find( '#' ) ) );
				std::vector<double> l, v;
				double a, b;
				while( ls2 >> a >> b ){ l.push_back( a );  v.push_back( b ); }
				c = spectral::fromPoints( l.data(), v.data(), (int)l.size(), err );
			}
			if( !c )
				std::cerr << "material: 'absorption' " << err << "; ignored" << std::endl;
			else
				absorb = c;
		}
		////

		// Refractivity ////
		else if( cmd == "refract_extinct" ){
			// get the extinction coeffs
			gmVector3 coeffs;
			ins >> coeffs;

			// calculate the natural log as an optim. for ..
			//  k_r = exp( -log( a_r ) * t );
      		//  k_g = exp( -log( a_g ) * t );
			//  k_b = exp( -log( a_b ) * t );
			refrExtinction[0] = -log( coeffs[0] );
			refrExtinction[1] = -log( coeffs[1] );
			refrExtinction[2] = -log( coeffs[2] );

			//
			seen_extinct=true;	
		}
		else if( cmd == "refract_index" ){
			ins >> refrIndex;
			seen_refr_index = !ins.fail();	// no value: stay non-refractive (see recoverBadNumber)
		}
		else if( cmd == "blur" ){ ins >> blur; }
		// dispersion ABBE: the index depends on the wavelength (spectrum.h); refract_index
		//  is then n_d, the index at 587.6 nm. 0 = off. Path mode only (Whitted ignores it).
		else if( cmd == "dispersion" ){
			double v = 0.0;
			ins >> v;
			if( !ins.fail() ){
				if( v < 0.0 || ( v > 0.0 && v < 5.0 ) )
					std::cerr << "material: 'dispersion " << v << "' (an Abbe number: about 20 for dense"
						" flint glass to 90 for fluorite) is out of range; dispersion off" << std::endl;
				else
					abbe = v;
			}
		}
		////

		// Subsurface scattering ////
		//  subsurface R G B  radius  strength
		//   R G B     per-channel scatter distance (multiplies radius): red
		//             travels further in marble and skin, e.g. 1 .6 .4
		//   radius    the profile width d in scene units (Christensen-Burley)
		//   strength  0..1, the share of the diffuse that scatters
		//  subsurface_samples N   probe rays (profile) or walks (random walk) per
		//             shading point in Whitted (default 16)
		//  subsurface_method random_walk | profile
		//             random_walk (default): light walks through the inside of the
		//             closed surface and leaves where it meets it again (thin parts
		//             glow through; Scene::sssWalk). profile: the Christensen-Burley
		//             diffusion profile, a faster fitted blur (Scene::calcSubsurface)
		//  subsurface_mirror on|off   (default off) the inside of the surface mirrors a
		//             share of the walk's light back (gpu/shared/sss_walk.h). For new, thick
		//             bodies: a thin wall passes less light with it and takes another
		//             colour, so a scene matched by eye without it needs new numbers
		//  subsurface_ior N       the index it mirrors by; 1: not at all. Without it skin's
		//             skin_ior, else 1.5, which is also what the plain highlight's 4 %
		//             outside belong to
		else if( cmd == "subsurface" ){
			gmVector3 rgb;
			double radius = 0.0, strength = 0.0;
			ins >> rgb >> radius >> strength;
			if( ins.fail() || radius <= 0.0 || strength <= 0.0 ){
				std::cerr << "material: 'subsurface R G B radius strength' needs radius > 0"
					" and strength > 0; subsurface off" << std::endl;
				if( ins.fail() && !ins.eof() ) ins.clear();
			}
			else{
				for( int c=0; c < 3; c++ )
					sssRadius[c] = std::max( rgb[c], 1e-3 ) * radius;
				sssStrength = std::min( strength, 1.0 );
				bHasSubsurface = true;
			}
		}
		else if( cmd == "subsurface_samples" ){
			ins >> sssSamples;
			if( ins.fail() ){
				// a word where the number belongs used to stall the parse forever
				std::cerr << "material: 'subsurface_samples N' needs a number; using 16" << std::endl;
				if( !ins.eof() ) ins.clear();
				sssSamples = 16;
			}
			if( sssSamples < 1 ) sssSamples = 1;
			if( sssSamples > 1024 ) sssSamples = 1024;
		}
		else if( cmd == "subsurface_method" ){
			std::string how;
			ins >> how;
			if( how == "random_walk" ) sssWalk = true;
			else if( how == "profile" ) sssWalk = false;
			else{
				std::cerr << "material: 'subsurface_method " << how << "' is not random_walk"
					" or profile; using random_walk" << std::endl;
				if( ins.fail() && !ins.eof() ) ins.clear();
				sssWalk = true;
			}
		}
		else if( cmd == "subsurface_mirror" ){
			std::string how;
			ins >> how;
			if( how == "on" ) sssMirror = true;
			else if( how == "off" ) sssMirror = false;
			else{
				std::cerr << "material: 'subsurface_mirror " << how << "' is not on or off; ignored" << std::endl;
				if( ins.fail() && !ins.eof() ) ins.clear();
			}
		}
		else if( cmd == "subsurface_ior" ){
			double n = 0.0;
			ins >> n;
			if( ins.fail() || !( n >= 1.0 && n <= 4.0 ) ){		// (4: germanium; nothing that light walks through has more)
				std::cerr << "material: 'subsurface_ior N' needs an index from 1 to 4; ignored" << std::endl;
				if( ins.fail() && !ins.eof() ) ins.clear();
			}
			else sssIor = n;
		}
		////

		// Physically based metal (microfacet.h) ////
		else if( metal.read( cmd, ins ) ){}

		// Principled layers: plastic, clearcoat, sheen (principled.h) ////
		else if( layers.read( cmd, ins ) ){}

		// Skin: two highlight lobes and fuzz over the subsurface walk (skin.h) ////
		else if( skin.read( cmd, ins ) ){}

		// A thin sheet of cloth that lets light through (cloth.h) ////
		else if( cloth.read( cmd, ins ) ){}

		// Hair fibres: eumelanin, hair_color, hair_roughness... (hair_bsdf.h) ////
		else if( hair.read( cmd, ins ) ){}

		// Thin-film iridescence, thin-walled glass (thin_film.h) ////
		else if( film.read( cmd, ins ) ){}
		// acoustic absorption and scattering (acoustics.h)
		else if( acoustic.read( cmd, ins ) ){}

		// UV-mapped images (image_texture.h; meshes with texture coordinates) ////
		//  The rest of the line holds the arguments, so `strength` can be left out.
		else if( cmd == "bump_roughness" ){
			std::string w;
			ins >> w;
			if( w == "on" || w == "off" ) bumpRough = w == "on";
			else std::cerr << "material: 'bump_roughness on|off'; ignored" << std::endl;
		}
		else if( cmd == "texture_map" || cmd == "normal_map" || cmd == "uv_scale"
				|| cmd == "roughness_map" || cmd == "specular_map" ){
			std::string rest;
			std::getline( ins, rest );
			std::istringstream ls( rest );
			if( cmd == "uv_scale" ){
				double su = 0.0, sv = 0.0;
				ls >> su;
				if( !( ls >> sv ) ) sv = su;
				if( su > 0.0 && sv > 0.0 ){ uvScaleU = su; uvScaleV = sv; }
				else std::cerr << "material: 'uv_scale SU [SV]' needs positive numbers; ignored" << std::endl;
			}
			else{
				std::string path, word;
				ls >> path;
				if( path.size() >= 2 && path.front() == '"' && path.back() == '"' )
					path = path.substr( 1, path.size() - 2 );
				double strength = 1.0;
				while( ls >> word ){
					if( word == "strength" && cmd == "normal_map" ) ls >> strength;
					else if( word == "#" ) break;
					else std::cerr << "material: '" << cmd << "': unknown word '" << word << "'; ignored" << std::endl;
				}
				if( path.empty() )
					std::cerr << "material: '" << cmd << " FILE' needs a file; ignored" << std::endl;
				else if( cmd == "texture_map" )
					colorMap = image_texture::load( path );
				else if( cmd == "roughness_map" )
					roughMap = image_texture::load( path );
				else if( cmd == "specular_map" )
					specMap = image_texture::load( path );
				else{
					normalMap = image_texture::load( path );
					normalStrength = strength;
				}
			}
		}

		// Texture Maps ////
		else if( cmd == "texture" ){

			////
			// This supports .ppm only
			/////

			// a path var to the texture
			std::string texPath;
			
			// read-in the texture path
			ins >> texPath;

			if( texPath[0] != '\0' ){

				// open the file
				std::ifstream texIn;

				// remove quotation marks from the path
				//  (I guess this means no spaces allowed)
				if(texPath[0] == '\"'){
					texPath = strtok(&texPath[1], "\"");
				}

				filestamp::of( texPath );		// noted, so mray --sequence sees it change
				texIn.open(texPath.data(), std::ifstream::in);

				// if successful, read the plain (P3) PPM: "P3", width, height, maxval,
				//  then R G B per texel, '#' comments allowed in the header. The 2007
				//  reader skipped the "P3" line and never read the maxval, so the maxval
				//  became texel 0's red and every (R,G,B) shifted to (B,R,G) (audit #10)
				////
				if( texIn.is_open() ){
					auto token = [&]( std::string& t ){
						while( texIn >> t ){
							if( t[0] != '#' ) return true;
							texIn.ignore( std::numeric_limits<int>::max(), '\n' );
						}
						return false;
					};
					std::string magic, ws, hs, ms;
					int w = 0, h = 0;
					double maxval = 0.0;
					if( !token( magic ) || magic != "P3" )
						filestamp::miss( texPath, "texture: not a plain PPM (P3); got \"" + magic + "\"" );
					else if( !token( ws ) || !token( hs ) || !token( ms )
							|| ( w = atoi( ws.c_str() ) ) <= 0 || ( h = atoi( hs.c_str() ) ) <= 0
							|| ( maxval = atof( ms.c_str() ) ) <= 0.0 )
						filestamp::miss( texPath, "texture: bad PPM header (" + ws + " " + hs + " " + ms + ")" );
					else{
						std::vector<gmVector3> px( (size_t)w * h );
						bool ok = true;
						for( size_t i = 0; ok && i < px.size(); i++ )
							for( int c = 0; c < 3; c++ ){
								double x;
								if( !( texIn >> x ) ){ ok = false;  break; }
								px[i][c] = x / maxval;
							}
						if( !ok )
							filestamp::miss( texPath, "texture: truncated (" + std::to_string( w ) + "x" + std::to_string( h ) + " texels expected)" );
						else{
							texWidth = w;  texHeight = h;
							texOwner.reset( new gmVector3[px.size()] );
							texMap = texOwner.get();
							std::copy( px.begin(), px.end(), texMap );
							// indicate a successful texture load
							bIsTextureMapped = true;
						}
					}
				}
				else
					filestamp::miss( texPath, "texture: cannot open it" );

				// close that shit
				texIn.close();
			}
		}

		// a missing/bad number (`refract_index` with no value) used to spin here forever
		recoverBadNumber( ins, "begin_material", cmd );
	}

	//  turn features on depending on if the proper	 //
	//   input values are provided.					 //
	
	// Use Phong Shading?
	if( seen_ambient && seen_phong )
		bShadingOn = true;

	// Use Tone Shading for the diffuse component?
	if( seen_b && seen_y && seen_alpha && seen_beta )
		bToneShadingOn = true;

	// banded tone (mrt-72): `tone_bands` turns tone shading on by itself; the tone
	//  parameters not given take the cel defaults (no blue or yellow; the shadow is
	//  half the colour, the lit band the colour itself)
	if( seen_bands ){
		if( !seen_b ) toneParam_b = 0.0;
		if( !seen_y ) toneParam_y = 0.0;
		if( !seen_alpha ) toneParam_alpha = 0.5;
		if( !seen_beta ) toneParam_beta = 1.0;
		bToneShadingOn = true;
		// tone_thresholds: N - 1 values rising in (0, 1), else even steps
		bool ok = seen_thresh && (int)threshRead.size() == toneBands - 1;
		for( size_t i = 0; ok && i < threshRead.size(); i++ )
			ok = threshRead[i] > 0.0 && threshRead[i] < 1.0 && ( i == 0 || threshRead[i] > threshRead[i - 1] );
		if( seen_thresh && !ok )
			std::cerr << "tone_thresholds: needs " << toneBands - 1 << " values rising in (0, 1); using even steps" << std::endl;
		for( int i = 0; i < toneBands - 1; i++ )
			toneThresh[i] = ok ? threshRead[i] : ( i + 1.0 ) / toneBands;
	}
	else
		toneRimWidth = 0.0;		// the rim belongs to the banded tone

	// ink lines replace the 2007 edges (no sphere test, no polygon shell)
	if( inkPixels > 0.0 )
		bHasEdges = false;
	// mrt-96 (traced audit #13): the 2007 edges are ink lines too, the ray stencil per
	//  camera sample (Choudhury & Parker 2009) instead of the sphere's |E.N| < width
	//  test and the polygon's pushed-out shell. edge_width has no pixel meaning (a
	//  cosine on spheres, a distance on polygons), so the lines take INK_PIXELS_2007;
	//  silhouettes only, as the 2007 edges were. The material stays NPR-shaded
	//  (hasNprEdges), as `edge_pixels` alone is not; meshes get the lines too.
	else if( bHasEdges && !edgeStyle2007 ){
		inkPixels = INK_PIXELS_2007;
		inkFrom2007 = true;
		bHasEdges = false;
	}

	// smoother than the rough lobe is good for: a perfect mirror, clear glass (microfacet.h SMOOTH)
	if( gloss > 0.0 && ggx::glossAlpha( gloss ) < ggx::SMOOTH ) gloss = 0.0;
	if( blur > 0.0 && ggx::blurAlpha( blur, getRefractIndex() ) < ggx::SMOOTH ) blur = 0.0;

	// Is this material Refractive?
	if( seen_extinct && seen_refr_index )
		bIsDielectric = true;

	// the sheen's table: from its alpha alone
	if( layers.sheen > 0.0 ){
		static TableCache<std::vector<double>> sheens;
		layers.sheenE = sheens.get( layers.sheenAlpha, 0.0, [&]{ layers.finish();  return layers.sheenE; } );
	}
	else layers.finish();
	// the Phong highlight's GGX lobe (mrt-97, microfacet.h)
	specAlpha = ggx::phongAlpha( phongExp );
	// mrt-194 (skin.h): skin's words win over the layers', metal's, glass's, a mirror's
	if( skin.on ){
		if( metal.on || layers.plastic || layers.coat > 0.0 || bIsDielectric || bIsReflective || hair.on )
			std::cerr << "material: `skin` with metal / plastic / clearcoat / refraction / reflect / hair words: those are ignored" << std::endl;
		metal.on = false;  layers.plastic = false;  layers.coat = 0.0;
		bIsDielectric = false;  bIsReflective = false;  hair.on = false;
		bShadingOn = true;
		specAlpha = skin.a1;
	}
	// mrt-194 (cloth.h): a sheet of cloth is matt on both sides and nothing else (but a dye with `--cloth-dye on`, mrt-202)
	if( cloth.on ){
		if( skin.on || metal.on || layers.on() || bIsDielectric || bIsReflective || hair.on || bHasSubsurface
			|| ( fluor && !clothDye ) || roughMap || specMap || bumpRough )
			std::cerr << "material: `cloth` with skin / metal / plastic / clearcoat / sheen / refraction / reflect / hair / subsurface " << ( clothDye ? "" : "/ fluorescence " ) << "/ roughness_map / specular_map / bump_roughness words: those are ignored" << std::endl;
		skin.on = false;  metal.on = false;  layers = layer_params();  layers.finish();
		bIsDielectric = false;  bIsReflective = false;  hair.on = false;  bHasSubsurface = false;  sssMirror = false;  sssIor = 0.0;
		if( !clothDye ) fluor = nullptr;
		roughMap = specMap = nullptr;  bumpRough = false;
		specStrength = 0.0;  sssStrength = 0.0;
		bShadingOn = true;
	}
	if( sssMirror && bHasSubsurface && sssWalk ) sssTurn = mrt::sssw::turnShare( sssIor > 0.0 ? sssIor : skin.on ? skin.ior : 1.5 );
	else if( sssMirror ) std::cerr << "material: subsurface_mirror needs `subsurface` and its random walk; ignored" << std::endl;
	else if( sssIor > 0.0 ) std::cerr << "material: subsurface_ior needs `subsurface_mirror on`; ignored" << std::endl;
	if( bumpRough && !normalMap ){
		std::cerr << "material: bump_roughness needs a normal_map; ignored" << std::endl;
		bumpRough = false;
	}
	slopeMap = bumpRough ? image_texture::slopeMoments( normalMap ) : nullptr;
	if( specStrength > 0.0 ){
		static TableCache<HighlightTable> highlights;
		const double f0 = lobeF0();
		const HighlightTable& t = highlights.get( f0, specAlpha, [&]{
			HighlightTable n;
			ggx::tabulateAlbedo( f0, specAlpha, n.E, n.Eavg );
			return n;
		} );
		std::copy( t.E, t.E + ggx::SPEC_E_N, specE );
		specEavg = t.Eavg;
	}
	// what a clear skin over a matt body lets through, one table for an index (gpu/shared/layered_walk.h). Read where the body is worked
	//  out, and by `seen_color`, whose colour comes from them either way
	if( ( mattWorked || layers.seen ) && !metal.on && ( layers.plastic || layers.coat > 0.0 ) ){
		static TableCache<skin::Table> skins;
		auto through = [&]( double ior ){ return &skins.get( ior, 0.0, [&]{
			skin::Table n;
			std::vector<std::thread> rows;		// (0.25 s of one core for a table; a film's scene had 18 indices)
			for( int j = 0; j < skin::Table::NR; j++ )
				rows.emplace_back( [&n, ior, j]{ n.Eavg[j] = mrt::lw::tabulateThrough( ior, mrt::lw::throughAlpha( j ), n.E[j] ); } );
			for( std::thread& t : rows ) t.join();
			return n;
		} ); };
		if( layers.coat > 0.0 ) coatThrough = through( 1.5 );
		if( layers.plastic ) plasticThrough = through( layers.ior );
	}
	// the lobes' table by roughness (skin.h): skin, or a highlight that changes over the surface
	if( !metal.on && !isLayered() && ( skin.on || ( specStrength > 0.0 && ( roughMap || slopeMap ) ) ) ){
		static TableCache<skin::Table> lobeTables;
		const double f0 = lobeF0();
		lobeTable = &lobeTables.get( f0, 0.0, [&]{ skin::Table n;  n.fill( f0 );  return n; } );
	}
}

gmVector3 material::getColor(double x, double y){

	// the nearest texel: texel i covers [i/W, (i+1)/W), its centre at (i + 1/2)/W.
	//  (It was (int)(x (W-1)), so the last texel showed only at x = 1 exactly.)
	//  x wraps (a sphere's u runs 0.5 .. 1.5, which used to read into the next row,
	//  and past the array on the last one); y clamps. GPU: legacyTexel (gpu/shared/texture.h)
	x -= floor( x );
	const int mappedX = std::min( texWidth - 1, std::max( 0, (int)floor( x * texWidth ) ) ),
		mappedY = std::min( texHeight - 1, std::max( 0, (int)floor( y * texHeight ) ) );

	return texMap[mappedX + (mappedY*texWidth)];
}

// a reflectance spectrum for the surface (`reflectance`, `pigment`): `color`
//  becomes its colour under daylight, sRGB encoded as written colours are
void material::setReflectance( std::shared_ptr<spectral::Curve> c ){
	if( !c ) return;
	refl = c;
	spectral::Curve t;
	for( int i = 0; i < spectral::N; i++ ) t.v[i] = c->v[i] * spectral::reference().white.v[i];
	const gmVector3 lin = spectral::rgbOf( t );
	for( int k = 0; k < 3; k++ ){
		const double x = std::min( 1.0, std::max( 0.0, lin[k] ) );
		color[k] = x <= 0.0031308 ? 12.92 * x : 1.055 * pow( x, 1.0 / 2.4 ) - 0.055;
	}
}
