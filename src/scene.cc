// *************************************************************************
//    file: scene.cpp
//  author: Alex Morais
// purpose: Scene class to store all objects in the scene and lights
// created: 1-24-2007
// *************************************************************************

//#include "functions.h"
#include "scene.h"
#include "surfaces.h"
#include "mesh.h"
#include "hair.h"
#include "displace.h"
#include "surface_pool.h"
#include "env.h"		// whole types: freeContents() deletes them
#include "photon.h"
#include "functions.h"
#include <gmMat4.h>
#include "input_line.h"
#include "spectrum.h"
#include "sampler.h"
#include "texfilter.h"
#include "gpu/shared/sss_walk.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
//#include <math.h>

using namespace std;
namespace sssw = mrt::sssw;

///////////// Light /////////////////
Light::Light(){}
Light::~Light(){}

/*
void Light::setVector( gmVector3 vec ){
	if( identity == DIR_LIGHT )
		direction = vec;
	else if( identity == POS_LIGHT )
		position = vec;
}
*/

gmVector3 Light::getVector( void ){

	if( identity == DIR_LIGHT )
		return direction;	
	else
		return position;
}


void Light::setColor( gmVector3 col ){
	color = col;
}

gmVector3 Light::getColor( void ){
	return color;
}

// one warning per scene line for words the light block does not know
static void warnLight( const std::string& what ){
	static int lastLine = -1;
	int line = sceneInputLine();
	if( line == lastLine && line > 0 )
		return;
	lastLine = line;
	cerr << "warning: scene line " << line << ": begin_light: " << what << endl;
}

void Light::read( std::istream& ins ){
		
	std::string cmd;        // Buffer to hold each command
	bool   seen_end_tag  = false; // Stop reading at end of view block
	int    samples = 0;            // shadow_samples; 0 = default
	double spotAngle = 0.0, spotFalloff = 0.0;	// degrees; 0 = not a spot
	bool   haveSpotDir = false;
	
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
		else if( cmd == this->end_tag() ){
			seen_end_tag = true; 
		}
		else if( cmd == "position" ){
			ins >> position;
			identity = POS_LIGHT;
		}
		else if( cmd == "direction" ){
			ins >> direction;
			identity = DIR_LIGHT;
		}
		// Read in commands
		else if( cmd == "color" ){			// color
			ins >> color;
		}
		// a fire's light: the colour of a blackbody at K kelvin (largest channel 1;
		//  spectrum.h) times S. Matches a volume's `temperature` (volume.h)
		else if( cmd == "blackbody" ){
			double K, S;
			ins >> K >> S;
			if( !ins.fail() )
				color = spectrum::blackbodyRGB( K ) * S;
		}
		// a lamp with a real spectrum (spectral.h): `color` scales it
		else if( cmd == "spectrum" ){
			std::string name, err;
			ins >> name;
			double K = 0.0;
			if( name == "blackbody" ) ins >> K;
			if( !ins.fail() ){
				spd = spectral::lamp( name, K, err );
				if( !spd ) warnLight( err + "; ignored" );
			}
		}
		else if( cmd == "radius" ){
			ins >> radius;
			shape = radius > 0.0 ? SPHERE : POINT;
		}
		else if( cmd == "size" ){
			ins >> width >> height;
			shape = ( width > 0.0 || height > 0.0 ) ? RECT : POINT;
		}
		else if( cmd == "normal" ){
			ins >> normal;
		}
		// the light's strength in the path tracer (scene.h): watts, or ...
		else if( cmd == "power" ){
			ins >> power;
			if( ins.fail() ) power = -1.0;		// (>> leaves 0 after a word: not a strength)
			else if( !( power >= 0.0 ) ){
				warnLight( "power must not be negative; ignored" );
				power = -1.0;
			}
		}
		//  ... `color` is what it gives D away, falling off as 1 / d^2
		else if( cmd == "falloff" ){
			ins >> falloffDist;
			falloffDist = std::max( 0.0, falloffDist );
		}
		else if( cmd == "shadow_samples" ){
			ins >> samples;
		}
		// `geometry off`: the old sampled-only light (scene.h, mrt-86)
		else if( cmd == "geometry" ){
			std::string v;
			ins >> v;
			if( v == "on" )			geometryOpt = 1;
			else if( v == "off" )	geometryOpt = 0;
			else warnLight( "geometry: on or off, not '" + v + "'; ignored" );
		}
		// a spotlight: the cone's axis, half-angle and soft edge (degrees)
		else if( cmd == "spot_direction" ){
			ins >> spotDir;
			haveSpotDir = true;
		}
		else if( cmd == "spot_angle" ){
			ins >> spotAngle;
		}
		else if( cmd == "spot_falloff" ){
			ins >> spotFalloff;
		}
		else
			warnLight( "unknown token '" + cmd + "' ignored" );

		// a word where a number belongs (`radius abc`) leaves the stream
		//  failed, and the loop used to spin on it forever
		if( ins.fail() && !ins.eof() ){
			warnLight( "bad number after '" + cmd + "'; rest of the light block skipped" );
			ins.clear();
			std::string skip;
			while( ins >> skip && skip != this->end_tag() ) {}
			seen_end_tag = true;
		}
	}

	line = sceneInputLine();
	base = color;
	if( spd ){
		const gmVector3 rgb = spectral::rgbOf( *spd );
		color = gmVector3( base[0] * rgb[0], base[1] * rgb[1], base[2] * rgb[2] );
	}
	if( identity == DIR_LIGHT && ( power >= 0.0 || falloffDist > 0.0 ) ){
		warnLight( "a directional light has no power or falloff; ignored" );
		power = -1.0;
		falloffDist = 0.0;
	}
	if( power >= 0.0 && falloffDist > 0.0 )
		warnLight( "power and falloff both given; the path tracer uses power" );
	if( shape != POINT && identity != POS_LIGHT ){
		warnLight( "radius/size need a position light; ignored" );
		shape = POINT;
	}
	if( shape == RECT && !( width > 0.0 && height > 0.0 ) )
		warnLight( "size needs two positive numbers; this light has no area and gives no light" );
	if( shape == RECT ){
		if( normal.length() <= gmEPSILON )
			normal = gmVector3( 0, -1, 0 );
		normal.normalize();
		// edges: any two unit vectors perpendicular to the normal
		gmVector3 ref = fabs( normal[1] ) < 0.9 ? gmVector3( 0, 1, 0 ) : gmVector3( 1, 0, 0 );
		rectU = cross( ref, normal );
		rectU.normalize();
		rectV = cross( normal, rectU );
	}
	if( spotAngle > 0.0 ){
		if( identity != POS_LIGHT )
			warnLight( "spot_angle needs a position light; ignored" );
		else{
			// a rectangle's cone is about its normal unless spot_direction says otherwise
			if( !haveSpotDir && shape == RECT ) spotDir = normal;
			if( spotDir.length() <= gmEPSILON ) spotDir = gmVector3( 0, -1, 0 );
			spotDir.normalize();
			const double outer = std::min( 179.0, spotAngle ) * M_PI / 180.0;
			const double inner = std::max( 0.0, std::min( 179.0, spotAngle ) - std::max( 0.0, spotFalloff ) ) * M_PI / 180.0;
			spotCosOuter = cos( outer );
			spotCosInner = std::max( cos( inner ), spotCosOuter + 1e-9 );
			isSpot = true;
		}
	}
	if( shape == POINT )
		grid = 1;		// one ray hits a point light: extra samples would only cost
	else{
		if( samples <= 0 )
			samples = 16;
		if( samples > 1024 ){
			warnLight( "shadow_samples capped at 1024" );
			samples = 1024;
		}
		grid = std::max( 1, (int)lround( sqrt( (double)samples ) ) );
	}
}

// traced geometry or not, and the light's strength (scene.h, mrt-86, mrt-164)
bool Light::prepare( const gmVector3& coi, bool path, double& oldPower ){
	traced = isArea() && geometryOpt != 0 && sampleArea() > 1e-12;
	gmVector3 w = coi - position;
	double coiD2 = dot( w, w );
	if( coiD2 <= 1e-12 ) coiD2 = 1.0;		// the light sits on the coi: 1 unit
	refD2 = falloffDist > 0.0 ? falloffDist * falloffDist : coiD2;
	if( !path || identity == DIR_LIGHT ) return true;
	if( isArea() && geometryOpt == 0 ) return true;		// the old invisible light, as it was
	if( power >= 0.0 )
		refD2 = std::max( 1e-20, power * refFromPower() );	// (0 would divide by 0)
	else if( !( falloffDist > 0.0 ) ){
		oldPower = coiD2 / refFromPower();
		return false;
	}
	return true;
}

// The flux of a light with refD2 = 1 and colour 1 is pi K: K = 4 pi for a point or a
//  sphere (every direction gets the same intensity pi), pi for a rectangle (its cosine),
//  and for a spot the integral of its share of the light over the directions, times the
//  cosine for a rectangle.
double Light::refFromPower( void ){
	const bool rect = shape == RECT;
	double K = rect ? M_PI : 4.0 * M_PI;
	if( isSpot && !rect )
		// the edge is a smoothstep in the cosine, 1/2 on average (as pbrt-v4's spot)
		K = 2.0 * M_PI * ( ( 1.0 - spotCosInner ) + 0.5 * ( spotCosInner - spotCosOuter ) );
	else if( isSpot ){
		// the cone may lean away from the normal: a midpoint sum over its directions
		const int NC = 512, NP = 256;
		gmVector3 a = cross( spotDir, fabs( spotDir[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 ) );
		a.normalize();
		const gmVector3 b = cross( spotDir, a );
		K = 0.0;
		for( int i = 0; i < NC; i++ ){
			const double c = spotCosOuter + ( 1.0 - spotCosOuter ) * ( i + 0.5 ) / NC, s = sqrt( std::max( 0.0, 1.0 - c * c ) );
			const double x = std::min( 1.0, ( c - spotCosOuter ) / ( spotCosInner - spotCosOuter ) );
			for( int j = 0; j < NP; j++ ){
				const double ph = 2.0 * M_PI * ( j + 0.5 ) / NP;
				const double cn = dot( normal, spotDir * c + a * ( s * cos( ph ) ) + b * ( s * sin( ph ) ) );
				if( cn > 0.0 ) K += cn * x * x * ( 3.0 - 2.0 * x );
			}
		}
		K *= 2.0 * M_PI * ( 1.0 - spotCosOuter ) / ( (double)NC * NP );
	}
	return 1.0 / ( M_PI * std::max( K, 1e-12 ) );
}

gmVector3 Light::surfacePoint( double u, double v, gmVector3& n, double& area ){
	if( shape == RECT ){
		n = normal;
		area = width * height;
		return position + rectU * ( ( u - 0.5 ) * width ) + rectV * ( ( v - 0.5 ) * height );
	}
	double z = 1.0 - 2.0 * u, rr = sqrt( std::max( 0.0, 1.0 - z * z ) ), ph = 2.0 * M_PI * v;
	n = gmVector3( rr * cos( ph ), rr * sin( ph ), z );
	area = 4.0 * M_PI * radius * radius;
	return position + n * radius;
}

// the ray o + t d (d unit) against the traced shape, nearest t in (t0, t1)
bool Light::intersect( const gmVector3& o, const gmVector3& d, double t0, double t1,
		double& t, bool& front ){
	if( !traced ) return false;
	if( shape == RECT ){
		double denom = dot( d, normal );
		// a ray (nearly) in the panel's plane does not hit it: such a ray from a point
		//  on that plane would otherwise shadow it with itself (GPU floats: garbage t)
		if( fabs( denom ) < 1e-6 ) return false;
		t = dot( position - o, normal ) / denom;
		if( !( t > t0 && t < t1 ) ) return false;
		gmVector3 q = o + d * t - position;
		if( fabs( dot( q, rectU ) ) > 0.5 * width || fabs( dot( q, rectV ) ) > 0.5 * height )
			return false;
		front = denom < 0.0;		// the ray comes from the normal's side
		return true;
	}
	// sphere: |o + t d - c|^2 = r^2 (pbrt-v4 Sphere::BasicIntersect, in doubles)
	gmVector3 oc = o - position;
	double b = dot( oc, d ), c = dot( oc, oc ) - radius * radius;
	double disc = b * b - c;
	if( disc < 0.0 ) return false;
	double sq = sqrt( disc );
	double tn = -b - sq, tf = -b + sq;
	if( tn > t0 && tn < t1 ) t = tn;
	else if( tf > t0 && tf < t1 ) t = tf;
	else return false;
	front = c > 0.0;		// from outside; the inside is black
	return true;
}

// Point k (0..grid^2-1) of a stratified grid over the light: one jittered point
// in each cell of [0,1]^2, mapped onto the light. An untraced sphere light is
// sampled as the disc through its centre facing p (the sphere's silhouette,
// seen from p); a traced one by the cone of directions to it (pointAt).
gmVector3 Light::samplePoint( const gmVector3& p, int k ){
	double u = ( k % grid + randDouble() ) / grid,
		   v = ( k / grid + randDouble() ) / grid;
	return pointAt( p, u, v );
}

gmVector3 Light::pointAt( const gmVector3& p, double u, double v ){
	if( shape == RECT )
		return position + rectU * ( ( u - 0.5 ) * width ) + rectV * ( ( v - 0.5 ) * height );

	// SPHERE: a disc of the sphere's radius perpendicular to p -> centre
	gmVector3 w = position - p;
	double len = w.length();
	if( len <= gmEPSILON )
		return position;
	w = w / len;
	gmVector3 ref = fabs( w[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 );
	gmVector3 a = cross( ref, w );
	a.normalize();
	gmVector3 b = cross( w, a );
	if( traced ){
		if( len <= radius ){
			// p inside: uniform on the whole sphere (pdfToward converts the area density)
			double z = 1.0 - 2.0 * u, rr = sqrt( std::max( 0.0, 1.0 - z * z ) ), ph = 2.0 * M_PI * v;
			return position + ( gmVector3( 1, 0, 0 ) * ( rr * cos( ph ) ) + gmVector3( 0, 1, 0 ) * ( rr * sin( ph ) )
				+ gmVector3( 0, 0, 1 ) * z ) * radius;
		}
		// uniform in the cone of directions from p to the sphere, then the point it
		//  reaches on the near side (pbrt-v4 Sphere::Sample(ctx, u), section 6.2.4)
		double sin2Max = radius * radius / ( len * len ), sinMax = sqrt( sin2Max );
		double cosMax = sqrt( std::max( 0.0, 1.0 - sin2Max ) );
		double cosT = ( cosMax - 1.0 ) * u + 1.0, sin2T = 1.0 - cosT * cosT;
		if( sin2Max < 0.00068523 ){		// a small, far sphere: the Taylor form (pbrt)
			sin2T = sin2Max * u;
			cosT = sqrt( 1.0 - sin2T );
		}
		// the angle at the centre between -w and the point
		double cosA = sin2T / sinMax + cosT * sqrt( std::max( 0.0, 1.0 - sin2T / sin2Max ) );
		double sinA = sqrt( std::max( 0.0, 1.0 - cosA * cosA ) ), ph = 2.0 * M_PI * v;
		gmVector3 nrm = a * ( sinA * cos( ph ) ) + b * ( sinA * sin( ph ) ) - w * cosA;
		return position + nrm * radius;
	}
	double r = radius * sqrt( u ), th = 2.0 * M_PI * v;
	return position + a * ( r * cos( th ) ) + b * ( r * sin( th ) );
}

/////////////////////////////////////////////////


//////////////////// Scene //////////////////////
Scene::Scene(){ hasTwoBGColors = false; }

// which lights are traced geometry (mrt-86) and how strong they are; called once the
//  view and the integrator are known
bool Scene::prepareLights( const gmVector3& coi, const gmVector3& eye, bool picture ){
	tracedLights.clear();
	bool ok = true;
	int i = 0;
	for( Light* l : lightsInScene ){
		i++;
		double oldPower = 0.0;
		if( !l->prepare( coi, picture && settings.integrator == INTEGRATOR_PATH, oldPower ) ){
			ok = false;
			char num[32];
			snprintf( num, sizeof num, "%.6g", oldPower );
			cerr << "error: light " << i << " (the block ending at scene line " << l->inputLine() << ") does not say how"
				" strong it is, and the path tracer needs that. To keep the light it used to give at the view's coi, add:\n"
				"      power " << num << endl;
		}
		if( !l->isTraced() ) continue;
		tracedLights.push_back( l );
		// a big soft "fill" sphere around the camera: now it is seen from inside (black)
		if( !l->emitsToward( eye ) && !l->isRect() )
			cerr << "warning: light " << i << ": the camera is inside this sphere light, which is now"
				" traced geometry (its inside is black); `geometry off` keeps the old invisible light" << endl;
	}
	return ok;
}

bool Scene::lightBlocks( ray_t& ray, double t0, double t1 ){
	const gmVector3 o = ray.get_origin(), d = ray.get_dir_norm();
	const bool finite = !std::isinf( t1 );
	const double tEnd = finite ? t1 * ( 1.0 - 1e-6 ) : t1;
	const gmVector3 e = finite ? o + d * t1 : o;
	const double tol = 1e-3 * t1 + 1e-9;
	double t;
	bool front;
	for( Light* l : tracedLights ){
		if( finite && l->holds( e, tol ) ) continue;		// the light this ray is aimed at
		if( l->intersect( o, d, t0, tEnd, t, front ) ) return true;
	}
	return false;
}

Light* Scene::nearestLight( const gmVector3& o, const gmVector3& d, double t0, double t1,
		double& t, bool& front ){
	Light* hit = NULL;
	for( Light* l : tracedLights ){
		double tl;
		bool fl;
		if( l->intersect( o, d, t0, t1, tl, fl ) ){ t1 = tl;  t = tl;  front = fl;  hit = l; }
	}
	return hit;
}

bool readRenderSetting( const std::string& cmd, std::istream& ins, RenderSettings& rs ){
	std::string v;
	if( cmd == "integrator" ){
		ins >> v;
		if( v == "path" )			rs.integrator = INTEGRATOR_PATH;
		else if( v == "whitted" )	rs.integrator = INTEGRATOR_WHITTED;
		else cerr << "warning: scene line " << sceneInputLine() << ": integrator: whitted or path, not '" << v << "'" << endl;
	}
	else if( cmd == "max_bounces" ){
		int b = 4;
		ins >> b;
		if( !ins.fail() ) rs.maxBounces = std::max( -1, std::min( b, RenderSettings::PATH_SAFETY ) );	// -1: no limit
	}
	else if( cmd == "tonemap" ){
		ins >> v;
		if( v == "none" )		rs.tonemap = TONEMAP_NONE;
		else if( v == "aces" )	rs.tonemap = TONEMAP_ACES;
		else if( v == "agx" )	rs.tonemap = TONEMAP_AGX;
		else cerr << "warning: scene line " << sceneInputLine() << ": tonemap: none, aces or agx, not '" << v << "'" << endl;
	}
	else if( cmd == "spectral_lanes" ){
		int n = 4;
		ins >> n;
		if( !ins.fail() && ( n == 1 || n == 4 ) ) rs.spectralLanes = n;
		else cerr << "warning: scene line " << sceneInputLine() << ": spectral_lanes: 1 or 4" << endl;
	}
	else if( cmd == "clamp_indirect" ){
		double c = 10.0;
		ins >> c;
		if( !ins.fail() ) rs.clampIndirect = std::max( 0.0, c );
	}
	else if( cmd == "exposure" ){
		double ev = 0.0;
		ins >> ev;
		if( !ins.fail() ) rs.exposure = ev;
	}
	// bloom and glare (bloom.h)
	// mrt-92: `bloom eye`: the eye's scattered share; bloom_image / glare_image on: the
	//  image-space versions (otherwise both are traced in the camera)
	else if( cmd == "bloom_image" || cmd == "glare_image" ){
		std::string w;
		ins >> w;
		const bool on = w == "on" || w == "1" || w == "true";
		if( !on && w != "off" && w != "0" && w != "false" )
			cerr << "warning: scene line " << sceneInputLine() << ": " << cmd << ": on or off, not " << w << endl;
		else if( cmd == "bloom_image" ) rs.post.image = on;
		else rs.post.glareImage = on;
	}
	else if( cmd == "bloom" ){
		std::string w;
		ins >> w;
		char* end = nullptr;
		const double d = strtod( w.c_str(), &end );
		if( w == "eye" ){ rs.post.bloomEye = true;  rs.post.bloom = 1.0; }
		else if( !w.empty() && end && *end == '\0' ){ rs.post.bloom = std::max( 0.0, d );  rs.post.bloomEye = false; }
		else cerr << "warning: scene line " << sceneInputLine() << ": bloom: a strength or `eye`, not " << w << endl;
	}
	else if( cmd == "bloom_radius" || cmd == "bloom_threshold" || cmd == "glare" ){
		double d = 0.0;
		ins >> d;
		if( !ins.fail() ){
			d = std::max( 0.0, d );
			if( cmd == "bloom_radius" )	rs.post.bloomRadius = std::min( d, 1.0 );
			else if( cmd == "bloom_threshold" )	rs.post.bloomThreshold = d;
			else								rs.post.glare = d;
		}
	}
	else if( cmd == "glare_streaks" ){
		int k = 6;
		ins >> k;
		if( ins.fail() ){}
		else if( k == 4 || k == 6 || k == 8 )	rs.post.glareStreaks = k;
		else cerr << "warning: scene line " << sceneInputLine() << ": glare_streaks: 4, 6 or 8, not " << k << endl;
	}
	// fog (path.cc): extinction per scene unit, single-scattering albedo, HG anisotropy
	else if( cmd == "fog" ){
		ins >> v;
		if( v == "density" ){
			double d = 0.0;
			ins >> d;
			if( !ins.fail() ) rs.fogDensity = std::max( 0.0, d );
		}
		else if( v == "off" )
			rs.fogDensity = 0.0;
		else cerr << "warning: scene line " << sceneInputLine() << ": fog: 'fog density D' or 'fog off', not 'fog " << v << "'" << endl;
	}
	else if( cmd == "fog_color" ){
		gmVector3 c;
		ins >> c;
		if( !ins.fail() )
			for( int i = 0; i < 3; i++ ) rs.fogColor[i] = std::max( 0.0, std::min( 1.0, c[i] ) );
	}
	// caustics traced (MNEE, the default) or photons (the photon map below)
	else if( cmd == "caustics" ){
		ins >> v;
		if( v == "traced" ) rs.causticsMode = CAUSTICS_TRACED;
		else if( v == "photons" ) rs.causticsMode = CAUSTICS_PHOTONS;
		else cerr << "warning: scene line " << sceneInputLine() << ": caustics: 'traced' or 'photons', not '" << v << "'" << endl;
	}
	// caustic photon map (photon.cc): photons emitted, largest search radius, photons per estimate
	else if( cmd == "caustic_photons" ){
		long n = 0;
		ins >> n;
		if( !ins.fail() ) rs.causticPhotons = std::max( 0L, std::min( n, 100000000L ) );
	}
	else if( cmd == "caustic_radius" ){
		double r = 0.0;
		ins >> r;
		if( !ins.fail() ) rs.causticRadius = std::max( 0.0, r );
	}
	else if( cmd == "caustic_k" ){
		int k = 64;
		ins >> k;
		if( !ins.fail() ) rs.causticK = std::max( 1, std::min( k, 4096 ) );
	}
	else if( cmd == "fog_g" ){
		double g = 0.0;
		ins >> g;
		if( !ins.fail() ) rs.fogG = std::max( -0.99, std::min( 0.99, g ) );
	}
	// an HDR environment map (env.h): file (or off), turn about +y, scale, camera sees it
	else if( cmd == "environment" ){
		ins >> v;		// one word, as a mesh's `file` (optionally in quotes)
		if( v.size() >= 2 && v.front() == '"' && v.back() == '"' )
			v = v.substr( 1, v.size() - 2 );
		if( v.empty() )
			cerr << "warning: scene line " << sceneInputLine() << ": environment: a .hdr file, or off" << endl;
		else
			rs.envPath = v == "off" ? "" : v;
	}
	else if( cmd == "environment_rotate" ){
		double d = 0.0;
		ins >> d;
		if( !ins.fail() ) rs.envRotate = d;
	}
	else if( cmd == "environment_intensity" ){
		double d = 1.0;
		ins >> d;
		if( !ins.fail() ) rs.envIntensity = std::max( 0.0, d );
	}
	else if( cmd == "texture_filter" ){
		ins >> v;
		if( v == "on" )			rs.textureFilter = true;
		else if( v == "off" )	rs.textureFilter = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": texture_filter: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "gloss_cone" ){
		ins >> v;
		if( v == "on" )			rs.glossCone = true;
		else if( v == "off" )	rs.glossCone = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": gloss_cone: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "layers" ){
		ins >> v;
		if( v == "weighted" )		rs.layersWeighted = true;
		else if( v == "traced" )	rs.layersWeighted = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": layers: weighted or traced, not '" << v << "'" << endl;
	}
	else if( cmd == "relief" ){
		ins >> v;
		if( v == "bump" )			rs.reliefBump = true;
		else if( v == "displace" )	rs.reliefBump = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": relief: bump or displace, not '" << v << "'" << endl;
	}
	else if( cmd == "shading" ){
		ins >> v;
		if( v == "phong" )		rs.shadingPhong = true;
		else if( v == "ggx" )	rs.shadingPhong = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": shading: phong or ggx, not '" << v << "'" << endl;
	}
	else if( cmd == "environment_visible" ){
		ins >> v;
		if( v == "on" )			rs.envVisible = true;
		else if( v == "off" )	rs.envVisible = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": environment_visible: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "light_sampling" ){
		ins >> v;
		if( v == "on" )			rs.lightSampling = true;
		else if( v == "off" )	rs.lightSampling = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": light_sampling: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "lamp_paths" ){
		ins >> v;
		if( v == "on" )			rs.lampPaths = true;
		else if( v == "off" )	rs.lampPaths = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": lamp_paths: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "lamp_lens" ){
		ins >> v;
		if( v == "on" )			rs.lampLens = true;
		else if( v == "off" )	rs.lampLens = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": lamp_lens: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "gloss_light_samples" ){
		ins >> v;
		if( v == "on" )			rs.glossLightSamples = true;
		else if( v == "off" )	rs.glossLightSamples = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": gloss_light_samples: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "glare_wavelengths" ){
		string v;  ins >> v;
		if( v == "on" )			rs.glareWavelengths = true;
		else if( v == "off" )	rs.glareWavelengths = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": glare_wavelengths: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "glare_lamp_paths" ){
		string v;  ins >> v;
		if( v == "on" )			rs.glareLampPaths = true;
		else if( v == "off" )	rs.glareLampPaths = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": glare_lamp_paths: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "glare_aimed" ){
		string v;  ins >> v;
		if( v == "on" )			rs.glareAimed = true;
		else if( v == "off" )	rs.glareAimed = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": glare_aimed: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "even_light_samples" ){
		ins >> v;
		if( v == "on" )			rs.evenLightSamples = true;
		else if( v == "off" )	rs.evenLightSamples = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": even_light_samples: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "wax_lamp_paths" || cmd == "gloss_lamp_paths" || cmd == "lamp_paths_everywhere" || cmd == "glass_split" ){		// always on now
		ins >> v;
		if( v != "on" ) cerr << "warning: scene line " << sceneInputLine() << ": " << cmd << " is always on; '" << v << "' ignored" << endl;
	}
	else if( cmd == "lamp_aim" || cmd == "glass_join" || cmd == "mesh_join" || cmd == "mesh_join_fill" ){		// mrt-193: gone with the light method (topics/verdigray-light-method)
		ins >> v;
		cerr << "warning: scene line " << sceneInputLine() << ": " << cmd << " is gone (mrt-193); ignored" << endl;
	}
	else if( cmd == "lamp_images" ){
		ins >> v;
		if( v == "on" )			rs.lampImages = true;
		else if( v == "off" )	rs.lampImages = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": lamp_images: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "lens_lamps" ){
		ins >> v;
		if( v == "on" )			rs.lensLamps = true;
		else if( v == "off" )	rs.lensLamps = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": lens_lamps: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "glow_along_ray" ){
		ins >> v;
		if( v == "on" )			rs.glowAlongRay = true;
		else if( v == "off" )	rs.glowAlongRay = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": glow_along_ray: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "aim_at_glow" ){
		ins >> v;
		if( v == "on" )			rs.aimAtGlow = true;
		else if( v == "off" )	rs.aimAtGlow = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": aim_at_glow: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "lamp_wavelengths" ){
		ins >> v;
		if( v == "on" )			rs.lampWavelengths = true;
		else if( v == "off" )	rs.lampWavelengths = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": lamp_wavelengths: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "guiding" ){
		ins >> v;
		if( v == "on" )			rs.guiding = true;
		else if( v == "off" )	rs.guiding = false;
		else cerr << "warning: scene line " << sceneInputLine() << ": guiding: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "guiding_train" ){ ins >> rs.guidingTrain;  rs.guidingTrain = std::max( 0, rs.guidingTrain ); }
	else if( cmd == "guiding_spatial" ){ ins >> rs.guidingSpatial;  rs.guidingSpatial = std::max( 0.0, rs.guidingSpatial ); }
	else
		return false;
	return true;
}

gmVector3 Scene::backgroundToward( const gmVector3& dir ){
	if( settings.integrator != INTEGRATOR_PATH )
		return currentBG;
	if( !hasTwoBGColors )
		return background1;
	double len = dir.length();
	double t = len > 0.0 ? 0.5 * ( 1.0 + dir[1] / len ) : 0.5;
	return background1 * ( 1.0 - t ) + background2 * t;
}
Scene::~Scene(){}

// everything read() and the build steps allocated: surfaces, lights, the caustic map and
//  the environment. mray --sequence calls it between frames, so a long sequence of big
//  scenes does not keep every frame's meshes (the destructor stays empty, as the one
//  global Scene is torn down at exit)
void Scene::freeContents( void ){
	for( surface_t* s : surfacesInScene ) delete s;
	surfacesInScene.clear();
	for( surface_t* s : replacedSurfaces ) delete s;
	replacedSurfaces.clear();
	for( Light* l : lightsInScene ) delete l;
	lightsInScene.clear();
	tracedLights.clear();
	emitters.clear();
	delete caustics;
	caustics = NULL;
	delete env;
	env = NULL;
}

// relief (displace.h): unless `relief bump`, every surface whose procedural texture
//  has a bump is replaced by its displaced copy, before the accelerators and the
//  GPU see the scene. The source is kept (replacedSurfaces): a hair block read
//  after it may point at it (on_previous)
void Scene::applyRelief( void ){
	if( settings.reliefBump ){
		if( pool ) pool->noCopies();
		return;
	}
	for( auto it = surfacesInScene.begin(); it != surfacesInScene.end(); ++it ){
		surface_t* s = *it;
		if( s->getMaterial()->getProcTexture()->getBump() == 0.0 ) continue;
		if( surface_t* had = pool ? pool->copyOf( s ) : NULL ){
			replacedSurfaces.push_back( s );
			*it = had;
			continue;
		}
		string why;
		displacedSurface* d = displacedSurface::make( s, why );
		if( !d ){
			cerr << "relief: a bumped " << s->name() << " keeps its shading-only bump: " << why << endl;
			continue;
		}
		replacedSurfaces.push_back( s );
		*it = d;
		if( pool ) pool->copied( s, d );
	}
}

void Scene::read( istream& ins ){
	string cmd;                   // Buffer to hold each command
    bool   seen_end_tag = false;  // Stop reading at end of view block
    bool   seen_bg      = false;  // Must see each command
	bool   seen_a_surface = false;
	Light* light = NULL;

	// the surface a hair block may stand on, "the surface listed before": hair blocks between are passed over, so several
	//  blocks (a groom, a fuzz) can grow on or be tied to the same mesh (mrt-194)
	auto lastSolid = [&]( void ) -> surface_t* {
		for( auto it = surfacesInScene.rbegin(); it != surfacesInScene.rend(); ++it )
			if( !dynamic_cast<hairSurface*>( *it ) ) return *it;
		return NULL;
	};
	// this block's surface as the last picture had it (--sequence)
	auto taken = [&]( void ){
		surface_t* s = pool ? pool->take( cmd, ins ) : NULL;
		if( !s ) return false;
		surfacesInScene.push_back( s );
		seen_a_surface = true;
		return true;
	};
	auto put = [&]( surface_t* s, surface_t* before ){		// s, just read; NULL: nothing came of the block
		if( s ){
			surfacesInScene.push_back( s );
			seen_a_surface = true;
		}
		if( pool ) pool->done( s, before );
	};

    // Loop and read until we reach the end of the view construct
	
	while( !ins.eof() && !seen_end_tag ) 
    {
		ins >> cmd;

		// Skip a comment line; ignore input until end-of-line		
		if( cmd == "#" ){
			ins.ignore( numeric_limits<int>::max(), '\n' ); 
		}
		// Detect end of the block
		else if( cmd == this->end_tag() ){
			seen_end_tag = true; 
		}
		// Read in commands
		else if( cmd == "background" ){ 
			ins >> background1;
			seen_bg = true;
		}
		else if(cmd == "background2" ){
			ins >> background2;
			hasTwoBGColors = true;
		}
		else if( ( cmd == "begin_sphere" || cmd == "begin_poly" || cmd == "begin_mesh" || cmd == "begin_hair" ) && taken() ){}
		else if( cmd == "begin_sphere" || cmd == "begin_poly" ){
			surface_t* s = cmd == "begin_sphere" ? (surface_t*)new sphere() : new polygon();
			s->read( ins );
			put( s, NULL );
		}
		else if( cmd == "begin_mesh" ){
			// an OBJ mesh: its triangles go in as one polygon (see mesh.h)
			meshSurface* m = pool ? pool->again() : NULL;
			if( !m ) m = new meshSurface();
			m->read( ins );
			if( m->getNumFaces() == 0 ){ delete m;  m = NULL; }
			put( m, NULL );
		}
		else if( cmd == "begin_hair" ){
			// strands as Embree curves, grown on a sphere, a rectangle or the
			//  surface listed before (hair.h)
			hairSurface* h = new hairSurface();
			surface_t* before = lastSolid();
			h->read( ins, before );
			if( h->numStrands() == 0 ){ delete h;  h = NULL; }
			put( h, before );
		}
		else if( cmd == "begin_volume" ){
			Volume vol;
			if( vol.read( ins ) )
				volumes.push_back( vol );
		}
		else if( cmd == "begin_light" ){
			light = new Light();
			light->read( ins );
			lightsInScene.push_back(light);
		}
		// integrator / max_bounces / tonemap / exposure (RenderSettings)
		else if( readRenderSetting( cmd, ins, settings ) ){}
		// sound source, listener, sound_scale, sound_air (acoustics.h)
		else if( sound.read( cmd, ins ) ){}
		recoverBadNumber( ins, "scene", cmd );
	}

    // Make sure we've seen the background
    if(!seen_bg){
		cerr << "Error: did not see a background command in scene block!" << endl;
    }

	if(!hasTwoBGColors)
		currentBG = background1;

	if( !seen_a_surface && surfacesInScene.empty() )		// (kept ones: mray --sequence)
		cerr << "Did not see any surfaces in the script." << endl;
}
/////////////////////////////////////////////////


void Scene::calcNextBGColor( int y, int numYPixels ){
	// this function calculates the background color as a ratio to rows rendered
	// DOESN'T WORK RIGHT
	
	// so, if y = 0 then background1 will be the color
	// and if y = numYPixels then background2 will be the color
	// otherwise bgColor = ( (1-ratio)*bg1 + ratio*bg2 ) / 2
	double ratio = y / numYPixels;
	currentBG[0] = ( background1[0]*( 1.0-ratio ) )/2 + ( background2[0]*ratio )/2;
	currentBG[1] = ( background1[1]*( 1.0-ratio ) )/2 + ( background2[1]*ratio )/2;
	currentBG[2] = ( background1[2]*( 1.0-ratio ) )/2 + ( background2[2]*ratio )/2;

	currentBG = currentBG / 2;
}

// time: a moving object takes its picture along (surface_t::restPoint), as the solid textures and the card's half do
gmVector3 Scene::calcTexColor(surface_t* surface, ray_t& ray, hit_t& hit, double time){

	gmVector3 matColor;
	material* surfaceMat = surface->getMaterial();

	const char* surfaceType = surface->name();
	
	// if the object is a sphere
	if( ! strcmp( surfaceType, "sphere" ) ){
		
		gmVector3 center = ((sphere*)surface)->getCenter();
		gmVector3 p = surface->restPoint( ray.get_p(), time );

		// do some shit here ( map the (x,y,z) of hit to (u,v) of image )
		double theta = acos( std::max( -1.0, std::min( 1.0, (p[2]-center[2]) / ((sphere*)surface)->getRadius() ) ) ),
			   phi = atan2( p[1]-center[1], p[0]-center[0] );

		if( theta < 0 )
			theta = 0;
		else if( theta > gmPI )
			theta = gmPI;

		// clamp the angles
		if(phi < -gmPI)
			phi = -gmPI;
		else if( phi > gmPI )
			phi = gmPI;

		if( phi < 0 )
			phi += 2*gmPI;

		double u = ( phi + gmPI )/ (2 * gmPI),
			   v = (gmPI - theta)/gmPI;

		// get the color from the texture
		matColor = surfaceMat->getColor(u,v);
	}
	else if( ! strcmp( surfaceType, "polygon" ) ){
 
		// get the side of the poly that was hit
		plane hitFace = ((polygon*)surface)->getFace(hit.getHitFaceIndex());

		if(hitFace.getNumVertices() != 4)
			matColor = surfaceMat->getColor();
		else{

			gmVector4 p0 = hitFace.getVertex(0),
					  oneMinusZero = hitFace.getVertex(1) - p0,
					  threeMinusZero = hitFace.getVertex(3) - p0;

			gmVector3 p = surface->restPoint( ray.get_p(), time ),
					  M = p - FourToThree( &p0 ),
					  U = FourToThree( &oneMinusZero ),
					  V = FourToThree( &threeMinusZero );
			
			double u = ( dot(M,U) / pow( U.length(), 2 ) );
			double v = ( dot(M,V) / pow( V.length(), 2 ) );

			matColor = surfaceMat->getColor(u,v);
		}
		
	}
	else{
		cerr << "No surface type!" << endl;
		matColor = surfaceMat->getColor();
	}

	return matColor;
}

// Banded (cel) tone shading, mrt-72: the band of tone term t (0 = the darkest,
//  1 = the lit band) under the material's N - 1 rising thresholds. As a toon ramp
//  with constant interpolation (Blender's Shader to RGB into a Constant Color Ramp).
static double toneBand( material* m, double t ){
	const int n = m->getToneBands();
	const double* th = m->getToneThresholds();
	int k = 0;
	while( k < n - 1 && t >= th[k] ) k++;
	return (double)k / ( n - 1 );
}

gmVector3 Scene::calcPhongColor(material* surfaceMat, ray_t& ray, hit_t& hit,
		gmVector3 matColor, double time, gmVector3 eye, double diffuseScale){

	// banded tone (mrt-72): a shadowed light gives the darkest band rather than
	//  nothing, so every light adds a band, lit or not; the highlight is hard
	const bool bands = surfaceMat->hasToneShadingOn() && surfaceMat->getToneBands() > 0;

	/////////////
	// AMBIENT //
	/////////////

	// ambient term
	gmVector3 ambient;
	ambient[0] = ( surfaceMat->getAmbient()[0] * matColor[0] );
	ambient[1] = ( surfaceMat->getAmbient()[1] * matColor[1] );
	ambient[2] = ( surfaceMat->getAmbient()[2] * matColor[2] );

	// Add the ambient light to the final color.
	//  (Obligatory)
	gmVector3 phongColor = ambient;
	/////////////
	
	// Next we iterate over the lights 
			
	// light list iterator ...
	list<Light*>::iterator lightIter;

	// p => from the ray equation
	gmVector3 p = ray.get_p();
	gmVector3 normal = hit.getNormal();

	// mrt-97 (traced audit #3): the highlight is the path tracer's GGX lobe, ks GGX(F0
	//  0.04) of alpha 1 / sqrt(2n + 1), toward the true viewer, the diffuse coupled to
	//  it (Kelemen & Szirmay-Kalos 2001; microfacet.h); evaluation only. `shading
	//  phong`, and the NPR tone shading, keep the 2007 highlight
	const double ksW = surfaceMat->getSpecularStrength();
	const bool ggxW = ksW > 0.0 && !settings.shadingPhong && !surfaceMat->hasToneShadingOn()
		&& normal.length() > 0.0;
	const double ksG = std::min( 1.0, ksW ), aW = surfaceMat->getSpecAlpha();
	ggx::RoughFrame frW( gmVector3( 0, 0, 1 ) );
	gmVector3 woW;
	double EoW = 0.0, cplW = 1.0;
	if( ggxW ){
		gmVector3 nW = normal / normal.length();
		const gmVector3 wo = -ray.get_dir_norm();
		if( dot( nW, wo ) < 0.0 ) nW = -nW;
		frW = ggx::RoughFrame( nW );
		woW = frW.toLocal( wo );
		if( woW[2] < 1e-4 ){ woW[2] = 1e-4;  woW.normalize(); }
		EoW = ksG * surfaceMat->specAlbedo( woW[2] );
		cplW = 1.0 / ( 1.0 - ksG * surfaceMat->getSpecEavg() );
	}

	// ... used here.
	int lightIndex = -1;
	for(lightIter = lightsInScene.begin();
			lightIter != lightsInScene.end();
			lightIter++)
	{
		lightIndex++;
		// Get the lights color(convenience)
		gmVector3 lightCol = (*lightIter)->getColor();

		// get id of the light (directional vs. positional)
		int id = (*lightIter)->getIdentity();

		// the "l" vector
		gmVector3 l;

		// determie lVec depending on light type
		if( id == DIR_LIGHT )
			l = (*lightIter)->getVector();
		else if( id == POS_LIGHT ){
			l = (*lightIter)->getVector() - p;
			l = l / l.length();					// this is somehow 0
		}

		ray_t shadowRay;

		if( l.length() <= gmEPSILON ){
			cerr << "the l vector" << endl;
		}

		// the fraction of the light this point sees: 0 or 1 for a point or
		//  directional light (one ray, as always); for a light with a size,
		//  the share of n x n jittered rays to points on it that get there
		double visible = 0.0;
		Light* light = *lightIter;
		if( !light->isArea() ){
			// store the rays direction, l, and origin, p.
			shadowRay.set_origin(p);
			shadowRay.set_dir(l);
			visible = occluded( shadowRay, gmEPSILON,
					std::numeric_limits<double>::infinity(), time ) ? 0.0 : 1.0;
		}
		else{
			int nRays = light->gridN() * light->gridN(), reached = 0;
			// the camera ray's first hit: the pixel's samples share one stratified
			//  set of points on this light (sampler.h); otherwise a jittered grid
			const bool strat = pixSamp.strata();
			const int dim = DIM_LIGHT + lightIndex;
			shadowRay.set_origin(p);
			for( int k = 0; k < nRays; k++ ){
				gmVector3 target;
				if( strat ){
					double u, v;
					stratified2D( dim, k, nRays, u, v );
					target = light->pointAt( p, u, v );
				}
				else
					target = light->samplePoint( p, k );
				gmVector3 toLight = target - p;
				double dist = toLight.length();
				if( dist <= gmEPSILON ){
					reached++;		// on the light itself
					continue;
				}
				shadowRay.set_dir( toLight );
				// stop at the light: things beyond it cast no shadow
				if( !occluded( shadowRay, gmEPSILON, dist - gmEPSILON, time ) )
					reached++;
			}
			visible = (double)reached / nRays;
		}

		// if the surface is not (fully) occluded from the light by
		//  another surface, calc the diffuse/specular
		if( visible > 0.0 || bands )
		{
			/////////////
			// DIFFUSE //
			/////////////
			
			// the diffuse component
			gmVector3 diffuse = gmVector3( 0.0, 0.0, 0.0 );

			// Apply tone shading to the diffuse 
			//  if this material uses it.
			if( surfaceMat->hasToneShadingOn() ){

				double b = surfaceMat->getToneParam_b(),
					   y = surfaceMat->getToneParam_y(),
					   alpha = surfaceMat->getToneParam_alpha(),
					   beta = surfaceMat->getToneParam_beta();

				// calculate the tone shading components
				gmVector3 kBlue = gmVector3( 0.0, 0.0, b ),
						  kYellow = gmVector3( y, y, 0.0 );

				gmVector3 kCool = gmVector3( kBlue[0] + matColor[0]*alpha,
						kBlue[1] + matColor[1]*alpha,
						kBlue[2] + matColor[2]*alpha );

				gmVector3 kWarm = gmVector3( kYellow[0] + matColor[0]*beta,
						kYellow[1] + matColor[1]*beta,
						kYellow[2] + matColor[2]*beta );
				// `tone_lit` / `tone_shadow` (mrt-72) name the two ends outright
				if( surfaceMat->hasToneLit() ) kWarm = surfaceMat->getToneLit();
				if( surfaceMat->hasToneShadow() ) kCool = surfaceMat->getToneShadow();

				double LdotN = dot( l, normal );
				double temp = ( 1+LdotN ) / 2;
				// banded: the light's share that gets here dims t toward the shadow
				//  band, then t snaps to its band
				if( bands )
					temp = toneBand( surfaceMat, temp * visible );

				diffuse = ( kWarm * temp ) + ( kCool * (1-temp) );
			}
			// Otherwise, use the regular phong diffuse.
			else{
				// I used some temps to separate 
				//  the mutliplying for cleanliness
				gmVector3 diff1;	//temp
				double diff2;		//temp

				diff1[0] = matColor[0] * lightCol[0];
				diff1[1] = matColor[1] * lightCol[1];
				diff1[2] = matColor[2] * lightCol[2];

				diff2 = dot(normal, l);

				// calc the complete diffuse term
				diffuse[0] = diff1[0] * max( (double)0, diff2 );
				diffuse[1] = diff1[1] * max( (double)0, diff2 );
				diffuse[2] = diff1[2] * max( (double)0, diff2 );
			}

			//////////////
			// SPECULAR //
			//////////////

			gmVector3 specular,
					  r;
			double rTemp, specTemp;	//temp
			int phongExp = surfaceMat->getPhongExponent();
						
			// temps
			rTemp = dot(normal, l);
			rTemp = 2 * rTemp;
			r = normal * rTemp;
			r = r - l;
						
			// A HARD LESSON WAS LEARNED HERE ON FEB 3. ///////////////
			//  "I have to normalize"
			specTemp = dot( eye.normalize(), r.normalize() );	
			///////////////////////////////////////////////////////////
			
			// make sure its >= 0
			specTemp = max((double)0.0, specTemp);
			// apply phong's exponent
			specTemp = pow( specTemp, phongExp );
			// banded: a hard highlight, on where the smooth one is at least half
			if( bands )
				specTemp = specTemp * visible >= 0.5 ? 1.0 : 0.0;

			// calculate the specular light
			if( ggxW ){
				gmVector3 lW = frW.toLocal( l );
				lW.normalize();
				const double f = ggx::evalCos( gmVector3( 0.04, 0.04, 0.04 ), woW, lW, aW, aW )[0];
				specular = lightCol * ( M_PI * ksG * f );
				diffuse = diffuse * ( ( 1.0 - EoW ) * ( 1.0 - ksG * surfaceMat->specAlbedo( lW[2] ) ) * cplW );
			}
			else
				specular = lightCol * ( specTemp * surfaceMat->getSpecularStrength() );
						
			// a subsurface material scatters part of its diffuse instead
			if( diffuseScale != 1.0 )
				diffuse = diffuse * diffuseScale;

			// add the two colors into the final, dimmed by any partial shadow
			//  (banded: the shadow is in the band already)
			if( bands )
				phongColor += diffuse + specular;
			else if( visible < 1.0 )
				phongColor += ( diffuse + specular ) * visible;
			else
				phongColor += diffuse + specular;
		}
	}

	// banded: the rim light, a flat colour where the surface turns away from the eye
	if( bands && surfaceMat->getToneRimWidth() > 0.0 ){
		gmVector3 nn = normal;
		const double len = nn.length();
		if( len > 0.0 && fabs( dot( nn / len, ray.get_dir_norm() ) ) < surfaceMat->getToneRimWidth() )
			phongColor += surfaceMat->getToneRimColor();
	}

	return phongColor;
}


//////////////////////////////////////////////////////////////////////////
// Subsurface scattering
//
// Christensen & Burley, "Approximate Reflectance Profiles for Efficient
// Subsurface Scattering", Pixar Tech Memo 15-04 (2015): the diffuse
// reflectance a distance r from where light enters is
//     R(r) = A * ( e^(-r/d) + e^(-r/(3d)) ) / ( 8 pi d r )
// which integrates to the albedo A over the plane. d is the profile width,
// given per channel by the material (`subsurface R G B radius strength`),
// so the albedo-to-d fit of the memo is not needed.
//
// The exit point p_o is the shading point; entry points p_i are found with
// probe rays as in pbrt (Pharr, Jakob, Humphreys, PBR 3ed, 15.4): pick an
// axis (the normal 1/2, each tangent 1/4) and a channel, sample a radius r
// from that channel's profile, and shoot a segment of length 2 sqrt(rMax^2 -
// r^2) along the axis through the disc point; any hit on the SAME surface is
// a candidate p_i (one picked at random, pdf / count). This is what makes
// thin parts glow: a probe along the normal passes through a slab and finds
// its lit back face. Light at p_i is direct light only (no path tracer).
// Estimate:  sum_k R(|p_o - p_i|) * E(p_i) / pdf(p_i)  /  N
// On a flat, evenly lit surface this tends to A * E, the Phong diffuse.

// The radial density (per unit area) of the profile of width d: R(r)/A.
static inline double cbPdfArea( double r, double d ){
	return ( exp( -r / d ) + exp( -r / ( 3.0 * d ) ) ) / ( 8.0 * M_PI * d * r );
}

// sample a radius from the profile: a mix of exponentials (weights 1/4, 3/4);
//  u in [0,1) picks the lobe and (rescaled) the radius, so it can be stratified
static inline double cbSampleR( double d, double u ){
	if( u < 0.25 )
		return d * -log( 1.0 - u / 0.25 );
	return 3.0 * d * -log( 1.0 - ( u - 0.25 ) / 0.75 );
}

// CDF(rMax) = 0.999: (3/4) e^(-rMax/3d) = 0.001 (the 1/4 term is ~1e-9 there)
static inline double cbRMax( double d ){ return 3.0 * d * log( 750.0 ); }

gmVector3 Scene::directIrradiance(const gmVector3& p, const gmVector3& n,
		double time, int stratum, surface_t* in, double lambda){
	gmVector3 E( 0.0, 0.0, 0.0 );
	ray_t shadowRay;
	shadowRay.set_origin( p );
	for( list<Light*>::iterator it = lightsInScene.begin();
			it != lightsInScene.end(); it++ ){
		Light* light = *it;
		gmVector3 l;
		double tMax = std::numeric_limits<double>::infinity(), far = tMax;
		double scale = 1.0;		// path mode: a light falls off (Light::colorScale, fade)
		if( light->getIdentity() == DIR_LIGHT )
			l = light->getVector();
		else{
			gmVector3 target = light->isArea()
				? light->samplePoint( p, stratum >= 0
						? stratum % ( light->gridN() * light->gridN() )
						: randInt( 0, light->gridN() * light->gridN() ) )
				: light->getVector();
			l = target - p;
			double dist = l.length();
			if( dist <= gmEPSILON ) continue;
			l = l / dist;
			far = dist;
			// the ray ends at the lamp (Whitted's point lights: the whole ray, as ever)
			if( light->isArea() || settings.integrator == INTEGRATOR_PATH ) tMax = dist - gmEPSILON;
			// path mode: a traced light falls off; Whitted keeps its no-falloff
			//  model for every term (its diffuse beside this has none either)
			if( light->isTraced() && settings.integrator == INTEGRATOR_PATH ){
				if( !light->emitsToward( p ) ) continue;
				scale = light->colorScale( p, l, dist );
			}
			else if( !light->isArea() && settings.integrator == INTEGRATOR_PATH )
				scale = light->fade( dist );		// a point light (mrt-164)
		}
		double ndotl = dot( n, l );
		if( ndotl <= 0.0 )
			continue;			// facing away: no shadow ray needed
		shadowRay.set_dir( l );
		if( occluded( shadowRay, gmEPSILON, tMax, time ) )
			continue;
		if( settings.integrator == INTEGRATOR_PATH ){
			gmVector3 c = light->getColor();
			if( in ){		// mrt-203: Beer's law (GlassList)
				const gmVector3 B = beer( in, far, lambda );
				for( int a = 0; a < 3; a++ ) c[a] *= B[a];
			}
			E += c * ( ndotl * scale );
		}
		else
			E += light->getColor() * ndotl;
	}
	return E;
}

//////////////////////////////////////////////////////////////////////////
// Subsurface scattering as a random walk (`subsurface_method random_walk`, the
// default; gpu/shared/sss_walk.h has the maths and its sources). The light
// enters at po, cosine-weighted into the surface, and walks through a
// homogeneous, isotropic medium (sigma_t and alpha per channel from the
// material's colour and profile width) until it meets the same surface again
// (there a share of it may be sent back inside: material::getSubsurfaceTurn).
// Only that surface bounds it (Scene::checkIntersectionsOn, as Cycles' local
// intersection): other surfaces inside, or coincident with its faces (a box
// standing on a floor), are not its boundary. Unlike the
// profile, the light really crosses the inside: a thin part glows through, and a
// thick one hides what is behind it.
bool Scene::sssWalk(surface_t* surface, const gmVector3& po, const gmVector3& nOut,
		const gmVector3& albedo, const gmVector3& d, const gmVector3& start, double time,
		gmVector3& pi, gmVector3& ni, gmVector3& T, SssEnds* ends){
	const double turn = surface->getMaterial()->getSubsurfaceTurn();		// (mrt-209, `subsurface_ior`)
	double sigT[3], alpha[3], Tc[3];
	for( int c = 0; c < 3; c++ )
		sssw::coefficients( albedo[c], d[c], sigT[c], alpha[c], Tc[c], turn );
	const double from[3] = { start[0], start[1], start[2] };
	double v[3];
	sssw::startWeights( from, v, Tc );
	const double dMin = std::min( d[0], std::min( d[1], d[2] ) );
	// off the entry point, into the medium (as the profile probe's restart)
	const double step = std::max( 1e-6, 1e-4 * dMin );

	double x, y, z;
	gmVector3 dir, pos;
	// in: cosine-weighted about -out, from just below `at`
	auto goIn = [&]( const gmVector3& at, const gmVector3& out ){
		const gmVector3 in = -out;
		gmVector3 ref = fabs( in[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 );
		gmVector3 a = cross( ref, in );
		a.normalize();
		gmVector3 b = cross( in, a );
		const double u = randDouble(), v = randDouble();
		sssw::cosineHemisphere( u, v, x, y, z );
		dir = a * x + b * y + in * z;
		dir.normalize();
		pos = at + in * step;
	};
	goIn( po, nOut );
	if( ends ) ends->in = dir;

	ray_t r;
	hit_t h;
	const int most = turn > 0.0 ? sssw::MAX_STEPS_TURNED : sssw::MAX_STEPS;
	for( int i = 0; i < most; i++ ){
		double w[3];
		const int ch = sssw::pickWeighted( Tc, v, randDouble(), w );
		if( ch < 0 )
			return false;
		const double t = sssw::distance( sigT[ch], randDouble() );
		// the nearest hit on this surface within t (on it alone: other surfaces
		//  inside, or coincident with its faces, are not the medium's boundary)
		r.set_dir( dir );
		r.set_origin( pos );
		double travelled = 0.0;
		bool out = false;
		if( checkIntersectionsOn( surface, r, 0.0, t, h, time ) ){
			travelled = h.getT();
			pi = r.get_p();
			ni = h.getNormal();
			out = true;
		}
		if( out ){
			sssw::leave( Tc, w, sigT, travelled );
			ni.normalize();
			if( dot( ni, dir ) < 0.0 )
				ni = -ni;
			if( turn > 0.0 && randDouble() < turn ){		// mirrored back inside, about the true face
				gmVector3 face;
				lampFace( surface, h, ni, face );
				goIn( pi, dot( face, dir ) < 0.0 ? -face : face );
				continue;
			}
			if( ends ){
				ends->out = dir;
				ends->ok = lampFace( surface, h, ni, ends->face );
				ends->hit = h;
			}
			T = gmVector3( Tc[0], Tc[1], Tc[2] );
			return Tc[0] + Tc[1] + Tc[2] > 0.0;
		}
		pos = pos + dir * t;
		sssw::scatter( Tc, w, sigT, alpha, t );
		if( std::max( Tc[0], std::max( Tc[1], Tc[2] ) ) < sssw::MIN_T )
			return false;
		const double u = randDouble(), v = randDouble();
		sssw::uniformSphere( u, v, x, y, z );
		dir = gmVector3( x, y, z );
	}
	return false;
}

gmVector3 Scene::calcSubsurface(surface_t* surface, material* surfaceMat,
		ray_t& ray, hit_t& hit, gmVector3 albedo, double time, surface_t* in, double lambda){

	const gmVector3 po = ray.get_p();
	gmVector3 ns = hit.getNormal();
	ns.normalize();
	gmVector3 ref = fabs( ns[0] ) < 0.9 ? gmVector3( 1, 0, 0 ) : gmVector3( 0, 1, 0 );
	gmVector3 ss = cross( ref, ns );
	ss.normalize();
	gmVector3 ts = cross( ns, ss );

	const gmVector3 d = surfaceMat->getSubsurfaceRadius();
	const int N = surfaceMat->getSubsurfaceSamples();
	const double dMin = std::min( d[0], std::min( d[1], d[2] ) );
	const int MAX_HITS = 8;

	gmVector3 sum( 0.0, 0.0, 0.0 );
	ray_t probe;
	hit_t probeHit;

	// stratification: the axis cycles normal, tangent, normal, tangent;
	//  channel, radius and angle are jittered strata over the N samples
	//  (random offsets per shading point, so strata don't line up in an image)
	//  On the camera ray's first hit the offsets are per pixel instead, and each
	//  of the pixel's S samples takes its own sub-stratum s of every stratum, so
	//  the pixel's S x N probes together are one stratified set (sampler.h);
	//  their light points cycle through the light's grid cells the same way.
	int axisOff, chOff, s = 0, S = 1, lightOff = -1;
	double rOff, phiOff;
	if( pixSamp.strata() ){
		uint64_t h = pixelHash( DIM_SSS );
		S = (int)nextPow2( (uint32_t)pixSamp.count );
		s = (int)shuffledK( h );
		axisOff = (int)( ( h & 3 ) + s ) % 4;
		chOff = (int)( ( ( h >> 2 ) % 3 ) + s ) % 3;
		rOff = ( ( h >> 8 ) & 0xffffff ) / 16777216.0;
		phiOff = ( ( h >> 32 ) & 0xffffff ) / 16777216.0;
		lightOff = (int)( ( h >> 56 ) & 0xff );
	}
	else if( surfaceMat->subsurfaceWalk() ){
		axisOff = chOff = 0;
		rOff = phiOff = 0.0;
	}
	else{
		axisOff = randInt( 0, 4 );  chOff = randInt( 0, 3 );
		rOff = randDouble();  phiOff = randDouble();
	}

	// the random walk (the default): N walks from the shading point, each lit
	//  by the direct light where it leaves; the same units as the profile's
	//  (both tend to A * E on a thick, flat, evenly lit part)
	if( surfaceMat->subsurfaceWalk() ){
		gmVector3 nOut = ns;
		if( dot( nOut, ray.get_dir_norm() ) > 0.0 )
			nOut = -nOut;		// the side the light comes in from
		for( int k = 0; k < N; k++ ){
			gmVector3 pi, ni, T;
			if( !sssWalk( surface, po, nOut, albedo, d, gmVector3( 1, 1, 1 ), time, pi, ni, T ) )
				continue;
			gmVector3 E = directIrradiance( pi, ni, time,
					lightOff >= 0 ? lightOff + s * N + k : -1, in, lambda );
			for( int c = 0; c < 3; c++ )
				sum[c] += T[c] * E[c];
		}
		return sum / (double)N;
	}
	for( int k = 0; k < N; k++ ){
		// the projection axis vz (the probe direction) and its disc vx, vy
		int ax = ( k + axisOff ) % 4;
		gmVector3 vx, vy, vz;
		if( ax == 0 || ax == 2 ){ vx = ss; vy = ts; vz = ns; }
		else if( ax == 1 ){ vx = ts; vy = ns; vz = ss; }
		else{ vx = ns; vy = ss; vz = ts; }

		int ch = ( k + chOff ) % 3;
		double ur = fmod( ( k + ( s + randDouble() ) / S ) / N + rOff, 1.0 );
		double r = cbSampleR( d[ch], ur ), rMax = cbRMax( d[ch] );
		if( r >= rMax )
			continue;
		// a golden-ratio sequence over the angle, jittered
		//  (sample s of the pixel takes sub-stratum s of the jitter; NOT the golden
		//  sequence over k*S+s: one sample's angles would then step 4*0.618 = 0.47,
		//  nearly half a turn, bunching into two directions; 25% more noise, measured)
		double phi = 2.0 * M_PI * fmod( phiOff + k * 0.6180339887498949
				+ ( s + randDouble() ) / ( N * S ), 1.0 );
		double l = 2.0 * sqrt( rMax * rMax - r * r );
		gmVector3 base = po + ( vx * cos( phi ) + vy * sin( phi ) ) * r - vz * ( 0.5 * l );

		// every hit on this surface along the segment
		gmVector3 hitP[MAX_HITS], hitN[MAX_HITS];
		int nFound = 0;
		// Each step restarts the probe just past the last hit: a sphere only
		//  reports its far side to a ray that starts inside it.
		// (well above sphere::intersect's 1e-10 inside/outside tolerance, or
		//  a tiny radius could find the same near hit twice)
		const double step = std::max( 1e-6, 1e-4 * dMin );
		probe.set_dir( vz );
		gmVector3 from = base;
		double left = l;
		for( int guard = 0; guard < 4 * MAX_HITS && nFound < MAX_HITS && left > 0.0; guard++ ){
			probe.set_origin( from );
			surface_t* s = checkIntersections( probe, 0.0, left, probeHit, time );
			if( s == NULL )
				break;
			gmVector3 at = probe.get_p();
			if( s == surface ){
				hitP[nFound] = at;
				hitN[nFound] = probeHit.getNormal();
				nFound++;
			}
			from = at + vz * step;
			left -= probeHit.getT() + step;
		}
		if( nFound == 0 )
			continue;
		int pick = std::min( (int)( randDouble() * nFound ), nFound - 1 );
		gmVector3 pi = hitP[pick], ni = hitN[pick];
		ni.normalize();

		// pdf of pi over all 3 axes x 3 channels (pbrt's Pdf_Sp)
		gmVector3 dv = po - pi;
		double dl[3] = { dot( dv, ss ), dot( dv, ts ), dot( dv, ns ) };
		double nl[3] = { dot( ni, ss ), dot( ni, ts ), dot( ni, ns ) };
		double rProj[3] = { sqrt( dl[1]*dl[1] + dl[2]*dl[2] ),
							sqrt( dl[2]*dl[2] + dl[0]*dl[0] ),
							sqrt( dl[0]*dl[0] + dl[1]*dl[1] ) };
		const double axisProb[3] = { 0.25, 0.25, 0.5 };
		double pdf = 0.0;
		for( int a = 0; a < 3; a++ ){
			double rp = std::max( rProj[a], 1e-6 * dMin );
			for( int c = 0; c < 3; c++ )
				if( rp < cbRMax( d[c] ) )
					pdf += cbPdfArea( rp, d[c] ) * fabs( nl[a] ) * axisProb[a] / 3.0;
		}
		pdf /= nFound;
		if( pdf <= 0.0 )
			continue;

		gmVector3 E = directIrradiance( pi, ni, time,
				lightOff >= 0 ? lightOff + s * N + k : -1, in, lambda );
		if( E[0] + E[1] + E[2] <= 0.0 )
			continue;

		// the profile at the true 3D distance (pbrt's Sp)
		double rr = std::max( dv.length(), 1e-6 * dMin );
		for( int c = 0; c < 3; c++ )
			sum[c] += albedo[c] * cbPdfArea( rr, d[c] ) * E[c] / pdf;
	}

	return sum / (double)N;
}

gmVector3 Scene::calcReflectColor(material* surfaceMat, ray_t& ray, hit_t& hit, 
		int recDepth, int numRaysToCast, double time){


	gmVector3 avgReflectCol,
			  normal = hit.getNormal(),
			  dirNorm = ray.get_dir_norm(),
			  // calculate the next ray direction
			  r = dirNorm - 2 * ( dot(dirNorm, normal) ) * normal;

	int rayModifier = 0;

	// optimize the glossy step so it doesn't supersample
	//  unnecessarily.
	if( surfaceMat->getGloss() <= 0 )
			numRaysToCast = 1;

	// this loop super-samples the reflective rays cast
	for( int count=0; count < numRaysToCast; count++){

		// the reflected ray's direction (sampled if the surface is glossy)
		gmVector3 rPrime;

		double glossIndex = surfaceMat->getGloss();
		// the ray's weight: G2/G1 for a rough surface (microfacet.h), else 1
		double weight = 1.0;

		// a glossy material is a rough GGX mirror (mrt-95), unless `gloss_cone on`
		if( glossIndex > 0 && !settings.glossCone ){
			const gmVector3 nf = dot( dirNorm, normal ) < 0.0 ? normal : -normal;
			const double a = ggx::glossAlpha( glossIndex );
			const double u1 = randDouble();
			const double u2 = randDouble();
			const gmVector3 wm = ggx::sampleRoughNormal( dirNorm, nf, a, u1, u2 );
			rPrime = dirNorm - 2 * ( dot( dirNorm, wm ) ) * wm;
			weight = ggx::roughWeight( dirNorm, rPrime, nf, a, false );
		}
		// the 2007 cone
		else if( glossIndex > 0 ){

			// calculate the 
			gmVector3 w = r / r.length();

			// get u and v
			gmVector3 t = w;

			// determine the lowest magnitude coord in t and set it to "1"
			if( t[0] < t[1] ){

				if( t[0] < t[2] )
					t[0] = 1.0;
				else
					t[2] = 1.0;
			}
			else if( t[2] < t[1] ){

				if( t[2] < t[0] )
					t[2] = 1.0;
				else
					t[0] = 1.0;
			}
			else
				t[1] = 1;

			// calculate the orthonormal vectors
			gmVector3 theCross = cross(t,w);
			gmVector3 u = theCross / theCross.length();
			gmVector3 v = cross( w, u );

			// jitter t of the reflection ray
			double xRand, 
				   yRand;

			do { // Rejection sampling
				xRand = randDouble();
				yRand = randDouble();
			}while( ((xRand*xRand) + (yRand*yRand)) > 1 );

			// calculate the coefficient to the u and v vectors
			double uCoeff = -(glossIndex/2) + (xRand*glossIndex);
			double vCoeff = -(glossIndex/2) + (yRand*glossIndex);

			//cerr << "inhere" << endl;
			rPrime = r + u*uCoeff + v*vCoeff;
		}
		else{
			//cerr << "gothere" << endl;
			rPrime = r;
		}

		if( rPrime.length() <= gmEPSILON ){
			cerr << "rPrime" << endl;
		}

		ray_t nextRay;
		// initialize the next ray to be cast
		nextRay.set_origin(ray.get_p());
		nextRay.set_dir(rPrime);
		// a sharp mirror carries the ray differentials (texfilter.h)
		if( glossIndex <= 0 && ray.diff.valid && texfilter::enabled ){
			const gmVector3 p = ray.get_p();
			const texfilter::Footprint fp = texfilter::footprint( ray.diff, hit, p );
			gmVector3 dndx, dndy;
			texfilter::normalDerivs( hit, p, fp, dndx, dndy );
			nextRay.diff = texfilter::transfer( ray.diff, p, fp, normal, dndx, dndy,
				[]( const gmVector3& d, const gmVector3& n, gmVector3& out ){
					out = d - 2 * ( dot( d, n ) ) * n;
					return true;
				} );
		}

		// a rough mirror's ray below the surface carries nothing (it still counts)
		if( weight <= 0.0 )
			continue;

		// using "tempColor" may be unnecessary, but it keeps things clear
		gmVector3 tempColor = castRay(nextRay, 
				gmEPSILON, std::numeric_limits<double>::infinity(),
				time, recDepth);

		// this 'if' makes it so that the bg color is not reflected
		//  by the reflected surfaces in the scene.
		if( tempColor == scene.getBGColor() ){
			// modify the ray count in the division of the avg color
			//  so that this ray is not included. Not for a rough GGX mirror
			//  (mrt-95): its estimate averages every ray it sends, a ray to the
			//  background adding black (what a sharp Whitted mirror shows for the
			//  background); dropping them brightened a glossy reflection of an
			//  object against the background. Path mode adds the background
			//  colour instead, so the two agree only on a black background
			if( !( glossIndex > 0 && !settings.glossCone ) )
				rayModifier++;
			// add 0 color to the average color
			tempColor = gmVector3();
		}

		avgReflectCol += tempColor * weight;
	}

	avgReflectCol = avgReflectCol/max( 1 , (numRaysToCast - rayModifier) );
	
	return avgReflectCol;
}


bool Scene::refractRay(gmVector3 d, gmVector3 n, double nIndex, double ntIndex,
		ray_t& t, double dDOTn){

	// ray direction
	gmVector3 dir;

	// first, calculate the square root whether or not there is refraction
	double underSqrt = ( 1 - (( 1/pow(ntIndex,2) )*pow(nIndex,2)*( 1-pow(dDOTn,2))));

	if( underSqrt < 0 )
		return false;
	else{

		underSqrt = sqrt(underSqrt);

		// this calculates the direction of the transmitted ray
		dir = (1/ntIndex)*(nIndex*(d-n*dDOTn)) - n*underSqrt;
		//dir.normalize();

		t.set_dir(dir);

		return true;
	}
}


gmVector3 Scene::calcRefractColor(material* surfaceMat, ray_t& ray, hit_t& hit, 
		gmVector3 reflectCol, int recDepth, int numRaysToCast, double time){

	ray_t tRay;					// the transmitted ray
	gmVector3 transmitCol;		// the color returned by the transmitted ray
	double c = 1.0;
	double kr = 1.0,			// extinction coefficients
		   kg = 1.0,
		   kb = 1.0;			// the good
	double nt = 1.0,
		   n = 1.0;

	// pre-calc dot(dir, surfaceNormal)
	double dDOTn = dot( ray.get_dir_norm(), hit.getNormal());

	// catches the return from refractRay
	bool canRefract = false;

	// if the dot product of ray.dir ( d ) and the surface normal ( n )
	//  is < 0 then the ray has arrived from outside of the sphere
	if( dDOTn < 0 ){
		
		n = 1.0;//ray.get_refr_index();
		nt = surfaceMat->getRefractIndex();
		//surfaceMat->setLastRefrIndex( n );


		// transmit a bent ray from the index of the 
		//  environment(1.0) into the object
		canRefract = refractRay( ray.get_dir_norm(), hit.getNormal(), 
				n, nt, tRay, dDOTn);
		
		// calculate c
		c = dot( -ray.get_dir_norm(), hit.getNormal() );
	}
	else{
		// get the refraction extinction of the surface's material
		gmVector3 extinction = surfaceMat->getRefractExtinction();

		// calculate the final extinction coeffs
		kr = exp( ( -1 * extinction[0] * hit.getT() ) );
		kg = exp( ( -1 * extinction[1] * hit.getT() ) );
		kb = exp( ( -1 * extinction[2] * hit.getT() ) );

		n = surfaceMat->getRefractIndex();
		nt = 1.0;//ray.get_refr_index();
		//surfaceMat->setLastRefrIndex( n );

		canRefract = refractRay( ray.get_dir_norm(), -hit.getNormal(), 
				n, nt, tRay, dDOTn);

		if( testPixel ){
			cerr << endl << "tRay.get_dir_norm(): " << tRay.get_dir_norm() << endl
				<< "n: " << n << endl << "nt: " << nt << endl;
		}
	
		// if the transmit color is != NULL
		if( canRefract ){
			c = dot( tRay.get_dir_norm(), hit.getNormal() );
		}
		else{
			// total internal reflection //
			// attenuate the pre-established finalColor
			transmitCol[0] = kr*reflectCol[0];
			transmitCol[1] = kg*reflectCol[1];
			transmitCol[2] = kb*reflectCol[2];
			
			//return this color, at this point
			return transmitCol;
		}
	}

	// super-sample the rays(when blur > 0
	gmVector3 avgRefractCol = gmVector3();

	if(surfaceMat->getBlur() <= 0)
		numRaysToCast = 1;

	// this loop super-samples the reflective rays cast
	for( int count=0; count < numRaysToCast; count++){

		gmVector3 tPrime,
				  t = tRay.get_dir_norm();
		double blurIndex = surfaceMat->getBlur();

		tPrime = t;
		// the ray's weight: G2/G1 through a rough surface (microfacet.h), else 1;
		//  microTIR: the sampled microfacet reflects it all (the TIR case below)
		double weight = 1.0;
		bool microTIR = false;

		// a blurry material is a rough GGX dielectric (mrt-95), unless `gloss_cone on`:
		//  the incoming ray refracts about a sampled visible microfacet normal
		if( blurIndex > 0 && !settings.glossCone ){
			const gmVector3 d = ray.get_dir_norm();
			const gmVector3 nf = dDOTn < 0 ? hit.getNormal() : -hit.getNormal();
			const double a = ggx::blurAlpha( blurIndex, surfaceMat->getRefractIndex() );
			const double u1 = randDouble();
			const double u2 = randDouble();
			const gmVector3 wm = ggx::sampleRoughNormal( d, nf, a, u1, u2 );
			ray_t mRay;
			if( dot( d, wm ) >= 0.0 )
				weight = 0.0;		// a back-facing microfacet (rounding at grazing): lost, as in path mode
			else if( refractRay( d, wm, n, nt, mRay, dot( d, wm ) ) ){
				tPrime = mRay.get_dir();
				weight = ggx::roughWeight( d, tPrime, nf, a, true );
			}
			else
				microTIR = true;
		}
		// the 2007 cone
		else if( blurIndex > 0 ){

			// calculate the 
			gmVector3 w = t / t.length();

			// get u and v
			gmVector3 r = w;

			// determine the lowest magnitude coord in t and set it to "1"
			if( r[0] < r[1] ){

				if( r[0] < r[2] )
					r[0] = 1.0;
				else
					r[2] = 1.0;
			}
			else if( r[2] < r[1] ){

				if( r[2] < r[0] )
					r[2] = 1.0;
				else
					r[0] = 1.0;
			}
			else
				r[1] = 1;

			// calculate the orthonormal vectors
			gmVector3 crossProd = cross(r,w);
			gmVector3 u = crossProd / gmVector3(crossProd).length();
			gmVector3 v = cross( w, u );

			// jitter t of the reflection ray
			double xRand, 
				   yRand;

			do { // Rejection sampling
				xRand = randDouble();
				yRand = randDouble();
			}while( ((xRand*xRand) + (yRand*yRand)) > 1 );

			// calculate the coefficient to the u and v vectors
			double uCoeff = -(blurIndex/2) + (xRand*blurIndex);
			double vCoeff = -(blurIndex/2) + (yRand*blurIndex);

			tPrime = t + u*uCoeff + v*vCoeff;
		}
		//else //tRay.dir is already set properly

		tRay.set_dir( tPrime );
		tRay.set_origin( ray.get_p() );
		//tRay.set_refr_index( nt );
		// a clear refraction carries the ray differentials (texfilter.h): the offset
		//  rays bend by refractRay too, with the same arguments
		if( blurIndex <= 0 && ray.diff.valid && texfilter::enabled ){
			const gmVector3 p = ray.get_p();
			const texfilter::Footprint fp = texfilter::footprint( ray.diff, hit, p );
			gmVector3 dndx, dndy;
			texfilter::normalDerivs( hit, p, fp, dndx, dndy );
			const bool entering = dDOTn < 0;
			tRay.diff = texfilter::transfer( ray.diff, p, fp, hit.getNormal(), dndx, dndy,
				[&]( const gmVector3& d, const gmVector3& nrm, gmVector3& out ){
					ray_t tmp;
					if( !refractRay( d, entering ? nrm : -nrm, n, nt, tmp, dot( d, nrm ) ) ) return false;
					out = tmp.get_dir();
					return true;
				} );
		}

		// cast a ray and get the transmitted color
		if( microTIR )
			transmitCol = reflectCol;
		else if( weight <= 0.0 )
			transmitCol = gmVector3();
		else
			transmitCol = castRay(tRay, 
					gmEPSILON, std::numeric_limits<double>::infinity(),
					time, recDepth) * weight;

		// calculate the reflectance: Schlick with c on the air side (entering: the
		//  incident cosine; leaving: the transmitted one) and r0 from the relative
		//  index, the same on both sides. ((nt-1)/(nt+1))^2 gave r0 = 0 on exit
		//  (nt = 1), so light left glass with no Fresnel reflection (audit #9b)
		double r0 = pow( (n - nt), 2 ) / pow( (n + nt), 2 );
		double R = r0 + ( 1 - r0 ) * pow( ( 1 - c ) , 5 );

		// the final, attenuated, refracted color
		gmVector3 refractCol;
		
		// this 'if' makes it so that the bg color is not reflected
		//  by the reflected surfaces in the scene.
		//if( transmitCol == scene.getBGColor() )
		//	transmitCol = reflectCol;

		// actually attenuating the ray color produced by all of the above code
		refractCol[0] = kr * ( (R * reflectCol[0]) + ((1 - R) * transmitCol[0]));
		refractCol[1] = kg * ( (R * reflectCol[1]) + ((1 - R) * transmitCol[1]));
		refractCol[2] = kb * ( (R * reflectCol[2]) + ((1 - R) * transmitCol[2]));

		avgRefractCol += refractCol;
	}
	
	return avgRefractCol/numRaysToCast;
}

bool Scene::calcEdge( surface_t* surface, ray_t& ray, hit_t& hit ){

	// get the edge thickness
	material* surfaceMat = surface->getMaterial();
	double e = surfaceMat->getEdgeThickness();

	if( ! strcmp( surface->name(), "sphere" ) ){
		// determine if the angle between the normal at the
		//  hit point of the surface and the eye direction
		//  is [ -e, e ]

		// calc the dot product of the eye and surface normal at hit.t
		double EdotN = dot( ray.get_dir(), hit.getNormal() );
	
		// if the dot product is within the threshold
		//  of the edge thickness, ...
		if( (EdotN > -e) && (EdotN <= e) ){
			// ... return the edge color.
			return true;
		}
		else
			return false;
	}
	/*else if( ! strcmp( surface->name(), "polygon" ) ){
		gmVector3 p = ray.get_p();
		
		plane dPlane = ((polygon*)surface)->getFace(hit.getHitFaceIndex());

		// iterate over the vertices, 
		//  until we determine an edge or
		//  cannot check any more vertices.
		for(int v=1; v <= dPlane.getNumVertices(); v++ ){

			gmVector4 vert0,
					  vert1;

			if( v == dPlane.getNumVertices() ){
				vert0 = dPlane.getVertex( 0 );
				vert1 = dPlane.getVertex( v-1 );
			}
			else{
				vert0 = dPlane.getVertex( v );
				vert1 = dPlane.getVertex( v-1 );
			}

			gmVector3 v0 = FourToThree( &vert0 ),
					  v1 = FourToThree( &vert1 );

			gmVector3 edge = v1 - v0;

			gmVector3 normal = hit.getNormal();		// get the normal of the surface hit

			int u, v;
			
			// determine which axis plane to which to flatten the surface
			if( ( gmAbs(edge[2]) > gmAbs(edge[0]) ) && 
					( gmAbs(edge[2]) > gmAbs(edge[1]) ) )
			{
				u = 0;
				v = 1;
			}
			else if( gmAbs(edge[1]) > gmAbs(edge[0]) ){
				u = 0;
				v = 2;
			}
			else{
				u = 1;
				v = 2;
			}

			// compute the coordinate on the line where the tangent extends to the point
			double t = ( ( (p[u] - v0[u])*(v1[u] - v0[u]) ) + ( (p[v] - v0[v])*(v1[v] - v0[v]) ) );
			t = t / ( v1 - v0 ).length();

			double x_t = v0[u] + t * (v1[u] - v0[u]),
				   y_t = v0[v] + t * (v1[v] - v0[v]);

			// calculate the distance that p is from point (x,y) on the line
			double distance = sqrt( (p[u] - x_t) + (p[v] - y_t) );

			if( distance <= e )
				return true;
			else
				return false;
		}
	}*/

	return false;
}

// Leister's sawtooth (Eq.2, Eq.3): (x mod a)/a as a continuous ramp in [0,1)
// on BOTH sides of zero. For x < 0 the paper writes (a - |x| mod a)/a, which is
// the same ramp; C's fmod would give a negative remainder there instead.
static inline double leisterSawtooth( double x, double a ){
	double q = x / a;
	double b = q - floor( q );
	return ( b >= 1.0 ) ? 0.0 : b;	// q tiny and negative can round to 1
}

// Leister's union (Eq.4): x1 U x2 = max(x1,x2) if x2 >= 0, min(x1,-x2) if x2 < 0.
// A negative weight (c < 0) makes x2 negative and turns the union into an
// intersection of the light parts: the cross-hatch of Fig. 2(4).
static inline double leisterUnion( double x1, double x2 ){
	return ( x2 >= 0 ) ? max( x1, x2 ) : min( x1, -x2 );
}

// calculate the copperplate engraving hatching pattern(s)
//
// Leister, "Computer Generated Copper Plates", CGF 13(1) 1994, Eq.5:
//   kappa = U_i( c_i*b_i ) U r*c0  +  Sum_i( d_i*b_i )  +  r*d0  +  (h - hb)*hf
// b_i: the sawtooth of lamina i's plane equation at the hit point (Eq.3);
// r:   the optional depth-ring term (lambda mod a0)/a0 (Eq.2), off unless the
//      hatch block sets `ring a0 c0 d0` (or `legacy_rings`, see hatch_set.h);
// h:   the brightness of the shaded colour.
// kappa >= 0.5 is paper (white), below is ink. See docs/notes/leister-check.md.
gmVector3 Scene::calcHatching(surface_t* surface, ray_t& ray, hit_t& hit,
		gmVector3 finalColor){

	gmVector3 t = ray.get_p();
	material* surfaceMat = surface->getMaterial();
	hatch_set* hatches = surfaceMat->getHatches();

	double h = (finalColor[0] + finalColor[1] + finalColor[2]) / 3.0,
		   thickness = ( h - hatches->get_hb() ) * hatches->get_hf();

	double unionPart = 0.0;		// U_i c_i*b_i
	double theSum = 0.0;		// Sum_i d_i*b_i

	for( int i=0; i < hatches->numOfLamina(); i++ ){

		lamina* lam = hatches->getLamina(i);
		const gmVector4& e = *lam->_e;

		// the plane equation f_i = e_i . (t, 1), then the sawtooth b_i
		double f = e[0]*t[0] + e[1]*t[1] + e[2]*t[2] + e[3],
			   b = leisterSawtooth( f, lam->_a );

		double CtimesB = lam->_c * b;
		unionPart = ( i == 0 ) ? CtimesB : leisterUnion( unionPart, CtimesB );
		theSum += lam->_d * b;
	}

	// the depth-ring term and the brightness term join ONCE, outside the loop
	if( hatches->hasRing() ){
		double r = leisterSawtooth( hit.getT(), hatches->get_a0() );
		unionPart = leisterUnion( unionPart, r * hatches->get_c0() );
		theSum += r * hatches->get_d0();
	}

	double kappa = unionPart + theSum + thickness;
	
	if( kappa >= 0.5 ){
		// paper: flat paper_color (default white), optionally tinted by the shaded colour
		gmVector3 paper = hatches->getPaperColor();
		double m = hatches->getPaperMix();
		if( m > 0.0 )
			paper = paper * ( 1.0 - m ) + finalColor * m;
		return paper;
	}
	else
		return hatches->hasInkColor() ? hatches->getInkColor() : surfaceMat->getEdgeColor();
}

// PCG3D integer hash: Jarzynski & Olano, "Hash Functions for GPU Rendering",
// JCGT 9(3), 2020 (pcg3d). Three well-mixed 32-bit words from three.
static inline void pcg3d( uint32_t& x, uint32_t& y, uint32_t& z ){
	x = x * 1664525u + 1013904223u;
	y = y * 1664525u + 1013904223u;
	z = z * 1664525u + 1013904223u;
	x += y*z; y += z*x; z += x*y;
	x ^= x >> 16; y ^= y >> 16; z ^= z >> 16;
	x += y*z; y += z*x; z += x*y;
}

// ray-traced stippling (begin_stipple, stipple_set.h)
//
// The tone h is the shaded brightness, exactly as calcHatching uses it, so
// lights, soft shadows, SSS glow and reflections all drive the dots. The ink
// fraction is that of a one-lamina hatch with c 0, d 1:
//   ink = 0.5 + hf*(hb - h), clamped to 0..1.
// Dot centres: one per cell of a 3D grid of pitch 'spacing' in the object's
// own frame (surface_t::objectPoint), moved by a hashed offset of up to
// +-0.4*jitter cell per axis: Worley's cellular texture lookup ("A Cellular
// Texture Basis Function", SIGGRAPH 1996): hash the 27 neighbouring cells,
// no storage, deterministic, thread-safe. jitter 0 is the regular grid that
// Leister's two-lamina union draws (Fig. 2(3a)); jitter 1 keeps the centres
// at least 0.2 spacing apart, so they stay evenly spread (a stratified,
// blue-ish noise; not an exact Poisson-disk set).
// A point is ink if it lies within r of a dot centre: the surface cuts the
// balls of radius r into dots. The cut of a 3D ball field covers the same
// fraction of a surface as the balls fill of space, so r comes from the
// volume, 4/3 pi r^3 / spacing^3 = ink (the 3D form of pi r^2 / spacing^2).
// Light tones get fewer, slightly smaller dots; past ink 0.75, r grows to
// 1.1 cell so the dots merge into solid ink in deep shadow. The edges are
// hard; the supersampling anti-aliases them.
gmVector3 Scene::calcStippling(surface_t* surface, ray_t& ray,
		gmVector3 finalColor, double time){

	material* surfaceMat = surface->getMaterial();
	stipple_set* st = surfaceMat->getStipple();

	double h = ( finalColor[0] + finalColor[1] + finalColor[2] ) / 3.0;
	double ink = 0.5 + st->get_hf() * ( st->get_hb() - h );

	bool isInk;
	if( ink <= 0.0 )
		isInk = false;
	else if( ink >= 1.0 )
		isInk = true;
	else{
		// dot radius in cells
		double r = cbrt( 3.0 * ink / ( 4.0 * M_PI ) );
		if( ink > 0.75 ){
			double s = ( ink - 0.75 ) / 0.25;
			s = s * s * ( 3.0 - 2.0 * s );		// smoothstep
			r = r + ( 1.1 - r ) * s;
		}
		double r2 = r * r;

		gmVector3 q = surface->objectPoint( ray.get_p(), time ) * ( 1.0 / st->getSpacing() );
		double fx = floor( q[0] ), fy = floor( q[1] ), fz = floor( q[2] );
		int64_t cx = (int64_t)fx, cy = (int64_t)fy, cz = (int64_t)fz;
		double px = q[0] - fx, py = q[1] - fy, pz = q[2] - fz;	// in the cell, 0..1

		double amp = 0.8 * st->getJitter();		// offsets in [-0.4, 0.4] * jitter
		uint32_t seed = st->getSeed();
		isInk = false;
		// centres in cells beyond the 27 are > 1.1 cell away: r <= 1.1 needs only these
		for( int dz = -1; dz <= 1 && !isInk; dz++ )
		for( int dy = -1; dy <= 1 && !isInk; dy++ )
		for( int dx = -1; dx <= 1 && !isInk; dx++ ){
			uint32_t hx = (uint32_t)( cx + dx ) + seed * 0x9E3779B9u,
					 hy = (uint32_t)( cy + dy ) + seed * 0x85EBCA6Bu,
					 hz = (uint32_t)( cz + dz );
			pcg3d( hx, hy, hz );
			const double u = 1.0 / 4294967296.0;
			double ox = dx + 0.5 + amp * ( hx * u - 0.5 ) - px,
				   oy = dy + 0.5 + amp * ( hy * u - 0.5 ) - py,
				   oz = dz + 0.5 + amp * ( hz * u - 0.5 ) - pz;
			if( ox*ox + oy*oy + oz*oz <= r2 )
				isInk = true;
		}
	}

	if( isInk )
		return st->hasInkColor() ? st->getInkColor() : surfaceMat->getEdgeColor();

	gmVector3 paper = st->getPaperColor();
	double m = st->getPaperMix();
	if( m > 0.0 )
		paper = paper * ( 1.0 - m ) + finalColor * m;
	return paper;
}

gmVector3 Scene::surfaceAlbedo( surface_t* surface, ray_t& ray, hit_t& hit, double time ){
	material* surfaceMat = surface->getMaterial();
	gmVector3 matColor = gmVector3();
	// if the material has a texture map,
	if( surfaceMat->isTextureMapped() ){
		// get the color from the texture map
		matColor = calcTexColor( surface, ray, hit, time );
	}
	else{
		matColor  = surfaceMat->getColor();
	}
	// UV images (meshes with OBJ vt; material.h): colour, then the normal map
	//  tilts the normal in the corner-interpolated tangent frame (mesh.h)
	// texture filtering (texfilter.h): the footprint of this ray's pixel here; none
	//  (point samples, as before) when it is off or the ray has no differentials
	const texfilter::Footprint fp = texfilter::footprint( ray.diff, hit, ray.get_p() );
	hit.mapRough = -1.0;  hit.mapSpec = 1.0;  hit.bumpVar = 0.0;		// mrt-194 (hit.h)
	if( surfaceMat->usesUVs() && hit.hasUV() ){
		const double u = hit.getU() * surfaceMat->getUScale(), v = hit.getV() * surfaceMat->getVScale();
		double dudx = 0, dvdx = 0, dudy = 0, dvdy = 0;
		const bool filt = fp.valid && texfilter::uvDerivs( hit, fp, dudx, dvdx, dudy, dvdy );
		if( filt ){
			const double su = surfaceMat->getUScale(), sv = surfaceMat->getVScale();
			dudx *= su;  dudy *= su;  dvdx *= sv;  dvdy *= sv;
		}
		auto lookup = [&]( image_texture* t ){
			return filt ? t->filter( u, v, dudx, dvdx, dudy, dvdy ) : t->sample( u, v );
		};
		if( image_texture* cm = surfaceMat->getColorMap() )
			matColor = lookup( cm );
		// mrt-194: the highlight's maps (material.h), and the slope variance the footprint
		//  averaged out of the normal map (skin.h): mean of the squares less the square
		//  of the mean, the two axes' mean, at the normal map's strength
		if( image_texture* rm = surfaceMat->getRoughMap() )
			hit.mapRough = std::min( 1.0, std::max( 0.0, lookup( rm )[0] ) );
		if( image_texture* sm = surfaceMat->getSpecMap() )
			hit.mapSpec = std::min( 1.0, std::max( 0.0, lookup( sm )[0] ) );
		if( image_texture* sl = surfaceMat->getSlopeMap() ){
			if( filt && hit.hasTangent() ){
				const gmVector3 mo = sl->filter( u, v, dudx, dvdx, dudy, dvdy );
				const double S = surfaceMat->getNormalStrength();
				hit.bumpVar = 0.5 * S * S * std::max( 0.0, mo[2] - mo[0] * mo[0] - mo[1] * mo[1] );
			}
		}
		image_texture* nm = surfaceMat->getNormalMap();
		if( nm && hit.hasTangent() ){
			gmVector3 n = hit.getNormal();
			double nl = n.length();
			gmVector3 t = hit.getTangent();
			if( nl > 1e-12 ){
				n = n * ( 1.0 / nl );
				t = t - n * dot( t, n );
				double tl = t.length();
				if( tl > 1e-12 ){
					t = t * ( 1.0 / tl );
					gmVector3 b = cross( n, t ) * hit.getTangentSign();
					gmVector3 c = lookup( nm );		// OpenGL: x = +u, y = +v
					const double S = surfaceMat->getNormalStrength();
					// z kept off the surface so the normal never turns past it
					gmVector3 nb = t * ( ( 2.0 * c[0] - 1.0 ) * S ) + b * ( ( 2.0 * c[1] - 1.0 ) * S )
						+ n * std::max( 0.1, 2.0 * c[2] - 1.0 );
					double bl = nb.length();
					if( bl > 1e-12 ) hit.setNormal( nb * ( 1.0 / bl ) );
				}
			}
		}
	}
	// a solid procedural texture (procedural_texture.h), in the object's own
	//  frame so it sticks to moving objects; its bump tilts the normal that
	//  shading, subsurface and reflection all see from here on
	if( surfaceMat->hasProcTexture() ){
		procedural_texture* pt = surfaceMat->getProcTexture();
		gmVector3 p = ray.get_p();
		auto toObject = [&]( const gmVector3& w ){ return surface->objectPoint( w, time ); };
		if( fp.valid ){
			gmVector3 ox, oy;
			texfilter::objectFootprint( fp, p, toObject, ox, oy );
			matColor = pt->colorFiltered( toObject( p ), ox, oy );
			if( pt->getBump() != 0.0 )
				hit.setNormal( pt->bumpNormalFiltered( hit.getNormal(), p, toObject,
					0.5 * ( fp.dpdx.length() + fp.dpdy.length() ), ox, oy ) );
		}
		else{
			matColor = pt->color( surface->objectPoint( p, time ) );
			if( pt->getBump() != 0.0 )
				hit.setNormal( pt->bumpNormal( hit.getNormal(), p,
					[&]( const gmVector3& w ){ return surface->objectPoint( w, time ); } ) );
		}
	}
	return matColor;
}

gmVector3 Scene::calcPointColor(surface_t* surface, ray_t& ray, hit_t& hit, 
		gmVector3 eye, int recDepth, double time){

	// get the surface's material
	material* surfaceMat = surface->getMaterial();
 
	// this is the structure that will be ultimately returned
	gmVector3 finalColor = gmVector3(.5,.5,.5);

	///////////////
	// Edge Drawing 
	////////////////
	
	// the camera ray's first hit: note its albedo and normal for the denoiser
	//  (below, once the colour is known), and whether it is ink (never denoised)
	const bool firstHit = pixSamp.primary && !pixSamp.hit;
	if( firstHit ){
		pixSamp.hit = true;
		pixSamp.ink = surfaceMat->hasNprEdges() || surfaceMat->hasHatches() || surfaceMat->hasStipple();
		gmVector3 nn = hit.getNormal();
		double len = nn.length();
		pixSamp.normal = len > 0.0 ? nn / len : nn;
	}

	// if this object has edges, ...
	if( surfaceMat->hasEdges()  ){
		if( calcEdge( surface, ray, hit ) ){
			if( firstHit ) pixSamp.albedo = surfaceMat->getEdgeColor();
			return surfaceMat->getEdgeColor();
		}
	}
	
	/////////////
	// Tex Mapping
	///////////////

	gmVector3 matColor = surfaceAlbedo( surface, ray, hit, time );

	// UPDATE the final color
	finalColor = matColor;
	if( firstHit )
		pixSamp.albedo = matColor;

	// a physically based metal shades itself (metal.cc); ink still applies
	if( surfaceMat->isMetal() ){
		finalColor = calcMetalColor( surface, surfaceMat, ray, hit, recDepth, time );
		if( surfaceMat->hasStipple() )
			return calcStippling( surface, ray, finalColor, time );
		if( surfaceMat->hasHatches() )
			return calcHatching( surface, ray, hit, finalColor );
		return finalColor;
	}

	//////////////
	// Phong Shading
	/////////////////

	if( surfaceMat->hasShadingOn() ){
		if( surfaceMat->hasSubsurface() ){
			// part of the diffuse is scattered beneath the surface instead;
			//  hatching below then sees the glow in the shaded brightness h
			double k = surfaceMat->getSubsurfaceStrength();
			// two statements: both draw random numbers, and the order of the
			//  operands of '+' is up to the compiler (same --seed, same image)
			finalColor = calcPhongColor(surfaceMat, ray, hit, matColor, time, eye, 1.0 - k);
			finalColor += calcSubsurface(surface, surfaceMat, ray, hit, matColor, time) * k;
		}
		else
			// calculate the phong color
			finalColor = calcPhongColor(surfaceMat, ray, hit, finalColor, time, eye);
	}
	else{
		// return the mat color
		return finalColor;
	}

	// if the recursion is shallow enough, 
	//  enable super-sampling of the reflection ray.
	unsigned numRaysToCast = 1;
	if( recDepth < 2 ){
		numRaysToCast = 5;
	}

	// reflected and refracted rays are not the camera ray's first hit
	pixSamp.primary = false;

	// increment the recursion depth
	recDepth++;

	////////////
	// Reflection
	//////////////

	gmVector3 reflectColor = gmVector3();
	if( surfaceMat->isReflective() && recDepth < 10 ){

		reflectColor = calcReflectColor(surfaceMat, ray, hit, 
				recDepth, numRaysToCast, time);

		finalColor[0] = finalColor[0] + ( ( 1-finalColor[0] )*reflectColor[0]*surfaceMat->getReflect()[0] );
		finalColor[1] = finalColor[1] + ( ( 1-finalColor[1] )*reflectColor[1]*surfaceMat->getReflect()[1] );
		finalColor[2] = finalColor[2] + ( ( 1-finalColor[2] )*reflectColor[2]*surfaceMat->getReflect()[2] );
	}

	////////////
	// Refraction
	//////////////

	gmVector3 refractColor = gmVector3();
	// if this surface has refractive components (is dielectric)
	if( surfaceMat->isDielectric() && recDepth < 10 ){

		refractColor = calcRefractColor(surfaceMat, ray, hit, reflectColor, 
				recDepth, numRaysToCast, time);


		finalColor[0] = finalColor[0] + (( 1-finalColor[0])*refractColor[0]);
		finalColor[1] = finalColor[1] + (( 1-finalColor[1])*refractColor[1]);
		finalColor[2] = finalColor[2] + (( 1-finalColor[2])*refractColor[2]);
		//
		//finalColor = refractColor;
	}
	
	//////////////
	// Stippling (wins over hatching if a material has both)
	/////////////////////////////////
	if( surfaceMat->hasStipple() ){
		return calcStippling( surface, ray, finalColor, time );
	}

	//////////////
	// Copperplate Engraved Hatching
	/////////////////////////////////
	if( surfaceMat->hasHatches() ){
		return calcHatching( surface, ray, hit, finalColor );
	}

	return finalColor;
}


