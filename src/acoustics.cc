// *****************************************************************************
//    file: acoustics.cc
// purpose: Room impulse responses by geometric acoustics (see acoustics.h).
// *****************************************************************************

#include "acoustics.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <cctype>
#include <thread>

#include "scene.h"
#include "rng.h"

namespace acoustics {

const double BAND_HZ[NB] = { 125, 250, 500, 1000, 2000, 4000, 8000 };

// ---------------------------------------------------------------------------
// materials
// ---------------------------------------------------------------------------

// Absorption per octave band, 125 Hz .. 8 kHz. All but water come from the
// pyroomacoustics materials.json table, which its docs credit to Vorlander,
// "Auralization" (2008), appendix A. Water is the "water surface" row in Everest's
// Master Handbook of Acoustics, quoted second-hand. Scattering is a rough share per
// surface finish (Vorlander's ~0.1 for flat walls, more for rough stone and soft
// pile); the tables list none for these.
struct Preset { const char* name; double a[NB]; double s; };
static const Preset PRESETS[] = {
	{ "stone",   { 0.02, 0.02, 0.03, 0.04, 0.05, 0.05, 0.05 }, 0.20 },	// limestone_wall
	{ "wood",    { 0.18, 0.12, 0.10, 0.09, 0.08, 0.07, 0.07 }, 0.10 },	// wood_16mm
	{ "plaster", { 0.02, 0.02, 0.03, 0.03, 0.04, 0.05, 0.05 }, 0.10 },	// hard_surface
	{ "carpet",  { 0.08, 0.08, 0.30, 0.60, 0.75, 0.80, 0.80 }, 0.30 },	// carpet_tufted_9m
	{ "glass",   { 0.10, 0.05, 0.04, 0.03, 0.03, 0.03, 0.03 }, 0.05 },	// glass_window
	{ "water",   { 0.008, 0.008, 0.013, 0.015, 0.020, 0.025, 0.025 }, 0.05 },
};

Absorption::Absorption(){
	preset( "plaster", *this );
}

bool Absorption::preset( const std::string& name, Absorption& out ){
	for( const Preset& p : PRESETS )
		if( name == p.name ){
			for( int k = 0; k < NB; k++ ) out.alpha[k] = p.a[k];
			out.scatter = p.s;
			return true;
		}
	return false;
}

bool Absorption::read( const std::string& cmd, std::istream& ins ){
	if( cmd == "acoustic" ){
		std::string name;
		ins >> name;
		if( !preset( name, *this ) ){
			std::cerr << "material: 'acoustic " << name << "': unknown; use";
			for( const Preset& p : PRESETS ) std::cerr << " " << p.name;
			std::cerr << " (keeping plaster)" << std::endl;
		}
		return true;
	}
	if( cmd == "acoustic_absorption" ){
		// six numbers, and a seventh if one follows on the same line (8 kHz;
		//  defaults to the 4 kHz value). Nothing after them is consumed.
		double v[NB];
		int n = 0;
		while( n < NB - 1 && ins >> v[n] ) n++;
		if( n == NB - 1 ){
			while( ins.peek() == ' ' || ins.peek() == '\t' ) ins.get();
			int ch = ins.peek();
			if( isdigit( ch ) || ch == '.' || ch == '-' || ch == '+' ){
				if( ins >> v[n] ) n++;
			}
		}
		else ins.clear();
		if( n < NB - 1 ){
			std::cerr << "material: 'acoustic_absorption' needs 6 or 7 numbers (125 Hz .. 4 kHz [8 kHz]), got "
				<< n << "; ignored" << std::endl;
			return true;
		}
		if( n == NB - 1 ) v[NB-1] = v[NB-2];
		for( int k = 0; k < NB; k++ ) alpha[k] = std::min( 1.0, std::max( 0.0, v[k] ) );
		return true;
	}
	if( cmd == "acoustic_scattering" ){
		double s;
		if( ins >> s ) scatter = std::min( 1.0, std::max( 0.0, s ) );
		return true;
	}
	return false;
}

// ---------------------------------------------------------------------------
// the scene's sound
// ---------------------------------------------------------------------------

bool SoundScene::read( const std::string& cmd, std::istream& ins ){
	if( cmd == "sound_scale" ){
		double m;
		if( ins >> m && m > 0.0 ) metresPerUnit = m;
		else std::cerr << "sound_scale: needs metres per scene unit > 0; keeping " << metresPerUnit << std::endl;
		return true;
	}
	if( cmd == "sound_air" ){
		ins >> temperatureC >> humidity;
		return true;
	}
	if( cmd == "begin_sound_source" ){
		std::string w;
		gmVector3 p;
		bool seen = false;
		while( ins >> w && w != "end_sound_source" ){
			if( w == "position" ){ ins >> p; seen = true; }
			else if( w == "#" ) ins.ignore( std::numeric_limits<int>::max(), '\n' );
			else std::cerr << "begin_sound_source: unknown word '" << w << "'; ignored" << std::endl;
		}
		if( seen ) sources.push_back( p );
		else std::cerr << "begin_sound_source: no position; source ignored" << std::endl;
		return true;
	}
	if( cmd == "begin_listener" ){
		std::string w;
		bool seen = false;
		while( ins >> w && w != "end_listener" ){
			if( w == "position" ){ ins >> listener.position; seen = true; }
			else if( w == "facing" ) ins >> listener.facing;
			else if( w == "up" ) ins >> listener.up;
			else if( w == "mono" ) listener.stereo = false;
			else if( w == "stereo" ) listener.stereo = true;
			else if( w == "#" ) ins.ignore( std::numeric_limits<int>::max(), '\n' );
			else std::cerr << "begin_listener: unknown word '" << w << "'; ignored" << std::endl;
		}
		if( seen ) hasListener = true;
		else std::cerr << "begin_listener: no position; listener ignored" << std::endl;
		return true;
	}
	return false;
}

// ---------------------------------------------------------------------------
// physics helpers
// ---------------------------------------------------------------------------

// ISO 9613-1 air absorption, in dB per metre, at f Hz
static double airDbPerMetre( double f, double tempC, double rh ){
	const double pr = 101.325, pa = 101.325;
	const double T = tempC + 273.15, T0 = 293.15, T01 = 273.16;
	const double C = -6.8346 * pow( T01 / T, 1.261 ) + 4.6151;
	const double h = rh * pow( 10.0, C ) * ( pr / pa );
	const double frO = ( pa / pr ) * ( 24.0 + 4.04e4 * h * ( 0.02 + h ) / ( 0.391 + h ) );
	const double frN = ( pa / pr ) * pow( T / T0, -0.5 ) *
		( 9.0 + 280.0 * h * exp( -4.170 * ( pow( T / T0, -1.0 / 3.0 ) - 1.0 ) ) );
	return 8.686 * f * f * ( 1.84e-11 * ( pr / pa ) * sqrt( T / T0 )
		+ pow( T / T0, -2.5 ) * ( 0.01275 * exp( -2239.1 / T ) / ( frO + f * f / frO )
		                       + 0.1068  * exp( -3352.0 / T ) / ( frN + f * f / frN ) ) );
}

static inline double rnd( void ){ return ( rngNext() >> 11 ) * ( 1.0 / 9007199254740992.0 ); }

// a uniform direction
static gmVector3 sphereDir( void ){
	double z = 1.0 - 2.0 * rnd(), phi = 2.0 * M_PI * rnd();
	double r = sqrt( std::max( 0.0, 1.0 - z * z ) );
	return gmVector3( r * cos( phi ), r * sin( phi ), z );
}

// a cosine-weighted direction about the unit normal n
static gmVector3 lambertDir( const gmVector3& n ){
	gmVector3 a = fabs( n[0] ) > 0.9 ? gmVector3( 0, 1, 0 ) : gmVector3( 1, 0, 0 );
	gmVector3 t = cross( n, a );  t.normalize();
	gmVector3 b = cross( n, t );
	double r = sqrt( rnd() ), phi = 2.0 * M_PI * rnd();
	double x = r * cos( phi ), y = r * sin( phi ), z = sqrt( std::max( 0.0, 1.0 - x * x - y * y ) );
	gmVector3 d = x * t + y * b + z * n;
	d.normalize();
	return d;
}

static const Absorption& surfaceAbsorption( surface_t* s ){
	static const Absorption plaster;
	return s ? *s->getMaterial()->getAcoustic() : plaster;
}

// A wall plane for the image sources: every face lying in it (to within a
// tolerance) counts as the same reflector.
struct Wall {
	gmVector3 n;	// unit normal
	double d;		// n . x = d on the plane
	double area;	// scene units^2
};

// ears: offset from the listener (scene units), axis (unit), head shadow
struct Ear {
	gmVector3 axis;
	double offset;			// metres along axis
};
// head shadow: an ear's energy weight is 1 + beta[k] cos(angle between the
// sound's arrival direction and the ear's axis). A rough stand-in for a head
// (about 0 dB at 125 Hz to about 11 dB left/right at 8 kHz), not an HRTF.
static const double HEAD_BETA[NB] = { 0.02, 0.05, 0.15, 0.35, 0.55, 0.70, 0.80 };
static const double EAR_OFFSET = 0.0875;		// metres: half a head

// one image-source arrival
struct Tap {
	double t;					// seconds
	gmVector3 from;				// unit, listener -> where the sound comes from
	double e[NB];				// energy (intensity, source power 1)
};

// ---------------------------------------------------------------------------
// the tracer
// ---------------------------------------------------------------------------

struct Tracer {
	Scene& sc;
	const IROptions& opt;
	double m;					// metres per unit
	double c;					// speed of sound, m/s
	double air[NB];				// intensity attenuation per metre (1/m)
	double eps;					// scene units: ray offset
	double tol;					// scene units: plane matching
	gmVector3 R;				// listener (scene units)
	std::vector<Wall> walls;
	double maxT;				// seconds
	int order;

	Tracer( Scene& s, const IROptions& o ) : sc( s ), opt( o ) {}

	// the wall a hit lies on (p on it, normal n), or -1
	int wallOf( const gmVector3& p, const gmVector3& n ) const {
		for( size_t i = 0; i < walls.size(); i++ ){
			const Wall& w = walls[i];
			// on the plane; the normal only rules out a plane merely passing
			//  through p (a shading normal on a smooth mesh may lean a little)
			if( fabs( dot( w.n, n ) ) > 0.95 && fabs( dot( w.n, p ) - w.d ) < tol )
				return (int)i;
		}
		return -1;
	}

	void findWalls( void ){
		std::vector<Wall> all;
		gmVector3 lo( 1e300, 1e300, 1e300 ), hi( -1e300, -1e300, -1e300 );
		for( surface_t* s : *sc.getSurfaceList() ){
			polygon* poly = dynamic_cast<polygon*>( s );
			if( !poly ) continue;
			for( int f = 0; f < poly->getNumFaces(); f++ ){
				plane* face = poly->getFacePtr( f );
				int nv = face->getNumVertices();
				if( nv < 3 ) continue;
				std::vector<gmVector3> v( nv );
				for( int i = 0; i < nv; i++ ){
					gmVector4 q = face->getVertex( i );
					v[i] = gmVector3( q[0], q[1], q[2] );
					for( int a = 0; a < 3; a++ ){ lo[a] = std::min( lo[a], v[i][a] ); hi[a] = std::max( hi[a], v[i][a] ); }
				}
				gmVector3 area( 0, 0, 0 );
				for( int i = 1; i + 1 < nv; i++ ) area += cross( v[i] - v[0], v[i+1] - v[0] );
				double A = 0.5 * area.length();
				if( A <= 0.0 ) continue;
				gmVector3 n = area;  n.normalize();
				// one sign per plane, so the two faces of a wall group together
				int big = fabs( n[0] ) >= fabs( n[1] ) && fabs( n[0] ) >= fabs( n[2] ) ? 0 : fabs( n[1] ) >= fabs( n[2] ) ? 1 : 2;
				if( n[big] < 0 ) n = -n;
				all.push_back( { n, dot( n, v[0] ), A } );
			}
		}
		double extent = ( hi - lo ).length();
		if( !( extent > 0.0 ) || extent > 1e299 ) extent = 1.0;
		tol = 1e-4 * extent;
		eps = 1e-5 * extent;
		for( const Wall& w : all ){
			bool merged = false;
			for( Wall& g : walls )
				if( dot( g.n, w.n ) > 0.9999 && fabs( g.d - w.d ) < tol ){ g.area += w.area; merged = true; break; }
			if( !merged ) walls.push_back( w );
		}
		// small faces (mesh detail) are left to the ray tracer: image sources
		// on them would be many and each one weak
		const double minArea = 0.25 / ( m * m );		// 0.25 m^2
		size_t before = walls.size();
		walls.erase( std::remove_if( walls.begin(), walls.end(),
				[&]( const Wall& w ){ return w.area < minArea; } ), walls.end() );
		std::sort( walls.begin(), walls.end(), []( const Wall& a, const Wall& b ){ return a.area > b.area; } );
		if( walls.size() > 64 ) walls.resize( 64 );
		std::cerr << "acoustics: " << walls.size() << " walls for image sources (of " << before
			<< " planes; the rest go to the ray tracer only)" << std::endl;
	}

	// the reflection of p in wall w
	static gmVector3 mirror( const gmVector3& p, const Wall& w ){
		return p - 2.0 * ( dot( w.n, p ) - w.d ) * w.n;
	}

	// Checks the path from source S through walls chain[0..k-1] (images img[1..k],
	// img[0] = S) to the listener, and adds it as a tap if it is real.
	void checkPath( const gmVector3& S, const std::vector<int>& chain, const std::vector<gmVector3>& img,
			std::vector<Tap>& taps ) const {
		const int k = (int)chain.size();
		double gain[NB];
		for( int b = 0; b < NB; b++ ) gain[b] = 1.0;
		gmVector3 q = R;
		gmVector3 from;
		for( int j = k; j >= 1; j-- ){
			const Wall& w = walls[chain[j-1]];
			gmVector3 dir = img[j] - q;
			double len = dir.length();
			if( len <= eps ) return;
			dir /= len;
			double dn = dot( w.n, dir );
			if( fabs( dn ) < 1e-9 ) return;
			double tp = ( w.d - dot( w.n, q ) ) / dn;
			if( tp <= eps || tp >= len - eps ) return;
			ray_t ray;  ray.set_origin( q );  ray.set_dir( dir );
			hit_t hit;
			surface_t* s = sc.checkIntersections( ray, eps, tp + 4.0 * tol, hit, 0.0 );
			if( !s || fabs( hit.getT() - tp ) > 4.0 * tol ) return;
			// the hit must lie on this wall's plane (not on a face a few mm in
			//  front of it); the plane, not the hit's shading normal, decides
			if( fabs( dot( w.n, q + hit.getT() * dir ) - w.d ) > tol ) return;
			const Absorption& a = surfaceAbsorption( s );
			for( int b = 0; b < NB; b++ ) gain[b] *= ( 1.0 - a.alpha[b] ) * ( 1.0 - a.scatter );
			if( j == k ) from = dir;
			q = q + tp * dir;
		}
		// the last leg, to the source
		gmVector3 dir = S - q;
		double len = dir.length();
		if( len <= eps ) return;
		dir /= len;
		if( k == 0 ) from = dir;
		ray_t ray;  ray.set_origin( q );  ray.set_dir( dir );
		if( sc.occluded( ray, eps, len - eps, 0.0 ) ) return;
		const double L = ( img[k] - R ).length() * m;		// metres, the unfolded path
		Tap tap;
		tap.t = L / c;
		if( tap.t >= maxT ) return;
		tap.from = from;
		for( int b = 0; b < NB; b++ )
			tap.e[b] = gain[b] * exp( -air[b] * L ) / ( 4.0 * M_PI * L * L );
		taps.push_back( tap );
	}

	void imageSources( const gmVector3& S, int first, std::vector<int>& chain, std::vector<gmVector3>& img,
			std::vector<Tap>& taps ) const {
		checkPath( S, chain, img, taps );
		if( (int)chain.size() >= order ) return;
		for( int w = 0; w < (int)walls.size(); w++ ){
			if( chain.empty() && w != first ) continue;
			if( !chain.empty() && chain.back() == w ) continue;
			// an image lying in the wall would reflect onto itself
			if( fabs( dot( walls[w].n, img.back() ) - walls[w].d ) < tol ) continue;
			chain.push_back( w );
			img.push_back( mirror( img.back(), walls[w] ) );
			imageSources( S, first, chain, img, taps );
			chain.pop_back();
			img.pop_back();
		}
	}
};

// histograms: [ear][band][bin]
typedef std::vector<double> Hist;

// ---------------------------------------------------------------------------
// synthesis
// ---------------------------------------------------------------------------

// zero-phase 2nd-order Butterworth low-pass (RBJ biquad, run forward then back)
static void lowpassZeroPhase( std::vector<double>& x, double fc, double fs ){
	const double w0 = 2.0 * M_PI * fc / fs, cw = cos( w0 ), al = sin( w0 ) / ( 2.0 * M_SQRT1_2 );
	const double a0 = 1.0 + al;
	const double b0 = ( 1.0 - cw ) / 2.0 / a0, b1 = ( 1.0 - cw ) / a0, b2 = b0;
	const double a1 = -2.0 * cw / a0, a2 = ( 1.0 - al ) / a0;
	for( int pass = 0; pass < 2; pass++ ){
		double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
		const long n = (long)x.size();
		for( long ii = 0; ii < n; ii++ ){
			long i = pass == 0 ? ii : n - 1 - ii;
			double y = b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
			x2 = x1;  x1 = x[i];  y2 = y1;  y1 = y;
			x[i] = y;
		}
	}
}

// band b of x: low-pass at the band's top edge minus low-pass at its bottom
// edge (zero-phase, so the seven bands add back up to x exactly)
static std::vector<double> bandOf( const std::vector<double>& x, int b, double fs ){
	std::vector<double> top = x, bottom;
	if( b < NB - 1 ) lowpassZeroPhase( top, BAND_HZ[b] * M_SQRT2, fs );
	if( b > 0 ){
		bottom = x;
		lowpassZeroPhase( bottom, BAND_HZ[b] * M_SQRT1_2, fs );
		for( size_t i = 0; i < top.size(); i++ ) top[i] -= bottom[i];
	}
	return top;
}

static bool writeWavFloat( const std::string& path, const std::vector<std::vector<float>>& ch, int rate ){
	FILE* f = fopen( path.c_str(), "wb" );
	if( !f ) return false;
	const uint16_t nch = (uint16_t)ch.size();
	const uint32_t frames = (uint32_t)ch[0].size();
	const uint32_t dataBytes = frames * nch * 4;
	auto u32 = [&]( uint32_t v ){ fwrite( &v, 4, 1, f ); };
	auto u16 = [&]( uint16_t v ){ fwrite( &v, 2, 1, f ); };
	// float WAV: an 18-byte fmt (cbSize 0) and a fact chunk, as the format asks
	fwrite( "RIFF", 1, 4, f );  u32( 4 + 26 + 12 + 8 + dataBytes );  fwrite( "WAVE", 1, 4, f );
	fwrite( "fmt ", 1, 4, f );  u32( 18 );  u16( 3 );  u16( nch );		// 3 = IEEE float
	u32( rate );  u32( rate * nch * 4 );  u16( nch * 4 );  u16( 32 );  u16( 0 );
	fwrite( "fact", 1, 4, f );  u32( 4 );  u32( frames );
	fwrite( "data", 1, 4, f );  u32( dataBytes );
	std::vector<float> inter( (size_t)frames * nch );
	for( uint32_t i = 0; i < frames; i++ )
		for( uint16_t c = 0; c < nch; c++ ) inter[(size_t)i * nch + c] = ch[c][i];
	fwrite( inter.data(), 4, inter.size(), f );
	return fclose( f ) == 0;
}

// T30 (falling -5 to -35 dB on the Schroeder curve), in seconds; 0 if the
// curve does not fall that far. e: energy per bin of width dt
static double t30( const std::vector<double>& e, double dt ){
	std::vector<double> edc( e.size() + 1, 0.0 );
	for( long i = (long)e.size() - 1; i >= 0; i-- ) edc[i] = edc[i+1] + e[i];
	if( edc[0] <= 0.0 ) return 0.0;
	double sx = 0, sy = 0, sxx = 0, sxy = 0;
	int n = 0;
	for( size_t i = 0; i < e.size(); i++ ){
		double db = 10.0 * log10( std::max( edc[i] / edc[0], 1e-30 ) );
		if( db > -5.0 ) continue;
		if( db < -35.0 ) break;
		double x = ( i + 0.5 ) * dt;
		sx += x;  sy += db;  sxx += x * x;  sxy += x * db;  n++;
	}
	if( n < 3 ) return 0.0;
	double slope = ( n * sxy - sx * sy ) / ( n * sxx - sx * sx );
	return slope < 0.0 ? -60.0 / slope : 0.0;
}

// ---------------------------------------------------------------------------

int writeImpulseResponse( Scene& sc, const IROptions& opt ){
	const SoundScene& snd = sc.sound;
	if( snd.sources.empty() || !snd.hasListener ){
		std::cerr << "impulse response: the scene needs a begin_sound_source and a begin_listener (see acoustics.h)" << std::endl;
		return 1;
	}
	auto t0 = std::chrono::steady_clock::now();
	Tracer tr( sc, opt );
	tr.m = snd.metresPerUnit;
	tr.c = 331.3 + 0.606 * snd.temperatureC;
	for( int b = 0; b < NB; b++ )
		tr.air[b] = airDbPerMetre( BAND_HZ[b], snd.temperatureC, snd.humidity ) / ( 10.0 * log10( M_E ) );
	tr.R = snd.listener.position;
	tr.order = std::max( 0, opt.order );
	const double maxSeconds = opt.seconds > 0.0 ? opt.seconds : 8.0;
	tr.maxT = maxSeconds;
	tr.findWalls();
	const double rRecv = opt.receiverRadius > 0.0 ? opt.receiverRadius : 0.3;		// metres
	const double rU = rRecv / tr.m;													// scene units
	const double recvVol = 4.0 / 3.0 * M_PI * rRecv * rRecv * rRecv;

	// ears
	std::vector<Ear> ears;
	if( snd.listener.stereo ){
		gmVector3 f = snd.listener.facing, u = snd.listener.up;
		gmVector3 right = cross( f, u );
		if( right.length() < 1e-9 ) right = gmVector3( 1, 0, 0 );
		right.normalize();
		ears.push_back( { -1.0 * right, EAR_OFFSET } );		// left
		ears.push_back( { right, EAR_OFFSET } );			// right
	}
	else
		ears.push_back( { gmVector3( 0, 0, 0 ), 0.0 } );
	const int NE = (int)ears.size();
	auto earWeight = [&]( int e, const gmVector3& from, int b ){
		return NE == 1 ? 1.0 : 1.0 + HEAD_BETA[b] * dot( ears[e].axis, from );
	};

	// the listener must be in open air
	{
		const double probe = 1e-3 / tr.m;
		for( const gmVector3& S : snd.sources )
			if( ( S - tr.R ).length() < probe ){
				std::cerr << "impulse response: the source sits on the listener; move one of them" << std::endl;
				return 1;
			}
	}

	const double dtBin = 1e-3;		// histogram bin: 1 ms
	const int nBins = (int)ceil( maxSeconds / dtBin ) + 1;
	const int nThreads = std::max( 1, opt.threads );

	std::vector<Tap> taps;
	std::vector<Hist> hist( NE * NB, Hist( nBins, 0.0 ) );
	long totalHits = 0;

	for( size_t si = 0; si < snd.sources.size(); si++ ){
		const gmVector3 S = snd.sources[si];

		// --- image sources (order 0 is the direct sound), one first wall per job
		{
			std::vector<std::vector<Tap>> part( nThreads );
			std::atomic<int> next( -1 );
			auto work = [&]( int ti ){
				for( int w = next++; w < (int)tr.walls.size(); w = next++ ){
					std::vector<int> chain;
					std::vector<gmVector3> img( 1, S );
					if( w < 0 ){ tr.checkPath( S, chain, img, part[ti] ); continue; }
					if( tr.order < 1 ) continue;
					if( fabs( dot( tr.walls[w].n, S ) - tr.walls[w].d ) < tr.tol ) continue;
					chain.push_back( w );
					img.push_back( Tracer::mirror( S, tr.walls[w] ) );
					tr.imageSources( S, w, chain, img, part[ti] );
				}
			};
			std::vector<std::thread> th;
			for( int i = 0; i < nThreads; i++ ) th.emplace_back( work, i );
			for( auto& t : th ) t.join();
			for( auto& p : part ) taps.insert( taps.end(), p.begin(), p.end() );
		}

		// --- ray tracing for everything the image sources do not cover
		{
			const long N = std::max( 1L, opt.rays );
			std::vector<std::vector<Hist>> part( nThreads, std::vector<Hist>( NE * NB, Hist( nBins, 0.0 ) ) );
			std::vector<long> hits( nThreads, 0 );
			std::atomic<long> next( 0 );
			const long CHUNK = 256;
			auto work = [&]( int ti ){
				std::vector<Hist>& H = part[ti];
				for( long r0 = next.fetch_add( CHUNK ); r0 < N; r0 = next.fetch_add( CHUNK ) )
				for( long r = r0; r < std::min( N, r0 + CHUNK ); r++ ){
					rngSeed( opt.seed, (uint64_t)si * 1000003ULL + 17, (uint64_t)r );
					gmVector3 o = S, d = sphereDir();
					double e[NB];
					for( int b = 0; b < NB; b++ ) e[b] = 1.0 / N;
					double dist = 0.0;		// metres travelled
					bool covered = true;	// so far a path the image sources count
					int bounces = 0;
					while( true ){
						ray_t ray;  ray.set_origin( o );  ray.set_dir( d );
						hit_t hit;
						surface_t* s = sc.checkIntersections( ray, bounces == 0 ? 0.0 : tr.eps, 1e30, hit, 0.0 );
						double segT = s ? hit.getT() : 1e30;
						// through the receiver sphere?
						if( !covered ){
							gmVector3 oc = o - tr.R;
							double bq = dot( oc, d ), cq = dot( oc, oc ) - rU * rU;
							double disc = bq * bq - cq;
							if( disc > 0.0 ){
								double sq = sqrt( disc );
								double s0 = std::max( 0.0, -bq - sq ), s1 = std::min( segT, -bq + sq );
								if( s1 > s0 ){
									double chord = ( s1 - s0 ) * tr.m;
									double at = dist + 0.5 * ( s0 + s1 ) * tr.m;
									int bin = (int)( at / tr.c / dtBin );
									if( bin < nBins ){
										gmVector3 from = -1.0 * d;
										for( int b = 0; b < NB; b++ ){
											double en = e[b] * exp( -tr.air[b] * at ) * chord / recvVol;
											for( int ei = 0; ei < NE; ei++ )
												H[ei * NB + b][bin] += en * earWeight( ei, from, b );
										}
										hits[ti]++;
									}
								}
							}
						}
						if( !s ) break;		// out of the scene: gone
						dist += segT * tr.m;
						if( dist / tr.c >= maxSeconds ) break;
						gmVector3 p = o + segT * d;
						gmVector3 n = hit.getNormal();
						if( n.length() <= 0.0 ) break;
						n.normalize();
						if( dot( n, d ) > 0.0 ) n = -1.0 * n;
						const Absorption& a = surfaceAbsorption( s );
						double peak = 0.0;
						for( int b = 0; b < NB; b++ ){
							e[b] *= 1.0 - a.alpha[b];
							peak = std::max( peak, e[b] * exp( -tr.air[b] * dist ) );
						}
						if( peak * N < 1e-8 ) break;		// -80 dB: done
						bool diffuse = rnd() < a.scatter;
						if( covered )
							covered = !diffuse && bounces + 1 <= tr.order && tr.wallOf( p, n ) >= 0;
						d = diffuse ? lambertDir( n ) : d - 2.0 * dot( d, n ) * n;
						d.normalize();
						o = p;
						bounces++;
						if( bounces > 100000 ) break;
					}
				}
			};
			std::vector<std::thread> th;
			for( int i = 0; i < nThreads; i++ ) th.emplace_back( work, i );
			for( auto& t : th ) t.join();
			for( int i = 0; i < nThreads; i++ ){
				totalHits += hits[i];
				for( int h = 0; h < NE * NB; h++ )
					for( int j = 0; j < nBins; j++ ) hist[h][j] += part[i][h][j];
			}
		}
	}

	// --- report: what arrived, and T30 per band (ear 0, taps + tail)
	std::cerr << "acoustics: " << snd.sources.size() << " source(s), " << taps.size() << " image-source arrivals (order <= "
		<< tr.order << "), " << opt.rays << " rays per source, " << totalHits << " receiver hits (radius " << rRecv << " m)" << std::endl;
	if( taps.empty() )
		std::cerr << "acoustics: no direct sound or early reflection reached the listener (is it walled off from the source?)" << std::endl;
	std::vector<std::vector<double>> energy( NB, std::vector<double>( nBins, 0.0 ) );
	double tFirst = 1e30;
	for( int b = 0; b < NB; b++ )
		for( int ei = 0; ei < NE; ei++ )
			for( int j = 0; j < nBins; j++ ) energy[b][j] += hist[ei * NB + b][j] / NE;
	for( const Tap& tp : taps ){
		tFirst = std::min( tFirst, tp.t );
		int bin = (int)( tp.t / dtBin );
		for( int b = 0; b < NB; b++ )
			for( int ei = 0; ei < NE; ei++ ) energy[b][bin] += tp.e[b] * earWeight( ei, tp.from, b ) / NE;
	}
	std::cerr << "acoustics: T30 per band from the traced energy (s):";
	for( int b = 0; b < NB; b++ ) std::cerr << "  " << (int)BAND_HZ[b] << " Hz " << t30( energy[b], dtBin );
	std::cerr << std::endl;

	// --- length: where the total energy left falls below -70 dB
	int lastBin = nBins;
	{
		std::vector<double> tot( nBins, 0.0 );
		for( int b = 0; b < NB; b++ ) for( int j = 0; j < nBins; j++ ) tot[j] += energy[b][j];
		double all = 0;
		for( double v : tot ) all += v;
		double left = all;
		for( int j = 0; j < nBins; j++ ){
			left -= tot[j];
			if( all > 0 && left < 1e-7 * all ){ lastBin = j + 1; break; }
		}
		if( opt.seconds > 0.0 ) lastBin = nBins;
	}
	const double fs = opt.rate;
	const long ns = std::max( 1L, (long)ceil( lastBin * dtBin * fs ) );
	const double binSamples = dtBin * fs;

	// --- synthesis per ear
	std::vector<std::vector<float>> out( NE, std::vector<float>( ns, 0.0f ) );
	for( int ei = 0; ei < NE; ei++ ){
		std::vector<double> sum( ns, 0.0 );
		// white noise, its own per ear (the tail is decorrelated between ears)
		std::vector<double> noise( ns );
		rngSeed( opt.seed, 0xA0D10ULL, (uint64_t)ei );
		for( long i = 0; i < ns; i += 2 ){
			double u1 = std::max( rnd(), 1e-300 ), u2 = rnd();
			double r = sqrt( -2.0 * log( u1 ) );
			noise[i] = r * cos( 2.0 * M_PI * u2 );
			if( i + 1 < ns ) noise[i+1] = r * sin( 2.0 * M_PI * u2 );
		}
		for( int b = 0; b < NB; b++ ){
			// the tail: band-limited noise shaped to the band's energy envelope
			// Unit-variance white noise, band-limited: it keeps the band's share of
			//  its energy, exactly as a band-limited impulse (the taps, below) does.
			//  So the envelope scales it by the histogram alone: band b's E is the
			//  broadband energy it would carry if every band were like it.
			std::vector<double> nb = bandOf( noise, b, fs );
			const Hist& h = hist[ei * NB + b];
			// smoothed histogram: wider windows later on, where hits are sparse
			std::vector<double> sm( nBins, 0.0 );
			for( int j = 0; j < nBins; j++ ){
				int w = std::min( 20, j / 25 );
				double acc = 0;  int cnt = 0;
				for( int q = std::max( 0, j - w ); q <= std::min( nBins - 1, j + w ); q++ ){ acc += h[q];  cnt++; }
				sm[j] = acc / cnt;
			}
			for( long i = 0; i < ns; i++ ){
				double x = i / binSamples - 0.5;		// bin coordinate, centres at integers
				int j0 = (int)floor( x );
				double fr = x - j0;
				double e0 = j0 >= 0 && j0 < nBins ? sm[j0] : 0.0;
				double e1 = j0 + 1 >= 0 && j0 + 1 < nBins ? sm[j0+1] : 0.0;
				double ebin = std::max( 0.0, e0 * ( 1.0 - fr ) + e1 * fr );
				sum[i] += nb[i] * sqrt( ebin / binSamples );
			}
			// the early reflections: impulses, band-limited the same way
			std::vector<double> imp( ns, 0.0 );
			for( const Tap& tp : taps ){
				double t = tp.t - ( NE == 1 ? 0.0 : dot( ears[ei].axis, tp.from ) * ears[ei].offset / tr.c );
				long i = lround( t * fs );
				if( i >= 0 && i < ns ) imp[i] += sqrt( tp.e[b] * earWeight( ei, tp.from, b ) );
			}
			std::vector<double> ib = bandOf( imp, b, fs );
			for( long i = 0; i < ns; i++ ) sum[i] += ib[i];
		}
		// scale: the direct sound from 1 m away would have amplitude 1
		const double k = sqrt( 4.0 * M_PI );
		for( long i = 0; i < ns; i++ ) out[ei][i] = (float)( k * sum[i] );
		// a response cut at the length cap (a long low band) ends in a click:
		//  fade the last 150 ms out
		const long fade = std::min( ns / 4, (long)( 0.15 * fs ) );
		for( long i = 0; i < fade; i++ )
			out[ei][ns - 1 - i] *= (float)( 0.5 - 0.5 * cos( M_PI * i / fade ) );
	}
	// --- check the synthesised response itself (not the histograms): T30 per
	//  band, and the energy of the direct sound against the whole response
	{
		std::vector<double> e2( ns, 0.0 );
		std::cerr << "acoustics: T30 per band measured on the WAV (s):";
		double total = 0;
		for( int b = 0; b < NB; b++ ){
			std::vector<double> eb( nBins, 0.0 );
			for( int ei = 0; ei < NE; ei++ ){
				std::vector<double> x( out[ei].begin(), out[ei].end() );
				std::vector<double> xb = bandOf( x, b, fs );
				for( long i = 0; i < ns; i++ ){
					int j = std::min( nBins - 1, (int)( i / binSamples ) );
					eb[j] += xb[i] * xb[i] / NE;
				}
			}
			std::cerr << "  " << (int)BAND_HZ[b] << " Hz " << t30( eb, dtBin );
		}
		std::cerr << std::endl;
		// direct sound: 2 ms around the first arrival (ear-averaged, broadband)
		double direct = 0;
		long d0 = tFirst < 1e29 ? (long)( ( tFirst - 0.001 ) * fs ) : -1;
		for( int ei = 0; ei < NE; ei++ )
			for( long i = 0; i < ns; i++ ){
				double v = (double)out[ei][i] * out[ei][i] / NE;
				total += v;
				if( d0 >= 0 && i >= d0 && i < d0 + (long)( 0.002 * fs ) ) direct += v;
			}
		if( direct > 0 )
			std::cerr << "acoustics: direct-to-total energy " << 10.0 * log10( direct / total ) << " dB" << std::endl;
	}
	double peak = 0;
	for( auto& ch : out ) for( float v : ch ) peak = std::max( peak, (double)fabs( v ) );
	if( !writeWavFloat( opt.path, out, opt.rate ) ){
		std::cerr << "impulse response: could not write " << opt.path << std::endl;
		return 1;
	}
	std::cerr << "acoustics: wrote " << opt.path << " (" << NE << " channel" << ( NE > 1 ? "s" : "" ) << ", "
		<< ns / fs << " s at " << opt.rate << " Hz, 32-bit float, peak " << peak << ", first arrival "
		<< ( tFirst < 1e29 ? tFirst * 1000.0 : -1.0 ) << " ms) in "
		<< std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count() << " s" << std::endl;
	return 0;
}

}
