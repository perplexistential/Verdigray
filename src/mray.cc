//*****************************************************************************
//    file: mray.cc
// created: 1-29-2005
//  author: J. Edward Swan II
// purpose: Highest level ray tracer routines.
//*****************************************************************************
// edited by: Alex Morais
// 		 for: Adv. Computer Graphics
// 		 	: This is a side project to make this program multi-threaded
//*****************************************************************************

#include <iostream>
#include <math.h>
#include <gm.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace std;

//#include "functions.h"
#include "view.h"
#include "scene.h"
#include "functions.h"

// pixel isolating bool
bool testPixel = false;

// Indicate frame construct in input file
#define FRAME_TAG1 "begin_frame"
#define FRAME_TAG2 "end_frame"

view_t view;       // Hold the view
Scene scene;

// ---------------------------------------------------------------------------
// Rendering is split into TILE x TILE pixel tiles. Worker threads take the next
// tile from an atomic counter until none are left, so every core stays busy even
// when some tiles (reflections, hatching) cost far more than others. Each thread
// writes only to the pixels of its own tile, so no lock is needed.
// ---------------------------------------------------------------------------
static const int TILE = 16;
static const int MAX_N = 32;			// n x n samples per pixel, n <= MAX_N

static std::vector<gmVector3> finalImage;
static int                 n = 4;			// the scene's n: n x n samples per pixel (the cap)
static int                 nSqrd = 16;
static double              sampling_size = 0.25;
static uint64_t            seed = 1;		// --seed: same seed, same image, any thread count

// the camera, worked out once instead of for every sample
struct Camera {
	unsigned  numX, numY;
	double    ru, rv, llu, llv, wr;
	gmVector3 eye, U, V, W;
};
static Camera cam;

static void cameraInit( void ){
	cam.numX = view.getNumXPixels();   cam.numY = view.getNumYPixels();
	cam.ru  = view.getVPu() / cam.numX;
	cam.rv  = view.getVPv() / cam.numY;
	cam.llu = -(double)0.5 * view.getVPu() + (double)0.5 * cam.ru;
	cam.llv = -(double)0.5 * view.getVPv() + (double)0.5 * cam.rv;
	cam.wr  = -view.getFocalLength();
	cam.eye = view.getEye();
	cam.U = view.getVectorU();   cam.V = view.getVectorV();   cam.W = view.getVectorW();
}

/*****************************************************************************/
/*****************************************************************************/
static void frame_read( istream& ins )
{
    string cmd;    // Buffer to hold each command

    // Loop and read until we reach the end of the frame construct
    while( !ins.eof() ) {
		ins >> cmd;
		
		// Skip a comment line; ignore input until end-of-line
		if( cmd == "#" ) { ins.ignore( numeric_limits<int>::max(), '\n' ); }
		// Skip a beginning frame tag
		else if( cmd == FRAME_TAG1 ) { }
		// Read in a view block
	    else if( cmd == view.begin_tag() )  { view.read( ins ); }
		// Read in the scene block
		else if( cmd == scene.begin_tag() ) { scene.read(ins); }
		// Read in the thread options
		else if( cmd == "") {

		}
	}
}


// Each pixel takes nSqrd samples: one in each cell of an n x n grid (jittered
// inside the cell), and each at its own slice of the shutter time. The slices are
// a random permutation of 0..nSqrd-1 per pixel (Fisher-Yates), so that the samples
// together cover the whole shutter interval.
static void pixelPermutation( unsigned px, unsigned py, uint16_t* perm ){
	rngSeed( seed, (uint64_t)py * cam.numX + px, 0 );
	for( int i = 0; i < nSqrd; i++ )
		perm[i] = i;
	for( int i = nSqrd - 1; i > 0; i-- )
		std::swap( perm[i], perm[ randInt( 0, i + 1 ) ] );
}

// Sample number k of a pixel: cell `cell` of the n x n grid, shutter slice `slice`.
static gmVector3 samplePixel( unsigned px, unsigned py, int cell, int slice, int k ){
	// every sample draws from its own stream, so the image does not depend on
	// which thread rendered it, or in what order
	rngSeed( seed, (uint64_t)py * cam.numX + px, (uint64_t)k + 1 );

	int ui = cell / n, vi = cell % n;
	double x = (double)px + ui * sampling_size + randDouble() * sampling_size,
		   y = (double)py + vi * sampling_size + randDouble() * sampling_size;

	double ur = cam.llu + x * cam.ru,
		   vr = cam.llv + y * cam.rv;

	ray_t thisRay;
	thisRay.set_origin( cam.eye );
	thisRay.set_dir( ur*cam.U + vr*cam.V + cam.wr*cam.W );

	// the time at which to render a surface hit by this ray
	double time = ( randDouble() + slice ) / nSqrd;

	return castRay( thisRay, 0, std::numeric_limits<double>::infinity(), time, 0 );
}

static void renderTile( int tile ){
	const int tilesX = ( cam.numX + TILE - 1 ) / TILE;
	const unsigned x0 = ( tile % tilesX ) * TILE,   y0 = ( tile / tilesX ) * TILE;
	const unsigned x1 = std::min( x0 + TILE, cam.numX ),   y1 = std::min( y0 + TILE, cam.numY );

	uint16_t perm[MAX_N*MAX_N];

	for( unsigned py = y0; py < y1; py++ ){
		for( unsigned px = x0; px < x1; px++ ){
			pixelPermutation( px, py, perm );

			gmVector3 sum;
			for( int k = 0; k < nSqrd; k++ )
				sum += samplePixel( px, py, k, perm[k], k );

			finalImage[ px + (size_t)py*cam.numX ] = sum / (double)nSqrd;
		}
	}
}

// Run work(tile) for every tile on numThreads threads; the calling thread reports
// progress meanwhile.
static void runTiles( int numThreads, int numTiles, const char* what ){
	std::atomic<int> nextTile(0), tilesDone(0);

	auto worker = [&]( void ){
		for( int t = nextTile++; t < numTiles; t = nextTile++ ){
			renderTile( t );
			tilesDone++;
		}
	};

	std::vector<std::thread> workers;
	for( int t = 0; t < numThreads; t++ )
		workers.emplace_back( worker );

	const bool tty = isatty( 2 );
	int lastShown = -1;
	while( tilesDone < numTiles ){
		int pct = 100 * tilesDone / numTiles;
		if( tty ? pct != lastShown : ( pct / 25 != lastShown / 25 ) ){
			cerr << ( tty ? "\r" : "" ) << what << ": " << pct << "%" << ( tty ? "  " : "\n" ) << flush;
			lastShown = pct;
		}
		std::this_thread::sleep_for( std::chrono::milliseconds( 50 ) );
	}
	for( auto& w : workers )
		w.join();
	cerr << ( tty ? "\r" : "" ) << what << ": 100%" << endl;
}

/*****************************************************************************/
// usage:  mray [--threads N] [--seed S] < scene.ray > image.ppm
//         (a bare number as the first argument is the thread count, as before)
int main( int argc, char* argv[] )
{
	int numThreads = (int)std::thread::hardware_concurrency();
	for( int i = 1; i < argc; i++ ){
		string a = argv[i];
		if( a == "--threads" && i+1 < argc )	numThreads = atoi( argv[++i] );
		else if( a == "--seed" && i+1 < argc )	seed = strtoull( argv[++i], NULL, 10 );
		else if( i == 1 && atoi( argv[i] ) > 0 )	numThreads = atoi( argv[i] );
		else {
			cerr << "usage: mray [--threads N] [--seed S] < scene.ray > image.ppm" << endl;
			return 1;
		}
	}

	// Read in the data
	frame_read( cin );
	cameraInit();

	if( numThreads < 1 )
		numThreads = 1;

	// set some globals
	n = view.getSamplingSize();
	if( n < 1 )
		n = 1;
	if( n > MAX_N )
		n = MAX_N;
	nSqrd = n*n;
	sampling_size = 1.0/n;

	const int numTiles = (int)( ( cam.numX + TILE - 1 ) / TILE ) * (int)( ( cam.numY + TILE - 1 ) / TILE );
	if( numThreads > numTiles )		// more threads than tiles would idle
		numThreads = numTiles;

	finalImage.assign( (size_t)cam.numX * cam.numY, gmVector3() );

	cerr << "Rendering " << cam.numX << "x" << cam.numY << " with " << nSqrd
		<< " samples per pixel on " << numThreads << " threads (" << numTiles << " tiles)." << endl;

	runTiles( numThreads, numTiles, "render" );

	// .ppm header, then the pixels in order
	std::string out;
	out.reserve( 32 + (size_t)cam.numX * cam.numY * 12 );
	out += "P3\n" + std::to_string( cam.numX ) + " " + std::to_string( cam.numY ) + "\n255\n";
	for( const gmVector3& c : finalImage )
		for( int ch = 0; ch < 3; ch++ ){
			out += std::to_string( (int)( 255 * c[ch] ) );
			out += ' ';
		}
	fwrite( out.data(), 1, out.size(), stdout );

	return( 0 );
}
