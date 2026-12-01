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

#include <atomic>
#include <thread>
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

// The image is split into BLOCK_COLS x BLOCK_ROWS blocks. Worker threads take the
// next unrendered block from an atomic counter until none are left; each thread
// writes only to its own pixels of finalImage, so no lock is needed.
static const int BLOCK_COLS = 2;
static const int BLOCK_ROWS = 10;

static gmVector3*          finalImage;
static std::atomic<int>    nextBlock(0);
static int                 n = 4;
static int                 nSqrd = 16;
static double              sampling_size = 0.25;
static uint64_t            seed = 1;		// --seed: same seed, same image, any thread count

// the block of pixels a thread renders
class thread_data{
	public:
		unsigned xi, yi, xf, yf;
		int n;
		int nSqrd;
		double sampling_size;
};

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

// Render the pixels of block number `block` into finalImage.
static void renderBlock( int block ){

	const int numX = view.getNumXPixels(), numY = view.getNumYPixels();
	const int col = block % BLOCK_COLS, row = block / BLOCK_COLS;
	const int xIncr = numX / BLOCK_COLS, yIncr = numY / BLOCK_ROWS;

	// the last column/row also takes the remainder of the division
	thread_data d;
	d.xi = col*xIncr;   d.xf = (col == BLOCK_COLS-1) ? numX : (col+1)*xIncr;
	d.yi = row*yIncr;   d.yf = (row == BLOCK_ROWS-1) ? numY : (row+1)*yIncr;
	d.n = n;   d.nSqrd = nSqrd;   d.sampling_size = sampling_size;
	thread_data* data = &d;

	/* Loop over the pixels */
		for(unsigned pixelY = data->yi; pixelY < data->yf; pixelY++){

			// if two backgrounds were specified, 
			//  calculate the new BG color at this row
			//if( scene.getHasTwoColors() )	
			//	scene.calcNextBGColor( pixelY, numYPixels );

			for(unsigned pixelX = data->xi; pixelX < data->xf; pixelX++){

				/*if(pixelX == 86 && pixelY == 143)
					testPixel = true;
				else
					testPixel = false;
				*/

				// every pixel draws from its own stream, so the image does not
				// depend on which thread rendered it, or in what order
				rngSeed( seed, pixelX, pixelY );

				gmVector3 pixelColor;
				bool permuteNumUsed[data->nSqrd];

				for( int b=0; b<(data->nSqrd); b++ )
					permuteNumUsed[b] = false;


				for(int ui = 0; ui < data->n; ui++){
					double u = ui * data->sampling_size;
					for(int vi = 0; vi < data->n; vi++){
						double v = vi * data->sampling_size;
					
						double x = (double)pixelX + u + (randDouble() * data->sampling_size),
							   y = (double)pixelY + v + (randDouble() * data->sampling_size);

						// declare the ray sent into the scene, 
						//  nearest t, and nearest surface.
						ray_t thisRay;

						//the hit object
						hit_t hit;

						// calc more parameters to satisfy the ray equation
						double ru = view.getVPu() / view.getNumXPixels(),
							   rv = view.getVPv() / view.getNumYPixels(),
							   llu = -(double)0.5 * view.getVPu() + (double)0.5 * ru,
							   llv = -(double)0.5 * view.getVPv() + (double)0.5 * rv, 
							   ur = llu + x * ru,
							   vr = llv + y * rv,
							   wr = -view.getFocalLength();

						// setup the ray
						thisRay.set_origin(view.getEye());
						thisRay.set_dir(ur*view.getVectorU() + vr*view.getVectorV() + wr*view.getVectorW());
						// set the refractive index to that of air
						//thisRay.set_refr_index(1.0);

						// randomly generate a time for this ray
						int permNum = -1;
					
						do{
							permNum = randInt(0, data->nSqrd);

							if( !permuteNumUsed[permNum] ){
								permuteNumUsed[permNum] = true;
								break;
							}
						}while(1);

						// calculate the time at which to render a surface hit
						//  by this ray(if it hits a surface)
						double time = (randDouble() + permNum) / (data->nSqrd);

						// cast the ray to get the color at this 
						//  (super-sampled) location
						gmVector3 finalColor = castRay(thisRay, 
								0, std::numeric_limits<double>::infinity(),
								time, 0);	

						// add the color to the running total
						pixelColor[0] += finalColor[0]/data->nSqrd;
						pixelColor[1] += finalColor[1]/data->nSqrd;
						pixelColor[2] += finalColor[2]/data->nSqrd;
					}
				}

				// set the color in the image array
				finalImage[ pixelX + (pixelY*numX) ] = pixelColor;
		}
		cerr << pixelY << " ";
	}
}

// a worker thread: render blocks until there are none left
static void renderWorker( void ){
	for( int block = nextBlock++; block < BLOCK_COLS*BLOCK_ROWS; block = nextBlock++ )
		renderBlock( block );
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

	const unsigned numXPixels = view.getNumXPixels(),
	               numYPixels = view.getNumYPixels();

	if( numThreads < 1 )
		numThreads = 1;
	if( numThreads > BLOCK_COLS*BLOCK_ROWS )	// more threads than blocks would idle
		numThreads = BLOCK_COLS*BLOCK_ROWS;

	// the image; every thread writes only to its own pixels
	finalImage = new gmVector3[numXPixels*numYPixels];

	// set some globals
	n = view.getSamplingSize();
	if( n < 1 )
		n = 1;
	nSqrd = n*n;
	sampling_size = 1.0/n;

	cerr << "Rendering " << numXPixels << "x" << numYPixels << " with " << n*n
		<< " samples per pixel on " << numThreads << " threads." << endl
		<< "Progress: the rows completed so far (each row is rendered in two halves)." << endl;

	std::vector<std::thread> workers;
	for( int t=0; t < numThreads; t++ )
		workers.emplace_back( renderWorker );
	for( auto& w : workers )
		w.join();

	cerr << endl;

	// .ppm header, then the pixels in order
	cout << "P3" << endl;
	cout << numXPixels << " " << numYPixels << endl;
	cout << "255" << endl;
	for( unsigned i=0; i < numXPixels*numYPixels; i++ ){
		cout << (int)( 255 * finalImage[i][0] ) << " "
			<< (int)( 255 * finalImage[i][1] ) << " "
			<< (int)( 255 * finalImage[i][2] ) << " ";
	}

	delete [] finalImage;
	return( 0 );
}
