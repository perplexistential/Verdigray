// *****************************************************************************
//    file: denoise.cc
// purpose: Open Image Denoise on the float image (see denoise.h).
//
// The "RT" filter, in its highest-quality setup (OIDN docs, "Denoising with
// prefiltering"): the albedo and normal images are first denoised by their own
// filters (they are noisy too: depth of field averages different surfaces), then
// the beauty is denoised with them and cleanAux, so the filter trusts them.
// The colours are linear; in [0,1] for Whitted (castRay clamps each sample), above 1
// for path tracing (hdr: kept for the tone map). Passed to OIDN as HDR either way.
//
// NPR ink is not denoised: hatching, stippling and edges are binary by design, and
// a denoiser would blur the lines into grey. A pixel whose samples all hit ink keeps
// its own colour; a mixed pixel (an ink object's silhouette) blends the two by the
// share of its samples that hit ink.
// *****************************************************************************

#include "denoise.h"
#include <algorithm>
#include <chrono>
#include <sys/resource.h>
#include <iostream>

#ifdef MRAY_HAVE_OIDN
#include <OpenImageDenoise/oidn.hpp>

bool denoiseAvailable( void ){ return true; }

// "balanced", not the default "high": on the 4-core laptop this was tuned on, the
// three high-quality filters took ~25 CPU s on a 480x600 frame, balanced ~9, and the
// two results differ by RMSE 0.006 (8-bit), invisible side by side (2026-12-01).
static const oidn::Quality OIDN_QUALITY = oidn::Quality::Balanced;

bool denoiseImage( std::vector<gmVector3>& img, const std::vector<gmVector3>& albedo,
		const std::vector<gmVector3>& normal, const std::vector<float>& ink,
		int w, int h, int numThreads, bool hdr ){
	using clk = std::chrono::steady_clock;
	auto ms = []( clk::time_point a, clk::time_point b ){ return std::chrono::duration<double, std::milli>( b - a ).count(); };
	// process CPU seconds (only OIDN's threads run now): steadier than wall time on a busy machine
	auto cpu = [](){ rusage r; getrusage( RUSAGE_SELF, &r );
		return r.ru_utime.tv_sec + r.ru_stime.tv_sec + 1e-6 * ( r.ru_utime.tv_usec + r.ru_stime.tv_usec ); };
	const double c0 = cpu();
	const clk::time_point t0 = clk::now();
	const size_t n = (size_t)w * h, bytes = n * 3 * sizeof( float );
	std::vector<float> col( n * 3 ), alb( n * 3 ), nor( n * 3 ), out( n * 3 );
	for( size_t i = 0; i < n; i++ )
		for( int c = 0; c < 3; c++ ){
			col[3*i+c] = (float)img[i][c];
			alb[3*i+c] = (float)std::min( std::max( albedo[i][c], 0.0 ), 1.0 );
			nor[3*i+c] = (float)normal[i][c];
		}

	// the CPU device: the same result every run, and no GPU needed
	oidn::DeviceRef device = oidn::newDevice( oidn::DeviceType::CPU );
	device.set( "numThreads", numThreads );
	device.commit();
	const char* err = nullptr;
	if( device.getError( err ) != oidn::Error::None ){
		std::cerr << "denoise: OIDN device: " << ( err ? err : "?" ) << "; not denoised" << std::endl;
		return false;
	}

	const clk::time_point t1 = clk::now();
	oidn::BufferRef colBuf = device.newBuffer( bytes ), albBuf = device.newBuffer( bytes ),
		norBuf = device.newBuffer( bytes ), outBuf = device.newBuffer( bytes );
	colBuf.write( 0, bytes, col.data() );
	albBuf.write( 0, bytes, alb.data() );
	norBuf.write( 0, bytes, nor.data() );

	// prefilter the guides in place
	oidn::FilterRef albF = device.newFilter( "RT" );
	albF.setImage( "albedo", albBuf, oidn::Format::Float3, w, h );
	albF.setImage( "output", albBuf, oidn::Format::Float3, w, h );
	albF.set( "quality", OIDN_QUALITY );
	albF.commit();
	albF.execute();
	oidn::FilterRef norF = device.newFilter( "RT" );
	norF.setImage( "normal", norBuf, oidn::Format::Float3, w, h );
	norF.setImage( "output", norBuf, oidn::Format::Float3, w, h );
	norF.set( "quality", OIDN_QUALITY );
	norF.commit();
	norF.execute();

	const clk::time_point t2 = clk::now();
	oidn::FilterRef f = device.newFilter( "RT" );
	f.setImage( "color",  colBuf, oidn::Format::Float3, w, h );
	f.setImage( "albedo", albBuf, oidn::Format::Float3, w, h );
	f.setImage( "normal", norBuf, oidn::Format::Float3, w, h );
	f.setImage( "output", outBuf, oidn::Format::Float3, w, h );
	f.set( "hdr", true );
	f.set( "cleanAux", true );
	f.set( "quality", OIDN_QUALITY );
	f.commit();
	f.execute();

	if( device.getError( err ) != oidn::Error::None ){
		std::cerr << "denoise: OIDN: " << ( err ? err : "?" ) << "; not denoised" << std::endl;
		return false;
	}
	outBuf.read( 0, bytes, out.data() );
	const clk::time_point t3 = clk::now();
	// where the time goes, for tuning (device setup, guide prefilters, beauty)
	std::cerr << "denoise: device " << ms( t0, t1 ) << " ms, albedo+normal prefilter " << ms( t1, t2 )
		<< " ms, beauty " << ms( t2, t3 ) << " ms; " << cpu() - c0 << " CPU s (" << numThreads << " threads)" << std::endl;

	for( size_t i = 0; i < n; i++ ){
		const double k = ink[i];
		for( int c = 0; c < 3; c++ ){
			double d = std::max( (double)out[3*i+c], 0.0 );
			if( !hdr ) d = std::min( d, 1.0 );
			img[i][c] = img[i][c] * k + d * ( 1.0 - k );
		}
	}
	return true;
}

#else

bool denoiseAvailable( void ){ return false; }

bool denoiseImage( std::vector<gmVector3>&, const std::vector<gmVector3>&,
		const std::vector<gmVector3>&, const std::vector<float>&, int, int, int, bool ){
	return false;
}

#endif
