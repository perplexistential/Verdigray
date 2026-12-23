// *****************************************************************************
//    file: film_psf.cc
// purpose: mrt-198: the lens's diffraction on the film (see film_psf.h)
// *****************************************************************************
#include "film_psf.h"
#include "spectrum.h"
#include "spectral.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <complex>
#include <new>
#include <thread>

namespace filmpsf {
namespace {

typedef std::complex<double> cd;
// a plain product: std::complex's operator* goes through __muldc3 (its checks for
//  infinities) unless -ffast-math, several times slower
inline cd mul( const cd& a, const cd& b ){
	return cd( a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real() );
}

// work items 0..n-1 in contiguous blocks over T threads
template<class F> void parallel( int n, int T, F f ){
	T = std::max( 1, std::min( T, n ) );
	if( T == 1 ){ for( int i = 0; i < n; i++ ) f( i, 0 );  return; }
	std::vector<std::thread> th;
	for( int t = 0; t < T; t++ )
		th.emplace_back( [=, &f]{
			const int a = (int)( (long)n * t / T ), b = (int)( (long)n * ( t + 1 ) / T );
			for( int i = a; i < b; i++ ) f( i, t );
		} );
	for( auto& t : th ) t.join();
}

// Bessel J1: Abramowitz and Stegun 9.4.4 / 9.4.6 (as Numerical Recipes' bessj1;
//  absolute error under 1e-8), the same as tools/bright_edges/lib198.py
double j1( double x ){
	const double ax = fabs( x );
	if( ax < 8.0 ){
		const double y = x * x;
		const double a = x * ( 72362614232.0 + y * ( -7895059235.0 + y * ( 242396853.1 + y * ( -2972611.439 + y * ( 15704.48260 + y * ( -30.16036606 ) ) ) ) ) );
		const double b = 144725228442.0 + y * ( 2300535178.0 + y * ( 18583304.74 + y * ( 99447.43394 + y * ( 376.9991397 + y ) ) ) );
		return a / b;
	}
	const double z = 8.0 / ax, y = z * z, xx = ax - 2.356194491;
	const double a = 1.0 + y * ( 0.183105e-2 + y * ( -0.3516396496e-4 + y * ( 0.2457520174e-5 + y * ( -0.240337019e-6 ) ) ) );
	const double b = 0.04687499995 + y * ( -0.2002690873e-3 + y * ( 0.8449199096e-5 + y * ( -0.88228987e-6 + y * 0.105787412e-6 ) ) );
	const double r = sqrt( 0.636619772 / ax ) * ( cos( xx ) * a - z * sin( xx ) * b );
	return x > 0.0 ? r : -r;
}

// the Airy pattern per unit area at r pixels (s = lambda N in pixels); its integral is 1
double airy( double r, double s ){
	const double q = M_PI * r / s;
	const double v = q < 1e-6 ? 1.0 : 2.0 * j1( q ) / q;
	return M_PI / ( 4.0 * s * s ) * v * v;
}

// the smallest n' >= n of the form 2^a, 3 x 2^a or 9 x 2^a: the generic radix-3 and -5
//  stages are slow (measured, one transform: 4096 x 2304 0.28 s, 4000 x 2250 0.53 s,
//  3888 x 2187 about 1 s)
int smooth23( int n ){
	for( ;; n++ ){
		int m = n;
		while( m % 2 == 0 ) m /= 2;
		if( m == 1 || m == 3 || m == 9 ) return n;
	}
}

// A mixed-radix (4, 2, 3, 5) FFT, recursive decimation in time; forward is
//  X_k = sum_n x_n exp(-2 pi i k n / N), inverse the same with +i (unscaled)
struct Fft {
	int n = 0;
	std::vector<int> fac;
	std::vector<cd> tw, twi;		// exp(-2 pi i k / n), exp(+2 pi i k / n)
	explicit Fft( int n_ ) : n( n_ ){
		int m = n;
		while( m % 4 == 0 ){ fac.push_back( 4 );  m /= 4; }
		for( int p : { 2, 3, 5 } ) while( m % p == 0 ){ fac.push_back( p );  m /= p; }
		tw.resize( n );  twi.resize( n );
		for( int k = 0; k < n; k++ ){ tw[k] = std::polar( 1.0, -2.0 * M_PI * k / n );  twi[k] = std::conj( tw[k] ); }
	}
	void rec( const cd* in, int stride, cd* out, int len, int fi, int step, bool inv ) const {
		if( len == 1 ){ out[0] = in[0];  return; }
		const int p = fac[fi], m = len / p;
		for( int j = 0; j < p; j++ ) rec( in + j * stride, stride * p, out + j * m, m, fi + 1, step * p, inv );
		const cd* W = inv ? twi.data() : tw.data();
		cd* o0 = out;  cd* o1 = out + m;  cd* o2 = out + 2 * m;  cd* o3 = out + 3 * m;
		if( p == 2 ){
			for( int k = 0; k < m; k++ ){
				const cd a = o0[k], b = mul( o1[k], W[k * step] );
				o0[k] = a + b;  o1[k] = a - b;
			}
			return;
		}
		if( p == 4 ){
			for( int k = 0; k < m; k++ ){
				const cd t0 = o0[k], t1 = mul( o1[k], W[k * step] ), t2 = mul( o2[k], W[2 * k * step] ), t3 = mul( o3[k], W[3 * k * step] );
				const cd a = t0 + t2, b = t0 - t2, c = t1 + t3, d = t1 - t3;
				const cd id( -d.imag(), d.real() );		// i d
				o0[k] = a + c;  o2[k] = a - c;
				if( inv ){ o1[k] = b + id;  o3[k] = b - id; }
				else     { o1[k] = b - id;  o3[k] = b + id; }
			}
			return;
		}
		cd w[5];			// exp(-+2 pi i q / p)
		for( int q = 0; q < p; q++ ) w[q] = W[q * ( n / p )];
		cd t[5];
		for( int k = 0; k < m; k++ ){
			t[0] = out[k];
			for( int j = 1; j < p; j++ ) t[j] = mul( out[j * m + k], W[j * k * step] );	// exp(-+2 pi i j k / len); j k step < n
			for( int q = 0; q < p; q++ ){
				cd s = t[0];
				for( int j = 1; j < p; j++ ) s += mul( t[j], w[( j * q ) % p] );
				out[q * m + k] = s;
			}
		}
	}
	void run( const cd* in, int stride, cd* out, bool inv ) const { rec( in, stride, out, n, 0, 1, inv ); }
};

// in place, rows then columns
void fft2( std::vector<cd>& a, int nx, int ny, bool inv, int T ){
	const Fft fx( nx ), fy( ny );
	T = std::max( 1, T );
	std::vector<std::vector<cd>> buf( T, std::vector<cd>( 2 * std::max( nx, ny ) ) );
	parallel( ny, T, [&]( int y, int t ){
		cd* row = &a[(size_t)y * nx];
		cd* tmp = buf[t].data();
		fx.run( row, 1, tmp, inv );
		std::copy( tmp, tmp + nx, row );
	} );
	// columns in blocks of 8 (a cache line or two of each row at a time)
	const int B = 8, nb = ( nx + B - 1 ) / B;
	std::vector<std::vector<cd>> col( T, std::vector<cd>( (size_t)B * ny ) );
	parallel( nb, T, [&]( int b, int t ){
		const int x0 = b * B, x1 = std::min( nx, x0 + B );
		cd* c = col[t].data();
		cd* tmp = buf[t].data();
		for( int y = 0; y < ny; y++ )
			for( int x = x0; x < x1; x++ ) c[(size_t)( x - x0 ) * ny + y] = a[(size_t)y * nx + x];
		for( int x = x0; x < x1; x++ ){
			fy.run( c + (size_t)( x - x0 ) * ny, 1, tmp, inv );
			std::copy( tmp, tmp + ny, c + (size_t)( x - x0 ) * ny );
		}
		for( int y = 0; y < ny; y++ )
			for( int x = x0; x < x1; x++ ) a[(size_t)y * nx + x] = c[(size_t)( x - x0 ) * ny + y];
	} );
}

}	// namespace

double kernelQuad( double s, int dx, int dy, int n ){
	// midpoints, n a pixel; the tent's weights sum to 1 exactly. Converges as 1 / n^2
	//  (measured: n 256 is within 1e-5 of the limit for s >= 0.1)
	double t = 0.0;
	for( int i = 0; i < 2 * n; i++ ){
		const double a = -1.0 + ( i + 0.5 ) / n, wa = ( 1.0 - fabs( a ) ) / n;
		double row = 0.0;
		for( int j = 0; j < 2 * n; j++ ){
			const double b = -1.0 + ( j + 0.5 ) / n, wb = ( 1.0 - fabs( b ) ) / n;
			row += wb * airy( hypot( dx + a, dy + b ), s );
		}
		t += wa * row;
	}
	return t;
}

// J1(q)^2 -> (1 / (pi q)) (1 - sin 2q) for large q: the pattern's mean is s / (pi^3 r^3);
//  the tent's variance (1/6 in x and in y) adds (1/12) Laplacian(r^-3) = (3/4) r^-5
double kernelFar( double s, double r ){
	return s / ( M_PI * M_PI * M_PI ) * ( 1.0 / ( r * r * r ) + 0.75 / ( r * r * r * r * r ) );
}

void nearKernel( const std::vector<double>& s, const std::vector<double> wt[3], int R0, std::vector<double> out[3], int numThreads ){
	// K(d) = int A(rho) 2 pi rho g_d(rho) drho, A the channel's pattern (the bands' Airy
	//  patterns mixed by weight: radial, so done once), g_d(rho) the tent's mean over the
	//  circle of radius rho round d, over the arc that meets the tent's square. Out to
	//  rho1 = 40 s_max at s_min / 64 a step (midpoints; the core is s / pi wide); beyond,
	//  A by its mean, s / (pi^3 rho^3), at 0.01 pixel a step (the oscillation it leaves
	//  out averages to ~1e-4 of it against the smooth g). Checked against kernelQuad at
	//  n 256: every offset within 1e-4 of the light, the centre 7e-5 (mrt-198)
	double smin = 1e300, smax = 0.0, sbar[3] = { 0, 0, 0 };
	for( size_t i = 0; i < s.size(); i++ ){
		smin = std::min( smin, s[i] );  smax = std::max( smax, s[i] );
		for( int k = 0; k < 3; k++ ) sbar[k] += wt[k][i] * s[i];
	}
	const double rhoEnd = hypot( R0 + 1.0, R0 + 1.0 ), rho1 = std::min( 40.0 * smax, rhoEnd );
	std::vector<double> rho, wA[3];			// nodes, and A x 2 pi rho x step per channel
	const int n1 = (int)ceil( rho1 / ( smin / 64.0 ) );
	for( int j = 0; j < n1; j++ ){
		const double h = rho1 / n1, r = ( j + 0.5 ) * h;
		double a[3] = { 0, 0, 0 };
		for( size_t i = 0; i < s.size(); i++ ){
			const double v = airy( r, s[i] );
			for( int k = 0; k < 3; k++ ) a[k] += wt[k][i] * v;
		}
		rho.push_back( r );
		for( int k = 0; k < 3; k++ ) wA[k].push_back( a[k] * 2.0 * M_PI * r * h );
	}
	if( rho1 < rhoEnd ){
		const int n2 = (int)ceil( ( rhoEnd - rho1 ) / 0.01 );
		for( int j = 0; j < n2; j++ ){
			const double h = ( rhoEnd - rho1 ) / n2, r = rho1 + ( j + 0.5 ) * h;
			rho.push_back( r );
			for( int k = 0; k < 3; k++ ) wA[k].push_back( sbar[k] / ( M_PI * M_PI * M_PI * r * r * r ) * 2.0 * M_PI * r * h );
		}
	}
	const int NPHI = 128;		// over the arc
	std::vector<int> offs;			// dy * (R0 + 1) + dx
	for( int dy = 0; dy <= R0; dy++ )
		for( int dx = dy; dx <= R0; dx++ ) if( dx * dx + dy * dy <= R0 * R0 ) offs.push_back( dy * ( R0 + 1 ) + dx );
	for( int k = 0; k < 3; k++ ) out[k].assign( (size_t)( R0 + 1 ) * ( R0 + 1 ), 0.0 );
	parallel( (int)offs.size(), numThreads, [&]( int jo, int ){
		const int o = offs[jo], dx = o % ( R0 + 1 ), dy = o / ( R0 + 1 );
		// the tent (the square |x|, |y| < 1) meets the circle only for |rho - |d|| < sqrt 2
		const double r = hypot( dx, dy ), lo = r - M_SQRT2, hi = r + M_SQRT2;
		const double toward = atan2( -dy, -dx );		// from d to the square's centre
		double v[3] = { 0, 0, 0 };
		for( size_t j = 0; j < rho.size(); j++ ){
			if( rho[j] <= lo || rho[j] >= hi ) continue;
			// |d + rho e|^2 < 2 (the square's corner) only within alpha of that direction
			const double c = r > 0.0 ? ( r * r + rho[j] * rho[j] - 2.0 ) / ( 2.0 * r * rho[j] ) : -1.0;
			const double alpha = acos( std::min( 1.0, std::max( -1.0, c ) ) );
			double g = 0.0;
			for( int p = 0; p < NPHI; p++ ){
				const double phi = toward + alpha * ( 2.0 * ( p + 0.5 ) / NPHI - 1.0 );
				const double x = fabs( dx + rho[j] * cos( phi ) ), y = fabs( dy + rho[j] * sin( phi ) );
				if( x < 1.0 && y < 1.0 ) g += ( 1.0 - x ) * ( 1.0 - y );
			}
			g *= 2.0 * alpha / ( 2.0 * M_PI * NPHI );
			for( int k = 0; k < 3; k++ ) v[k] += wA[k][j] * g;
		}
		for( int k = 0; k < 3; k++ ) out[k][o] = v[k];
	} );
}

bool apply( std::vector<gmVector3>& img, int w, int h, double pxPerNm, int numThreads, Report& rep, bool normalise ){
	auto t0 = std::chrono::steady_clock::now();
	const int T = std::max( 1, numThreads );

	// each channel's response to white light by 10 nm band (spectrum.h, spectral.h)
	const spectrum::Table& tab = spectrum::table();
	const int NB = spectrum::BINS / 10;
	std::vector<double> lam, wt[3];
	double tot[3] = { 0, 0, 0 };
	for( int b = 0; b < NB; b++ ){
		double c[3] = { 0, 0, 0 };
		for( int i = 10 * b; i < 10 * b + 10; i++ ){
			const double W = spectral::white( spectrum::LAMBDA_MIN + i + 0.5 );
			for( int k = 0; k < 3; k++ ) c[k] += tab.w[i][k] * W;
		}
		if( c[0] + c[1] + c[2] <= 0.0 ) continue;
		lam.push_back( spectrum::LAMBDA_MIN + 10 * b + 5.0 );
		for( int k = 0; k < 3; k++ ){ wt[k].push_back( c[k] );  tot[k] += c[k]; }
	}
	double smax = 0.0;
	for( int k = 0; k < 3; k++ ){
		rep.s[k] = 0.0;
		for( size_t i = 0; i < lam.size(); i++ ){ wt[k][i] /= tot[k];  rep.s[k] += wt[k][i] * lam[i] * pxPerNm; }
	}
	for( double l : lam ) smax = std::max( smax, l * pxPerNm );

	// the near kernel, offsets dx >= dy >= 0 within R0
	const int R0 = std::max( 12, std::min( 256, (int)ceil( 16.0 * smax ) ) );
	std::vector<double> sv, wv[3], nearK[3];
	for( size_t i = 0; i < lam.size(); i++ )
		if( wt[0][i] + wt[1][i] + wt[2][i] >= 1e-6 ){
			sv.push_back( lam[i] * pxPerNm );
			for( int k = 0; k < 3; k++ ) wv[k].push_back( wt[k][i] );
		}
	nearKernel( sv, wv, R0, nearK, T );
	for( int k = 0; k < 3; k++ ) rep.centreDirect[k] = nearK[k][0];

	// a pixel that is not a number would spread over the whole frame through the FFT:
	//  out of the convolution, and back in its own pixel afterwards (counted)
	std::vector<std::pair<size_t, gmVector3>> bad;
	for( size_t i = 0; i < img.size(); i++ )
		if( !std::isfinite( img[i][0] ) || !std::isfinite( img[i][1] ) || !std::isfinite( img[i][2] ) ){
			bad.emplace_back( i, img[i] );
			img[i] = gmVector3( 0, 0, 0 );
		}
	rep.nonFinite = bad.size();

	// the planes: the frame at [0, w) x [0, h), zero beyond; every pair of frame pixels
	//  is an offset within Rx, Ry, and the size 2R + 1 keeps the circular convolution
	//  from wrapping onto the frame
	const int Rx = w - 1, Ry = h - 1;
	const int nx = smooth23( 2 * Rx + 1 ), ny = smooth23( 2 * Ry + 1 );
	rep.nx = nx;  rep.ny = ny;
	std::vector<cd> plane;
	std::vector<double> kA, kB;
	try{
		plane.resize( (size_t)nx * ny );
		kA.resize( (size_t)nx * ny );
		kB.resize( (size_t)nx * ny );
	}
	catch( const std::bad_alloc& ){
		for( auto& b : bad ) img[b.first] = b.second;
		return false;
	}
	const double sc = 1.0 / ( (double)nx * ny );		// the inverse's 1 / (nx ny), folded into the kernels

	// channel k's kernel into the plane's real or imaginary part, the centre last: 1
	//  minus all the others over the whole lattice (those off the plane by the far
	//  form's integral outside the rectangle, int r^-3 dA = 4 sqrt(a^2 + b^2) / (a b),
	//  a and b its half sides)
	auto fillKernel = [&]( int k, bool im ){
		const double sk = rep.s[k];
		std::vector<double> part( T, 0.0 );
		parallel( ny, T, [&]( int iy, int t ){
			const int dy = iy <= Ry ? iy : iy >= ny - Ry ? iy - ny : INT_MAX;
			cd* row = &plane[(size_t)iy * nx];
			double sum = 0.0;
			for( int ix = 0; ix < nx; ix++ ){
				const int dx = ix <= Rx ? ix : ix >= nx - Rx ? ix - nx : INT_MAX;
				double v = 0.0;
				if( dx != INT_MAX && dy != INT_MAX && ( dx || dy ) ){
					const int ax = std::max( abs( dx ), abs( dy ) ), ay = std::min( abs( dx ), abs( dy ) );
					const double r2 = (double)ax * ax + (double)ay * ay;
					v = r2 <= (double)R0 * R0 ? nearK[k][ay * ( R0 + 1 ) + ax] : kernelFar( sk, sqrt( r2 ) );
				}
				if( im ) row[ix].imag( v );  else row[ix] = v;
				sum += v;
			}
			part[t] += sum;
		} );
		double others = 0.0;
		for( double p : part ) others += p;
		const double a = Rx + 0.5, b = Ry + 0.5;
		others += sk / ( M_PI * M_PI * M_PI ) * 4.0 * sqrt( a * a + b * b ) / ( a * b );
		rep.centre[k] = 1.0 - others;
		if( im ) plane[0].imag( rep.centre[k] );  else plane[0].real( rep.centre[k] );
	};
	// the picture's channel k (k 3: the frame itself, 1 on every pixel) into the real or
	//  imaginary part, zero off the frame
	auto fillImage = [&]( int k, bool im ){
		parallel( ny, T, [&]( int iy, int ){
			cd* row = &plane[(size_t)iy * nx];
			for( int ix = 0; ix < nx; ix++ ){
				const double v = iy >= h || ix >= w ? 0.0 : k == 3 ? 1.0 : img[(size_t)iy * w + ix][k];
				if( im ) row[ix].imag( v );  else row[ix] = v;
			}
		} );
	};
	// each kernel is real and even, so is its transform: two kernels in one FFT
	//  (real part red, imaginary green) come out as the two transforms, apart
	auto takeKernels = [&]( bool two ){
		parallel( ny, T, [&]( int iy, int ){
			for( int ix = 0; ix < nx; ix++ ){
				const size_t i = (size_t)iy * nx + ix;
				kA[i] = plane[i].real() * sc;
				if( two ) kB[i] = plane[i].imag() * sc;
			}
		} );
	};
	// Z = X + iY through red's kernel (X) and green's (Y): X's transform is
	//  (Z[f] + conj Z[-f]) / 2 and Y's (Z[f] - conj Z[-f]) / 2i; each times its kernel,
	//  recombined as X' + iY' in place, f and -f at once
	auto redGreen = [&]( void ){
		fft2( plane, nx, ny, false, T );
		parallel( ny / 2 + 1, T, [&]( int iy, int ){
			const int jy = ( ny - iy ) % ny;
			for( int ix = 0; ix < nx; ix++ ){
				const int jx = ( nx - ix ) % nx;
				if( iy == jy && ix > jx ) continue;			// done as the other of the pair
				const size_t i = (size_t)iy * nx + ix, j = (size_t)jy * nx + jx;
				const double p = 0.5 * ( kA[i] + kB[i] ), m = 0.5 * ( kA[i] - kB[i] );	// the same at -f
				const cd a = plane[i], b = plane[j];
				plane[i] = a * p + std::conj( b ) * m;
				plane[j] = b * p + std::conj( a ) * m;
			}
		} );
		fft2( plane, nx, ny, true, T );
	};
	// Outside the frame nothing is known. A pixel's light is the light it gets from the
	//  frame over the share of its kernel the frame covers (normalised convolution): a
	//  uniform picture stays uniform to its edges, and nothing is made up out there (a
	//  copied edge would multiply a highlight on the border by the copies). Below 0 is
	//  round-off.
	auto put = [&]( size_t i, int k, double light, double cover ){
		img[i][k] = std::max( 0.0, normalise ? light / std::max( cover, 1e-12 ) : light );
	};

	// red and green: the light, kept in the picture, then the frame's cover
	fillKernel( 0, false );  fillKernel( 1, true );
	fft2( plane, nx, ny, false, T );
	takeKernels( true );
	fillImage( 0, false );  fillImage( 1, true );
	redGreen();
	parallel( h, T, [&]( int y, int ){
		for( int x = 0; x < w; x++ ){
			const cd& c = plane[(size_t)y * nx + x];
			img[(size_t)y * w + x][0] = c.real();  img[(size_t)y * w + x][1] = c.imag();
		}
	} );
	fillImage( 3, false );  fillImage( 3, true );
	redGreen();
	parallel( h, T, [&]( int y, int ){
		for( int x = 0; x < w; x++ ){
			const cd& c = plane[(size_t)y * nx + x];
			const size_t i = (size_t)y * w + x;
			put( i, 0, img[i][0], c.real() );  put( i, 1, img[i][1], c.imag() );
		}
	} );
	// blue and its cover together (one kernel for both)
	fillKernel( 2, false );
	fft2( plane, nx, ny, false, T );
	takeKernels( false );
	fillImage( 2, false );  fillImage( 3, true );
	fft2( plane, nx, ny, false, T );
	parallel( ny, T, [&]( int iy, int ){
		for( int ix = 0; ix < nx; ix++ ) plane[(size_t)iy * nx + ix] *= kA[(size_t)iy * nx + ix];
	} );
	fft2( plane, nx, ny, true, T );
	parallel( h, T, [&]( int y, int ){
		for( int x = 0; x < w; x++ ){
			const cd& c = plane[(size_t)y * nx + x];
			put( (size_t)y * w + x, 2, c.real(), c.imag() );
		}
	} );
	for( auto& b : bad ) img[b.first] = b.second;
	rep.ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
	return true;
}

}	// namespace filmpsf
