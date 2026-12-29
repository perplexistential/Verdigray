// *****************************************************************************
//    file: gpu/shared/lamp.h
// purpose: Paths traced from the lamp (lamp_paths.h): the densities and the weight, one
//          copy for the CPU (path.cc, lamp_paths.cc, in doubles) and the GPU (programs.cu, in
//          floats). Both tracers must give the same path the same weight, or light is
//          lost or counted twice.
//
// A path that both can make: eye, x1 (matt, seen directly; or glossy: glossySeen), ..., glass, y on a lamp.
// Every vertex between is matt, a sharp mirror or smooth glass. With N pixels and as many
// lamp paths as camera samples, the expected numbers of it are
//   from the eye:   Pc(x1)  q(x1)  prod (cos / pi at each matt vertex)  prod (picks)
//   from the lamp:  N  pA(y)  pw(w)  the same products, read the other way
// per unit area at x1 and the rest of the path's measure. A matt vertex's cos / pi
// belongs to the side a tracer arrives at or leaves by, so what does not cancel is one
// cosine at the lamp and one pi (Veach 1997, 10.2 and 10.3, for this short list of
// surfaces); a Fresnel or a mirror pick is the same both ways. Their ratio is ratio()
// below, and the balance heuristic gives the lamp path r / (1 + r), the camera's 1 / (1 + r).
// Russian roulette is left out of both: a weight may be any function of the path alone.
// *****************************************************************************

#ifndef MRT_GPU_LAMP_H
#define MRT_GPU_LAMP_H

#include <math.h>

#if defined( __CUDACC__ )
#  define MRT_LP __host__ __device__ __forceinline__
#else
#  define MRT_LP inline
#endif

namespace mrt {
namespace lamp {

// a lamp path goes on from a vertex as often as it `brings` light on (the strongest channel or lane of its factor there), at most always, and is
//  divided by that chance, `live`. u: gives a random number in [0, 1)
template<class R, class Draw> MRT_LP bool livesOn( R brings, R& live, Draw&& u ){
	live = brings >= R( 1 ) ? R( 1 ) : brings;
	return live > R( 0 ) && u() < live;
}

// mrt-202: a lamp path in a spectral scene carries a number for each wavelength (its lanes). How much more than their mean the strongest
//  of the lanes with light takes (w, the factors): a path goes on past a surface by that one, as without spectra by the strongest channel.
//  By the mean, few went on from a red ball, and each with some three times the light in one colour
template<class R> MRT_LP R lanesTop( const R* lane, const R* w, int lanes, R mean ){
	R most = mean;
	for( int k = 0; k < lanes; k++ ) if( lane[k] > R( 0 ) && w[k] > most ) most = w[k];
	return mean > R( 0 ) ? most / mean : R( 1 );
}

// mrt-202: a lamp path in a spectral scene carries one number for each of its wavelengths (its lanes), over the light they
//  share (Scene::lampPathAs `lane`, `beta`; programs.cu __raygen__lamps). Whatever gives a factor for each lane goes through here.
// The lanes take the factors w, by how they differ from their mean over the light they carry, which is returned for `beta`: their
//  sum never changes. 0: no light is left
template<class R> MRT_LP R lanesTake( R* lane, const R* w, int lanes ){
	R a = R( 0 ), b = R( 0 );
	for( int k = 0; k < lanes; k++ ){ a += lane[k] * w[k];  b += lane[k]; }
	const R g = b > R( 0 ) ? a / b : R( 0 );
	if( !( g > R( 0 ) ) ) return R( 0 );
	for( int k = 0; k < lanes; k++ ) lane[k] *= w[k] / g;
	return g;
}
// ... and one lane is drawn (u), as often as it has light, where a surface can be followed at one wavelength only, as the camera's
//  paths do there: what a random walk or a film does to it is no factor. all: their sum, which that one then carries for them
//  (each keeps its own in the mean). -1: there is no light
template<class R> MRT_LP int laneDrawn( const R* lane, int lanes, R u, R& all ){
	all = R( 0 );
	for( int k = 0; k < lanes; k++ ) all += lane[k];
	int j = -1;
	R x = u * all;
	for( int k = 0; k < lanes; k++ ) if( lane[k] > R( 0 ) ){
		j = k;
		if( x < lane[k] ) break;
		x -= lane[k];
	}
	return j;
}
template<class R> MRT_LP int laneAlone( R* lane, int lanes, R u ){
	R all;
	const int j = laneDrawn( lane, lanes, u, all );
	for( int k = 0; k < lanes; k++ ) lane[k] = k == j ? all : R( 0 );
	return j;
}

// ... at a dispersive glass (mrt-202): one of those that have light, all as likely, as the camera's path picks its own there.
//  (Not by the light: a lane under a bright line of the lamp is drawn the more often for it already.) -1: none has any
template<class R> MRT_LP int laneEven( R* lane, int lanes, R u ){
	int n = 0, j = -1;
	for( int k = 0; k < lanes; k++ ) n += lane[k] > R( 0 );
	int left = (int)( u * R( n ) );
	if( left > n - 1 ) left = n - 1;
	for( int k = 0; k < lanes; k++ ) if( lane[k] > R( 0 ) && left-- == 0 ) j = k;
	for( int k = 0; k < lanes; k++ ) lane[k] = k == j ? lane[k] * R( n ) : R( 0 );
	return j;
}

enum { MAX_TARGETS = 64 };		// objects aimed at: the largest glass ones, then (mrt-193) the largest with a sharp mirror share (the rest stay the path tracer's)

// mrt-171, a camera with a lens. A path to it has one more vertex, the point q where its ray
//  crosses the plane through the eye (the thin lens itself; a traced lens's entrance pupil,
//  the ray's line carried on as if there were no glass). A lamp path picks q evenly on
//  `radius`; the camera's ray brings its own. The weight is a function of q and the path
//  alone, so both sides get the same number (lensDensity, seenFrom).
enum { LENS_NONE = 0, LENS_THIN, LENS_TRACED };

// the pinhole camera, as mray.cc aims it: film point (fx, fy) in pixels looks along
//  (llu + fx ru) U + (llv + fy rv) V + wr W
template<class V, class R> struct Cam {
	V eye, U, Vv, W;
	R llu, llv, ru, rv, wr;
	int w, h;
	R ds;			// its texture filter's width in pixels (mray.cc: max(1/8, 1/n))
};
// mrt-171: and with a lens (apart from Cam, whose layout the programs without a lens read)
template<class V, class R> struct LensCam : Cam<V, R> {
	int lens;		// LENS_*; the rest is for a lens only
	R radius;		// of the lens, or of the disc that holds a traced lens's entrance pupil
	R focus;		// thin: the focus plane's distance
	int blades;		// thin: >= 3: a polygon, as mray.cc lensPoint
	R bladeRot;
	R filmScale;	// traced: film mm per viewport unit (the film is the image turned over)
	// traced: a pixel's light, and the camera's density (its pupil bounds at the film's centre;
	//  any constant is right, this one shares the light well), over cos / area: mray.cc
	R gain, dens;
	int turn;		// mrt-189, TURN_*: what else moves the camera's rays (gpu/shared/lamp_glare.h)
	R least;		// traced, with TURN_GLARE or (mrt-211) a very wide lens: past this cosine to the axis the light stays the camera's
	// mrt-211, thin: the view's lens words, which say what film point sees a ray, and how strongly (filmSeen)
	R halfDiag;		// the film's half diagonal, viewport units, the unit of a film point here; 0: no such word
	R catEye;		// `bokeh_cat_eye`
	R distort;		// `lens_distortion`, over -1/3
	int fault;		// a check's switch (MRT_LENS_FAULT, mray.cc), FAULT_*
};
enum { FAULT_CATEYE = 1, FAULT_DISTORT = 2 };
enum { TURN_GLARE = 1, TURN_DIFFRACT = 2 };
// the directions ds pixels over in x and in y from film point (fx, fy): the camera ray's
//  differentials, so that a texture is filtered here as the path tracer sees it
template<class V, class R>
MRT_LP void pixelRays( const Cam<V, R>& c, R fx, R fy, V& dx, V& dy ){
	const R u = c.llu + fx * c.ru, v = c.llv + fy * c.rv;
	const V a = c.W * c.wr;
	dx = c.U * ( u + c.ds * c.ru ) + c.Vv * v + a;
	dy = c.U * u + c.Vv * ( v + c.ds * c.rv ) + a;
}
// mrt-211, `lens_distortion` K: the camera looks along (u, v) (1 + K q^2) for the film point (u, v), q its distance from
//  the middle over the half diagonal (mray.cc samplePixel)
template<class V, class R>
MRT_LP void bend( const LensCam<V, R>& c, R& u, R& v ){
	const R s = R( 1 ) + c.distort * ( u * u + v * v ) / ( c.halfDiag * c.halfDiag );
	u = u * s;  v = v * s;
}
// the same for a camera with a lens: rays from a, the first one along unit w (mray.cc `aimed`)
template<class V, class R>
MRT_LP void lensRays( const LensCam<V, R>& c, R fx, R fy, const V& a, const V& w, V& dx, V& dy ){
	pixelRays( c, fx, fy, dx, dy );
	if( c.lens == LENS_NONE ) return;
	if( c.lens == LENS_THIN ){
		const R s = -c.focus / c.wr;
		if( c.distort != R( 0 ) ){		// mrt-211: each through its own bent film point
			const R u = c.llu + fx * c.ru, v = c.llv + fy * c.rv;
			R ux = u + c.ds * c.ru, vx = v, uy = u, vy = v + c.ds * c.rv;
			bend( c, ux, vx );
			bend( c, uy, vy );
			const V e = c.eye - a, f = c.W * c.wr;
			dx = e + ( c.U * ux + c.Vv * vx + f ) * s;
			dy = e + ( c.U * uy + c.Vv * vy + f ) * s;
			return;
		}
		dx = c.eye + dx * s - a;
		dy = c.eye + dy * s - a;
	}
	else{
		V p0 = c.U * ( c.llu + fx * c.ru ) + c.Vv * ( c.llv + fy * c.rv ) + c.W * c.wr;
		p0 = p0 * ( R( 1 ) / (R)sqrt( dot( p0, p0 ) ) );
		dx = w + dx * ( R( 1 ) / (R)sqrt( dot( dx, dx ) ) ) - p0;
		dy = w + dy * ( R( 1 ) / (R)sqrt( dot( dy, dy ) ) ) - p0;
	}
}
// an object's bounding sphere, aimed at (glass; with `lamp_paths_everywhere` also a sharp mirror share,
//  mrt-193); p: its chance among the targets when a lamp path is aimed (they sum to 1)
template<class V, class R> struct Target { V c;  R r;  R p; };

// the target an aimed lamp path takes for u in [0, 1): each by its p
template<class V, class R>
MRT_LP int pickTarget( const Target<V, R>* t, int k, R u ){
	int j = 0;
	R c = t[0].p;
	while( j < k - 1 && !( u < c ) ){ j++;  c = c + t[j].p; }
	return j;
}

template<class R> MRT_LP R root( R x ){ return x > R( 0 ) ? (R)sqrt( x ) : R( 0 ); }
// sin and cos of a view's lens words (small angles). In doubles on the card by sinpi and cospi: OptiX's compiler (driver of
//  Dec 2026) ends with a segmentation fault on CUDA's own sin and cos of a double in a function that __raygen__render calls
template<class R> MRT_LP R sine( R x ){ return (R)sin( x ); }
template<class R> MRT_LP R cosine( R x ){ return (R)cos( x ); }
#if defined( __CUDA_ARCH__ )
template<> MRT_LP double sine( double x ){ return sinpi( x * 0.3183098861837907 ); }
template<> MRT_LP double cosine( double x ){ return cospi( x * 0.3183098861837907 ); }
#endif

// the density of one pixel's camera rays at x, per unit area of a surface with normal n,
//  and the film point x is seen at; 0: behind the camera
template<class V, class R>
MRT_LP R pixelDensity( const Cam<V, R>& c, const V& x, const V& n, R& fx, R& fy ){
	const V v = x - c.eye;
	const R t = c.wr / dot( v, c.W );
	if( !( t > R( 0 ) ) ) return R( 0 );
	fx = ( dot( v, c.U ) * t - c.llu ) / c.ru;
	fy = ( dot( v, c.Vv ) * t - c.llv ) / c.rv;
	// film area -> solid angle (d^2 / cos at the film) -> area at x
	const R d2 = dot( v, v ), d = root( d2 ), cf = (R)fabs( dot( v, c.W ) ) / d, df = (R)fabs( c.wr ) / cf;
	return df * df / ( c.ru * c.rv * cf ) * (R)fabs( dot( n, v ) ) / ( d2 * d );
}

// a point on the lens, evenly: a disc, or the thin lens's polygon (mray.cc lensPoint)
template<class V, class R>
MRT_LP V lensPoint( const LensCam<V, R>& c, R u, R v ){
	const R pi2 = R( 6.283185307179586 );
	R x, y;
	if( c.lens == LENS_THIN && c.blades >= 3 ){
		const R a = pi2 / (R)c.blades, fu = u * (R)c.blades;
		const int i = (int)fu, k = i < c.blades ? i : c.blades - 1;
		const R a0 = c.bladeRot + (R)k * a, a1 = a0 + a, r = root( fu - (R)k );
		const R w0 = r * ( R( 1 ) - v ), w1 = r * v;
		x = w0 * (R)cos( a0 ) + w1 * (R)cos( a1 );
		y = w0 * (R)sin( a0 ) + w1 * (R)sin( a1 );
	}
	else{
		const R r = root( u );
		x = r * (R)cos( pi2 * v );
		y = r * (R)sin( pi2 * v );
	}
	return c.eye + c.U * ( x * c.radius ) + c.Vv * ( y * c.radius );
}

// a camera with a lens, through its point q: the density of one pixel's rays at x, per unit
//  area of a surface with normal n. A traced lens: cos / distance^2 alone, times gain or dens
template<class V, class R>
MRT_LP R lensDensity( const LensCam<V, R>& c, const V& q, const V& x, const V& n ){
	const V v = x - q;
	const R d2 = dot( v, v ), d = root( d2 ), cf = -dot( v, c.W ) / d;
	if( !( cf > c.least ) ) return R( 0 );
	const R g = (R)fabs( dot( n, v ) ) / ( d2 * d );
	// thin: film -> focus plane (focus / wr)^2 -> solid angle: the pinhole's, with the eye at q
	return c.lens == LENS_THIN ? c.wr * c.wr / ( c.ru * c.rv * cf * cf * cf ) * g : cf * g;
}

// thin: the film point that sees x through q
template<class V, class R>
MRT_LP void thinFilm( const LensCam<V, R>& c, const V& q, const V& x, R& fx, R& fy ){
	const V v = x - q, f = ( q - c.eye ) + v * ( -c.focus / dot( v, c.W ) );		// on the focus plane
	const R s = -c.wr / c.focus;
	fx = ( dot( f, c.U ) * s - c.llu ) / c.ru;
	fy = ( dot( f, c.Vv ) * s - c.llv ) / c.rv;
}

// mrt-211, a cat's eye: the camera draws its lens point evenly from the part of the lens inside a circle of the
//  lens's own size about (ox, oy) (mray.cc samplePixel; units of its radius), a lamp path from the whole lens. The
//  whole lens's area over that part's: two circles' overlap, or the polygon's with the circle, a sum over its
//  edges of the triangle or the sector each makes with the circle's centre
template<class V, class R>
MRT_LP R lensOverOpen( const LensCam<V, R>& c, R ox, R oy ){
	if( c.blades < 3 ){
		const R s = root( ox * ox + oy * oy );
		return s < R( 2 ) ? R( 3.141592653589793 ) / ( R( 2 ) * (R)acos( R( 0.5 ) * s ) - R( 0.5 ) * s * root( R( 4 ) - s * s ) ) : R( 0 );
	}
	const R a = R( 6.283185307179586 ) / (R)c.blades;
	R sum = R( 0 ), px = cosine( c.bladeRot ) - ox, py = sine( c.bladeRot ) - oy;
	for( int k = 1; k <= c.blades; k++ ){
		const R nx = cosine( c.bladeRot + (R)k * a ) - ox, ny = sine( c.bladeRot + (R)k * a ) - oy, dx = nx - px, dy = ny - py;
		const R dd = dx * dx + dy * dy, b = px * dx + py * dy, h = root( b * b - dd * ( px * px + py * py - R( 1 ) ) );
		R s = ( -b - h ) / dd, t = ( -b + h ) / dd;		// the edge's part inside the circle
		s = s > R( 0 ) ? s : R( 0 );
		t = t < R( 1 ) ? t : R( 1 );
		if( h > R( 0 ) && s < t ){
			const R sx = px + dx * s, sy = py + dy * s, tx = px + dx * t, ty = py + dy * t;
			sum = sum + (R)atan2( px * sy - py * sx, px * sx + py * sy ) + ( sx * ty - sy * tx ) + (R)atan2( tx * ny - ty * nx, tx * nx + ty * ny );
		}
		else sum = sum + (R)atan2( px * ny - py * nx, px * nx + py * ny );
		px = nx;  py = ny;
	}
	return sum > R( 0 ) ? (R)c.blades * sine( a ) / sum : R( 0 );
}
// mrt-211, the way back through `lens_distortion` (bend): the film point (pixels) that looks where (fx, fy) would without it, and
//  the film area there over the area here, 1 / J: a pixel's rays spread over J times the picture they would have, so each join
//  counts that much more. q + K q^3 = Q, solved outright: for K > 0 one root, for K < 0 the inner of two, up to where the
//  picture folds back (q^2 = -1 / (3 K), outside the frame while K > -1/3). 0: no film point looks there.
//  J = (Q / q) (dQ / dq) = (1 + K q^2)(1 + 3 K q^2)
template<class V, class R>
MRT_LP R unbend( const LensCam<V, R>& c, R& fx, R& fy ){
	const R u = c.llu + fx * c.ru, v = c.llv + fy * c.rv, K = c.distort;
	const R m = root( R( 3 ) * ( K > R( 0 ) ? K : -K ) ), x = R( 1.5 ) * m * root( u * u + v * v ) / c.halfDiag;
	if( !( K > R( 0 ) || x < R( 1 ) ) ) return R( 0 );
	const R y = R( 2 ) * ( K > R( 0 ) ? (R)sinh( (R)asinh( x ) / R( 3 ) ) : sine( (R)asin( x ) / R( 3 ) ) );		// q m
	const R k = ( K > R( 0 ) ? y * y : -y * y ) / R( 3 ), s = R( 1 ) + k;		// k: K q^2
	fx = ( u / s - c.llu ) / c.ru;
	fy = ( v / s - c.llv ) / c.rv;
	return R( 1 ) / ( s * ( R( 1 ) + R( 3 ) * k ) );
}
// the bend's part of the camera's density for a ray along v through the lens point q: 1 / J above, at the film point that
//  sees it; 1 where none looks that way (a ray that the glare turned: the same for both sides, which is all a weight asks)
template<class V, class R>
MRT_LP R bentShare( const LensCam<V, R>& c, const V& q, const V& v ){
	if( c.distort == R( 0 ) ) return R( 1 );
	const V f = ( q - c.eye ) + v * ( -c.focus / dot( v, c.W ) );		// (thinFilm's)
	const R s = -c.wr / c.focus;
	R fx = ( dot( f, c.U ) * s - c.llu ) / c.ru, fy = ( dot( f, c.Vv ) * s - c.llv ) / c.rv;
	const R share = unbend( c, fx, fy );
	return share > R( 0 ) ? share : R( 1 );
}
// a join along v: Pc, from lensDensity on, becomes the camera's density for the weight, gain a pixel's light over it (1 but for
//  a traced lens and a bend, whose light filmSeen has)
template<class V, class R>
MRT_LP void joinGain( const LensCam<V, R>& c, const V& q, const V& v, R& Pc, R& gain ){
	if( c.lens == LENS_TRACED ){ Pc *= c.dens;  gain = c.gain / c.dens; }
	else if( c.distort != R( 0 ) ){
		const R share = bentShare( c, q, v );
		Pc *= share;  gain = R( 1 ) / share;
	}
}
// the cat's eye's part: how much more often than from the whole lens the camera draws the lens point q at film point (fx, fy); 0: never
template<class V, class R>
MRT_LP R catShare( const LensCam<V, R>& c, const V& q, R fx, R fy ){
	if( !( c.catEye > R( 0 ) && c.radius > R( 0 ) ) ) return R( 1 );
	const V e = q - c.eye;
	const R ox = c.catEye * ( c.llu + fx * c.ru ) / c.halfDiag, oy = c.catEye * ( c.llv + fy * c.rv ) / c.halfDiag;
	const R x = dot( e, c.U ) / c.radius - ox, y = dot( e, c.Vv ) / c.radius - oy;
	return x * x + y * y > R( 1 ) ? R( 0 ) : c.fault & FAULT_CATEYE ? R( 1 ) : lensOverOpen( c, ox, oy );
}
// halfDiag > 0: light through the lens point q that lands at film point (fx, fy): the factor on its light, 0 if
//  no film point sees it. (fx, fy) becomes the one that does. The bend's part is in the weights of both sides too (bentShare):
//  it can be large, 1 / ((1 + K)(1 + 3 K)) at the corner for K < 0, 14 at -.3. The cat's eye's, at most 2.6 in the
//  frame, is in neither's, and any weights that sum to 1 on each path are right (Veach 1997, 9.2). c is the
//  camera at the path's own time, so its halfDiag, radius and axes are the ones the camera's ray has then
template<class V, class R>
MRT_LP R filmSeen( const LensCam<V, R>& c, const V& q, R& fx, R& fy ){
	R f = R( 1 );
	if( c.distort != R( 0 ) ){		// (first: the cat's eye goes by the film point before the bend, as in samplePixel)
		f = unbend( c, fx, fy );
		if( !( f > R( 0 ) ) ) return R( 0 );
		if( c.fault & FAULT_DISTORT ) f = R( 1 );
	}
	return f * catShare( c, q, fx, fy );
}

// the camera's side of the weight: `seen` of ratio() for the camera ray from o that hit x.
//  0: no lamp path can make it (past a traced lens's disc), so it stays the camera's
template<class V, class R>
MRT_LP R seenFrom( const LensCam<V, R>& c, const V& o, const V& x, const V& n ){
	if( c.lens == LENS_NONE ){
		R fx, fy;
		return pixelDensity( c, x, n, fx, fy );
	}
	if( c.lens == LENS_THIN ){
		const R thin = lensDensity( c, o, x, n );
		return c.distort != R( 0 ) ? thin * bentShare( c, o, x - o ) : thin;
	}
	const V v = x - o, q = x - v * ( dot( x - c.eye, c.W ) / dot( v, c.W ) ), e = q - c.eye;
	if( !( dot( e, e ) < c.radius * c.radius ) ) return R( 0 );
	return c.dens * lensDensity( c, q, x, n );
}

// the cone of directions from y that hold a target: 1 - cos of its half angle (2: inside it)
template<class V, class R>
MRT_LP R coneSize( const Target<V, R>& t, const V& y ){
	const V a = t.c - y;
	const R s2 = t.r * t.r / dot( a, a );
	// not 1 - cos: a small far object's would be lost in a float
	return s2 < R( 1 ) ? s2 / ( R( 1 ) + root( R( 1 ) - s2 ) ) : R( 2 );
}

// a direction from y at target t, uniform over its cone
template<class V, class R>
MRT_LP V aim( const Target<V, R>& t, const V& y, R a, R sinPhi, R cosPhi ){
	V w = t.c - y;
	const R l = root( dot( w, w ) );
	if( l > R( 0 ) ) w = w * ( R( 1 ) / l );
	else{ w.x = R( 0 );  w.y = R( 0 );  w.z = R( 1 ); }
	const R m = a * coneSize( t, y ), st = root( m * ( R( 2 ) - m ) );
	V e;
	e.x = e.y = e.z = R( 0 );
	if( (R)fabs( w.x ) < R( 0.9 ) ) e.x = R( 1 ); else e.y = R( 1 );
	e = cross( e, w );
	e = e * ( R( 1 ) / root( dot( e, e ) ) );
	const V f = cross( w, e );
	return e * ( st * cosPhi ) + f * ( st * sinPhi ) + w * ( R( 1 ) - m );
}

// the density of unit direction w from y: one of the k targets picked by its p, then aim()
//  mrt-206: the last `balls` of them are what the camera sees (lamp_reach.cc). From inside one there is nothing to aim at: it
//  counts for nothing here, `in` gets its p, and a path that has drawn it leaves as if it were not aimed (aimedPdf, ballHolds)
template<class V, class R>
MRT_LP R aimPdf( const Target<V, R>* t, int k, const V& y, const V& w, int balls = 0, R* in = nullptr ){
	R f = R( 0 );
	for( int i = 0; i < k; i++ ){
		const R m = coneSize( t[i], y );
		if( !( m < R( 2 ) ) && i >= k - balls ){ *in = *in + t[i].p;  continue; }
		if( m < R( 2 ) ){
			// w against the axis by the distance between them: 1 - cos, without the loss
			V a = t[i].c - y;
			a = a * ( R( 1 ) / root( dot( a, a ) ) ) - w;
			if( !( R( 0.5 ) * dot( a, a ) <= m ) ) continue;
		}
		f = f + t[i].p / m;
	}
	return f / R( 6.283185307179586 );
}

template<class V, class R>
MRT_LP bool ballHolds( const Target<V, R>& t, const V& y ){ return !( coneSize( t, y ) < R( 2 ) ); }
// mrt-206: the same where the share g of the paths is aimed and the rest leave by `base`, their density of w
template<class V, class R>
MRT_LP R aimedPdf( const Target<V, R>* t, int k, int balls, R g, const V& y, const V& w, R base ){
	R in = R( 0 );
	const R f = g > R( 0 ) ? aimPdf( t, k, y, w, balls, &in ) : R( 0 );
	return g * f + ( R( 1 ) - g * ( R( 1 ) - in ) ) * base;
}

// mrt-203, a spot's lamp path leaves evenly over its cone (in the place of the cosine's share in startPdf): c: the
//  cosine of its direction against the spot's axis, cosA: of the cone's outer edge
template<class R>
MRT_LP R beamSize( R cosA ){ return R( 1 ) - cosA > R( 1e-7 ) ? R( 1 ) - cosA : R( 1e-7 ); }
template<class R>
MRT_LP R beamPdf( R c, R cosA ){ return c >= cosA ? R( 0.15915494309189535 ) / beamSize( cosA ) : R( 0 ); }
template<class V, class R>
MRT_LP V beamDir( const V& w, R cosA, R a, R sinPhi, R cosPhi ){
	const R m = a * beamSize( cosA ), st = root( m * ( R( 2 ) - m ) );
	V e;
	e.x = e.y = e.z = R( 0 );
	if( (R)fabs( w.x ) < R( 0.9 ) ) e.x = R( 1 ); else e.y = R( 1 );
	e = cross( e, w );
	e = e * ( R( 1 ) / root( dot( e, e ) ) );
	const V f = cross( w, e );
	return e * ( st * cosPhi ) + f * ( st * sinPhi ) + w * ( R( 1 ) - m );
}

// mrt-203, a light without a size: a sun (parallel light) or a point. No bounce ever meets one, so of the three makers
//  two are left, the light sample and the lamp path, and the weights' 1 (the bounce) is 0: `one` in share(). The rest
//  keeps its form, with chances in the place of densities over the lamp: pA: the light's own chance among the starts;
//  cosL: 1; pl: the light sample is sure of its light, which in the measures of ratio() is 1 for a sun (pw: acrossPdf, per
//  area across, below) and distance^2 for a point (pw: per steradian). Both factors of pi and of cos then cancel as
//  they do for a lamp (Veach 1997, 10.3.5: a delta distribution cancels in the ratio of two makers that both hold it).
//  A point's paths leave over its cone, or evenly all round (cosA -1)
template<class R>
MRT_LP R pointPdf( R c, R cosA ){ return cosA > R( -1 ) ? beamPdf( c, cosA ) : R( 0.07957747154594767 ); }

// mrt-203, a scattering in fog or a volume as x1, joined to the camera: `seen` of ratio(). Against a matt x1 the
//  camera's way on is by the phase function f, not cos / pi, and the density of the medium there, which both
//  sides' arrivals have, cancels: so it is Pc (pixelDensity with the ray itself for n) times pi f. through: what the
//  fog lets by from the camera to x1, which only the camera's side has: any function that both sides read
//  alike is right, so a volume's, which is only estimated, is left out
template<class R>
MRT_LP R fogSeen( R Pc, R f, R through ){ return Pc * R( 3.141592653589793 ) * f * through; }
// ... as the last before the lamp: sampledRatio() with cosI 1 and this for dens: pl over f. (There, as at a surface in the
//  fog, dens is also times what the fog lets by to the lamp: a bounce and a lamp path have to get through it, a light
//  sample does not)
template<class R>
MRT_LP R fogDens( R f, R through ){ return R( 3.141592653589793 ) * f * through; }

// mrt-202, a path from the environment map. It comes along a line: its direction by the map, then a point on
//  a disc across that direction, about the whole scene's bounding sphere (Pharr, Jakob and Humphreys,
//  "Physically Based Rendering", 3rd ed., 16.1.2: "the origin is found by uniformly sampling a point on a disk"
//  of the scene's radius) or, share g, about a target's (a disc of its own size: as aim() for a lamp that is
//  far away). The density of the line through p along unit w, per unit area across it
template<class V, class R>
MRT_LP R acrossPdf( const Target<V, R>* t, int k, R g, const V& sceneC, R sceneR, const V& p, const V& w ){
	R f = R( 0 );
	if( g > R( 0 ) ) for( int i = 0; i < k; i++ ){
		const V a = cross( t[i].c - p, w );
		if( dot( a, a ) <= t[i].r * t[i].r ) f = f + t[i].p / ( t[i].r * t[i].r );
	}
	return ( g * f + ( R( 1 ) - g ) / ( sceneR * sceneR ) ) * R( 0.3183098861837907 );
}
// ... and a point of it: on the disc of radius r about c, set back along w (the way the light goes) until it
//  is outside the scene's sphere
template<class V, class R>
MRT_LP V acrossFrom( const V& c, R r, const V& sceneC, R sceneR, const V& w, R a, R sinPhi, R cosPhi ){
	V e;
	e.x = e.y = e.z = R( 0 );
	if( (R)fabs( w.x ) < R( 0.9 ) ) e.x = R( 1 ); else e.y = R( 1 );
	e = cross( e, w );
	e = e * ( R( 1 ) / root( dot( e, e ) ) );
	const V f = cross( w, e );
	const R s = r * root( a );
	return c + e * ( s * cosPhi ) + f * ( s * sinPhi ) - w * ( dot( c - sceneC, w ) + sceneR * R( 1.001 ) );
}
// mrt-203, the learned places (lamp_learn.h): balls that lamp paths are sent to, as targets, as many as there are, in a tree:
//  a node is followed by its first child, that one's `skip` is the second, and a leaf's skip is the node after it. A leaf's ball is
//  a target, p its chance; any other's holds all that is under it, p: their chances' sum. Balls may overlap: their densities add up
template<class V, class R> struct Aim { V c;  R r;  R p;  int skip; };
// the leaf that u in [0, 1) takes
template<class V, class R>
MRT_LP int pickAim( const Aim<V, R>* t, R u ){
	int i = 0;
	u = u * t[0].p;
	while( t[i].skip != i + 1 ){
		const int one = i + 1;
		if( u < t[one].p ) i = one;
		else{ u = u - t[one].p;  i = t[one].skip; }
	}
	return i;
}
// the sum of p / r^2 over the leaves from node `from` to before node `end` that the line through p along unit w meets
template<class V, class R>
MRT_LP R acrossAims( const Aim<V, R>* t, int from, int end, const V& p, const V& w ){
	R f = R( 0 );
	for( int i = from; i < end; ){
		const V a = cross( t[i].c - p, w );
		const R r2 = t[i].r * t[i].r;
		if( !( dot( a, a ) <= r2 ) ){ i = t[i].skip;  continue; }
		if( t[i].skip == i + 1 ) f = f + t[i].p / r2;
		i++;
	}
	return f;
}
// ... and from a point y: the sum of p over the size of the cone of directions from y that holds the ball, over the leaves that y looks at along
//  unit w; over 2 pi: the density of w. in: gets the p of those that hold y, where there is nothing to aim at (as aimPdf's `in`)
template<class V, class R>
MRT_LP R towardAims( const Aim<V, R>* t, int end, const V& y, const V& w, R& in ){
	R f = R( 0 );
	for( int i = 0; i < end; ){
		V a = t[i].c - y;
		const R d2 = dot( a, a ), r2 = t[i].r * t[i].r;
		const bool leaf = t[i].skip == i + 1;
		if( !( r2 < d2 ) ){ if( leaf ) in = in + t[i].p; }
		else{
			// (quickly: does the line pass the ball? With room for rounding, and only what it passes is asked below, so nothing changes but the time)
			const R on = dot( a, w );
			if( !( on > R( 0 ) ) || d2 - on * on > r2 + R( 1e-4 ) * d2 ){ i = t[i].skip;  continue; }
			if( leaf ){
				const R s2 = r2 / d2, m = s2 / ( R( 1 ) + root( R( 1 ) - s2 ) );		// (coneSize)
				a = a * ( R( 1 ) / root( d2 ) ) - w;
				if( R( 0.5 ) * dot( a, a ) <= m ) f = f + t[i].p / m;
			}
		}
		i++;
	}
	return f;
}
// Its weight is ratio() with these in the place of a lamp's: pA: the map's density of the direction (per
//  steradian, times its share of the paths), pw: acrossPdf, cosL: 1. From the lamp a path reaches its first
//  surface x with density pA pw |cos x|, from the camera it leaves x towards the map with |cos x| / pi, so
//  again one pi is left (3rd ed., 16.3: "infinite area lights" have densities per steradian and per area
//  across, in the place of per area and per steradian). sampledRatio's pl is the map's density too

// mrt-180, `lamp_paths_everywhere`: a lamp path leaves y towards everything: by the cosine, or
//  (share g, where there are targets: glass and, mrt-193, sharp mirror shares) at a target as above. pAim: aimPdf's
//  (mrt-206: the density is aimedPdf's, with cosL / pi in the place of `base`)
// mrt-180, the third maker of a path whose last surface x before the lamp is no mirror and not
//  the first the camera sees: the light sample at x. Light samples expected over bounces
//  expected: pl, their density of the direction to the lamp, over the bounce's, cos / pi x dens
//  (dens: glossySeen's factor with Pc = 1; matt: 1). The mirror's pick is left out, as in ratio().
//  The weights: bounce 1 / (1 + s + r), light sample s / (1 + s + r), lamp path r / (1 + s + r)
template<class R>
MRT_LP R sampledRatio( R pl, R cosI, R dens ){
	return cosI > R( 0 ) && dens > R( 0 ) ? pl * R( 3.141592653589793 ) / ( cosI * dens ) : R( 0 );
}

// mrt-180: `lamp_paths_everywhere`: lamp paths a camera sample of every pixel (docs: topics/verdigray-light-path-bounds)
static const int EACH = 8;
// mrt-203: and from the suns, where no other light without a size is: with the aim at glass, mirrors, bright highlights and all else that is small
//  (Scene::buildLampPaths) they are dense where they are of use
static const int SUN_EACH = 2;
// mrt-180: what ratio() leaves out where normals are smooth. A lamp path is weighed by the shading
//  normal but moves by the true face (Veach 1997, 5.3.2), and so carries, at each surface, this:
//  tilt( |i.n|, |i.g| ), i the light coming in, n the shading normal, g the face's; off a sharp
//  mirror or glass also tilt( |o.g|, |o.n| ), o the light going out; through glass also eta^2.
//  Their product F, over all surfaces from the lamp to the first the camera sees, has no limit.
//  The lamp paths truly expected are ratio() / F, so every maker puts seen x F in the place of
//  seen; the camera's paths go the other way: their way out is i. With that no hit brings more
//  than the bounce would alone (topics: verdigray-light-path-bounds). 0: a lamp path stops there
template<class R>
MRT_LP R tilt( R over, R under, R least ){
	return over > least && under > least ? over / under : R( 0 );
}
// mrt-193: a way off or through glass whose normal is blended (or bumped) over its true face, by
//  the face (Veach 1997, 5.3.4.1, fig. 5.8): inG, outG the light's direction before and after against
//  the face. A reflection stays on the side it came from, a refraction crosses; any other is worth
//  nothing (with the delta lobes, f is the other lobe's there, which is 0), and its path ends. Else
//  a reflection inside, about a blended normal, comes out through the face (the wine glass's lip,
//  topics: verdigray-light-method). Which side the ray is on (eta, Beer) goes by the face as well;
//  Snell and Fresnel by the blended normal turned to face the ray. The same read either way, so
//  every way of finding light has the same paths, light coming in between the two normals too (Veach's black patches)
template<class R>
MRT_LP bool glassWay( bool reflected, R inG, R outG ){
	return reflected ? inG * outG < R( 0 ) : inG * outG > R( 0 );
}

// thin-walled sheets between two vertices, at most: Scene::shadowThrough calls more a pile, and dark
enum { PANES = 31 };

// lamp paths expected over camera paths expected (see the top). pA: y's density per unit
//  area of lamp; pw: aimPdf; cosL: at the lamp; seen: pixelDensity at x1. (Where x1 is partly a
//  mirror its matt pick is left out: any weight both sides compute alike is right, and the pick
//  differs between them by the texture's filter.)
template<class R>
MRT_LP R ratio( R pixels, R pA, R pw, R cosL, R seen ){
	if( !( seen > R( 0 ) && cosL > R( 0 ) ) ) return R( 0 );
	return pixels * pA * pw * R( 3.141592653589793 ) / ( cosL * seen );
}
// A maker's share of a path that others make too: what it has of it over what all have, r / ( one + r ). A lamp path's: one is 1 for the
//  bounce, and s with it, sampledRatio(), where light samples are taken; of two makers with the densities a and b: share( a, b ).
//  Always made first: through hundreds of surfaces F, and with it
//  1 / r, may leave a float's range, and x * r / ( one + r ) is then infinite, a white dot (mrt-179)
template<class R>
MRT_LP R share( R r, R one ){
	return r >= R( 1e30 ) ? R( 1 ) : r / ( one + r );		// (an r that is no number stays none)
}
// a light sample's share, s / ( one + s + r ), s: sampledRatio() (none: 0, as where one and r are 0 too)
template<class R>
MRT_LP R sampleShare( R s, R rest ){ return s > R( 0 ) ? s / ( rest + s ) : R( 0 ); }
// ... and the shares of the other two where all three make it (the lamp path's: share( r, 1 + s )): the bounce's, and the light sample's (over: how
//  much more often than s the light samples of another kind make it, the fog's equi-angular draw)
template<class R>
MRT_LP R bounceShare( R s, R r ){ return R( 1 ) / ( R( 1 ) + s + r ); }
template<class R>
MRT_LP R lightShare( R s, R r, R over = R( 0 ) ){ return s / ( R( 1 ) + s * ( R( 1 ) + over ) + r ); }

// mrt-169, a glossy x1 (the Phong highlight's GGX lobe over a coupled diffuse, path.cc ggxSpec):
//  the camera's bounce there is not cos / pi but (1 - pS) cos / pi + pS D(wi), so its density
//  of the path, in the place of seen above, is Pc times that over cos / pi. Both sides of a tracer
//  call this with the same arguments: pS from the material's own colour, not
//  its texture, so that it is one function of the path on both sides. dGgx: the lobe's pdf of
//  wi (visible normals, Heitz 2018), cosI: wi against the shading normal
template<class R>
MRT_LP R glossySeen( R Pc, R pS, R cosI, R dGgx ){
	if( !( cosI > R( 0 ) ) ) return R( 0 );
	return Pc * ( ( R( 1 ) - pS ) + pS * R( 3.141592653589793 ) * dGgx / cosI );
}

// mrt-173, a waxy x1 whose light walked through it from x2 (sss_walk.h): the walk takes the place
//  of x1's bounce, and x2 is matt. The walk goes in with cos / pi, scatters evenly and comes out
//  through a white matt boundary, so its density from x1 to x2 is the one from x2 to x1 (of one
//  colour channel; for three nearly, and any number both tracers compute alike will do): it
//  cancels in ratio(). What stays, in the place of seen: Pc times the camera's pick of the walk
//  (past the mirror's, which both have), and, where normals are smooth, the camera's cosine
//  going in at x1 (cosS, about the shading normal) over the lamp path's coming out (cosG, the face's)
template<class R>
MRT_LP R walkSeen( R Pc, R pick, R cosS, R cosG ){
	return cosS > R( 0 ) && cosG > R( 0 ) ? Pc * pick * cosS / cosG : R( 0 );
}

}	// namespace lamp
}	// namespace mrt

#endif
