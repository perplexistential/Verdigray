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
	R least;		// traced, with TURN_GLARE: past this cosine to the axis the light stays the camera's
};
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
// the same for a camera with a lens: rays from a, the first one along unit w (mray.cc `aimed`)
template<class V, class R>
MRT_LP void lensRays( const LensCam<V, R>& c, R fx, R fy, const V& a, const V& w, V& dx, V& dy ){
	pixelRays( c, fx, fy, dx, dy );
	if( c.lens == LENS_NONE ) return;
	if( c.lens == LENS_THIN ){
		const R s = -c.focus / c.wr;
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

// the camera's side of the weight: `seen` of ratio() for the camera ray from o that hit x.
//  0: no lamp path can make it (past a traced lens's disc), so it stays the camera's
template<class V, class R>
MRT_LP R seenFrom( const LensCam<V, R>& c, const V& o, const V& x, const V& n ){
	if( c.lens == LENS_NONE ){
		R fx, fy;
		return pixelDensity( c, x, n, fx, fy );
	}
	if( c.lens == LENS_THIN ) return lensDensity( c, o, x, n );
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
template<class V, class R>
MRT_LP R aimPdf( const Target<V, R>* t, int k, const V& y, const V& w ){
	R f = R( 0 );
	for( int i = 0; i < k; i++ ){
		const R m = coneSize( t[i], y );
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

// mrt-180, `lamp_paths_everywhere`: a lamp path leaves y towards everything: by the cosine, or
//  (share g, where there are targets: glass and, mrt-193, sharp mirror shares) at a target as above. pAim: aimPdf's
template<class R>
MRT_LP R startPdf( R g, R pAim, R cosL ){
	return g * pAim + ( R( 1 ) - g ) * cosL * R( 0.3183098861837907 );
}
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
// mrt-180: a way through or off smooth glass that its true face allows: the light coming in (cosines
//  inN, inG against the shading normal and the face's) and going out each on one side of both normals.
//  Else a reflection inside comes out through the face, unbent and grazing: F grows a thousandfold there,
//  so neither side finds such a path often and each find is a dot; glass has none. Past the first
//  surface that is no glass both tracers end a path there. The same read either way
template<class R>
MRT_LP bool faceAllows( R inN, R inG, R outN, R outG ){
	return inN * inG > R( 0 ) && outN * outG > R( 0 );
}
// mrt-193: a way off or through glass whose normal is blended (or bumped) over its true face, by
//  the face (Veach 1997, 5.3.4.1, fig. 5.8): inG, outG the light's direction before and after against
//  the face. A reflection stays on the side it came from, a refraction crosses; any other is worth
//  nothing (with the delta lobes, f is the other lobe's there, which is 0), and its path ends. Else
//  a reflection inside, about a blended normal, comes out through the face (the wine glass's lip,
//  topics: verdigray-light-method). Which side the ray is on (eta, Beer) goes by the face as well;
//  Snell and Fresnel by the blended normal turned to face the ray. The same read either way, so
//  every way of finding light has the same paths. Past faceAllows at glass: it also dropped light
//  coming in between the two normals, where this keeps it (Veach's black patches)
template<class R>
MRT_LP bool glassWay( bool reflected, R inG, R outG ){
	return reflected ? inG * outG < R( 0 ) : inG * outG > R( 0 );
}

// lamp paths expected over camera paths expected (see the top). pA: y's density per unit
//  area of lamp; pw: aimPdf; cosL: at the lamp; seen: pixelDensity at x1. (Where x1 is partly a
//  mirror its matt pick is left out: any weight both sides compute alike is right, and the pick
//  differs between them by the texture's filter.)
template<class R>
MRT_LP R ratio( R pixels, R pA, R pw, R cosL, R seen ){
	if( !( seen > R( 0 ) && cosL > R( 0 ) ) ) return R( 0 );
	return pixels * pA * pw * R( 3.141592653589793 ) / ( cosL * seen );
}
// a lamp path's share, r / ( one + r ). Always made first: through hundreds of surfaces F, and with it
//  1 / r, may leave a float's range, and x * r / ( one + r ) is then infinite, a white dot (mrt-179)
template<class R>
MRT_LP R share( R r, R one ){
	return r >= R( 1e30 ) ? R( 1 ) : r / ( one + r );		// (an r that is no number stays none)
}

// mrt-169, a glossy x1 (the Phong highlight's GGX lobe over a coupled diffuse, path.cc ggxSpec):
//  the camera's bounce there is not cos / pi but (1 - pS) cos / pi + pS D(wi), so its density
//  of the path, in the place of seen above, is Pc times that over cos / pi. Both sides of a tracer
//  call this with the same arguments: pS from specPick() below on the material's own colour, not
//  its texture, so that it is one function of the path on both sides. dGgx: the lobe's pdf of
//  wi (visible normals, Heitz 2018), cosI: wi against the shading normal
template<class R>
MRT_LP R glossySeen( R Pc, R pS, R cosI, R dGgx ){
	if( !( cosI > R( 0 ) ) ) return R( 0 );
	return Pc * ( ( R( 1 ) - pS ) + pS * R( 3.141592653589793 ) * dGgx / cosI );
}
// path.cc's pick of the GGX lobe: its albedo toward wo (wS) against the diffuse's (wD)
template<class R>
MRT_LP R specPick( R wS, R wD ){
	if( !( wD > R( 0 ) ) ) return R( 1 );
	const R p = wS / ( wS + wD );
	return p < R( 0.15 ) ? R( 0.15 ) : p > R( 0.85 ) ? R( 0.85 ) : p;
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
