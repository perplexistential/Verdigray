// *****************************************************************************
//    file: gpu/shared/surface.h
// purpose: ONE description of how a surface scatters light, for the camera's paths and for
//          the paths that start at the lamps (mrt-207, topics/verdigray-one-surface-answer).
//
// Plain code for both tracers: R is double on the CPU (path.cc, lamp_paths.cc), float on the
// card. What the materials say to it is in surface_look.h (CPU) and bsdf.h (card).
//
// A Surface is built at a point for one side that looks at it (`wo`) and answers:
//   f( wi, colours )     the light that leaves toward wo when lit from wi, times cos( wi ). wo is ALWAYS the
//                        camera's side: skin's fuzz and the layers' sheen are not the same with the
//                        two exchanged (KHR_materials_sheen's scaling reads the eye's side alone)
//   pdf( wi )            the density of the camera's bounce toward wi, per steradian
//   dens( wi )           what the weights that lamp paths and the camera's paths share take for it (lamp.h
//                        ratio): over cos / pi, without the mirror share's pick, the lobes' picks
//                        from the material's plain colour (weighIn), which both sides know
//   sample( u, v, c )    the camera's bounce
//   onward( draw, .. )   a lamp path's next step: built with wo toward the LIGHT. A way on, and either its
//                        whole factor or the density it was drawn with; the caller asks f of the Surface
//                        built from the way on. (It takes a source of random numbers, not three of them:
//                        what it needs depends on where the light comes from)
// Picks and densities never read a colour of one wavelength: the numbers they need come in as means
// (Means), over whatever the caller's paths have in common. The colours themselves are lists of
// 3 numbers (RGB; a wavelength's lane brings its own list, grey), given with each question, so that one Surface serves many.
//
// Relief is in here (Side): `bare` is the normal before a bump or a normal map bent it, n after. Light from below
// the bare normal or the true face is none, and f has the soft terminator (Chiang, Li and Burley, "Taming the
// Shadow Terminator", 2019), a function of the way to the light and the two normals. It is no density.
//
// Not in here: the factor of Veach 1997, 5.3.2 for a normal that is not the face's (lamp::tilt); Russian roulette; a sharp mirror share (pMirror comes in, for the densities; a rough one:
// RoughMirror, below);
// hair, `shading phong`'s highlight, dyes and the walk through a body, which are their
// callers'. A dye reads body() and Sampled::scale.
// *****************************************************************************

#ifndef MRT_GPU_SURFACE_H
#define MRT_GPU_SURFACE_H

#include "layered_walk.h"
#include "lamp.h"
#include "fresnel.h"

namespace mrt {
namespace surf {

using lw::V3;
using lw::v3;
using lw::dotv;
using lw::maxr;
using lw::sqr;
using lw::pi;

template< class R > MRT_LW R minr( R a, R b ){ return b < a ? b : a; }
template< class R > MRT_LW R within( R x, R lo, R hi ){ return minr( hi, maxr( lo, x ) ); }
template< class R > MRT_LW V3<R> over( V3<R> a, R s ){ return v3( a.x / s, a.y / s, a.z / s ); }
template< class R > MRT_LW R lengthOf( V3<R> a ){ return sqrt( dotv( a, a ) ); }
template< class R > MRT_LW V3<R> unit( V3<R> a ){ return over( a, lengthOf( a ) ); }
template< class R > MRT_LW V3<R> crossv( V3<R> a, V3<R> b ){ return v3( a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x ); }
// any two unit vectors that make a frame with the unit vector w (path.cc frameAround)
template< class R > MRT_LW void frame( V3<R> w, V3<R>& a, V3<R>& b ){
	a = unit( crossv( w.x < R( 0.9 ) && w.x > R( -0.9 ) ? v3( R( 1 ), R( 0 ), R( 0 ) ) : v3( R( 0 ), R( 1 ), R( 0 ) ), w ) );
	b = crossv( w, a );
}

//////////// GGX as microfacet.h has it (layered_walk.h's D, Lambda, G1, G2 are the same) ////////////
template< class R > MRT_LW R schlick5( R c ){ return pow( maxr( R( 0 ), R( 1 ) - c ), R( 5 ) ); }
template< class R > MRT_LW R schlick( R f0, R c ){ return f0 + ( R( 1 ) - f0 ) * schlick5( c ); }
// Heitz 2018, listing 1
template< class R > MRT_LW V3<R> sampleVNDF( V3<R> wo, R ax, R ay, R u1, R u2 ){
	const V3<R> vh = unit( v3( ax * wo.x, ay * wo.y, wo.z ) );
	const R lensq = sqr( vh.x ) + sqr( vh.y );
	const V3<R> t1 = lensq > R( 0 ) ? over( v3( -vh.y, vh.x, R( 0 ) ), R( sqrt( lensq ) ) ) : v3( R( 1 ), R( 0 ), R( 0 ) );
	const V3<R> t2 = crossv( vh, t1 );
	const R r = sqrt( u1 ), phi = R( 2 ) * pi<R>() * u2;
	const R p1 = r * cos( phi ), s = R( 0.5 ) * ( R( 1 ) + vh.z );
	R p2 = r * sin( phi );
	p2 = ( R( 1 ) - s ) * sqrt( maxr( R( 0 ), R( 1 ) - p1 * p1 ) ) + s * p2;
	const V3<R> nh = t1 * p1 + t2 * p2 + vh * sqrt( maxr( R( 0 ), R( 1 ) - p1 * p1 - p2 * p2 ) );
	return unit( v3( ax * nh.x, ay * nh.y, maxr( R( 1e-9 ), nh.z ) ) );
}
// the density of wi, wo mirrored about a visible normal
template< class R > MRT_LW R pdfVNDF( V3<R> wo, V3<R> wi, R ax, R ay ){
	V3<R> wm = wo + wi;
	const R len = lengthOf( wm );
	if( len <= R( 1e-12 ) || wi.z <= R( 0 ) ) return R( 0 );
	wm = over( wm, len );
	return lw::ggxG1( wo, ax, ay ) * lw::ggxD( wm, ax, ay ) / ( R( 4 ) * wo.z );
}
// f cos without its Fresnel, and the cosine that takes
template< class R > MRT_LW R evalNoF( V3<R> wo, V3<R> wi, R ax, R ay, R& cosH ){
	cosH = R( 0 );
	if( wi.z <= R( 0 ) || wo.z <= R( 0 ) ) return R( 0 );
	V3<R> wm = wo + wi;
	const R len = lengthOf( wm );
	if( len <= R( 1e-12 ) ) return R( 0 );
	wm = over( wm, len );
	cosH = dotv( wo, wm );
	return lw::ggxD( wm, ax, ay ) * lw::ggxG2( wo, wi, ax, ay ) / ( R( 4 ) * wo.z );
}
template< class R > MRT_LW R evalGrey( R f0, V3<R> wo, V3<R> wi, R ax, R ay ){
	R cosH;
	const R k = evalNoF( wo, wi, ax, ay, cosH );
	return schlick( f0, cosH ) * k;
}
template< class R > MRT_LW V3<R> mirrored( V3<R> wo, V3<R> wm ){ return wm * ( R( 2 ) * dotv( wo, wm ) ) - wo; }

// a table of an albedo by the cosine, at the middles of its 32 parts: straight lines between (ggx::albedoAt)
enum { E_N = 32, LOBE_ROWS = 16 };
template< class R > MRT_LW R albedoAt( const R* E, R mu ){
	const R x = within( mu, R( 0 ), R( 1 ) ) * R( E_N ) - R( 0.5 );
	int i = (int)floor( x );
	i = i < 0 ? 0 : i > E_N - 2 ? E_N - 2 : i;
	const R t = within( x - R( i ), R( 0 ), R( 1 ) );
	return E[i] * ( R( 1 ) - t ) + E[i + 1] * t;
}

// GLOSS: one GGX lobe of strength `ks` over a matt body, coupled to it (Kelemen and Szirmay-Kalos 2001; microfacet.h).
// LOBES: two of one F0 (or one), their albedo by a table of roughness, and skin's fuzz on top (skin.h). METAL, LAYERS: the
//  bare conductor and the traced stacks (layered_walk.h). MATT: the body alone; a walk's exit too. SHEET: thin cloth (cloth.h),
//  matt on both sides: the TRUE face says which side a direction is on, the normal only how much, |n.w|
enum Kind { MATT, GLOSS, LOBES, METAL, LAYERS, SHEET };
// (sharp glass and mirrors, which a lamp path passes, are not described here)

// what the material says at the point, without its colours: maps already read. One serves every Surface built there
template< class R > struct Look {
	int kind;
	// GLOSS, LOBES
	R ks, alpha;			// strength 0..1; GLOSS's roughness
	const R* E;  R Eavg;	// ... its albedo and the mean of it
	R a1, a2, w1, lobeF0;	// LOBES: the two roughnesses, the first one's share
	const R* T;  const R* Tavg;  int row, step;		// ... the table: row j at T + j row, its mean at Tavg[j step] (LAYERS: their tables so too)
	// LAYERS, and LOBES with fuzz
	R sheen, sheenA;  const R* sheenE;
	// METAL, LAYERS
	R ax, ay;
	int brush;  V3<R> brushV;		// 0: no direction, 1: brushed along brushV, 2: round it
	bool conductor, plastic, seen;	// seen: the body's colour is the one seen through its skin (`seen_color`)
	bool wide;				// GLOSS, LOBES over a dye: class 0 whatever way (narrow()): past a dye a camera's path has other wavelengths than its pass,
							//  so no surface behind this one can collect the lamp paths for it (mrt-202)
	R ior, coat, coatA;
	const R* coatT, * coatM, * plasticT, * plasticM;	// what their skins let through (layered_walk.h Through): the first row, the means; row and step above
	R farShare;				// SHEET: the part of its light that leaves on the far side
};
// mrt-212: under WIDE a lobe is wide: pi f, which is 1 for a white matt surface and 1 / ( 4 alpha^2 ) in a metal's lobe seen straight on (more at a
//  slant): 25 for an alpha of .1. LEAST: a coat's lobe that is narrower is followed at least so often (1 in 4 or its Fresnel's 1 in 25: a find in it counts
//  4 times, not 25, and the body under it has an eighth more grain). Both move noise and time, no light. CHOICES
// 6 and not 25: a rough metal's finds of light that came by another surface are gathered there and not at the metal (copper ball, 16 samples: a fifth of
//  the dots left, the same time). One number for the camera, the light samples and the lamp paths, or light is counted twice or lost
template< class R > MRT_LW R WIDE( void ){ return R( 6 ); }
template< class R > MRT_LW bool looksPast( R alpha );
template< class R > MRT_LW R LEAST( void ){ return R( 0.25 ); }

//////////// which surface of a path collects its lamp paths (mrt-212, topics/verdigray-one-collector-method) ////////////
// A path eye, x1, .. xm, lamp (sharp glass and mirrors not counted) is made by the camera's bounces, by a light sample at xm and by ONE
// kind of lamp path: the one that is joined to the camera at x1, or merged with a camera path at a later xi (merge.h). A find by it is
// worth at most about pi f there, so it is made at the surface that is widest FOR THIS PATH: by its class, 0 where pi f is under
// WIDE, and one more for each 4 times above that; the first surface of the lowest class. Is that xm, and the lamp shines straight
// onto it, then light samples are the good maker and there is no lamp path, as at x1 since mrt-160.
// Every maker asks the same of the same path, or light is counted twice or lost: Surface::narrow() reads no colour, no random number
// and not the lobe that was picked, and is the same with the two directions exchanged. A rough mirror share and rough glass (narrow() of
// their own, below) collect at x1 alone: they are asked there, wo toward the camera on every side, and are no part of `past` or of a later
// look. Not asked, class 0 at x1 and nothing past it: where a walk through wax or skin comes out (matt).
// The fog and the volumes: where a path scatters in one and every surface from the eye to there has pi f over FOGGY for it, the first such
// point collects, whatever the classes: lamp paths are merged along the camera's whole ray (merge_grid.h raySeen), and there a find is worth
// little. fogTakes() asks it, under the same rules as narrow(); a rough mirror share or rough glass past x1 changes nothing here either, and a
// walk through wax or skin ends it, as a matt surface does. No surface is so: the old rule, and the fog is not asked
// A look is made only while every surface asked so far was narrow, so many lamp paths never share one wide bounce of the camera
// (Grittmann, Georgiev and Slusallek 2021, 2.4). The camera going on past narrow lobes to look for photons: pbrt-v4's SPPMIntegrator
// FOGGY: a matt surface has pi f = 1 at most, and stays the collector: its lamp paths reach the eye well, and looks after a matt bounce
//  would share few lamp paths among many camera paths. A CHOICE between that and the finds joined at x1, worth up to pi f. It moves noise and time, no light
template< class R > MRT_LW R FOGGY( void ){ return R( 2 ); }
enum { NOWHERE = 31 };		// over every class: no surface so far
template< class R > MRT_LW int narrowness( R v ){
	if( !( v > WIDE<R>() ) ) return 0;
	const R c = floor( log( v / WIDE<R>() ) / log( R( 4 ) ) );
	return c < R( NOWHERE - 2 ) ? 1 + (int)c : NOWHERE - 1;
}

template< class R, int N > struct Cols { R c[N]; };
// one path's or lane's colours. film: over a METAL or on the LAYERS, as it is at the point for both kinds of path, or null: has `V3<R> rgb( R cosH ) const`
//  (The film's and the stacks' colours are three numbers still: layered_walk.h)
template< class R, int N, class Film > struct Colours {
	// the body's and the highlight's (strength and all), times what the mirror share leaves; a metal's; the fuzz's; the mirror
	//  share's own (its caller's). A lane's are each made from raw colours at its wavelength: kd = albedo( 1 - mirror ), never
	//  a product turned into a spectrum
	Cols<R, N> kd, ks, f0, fuzz, mirror;
	const Film* film;
};
// what the picks and the fuzz's albedo read of them: the means of kd and ks, and the largest of the fuzz's RGB, never a lane's
template< class R > struct Means { R kd, ks, fuzz; };

template< class R > struct Side {
	V3<R> p, wo, n;			// n: the shading normal, on wo's side
	V3<R> bare, face;		// before relief; the flat face's. Both on wo's side
	bool relief;			// n is not bare
	bool solid;				// nothing comes from behind `face`
	bool light;				// wo is toward the light (onward)
};

// see the top: what relief leaves of the light from wi
template< class R > MRT_LW R terminator( V3<R> bare, V3<R> n, R cosBend, V3<R> wi ){
	const R cg = dotv( bare, wi ), cs = dotv( n, wi );
	if( cg <= R( 0 ) || cs <= R( 0 ) ) return R( 0 );
	const R g = minr( R( 1 ), cg / ( cs * cosBend ) );
	return g * ( R( 1 ) + g - g * g );		// -g^3 + g^2 + g
}
template< class R > MRT_LW R cosBend( V3<R> bare, V3<R> n ){ return maxr( R( 1e-6 ), dotv( bare, n ) ); }

template< class R, int N, class Film > struct Surface {
	typedef Cols<R, N> C;
	typedef Colours<R, N, Film> CC;

	const Look<R>* m;		// (the caller's: it outlives this)
	Side<R> s;
	R bend;					// cosBend
	V3<R> tX, tY, woL;		// the lobes' frame, wo in it
	R pMirror;
	R Eo, cpl;				// what the lobes reflect toward wo, ks E( wo ); 1 / ( 1 - ks Eavg )
	R keep;					// what the fuzz leaves for what is under it, 1 - its albedo
	R fuzzTop;				// the largest of the fuzz's colour, for its albedo: Means's, one for all lanes
	R muE, wS, wD;			// E( wo ); the light in the lobes and in the body, for the picks
	R bodyMean;
	R pS, pSh;				// the pick of lobes and fuzz against the body; the fuzz's within it
	R pOwn, pOwnAll;		// weighIn: of a lobe's own direction, and pS, by the plain colour
	R plainBody;			// weighIn: the body's reflectance by it, for passes()
	int j1, j2;  R t1, t2;	// the places in the table
	union { lw::Coated<R, Film> stack; };
	MRT_LW Surface(){}

	MRT_LW bool lobed( void ) const { return m->kind == GLOSS || m->kind == LOBES; }
	MRT_LW V3<R> toLocal( V3<R> v ) const { return v3( dotv( v, tX ), dotv( v, tY ), dotv( v, s.n ) ); }
	MRT_LW V3<R> toWorld( V3<R> v ) const { return tX * v.x + tY * v.y + s.n * v.z; }

	//////////// the lobes ////////////
	MRT_LW static void place( R alpha, int& j, R& t ){
		const R x = sqrt( within( alpha, R( 0 ), R( 1 ) ) ) * R( LOBE_ROWS - 1 );
		j = (int)x;
		j = j < 0 ? 0 : j > LOBE_ROWS - 2 ? LOBE_ROWS - 2 : j;
		t = within( x - R( j ), R( 0 ), R( 1 ) );
	}
	MRT_LW R albedo( R mu ) const {
		if( m->kind == GLOSS ) return albedoAt( m->E, mu );
		const R* r = m->T + j1 * m->row;
		const R e1 = albedoAt( r, mu ) * ( R( 1 ) - t1 ) + albedoAt( r + m->row, mu ) * t1;
		if( m->w1 >= R( 1 ) ) return e1;
		r = m->T + j2 * m->row;
		return m->w1 * e1 + ( R( 1 ) - m->w1 ) * ( albedoAt( r, mu ) * ( R( 1 ) - t2 ) + albedoAt( r + m->row, mu ) * t2 );
	}
	MRT_LW R albedoMean( void ) const {
		if( m->kind == GLOSS ) return m->Eavg;
		const R* r = m->Tavg + j1 * m->step;
		const R e1 = r[0] * ( R( 1 ) - t1 ) + r[m->step] * t1;
		if( m->w1 >= R( 1 ) ) return e1;
		r = m->Tavg + j2 * m->step;
		return m->w1 * e1 + ( R( 1 ) - m->w1 ) * ( r[0] * ( R( 1 ) - t2 ) + r[m->step] * t2 );
	}
	MRT_LW R sheenAlbedo( R mu ) const { return m->sheenE ? albedoAt( m->sheenE, mu ) : R( 0 ); }
	// f cos over ks, and the density of the lobes' own directions; wi local
	MRT_LW R lobesF( V3<R> wi ) const {
		if( m->kind == GLOSS ) return evalGrey( R( 0.04 ), woL, wi, m->alpha, m->alpha );
		R f = evalGrey( m->lobeF0, woL, wi, m->a1, m->a1 ) * m->w1;
		if( m->w1 < R( 1 ) ) f = f + evalGrey( m->lobeF0, woL, wi, m->a2, m->a2 ) * ( R( 1 ) - m->w1 );
		return f;
	}
	MRT_LW R lobesPdf( V3<R> wi ) const {
		if( m->kind == GLOSS ) return pdfVNDF( woL, wi, m->alpha, m->alpha );
		R p = m->w1 * pdfVNDF( woL, wi, m->a1, m->a1 );
		if( m->w1 < R( 1 ) ) p += ( R( 1 ) - m->w1 ) * pdfVNDF( woL, wi, m->a2, m->a2 );
		return p;
	}
	MRT_LW V3<R> lobesDraw( R u, R v ) const {
		if( m->kind == GLOSS ) return mirrored( woL, sampleVNDF( woL, m->alpha, m->alpha, u, v ) );
		R a = m->a1;
		if( m->w1 < R( 1 ) ){
			if( u < m->w1 ) u = u / m->w1;
			else{ u = ( u - m->w1 ) / ( R( 1 ) - m->w1 );  a = m->a2; }
		}
		return mirrored( woL, sampleVNDF( woL, a, a, minr( u, sizeof( R ) > 4 ? R( 0.99999999 ) : R( 0.999999 ) ), v ) );
	}
	// the body's share toward a cosine: ( 1 - ks E( wo ) ) ( 1 - ks E( wi ) ) / ( 1 - ks Eavg )
	MRT_LW R coupling( R ci ) const { return ( R( 1 ) - Eo ) * ( R( 1 ) - m->ks * albedo( ci ) ) * cpl; }
	// what gets through the lobes and the fuzz toward wo. (Toward the light the fuzz is none: its ( 1 - Es ) is the camera's side's
	//  alone, in f() there)
	MRT_LW R under( void ) const { return ( R( 1 ) - Eo ) * keep; }
	MRT_LW R fuzzAlbedo( R top ) const {
		return m->kind == LOBES && m->sheen > R( 0 ) && !s.light ? m->sheen * minr( R( 1 ), top ) * sheenAlbedo( woL.z ) : R( 0 ); }

	// the picks by albedo; Es: the fuzz's. (Lobes under the fuzz of LAYERS: the stack's own)
	MRT_LW void picks( const Means<R>& c, R Es, R& lobes, R& body, R& all, R& fuzz ) const {
		const R k = R( 1 ) - Es;
		lobes = k * ( c.ks * muE );
		body = k * ( c.kd * ( R( 1 ) - Eo ) );
		all = !( body > R( 0 ) ) ? R( 1 ) : within( ( lobes + Es ) / ( lobes + Es + body ), R( 0.15 ), R( 0.85 ) );
		fuzz = Es > R( 0 ) ? within( Es / ( Es + lobes ), R( 0.1 ), R( 0.9 ) ) : R( 0 );
	}

	//////////// building it ////////////
	// c: LAYERS keep theirs from here on. mirror: the pick of the mirror share, which comes before all that is here
	MRT_LW void init( const Look<R>& look, const Side<R>& side, R mirror, const Means<R>& mean, const CC& c ){
		m = &look;
		s = side;
		pMirror = mirror;
		bend = s.relief ? cosBend( s.bare, s.n ) : R( 1 );
		Eo = R( 0 );  cpl = keep = R( 1 );
		bodyMean = mean.kd;
		fuzzTop = mean.fuzz;
		muE = wS = R( 0 );  wD = mean.kd;
		pS = pSh = pOwn = pOwnAll = R( 0 );
		if( m->kind == MATT || m->kind == SHEET ) return;
		if( lobed() ){
			frame( s.n, tX, tY );
			setLocal();
			if( m->kind == LOBES ){ place( m->a1, j1, t1 );  place( m->a2, j2, t2 ); }
			muE = albedo( woL.z );
			Eo = m->ks * muE;
			cpl = R( 1 ) / ( R( 1 ) - m->ks * albedoMean() );
			const R Es = fuzzAlbedo( mean.fuzz );
			keep = R( 1 ) - Es;
			picks( mean, Es, wS, wD, pS, pSh );
			return;
		}
		tX = tangent( s.n );
		tY = crossv( s.n, tX );
		setLocal();
		pS = R( 1 );
		if( m->kind == LAYERS ) buildStack( c );
	}
	// ... and the picks that the weights take: from the material's plain colour, which the lamp paths know at every
	//  point. Before dens() of a GLOSS or LOBES, and before passes() of all
	//  (textured: its colour here is not known to all, so passes() takes a white body)
	MRT_LW void weighIn( const Means<R>& plain, bool textured ){
		R a, b, fuzz;
		plainBody = textured ? R( 1 ) : plain.kd;
		if( m->kind == LAYERS && m->sheen > R( 0 ) )
			stack.ownSheen = stack.sheenPick( m->sheen * minr( R( 1 ), plain.fuzz ) * sheenAlbedo( woL.z ), stack.underSheen( plain.kd ) );
		if( !lobed() ) return;
		picks( plain, fuzzAlbedo( plain.fuzz ), a, b, pOwnAll, fuzz );
		pOwn = pOwnAll * ( R( 1 ) - fuzz );
	}
	MRT_LW void setLocal( void ){
		woL = toLocal( s.wo );
		if( woL.z < R( 1e-4 ) ){ woL.z = R( 1e-4 );  woL = unit( woL ); }
	}
	// microfacet.h metalTangent
	MRT_LW V3<R> tangent( V3<R> n ) const {
		V3<R> t = lw::v3s( R( 0 ) );
		if( m->brush == 2 ) t = crossv( n, s.p - m->brushV );
		else if( m->brush == 1 ) t = m->brushV - n * dotv( n, m->brushV );
		if( lengthOf( t ) < ( sizeof( R ) > 4 ? R( 1e-9 ) : R( 1e-6 ) ) )
			t = crossv( n.x < R( 0.9 ) && n.x > R( -0.9 ) ? v3( R( 1 ), R( 0 ), R( 0 ) ) : v3( R( 0 ), R( 1 ), R( 0 ) ), n );
		return unit( t );
	}
	MRT_LW static V3<R> rgb( const C& c ){ return v3( c.c[0], c.c[1], c.c[2] ); }
	MRT_LW static C cols( V3<R> v ){ C c;  c.c[0] = v.x;  c.c[1] = v.y;  c.c[2] = v.z;  return c; }
	// what the stacks' fuzz takes of the light from (or to) a cosine over them
	MRT_LW R stackFuzz( R mu ) const {
		return m->sheen > R( 0 ) ? m->sheen * minr( R( 1 ), fuzzTop ) * sheenAlbedo( mu ) : R( 0 ); }
	// a matt body under a clear skin: worked out where it can be, and its colour as the material means it (`seen_color`)
	MRT_LW void underSkin( lw::Stack<R, Film>& k, const R* T, const R* M ) const {
		k.through.init( T, M, m->row, m->step, R( sqrt( k.top.ax * k.top.ay ) ) );
		const R out = k.through.out( k.top.eta );
		k.even = !k.top.film && k.top.ax == k.top.ay;
		k.seen = m->seen ? k.bottom.kd : lw::seenOf( k.bottom.kd, out );
		if( m->seen ) k.bottom.kd = lw::bodyOf( k.bottom.kd, out );
	}
	MRT_LW void buildStack( const CC& c ){
		const bool plastic = !m->conductor && m->plastic, coat = m->coat > R( 0 );
		const V3<R> kd = rgb( c.kd ), f0 = rgb( c.f0 );
		stack.wo = woL;
		stack.W = m->coat;
		stack.coat.even = stack.plastic.even = false;
		stack.coat.top.eta = R( 1.5 );  stack.coat.top.ax = stack.coat.top.ay = m->coatA;  stack.coat.top.film = coat ? c.film : nullptr;
		stack.coat.bottom.conductor = m->conductor;  stack.coat.bottom.kd = kd;  stack.coat.bottom.f0 = f0;
		stack.coat.bottom.ax = m->ax;  stack.coat.bottom.ay = m->ay;
		stack.base = m->conductor ? lw::BASE_METAL : plastic ? lw::BASE_PLASTIC : lw::BASE_LAMBERT;
		stack.plastic.top.eta = m->ior;  stack.plastic.top.ax = m->ax;  stack.plastic.top.ay = m->ay;  stack.plastic.top.film = coat ? nullptr : c.film;
		stack.plastic.bottom.conductor = false;  stack.plastic.bottom.kd = kd;  stack.plastic.bottom.f0 = f0;
		stack.plastic.bottom.ax = m->ax;  stack.plastic.bottom.ay = m->ay;
		const R least = s.light ? R( 0 ) : LEAST<R>();		// the camera's bounce alone: a lamp path's roulette takes back what it gives
		stack.coat.least = R( 0.04 ) > WIDE<R>() * R( 4 ) * m->coatA * m->coatA ? least : R( 0 );
		stack.plastic.least = plastic && sqr( ( m->ior - R( 1 ) ) / ( m->ior + R( 1 ) ) ) > WIDE<R>() * R( 4 ) * m->ax * m->ay ? least : R( 0 );
		if( coat && !m->conductor ) underSkin( stack.coat, m->coatT, m->coatM );
		if( plastic ) underSkin( stack.plastic, m->plasticT, m->plasticM );
		stack.kd = kd;
		stack.f0 = f0;
		stack.ax = m->ax;  stack.ay = m->ay;
		stack.metalFilm = coat ? nullptr : c.film;
		// the sheen as principled::Layered has it (Burley 2012 tint, KHR albedo scaling)
		stack.sheen = m->sheen;  stack.sheenA = m->sheenA;  stack.csheen = rgb( c.fuzz );
		stack.Es = stackFuzz( woL.z );
		stack.finish( bodyMean );
	}

	//////////// the answers ////////////
	// what the face and relief leave of the light from wi: 0 where it cannot come
	MRT_LW R through( V3<R> wi ) const {
		if( m->kind == SHEET ) return R( 1 );
		if( s.solid && dotv( wi, s.face ) <= R( 0 ) ) return R( 0 );
		return s.relief ? terminator( s.bare, s.n, bend, wi ) : R( 1 );
	}
	//////////// a sheet ////////////
	// its part toward wi's side: the factor that every weight takes, where a matt surface has 1. The same with wo and wi exchanged
	MRT_LW R sideShare( V3<R> wi ) const { return dotv( s.face, s.wo ) * dotv( s.face, wi ) > R( 0 ) ? R( 1 ) - m->farShare : m->farShare; }
	MRT_LW R sheetCos( V3<R> wi ) const { return sideShare( wi ) * lw::absr( dotv( s.n, wi ) ) / pi<R>(); }
	// z about `axis`, then the end of that line on the side that c picks: its two ends are on different sides of the face
	//  whatever the axis, so the density is sideShare x |axis.w| / pi everywhere
	MRT_LW V3<R> sheetDraw( V3<R> axis, V3<R> z, R c ) const {
		V3<R> a, b;
		frame( axis, a, b );
		const V3<R> w = a * z.x + b * z.y + axis * z.z;
		const bool same = dotv( s.face, s.wo ) * dotv( s.face, w ) > R( 0 );
		return same == !( c < m->farShare ) ? w : -w;
	}

	// share: of the body that is not a walk's (1 - `subsurface`)
	MRT_LW C f( V3<R> wi, const CC& c, R share ) const {
		C r;
		const R g = through( wi );
		if( !( g > R( 0 ) ) ){ for( int i = 0; i < N; i++ ) r.c[i] = R( 0 );  return r; }
		r = plainF( wi, c, share );
		if( s.relief ) for( int i = 0; i < N; i++ ) r.c[i] = r.c[i] * g;
		return r;
	}
	// ... of the body alone, over its colour (a dye's; without relief)
	MRT_LW R body( V3<R> wi, R share ) const {
		if( m->kind == SHEET ) return share * sheetCos( wi );
		const R ci = dotv( s.n, wi );
		if( !( ci > R( 0 ) ) ) return R( 0 );
		return lobed() ? share * ci / pi<R>() * coupling( ci ) : share * ci / pi<R>();
	}
	// ... of a dye's light, which comes from under the fuzz as the body's own does: with what the fuzz leaves of it toward wo, as f() and the
	//  bounce (sample()) have it.
	MRT_LW R dyed( V3<R> wi, R share ) const {
		const R b = body( wi, share );
		return m->kind == LOBES && m->sheen > R( 0 ) ? b * keep : b;
	}
	MRT_LW C plainF( V3<R> wi, const CC& c, R share ) const {
		C r;
		if( m->kind == LAYERS ) return cols( stack.evalCos( toLocal( wi ) ) );
		if( m->kind == METAL ){
			LaneTint T;
			T.c = &c;
			return lw::metalCos( woL, toLocal( wi ), m->ax, m->ay, T );
		}
		const R b = body( wi, share );
		if( !( b > R( 0 ) || dotv( s.n, wi ) > R( 0 ) ) ){ for( int i = 0; i < N; i++ ) r.c[i] = R( 0 );  return r; }
		for( int i = 0; i < N; i++ ) r.c[i] = c.kd.c[i] * b;
		if( m->kind == MATT || m->kind == SHEET ) return r;
		const V3<R> wiL = toLocal( wi );
		const R e = lobesF( wiL );
		for( int i = 0; i < N; i++ ) r.c[i] = r.c[i] + c.ks.c[i] * e;
		if( m->kind == LOBES && m->sheen > R( 0 ) ){		// skin.h: fuzz + ( 1 - Es ) ( the lobes + what goes under )
			const R z = m->sheen * lw::sheenCos( woL, wiL, m->sheenA );
			for( int i = 0; i < N; i++ ) r.c[i] = r.c[i] * keep + c.fuzz.c[i] * z;
		}
		return r;
	}
	// a metal's Fresnel in the lanes' colours, as facets.h takes it
	struct LaneTint {
		typedef Cols<R, N> C;
		const CC* c;
		MRT_LW C one( void ) const { C r;  for( int i = 0; i < N; i++ ) r.c[i] = R( 1 );  return r; }
		MRT_LW void take( C& b, R cosH ) const {
			C r;
			fresnel( *c, minr( R( 1 ), cosH ), R( 1 ), r );
			for( int i = 0; i < N; i++ ) b.c[i] = b.c[i] * r.c[i];
		}
		MRT_LW void add( C& sum, const C& b, R k ) const { for( int i = 0; i < N; i++ ) sum.c[i] = sum.c[i] + b.c[i] * k; }
	};
	MRT_LW static void fresnel( const CC& c, R cosH, R k, C& r ){
		if( c.film ) r = cols( c.film->rgb( cosH ) * k );
		else{
			const R p = schlick5( cosH );
			for( int i = 0; i < N; i++ ) r.c[i] = ( c.f0.c[i] + ( R( 1 ) - c.f0.c[i] ) * p ) * k;
		}
	}

	MRT_LW R pdf( V3<R> wi ) const {
		if( m->kind == LAYERS ) return stack.pdf( toLocal( wi ) );
		if( m->kind == METAL ) return lw::metalPdf( woL, toLocal( wi ), m->ax, m->ay );
		if( m->kind == SHEET ) return sheetCos( wi );		// (no mirror share)
		const R ci = dotv( s.n, wi );
		if( !( ci > R( 0 ) ) ) return R( 0 );
		if( m->kind == MATT ) return ( R( 1 ) - pMirror ) * ci / pi<R>();
		return ( R( 1 ) - pMirror ) * ( ( R( 1 ) - pS ) * ci / pi<R>() + pS * lobesOrFuzz( toLocal( wi ) ) );
	}
	MRT_LW R lobesOrFuzz( V3<R> wiL ) const {
		const R p = lobesPdf( wiL );
		return pSh > R( 0 ) ? pSh * wiL.z / pi<R>() + ( R( 1 ) - pSh ) * p : p;
	}
	MRT_LW R dens( V3<R> wi ) const {
		if( m->kind == SHEET ) return sideShare( wi );
		const R ci = dotv( s.n, wi );
		if( m->kind == MATT ) return ci > R( 0 ) ? R( 1 ) : R( 0 );
		return lobed() ? lamp::glossySeen( R( 1 ), pOwn, ci, lobesPdf( toLocal( wi ) ) ) : lamp::glossySeen( R( 1 ), R( 1 ), ci, m->kind == LAYERS ? stack.ownPdf( toLocal( wi ) ) : pdf( wi ) );
	}

	// where a path goes on from it, beside lamp::tilt of the way toward the light (mrt-219): ( the camera's density toward wi over its cosine ) over
	//  ( a lamp path's toward wo over its own by the true face ). A lobe is drawn about the shading normal, so by the face its density is
	//  |n.wo| / |face.wo| times as great, and the light that a path carries on is over that (Veach 1997, 5.3.2; leaves()): unbounded where wo grazes n.
	//  What onward() draws about the face has no such factor. The lobes' two densities are taken as equal over their cosines, as dens() has it.
	//  With n the face: 1. 0: no lamp path goes that way
	MRT_LW R way( V3<R> wi, V3<R> face ) const {
		if( m->kind == MATT || m->kind == SHEET || ( s.n.x == face.x && s.n.y == face.y && s.n.z == face.z ) ) return R( 1 );
		const R least = sizeof( R ) > 4 ? R( 1e-9 ) : R( 1e-6 ), by = dotv( s.wo, face ), n = dotv( s.wo, s.n ), even = drawnEvenly();
		if( !( by > least ) ) return R( 0 );
		if( !( even > R( 0 ) ) ) return lamp::tilt( by, n, least );
		const R all = dens( wi );
		return all > R( 0 ) ? all / ( even + maxr( R( 0 ), all - even ) * maxr( R( 0 ), n ) / by ) : R( 0 );
	}
	// the part of dens() that onward() draws about the true face: the body beside a highlight, the fuzz over a stack, a stack's bare matt body
	MRT_LW R drawnEvenly( void ) const {
		if( m->kind == METAL ) return R( 0 );
		if( m->kind == LAYERS ) return stack.ownSheen + ( stack.base == lw::BASE_LAMBERT ? ( R( 1 ) - stack.ownSheen ) * ( R( 1 ) - stack.W ) : R( 0 ) );
		return R( 1 ) - pOwn;
	}

	// the class of the way from wi to wo: narrowness() of pi f of the lobes, white ones by Fresnel's grey (above). Not the
	//  stacks' own f or pdf, which are drawn by random numbers
	MRT_LW int narrow( V3<R> wi ) const { return narrowness( lobe( wi ) ); }
	MRT_LW bool fogTakes( V3<R> wi ) const { return lobe( wi ) > FOGGY<R>(); }
	MRT_LW R lobe( V3<R> wi ) const {		// (a matt surface, a sheet: 0, under any limit)
		if( m->kind == MATT || m->kind == SHEET || m->wide ) return R( 0 );
		const V3<R> i = toLocal( wi );
		if( !( i.z > R( 0 ) ) ) return R( 0 );
		R f = R( 0 ), c;
		if( lobed() ) f = m->ks * lobesF( i );
		else if( m->kind == METAL ) f = evalNoF( woL, i, m->ax, m->ay, c );
		else{
			if( m->coat > R( 0 ) ) f = m->coat * evalGrey( R( 0.04 ), woL, i, m->coatA, m->coatA );
			if( m->conductor ) f += evalNoF( woL, i, m->ax, m->ay, c );
			else if( m->plastic ) f += ( R( 1 ) - m->coat ) * evalGrey( sqr( ( m->ior - R( 1 ) ) / ( m->ior + R( 1 ) ) ), woL, i, m->ax, m->ay );
		}
		return pi<R>() * f / maxr( i.z, R( 1e-4 ) );
	}

	struct Sampled {
		V3<R> wi;
		R pdf;				// per steradian, pMirror's part in it
		R scale;			// the throughput's factor is tint() times this
		bool body;			// the body's cosine: a dye's bounce takes `scale` and its own colour
		R cosH, spec, sheen;
		R u, v;  int facets;	// METAL: what the walk was drawn with, and how many facets it met (cosH: the first)
		V3<R> w;
	};
	//////////// a way on in a narrow direction, for the lamp images' points ////////////
	// The points (lamp_image.h) go on past a metal, a coat, a plastic's top and a highlight in the directions where a lobe is narrow:
	// narrowness() of the lobe ALONE, as RoughMirror::narrow, for a faint highlight makes dots as a bright metal does; and in the skirt of
	// such a lobe as well, wherever it brings more light than the rest of the surface: a third of what an alpha of .03 reflects is out there, in
	// the brightest dots. So by a metal in every direction; by a highlight not where a matt body is the brighter, whose light the lamp paths
	// bring better. wo is toward the camera on every side; only the plain colour (weighIn), no random number. Every maker of such light asks this (the camera's bounce, light samples,
	// lamp paths, points), and the numbers in Pass are for their weights alone: guesses in them cost noise, never light, so they need not
	// know a stack's own f and density, which are drawn
	struct Pass {
		R q;		// about the density that passDraw() draws wi with
		R W;		// the lobes' grey light over it
		R k;		// the camera's chance to go on by wi over the point's (without the mirror share's part)
	};
	MRT_LW R lobesAlone( V3<R> i ) const {
		if( m->kind == GLOSS ) return evalGrey( R( 1 ), woL, i, m->alpha, m->alpha );
		const R f = m->w1 * evalGrey( R( 1 ), woL, i, m->a1, m->a1 );
		return m->w1 < R( 1 ) ? f + ( R( 1 ) - m->w1 ) * evalGrey( R( 1 ), woL, i, m->a2, m->a2 ) : f;
	}
	MRT_LW bool passes( V3<R> wi, Pass& o ) const {
		if( m->kind == MATT || m->kind == SHEET ) return false;
		const V3<R> i = toLocal( wi );
		if( !( i.z > R( 0 ) && woL.z > R( 0 ) ) ) return false;
		R alone, f, c, rest = R( 0 );		// (rest: of f, what is not a narrow lobe's)
		const R matt = plainBody * i.z / pi<R>();
		o.k = R( 1 );
		if( lobed() ){
			alone = lobesAlone( i );
			f = m->ks * lobesF( i );
			o.q = lobesPdf( i );
			// (the pick by the plain colour, weighIn: the two sides' textures may be filtered differently)
			if( o.q > R( 0 ) ) o.k = pOwnAll + ( R( 1 ) - pOwnAll ) * i.z / ( pi<R>() * o.q );
			if( m->kind == LOBES ){
				if( !looksPast( m->a1 ) ) rest += m->ks * m->w1 * evalGrey( m->lobeF0, woL, i, m->a1, m->a1 );
				if( m->w1 < R( 1 ) && !looksPast( m->a2 ) ) rest += m->ks * ( R( 1 ) - m->w1 ) * evalGrey( m->lobeF0, woL, i, m->a2, m->a2 );
			}
		}
		else if( m->kind == METAL ){
			alone = f = evalNoF( woL, i, m->ax, m->ay, c );
			o.q = lw::metalPdf( woL, i, m->ax, m->ay );
		}
		else{
			const bool under = m->conductor || m->plastic;
			const R top = m->coat > R( 0 ) ? evalGrey( R( 1 ), woL, i, m->coatA, m->coatA ) : R( 0 );
			const R low = under ? evalNoF( woL, i, m->ax, m->ay, c ) : R( 0 );
			alone = maxr( top, low );
			o.q = m->coat > R( 0 ) ? ( under ? R( 0.5 ) * ( top + low ) : top ) : low;
			f = m->coat > R( 0 ) ? m->coat * evalGrey( R( 0.04 ), woL, i, m->coatA, m->coatA ) : R( 0 );
			if( m->coat > R( 0 ) && !looksPast( m->coatA ) ) rest = f;
			R b = R( 0 );
			if( m->conductor ) b = low;
			else if( m->plastic ) b = ( R( 1 ) - m->coat ) * evalGrey( sqr( ( m->ior - R( 1 ) ) / ( m->ior + R( 1 ) ) ), woL, i, m->ax, m->ay );
			f += b;
			if( !looksPast( sqrt( m->ax * m->ay ) ) ) rest += b;
		}
		if( !( o.q > R( 0 ) && f > R( 0 ) ) || ( narrowness( pi<R>() * alone / maxr( i.z, R( 1e-4 ) ) ) == 0
				&& !( f - rest > rest + ( m->kind == METAL || ( m->kind == LAYERS && m->conductor ) ? R( 0 ) : matt ) ) ) ) return false;
		o.W = f < o.q ? f / o.q : R( 1 );		// (1 at most: the chance a point is kept with may only fall along its way)
		return true;
	}
	// a direction for a point: always a lobe's of a GLOSS or LOBES, whose light is then f( wi ) over passPdf( wi ), the body's too; a METAL's or
	//  a stack's by its own draw, whose light is tint() x scale. false: the point ends here
	MRT_LW bool passDraw( R u, R v, R c, Sampled& o, Pass& to ) const {
		if( m->kind == MATT || m->kind == SHEET || ( lobed() && !( pS > R( 0 ) ) ) ) return false;
		return sample( u, v, lobed() ? c * pS : c, o ) && passes( o.wi, to );
	}
	MRT_LW R passPdf( V3<R> wi ) const { return lobesOrFuzz( toLocal( wi ) ); }

	//////////// the camera's bounce ////////////
	struct NoTint {
		typedef char C;
		MRT_LW char one( void ) const { return 0; }
		MRT_LW void take( char&, R ) const {}
		MRT_LW void add( char&, const char&, R ) const {}
	};
	// does c, in [0, 1) among all that is not the mirror share, pick a lobe (or the whole of a METAL or LAYERS), not the body?
	MRT_LW bool picksLobe( R c ) const { return c < pS || !( lobed() || m->kind == MATT || m->kind == SHEET ); }
	// false: scattered below the surface, or nothing there: the path ends
	MRT_LW bool sample( R u, R v, R c, Sampled& o ) const {
		o.body = false;
		o.scale = R( 1 );
		if( m->kind == LAYERS ){
			// a part (sheen, coated, uncoated) picked by c, then its direction, for the stacks by the walk (pbrt-v4
			//  LayeredBxDF::Sample_f): w is f cos / pdf of that walk; the weights take the stochastic pdf
			V3<R> wiL;
			if( !stack.sample( u, v, c, wiL, o.w ) ) return false;
			o.pdf = stack.pdf( wiL );
			o.wi = toWorld( wiL );
			return o.pdf > R( 0 );
		}
		if( m->kind == METAL ){
			// from facet to facet (facets.h, mrt-209): the way is the same for every lane, tint() has its colour
			V3<R> wiL;
			NoTint none;
			char b = 0;
			if( !lw::metalWalk( woL, m->ax, m->ay, u, v, none, wiL, b, o.cosH, o.facets ) ) return false;
			o.u = u;  o.v = v;
			o.pdf = lw::metalPdf( woL, wiL, m->ax, m->ay );
			o.wi = toWorld( wiL );
			return o.pdf > R( 0 );
		}
		if( c < pS ){
			V3<R> wiL;
			if( m->kind == GLOSS ){
				// a visible normal (Heitz 2018): ks F G2 / G1 over the lobe's pick
				const V3<R> wm = sampleVNDF( woL, m->alpha, m->alpha, u, v );
				wiL = mirrored( woL, wm );
				if( wiL.z <= R( 0 ) ) return false;
				o.spec = schlick( R( 0.04 ), dotv( woL, wm ) );
				o.scale = lw::ggxG2( woL, wiL, m->alpha, m->alpha ) / lw::ggxG1( woL, m->alpha, m->alpha ) / ( pS * ( R( 1 ) - pMirror ) );
			}
			else{
				// the lobes and the fuzz, one of them picked (pSh the fuzz, by the cosine), weighted by all of
				//  them over the density of the pick
				if( pSh > R( 0 ) && u < pSh ) wiL = lw::cosineDir( u / pSh, v );
				else wiL = lobesDraw( pSh > R( 0 ) ? ( u - pSh ) / ( R( 1 ) - pSh ) : u, v );
				if( wiL.z <= R( 0 ) ) return false;
				const R pl = pSh * wiL.z / pi<R>() + ( R( 1 ) - pSh ) * lobesPdf( wiL );
				if( !( pl > R( 0 ) ) ) return false;
				o.spec = lobesF( wiL );
				o.sheen = m->sheen > R( 0 ) ? m->sheen * lw::sheenCos( woL, wiL, m->sheenA ) : R( 0 );
				o.scale = R( 1 ) / ( pl * pS * ( R( 1 ) - pMirror ) );
			}
			o.wi = toWorld( wiL );
			o.pdf = pdf( o.wi );
			return true;
		}
		// the body, by the cosine: f cos / pdf = its colour, coupled to the lobe, over its pick
		if( !( bodyMean > R( 0 ) ) ) return false;
		const V3<R> z = lw::cosineDir( u, v );
		o.body = true;
		if( m->kind == SHEET ){
			o.wi = sheetDraw( s.n, z, c );
			o.pdf = sheetCos( o.wi );
			return o.pdf > R( 0 );
		}
		if( m->kind == MATT ){
			V3<R> a, b;
			frame( s.n, a, b );
			o.wi = a * z.x + b * z.y + s.n * z.z;
			o.scale = R( 1 ) / ( R( 1 ) - pMirror );
			o.pdf = ( R( 1 ) - pMirror ) * z.z / pi<R>();
			return true;
		}
		o.wi = toWorld( z );
		o.scale = coupling( dotv( s.n, o.wi ) ) * keep / ( ( R( 1 ) - pS ) * ( R( 1 ) - pMirror ) );
		o.pdf = pdf( o.wi );
		return true;
	}
	MRT_LW C tint( const Sampled& o, const CC& c ) const {
		C r;
		if( o.body ) return c.kd;
		if( m->kind == LAYERS ) return cols( o.w );
		if( m->kind == METAL ){
			if( o.facets == 1 ) fresnel( c, o.cosH, R( 1 ), r );
			else{		// the same walk again, for this lane's colour at each of its facets
				LaneTint T;
				T.c = &c;
				r = T.one();
				V3<R> wi;  R first;  int n;
				lw::metalWalk( woL, m->ax, m->ay, o.u, o.v, T, wi, r, first, n );
			}
		}
		else if( m->kind == GLOSS ) for( int i = 0; i < N; i++ ) r.c[i] = c.ks.c[i] * o.spec;
		else for( int i = 0; i < N; i++ ) r.c[i] = c.ks.c[i] * o.spec * keep + ( m->sheen > R( 0 ) ? c.fuzz.c[i] * o.sheen : R( 0 ) );
		return r;
	}

	//////////// a lamp path's way on (s.light: wo is toward the light) ////////////
	// a direction by the cosine about unit vector n. (v is drawn before u)
	template< class Draw > MRT_LW static V3<R> cosineAbout( Draw& draw, V3<R> n ){
		const R v = draw(), u = draw();
		const V3<R> z = lw::cosineDir( u, v );
		V3<R> a, b;
		frame( n, a, b );
		return a * z.x + b * z.y + n * z.z;
	}
	// the density onward() draws o with, where there is a body
	MRT_LW R bodyOrLobes( V3<R> o ) const {
		const R b = ( R( 1 ) - pS ) * dotv( o, s.face ) / pi<R>();
		if( !( pS > R( 0 ) ) ) return b;
		return b + pS * lobesPdf( toLocal( o ) );
	}

	struct Onward {
		V3<R> o;
		bool whole;			// w is the whole factor f |o.face| / ( |wi.face| density ), wi: s.wo; else q is the density, and f the caller's to ask
		C w;
		R q;
	};
	template< class Draw > MRT_LW bool onward( Draw& draw, const CC& c, Onward& s1 ) const {
		s1.whole = false;
		const R gi = dotv( s.face, s.wo );
		if( m->kind == SHEET ){		// about the true face, so that no |n.o| is divided by. The share is in both densities and cancels
			const R v = draw(), u = draw(), pick = draw();
			if( !( gi > R( 0 ) ) ) return false;
			s1.whole = true;
			s1.o = sheetDraw( s.face, lw::cosineDir( u, v ), pick );
			for( int i = 0; i < N; i++ ) s1.w.c[i] = c.kd.c[i] * ( lw::absr( dotv( s.n, s.wo ) ) / gi );
			return true;
		}
		if( m->kind == METAL || m->kind == LAYERS ){
			const R u = draw(), v = draw(), pick = draw();
			if( !( gi > R( 0 ) ) ) return false;
			s1.whole = true;
			return m->kind == METAL ? metalOn( c, gi, u, v, s1 ) : layersOn( gi, u, v, pick, s1 );
		}
		if( pS > R( 0 ) && draw() < pS ){
			const R u = draw(), v = draw();
			s1.o = unit( toWorld( lobesDraw( u, v ) ) );
		}
		else s1.o = cosineAbout( draw, s.face );
		s1.q = bodyOrLobes( s1.o );
		return s1.q > R( 0 );
	}
	// the light's own direction of travel at a normal that is not the face's (Veach 1997, 5.3.2): f |o.n| -> f |wi.n| |o.G| / |wi.G|
	MRT_LW bool leaves( R gi, V3<R> oL, Onward& s1 ) const {
		s1.o = unit( toWorld( oL ) );
		const R oN = dotv( s1.o, s.n ), oG = dotv( s1.o, s.face );
		if( !( oN > R( 0 ) && oG > R( 0 ) ) ) return false;
		const R a = woL.z * oG / ( oN * gi );
		for( int i = 0; i < N; i++ ) s1.w.c[i] = s1.w.c[i] * a;
		return true;
	}
	MRT_LW bool metalOn( const CC& c, R gi, R u, R v, Onward& s1 ) const {
		// from facet to facet (facets.h), from the light's direction; f is the same both ways
		LaneTint T;
		T.c = &c;
		V3<R> oL;  R first;  int n;
		s1.w = T.one();
		if( !lw::metalWalk( woL, m->ax, m->ay, u, v, T, oL, s1.w, first, n ) || !( oL.z > R( 0 ) ) ) return false;
		return leaves( gi, oL, s1 );
	}
	MRT_LW bool layersOn( R gi, R u, R v, R pick, Onward& s1 ) const {
		const bool fuzz = pick < stack.pSheen, plain = !fuzz && pick >= stack.pSheen + stack.pCoat && stack.pBase > R( 0 ) && stack.base == lw::BASE_LAMBERT;
		if( fuzz || plain ){
			// the two lobes that spread evenly: about the true face, as from a matt surface, so that |o.n| is not
			//  divided by where a smooth normal leans far from it
			const V3<R> z = lw::cosineDir( u, v );
			V3<R> a, b;
			frame( s.face, a, b );
			s1.o = unit( a * z.x + b * z.y + s.face * z.z );
			const V3<R> oL = toLocal( s1.o );
			if( !( oL.z > R( 0 ) && dotv( s1.o, s.face ) > R( 0 ) ) ) return false;
			if( fuzz ) s1.w = cols( stack.csheen * ( stack.sheen * lw::sheenCos( oL, woL, stack.sheenA ) * pi<R>() / ( stack.pSheen * gi ) ) );
			else s1.w = cols( stack.kd * ( ( R( 1 ) - stackFuzz( oL.z ) ) * ( R( 1 ) - stack.W ) * woL.z / ( stack.pBase * gi ) ) );
			return true;
		}
		V3<R> oL, wL;
		if( !stack.sample( u, v, pick, oL, wL ) || !( oL.z > R( 0 ) ) ) return false;
		// the stacks are the same both ways, but the sheen dims them by its albedo toward the camera's side alone
		if( stack.sheen > R( 0 ) ) wL = wL * ( ( R( 1 ) - stackFuzz( oL.z ) ) / ( R( 1 ) - stack.Es ) );
		s1.w = cols( wL );
		return leaves( gi, oL, s1 );
	}
};

// The mirror share made rough by `gloss`: a GGX mirror about n seen from wo, light going on from facet to facet as in a metal (mrt-209,
//  facets.h), so that none is lost. Without a Fresnel: its reflectance R, taken once and not at every facet (it is the share of the
//  light that this mirror gets), and the chance that it is taken (pMirror) are the callers', and it is WEIGHED APART from the body
//  under it: its chance is in no weight that lamp paths share (topics/verdigray-rough-mirror-glass-lamp-paths)
template< class R > struct RoughMirror {
	struct White {			// (facets.h Tint)
		typedef R C;
		MRT_LW R one( void ) const { return R( 1 ); }
		MRT_LW void take( R&, R ) const {}
		MRT_LW void add( R& sum, R b, R k ) const { sum += b * k; }
	};
	V3<R> x, y, z, wo;
	R a;				// alpha
	R seen;				// G1( wo )
	MRT_LW void init( V3<R> n, V3<R> to, R alpha ){
		z = n;
		frame( z, x, y );
		wo = local( to );
		wo.z = maxr( wo.z, R( 1e-6 ) );
		wo = unit( wo );
		a = alpha;
		seen = lw::ggxG1( wo, a, a );
	}
	MRT_LW V3<R> local( V3<R> v ) const { return v3( dotv( v, x ), dotv( v, y ), dotv( v, z ) ); }
	// f cos over R when lit from wi; p: the density of a bounce that way, per steradian, as every weight takes it (metalPdf: near the
	//  true one where light met several facets; noise, not light)
	MRT_LW R f( V3<R> wi, R& p ) const {
		const V3<R> i = local( wi );
		p = lw::metalPdf( wo, i, a, a );
		return p > R( 0 ) ? lw::metalCos( wo, i, a, a, White() ) : R( 0 );
	}
	// that density as the shared weights take it (Surface::dens): over cos / pi
	MRT_LW R dens( V3<R> wi ) const {
		const V3<R> i = local( wi );
		return i.z > R( 1e-9 ) ? pi<R>() * ( lw::metalPdf( wo, i, a, a ) ) / i.z : R( 0 );
	}
	// the class of the way (narrowness, above), without its reflectance
	MRT_LW int narrow( V3<R> wi ) const { return narrowness( lobe( wi ) ); }
	MRT_LW bool fogTakes( V3<R> wi ) const { return lobe( wi ) > FOGGY<R>(); }
	// what both are measured by: one facet's light alone, which is the peak and has no random numbers in it, so that both ways say the same
	MRT_LW R lobe( V3<R> wi ) const {
		const V3<R> i = local( wi );
		const R p = pdfVNDF( wo, i, a, a ), fc = p > R( 0 ) ? p * lw::ggxG2( wo, i, a, a ) / seen : R( 0 );
		return fc > R( 0 ) ? pi<R>() * fc / maxr( dotv( wi, z ), R( 1e-4 ) ) : R( 0 );
	}
	// where a path goes on from it: ( the camera's density toward wi over its cosine ) over ( a lamp path's toward wo over its own )
	MRT_LW R way( V3<R> wi ) const {
		const V3<R> i = local( wi );
		const R back = lw::metalPdf( i, wo, a, a ) * i.z;
		return back > R( 0 ) ? lw::metalPdf( wo, i, a, a ) * wo.z / back : R( 0 );
	}
	// a bounce, either way; returns f cos / ( R x density ): 1, or 0 where it never left the facets
	MRT_LW R sample( R u, R v, V3<R>& wi ) const {
		V3<R> i;
		R all = R( 1 ), first;
		int n;
		if( !lw::metalWalk( wo, a, a, u, v, White(), i, all, first, n ) || !( i.z > R( 0 ) ) ) return R( 0 );
		wi = x * i.x + y * i.y + z * i.z;
		return all;
	}
};
// Glass made rough by `blur` (Walter et al. 2007): a visible microfacet normal m about n seen from wo, and there the light is mirrored
//  or refracted, by Fresnel's reflectance (or a film's). What does not get out from there meets a second facet, and so on (mrt-209,
//  facets.h): none is lost. The callers follow the FIRST facet themselves (they may follow both of its ways), `onward` the others.
//  Radiance without the index's square, as the path tracer carries it.
// Film: layered_walk.h's; `film` NULL: none. Its cosine is the one on wo's side
template< class R, class Film > struct RoughGlass {
	V3<R> x, y, z, wo;
	R a, eta, seen;		// alpha; the index on wo's side over the other's; G1( wo )
	lw::Dielectric<R, Film> skin;		// the same, wo above it
	MRT_LW void init( V3<R> n, V3<R> to, R alpha, R ratio, const Film* film ){		// n: on wo's side
		z = n;
		frame( z, x, y );
		wo = local( to );
		wo.z = maxr( wo.z, R( 1e-6 ) );
		wo = unit( wo );
		a = alpha;  eta = ratio;
		seen = lw::ggxG1( wo, a, a );
		skin.ax = skin.ay = a;  skin.eta = R( 1 ) / eta;  skin.film = film;
	}
	MRT_LW V3<R> local( V3<R> v ) const { return v3( dotv( v, x ), dotv( v, y ), dotv( v, z ) ); }
	// f cos when lit from wi, on either side, all facets and their reflectance in it. pb: the density of a path's way there, per steradian, as
	//  every weight takes it (near the true one where light met several facets; noise, not light). later: only what met two facets and more
	//  (the caustics solver, mnee.h, brings the rest). Seeded by the two directions: who asks again gets the same
	MRT_LW V3<R> f( V3<R> wi, R& pb, bool later = false ) const {
		const V3<R> i = unit( local( wi ) );
		pb = pdf( wi );
		if( !( pb > R( 0 ) ) ) return lw::v3s( R( 0 ) );
		lw::Rng g;
		g.s = lw::hashV( lw::hashV( 0x676c617373ULL, wo ), i );
		const V3<R> more = skin.evalMore( wo, i, false, g );
		return later ? more : skin.evalOne( wo, i, false ) + more;
	}
	// that density alone
	MRT_LW R pdf( V3<R> wi ) const {
		const V3<R> i = unit( local( wi ) );
		return lw::absr( i.z ) > R( 1e-9 ) ? density( wo, i, skin ) : R( 0 );
	}
	// the first facet's part by its true density, the others' by their share (lw::Dielectric::morePdf)
	MRT_LW static R density( V3<R> from, V3<R> to, const lw::Dielectric<R, Film>& k ){
		const V3<R> one = k.evalOne( from, to, false );
		return lw::meanc( one ) + k.morePdf( from, to );
	}
	// where a path goes on from it: ( the camera's density toward wi over its cosine ) over ( a lamp path's toward wo over its own ). The
	//  index's square is in it: they enter where the others leave
	MRT_LW R way( V3<R> wi ) const {
		const V3<R> i = unit( local( wi ) );
		const R back = density( i, wo, skin ) * lw::absr( i.z );
		return back > R( 0 ) ? density( wo, i, skin ) * wo.z / back : R( 0 );
	}
	// a path's first facet sent it along wi, mirrored or not: on until it leaves. False: it never does. wi, mirrored: as it leaves; carries: what the
	//  later facets took (a film's has a colour); facets: how many it met
	MRT_LW bool onward( V3<R>& wi, bool& mirrored, V3<R>& carries, int& facets ) const {
		V3<R> w = unit( local( wi ) );
		lw::Rng g;
		g.s = lw::hashV( lw::hashV( 0x6f6e77617264ULL, wo ), w );
		if( !mirrored ) w = -w;		// (up is out on the side it is on)
		const lw::BSample<R> b = skin.onward( 0, !mirrored, w, lw::way01<R>( g ) / ( R( 1 ) + lw::lambdaV( wo, a, a ) ), lw::v3s( R( 1 ) ), g );
		if( !b.ok ) return false;
		wi = x * b.wi.x + y * b.wi.y + z * b.wi.z;
		mirrored = b.reflect;
		carries = b.w;
		facets = b.facets;
		return true;
	}
	// one facet's f cos and density, both over the chance of mirrored or refracted; mirrored: which; c: the cosine at m for Fresnel. 0: no
	//  microfacet sends it that way
	MRT_LW R one( V3<R> wi, R& p, bool& mirrored, R& c ) const {
		const V3<R> i = unit( local( wi ) );
		p = c = R( 0 );
		mirrored = i.z > R( 0 );
		V3<R> m = mirrored ? wo + i : wo * eta + i;
		const R l = lengthOf( m );
		if( !( lw::absr( i.z ) > R( 1e-9 ) && l > R( 1e-6 ) ) ) return R( 0 );
		m = over( m, m.z < R( 0 ) ? -l : l );
		c = dotv( wo, m );
		const R ci = dotv( i, m );
		if( !( c > R( 0 ) && ( mirrored ? ci > R( 0 ) : ci < R( 0 ) ) ) ) return R( 0 );
		const R both = eta * c + ci;
		p = lw::ggxDw( wo, m, a, a ) * ( mirrored ? R( 1 ) / ( R( 4 ) * c ) : -ci / ( both * both ) );
		return p * lw::ggxG2( wo, i, a, a ) / seen;
	}
	// Fresnel's reflectance for the cosine c at m
	MRT_LW R fresnel( R c ) const { return Bend<R>( c, eta ).F; }
	// f's density pb as the shared weights take it (Surface::dens): over cos / pi. 
	MRT_LW R dens( V3<R> wi, R pb ) const { return pi<R>() * pb / maxr( R( 1e-9 ), lw::absr( dotv( wi, z ) ) ); }
	// the class of the way (narrowness, above), by Fresnel's own chance under a film too, and by one facet's light alone (RoughMirror::lobe)
	MRT_LW int narrow( V3<R> wi ) const { return narrowness( lobe( wi ) ); }
	MRT_LW bool fogTakes( V3<R> wi ) const { return lobe( wi ) > FOGGY<R>(); }
	MRT_LW R lobe( V3<R> wi ) const {
		R p, c;
		bool mirrored;
		const R fc = one( wi, p, mirrored, c );
		if( !( fc > R( 0 ) ) ) return R( 0 );
		const R F = fresnel( c );
		return pi<R>() * fc * ( mirrored ? F : R( 1 ) - F ) / maxr( lw::absr( dotv( wi, z ) ), R( 1e-4 ) );
	}
};
// what the first of them that the camera meets is to the look (merge.h). Narrow: passed as a sharp share is, and the next surface
//  looks. Wide: the camera's x1, where lamp paths are joined and their hits looked for with the lobe itself (or, mrt-212, at a wider
//  surface behind it: narrow()). Both sides ask this
//  of the material's own alpha: one or the other, never both. It moves noise and time, no light (.1: a gloss of .55, a GUESS
//  from the cost of a look; hits merged AT a lobe narrower than this would blur it)
template< class R > MRT_LW bool looksPast( R alpha ){ return alpha <= R( 0.1 ); }

}	// namespace surf
}	// namespace mrt

#endif
