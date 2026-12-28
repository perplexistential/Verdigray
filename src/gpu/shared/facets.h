// *****************************************************************************
//    file: gpu/shared/facets.h
// purpose: Light that goes on from facet to facet inside a rough GGX surface (mrt-209), for bare
//          metals, for the rough skin of coats and plastics, and for what lies under them. One copy for the
//          CPU (double) and the card (float). Included by layered_walk.h, whose GGX it uses.
//
// A microfacet lobe with Smith's masking counts one facet only: light that would strike a second one is
// dropped. MEASURED: a white metal at roughness .8 gave back .56 of the light, a white plastic .48.
// Here it goes on, as in Heitz, Hanika, d'Eon and Dachsbacher, "Multiple-Scattering Microfacet BSDFs with the
// Smith Model" (SIGGRAPH 2016): nothing is added or fitted, it is the same surface, followed to the end.
//
// Depth. With C the share of the surface that lies below a height, tau = -ln C turns Smith's surface into an even
// half space (Dupuy, Heitz and d'Eon 2016; Bitterli and d'Eon 2022, eq. 24, 25): per unit of tau a ray meets
// Lambda( w ) facets on its way up and 1 + Lambda( w ) on its way down, and tau = 0 is the open air. The facets it
// meets are the visible ones for its direction, from below too.
// Under a skin that lets light through the same surface is seen from its other side: there every direction is
// turned round ( w -> -w ), so that up is always the way out, and C becomes 1 - C.
//
// Value and bounce. A bounce is that walk: it always leaves, and its weight is Fresnel's alone. The value toward a given
// direction is one facet's, exact as ever (for light that goes through with Smith's own joint masking, a Beta function,
// Heitz 2016), and a random walk's for two and more. With `--facets-both-ends on` it is walked from both ends, from the eye's side and from the way
// out, and joined at every facet that the two can share, all weighed (Veach 1997), or a steep facet met by chance gives
// a bright dot. (Off, the default until it is proven: joined at the last facet and at the one before it alone. MEASURED on
// copper, alpha .04: 2 values in a million over 1, up to 76, where the mean is .0014; all of three facets, the first steep.)
// Both have the same mean, and it is the same with the two directions exchanged.
// The density for weights (facetsPdf) is no walk: one facet's and an even part for the rest. It moves noise, no light;
// everybody who weighs asks the same function.
//
// *****************************************************************************

#ifndef MRT_GPU_FACETS_H
#define MRT_GPU_FACETS_H

namespace mrt {
namespace lw {

// Up to this alpha, a mirror to the eye and the least that the materials' maps give, one facet is all. MEASURED, what is
//  dropped of a white metal at it: 1 part in 100,000 at a cosine of .5, 6 at .1, 65 at .03
template< class R > MRT_LW R SMOOTH( void ){ return R( 0.001 ); }
// only a stop for a walk gone wrong: MEASURED, the longest of 80 million, alpha .001 to 1, met 18
constexpr int MAX_FACETS = 64;

template< class R > MRT_LW bool facetsGoOn( R ax, R ay ){ return ax > SMOOTH<R>() || ay > SMOOTH<R>(); }
template< class R > MRT_LW R minv( R a, R b ){ return a < b ? a : b; }
// Lambda with an end, for directions along the surface
template< class R > MRT_LW R lambdaV( V3<R> w, R ax, R ay ){ return minv( ggxLambda( w, ax, ay ), R( 1e5 ) ); }
// the facets' area seen from v (above or below): |v.z| ( Lambda + 1 if v is above )
template< class R > MRT_LW R areaSeen( V3<R> v, R ax, R ay ){
	const R a = sqr( ax * v.x ) + sqr( ay * v.y ), s = sqrt( v.z * v.z + a );
	return maxr( R( 1e-12 ), v.z > R( 0 ) ? R( 0.5 ) * ( s + v.z ) : R( 0.5 ) * a / maxr( R( 1e-12 ), s - v.z ) );
}
// a visible normal for v, which may look from below (Heitz 2018 listing 1 holds there as it stands)
template< class R > MRT_LW V3<R> facetSeen( V3<R> v, R ax, R ay, R u1, R u2 ){
	const V3<R> vh = normalizev( v3( ax * v.x, ay * v.y, v.z ) );
	const R l2 = sqr( vh.x ) + sqr( vh.y );
	const V3<R> t1 = l2 > R( 0 ) ? v3( -vh.y, vh.x, R( 0 ) ) * ( R( 1 ) / sqrt( l2 ) ) : v3( R( 1 ), R( 0 ), R( 0 ) );
	const V3<R> t2 = v3( vh.y * t1.z - vh.z * t1.y, vh.z * t1.x - vh.x * t1.z, vh.x * t1.y - vh.y * t1.x );
	const R r = sqrt( u1 ), phi = R( 2 ) * pi<R>() * u2, p1 = r * cos( phi ), s = R( 0.5 ) * ( R( 1 ) + vh.z );
	const R p2 = ( R( 1 ) - s ) * sqrt( maxr( R( 0 ), R( 1 ) - p1 * p1 ) ) + s * r * sin( phi );
	const V3<R> nh = t1 * p1 + t2 * p2 + vh * sqrt( maxr( R( 0 ), R( 1 ) - p1 * p1 - p2 * p2 ) );
	return normalizev( v3( ax * nh.x, ay * nh.y, maxr( R( 1e-6 ), nh.z ) ) );
}

//////////// the way between two facets ////////////
template< class R > MRT_LW R way01( Rng& g ){ return -log( R( 1 ) - g.uniform<R>() ); }		// how far, for one facet a unit
template< class R > MRT_LW R outOf( R tau, R lambda ){ return exp( -lambda * tau ); }			// the chance to leave from tau
template< class R > MRT_LW R turned( R tau ){ return -log( maxr( R( 1e-30 ), -R( expm1( -tau ) ) ) ); }	// the depth seen from the other side
// from tau along w to the next facet; false: out
template< class R > MRT_LW bool goOn( V3<R> w, R ax, R ay, R& tau, Rng& g ){
	const R L = lambdaV( w, ax, ay ), d = way01<R>( g );
	if( w.z > R( 0 ) ){
		if( !( d < L * tau ) ) return false;
		tau -= d / L;
		return true;
	}
	tau += d / ( R( 1 ) + L );
	return true;
}
// from tau along w to a facet, and from it out where the way out has Li: the mean over all depths
template< class R > MRT_LW R toAndOut( V3<R> w, R ax, R ay, R tau, R Li ){
	const R L = lambdaV( w, ax, ay );
	if( !( w.z > R( 0 ) ) ) return ( R( 1 ) + L ) / ( R( 1 ) + L + Li ) * exp( -Li * tau );
	// L ( e^-Li tau - e^-L tau ) / ( L - Li ), from the greater of the two exponentials: no overflow
	const R k = absr( L - Li ) * tau, e = exp( -minv( L, Li ) * tau );
	return L * tau * e * ( k < R( 1e-3 ) ? R( 1 ) - R( 0.5 ) * k : -R( expm1( -k ) ) / k );
}
// ... to one drawn depth: the chance that there is a facet, tau its depth
template< class R > MRT_LW R toFacet( V3<R> w, R ax, R ay, R& tau, Rng& g ){
	const R L = lambdaV( w, ax, ay );
	if( !( w.z > R( 0 ) ) ){ tau += way01<R>( g ) / ( R( 1 ) + L );  return R( 1 ); }
	const R hit = -R( expm1( -L * tau ) );
	tau = maxr( R( 0 ), tau + R( log1p( -g.uniform<R>() * hit ) ) / maxr( L, R( 1e-12 ) ) );
	return hit;
}
// The share of the light that meets a second facet, for the densities alone: how much of the even part they take. It grows with
//  alpha, and toward grazing for a narrow lobe, while a rough one's falls. A curve laid through what a white metal's walk
//  gave (MEASURED, alpha .02 to 1, cosine .03 to 1): right within a factor of about 2, and only the noise asks for it
template< class R > MRT_LW R restOf( V3<R> wo, R ax, R ay ){
	const R a2 = ax * ay, c = absr( wo.z );
	return R( 1.3 ) * a2 * ( c + R( 0.1 ) ) / ( a2 + c * c );
}
// ( 1 + Lo ) B( 1 + Lo, 1 + Li ): one facet's joint masking where light goes through. Stirling's series after three steps
template< class R > MRT_LW R stirling( R z ){ return R( 1.0 / 12.0 ) / z - R( 1.0 / 360.0 ) / ( z * z * z ); }
template< class R > MRT_LW R throughBoth( R Lo, R Li ){
	const R x = R( 1 ) + Lo, y = R( 1 ) + Li, s = x + y, X = x + R( 3 ), Y = y + R( 3 ), S = X + Y;
	const R e = X * R( log1p( -Y / S ) ) + Y * R( log1p( -X / S ) ) + stirling( X ) + stirling( Y ) - stirling( S );
	const R up = ( s / x ) * ( ( s + R( 1 ) ) / ( x + R( 1 ) ) ) * ( ( s + R( 2 ) ) / ( x + R( 2 ) ) ),
	        dn = ( ( s + R( 3 ) ) / y ) * ( ( s + R( 4 ) ) / ( y + R( 1 ) ) ) * ( ( s + R( 5 ) ) / ( y + R( 2 ) ) );
	// (up x dn first would leave a float's range: the exponent goes between)
	return x * ( up * exp( e ) ) * dn * sqrt( R( 2 ) * pi<R>() * S / ( X * Y ) );
}

//////////// walked from both ends ////////////
// A chain of n facets has n - 1 directions between them. Joined at its facet J, the ones before J were drawn from the eye's
//  side and the others from the way out: n ways to make the same chain, each with its density in the directions. The depths are
//  no part of it: whatever way is taken, they are drawn from the eye's side, or their mean is known.
// The way out goes on by a chance (stays) that a direction alone decides, so that it can be divided by; the eye's side goes on
//  as the surface has it, about as often. Both chances count in the weights, or a way hardly ever open would weigh as much as
//  one always open. The two walks do not walk along the direction that joins them: no chance for that one.
// Weights: the squares of Veach's power heuristic, over the ways that exist: REACH facets at most come from the way out.

// the switch `--facets-both-ends`, off: metalMore and skinMore, as before; mray.cc reads it, material.cc holds it, on the card LaunchParams::facetsBothEnds. It goes when that is proven
#ifdef MRT_FACETS_SWITCH
MRT_LW bool bothEnds( void );			// (programs.cu, after its params)
#else
extern bool facetsBothEnds;
MRT_LW bool bothEnds( void ){ return facetsBothEnds; }
#endif

// So many facets are drawn from the way out, at most. A chain is safe with its steep facet anywhere but before its last REACH + 1,
//  and each facet more is rarer by about alpha squared on a narrow lobe; on a wide one no facet is steep
constexpr int REACH = 3;
// the chance to meet another facet along w: Lambda facets a unit of depth on the way up, from about the depth 1
template< class R > MRT_LW R stays( V3<R> w, R ax, R ay ){
	if( !( w.z > R( 0 ) ) ) return R( 1 );
	const R L = lambdaV( w, ax, ay );
	return L / ( R( 1 ) + L );
}
// Two neighbouring ways' densities, a over b. Two ways further apart are compared through the ones between them, which may be
//  hopeless: MEASURED, with an end at 3e4 their weights came to more than 1, and the light to 2.6 % too much. The end here only
//  keeps the product of REACH of them within the type; the squares are taken after, and may be infinite: that way weighs nothing.
//  (A float's end is met at alphas under about .003 alone, by chains of a steep, a flat and a steep facet: about alpha^4 of the light)
template< class R > MRT_LW R ratioEnd( void ){ return R( sizeof( R ) > 4 ? 1e50 : 1e12 ); }
template< class R > MRT_LW R ratio( R a, R b ){ return a < b * ratioEnd<R>() ? a / b : ratioEnd<R>(); }

// one facet drawn from the way out
template< class R > struct FromOut {
	V3<R> d;		// where the light came to it from
	R c;			// the cosine at it
	R k;			// of the ones up to here: the density from the eye's side over the one drawn with, and over the chances taken
	R p;			// the density of d; with the chances that differ if d is drawn from the eye's side
	R seen;			// the facets' area seen along the light, from the joining facet's side
};
// the other ways to make the chain at hand, over the way it was made: their squares' sum. first: the nearest one's ratio
template< class R > struct Ways {
	R before[REACH], after[REACH];		// two neighbours' ratio: joined earlier, the last one first; joined later, by the facet from the way out
	int n;								// of before
	MRT_LW void none( void ){ n = 0; }
	MRT_LW void add( R r ){
		if( n < REACH ) n++;
		for( int i = n - 1; i > 0; i-- ) before[i] = before[i - 1];
		before[0] = r;
	}
	// most: so many of them exist
	MRT_LW R earlier( R first, int most ) const {
		if( most < 1 ) return R( 0 );
		R s = sqr( first );
		for( int i = 0; i < n && i < most - 1; i++ ){ first = first * before[i];  s = s + sqr( first ); }
		return s;
	}
	// j: the facet that was joined to
	MRT_LW R later( R first, int j ) const {
		R s = sqr( first );
		for( int i = j; i > 0; i-- ){ first = first * after[i];  s = s + sqr( first ); }
		return s;
	}
};

//////////// a metal ////////////
// Tint: what a facet leaves of the light: a type C, `C one()`, `void take( C& b, R cosH ) const` (b times Fresnel's),
//  `void add( C& sum, const C& b, R k ) const`

// the density of v mirrored toward w (w may go down)
template< class R > MRT_LW R mirrorTurn( V3<R> v, V3<R> w, R ax, R ay, R& c ){
	V3<R> h = v + w;
	c = R( 0 );
	const R l2 = dotv( h, h );
	if( !( l2 > R( 1e-14 ) ) ) return R( 0 );
	h = h * ( R( 1 ) / sqrt( l2 ) );
	if( !( h.z > R( 0 ) ) ) return R( 0 );
	c = maxr( R( 0 ), dotv( v, h ) );
	return ggxD( h, ax, ay ) / ( R( 4 ) * areaSeen( v, ax, ay ) );
}
// f cos of two facets and more, added to sum
template< class R, class Tint > MRT_LW_CALL void metalMore( V3<R> wo, V3<R> wi, R ax, R ay, const Tint& T, typename Tint::C& sum, Rng& g ){
	if( !( wo.z > R( 0 ) && wi.z > R( 0 ) ) ) return;
	const R Li = lambdaV( wi, ax, ay ), ai = areaSeen( wi, ax, ay );
	// from the way out: the last facet, and where the light came to it from
	const R b1 = g.uniform<R>(), b2 = g.uniform<R>();
	const V3<R> mb = facetSeen( wi, ax, ay, b1, b2 );
	const R cb = dotv( wi, mb );
	const V3<R> db = mb * ( R( 2 ) * cb ) - wi;
	const R pB = ggxD( mb, ax, ay ) / ( R( 4 ) * ai ), kB = ai / areaSeen( db, ax, ay );
	V3<R> v = wo;
	typename Tint::C beta = T.one();
	R tau = way01<R>( g ) / ( R( 1 ) + lambdaV( wo, ax, ay ) );
	for( int k = 0; k < MAX_FACETS; k++ ){
		R c;
		const R pa = mirrorTurn( v, -db, ax, ay, c );
		if( pa > R( 0 ) ){
			typename Tint::C b = beta;
			T.take( b, c );
			T.take( b, cb );
			T.add( sum, b, pa * kB * toAndOut( -db, ax, ay, tau, Li ) * power( pB, pa ) );
		}
		const R u1 = g.uniform<R>(), u2 = g.uniform<R>();
		const V3<R> m = facetSeen( v, ax, ay, u1, u2 );
		const R cm = dotv( v, m );
		if( !( cm > R( 0 ) ) ) return;
		const V3<R> w = m * ( R( 2 ) * cm ) - v;
		const R pF = ggxD( m, ax, ay ) / ( R( 4 ) * areaSeen( v, ax, ay ) );
		T.take( beta, cm );
		// the next facet by its chance, not by a draw: on a narrow lobe there is one in 500 times, and then a bright dot
		v = -w;
		const R q = mirrorTurn( v, wi, ax, ay, c );
		if( q > R( 0 ) ){
			typename Tint::C b = beta;
			T.take( b, c );
			T.add( sum, b, q * toAndOut( w, ax, ay, tau, Li ) * power( pF, q * areaSeen( v, ax, ay ) / ai ) );
		}
		if( !goOn( w, ax, ay, tau, g ) ) return;
	}
}
// ... walked from both ends
template< class R, class Tint > MRT_LW_CALL void metalEnds( V3<R> wo, V3<R> wi, R ax, R ay, const Tint& T, typename Tint::C& sum, Rng& g ){
	if( !( wo.z > R( 0 ) && wi.z > R( 0 ) ) ) return;
	const R Li = lambdaV( wi, ax, ay ), ai = areaSeen( wi, ax, ay );
	FromOut<R> e[REACH];
	Ways<R> ways;
	ways.none();
	int far = 0;
	{
		V3<R> u = wi;
		R k = R( 1 ), drawn = R( 0 );
		while( far < REACH ){
			const R u1 = g.uniform<R>(), u2 = g.uniform<R>();
			const V3<R> m = facetSeen( u, ax, ay, u1, u2 );
			FromOut<R>& f = e[far];
			f.c = dotv( u, m );
			if( !( f.c > R( 0 ) ) ) break;
			f.d = m * ( R( 2 ) * f.c ) - u;
			const R au = areaSeen( u, ax, ay ), over = au / areaSeen( f.d, ax, ay ), p = ggxD( m, ax, ay ) / ( R( 4 ) * au );
			if( !( p > R( 0 ) ) ) break;
			k = k * over;
			f.k = k;
			f.seen = areaSeen( -f.d, ax, ay );
			f.p = far ? p * drawn / stays( -f.d, ax, ay ) : p;
			ways.after[far] = far ? ratio( p * over, e[far - 1].p ) : R( 0 );
			if( ++far == REACH ) break;
			drawn = stays( f.d, ax, ay );
			if( !( g.uniform<R>() < drawn ) ) break;
			k = k / drawn;
			u = -f.d;
		}
	}
	V3<R> v = wo;
	typename Tint::C beta = T.one();
	R tau = way01<R>( g ) / ( R( 1 ) + lambdaV( wo, ax, ay ) ), p1 = R( 0 ), went = R( 1 );		// of the direction that led here: its density, its chance
	for( int n = 0; n < MAX_FACETS; n++ ){
		const R av = areaSeen( v, ax, ay );
		for( int j = 0; j < far; j++ ){
			const FromOut<R>& f = e[j];
			R c;
			const R pa = mirrorTurn( v, -f.d, ax, ay, c );
			if( !( pa > R( 0 ) ) ) continue;
			const R before = n ? ways.earlier( ratio( pa * av / f.seen * stays( f.d, ax, ay ), p1 * went ), REACH - 1 - j ) : R( 0 );
			typename Tint::C b = beta;
			T.take( b, c );
			R t = tau, way = R( 1 );
			for( int i = j; i > 0; i-- ){
				T.take( b, e[i].c );
				way = way * toFacet( -e[i].d, ax, ay, t, g );
			}
			T.take( b, e[0].c );
			way = way * toAndOut( -e[0].d, ax, ay, t, Li );
			T.add( sum, b, pa * f.k * way / ( R( 1 ) + before + ways.later( ratio( pa, f.p ), j ) ) );
		}
		const R u1 = g.uniform<R>(), u2 = g.uniform<R>();
		const V3<R> m = facetSeen( v, ax, ay, u1, u2 );
		const R cm = dotv( v, m );
		if( !( cm > R( 0 ) ) ) return;
		const V3<R> w = m * ( R( 2 ) * cm ) - v;
		const R pF = ggxD( m, ax, ay ) / ( R( 4 ) * av );
		if( !( pF > R( 0 ) ) ) return;
		T.take( beta, cm );
		if( n ) ways.add( ratio( pF * av / areaSeen( w, ax, ay ) * stays( -w, ax, ay ), p1 * went ) );
		// the next facet as the last one, by its chance and not by a draw
		v = -w;
		R c;
		const R q = mirrorTurn( v, wi, ax, ay, c );
		if( q > R( 0 ) ){
			typename Tint::C b = beta;
			T.take( b, c );
			T.add( sum, b, q * toAndOut( w, ax, ay, tau, Li ) / ( R( 1 ) + ways.earlier( ratio( q * areaSeen( v, ax, ay ) / ai, pF ), REACH ) ) );
		}
		if( !goOn( w, ax, ay, tau, g ) ) return;
		p1 = pF;
		went = stays( w, ax, ay );
	}
}
// a bounce: beta takes Fresnel's at every facet; first: its cosine at the first one; n: how many. The first facet by u, v
template< class R, class Tint > MRT_LW bool metalWalk( V3<R> wo, R ax, R ay, R u, R v, const Tint& T, V3<R>& wi, typename Tint::C& beta, R& first, int& n ){
	n = 0;
	first = R( 0 );
	if( !( wo.z > R( 0 ) ) ) return false;
	Rng g;
	g.s = hashR( hashR( hashV( 0x6661636574ULL, wo ), u ), v );
	V3<R> s = wo;
	R tau = way01<R>( g ) / ( R( 1 ) + lambdaV( wo, ax, ay ) );
	const bool on = facetsGoOn( ax, ay );
	while( n < MAX_FACETS ){
		const V3<R> m = facetSeen( s, ax, ay, u, v );
		const R c = dotv( s, m );
		if( !( c > R( 0 ) ) ) return false;
		if( n++ == 0 ) first = c;
		T.take( beta, c );
		wi = m * ( R( 2 ) * c ) - s;
		if( !goOn( wi, ax, ay, tau, g ) ) return true;
		if( !on ) return false;
		s = -wi;
		u = g.uniform<R>();
		v = g.uniform<R>();
	}
	return false;
}
// f cos, all facets
template< class R, class Tint > MRT_LW typename Tint::C metalCos( V3<R> wo, V3<R> wi, R ax, R ay, const Tint& T, Rng& g ){
	typename Tint::C sum = T.one(), one = T.one();
	T.add( sum, one, R( -1 ) );
	if( !( wo.z > R( 0 ) && wi.z > R( 0 ) ) ) return sum;
	R c;
	const R k = mirrorTurn( wo, wi, ax, ay, c );
	if( k > R( 0 ) ){
		const R Lo = lambdaV( wo, ax, ay );
		T.take( one, c );
		T.add( sum, one, k * ( R( 1 ) + Lo ) / ( R( 1 ) + Lo + lambdaV( wi, ax, ay ) ) );
	}
	if( !facetsGoOn( ax, ay ) ) return sum;
	if( bothEnds() ) metalEnds( wo, wi, ax, ay, T, sum, g );
	else metalMore( wo, wi, ax, ay, T, sum, g );
	return sum;
}
// ... of a bare metal: seeded by the two directions, so who asks again gets the same
template< class R, class Tint > MRT_LW typename Tint::C metalCos( V3<R> wo, V3<R> wi, R ax, R ay, const Tint& T ){
	Rng g;
	g.s = hashV( hashV( 0x6d6574616cULL, wo ), wi );
	return metalCos( wo, wi, ax, ay, T, g );
}
// the density for weights
template< class R > MRT_LW R metalPdf( V3<R> wo, V3<R> wi, R ax, R ay ){
	if( !( wo.z > R( 0 ) && wi.z > R( 0 ) ) ) return R( 0 );
	R c;
	const R Lo = lambdaV( wo, ax, ay ), one = mirrorTurn( wo, wi, ax, ay, c ) * ( R( 1 ) + Lo ) / ( R( 1 ) + Lo + lambdaV( wi, ax, ay ) );
	return facetsGoOn( ax, ay ) ? one + restOf( wo, ax, ay ) * wi.z / pi<R>() : one;
}

//////////// a skin that light goes through ////////////
// Directions of one side are in its own frame, up is out: `side` 1 is under the skin, its directions turned round.
// Optics: `V3<R> fresnel( R cosI ) const`, cosI < 0: met from under the skin; eta: the index under it over the one above
template< class R > struct Turn { R g, c; };		// g: the density without Fresnel's part; c: the cosine at the facet, for it
template< class R > MRT_LW R signedCos( int side, R c ){ return side ? -c : c; }

// v on `side` toward w on `to` (each in its side's frame)
template< class R > MRT_LW Turn<R> skinTurn( V3<R> v, int side, V3<R> w, int to, R eta, R ax, R ay ){
	Turn<R> t;
	if( side == to ){ t.g = mirrorTurn( v, w, ax, ay, t.c );  return t; }
	t.g = t.c = R( 0 );
	const R e = side ? R( 1 ) / eta : eta;		// the other side's index over this one's
	const V3<R> o = -w;
	V3<R> m = v + o * e;
	const R l2 = dotv( m, m );
	if( !( l2 > R( 1e-14 ) ) ) return t;
	m = m * ( ( m.z < R( 0 ) ? R( -1 ) : R( 1 ) ) / sqrt( l2 ) );
	const R c = dotv( v, m ), co = dotv( o, m );
	if( !( c > R( 0 ) && co < R( 0 ) ) ) return t;
	t.c = c;
	t.g = c * ggxD( m, ax, ay ) / areaSeen( v, ax, ay ) * ( -co ) / sqr( co + c / e );
	return t;
}
// about the facet m, mirrored or through it; w in the frame of the side it is on after. false: total reflection
template< class R > MRT_LW bool skinWay( V3<R> v, V3<R> m, R c, int side, bool through, R eta, V3<R>& w ){
	if( !through ){ w = m * ( R( 2 ) * c ) - v;  return true; }
	const R e = side ? R( 1 ) / eta : eta, s2 = maxr( R( 0 ), R( 1 ) - c * c ) / ( e * e );
	if( !( s2 < R( 1 ) ) ) return false;
	w = normalizev( v * ( R( 1 ) / e ) - m * ( c / e - sqrt( R( 1 ) - s2 ) ) );
	return true;
}
template< class R > MRT_LW V3<R> ownFrame( V3<R> w, int side ){ return side ? -w : w; }

// f |cos wi| of two facets and more (importance: no index's square)
template< class R, class Optics > MRT_LW_CALL V3<R> skinMore( V3<R> wo, V3<R> wi, R ax, R ay, const Optics& O, Rng& g ){
	V3<R> sum = v3s( R( 0 ) );
	const int so = wo.z < R( 0 ), si = wi.z < R( 0 );
	const V3<R> out = ownFrame( wi, si );
	const R Li = lambdaV( out, ax, ay ), eta = O.eta;
	// from the way out: the last facet, and where the light came to it from (db, on side sb)
	const R b1 = g.uniform<R>(), b2 = g.uniform<R>(), b3 = g.uniform<R>();
	const V3<R> mb = facetSeen( out, ax, ay, b1, b2 );
	const R cb = dotv( out, mb );
	const V3<R> Fb = O.fresnel( signedCos( si, cb ) );
	const R Rb = meanc( Fb );
	const bool thB = b3 >= Rb;
	const int sb = thB ? 1 - si : si;
	V3<R> db, tB = v3s( R( 0 ) );
	R kB = R( 0 );
	const bool back = cb > R( 0 ) && skinWay( out, mb, cb, si, thB, eta, db );
	if( back ){
		kB = areaSeen( out, ax, ay ) / areaSeen( db, ax, ay );
		if( thB ) kB = kB * sqr( si ? eta : R( 1 ) / eta );		// (the index on wi's side over the one before it, squared)
		tB = thB ? ( v3s( R( 1 ) ) - Fb ) * ( R( 1 ) / ( R( 1 ) - Rb ) ) : Fb * ( R( 1 ) / Rb );
	}
	const R pB = back ? skinTurn( out, si, db, sb, eta, ax, ay ).g * ( thB ? R( 1 ) - Rb : Rb ) : R( 0 );
	V3<R> v = ownFrame( wo, so ), beta = v3s( R( 1 ) );
	int side = so;
	R tau = way01<R>( g ) / ( R( 1 ) + lambdaV( v, ax, ay ) );
	for( int k = 0; k < MAX_FACETS; k++ ){
		if( pB > R( 0 ) ){
			const Turn<R> a = skinTurn( v, side, -db, sb, eta, ax, ay );
			if( a.g > R( 0 ) ){
				const V3<R> F = O.fresnel( signedCos( side, a.c ) ), f = sb == side ? F : v3s( R( 1 ) ) - F;
				R t = sb == side ? tau : turned( tau ), T;
				if( sb == si ) T = toAndOut( -db, ax, ay, t, Li );
				else{
					T = toFacet( -db, ax, ay, t, g );
					T = T * outOf( turned( t ), Li );
				}
				sum = sum + mulv( mulv( beta, f ), tB ) * ( a.g * kB * T * power( pB, a.g * meanc( f ) ) );
			}
		}
		const R u1 = g.uniform<R>(), u2 = g.uniform<R>(), u3 = g.uniform<R>();
		const V3<R> m = facetSeen( v, ax, ay, u1, u2 );
		const R c = dotv( v, m );
		if( !( c > R( 0 ) ) ) return sum;
		const V3<R> F = O.fresnel( signedCos( side, c ) );
		const R Rm = meanc( F );
		const bool th = u3 >= Rm;
		V3<R> w;
		if( !skinWay( v, m, c, side, th, eta, w ) ) return sum;
		const int to = th ? 1 - side : side;
		const R ch = th ? R( 1 ) - Rm : Rm, pF = skinTurn( v, side, w, to, eta, ax, ay ).g * ch;
		beta = mulv( beta, th ? v3s( R( 1 ) ) - F : F ) * ( R( 1 ) / ch );
		if( th ) tau = turned( tau );
		side = to;
		// the next facet by its chance (see metalMore)
		v = -w;
		R t = tau, hit = R( 0 ), T;
		if( side == si ) T = toAndOut( w, ax, ay, tau, Li );
		else{ hit = toFacet( w, ax, ay, t, g );  T = hit * outOf( turned( t ), Li ); }
		const Turn<R> q = skinTurn( v, side, out, si, eta, ax, ay );
		if( q.g > R( 0 ) ){
			const V3<R> Fq = O.fresnel( signedCos( side, q.c ) ), f = side == si ? Fq : v3s( R( 1 ) ) - Fq;
			const R back2 = skinTurn( out, si, v, side, eta, ax, ay ).g * meanc( f );
			sum = sum + mulv( beta, f ) * ( q.g * T * power( pF, back2 ) );
		}
		if( side == si ){ if( !goOn( w, ax, ay, tau, g ) ) return sum; }
		else{ if( !( g.uniform<R>() < hit ) ) return sum;  tau = t; }
	}
	return sum;
}
// ... walked from both ends
// v on `side` turned to w on `to`: that density over the one of w turned to v is areaSeen( w ) / areaSeen( v ) times this, the indices' part
template< class R > MRT_LW R skinOver( int side, int to, R eta ){ return side == to ? R( 1 ) : sqr( side ? R( 1 ) / eta : eta ); }
template< class R > struct SkinFromOut { FromOut<R> f;  V3<R> tint;  int side; };		// side: d's; tint: Fresnel's of the ones up to here over the chances taken
template< class R, class Optics > MRT_LW_CALL V3<R> skinEnds( V3<R> wo, V3<R> wi, R ax, R ay, const Optics& O, Rng& g ){
	V3<R> sum = v3s( R( 0 ) );
	const int so = wo.z < R( 0 ), si = wi.z < R( 0 );
	const V3<R> out = ownFrame( wi, si );
	const R Li = lambdaV( out, ax, ay ), ai = areaSeen( out, ax, ay ), eta = O.eta;
	SkinFromOut<R> e[REACH];
	Ways<R> ways;
	ways.none();
	int far = 0;
	{
		V3<R> u = out, tint = v3s( R( 1 ) );
		int side = si;
		R k = R( 1 ), drawn = R( 0 );
		while( far < REACH ){
			const R u1 = g.uniform<R>(), u2 = g.uniform<R>(), u3 = g.uniform<R>();
			const V3<R> m = facetSeen( u, ax, ay, u1, u2 );
			SkinFromOut<R>& f = e[far];
			f.f.c = dotv( u, m );
			if( !( f.f.c > R( 0 ) ) ) break;
			const V3<R> F = O.fresnel( signedCos( side, f.f.c ) );
			const R Rm = meanc( F );
			const bool th = u3 >= Rm;
			if( !skinWay( u, m, f.f.c, side, th, eta, f.f.d ) ) break;
			f.side = th ? 1 - side : side;
			const R ch = th ? R( 1 ) - Rm : Rm, p = skinTurn( u, side, f.f.d, f.side, eta, ax, ay ).g * ch;
			if( !( p > R( 0 ) ) ) break;
			const R over = areaSeen( u, ax, ay ) / areaSeen( f.f.d, ax, ay ) * skinOver( f.side, side, eta );
			tint = mulv( tint, th ? v3s( R( 1 ) ) - F : F ) * ( R( 1 ) / ch );
			f.tint = tint;
			k = k * over;
			f.f.k = k;
			f.f.seen = areaSeen( -f.f.d, ax, ay );
			f.f.p = far ? p * drawn / stays( -f.f.d, ax, ay ) : p;
			ways.after[far] = far ? ratio( p * over, e[far - 1].f.p ) : R( 0 );
			if( ++far == REACH ) break;
			drawn = stays( f.f.d, ax, ay );
			if( !( g.uniform<R>() < drawn ) ) break;
			k = k / drawn;
			u = -f.f.d;
			side = f.side;
		}
	}
	V3<R> v = ownFrame( wo, so ), beta = v3s( R( 1 ) );
	int side = so;
	R tau = way01<R>( g ) / ( R( 1 ) + lambdaV( v, ax, ay ) ), p1 = R( 0 ), went = R( 1 );
	for( int n = 0; n < MAX_FACETS; n++ ){
		const R av = areaSeen( v, ax, ay );
		for( int j = 0; j < far; j++ ){
			const SkinFromOut<R>& f = e[j];
			const Turn<R> a = skinTurn( v, side, -f.f.d, f.side, eta, ax, ay );
			if( !( a.g > R( 0 ) ) ) continue;
			const V3<R> F = O.fresnel( signedCos( side, a.c ) ), fr = f.side == side ? F : v3s( R( 1 ) ) - F;
			const R pa = a.g * meanc( fr );
			const R before = n ? ways.earlier( ratio( pa * av / ( f.f.seen * skinOver( side, f.side, eta ) ) * stays( f.f.d, ax, ay ), p1 * went ), REACH - 1 - j ) : R( 0 );
			R t = f.side == side ? tau : turned( tau ), way = R( 1 );
			for( int i = j; i > 0; i-- ){
				way = way * toFacet( -e[i].f.d, ax, ay, t, g );
				if( e[i].side != e[i - 1].side ) t = turned( t );
			}
			if( e[0].side == si ) way = way * toAndOut( -e[0].f.d, ax, ay, t, Li );
			else{
				way = way * toFacet( -e[0].f.d, ax, ay, t, g );
				way = way * outOf( turned( t ), Li );
			}
			sum = sum + mulv( mulv( beta, fr ), f.tint ) * ( a.g * f.f.k * way / ( R( 1 ) + before + ways.later( ratio( pa, f.f.p ), j ) ) );
		}
		const R u1 = g.uniform<R>(), u2 = g.uniform<R>(), u3 = g.uniform<R>();
		const V3<R> m = facetSeen( v, ax, ay, u1, u2 );
		const R c = dotv( v, m );
		if( !( c > R( 0 ) ) ) return sum;
		const V3<R> F = O.fresnel( signedCos( side, c ) );
		const R Rm = meanc( F );
		const bool th = u3 >= Rm;
		V3<R> w;
		if( !skinWay( v, m, c, side, th, eta, w ) ) return sum;
		const int to = th ? 1 - side : side;
		const R ch = th ? R( 1 ) - Rm : Rm, pF = skinTurn( v, side, w, to, eta, ax, ay ).g * ch;
		if( !( pF > R( 0 ) ) ) return sum;
		beta = mulv( beta, th ? v3s( R( 1 ) ) - F : F ) * ( R( 1 ) / ch );
		if( n ) ways.add( ratio( pF * av / ( areaSeen( w, ax, ay ) * skinOver( side, to, eta ) ) * stays( -w, ax, ay ), p1 * went ) );
		if( th ) tau = turned( tau );
		side = to;
		// the next facet as the last one, by its chance (see metalEnds)
		v = -w;
		R t = tau, hit = R( 0 ), way;
		if( side == si ) way = toAndOut( w, ax, ay, tau, Li );
		else{ hit = toFacet( w, ax, ay, t, g );  way = hit * outOf( turned( t ), Li ); }
		const Turn<R> q = skinTurn( v, side, out, si, eta, ax, ay );
		if( q.g > R( 0 ) ){
			const V3<R> Fq = O.fresnel( signedCos( side, q.c ) ), fr = side == si ? Fq : v3s( R( 1 ) ) - Fq;
			const R back = q.g * meanc( fr ) * areaSeen( v, ax, ay ) / ( ai * skinOver( side, si, eta ) );
			sum = sum + mulv( beta, fr ) * ( q.g * way / ( R( 1 ) + ways.earlier( ratio( back, pF ), REACH ) ) );
		}
		if( side == si ){ if( !goOn( w, ax, ay, tau, g ) ) return sum; }
		else{ if( !( g.uniform<R>() < hit ) ) return sum;  tau = t; }
		p1 = pF;
		went = stays( w, ax, ay );
	}
	return sum;
}
// f |cos wi| of one facet (importance)
template< class R, class Optics > MRT_LW V3<R> skinOne( V3<R> wo, V3<R> wi, R ax, R ay, const Optics& O ){
	const int so = wo.z < R( 0 ), si = wi.z < R( 0 );
	const V3<R> v = ownFrame( wo, so ), out = ownFrame( wi, si );
	const Turn<R> t = skinTurn( v, so, out, si, O.eta, ax, ay );
	if( !( t.g > R( 0 ) ) ) return v3s( R( 0 ) );
	const R Lo = lambdaV( v, ax, ay ), Li = lambdaV( out, ax, ay );
	const V3<R> F = O.fresnel( signedCos( so, t.c ) );
	return so == si ? F * ( t.g * ( R( 1 ) + Lo ) / ( R( 1 ) + Lo + Li ) ) : ( v3s( R( 1 ) ) - F ) * ( t.g * throughBoth( Lo, Li ) );
}

} // namespace lw
} // namespace mrt

#endif
