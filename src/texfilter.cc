// *************************************************************************
//    file: texfilter.cc
// purpose: texture filtering footprints; see texfilter.h
// *************************************************************************

#include "texfilter.h"
#include "surfaces.h"

namespace texfilter {

bool enabled = true;

gmVector3 planeNormal( hit_t& hit, const gmVector3& p ){
	if( const plane* f = hit.getFace() ) return f->faceNormal();
	if( hit.getSphereRadius() > 0 ){
		gmVector3 n = p - hit.getSphereCenter();
		const double l = n.length();
		if( l > 0 ) return n / l;
	}
	// the hit's normal as it was at the first lookup: surfaceAlbedo bumps it before
	//  the mirror / glass bounce takes its footprint (mray --gpu takes it once, before)
	gmVector3 n;
	if( !hit.getFootprintNormal( n ) ){
		n = hit.getNormal();
		hit.setFootprintNormal( n );
	}
	return n;
}

Footprint footprint( const RayDiff& d, const gmVector3& p, const gmVector3& n ){
	Footprint fp;
	const double nx = dot( n, d.dx ), ny = dot( n, d.dy );
	if( nx == 0 || ny == 0 ) return fp;
	const double tx = dot( n, p - d.ox ) / nx, ty = dot( n, p - d.oy ) / ny;
	if( !std::isfinite( tx ) || !std::isfinite( ty ) ) return fp;
	fp.dpdx = d.ox + d.dx * tx - p;
	fp.dpdy = d.oy + d.dy * ty - p;
	fp.valid = std::isfinite( fp.dpdx.lengthSquared() ) && std::isfinite( fp.dpdy.lengthSquared() );
	return fp;
}

// the gradients of the barycentric weights w1, w2 over the triangle's plane
//  (plane::intersect's weights, differentiated: they are affine in p)
static bool baryGradients( const plane* f, gmVector3& g1, gmVector3& g2 ){
	const gmVector3 q0 = f->corner( 0 ), e1 = f->corner( 1 ) - q0, e2 = f->corner( 2 ) - q0;
	const double d11 = dot( e1, e1 ), d12 = dot( e1, e2 ), d22 = dot( e2, e2 ),
				 den = d11 * d22 - d12 * d12;
	// den = (2 x the triangle's area)^2 = d11 d22 sin^2 of the corner's angle. A triangle
	//  with no area has no gradients; the test is against its own edges (as mrt-174's mesh join did
	//  inPlane), so it does not depend on the scene's units. (It was den > 1e-300, and then
	//  a division that gmVector3 refused for den < 1e-10: every triangle under 5 mm^2 in a
	//  scene in metres stopped the render. libgm/gmVec3.h)
	if( !( den > 1e-24 * d11 * d22 ) ) return false;
	g1 = ( e1 * d22 - e2 * d12 ) / den;		// (a division, as before mrt-194: old scenes keep their last bit)
	g2 = ( e2 * d11 - e1 * d12 ) / den;
	return true;
}

bool uvDerivs( hit_t& hit, const Footprint& fp, double& dudx, double& dvdx, double& dudy, double& dvdy ){
	const plane* f = hit.getFace();
	if( !fp.valid || !f || !f->getCornerUVs() ) return false;
	gmVector3 g1, g2;
	if( !baryGradients( f, g1, g2 ) ) return false;
	const double* uv = f->getCornerUVs();
	const gmVector3 gu = g1 * ( uv[2] - uv[0] ) + g2 * ( uv[4] - uv[0] ),
					gv = g1 * ( uv[3] - uv[1] ) + g2 * ( uv[5] - uv[1] );
	dudx = dot( gu, fp.dpdx );  dvdx = dot( gv, fp.dpdx );
	dudy = dot( gu, fp.dpdy );  dvdy = dot( gv, fp.dpdy );
	return true;
}

void normalDerivs( hit_t& hit, const gmVector3& p, const Footprint& fp, gmVector3& dndx, gmVector3& dndy ){
	dndx = dndy = gmVector3( 0, 0, 0 );
	if( !fp.valid ) return;
	const double r = hit.getSphereRadius();
	if( r > 0 ){
		// n = (p - c) / r, and dp lies in the tangent plane
		dndx = fp.dpdx / r;  dndy = fp.dpdy / r;
		return;
	}
	const plane* f = hit.getFace();
	const gmVector3* cn = f ? f->getCornerNormals() : NULL;
	if( !cn ) return;
	gmVector3 g1, g2;
	if( !baryGradients( f, g1, g2 ) ) return;
	const gmVector3 q0 = f->corner( 0 );
	const double w1 = dot( p - q0, g1 ), w2 = dot( p - q0, g2 ), w0 = 1.0 - w1 - w2;
	const gmVector3 sn = cn[0] * w0 + cn[1] * w1 + cn[2] * w2;
	const double len = sn.length();
	if( !( len > 1e-12 ) ) return;
	const gmVector3 nn = sn / len;
	const double s = dot( sn, f->faceNormal() ) < 0 ? -1.0 : 1.0;		// as plane::intersect turns it
	auto d = [&]( const gmVector3& dp ){
		const gmVector3 dsn = ( cn[1] - cn[0] ) * dot( g1, dp ) + ( cn[2] - cn[0] ) * dot( g2, dp );
		return ( dsn - nn * dot( nn, dsn ) ) * ( s / len );
	};
	dndx = d( fp.dpdx );  dndy = d( fp.dpdy );
}

} // namespace texfilter
