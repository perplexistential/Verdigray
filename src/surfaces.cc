// *************************************************************************
//    file: sphere.cc
//  author: Alex Morais
// purpose: Sphere class derived of surface.
// created: 1-23-2007
// *************************************************************************

#include "surfaces.h"
#include "material.h"
#include <gm.h>
#include <math.h>
#include <string.h>
#include <algorithm>
#include "functions.h"
#include "input_line.h"

using namespace std;

///////////// class sphere :: surface_t ////////////////////////////////////
////
///
//
sphere::sphere( void ){}
sphere::~sphere( void ){}

void sphere::read( std::istream& ins ){
	string cmd;                    // Buffer to hold each command
    bool   seen_end_tag  = false;  // Stop reading at end of view block
    bool   seen_position = false;  // Must see each command
	bool   seen_radius   = false;
	bool   seen_mat		 = false;

	vector< pair<gmVector3,double> > keys;	// motion_sphere: centre, radius

	// init the vars
	mat = material();
	timeTransform = gmMatrix4::identity();
	sphereRadius = 0.0;
	sphereCenter = gmVector3();

	// Oh, this is just some boolshit over here
	changesWithTime = false;

    // Loop and read until we reach the end of the view construct
    while( !ins.eof() && !seen_end_tag ) 
    {
		ins >> cmd;
		// Skip a comment line; ignore input until end-of-line		
		if( cmd == "#" ){
			ins.ignore( numeric_limits<int>::max(), '\n' ); 
		}
		// Detect end of the block
		else if( cmd == this->end_tag() ){
			seen_end_tag = true; 
		}
		// Read in commands
		else if( cmd == "position" ){			// center
			ins >> sphereCenter;
			seen_position = true;
		}
		else if( cmd == "radius" ){				// radius
			ins >> sphereRadius;
			seen_radius = true;
		}
		else if( cmd == "begin_material" ){		// material
			// call the material's parsing func.
			material m;
			m.read( ins );
			mat = m;
			seen_mat = true;
		}
		else if( cmd == "time_xform" ){
			ins >> timeTransform;
			changesWithTime = true;
		}
		else if( cmd == "motion_sphere" ){	// x y z r at the next shutter key
			gmVector3 c;
			double r = 0;
			ins >> c >> r;
			if( ins )
				keys.push_back( make_pair( c, r ) );
		}
		recoverBadNumber( ins, "begin_sphere", cmd );
    }

	if(!(seen_end_tag && seen_position && seen_radius && seen_mat)){
		cerr << "Error reading surfaces" << endl;
	}

	// each key as a time matrix: scale about the centre, then move it
	vector<gmMatrix4> mats;
	for( auto& k : keys ){
		double g = sphereRadius != 0 ? k.second / sphereRadius : 1.0;
		mats.push_back( gmMatrix4::translate( k.first[0], k.first[1], k.first[2] )
				* gmMatrix4::scale( g, g, g )
				* gmMatrix4::translate( -sphereCenter[0], -sphereCenter[1], -sphereCenter[2] ) );
	}
	setMotion( mats );

	// object frame (stippling): the centre is the origin
	objectFrame = gmMatrix4::translate( -sphereCenter[0], -sphereCenter[1], -sphereCenter[2] );
}

void sphere::at( double time, gmVector3& center, double& radiusAtT ){
	// if we aren't at t=0 and this sphere has a time_xform specified ...
	// 	...move the sphere ...
	if( changesWithTime && time > 0 ){
		// Calculate the time_xform at time
		gmMatrix4 transAtTime = matrixAtTime( time );

		// Apply the time transformation
		// to the radius
		radiusAtT = transAtTime[0][0] * sphereRadius;

		// to the center of the sphere
		gmVector4 tempCenter = transAtTime * ThreeToFour(&sphereCenter);
		center = FourToThree(&tempCenter);
	}
	// ...otherwise use the usual radius and center
	else{
		radiusAtT = sphereRadius;
		center = sphereCenter;
	}
}

surface_t* sphere::intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time ){

	double radiusAtT,
		   radiusSqrd;
	gmVector3 center;
	at( time, center, radiusAtT );

	//
	// I - Is r.origin inside/outside the sphere//
	/////////////////////////////////////////////
	
	// oc
	gmVector3 oc = ( center - ray.get_origin() );
	double ocLenSqrd = pow( oc.length(), 2 );	// the length of 'oc' squared
	double tempT;
	
	bool bRayOriginOutsideSphere = false;
	
	radiusSqrd = radiusAtT*radiusAtT;
	// Is r.origin inside or outside the sphere?
	//if( ocLenSqrd >= radiusAtT*radiusAtT )
	if( gmFuzGEQ( ocLenSqrd, radiusSqrd ) )
		bRayOriginOutsideSphere = true;
	else if( ocLenSqrd > radiusSqrd )
		bRayOriginOutsideSphere = true;
	
	//
	// II - Determine closest approach//
	///////////////////////////////////

	// tca -> closest approach
	double tca = dot( oc, ray.get_dir_norm() );

	//
	// III - //
	////////

	// if sphereCenter is behind ray.origin
	if( bRayOriginOutsideSphere && tca < 0 ){
		//hit.setT( numeric_limits<double>::infinity() );
		return NULL;	// --> MISS
	}

	//
	// IV //
	///////

	// thc -> halfcord distance
	// The closest approach as a vector, not as r^2 - |oc|^2 + tca^2 (Haines et al. 2019, "Precision Improvements for
	//  Ray/Sphere Intersection", Ray Tracing Gems ch. 7; as the card's sphere test): that difference of two large squares
	//  put a hit from 600 units away inside a ball of 0.6 by more than gmEPSILON, and the ray a mirror sent on met the same
	//  ball again: up to half of the paths lost (mrt-203)
	const gmVector3 off = oc - ray.get_dir_norm() * tca;
	double thcSqrd = radiusSqrd - dot( off, off );

	if( bRayOriginOutsideSphere && thcSqrd < 0 ){
		//hit.setT( numeric_limits<double>::infinity() );
		return NULL;
	}

	//
	// V //
	//////

	if( bRayOriginOutsideSphere )
		tempT = tca - sqrt(thcSqrd);
	else
		tempT = tca + sqrt(thcSqrd);

	// An origin ON the surface (within the fuzz above) counts as outside, so the
	// near root is ~0 < t0. Heading inward (tca > 0) the far side is the hit:
	// without this, a refracted ray leaving a glass sphere's entry point never
	// found its exit (every CPU glass sphere was one interface, no Beer).
	if( bRayOriginOutsideSphere && tempT < t0 && tca > 0 )
		tempT = tca + sqrt(thcSqrd);

	if( (tempT > t1) || (tempT < t0) ){
		return NULL;
	}

	// set the t value
	hit.setT( tempT );
	// calc p from the ray equation
	ray.set_p( tempT );

	// calculate the normal of the sphere
	gmVector3 vec = ray.get_p() - center;
	vec.normalize();
	
	// store the normal in the hit
	hit.setNormal( vec );
	hit.clearUV();
	hit.setSphere( center, radiusAtT );		// texture filtering's curvature (texfilter.cc)

	return (surface_t*)this;
}

void sphere::print( std::ostream& os ){

}


///////////// class plane /////////////////////////////////////////////////
////
///
plane::plane( void ){}
plane::~plane( void ){}

// the normal of the face moved by T, computed as polygon::read() does. (mrt-206: a T that flattens the face to a
//  line or a point leaves it none: then the one at rest. No ray meets such a face, but accel.cc's boxes ask)
gmVector3 plane::normalAt( const gmMatrix4& T ){
	gmVector4 q0 = T * (*(vertices[0])), q1 = T * (*(vertices[1])), q2 = T * (*(vertices[2]));
	gmVector3 p0 = FourToThree( &q0 ), p1 = FourToThree( &q1 ), p2 = FourToThree( &q2 );
	gmVector3 n = cross( (p2 - p1), (p0 - p1) );
	if( !( n.length() > 0.0 ) ) return normal;
	n.normalize();
	return n;
}

// Ray/face test: hit the face's plane, then a 2D even-odd point-in-polygon
// test with the face flattened onto the axis plane its normal is most
// aligned with. No heap allocation: the moved vertices (time_xform) are
// computed on the fly, in the same order and arithmetic as before.
bool plane::intersect(ray_t& ray, double t0, double t1, hit_t& hit, bool doTransform, const gmMatrix4& T,
		bool turnNormal){

	gmVector3 dirNorm = ray.get_dir_norm(),
			  origin = ray.get_origin();

	// a face that turns (motion_transform): its normal at this time
	const gmVector3 normal = turnNormal ? normalAt( T ) : this->normal;

	double denom = dot( dirNorm, normal );
	
	if( gmFuzEQ(denom, 0) ){	
		return false;
	}

	const unsigned numVerts = vertices.size();

	// vertex i at this time (moved by T when the object has a time_xform)
	auto vertAt = [&]( unsigned i ) -> gmVector3 {
		if( doTransform ){
			gmVector4 vert = T * (*(vertices[i]));
			return FourToThree( &vert );
		}
		return FourToThree( vertices[i] );
	};

	gmVector3 p0 = vertAt( 0 );
	double t = dot( (p0 - origin) , normal );
	t = t / denom;

	if( !( t >= t0  && t < t1 ) )
		return false;

	int u, v;
	gmVector3 p = origin + t*dirNorm;
		
	// determine which axis plane to which to flatten the surface
	if( ( gmAbs(normal[2]) > gmAbs(normal[0]) ) && 
			( gmAbs(normal[2]) > gmAbs(normal[1]) ) )
	{
		u = 0;
		v = 1;
	}
	else if( gmAbs(normal[1]) > gmAbs(normal[0]) ){
		u = 0;
		v = 2;
	}
	else{
		u = 1;
		v = 2;
	}

	// Begin the 2D Point-in-Polygon algo //
	// ////////////////////////////////// //
	// (vertices relative to p, in the u,v plane)

	// the first vertex; it is also the wrap-around end of the last edge
	double u0 = p0[u] - p[u],
		   v0 = p0[v] - p[v];

	// initialize the edge counter
	int nc = 0;
	// and the sign holder  ( nsh = vb1)
	double nsh = gmSign( v0 );

	// the previous vertex
	double ua = u0,
		   va = v0;

	// iterate over the edges
	for( unsigned i = 1; i <= numVerts; i++ ){

		// the endpoint coords of the current edge
		// (wrap the first and last vertex for the final edge)
		double ub, vb;
		if( i == numVerts ){
			ub = u0;
			vb = v0;
		}
		else{
			gmVector3 vert = vertAt( i );
			ub = vert[u] - p[u];
			vb = vert[v] - p[v];
		}

		double sh = nsh;
		nsh = gmSign(vb);

		if( !gmFuzEQ(sh, nsh) ){
			// if the current u coord is > 0 and the previous u coord is > 0...
			if( (ua > 0) &&	(ub > 0) ){
				nc++;		// edge crosses the +u axis
			}
			else if( (ua < 0) && (ub < 0) ){
				// no cross
			}
			else if( (ua - (va * ( (ub-ua) / (vb-va) ))) > 0 ){
				nc++;	// edge crosses the +u axis
			}
		}

		ua = ub;
		va = vb;
	}

	// if the remainder of divison of number of crosses over 2 is not 0
	//  (nc is odd) .... return true(intersection)
	if( (nc % 2) != 0 ){
		ray.set_p(t);
		hit.setT(t);
		hit.clearUV();
		// texture filtering differentiates the UVs and corner normals (texfilter.cc)
		if( ( cornerUVs || cornerNormals ) && numVerts == 3 && !doTransform )
			hit.setFace( this );
		if( cornerUVs && numVerts == 3 && !doTransform ){
			// the same barycentric weights as the normals below
			gmVector3 q1 = FourToThree( vertices[1] ),
					  q2 = FourToThree( vertices[2] );
			gmVector3 e1 = q1 - p0, e2 = q2 - p0, ep = p - p0;
			double d11 = dot(e1,e1), d12 = dot(e1,e2), d22 = dot(e2,e2),
				   dp1 = dot(ep,e1), dp2 = dot(ep,e2),
				   den = d11*d22 - d12*d12;
			if( fabs(den) > 1e-300 ){
				double w1 = ( d22*dp1 - d12*dp2 ) / den,
					   w2 = ( d11*dp2 - d12*dp1 ) / den,
					   w0 = 1.0 - w1 - w2;
				hit.setUV( w0*cornerUVs[0] + w1*cornerUVs[2] + w2*cornerUVs[4],
						   w0*cornerUVs[1] + w1*cornerUVs[3] + w2*cornerUVs[5] );
				if( cornerTangents )
					hit.setTangent( w0*cornerTangents[0] + w1*cornerTangents[1] + w2*cornerTangents[2],
						tangentSign );
			}
		}
		if( cornerNormals && numVerts == 3 && !doTransform ){
			// barycentric weights of p in the triangle, blend the corner normals
			gmVector3 q1 = FourToThree( vertices[1] ),
					  q2 = FourToThree( vertices[2] );
			gmVector3 e1 = q1 - p0, e2 = q2 - p0, ep = p - p0;
			double d11 = dot(e1,e1), d12 = dot(e1,e2), d22 = dot(e2,e2),
				   dp1 = dot(ep,e1), dp2 = dot(ep,e2),
				   den = d11*d22 - d12*d12;
			if( fabs(den) > 1e-300 ){
				double w1 = ( d22*dp1 - d12*dp2 ) / den,
					   w2 = ( d11*dp2 - d12*dp1 ) / den,
					   w0 = 1.0 - w1 - w2;
				gmVector3 sn = w0*cornerNormals[0] + w1*cornerNormals[1] + w2*cornerNormals[2];
				double len = sn.length();
				if( len > 1e-12 ){
					sn = sn * ( 1.0 / len );
					if( dot( sn, normal ) < 0 )		// keep the face's side
						sn = -sn;
					hit.setNormal( sn );
					hit.setTrueNormal( normal );		// mrt-193: glass's side
					return true;
				}
			}
		}
		hit.setNormal( normal );
		return true;
	}

	return false;
}


// A moving mesh triangle at the ray's time (polygon::faceAtTime gave P and N): the
//  plane through P, then the barycentric weights of the hit point, which also blend the
//  corner normals, UVs and tangents. A hair of slack at the edges (-1e-12) so a ray down
//  an edge two triangles share hits one of them despite round-off.
// a tangent moved with its face: the map taking the face at rest (P0's edges e1, e2 and unit
//  normal) to the face at P, applied to t (programs.cu keyedFrame computes its inverse)
static gmVector3 faceMap( const gmVector3* P0, const gmVector3* P, const gmVector3& t ){
	const gmVector3 E1 = P0[1] - P0[0], E2 = P0[2] - P0[0], e1 = P[1] - P[0], e2 = P[2] - P[0];
	gmVector3 N0 = cross( E1, E2 ), n = cross( e1, e2 );
	const double l0 = N0.length(), l = n.length();
	if( !( l0 > 1e-300 && l > 1e-300 ) ) return t;
	N0 = N0 * ( 1.0 / l0 );  n = n * ( 1.0 / l );
	const double det = dot( E1, cross( E2, N0 ) );		// = |E1 x E2|
	const double a = dot( cross( E2, N0 ), t ) / det, b = dot( cross( N0, E1 ), t ) / det, c = dot( N0, t );
	return a * e1 + b * e2 + c * n;
}

bool plane::intersectAt( ray_t& ray, double t0, double t1, hit_t& hit, const gmVector3* P,
		const gmVector3* N, const gmVector3* P0, const gmMatrix4* T ){
	const gmVector3 dirNorm = ray.get_dir_norm(), origin = ray.get_origin();
	gmVector3 n = cross( P[2] - P[1], P[0] - P[1] );		// polygon::read's convention
	const double nl = n.length();
	if( !( nl > 1e-300 ) ) return false;
	n = n * ( 1.0 / nl );
	const double denom = dot( dirNorm, n );
	if( gmFuzEQ( denom, 0 ) ) return false;
	const double t = dot( P[0] - origin, n ) / denom;
	if( !( t >= t0 && t < t1 ) ) return false;
	const gmVector3 p = origin + t * dirNorm;
	const gmVector3 e1 = P[1] - P[0], e2 = P[2] - P[0], ep = p - P[0];
	const double d11 = dot( e1, e1 ), d12 = dot( e1, e2 ), d22 = dot( e2, e2 ),
		dp1 = dot( ep, e1 ), dp2 = dot( ep, e2 ), den = d11 * d22 - d12 * d12;
	if( !( fabs( den ) > 1e-300 ) ) return false;
	const double w1 = ( d22 * dp1 - d12 * dp2 ) / den, w2 = ( d11 * dp2 - d12 * dp1 ) / den,
		w0 = 1.0 - w1 - w2;
	const double slack = -1e-12;
	if( !( w0 >= slack && w1 >= slack && w2 >= slack ) ) return false;
	ray.set_p( t );
	hit.setT( t );
	hit.clearUV();
	// no hit.setFace: texture filtering takes no footprint on a moving face (as the
	//  2007 motion's doTransform; the GPU's TexHit::moved)
	if( cornerUVs ){
		hit.setUV( w0*cornerUVs[0] + w1*cornerUVs[2] + w2*cornerUVs[4],
				   w0*cornerUVs[1] + w1*cornerUVs[3] + w2*cornerUVs[5] );
		if( cornerTangents ){
			gmVector3 tg = w0*cornerTangents[0] + w1*cornerTangents[1] + w2*cornerTangents[2];
			if( T )
				tg = gmVector3( (*T)[0][0]*tg[0] + (*T)[0][1]*tg[1] + (*T)[0][2]*tg[2],
				                (*T)[1][0]*tg[0] + (*T)[1][1]*tg[1] + (*T)[1][2]*tg[2],
				                (*T)[2][0]*tg[0] + (*T)[2][1]*tg[1] + (*T)[2][2]*tg[2] );
			else if( P0 )
				tg = faceMap( P0, P, tg );
			hit.setTangent( tg, tangentSign );
		}
	}
	if( N ){
		gmVector3 sn = w0*N[0] + w1*N[1] + w2*N[2];
		const double len = sn.length();
		if( len > 1e-12 ){
			sn = sn * ( 1.0 / len );
			hit.setNormal( dot( sn, n ) < 0 ? -sn : sn );		// keep the face's side
			hit.setTrueNormal( n );		// mrt-193: glass's side
			return true;
		}
	}
	hit.setNormal( n );
	return true;
}

///////////// class polygon :: surface_t ////////////////////////////////////
////
///
//
polygon::polygon( void ){}

polygon::polygon( vertexPtrList transformedVerts ){//, planeList planes ){

	for( unsigned int v=0; v < transformedVerts.size(); v++)
		vertices.push_back( new gmVector4( *transformedVerts[v] ) );

	//polyList = planes;
	edgePoly = NULL;

	// init the vars
	mat = material();
	timeTransform = gmMatrix4::identity();
	transformMatrix = gmMatrix4::identity();
	edgePoly = NULL;

	changesWithTime = false;
}

// a polygon owns its vertices (its faces point into them) and its edge shell
polygon::~polygon( void ){
	for( gmVector4* v : vertices ) delete v;
	vertices.clear();
	delete edgePoly;
	edgePoly = NULL;
}

void polygon::read( std::istream& ins ){
	string cmd;                    	  // Buffer to hold each command
    bool	seen_end_tag = false;  // Stop reading at end of view block
    int		verts_seen = 0;  	  // Must see each command
	bool	seen_poly = false;
	bool	seen_transform = false;
	bool    seen_mat = false;
	gmVector4* vertex = NULL;
	vector<gmMatrix4> keys;	// motion_transform: the transform at later shutter keys

	// init the vars
	mat = material();
	timeTransform = gmMatrix4::identity();
	transformMatrix = gmMatrix4::identity();
	edgePoly = NULL;

	// Oh, this is just some boolshit over here
	changesWithTime = false;
		
    // Loop and read until we reach the end of the view construct
    while( !ins.eof() && !seen_end_tag ) 
    {
		ins >> cmd;
		// Skip a comment line; ignore input until end-of-line		
		if( cmd == "#" ){
			ins.ignore( numeric_limits<int>::max(), '\n' ); 
		}
		// Detect end of the block
		else if( cmd == this->end_tag() ){
			seen_end_tag = true; 
		}
		// Read in commands
		else if( cmd == "vertex" ){			// a vertex
			vertex = new gmVector4();

			for( int i=0; i < 3; i++ ){
				ins >> (*vertex)[i];
			}

			// put a 1 in the homogeneous coordinate
			(*vertex)[3] = 1.0;

			vertices.push_back(vertex);
			verts_seen++;
		}
		else if( cmd == "poly" ){			// a poly

			// the plane for which we're gathering vertices
			plane* aPlane = new plane();

			char line[1024];
			ins.getline(line, 1024, '\n');
			// a trailing `# comment` is not part of the face (it used to add vertex 0
			//  once per word: atoi of a word is 0), and tabs separate indices as spaces do
			if( char* hash = strchr( line, '#' ) ) *hash = '\0';

			// access the first token
			char* token = strtok(line, " \t\r");
			while( true )
			{
				// 
				gmVector4* vertPtr = NULL;
				int vertIndex;

				if( token )
					vertIndex = atoi(token);
				else
					break;

				// get a pointer to the index-th vertex of
				//  this poly's list.
				if(vertIndex >= verts_seen){
					cerr << "error: bad vert index. continuing without this poly" << endl;
					delete aPlane;
					aPlane = NULL;
					ins.ignore( numeric_limits<int>::max(), '\n' );
					break;
				}

				vertPtr = vertices[vertIndex];
				aPlane->addVertex(vertPtr);
				aPlane->addIndex(vertIndex);

				// access the next token of the last str input
				token = strtok(NULL, " \t\r");
			}

			// 
			if(aPlane){
				polyList.push_back(*aPlane);
				seen_poly = true;
				delete aPlane;
			}
		}
		else if( cmd == "transform" ){		// transformation matrix
			ins >> transformMatrix;
			seen_transform = true;
		}
		else if( cmd == "time_xform" ){
			ins >> timeTransform;
			changesWithTime = true;
		}
		else if( cmd == "motion_transform" ){	// like transform, at the next shutter key
			gmMatrix4 M;
			ins >> M;
			if( ins )
				keys.push_back( M );
		}
		else if( cmd == "begin_material" ){		// material
			// call the material's parsing func.
			material m;
			m.read( ins );
			mat = m;
			seen_mat = true;
		}
		recoverBadNumber( ins, "begin_poly", cmd );
    }

	if(!(seen_end_tag && ( verts_seen > 2 ) && seen_poly && seen_transform && seen_mat)){
		cerr << "Error reading begin_poly: missing" << ( seen_end_tag ? "" : " end_poly" )
			 << ( verts_seen > 2 ? "" : " vertex(>=3)" ) << ( seen_poly ? "" : " poly" )
			 << ( seen_transform ? "" : " transform" ) << ( seen_mat ? "" : " begin_material" )
			 << "; the polygon is dropped" << endl;
		return;
	}

	// object frame (stippling): undo the transform, then scale back to world
	//  units by its mean scale factor (cube root of |det|)
	{
		double det = transformMatrix.determinant();
		if( fabs( det ) > 1e-12 ){
			double k = cbrt( fabs( det ) );
			objectFrame = gmMatrix4::scale( k, k, k ) * transformMatrix.inverse();
		}
		else
			objectFrame = gmMatrix4::identity();
	}

	// each key as a time matrix over the transformed (t = 0) vertices
	if( !keys.empty() && fabs( transformMatrix.determinant() ) <= 1e-12 ){
		cerr << "begin_poly: motion_transform ignored (the transform is singular)" << endl;
		keys.clear();
	}
	for( auto& M : keys )
		M = M * transformMatrix.inverse();
	setMotion( keys );

	// apply the transformation to the vertices
	vertexPtrList::iterator vertexIter;
	for( vertexIter = vertices.begin();
			vertexIter != vertices.end();
			vertexIter++ )
	{
		gmVector4* vertex = (*vertexIter);
		*vertex = transformMatrix * (*vertex);
	}

	// calc face normals
	planeList::iterator planeIter;
	for( planeIter = polyList.begin();
			planeIter != polyList.end();
			planeIter++ )
	{
		// make 3d vectors out of the 4d vertices
		plane aPlane = (*planeIter);
		vertexPtrList vertices = *(aPlane.getVertices());
		gmVector3 p0 = FourToThree( vertices[0] ),
				  p1 = FourToThree( vertices[1] ),
				  p2 = FourToThree( vertices[2] );

		// normal = (p2-p1) x (p0-p1)
		gmVector3 normal = cross( (p2 - p1), (p0 - p1) );
		normal.normalize();
		(*planeIter).setNormal( normal );
	}

	// if this poly has edges, make an edge poly from this poly
	if( mat.hasEdges() ){

		// instantiate an edge poly
		edgePoly = new polygon( vertices); //, polyList );
		// get the edge width for calculating the new vertices
		double edgeWidth = mat.getEdgeThickness();

		// set the edge color
		edgePoly->mat.setColor( mat.getEdgeColor() );

		// loop over the planes in *this* poly, 
		//  ultimately translating the vertices in the edge poly
		for( unsigned int i=0; i < polyList.size(); i++ ){

			// get the current face of *this* poly
			plane currFace = polyList[i];
			gmVector3 norm = currFace.getNormal();
			gmVector4 currFaceNormal = ThreeToFour( &norm );
			
			plane* aPlane = new plane();
			vector<int> faceVertIndices = currFace.getVertexIndices();

			// loop over the edge poly's vertices
			for( int v=0; v < currFace.getNumVertices(); v++ ){

				// calculate the edge poly's scaled-up vertex
				(*(edgePoly->vertices[ faceVertIndices[v] ])) += edgeWidth*currFaceNormal;
				aPlane->addVertex( edgePoly->vertices[ faceVertIndices[v] ] );
				aPlane->addIndex( v );
			}

			edgePoly->polyList.push_back(*aPlane);
			delete aPlane;
		}

		// calc face normals of the edge poly's faces
		
		for( int n=0; n < (int)edgePoly->polyList.size(); n++ ){
			// make 3d vectors out of the 4d vertices
			plane aPlane = edgePoly->polyList[n];
			vertexPtrList vertices = *(aPlane.getVertices());
			gmVector3 p0 = FourToThree( vertices[0] ),
					  p1 = FourToThree( vertices[1] ),
					  p2 = FourToThree( vertices[2] );

			// normal = (p2-p1) x (p0-p1)
			gmVector3 normal = cross( (p2 - p1), (p0 - p1) );
			normal.normalize();

			// set the normal
			edgePoly->polyList[n].setNormal( normal );
		}
		if( motionTurns ){
			edgePoly->motion = motion;
			edgePoly->motionTurns = true;
			edgePoly->changesWithTime = true;
		}
	}	
}

// the 3 x 3 part's cofactor matrix times n (programs.cu cofactorTimes): a normal moved by
//  T, as the cross product of T's moved edges, unnormalised
static gmVector3 cofactorTimes( const gmMatrix4& T, const gmVector3& n ){
	const gmVector3 r0( T[0][0], T[0][1], T[0][2] ), r1( T[1][0], T[1][1], T[1][2] ), r2( T[2][0], T[2][1], T[2][2] );
	return gmVector3( dot( cross( r1, r2 ), n ), dot( cross( r2, r0 ), n ), dot( cross( r0, r1 ), n ) );
}

bool polygon::faceAtTime( int f, double time, gmVector3* P, gmVector3* N, gmVector3* P0, gmMatrix4* T ){
	const plane& face = polyList[f];
	const gmVector3* cn = face.getCornerNormals();
	if( vertexKeys > 1 ){
		// surface_t::matrixAtTime's blend, per vertex
		const int segments = vertexKeys - 1;
		const double s = time * segments;
		const int i = std::max( 0, std::min( (int)s, segments - 1 ) );
		const double fr = s - i;
		for( int c = 0; c < 3; c++ ){
			const size_t v = face.vertexIndex( c );
			P[c] = fr * keyPos[ (i + 1) * keyStride + v ] + ( 1.0 - fr ) * keyPos[ i * keyStride + v ];
			P0[c] = keyPos[v];
		}
		if( !cn ) return false;
		const size_t o = cn - normalBase;
		for( int c = 0; c < 3; c++ )
			N[c] = fr * keyNormals[ (i + 1) * normalStride + o + c ] + ( 1.0 - fr ) * keyNormals[ i * normalStride + o + c ];
		return true;
	}
	*T = matrixAtTime( time );
	for( int c = 0; c < 3; c++ ) P[c] = face.cornerAt( c, *T );
	if( !cn ) return false;
	for( int c = 0; c < 3; c++ ) N[c] = cofactorTimes( *T, cn[c] );
	return true;
}

surface_t* polygon::intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time){

	bool intersected = false,
		 doTransform = false;
	gmMatrix4 transAtTime;

	if( mesh && movesWithTime() ){		// a moving mesh: its faces at this time (no edge shell)
		for( unsigned f = 0; f < polyList.size(); f++ )
			if( intersectFace( (int)f, ray, t0, t1, hit, time ) ){
				intersected = true;
				t1 = hit.getT();
			}
		return intersected ? (surface_t*)this : NULL;
	}

	if( changesWithTime && time > 0 ){
		// Calculate the time_xform at time
		transAtTime = matrixAtTime( time );
		doTransform = true;
	}

	// iterate over the faces of this polygon
	//planeList::iterator polyIter;
	//for(polyIter = polyList.begin();
	for(unsigned poly = 0;
			poly != polyList.size();
			poly++)
	{
		// call the intersect function
		if( (polyList[poly]).intersect(ray, t0, t1, hit, doTransform, transAtTime,
					doTransform && motionTurns) ){
			intersected = true;

			t1 = hit.getT();
			hit.setHitFaceIndex(poly);
		}
	}

	if( intersected ){
		return (surface_t*)this;
	}
	else if( mat.hasEdges() && (edgePoly != NULL) ){
		//cerr << " checking edge poly ";

		surface_t* retObj = edgePoly->intersect(ray, t0, t1, hit, time);

		if( retObj != NULL ){
			//cerr << "returning the edge" << endl;
			return (surface_t*)edgePoly;
		}
	}

 
	return NULL;
}

bool polygon::intersectFace( int f, ray_t& ray, double t0, double t1, hit_t& hit, double time ){

	bool doTransform = false;
	gmMatrix4 transAtTime;

	if( mesh && movesWithTime() ){
		gmVector3 P[3], N[3], P0[3];
		gmMatrix4 T;
		const bool smooth = faceAtTime( f, time, P, N, P0, &T );
		const bool keyed = vertexKeys > 1;
		if( !polyList[f].intersectAt( ray, t0, t1, hit, P, smooth ? N : NULL, keyed ? P0 : NULL, keyed ? NULL : &T ) )
			return false;
		hit.setHitFaceIndex( f );
		return true;
	}

	// the same time_xform as intersect()
	if( changesWithTime && time > 0 ){
		transAtTime = matrixAtTime( time );
		doTransform = true;
	}

	if( polyList[f].intersect(ray, t0, t1, hit, doTransform, transAtTime,
			doTransform && motionTurns) ){
		hit.setHitFaceIndex(f);
		return true;
	}
	return false;
}

void polygon::print( std::ostream& os ){
	
}



