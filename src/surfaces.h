// *************************************************************************
//    file: surfaces.h
//  author: Alex Morais
// purpose: Sphere class derived of surface.
// created: 1-23-2007
// *************************************************************************

#ifndef SURFACES_H
#define SURFACES_H

#include <iostream>
#include <gm.h>
#include <list>
#include <vector>

using namespace std;

#include "surface.h"

////////////////////////////////////////////////////////////////////////
// a 'sphere' class.  it has a radius and center.
class sphere : public surface_t{
	public:
		// Constructor/Destructor
		sphere();
		~sphere();

		const char* begin_tag(void){ return "begin_sphere"; }
		const char* end_tag(void){ return "end_sphere"; }

		// Other necessities from the base class
		const char* name() { return "sphere"; }
		// Over-ridden virtual funcs
		void read( std::istream& ins );
		surface_t* intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time );
		void print( std::ostream& os );

		double getRadius( void ){ return sphereRadius; }

		gmVector3 getCenter( void ){ return sphereCenter; }
		// where it is at that time of the shutter (its time keys), and how large
		void at( double time, gmVector3& center, double& radius );
	
	protected:
		// mathematical components
		double sphereRadius;
		gmVector3 sphereCenter;

		// surface's material 
		//material mat			(inherited from surface_t)
};
////////////////////////////////////////////////////////////////////////

// list type
typedef vector<gmVector4*> 	vertexPtrList;

////////////////////////////////////////////////////////////////////////
// the side or face of a polygon
class plane{
	public:
		plane();
		~plane();
		gmVector3 getNormal( void ){ return normal; }
		void setNormal(gmVector3 norm){ normal = norm; }

		vertexPtrList* getVertices( void ){ return &vertices; }

		void addVertex( gmVector4* newVertex ){ vertices.push_back(newVertex); }
		void addIndex( int newIndex ){ vertexIndices.push_back(newIndex); }
		bool intersect( ray_t& ray, double t0, double t1, hit_t& hit, bool doTransform, const gmMatrix4& T,
				bool turnNormal = false );
		// a moving mesh triangle (polygon::intersectFace): the same test with the corners
		//  where they are at the ray's time, P[3], and its corner normals there, N[3] (NULL:
		//  flat). The face normal is P's, (P2-P1) x (P0-P1); UVs as intersect's. Tangents
		//  (normal_map) move with the face: by T's 3 x 3 part (a rigid motion), else by the
		//  map that takes the face at rest, P0[3] (key 0), to P (its edges and unit normal)
		bool intersectAt( ray_t& ray, double t0, double t1, hit_t& hit, const gmVector3* P,
				const gmVector3* N, const gmVector3* P0, const gmMatrix4* T );
		int vertexIndex( int i ) const { return vertexIndices[i]; }
		gmVector3 normalAt( const gmMatrix4& T );

		gmVector4 getVertex(int index){ return *(vertices[index]); }
		vector<int> getVertexIndices( void ){ return vertexIndices; }
		int getNumVertices(){ return vertices.size(); }

		// smooth shading (OBJ meshes, mesh.cc): the unit normals at this
		// triangle's three corners. When set, intersect() reports the normal
		// interpolated at the hit point instead of the flat face normal.
		void setCornerNormals( const gmVector3* n ){ cornerNormals = n; }
		// texture coordinates (OBJ `vt`, mesh.cc): u0 v0 u1 v1 u2 v2 at the
		// corners; intersect() reports the hit's UV. Tangents (normal maps):
		// the unit dP/du at the corners and the bitangent's sign.
		void setCornerUVs( const double* uv ){ cornerUVs = uv; }
		void setCornerTangents( const gmVector3* t, double sign ){ cornerTangents = t; tangentSign = sign; }
		// the corner normals, or NULL (mray --gpu reads them; gpu/gpu_host.cc)
		const gmVector3* getCornerNormals( void ) const { return cornerNormals; }
		const double* getCornerUVs( void ) const { return cornerUVs; }
		const gmVector3* getCornerTangents( void ) const { return cornerTangents; }
		double getTangentSign( void ) const { return tangentSign; }
		// corner i (unmoved) and the face normal, for texture filtering (texfilter.cc)
		gmVector3 corner( int i ) const { const gmVector4& v = *vertices[i]; return gmVector3( v[0], v[1], v[2] ); }
		// corner i moved by T, the owner's matrixAtTime (intersect()'s vertex at that time)
		gmVector3 cornerAt( int i, const gmMatrix4& T ) const { const gmVector4 v = T * ( *vertices[i] ); return gmVector3( v[0], v[1], v[2] ); }
		gmVector3 faceNormal( void ) const { return normal; }
	private:
		const gmVector3* cornerNormals = NULL;	// 3 normals, or NULL = flat
		const double* cornerUVs = NULL;			// 6 values, or NULL = none
		const gmVector3* cornerTangents = NULL;	// 3 tangents, or NULL = none
		double tangentSign = 1;
		gmVector3 normal;
		vertexPtrList vertices;
		vector<int> vertexIndices;
};
////////////////////////////////////////////////////////////////////////

// list type
typedef vector<plane> planeList;

////////////////////////////////////////////////////////////////////////
// a 'polygon' class.  it has a radius and center.
class polygon : public surface_t{
	public:
		// Constructor/Destructor
		polygon();
		//polygon( vertexPtrList transformedVerts, planeList planes );
		polygon( vertexPtrList transformedVerts );
		~polygon();

		const char* begin_tag(void){ return "begin_poly"; }
		const char* end_tag(void){ return "end_poly"; }

		// Other necessities from the base class
		const char* name() { return "polygon"; }

		// Over-ridden virtual funcs
		void read( std::istream& ins );
		surface_t* intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time );
		void print( std::ostream& os );

		// returns the vertex list
		vertexPtrList getVertices( void ){ return vertices; }
		int getNumVerts( void ){ return vertices.size(); }
		plane getFace( int faceIndex ){ return polyList[faceIndex]; }
		int getNumFaces( void ){ return polyList.size(); }

		polygon* getEdgePoly( void ){ return edgePoly; }

		// for the accelerators (accel*.cc): one face, without copying it.
		// intersectFace() is intersect() for face f alone (no edge shell);
		// on a hit it also sets the hit's face index.
		plane* getFacePtr( int faceIndex ){ return &polyList[faceIndex]; }
		bool intersectFace( int f, ray_t& ray, double t0, double t1, hit_t& hit, double time );

		// begin_mesh `deforming` (mesh.h): its shape changes from frame to frame of a movie
		bool isDeforming( void ) const { return deforming; }
		// a begin_mesh (mesh.h): its motion (time_xform, motion_transform, motion_file) is
		//  intersected by plane::intersectAt, smooth normals and UVs included
		bool isMesh( void ) const { return mesh; }
		// face f's corner i at vertex key k (numVertexKeys() > 1), and its corner normal there
		//  (smooth faces only)
		gmVector3 keyCorner( int f, int i, int k ) const {
			return keyPos[ (size_t)k * keyStride + polyList[f].vertexIndex( i ) ]; }
		gmVector3 keyCornerNormal( int f, int i, int k ) const {
			return keyNormals[ (size_t)k * normalStride + ( polyList[f].getCornerNormals() - normalBase ) + i ]; }
		// face f where it is at time (the vertex keys blended, or the time matrix applied):
		//  corners P, and corner normals N if the face is smooth (else false)
		bool faceAtTime( int f, double time, gmVector3* P, gmVector3* N, gmVector3* P0, gmMatrix4* T );

	protected:
		bool deforming = false;
		bool mesh = false;
		// vertex keys (surface_t::numVertexKeys, mesh.h motion_file): key k's positions
		//  from keyPos[k * keyStride] (key 0 = vertices); a smooth face's corner normals at
		//  key k from keyNormals[k * normalStride + (its getCornerNormals() - normalBase)]
		std::vector<gmVector3> keyPos, keyNormals;
		size_t keyStride = 0, normalStride = 0;
		const gmVector3* normalBase = NULL;
		vertexPtrList vertices;		// type vector< gmVector4 * >
		planeList polyList;			// list of faces
		gmMatrix4 transformMatrix;	// the transformation matrix
		polygon* edgePoly; 
		
		// surface's material 
		//material mat			(inherited from surface_t)
};
////////////////////////////////////////////////////////////////////////

#endif


