//*****************************************************************************
//    file: hit.h
// created: 1-30-2005
//  author: J. Edward Swan II
// purpose: Hold needed information when a ray hits a surface
//*****************************************************************************

#ifndef HIT_H
#define HIT_H

#include <iostream>
#include <gmVec3.h>

class plane;

class hit_t 
{
	public:
		double getT( void ){ return t; }
		void setT( double t_val ){ t = t_val; }

		gmVector3 getNormal( void ){ return normal; }
		void setNormal( gmVector3 norm ){ normal = norm; }

		int getHitFaceIndex( void ){ return hitFaceIndex; }
		void setHitFaceIndex( int i ){ hitFaceIndex = i; }

		// texture coordinates at the hit (meshes with OBJ `vt`, mesh.cc): set
		//  by plane::intersect on every hit, so a surface without them clears them
		bool hasUV( void ){ return uvValid; }
		double getU( void ){ return uv_u; }
		double getV( void ){ return uv_v; }
		void setUV( double u, double v ){ uv_u = u; uv_v = v; uvValid = true; }
		void clearUV( void ){ uvValid = false; tangentValid = false; face = NULL; sphereR = 0; fpNormalSet = false; trueNSet = false; }

		// mrt-193: the triangle's own normal where the normal above is blended from its corners
		//  (plane::intersect, intersectAt; the side the blend kept). Unset: the normal is the
		//  surface's own (before any bump: Scene::surfaceAlbedo changes the normal, not this)
		bool hasTrueNormal( void ) const { return trueNSet; }
		gmVector3 getTrueNormal( void ) const { return trueN; }
		void setTrueNormal( const gmVector3& g ){ trueN = g; trueNSet = true; }

		// mrt-194 (material.h): what the material's maps say here; Scene::surfaceAlbedo
		//  sets all three on every call. mapRough: roughness_map's roughness (< 0: no
		//  map); mapSpec: specular_map's factor on the highlight; bumpVar: the variance
		//  of the normal map's slopes that the pixel's footprint averaged away, per
		//  axis (bump_roughness; skin.h)
		double mapRough = -1.0, mapSpec = 1.0, bumpVar = 0.0;

		// the tangent dP/du at the hit (interpolated, not normalised) and the
		//  bitangent's sign: B = sign * cross(N, T) (normal maps; mesh.cc)
		bool hasTangent( void ){ return tangentValid; }
		gmVector3 getTangent( void ){ return tangent; }
		double getTangentSign( void ){ return tangentSign; }
		void setTangent( gmVector3 t, double sign ){ tangent = t; tangentSign = sign; tangentValid = true; }

		// the geometry texture filtering differentiates (texfilter.cc): the
		//  triangle hit (plane::intersect, unmoved triangles: its corners, UVs and
		//  corner normals), or a sphere's centre and radius. Cleared by clearUV().
		const plane* getFace( void ){ return face; }
		void setFace( const plane* f ){ face = f; }
		double getSphereRadius( void ){ return sphereR; }
		gmVector3 getSphereCenter( void ){ return sphereC; }
		void setSphere( const gmVector3& c, double r ){ sphereC = c; sphereR = r; }
		// the footprint's plane normal, kept from the first lookup at this hit
		//  (before relief bends the normal; texfilter::planeNormal)
		bool getFootprintNormal( gmVector3& n ){ if( fpNormalSet ) n = fpNormal; return fpNormalSet; }
		void setFootprintNormal( const gmVector3& n ){ fpNormal = n; fpNormalSet = true; }

	private:
		double t;			// Parametric ray distance where hit occurs
		gmVector3 normal;	// the normal of the surface hit
		int hitFaceIndex;	//	the face that was hit
							//  (for the case of a polygon) 
							//	(this is used for tex mapping)
		bool uvValid = false, tangentValid = false;
		double uv_u = 0, uv_v = 0;
		gmVector3 tangent;
		double tangentSign = 1;
		const plane* face = NULL;
		gmVector3 sphereC;
		double sphereR = 0;
		gmVector3 fpNormal;
		bool fpNormalSet = false;
		gmVector3 trueN;
		bool trueNSet = false;
};

#endif
