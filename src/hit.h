//*****************************************************************************
//    file: hit.h
// created: 1-30-2005
//  author: J. Edward Swan II
// purpose: Hold needed information when a ray hits a surface
//*****************************************************************************

#ifndef HIT_H
#define HIT_H

#include <iostream>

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
		void clearUV( void ){ uvValid = false; tangentValid = false; }

		// the tangent dP/du at the hit (interpolated, not normalised) and the
		//  bitangent's sign: B = sign * cross(N, T) (normal maps; mesh.cc)
		bool hasTangent( void ){ return tangentValid; }
		gmVector3 getTangent( void ){ return tangent; }
		double getTangentSign( void ){ return tangentSign; }
		void setTangent( gmVector3 t, double sign ){ tangent = t; tangentSign = sign; tangentValid = true; }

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
};

#endif
