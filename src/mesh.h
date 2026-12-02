// *************************************************************************
//    file: mesh.h
// purpose: begin_mesh ... end_mesh: an OBJ file read with tinyobjloader
//          (third_party/tinyobjloader), turned into ONE polygon whose faces
//          are the mesh's triangles, so the BVH / Embree accelerators and the
//          shading see it like any other begin_poly.
//
//   begin_mesh
//     file "../models/aphrodite.obj"   # path relative to the cwd (scenes/); no spaces
//     scale 0.02                       # uniform, applied first
//     rotate 90 0 0                    # degrees about x, then y, then z
//     recenter                         # move the bounding-box centre to the origin
//     translate 0 -1 0                 # applied last
//     smooth 1                         # 1 (default): smooth normals (the file's
//                                      #   vn, else computed); 0: flat faces
//     begin_material ... end_material  # required, as in begin_poly
//   end_mesh
//
// Prints the triangle count, the world bounding box and the load time to stderr.
// A mesh does not support edge lines or time_xform (motion blur).
// *************************************************************************

#ifndef MESH_H
#define MESH_H

#include "surfaces.h"

class meshSurface : public polygon{
	public:
		const char* begin_tag(void){ return "begin_mesh"; }
		const char* end_tag(void){ return "end_mesh"; }
		void read( std::istream& ins );
	private:
		std::vector<gmVector3> cornerNormals;	// 3 per face; planes point into this
};

#endif
