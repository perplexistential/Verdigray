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
//     displace FILE AMOUNT             # optional: move the surface along its normal
//                                      #   by (height - 0.5) x AMOUNT world units,
//                                      #   height = the image's red channel 0..1 at
//                                      #   the vertex's UV (x the material's uv_scale);
//                                      #   needs OBJ `vt`. Done once, at load.
//     subdivide N                      # with displace: split every triangle into 4,
//                                      #   N times (default 6), so the relief has
//                                      #   vertices to move; normals then recomputed
//     deforming                        # optional: the file changes from frame to frame
//                                      #   of a movie (a skinned character exported per
//                                      #   frame, tools/blender/export_verdigray.py
//                                      #   --animation). mray --gpu --sequence keeps it in
//                                      #   its own acceleration structure, rebuilt each
//                                      #   frame, while everything else stays built; on the
//                                      #   CPU it only keeps the file out of the cache below
//     begin_material ... end_material  # required, as in begin_poly
//   end_mesh
//
// mray --sequence sets meshSurface::cacheFiles: an OBJ file is then parsed once per
// process (its parse kept, by path, while the file's size and time stay the same), so
// the static meshes of a movie are not read again for every frame; `deforming` meshes
// are read each time, and never kept, and a file a frame does not use is let go.
//
// With OBJ texture coordinates (`vt`) the faces carry UVs for the material's
// texture_map / normal_map (material.h); a normal map also gets a tangent per
// corner: the face's dP/du (Lengyel's method), summed over the faces sharing a
// vertex and its UV, then made orthogonal to the corner normal, with the
// bitangent's sign per face. That is the MikkTSpace idea (Mikkelsen 2008,
// "Simulation of wrinkled surfaces revisited", mikktspace.com) without its
// splitting and angle weighting, so a map baked by MikkTSpace on a curved,
// low-poly mesh can show small seams here.
//
// Prints the triangle count, the world bounding box and the load time to stderr.
// A mesh does not support the 2007 edge lines (edge_width) or time_xform (motion
// blur); ink lines (`edge_pixels`, mray.cc inkSample) work on meshes.
// *************************************************************************

#ifndef MESH_H
#define MESH_H

#include "surfaces.h"

class meshSurface : public polygon{
	public:
		const char* begin_tag(void){ return "begin_mesh"; }
		const char* end_tag(void){ return "end_mesh"; }
		void read( std::istream& ins );
		static bool cacheFiles;		// mray --sequence: keep parsed OBJ files (above)
		static void endFrame( void );	// after each frame's scene is read: drop files it did not use
	private:
		std::vector<gmVector3> cornerNormals;	// 3 per face; planes point into this
		std::vector<double> cornerUVs;			// 6 per face (with UVs)
		std::vector<gmVector3> cornerTangents;	// 3 per face (with a normal map)
};

#endif
