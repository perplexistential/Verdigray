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
//     crease 30                        # computed normals only: faces that meet at a sharper
//                                      #   angle (degrees) keep a hard edge between them; 180:
//                                      #   none does. 30 is Blender's own default (Smooth by
//                                      #   Angle). Not for a displaced mesh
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
//     shape FILE                       # optional (mrt-195): `file` and every motion_file are
//                                      #   raw points, not OBJ text, and FILE is the raw shape
//                                      #   they were written with: the triangles and texture
//                                      #   coordinates, which stay for a whole shot, while the
//                                      #   points change (raw_mesh.h; `mray --pack-mesh` and
//                                      #   tools/blender/export_verdigray.py --raw write both).
//                                      #   Files that do not belong together, are cut short or
//                                      #   damaged are errors: nothing is rendered
//     motion_file FILE                 # optional, repeatable: motion blur of a bending mesh.
//                                      #   The same mesh (vertex count and faces; only the
//                                      #   positions and normals differ) at the next shutter
//                                      #   key: `file` is the shape at the shutter's opening
//                                      #   (time 0), K - 1 motion_file lines the shapes at
//                                      #   times 1/(K-1), ..., 1, placed by the same scale,
//                                      #   rotate and translate (and key 0's recenter shift).
//                                      #   Each vertex and corner normal moves in a straight
//                                      #   line between keys. Up to 128. A key that does not
//                                      #   match the file drops them all (with a warning)
//     time_xform <4x4>                 # optional: rigid motion blur, the matrix that moves the
//     motion_transform <4x4>           #   placed mesh by the shutter's close (time_xform), or
//                                      #   at the next key (motion_transform, repeatable), as
//                                      #   on spheres and polygons (surface.h); a mesh has no
//                                      #   `transform`, so the matrix applies to the mesh as
//                                      #   placed. Its normals turn with it either way.
//                                      #   Ignored with motion_file
//     begin_material ... end_material  # required, as in begin_poly
//   end_mesh
//
// Motion blur (any of the three): each camera sample has one time in the shutter, and
// every ray of its path (camera, shadow, reflection, refraction, subsurface) meets the mesh
// where it is at that time: plane::intersectAt on the CPU (Embree's motion-blurred
// triangles find the candidates, accel_embree.cc), an OptiX motion GAS (keys) or motion
// transform (matrices) on the GPU. Smooth normals, UVs and tangents follow the triangle; no
// texture-filtering footprint is taken on a moving mesh (as on any moving face). A moving
// mesh is not a caustic caster (material::isMovingMesh: no traced chain or photon on it,
// CPU and GPU alike; the path's own bounces carry its caustics), and, as other moving
// surfaces, not sampled as a light. `displace` is applied to every key.
//
// mray --sequence sets meshSurface::cacheFiles: an OBJ file is then parsed once per
// process (its parse kept, by path, while the file is unchanged, file_stamp.h), so
// the static meshes of a movie are not read again for every frame; `deforming` meshes
// are read each time, and never kept, and a file a frame does not use is let go. A raw
// `shape` is kept by all, `deforming` or not: of a bending mesh only the points are read.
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
// A mesh does not support the 2007 edge lines (edge_width); ink lines (`edge_pixels`,
// mray.cc inkSample) work on meshes.
// *************************************************************************

#ifndef MESH_H
#define MESH_H

#include <memory>
#include "surfaces.h"

int packMesh( const std::string& shapePath, const std::vector<std::string>& files );	// mray --pack-mesh (mesh.cc)

class meshSurface : public polygon{
	public:
		const char* begin_tag(void){ return "begin_mesh"; }
		const char* end_tag(void){ return "end_mesh"; }
		void read( std::istream& ins );
		static bool cacheFiles;		// mray --sequence: keep parsed OBJ files (above)
		static void uses( const std::string& path );	// a mesh kept from the last frame stands on this file (surface_pool.h)
		static void endFrame( void );	// after each frame's scene is read: drop files it did not use
	private:
		void clearFaces( void );
		std::shared_ptr<struct MeshTopology> topology;	// a raw shape's: kept for the next frame's reading (mesh.cc)
		struct { int keys = 0;  bool smooth = false, uv = false, tangents = false; } layout;		// what the faces are laid out for
		std::vector<gmVector3> cornerNormals;	// 3 per face; planes point into this
		std::vector<double> cornerUVs;			// 6 per face (with UVs)
		std::vector<gmVector3> cornerTangents;	// 3 per face (with a normal map)
};

#endif
