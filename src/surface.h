//*****************************************************************************
//    file: surface.h
//  author: J. Edward Swan II
// purpose: Surfaces are geometric entities which know how to intersect 
//          themselves with rays.  This is the most basic geometric object 
//          class.
// created: 1-30-2005
//          1-17-2007 Modified to be proper virtual base class (swan)
//
//          A surface has a 'print()' member intead of overloading '<<' because
//          '<<' is a friend function, and therefore is not properly polymorphic
//          with derived classes.
//*****************************************************************************

#ifndef SURFACE_H
#define SURFACE_H

#include <iostream>
#include <vector>
#include "ray.h"
#include "hit.h"
#include "material.h"
#include <gm.h>

class surface_t 
{
public:
  surface_t();              // Constructor
  virtual ~surface_t();     // Destructor

  // What is the name of this surface?
  virtual const char* name() { return "surface"; }

  // Tags that delimit surface block
  virtual const char* begin_tag();
  virtual const char* end_tag();

  virtual void read( std::istream& ins );
  // requires: ins contains the commands that define the surface primitive in
  //           any order, followed by this.end_tag().  ins may contain comment
  //           lines beginning with "#".
  //  ensures: The surface primitive commands are read from ins and the view
  //           fields are set to the appropriate values.  If ins contains
  //           multiple copies of the same command, the values given by the last
  //           command instance take effect.

  virtual surface_t* intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time);
  // requires: length( ray.dir ) != 0, t0 > 0, t1 > 0, t1 > t0
  //  ensures: IFF ray strikes this surface, THEN 
  //           this->hit( ray, t0, t1, hit ) == true, AND
  //           hit contains the relevant information

  virtual void print( std::ostream& os );
  //  ensures: A representation of the surface is printed to os.
  
  virtual gmVector3 getNormal( gmVector3 rt );
  // subclasses should define their own procedure for
  //  calculating the normal.  This will give us the
  //  normal of any surface in a general context

  material* getMaterial( void ){ return &mat; }
  double reach = 1.0;	// mrt-206 (lamp_reach.cc): a glowing one's chance among the lamps, over its share of their power
  // get the surfaces' material

  gmMatrix4* getTimeMatrix( void ){ return &timeTransform; }
  // get the time matrix for this object

  bool movesWithTime( void ){ return changesWithTime || vertexKeys > 1; }
  // true if the object has a time_xform, motion_* keys, or (begin_mesh
  //  motion_file) vertex keys: motion blur
  // vertex keys (begin_mesh motion_file, mesh.h): the shape at K >= 2 equally
  //  spaced times over the shutter, each vertex moving in straight lines between
  //  them; 0 when the shape does not change in the shutter. No time matrices then
  //  (matrixAtTime is the identity): the keys carry the motion
  int numVertexKeys( void ) const { return vertexKeys; }

  gmVector3 objectPoint( gmVector3 p, double time );
  gmVector3 restPoint( gmVector3 p, double time );		// where the point of it that is at p at time was at t = 0
  const gmMatrix4& getObjectFrame( void ) const { return objectFrame; }

  // Motion over the shutter [0,1]: a list of "time matrices" at equally spaced
  //  keys, applied to the object's t = 0 geometry; between two keys the matrix
  //  is blended linearly (so every point moves in a straight line per segment).
  //  Key 0 is the identity. `time_xform` (2007) is two keys {I, T};
  //  `motion_sphere` / `motion_transform` may give many, so turns follow arcs.
  int numTimeKeys( void ){ return changesWithTime ? (int)motion.size() + 1 : 1; }
  gmMatrix4 timeKey( int k ){ return k == 0 ? gmMatrix4::identity() : motion[k-1]; }
  gmMatrix4 matrixAtTime( double time );
  // true for motion_* keys, and a time_xform that turns or stretches: face normals
  //  follow the moved vertices (else they are the t = 0 ones: they do not change)
  bool turnsNormals( void ){ return motionTurns; }
  // the world point p in this object's own frame, in world units: undoes
  //  the time_xform at 'time', then objectFrame (set by each surface's
  //  read(): the sphere's centre, the polygon's transform, the mesh's
  //  rotate/translate). Stipple dots live here, so they stick to the object.

 
protected:
  material mat;
  gmMatrix4 timeTransform;
  bool changesWithTime;
  std::vector<gmMatrix4> motion;	// time matrices of keys 1.. (see above)
  bool motionTurns = false;
  int vertexKeys = 0;		// see numVertexKeys()
  // end of read(): turn time_xform, or the motion_* keys (which win), into `motion`
  void setMotion( const std::vector<gmMatrix4>& keys );
  gmMatrix4 objectFrame = gmMatrix4::identity();	// world -> object (world units)
};

#endif
