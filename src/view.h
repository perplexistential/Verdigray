//*****************************************************************************
//    file: view.h
// created: 1-29-2005
//  author: J. Edward Swan II
// purpose: Define a view class
//*****************************************************************************

#ifndef VIEW_H
#define VIEW_H

#include <iostream>
#include <gmVec3.h>
#include "lens.h"
#include "traced_camera.h"
#include "film_grains.h"

class view_t 
{
public:
  view_t();                // Constructor
  ~view_t();               // Destructor

  void read( std::istream& ins );
  // requires: ins contains the view commands in any order: "coi, eye, vwidth, 
  //           aspect, xres, focal, up", followed by "end_view".  ins may contain
  //           comment lines beginning with "#".
  //  ensures: The commands are read from ins and the view fields are set to the
  //           appropriate values.  If ins contains multiple copies of the same 
  //           command, the values given by the last command instance take effect.

  friend std::ostream& operator << ( std::ostream& os, const view_t& );
  //  ensures: A representation of the view is printed to os.

  // Tags that delimit a view block
  const char* begin_tag() { return "begin_view"; }
  const char* end_tag()   { return "end_view"; }

  // some added accessors
  unsigned getNumYPixels( void ){ return num_y_pixels; }
  unsigned getNumXPixels( void ){ return num_x_pixels; }
  double getFocalLength( void ){ return focal_length; }
  double getVPv( void ){ return viewport_v; }
  double getVPu( void ){ return viewport_u; }
  gmVector3 getVectorU( void ){ return u; }
  gmVector3 getVectorV( void ){ return v; }
  gmVector3 getVectorW( void ){ return w; }
  gmVector3 getEye( void ){ return eye; }
  gmVector3 getCoi( void ){ return coi; }
  int getSamplingSize( void ){ return n; }
  bool hasSamplingSize( void ){ return nGiven; }	// the view says `n`
  double getAspectRatio( void ){ return aspect_ratio; }
  // thin lens (optional; aperture 0 = pinhole)
  double getAperture( void ){ return aperture; }
  double getFocusDistance( void ){ return focus_distance; }
  int getApertureBlades( void ){ return aperture_blades; }
  double getApertureRotation( void ){ return aperture_rotation; }
  // lens character (lens.h)
  const LensSettings& getLens( void ){ return lens; }
  // the traced camera and the film (mrt-76; traced_camera.h, film_grains.h)
  const TracedCameraSettings& getTraced( void ){ return traced; }
  const FilmGrainSettings& getFilmGrains( void ){ return grains; }

private:
  // Parameters calculated from public items
  gmVector3 u,v,w;         // Viewing frame; a right-handed Cartesian coord frame.
                           // u = width, v = height, w = points backward from coi
  double    viewport_v;    // Viewport height
  unsigned  num_y_pixels;  // Num vertical pixels

  // Parameters read in from view block
  gmVector3 coi;           // Center of interest: where are we looking
  gmVector3 eye;           // Eye point: where is our eye?
  double    viewport_u;    // Viewport width
  double    aspect_ratio;  // Aspect ratio = width / height
  unsigned  num_x_pixels;  // Num horizontal pixels
  double    focal_length;  // Distance from eye to near clipping plane
  gmVector3 up;            // Approximate viewport up vector
  int n;				   // the sampling length
  bool nGiven = false;
  double    aperture;      // lens radius (world units); 0 = pinhole
  double    focus_distance;// distance from eye to the plane that is in focus, along the view axis
  int       aperture_blades; // 0 = round lens, >= 3 = regular polygon with this many sides
  double    aperture_rotation; // polygon rotation, degrees
  LensSettings lens;           // cat's-eye bokeh, distortion, colour, vignette, grain
  TracedCameraSettings traced; // lens, lens_fstop, lens_film, lens_units, diffraction
  FilmGrainSettings grains;    // film_grains

};

#endif
