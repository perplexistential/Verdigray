//*****************************************************************************
//    file: surface.h
// created: 2-1-2005
//  author: J. Edward Swan II
// purpose: Function stubs for virtual class; these should not be called; they 
//          are just here to make the linker happy.
//*****************************************************************************

#include "surface.h"
#include <algorithm>

using namespace std;

/*****************************************************************************/
surface_t::surface_t( void )
{
    //cout << "surface_t::constructor" << endl;
}
/*****************************************************************************/
surface_t::~surface_t( void )
{
    //cout << "surface_t::destructor" << endl;
}
/*****************************************************************************/
const char* surface_t::begin_tag( void )
{
    //cout << "surface_t::begin_tag" << endl;
    return NULL;
}
/*****************************************************************************/
const char* surface_t::end_tag( void )
{
    //cout << "surface_t::end_tag" << endl;
    return NULL;
}
/*****************************************************************************/
void surface_t::read( std::istream& ins )
{
    //cout << "surface_t::read" << endl;
}
/*****************************************************************************/
surface_t* surface_t::intersect( ray_t& ray, double t0, double t1, hit_t& hit, double time )
{
    //cout << "surface_t::intersect" << endl;
    return NULL;
}
/*****************************************************************************/
void surface_t::print( ostream& os )
{
    //os << "surface_t::print";
}
/*****************************************************************************/
gmVector3 surface_t::getNormal( gmVector3 rt )
{
	gmVector3 normal;

    return normal;
}
/*****************************************************************************/
gmVector3 surface_t::objectPoint( gmVector3 p, double time )
{
  gmVector4 q( p[0], p[1], p[2], 1.0 );
  // the same time_xform the intersectors apply (sphere, polygon)
  if( changesWithTime && time > 0 )
    q = matrixAtTime( time ).inverse() * q;
  q = objectFrame * q;
  return gmVector3( q[0], q[1], q[2] );
}
/*****************************************************************************/
gmMatrix4 surface_t::matrixAtTime( double time )
{
  const int segments = (int)motion.size();
  if( !changesWithTime || segments == 0 )
    return gmMatrix4::identity();
  const double s = time * segments;
  const int i = std::max( 0, std::min( (int)s, segments - 1 ) );
  const double f = s - i;
  return ( f * motion[i] ) + ( 1.0 - f ) * timeKey( i );
}
/*****************************************************************************/
void surface_t::setMotion( const std::vector<gmMatrix4>& keys )
{
  const size_t MAX_KEYS = 128;	// Embree takes at most 129 time steps
  motion.clear();
  motionTurns = false;
  if( !keys.empty() ){
    if( changesWithTime )
      std::cerr << "motion keys given: this object's time_xform is ignored" << std::endl;
    if( keys.size() > MAX_KEYS )
      std::cerr << "more than " << MAX_KEYS << " motion keys: the rest are ignored" << std::endl;
    motion.assign( keys.begin(), keys.begin() + std::min( keys.size(), MAX_KEYS ) );
    changesWithTime = true;
    motionTurns = true;
  }
  else if( changesWithTime )
    motion.push_back( timeTransform );
}
