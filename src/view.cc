//*****************************************************************************
//    file: view.cc
// created: 1-29-2005
//  author: J. Edward Swan II
// purpose: Define a view class
//*****************************************************************************

#include "view.h"
#include "input_line.h"

using namespace std;

/*****************************************************************************/
view_t::view_t( void )
{
}
/*****************************************************************************/
view_t::~view_t( void )
{
}
/*****************************************************************************/
void view_t::read( istream& ins )
{
    string cmd;                   // Buffer to hold each command
    bool   seen_end_tag = false;  // Stop reading at end of view block
    bool   seen_coi     = false;  // Must see each command
    bool   seen_eye     = false;
    bool   seen_vwidth  = false;
    bool   seen_aspect  = false;
    bool   seen_xres    = false;
    bool   seen_focal   = false;
    bool   seen_up      = false;

	// set the sampling size to 4 automatically
	n = 4;

	// thin lens off unless the view block asks for it
	aperture = 0; focus_distance = 0; aperture_blades = 0; aperture_rotation = 0;
	lens = LensSettings();
	traced = TracedCameraSettings();
	grains = FilmGrainSettings();
	later.clear();

    // Loop and read until we reach the end of the view construct
    while( !ins.eof() && !seen_end_tag ) 
    {
	ins >> cmd;

	// Skip a comment line; ignore input until end-of-line
	if( cmd == "#" ) { ins.ignore( numeric_limits<int>::max(), '\n' ); }
	// Detect end of the block
	else if( cmd == this->end_tag() ) { seen_end_tag = true; }
	// Read in commands
	else if( cmd == "coi" )    { ins >> coi;          seen_coi = true; }
	else if( cmd == "eye" )    { ins >> eye;          seen_eye = true; }
	else if( cmd == "vwidth" ) { ins >> viewport_u;   seen_vwidth = true; }
	else if( cmd == "aspect" ) { ins >> aspect_ratio; seen_aspect = true; }
	else if( cmd == "xres" )   { ins >> num_x_pixels; seen_xres = true; }
	else if( cmd == "focal" )  { ins >> focal_length; seen_focal = true; }
	else if( cmd == "up" )     { ins >> up;           seen_up = true; }
	else if( cmd == "n" )	   { ins >> n; }
	else if( cmd == "aperture" )          { ins >> aperture; }
	else if( cmd == "focus_distance" )    { ins >> focus_distance; }
	else if( cmd == "aperture_blades" )   { ins >> aperture_blades; }
	else if( cmd == "aperture_rotation" ) { ins >> aperture_rotation; }
	else if( cmd == "motion_view" ) {		// mrt-209 (view.h)
		Key k;
		ins >> k.eye >> k.coi >> k.up >> k.focal >> k.vwidth >> k.focus >> k.aperture;
		if( ins && k.focal > 0.0 && k.vwidth > 0.0 && ( k.coi - k.eye ).length() > 0.0 ) later.push_back( k );
		else cerr << "motion_view: ignored (13 numbers: eye, coi, up, focal, vwidth, focus_distance, aperture)" << endl;
	}
	else if( cmd == "bokeh_cat_eye" )        { ins >> lens.catEye; }
	else if( cmd == "lens_distortion" )      { ins >> lens.distortion; }
	else if( cmd == "chromatic_aberration" ) { ins >> lens.chromatic; }
	else if( cmd == "vignette" )             { ins >> lens.vignette; }
	else if( cmd == "natural_vignette" )     { ins >> lens.naturalVignette; }
	else if( cmd == "film_grain" ) {
		ins >> lens.grain;
		// the size is optional: only a number on the same line
		while( ins.peek() == ' ' || ins.peek() == '\t' ) ins.get();
		if( isdigit( ins.peek() ) || ins.peek() == '.' ) ins >> lens.grainSize;
	}
	// mrt-76: the traced camera and the film (traced_camera.h, film_grains.h)
	else if( cmd == "lens" )        { ins >> traced.lens; }
	else if( cmd == "lens_fstop" )  { ins >> traced.fstop; }
	else if( cmd == "lens_film" )   { ins >> traced.filmWidth; }
	else if( cmd == "lens_units" )  { ins >> traced.mmPerUnit; }
	else if( cmd == "lens_model" ) {
		string v;  ins >> v;
		if( v == "traced" )     traced.model = 0;
		else if( v == "thin" )  traced.model = 1;
		else cerr << "lens_model: traced or thin, not '" << v << "'" << endl;
	}
	else if( cmd == "diffraction" ) {
		string v;  ins >> v;
		if( v == "on" || v == "1" )        traced.diffraction = true;
		else if( v == "off" || v == "0" )  traced.diffraction = false;
		else cerr << "diffraction: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "film_diffraction" ) {
		string v;  ins >> v;
		if( v == "on" || v == "1" )        traced.filmDiffraction = 1;
		else if( v == "off" || v == "0" )  traced.filmDiffraction = 0;
		else cerr << "film_diffraction: on or off, not '" << v << "'" << endl;
	}
	else if( cmd == "film_grains" ) {
		ins >> grains.radius;
		// the spread is optional: only a number on the same line
		while( ins.peek() == ' ' || ins.peek() == '\t' ) ins.get();
		if( isdigit( ins.peek() ) || ins.peek() == '.' ) ins >> grains.spread;
		// mrt-96: `image` (optional, last) develops from the pixel image, as before
		//  mrt-96; without it the camera samples develop the grains they land on
		while( ins.peek() == ' ' || ins.peek() == '\t' ) ins.get();
		if( ins.peek() == 'i' ){
			string w;  ins >> w;
			if( w == "image" ) grains.fromImage = true;
			else cerr << "film_grains: the last word may be 'image', not '" << w << "'" << endl;
		}
	}
	recoverBadNumber( ins, "begin_view", cmd );
    }
    
	// Make sure we've seen every command at least once
    if(!( seen_coi && seen_eye && seen_vwidth && seen_aspect && seen_xres &&
				seen_focal && seen_up )){
		cerr << "Error: did not see a necessary view command in view block!" << endl;
	}

    if( aperture > 0 && focus_distance <= 0 )
	cerr << "Warning: aperture needs a positive focus_distance; rendering a pinhole." << endl, aperture = 0;

    lens.catEye = std::min( std::max( lens.catEye, 0.0 ), 1.0 );
    lens.chromatic = std::min( std::max( lens.chromatic, -0.1 ), 0.1 );
    lens.vignette = std::min( std::max( lens.vignette, 0.0 ), 1.0 );
    lens.naturalVignette = std::min( std::max( lens.naturalVignette, 0.0 ), 1.0 );
    lens.grain = std::max( lens.grain, 0.0 );
    if( traced.mmPerUnit <= 0.0 ) cerr << "lens_units: must be positive; using 1000" << endl, traced.mmPerUnit = 1000.0;
    grains.radius = std::max( grains.radius, 0.0 );
    grains.spread = std::max( grains.spread, 0.0 );

    // Calculate the private parameters that depend on what was read in above
    num_y_pixels = (unsigned)gmRound( num_x_pixels / aspect_ratio );
    // mrt-209: a lens that opens from nothing, or closes to it, is another kind of camera: key 0's is kept
    bool kept = false;
    for( const Key& k : later ) kept |= ( k.aperture > 0.0 ) != ( aperture > 0.0 ) || ( aperture > 0.0 && ( k.focus <= 0.0 || focus_distance <= 0.0 ) );
    if( kept ) cerr << "motion_view: an aperture that goes to or from 0, or has no focus_distance: the block's own are kept" << endl;
    if( kept ) for( Key& k : later ) k.aperture = aperture, k.focus = focus_distance;
    first = { eye, coi, up, focal_length, viewport_u, focus_distance, aperture };
    frame();
}
/*****************************************************************************/
void view_t::setKey( size_t k )
{
    const Key& a = k ? later[k - 1] : first;
    eye = a.eye;  coi = a.coi;  up = a.up;
    focal_length = a.focal;  viewport_u = a.vwidth;  focus_distance = a.focus;  aperture = a.aperture;
    frame();
}
/*****************************************************************************/
void view_t::setLens( double focal, double vwidth, double focus, double open )
{
    focal_length = focal;  viewport_u = vwidth;  focus_distance = focus;  aperture = open;
    frame();
}
/*****************************************************************************/
void view_t::frame( void )
{
    viewport_v = viewport_u / aspect_ratio;
    up.normalize();
    // Calculate u,v,w coordinate frame
    w = -( coi - eye );
    w.normalize();
    u = cross( up, w );
    u.normalize();   // |up x w| = sin(tilt): unnormalised, a tilted camera zoomed in by 1/sin (audit #1)
    v = cross( w, u );
}
/*****************************************************************************/
ostream& operator << ( ostream& os, const view_t& v )
{
    os << "coi: "            << v.coi          << "\n";
    os << "eye: "            << v.eye          << "\n";
    os << "width x height: " << v.viewport_u   << " x " << v.viewport_v << "\n";
    os << "aspect: "         << v.aspect_ratio << "\n";
    os << "xres x yres: "    << v.num_x_pixels << " x " << v.num_y_pixels << "\n";
    os << "focal: "          << v.focal_length << "\n";
    if( v.aperture > 0 )
	os << "aperture: " << v.aperture << "  focus_distance: " << v.focus_distance
	   << "  blades: " << v.aperture_blades << "\n";
    os << "up: "             << v.up           << "\n";
    os << "u,v,w: "          << v.u << v.v << v.w << "\n";
    return os;
}
