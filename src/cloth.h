// *****************************************************************************
//    file: cloth.h
// purpose: mrt-194: a thin sheet of cloth for path mode: one surface with no
//          inside, matt on both sides, that lets part of the light through to
//          the far side (a hung bed sheet glows with the sun behind it; where it
//          is doubled, the light has two sheets to cross and it is darker).
//
//   cloth F        F in 0..1: the share of the light the sheet scatters that
//                  leaves on the far side. `color` (texture, texture_map) is all
//                  the light it scatters, both sides together.
//
// The model: two Lambertian lobes, one on each side of the sheet,
//     f = S (1 - F) / pi   toward the side the light came from
//     f = S F / pi         toward the other side
// S the colour. This is OpenPBR 1.1.2's "thin-walled mode" for the subsurface
// (f_R = S (1 - g) / 2 f+, f_T = S (1 + g) / 2 f-, E_R + E_T = S <= 1; Cycles'
// bsdf_thin_subsurface_setup does the same), with F = (1 + g) / 2; pbrt-v4's
// DiffuseTransmissionBxDF with R = S (1 - F), T = S F; Pixar's "lampshade" lobe
// (Hery, Villemin, Ling 2017, section 2.1). The side is picked by F and the
// direction is cosine-weighted about that side's normal, so the bounce's weight
// is S (pbrt's Sample_f). Energy is kept for any F: what is reflected and what
// goes through add up to S. It is reciprocal. Both sides are the same.
//
// Measured, for a white closed plain-weave cloth (Kotey, Wright, Collins 2009,
// Table 2, normal incidence, solar-weighted): reflectance 0.56, transmittance
// 0.43, of which 0.01 straight through the gaps: color 0.99 0.99 0.99, cloth 0.43.
//
//
// Limits: no light goes straight through the gaps between the yarns (0.01 of it
// for that cloth; an open weave or a sheer has far more: not modelled, so shadow
// rays stop at the sheet and its shadow has no clear part); no highlight and no
// fuzz (`specular`, `sheen` are ignored: Kotey found no specular reflection);
// both lobes are Lambertian at every angle (the measured transmittance falls off
// toward grazing: Kotey Eq. 9 to 14); a doubled hem is two sheets in the model,
// the renderer does not thicken one; Whitted draws it as a plain matt surface.
// Since mrt-207 it is a kind of gpu/shared/surface.h, SHEET: the true face
// tells the sides, the normal only how much light, and lamp paths are joined, kept
// and go on from either side.
// With `lamp_paths off` light that passed solid glass from a point, spot or directional light does not reach cloth but by bounces (the
// caustic map and the traced chains are read by matt and highlight lobes only).
// On the card a ray starts 256 float steps off the face (programs.cu leave: 0.24 mm at 8 units from the origin, 2 mm at 64 to 128):
// a doubled hem's two faces must be further apart than that.
// *****************************************************************************

#ifndef CLOTH_H
#define CLOTH_H

#include <iostream>
#include <string>

struct cloth_params {
	bool on = false;
	double through = 0.0;		// F

	bool read( const std::string& cmd, std::istream& ins ){
		if( cmd != "cloth" ) return false;
		double f = -1.0;
		ins >> f;
		if( !ins || f < 0.0 || f > 1.0 ){
			std::cerr << "material: 'cloth F' needs the share of the scattered light that goes through, 0..1; ignored" << std::endl;
			if( ins.fail() && !ins.eof() ) ins.clear();
			return true;
		}
		through = f;  on = true;
		return true;
	}
};

#endif
