// *****************************************************************************
//    file: acoustics.h
// purpose: Geometric room acoustics. Sound is traced through the same scene and
//          accelerator as light, and the room's impulse response is written to
//          a WAV file (mray --impulse-response). Convolving a dry recording with
//          that file gives the recording as heard in the room.
//
// Method (sources: the mrt-58 task note and topics/verdigray-acoustics):
//  - early reflections: image sources up to order K (Allen & Berkley 1979;
//    Borish 1984), with each path checked against the scene by ray casts;
//  - late tail: stochastic ray tracing into a receiver sphere, giving one energy
//    histogram per octave band (Krokstad et al. 1968). Paths the image sources
//    already cover (all bounces specular, order <= K) are not counted twice
//    (Vorlander 1989);
//  - per band: the wall absorption alpha, the scattered share s, and air
//    absorption (ISO 9613-1);
//  - synthesis: each band's histogram shapes noise, and the image sources add
//    impulses. The bands are split with zero-phase low-passes whose
//    differences sum back to exactly the input (Schroder 2011, ch. 5).
//
// Scene syntax (all optional; nothing here changes how an image renders):
//   in a material:  acoustic stone|wood|plaster|carpet|glass|water
//                   acoustic_absorption a125 a250 a500 a1k a2k a4k [a8k]
//                   acoustic_scattering S          (0..1, share reflected diffusely)
//                   (a material without these sounds like plaster)
//   in the scene:   begin_sound_source  position X Y Z  end_sound_source
//                   begin_listener  position X Y Z  [facing X Y Z]  [up X Y Z]
//                                   [mono|stereo]  end_listener   (default stereo, facing -z)
//                   sound_scale M      metres per scene unit (default 1)
//                   sound_air T RH     air temperature (C) and relative humidity (%), default 20 50
// *****************************************************************************

#ifndef ACOUSTICS_H
#define ACOUSTICS_H

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <gmVec3.h>

class Scene;

namespace acoustics {

// octave bands 125 Hz .. 8 kHz
const int NB = 7;
extern const double BAND_HZ[NB];

// a material's acoustic surface: absorption per band and the scattered share
struct Absorption {
	double alpha[NB];
	double scatter;
	Absorption();					// plaster
	// reads one of the material tokens above (cmd already read); false if not one
	bool read( const std::string& cmd, std::istream& ins );
	// the named preset into out; false if there is no such preset
	static bool preset( const std::string& name, Absorption& out );
};

struct Listener {
	gmVector3 position;
	gmVector3 facing = gmVector3( 0, 0, -1 );
	gmVector3 up = gmVector3( 0, 1, 0 );
	bool stereo = true;
};

// the scene's sound: sources, listener, units and air
struct SoundScene {
	std::vector<gmVector3> sources;
	bool hasListener = false;
	Listener listener;
	double metresPerUnit = 1.0;
	double temperatureC = 20.0, humidity = 50.0;
	// reads one of the scene tokens above (cmd already read); false if not one
	bool read( const std::string& cmd, std::istream& ins );
};

struct IROptions {
	std::string path;				// the WAV to write
	long   rays = 40000;			// per source
	double seconds = 0.0;			// longest response; 0 = 8 s, trimmed at -70 dB
	int    order = 3;				// image-source order
	double receiverRadius = 0.0;	// metres; 0 = automatic
	int    rate = 48000;
	int    threads = 1;
	uint64_t seed = 1;
};

// Traces sc's sound and writes opt.path. 0 on success. Needs the scene's
// accelerator to be set. Prints what it found to stderr.
int writeImpulseResponse( Scene& sc, const IROptions& opt );

}

#endif
