// *****************************************************************************
//    file: gpu/shared/cam_now.h
// purpose: What the motion programs (MRT_MESH_KEYS) read of a camera that moves while the shutter
//          is open (mrt-209): its shutter keys, and a moving traced lens at LENS_TIMES times.
//          cam_now.cuh reads them; gpu_host.cc fills them from Scene::camMotion.
// *****************************************************************************

#ifndef MRT_GPU_CAM_NOW_H
#define MRT_GPU_CAM_NOW_H

#include "cam_motion.h"
#include "../../camera_optics.h"

namespace mrt {

typedef cammotion::Pose<float3, float> GpuCamPose;

// A traced lens that refocuses or zooms: the whole glass at the middle of each of LENS_TIMES even parts of the
//  shutter, and the numbers of the camera that go with it. (The CPU mixes the two keys' glass for every sample:
//  CamMotion::lensAt. Here that would be 3 kB a ray. The eye and the axes are the ray's own time's on both.)
enum { LENS_TIMES = 256 };
struct GpuLensNow {
	optics::LensSystem lens;
	float llu, llv, ru, rv, wr, halfDiag, filmScale, kPsf;
	float gain, dens;			// lamp.h LensCam's
};

struct GpuCamMotion {
	int n;						// shutter keys; 0: the camera stands still
	const GpuCamPose* keys;
	const GpuLensNow* lenses;	// LENS_TIMES of them; NULL: the glass does not change
};

} // namespace mrt

#endif
