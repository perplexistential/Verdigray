// *****************************************************************************
//    file: gpu/gpu_render.h
// purpose: mray --gpu: render the scene's path-traced image on an NVIDIA GPU with
//          OptiX (gpu_host.cc, programs.cu) into mray's own image and AOV buffers,
//          so denoising, bloom, the lens effects and the tone map stay the CPU's code.
//          Built only with `make GPU=1` (MRAY_HAVE_GPU); see gpu/README.md.
// *****************************************************************************

#ifndef MRT_GPU_RENDER_H
#define MRT_GPU_RENDER_H

#include <cstdint>
#include <vector>
#include <gm.h>

class Scene;

// the camera as mray.cc works it out (its Camera), pinhole part
struct GpuCameraIn {
	unsigned  numX, numY;
	double    ru, rv, llu, llv, wr, halfDiag, distortion;
	gmVector3 eye, U, V, W;
	double    aperture;		// > 0: depth of field (thin lens)
	double    focusDist, bladeRot;	// bladeRot in radians (mray.cc cam)
	int       blades;
	double    catEye;
};

struct GpuRenderOptions {
	int      samples = 16;		// per pixel (the scene's n x n)
	uint64_t seed = 1;
	bool     stratify = true;
	bool     wantAov = false;	// fill albedo / normal for the denoiser
	bool     adaptive = false;	// mray.cc's two passes (BASE_SAMPLES, then refine); needs samples > 4
	double   threshold = 0.06;	// thrSample = thrNeighbour
	bool     warm = false;		// keep the CUDA/OptiX context and pipelines for the next call
							//  (mray --sequence: one process renders a movie's frames)
};

// Renders into image (and the AOVs if wanted); numX * numY entries each, row-major
// as mray's finalImage. Returns false (with a message) if the GPU path cannot run.
bool gpuRender( Scene& scene, const GpuCameraIn& cam, const GpuRenderOptions& opt,
		std::vector<gmVector3>& image, std::vector<gmVector3>& aovAlbedo,
		std::vector<gmVector3>& aovNormal, std::vector<float>& aovInk );

#endif
