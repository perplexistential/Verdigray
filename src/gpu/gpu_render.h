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
#include <functional>
#include <memory>
#include <vector>
#include <gm.h>
#include "../traced_camera.h"
#include "../film_grains.h"
#include "../pieces.h"
#include "shared/noise_samples.h"

class Scene;
class GpuSceneBuilder;

// the camera as mray.cc works it out (its Camera), pinhole part
struct GpuCameraIn {
	unsigned  numX, numY;
	double    ru, rv, llu, llv, wr, halfDiag, distortion;
	gmVector3 eye, U, V, W;
	double    aperture;		// > 0: depth of field (thin lens)
	double    focusDist, bladeRot;	// bladeRot in radians (mray.cc cam)
	int       blades;
	double    catEye;
	// mrt-76: the traced lens (camera_optics.h), diffraction, the camera's wavelength
	bool      traced = false, diffract = false, pickLambda = false;
	double    filmScale = 1, diffD = 0;
	// mrt-85: four wavelengths per camera ray, the stars (mray.cc cameraSpectralInit)
	bool      hero = false, stars = false;
	double    kPsf = 0;
	const optics::LensSystem* lens = nullptr;
	const PsfTable* psf = nullptr;
	// mrt-92: veiling glare (mray.cc cameraInit, cameraSpectralInit): the share of camera
	//  samples scattered by the PSF's wings (0: off), the lamps sampled through them
	double    glareF = 0;
	bool      glareNee = false;
	const GlareTable* glare = nullptr;
	// mrt-186: `glare_aimed`
	bool      glareAimed = false;
	const std::vector<double>* psfSums = nullptr;		// mrt-186 (mray.cc psfSums): with diffraction; NULL: none
	bool      lensWide = false;		// mrt-202 (mray.cc): a ray's wavelengths each in the pixel they land in
};

// the scene laid out for the card, by the processor alone (without a word to CUDA). gpuRender takes it, or makes its own
std::shared_ptr<GpuSceneBuilder> gpuLayout( Scene& scene, bool sequence );

struct GpuRenderOptions {
	std::shared_ptr<GpuSceneBuilder> layout;	// of this very scene; null: made now
	std::function<void()> sent;		// called once the card has the scene: its surfaces are not read any more, but by Scene::lampThinFinds
	int      samples = 16;		// per pixel (the scene's n x n)
	uint64_t seed = 1;
	bool     wantAov = false;	// fill albedo / normal for the denoiser
	bool     adaptive = false;	// mray.cc's two passes (BASE_SAMPLES, then refine); needs samples > 4
	uint64_t pilotSeed = 0;		// adaptive: the pilot's seed (mray.cc pilotSeed; independent of seed's samples)
	double   threshold = 0.06;	// thrSample = thrNeighbour
	double   noiseTarget = 0.0;	// > 0: noise-target sampling (mray.cc renderNoiseTarget)
	int      noiseMax = 1024;		//  up to this many samples (a power of 2)
	mrt::noise::Rule noise = { 1 };	// mrt-209: more samples a pass where the picture is noisy; most 1: off
	FilmSamples* filmSamples = nullptr;	// film_grains (mrt-96): filled with the samples by film position
	const pieces::Set* pieces = nullptr;	// mrt-195 (pieces.h): each piece is saved as it is made, those on disk are not made
							//  again, and `image` is read back from all of them. Not with adaptive or noise-target
							//  sampling, film grains or AOVs; lamp paths only merged (mray.cc sees to it)
	bool     warm = false;		// keep the CUDA/OptiX context and pipelines for the next call
							//  (mray --sequence: one process renders a movie's frames)
};

// Renders into image (and the AOVs if wanted); numX * numY entries each, row-major
// as mray's finalImage. Returns false (with a message) if the GPU path cannot run.
bool gpuRender( Scene& scene, const GpuCameraIn& cam, const GpuRenderOptions& opt,
		std::vector<gmVector3>& image, std::vector<gmVector3>& aovAlbedo,
		std::vector<gmVector3>& aovNormal, std::vector<float>& aovInk );

#endif
