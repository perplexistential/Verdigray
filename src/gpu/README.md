# mray --gpu

`mray --gpu` path-traces the image on an NVIDIA GPU with OptiX 9 and CUDA. It renders
into mray's own image and AOV buffers, so denoising, chromatic aberration, bloom, vignette,
grain and the tone map are the same CPU code as before. Without `make GPU=1` none of
this is compiled, and the CPU build and its images are unchanged.

## Files

| file | what |
|---|---|
| `gpu_render.h` | the one entry point mray.cc calls: `gpuRender( scene, camera, options, image, AOVs )` |
| `gpu_host.cc` | host side: `GpuSceneBuilder` copies the Scene (materials, triangles, spheres, lights, emitters, environment) into flat GPU structs and names every feature it cannot render yet; then the OptiX context, acceleration structures (triangle GAS + built-in sphere GAS under one IAS), pipeline, SBT and the launch loop |
| `programs.cu` | device side, compiled to OptiX-IR and embedded in the binary: `__raygen__render` runs path.cc's whole path loop (a megakernel); the closest-hit programs only return the hit |
| `shared/hd.h` | `MRT_HD` (`__host__ __device__` under nvcc) and the float3 maths |
| `shared/types.h` | the flat structs shared by host and device: `GpuMaterial`, `GpuTriangle`, `GpuSphere`, `GpuLight`, `GpuEmitter`, `GpuEnv`, `GpuCamera`, `LaunchParams` |
| `shared/sampling.h` | sampler.h / path.cc's sample sequences: the same hashed, scrambled Sobol dimensions (`PDIM_*`), xoshiro256** fallback |
| `shared/bsdf.h` | `Bsdf`: **the one material dispatch point** (init / evalF / pdf / sample); GGX (microfacet.h) and the layered plastic/clearcoat/sheen model (principled.h) |
| `shared/lights.h` | lights (scene.h, metal.cc), emitter sampling (path.cc), environment lookup and importance sampling (env.cc) |
| `shared/glass.h` | group A: dielectric Fresnel, `glassScatter` (path.cc's glass branch: reflect or refract, `blur`), Beer, Cauchy IOR and the hero-wavelength pick (spectrum.h's table) |
| `shared/texture.h` | group A: `surfaceAlbedo` (Scene::surfaceAlbedo): legacy `texture` PPMs, UV colour and normal maps (bilinear, wrapped), procedural textures and their bump (procedural_texture.h, the same Perlin table); the relief shadow terminator |
| `shared/groupc_types.h` | group C: the flat structs for spectra (`GpuSpectral`: one float pool holding every curve) and media (`GpuVolume`, `GpuMedia`), kept out of types.h so that file changes by one include and two `LaunchParams` fields |
| `shared/spectral_gpu.h` | group C: spectral.h on the device: `Curve::at`, the reference white, the three-band RGB upsampler, the camera's wavelength and starting throughput, path.cc's `lightAt` (lamp spectra), the fluorescent dye (absorb, re-emission, source wavelength). Every curve is built by the CPU's own code and copied |
| `shared/volume_gpu.h` | group C: volume.cc's bounds and density field (Perlin fBm, turbulence, threshold, flame sheets, tapers, teardrops), the fire's temperature and blackbody glow (spectrum.h's table, copied), Henyey-Greenstein, the fog's box, ratio tracking (`mediaTr`) and delta tracking (`volCollide`) |
| `shared/photon.h` | group A: the caustic map's k-NN cone-filtered irradiance over the balanced kd-tree (photon.h). The photons are traced on the GPU (`__raygen__photons`, a port of Scene::tracePhoton) and the tree is balanced on the host by the CPU's own `CausticMap::build` |

The shared headers compile on the host too, so they can be checked against the CPU's
double-precision code without a GPU (as was done for the sampler, GGX, the layered model
and the environment: the largest relative difference is 5e-4, float rounding; and for
group A's wavelength pick, procedural textures and bump, image sampling and the photon
gather: 1e-4 or less, except `wood`, whose ring fraction jumps at a float/double boundary;
and group C's upsampler (1e-6), dye (re-emission 1e-6, source wavelength 0.01 nm) and volume
fields (sigma_t within 8e-5 of the majorant, the fire's glow 7e-6, on the demo scenes' blocks)).

## What the GPU renders (the core)

`integrator path`: triangles (polygons, OBJ meshes, smooth corner normals) and spheres;
the pinhole camera with lens distortion; next-event estimation with MIS, Russian roulette
and `clamp_indirect` as path.cc; Phong diffuse + highlight + mirror/gloss lobe, metals
(GGX, anisotropic, brushed), soft and glossy plastic with clearcoat and sheen; emission;
point, directional, spot, rectangle and sphere lights; emissive triangles and spheres;
the HDR environment (importance sampled); first-hit albedo / normal AOVs for the denoiser.

Group A (task mrt-61): glass (Fresnel, Beer, `blur`), dispersion (one wavelength per path,
picked at its first dispersive glass, as path.cc), the caustic photon map, image / legacy /
procedural textures, bump and normal maps, the relief terminator; displacement is geometry
made at load time, so it needs nothing here. Known difference: a ray refracted into a
*sphere* — the CPU starts it at the hit point with no offset, so it finds that sphere again
at t ~ 0 or not at all, at random (speckles, and glass that looks see-through:
a4_refract_tex, ass3_original); the GPU offsets the ray and refracts as intended (a CPU
bug, on the effects queue). dispersion_prism's base lay on the table's plane (z-fighting,
decided differently by Embree and OptiX); the scene now lifts it 1 mm. The beam and its
caustic then match; the prism body is still speckled on the CPU only, likely the same
unoffset restart on its faces (not verified). Not done here (review, mrt-61): `checker`
and procedural bump with a large `seed` offset in float (|q| > ~16) may flicker on cell
walls / grain where the CPU's double does not; ramps past 16 stops are cut; the AOV albedo
of a dielectric with `refract_index 0` is its colour (CPU: 1).

Group C (task mrt-63): spectral scenes (a lamp `spectrum`, or a material with
`fluorescence`, `reflectance`, `pigment` or `absorption`): every camera path picks one
wavelength (PSLOT_LAMBDA) and starts as w / pdf x k x W(lambda); RGB colours and F0 are read
as reflectance at that wavelength, lamps by their spectra, `absorption` as Beer per
wavelength in glass, the dye on a Phong (diffuse) surface as path.cc (its light samples at
one source wavelength, the bounce choosing the base or the dye and moving the path's
wavelength), and `clamp_indirect` is scaled by Scene::spectralClampScale. The fog
(`fog density`) and `begin_volume` media (box, sphere, teardrop; noise, flame sheets, fire):
before a ray's surface or light, the fog's free-flight distance (PSLOT_FOG) and each
volume's delta tracking pick where it scatters; there the volume's glow is added (with
`light_proxy`, only where the proxy light cannot stand in), the throughput takes the albedo,
the lights, emitters and sky are sampled with the phase function (fogInScatter) and the
bounce is drawn from Henyey-Greenstein; every shadow ray, from surfaces too, is dimmed by
the fog and ratio-tracked through the volumes. The trackers draw from the sample's own
random stream (the CPU's randDouble), so GPU and CPU volumes agree in expectation, not
bit for bit. Scene fixes made for the sheet (each probed: as written CPU and GPU differ
there; fixed, they agree): the didymium blocks and the water tank sat on the floor's plane
(z-fighting, decided differently by Embree and OptiX; now 1 mm above it, as
dispersion_prism), and the candle's top side ring was inside out and lay on the rim (a dark
line round the rim on the GPU; make_fire.py now spaces the rings up to the rim). A closed
glass mesh resting exactly on another surface is worth avoiding in new scenes.

Sampling: a fixed n x n samples in every pixel (the scene's `n`; no adaptive pass). The
path's own sample dimensions are path.cc's, bit for bit; the sub-pixel position uses its
own stratified dimension.

Everything else prints one line per feature, for example

    gpu: NOT ON THE GPU YET (feature group A): glass (refract_index); drawn with its plain base material

so a gap is visible, never silent. The groups are listed in the task note (mrt-59).

## Adding a feature (a feature-group worker)

1. **Material lobe**: add a `MatKind` (or a flag) and its parameters to `GpuMaterial`
   (`shared/types.h`); fill them in `GpuSceneBuilder::exportMaterial` (`gpu_host.cc`) and
   remove that feature's `note(...)`; add the case to `Bsdf` (`shared/bsdf.h`): `init`,
   `evalF`, `pdf`, `sample`. Port the CPU code into a shared header as `MRT_HD`
   functions rather than writing a second version.
2. **Geometry**: a new primitive gets its own GAS and hit group (see the sphere GAS),
   a custom intersection program if OptiX has no built-in, and a `HIT_*` kind in the payload.
3. **Integrator changes** (volumes, spectral, photons): `tracePath` in `programs.cu`.
4. Check the new shared code on the host against the CPU code, then render the feature's
   scenes with `tools/gpu-sheet.sh` and look at the sheet.

## Build

    make GPU=1 OPTIX_DIR=/path/to/optix-dev [CUDA_DIR=/usr/local/cuda]

- **OptiX headers**: `git clone https://github.com/NVIDIA/optix-dev` (the SDK's headers,
  OptiX 9.1). They are not in this repository (NVIDIA's licence); the OptiX
  implementation itself is part of the driver.
- **CUDA**: the toolkit, or just the pip wheels:
  `python3 -m venv v && v/bin/pip install nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cuda-crt nvidia-cuda-cccl`,
  then `CUDA_DIR=v/lib/python3.*/site-packages/nvidia/cu13`. cudart is linked statically,
  so `mray` needs only the driver at run time.
- It builds on a machine without a GPU (the laptop); `--gpu` then says there is no CUDA device.
- The driver must be at least as new as the CUDA minor version the IR was compiled with
  is supported by (the CUDA 13.x minor-version compatibility covers runtime 13.5 on a 13.3 driver).

### the render PC (RTX 4070, Windows 11 + WSL2)

A separate WSL2 distro, `Ubuntu` (the WSL1 `Ubuntu` distro is left alone). Its setup
script is in the mrt-59 task note: g++, make, embree, imagemagick, the CUDA pip wheels and
optix-dev in `/opt/gpu-env`. CUDA works through the Windows driver (`/usr/lib/wsl/lib`).

**OptiX under WSL2:** the Windows driver ships only a loader stub as `libnvoptix.so.1`
(it exports `dxcore_*`, not `optixQueryFunctionTable`). The Linux OptiX libraries come from
the Linux driver package of the same branch (WSL's user-mode driver is 610.57.01, so
`NVIDIA-Linux-x86_64-610.57.04.run`), extracted only (`sh NVIDIA-...run -x --target x`),
nothing installed. Copy these five into `/opt/gpu-env/lib` and link `libnvoptix.so.1`:

    libnvoptix.so.610.57.04  libnvidia-rtcore.so.610.57.04  libnvidia-gpucomp.so.610.57.04
    libnvidia-nvvm.so.610.57.04  libnvidia-ptxjitcompiler.so.610.57.04  (+ nvoptix.bin)

`. /opt/gpu-env/env.sh` puts them (and OIDN) on `LD_LIBRARY_PATH`. What each missing piece
looks like: no libnvoptix -> `optixInit` `LIBRARY_NOT_FOUND` / `ENTRY_SYMBOL_NOT_FOUND`;
no rtcore -> "Error initializing RTX library"; no gpucomp -> "minor NvvmIRVersion () newer
than tool".

**The compiler must not be newer than the driver:** the driver's OptiX compiles the
embedded OptiX-IR, and rejects IR from a newer NVVM ("NvvmIRVersion ... newer than tool").
the render PC's driver is CUDA 13.3, so its venv pins all of them, including `nvidia-nvvm`, which
pip otherwise pulls at the latest version:
`pip install "nvidia-cuda-nvcc==13.3.*" "nvidia-nvvm==13.3.*" "nvidia-cuda-runtime==13.3.*" "nvidia-cuda-crt==13.3.*" "nvidia-cuda-cccl==13.3.*"`.

**OIDN:** Ubuntu 26.04 has no package; the official release tarball
(`oidn-2.5.1.x86_64.linux.tar.gz`) is in `/opt/gpu-env`, built against with
`CPATH=.../include LIBRARY_PATH=.../lib`.

**Start-up:** `gpu: ... start-up N ms` is the scene export plus CUDA and OptiX start-up;
under WSL2 it is sometimes ~7 s, otherwise ~0.2 s. The first run after a rebuild also
compiles the pipeline (~6 s; cached after).

## The CPU-vs-GPU sheet

    tools/gpu-sheet.sh OUTDIR scenes/a.ray scenes/b.ray ...

renders each scene with the CPU (`--sampling fixed`, the GPU's sampling) and with
`--gpu`, same seed and samples, and writes `OUTDIR/sheet.png` (CPU | GPU | difference x4)
and `sheet.txt` with both wall times and two mismatch numbers: `bias` (the largest
per-channel difference after blurring both to 1/16 size: noise only is a few levels out of
255, a wrong light or BSDF is tens) and the mean-luminance ratio. `CPU=0` / `GPU=0` render
one side only, so the CPU references can come from another machine.
