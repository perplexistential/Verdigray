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

The shared headers compile on the host too, so they can be checked against the CPU's
double-precision code without a GPU (as was done for the sampler, GGX, the layered model
and the environment: the largest relative difference is 5e-4, float rounding).

## What the GPU renders (the core)

`integrator path`: triangles (polygons, OBJ meshes, smooth corner normals) and spheres;
the pinhole camera with lens distortion; next-event estimation with MIS, Russian roulette
and `clamp_indirect` as path.cc; Phong diffuse + highlight + mirror/gloss lobe, metals
(GGX, anisotropic, brushed), soft and glossy plastic with clearcoat and sheen; emission;
point, directional, spot, rectangle and sphere lights; emissive triangles and spheres;
the HDR environment (importance sampled); first-hit albedo / normal AOVs for the denoiser.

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
(it exports `dxcore_*`, not `optixQueryFunctionTable`), plus `nvoptix.bin` in the driver
store. The Linux OptiX library itself, `libnvoptix.so.<version>`, comes from the Linux
driver package of the same branch (`NVIDIA-Linux-x86_64-<ver>.run -x`, extract only,
nothing installed); put it in a directory inside the distro as `libnvoptix.so.1` and run
with that directory on `LD_LIBRARY_PATH`. Without it, `mray --gpu` stops at
`optixInit()` with `OPTIX_ERROR_LIBRARY_NOT_FOUND` / `ENTRY_SYMBOL_NOT_FOUND`.

## The CPU-vs-GPU sheet

    tools/gpu-sheet.sh OUTDIR scenes/a.ray scenes/b.ray ...

renders each scene with the CPU (`--sampling fixed`, the GPU's sampling) and with
`--gpu`, same seed and samples, and writes `OUTDIR/sheet.png` (CPU | GPU | difference x4)
and `sheet.txt` with both wall times and two mismatch numbers: `bias` (the largest
per-channel difference after blurring both to 1/16 size: noise only is a few levels out of
255, a wrong light or BSDF is tens) and the mean-luminance ratio. `CPU=0` / `GPU=0` render
one side only, so the CPU references can come from another machine.
