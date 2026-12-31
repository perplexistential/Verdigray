# mray --gpu

`mray --gpu` renders the picture (path tracing or Whitted) on an NVIDIA card with OptiX 9 and CUDA. It fills the
same image buffers as the processor does, so denoising, bloom, vignette, grain and the tone map are the same code
after it. Without `make GPU=1` none of this is compiled, and the processor build does not change.

## Build

    make GPU=1 OPTIX_DIR=/path/to/optix-dev [CUDA_DIR=/usr/local/cuda]

- **OptiX headers**: `git clone https://github.com/NVIDIA/optix-dev` (OptiX 9.1). NVIDIA's licence keeps them out of
  this repository. OptiX itself is part of the driver.
- **CUDA**: the toolkit, or only the pip wheels:
  `python3 -m venv v && v/bin/pip install nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-cuda-crt nvidia-cuda-cccl`,
  then `CUDA_DIR=v/lib/python3.*/site-packages/nvidia/cu13`. cudart is linked in, so `mray` needs only the driver to run.
- The build itself needs no card; `--gpu` then says that there is no CUDA device.
- It takes a while and much memory: about 25 minutes with `make -j2` on one desktop PC, and up to 3 GB for each job. Two at a time passed 5 GB,
  one at a time stayed under 4.5 GB. If it is stopped for lack of memory, start it again with `-j1`; it goes on from there.
- **The compiler must not be newer than the driver.** The driver compiles the program that is stored in `mray`, and
  refuses one from a newer compiler ("NvvmIRVersion ... newer than tool"). With a CUDA 13.3 driver, pin every wheel, also
  `nvidia-nvvm`, which pip otherwise takes at its latest version:
  `pip install "nvidia-cuda-nvcc==13.3.*" "nvidia-nvvm==13.3.*" "nvidia-cuda-runtime==13.3.*" "nvidia-cuda-crt==13.3.*" "nvidia-cuda-cccl==13.3.*"`.
- Hair needs Embree here too: it makes the strands.

### WSL2 (Windows 11)

CUDA works through the Windows driver (`/usr/lib/wsl/lib`). OptiX needs one more step: the Windows driver brings only a
loader stub as `libnvoptix.so.1`. The libraries for Linux are in NVIDIA's Linux driver package of the same branch. Unpack it,
install nothing (`sh NVIDIA-Linux-x86_64-VERSION.run -x --target x`), copy these files into a folder of your choice and link
`libnvoptix.so.1` to the first:

    libnvoptix.so.VERSION  libnvidia-rtcore.so.VERSION  libnvidia-gpucomp.so.VERSION
    libnvidia-nvvm.so.VERSION  libnvidia-ptxjitcompiler.so.VERSION  nvoptix.bin

Put that folder on `LD_LIBRARY_PATH`. This worked with a 610.57.01 driver and the 610.57.04 package. What a missing file looks like:

| missing | message |
|---|---|
| libnvoptix | `optixInit() failed`, `LIBRARY_NOT_FOUND` or `ENTRY_SYMBOL_NOT_FOUND` |
| libnvidia-rtcore | "Error initializing RTX library" |
| libnvidia-gpucomp | "NvvmIRVersion ... newer than tool" |

## Run

    cd scenes && ../mray --gpu < ass4_refract.ray > picture.ppm

- **The first run is slow.** The driver compiles the program for your card, which can take many minutes, and once more for
  scenes that need another variant (motion, lamp paths, spectra ...). The result is kept in OptiX's cache on disk, so later
  runs start at once.
- **Some kinds of scene get a program of their own.** What stays the same for a whole picture (no hair, no edge shells; with lamp paths: spectra
  or none, a fire that lamps stand for, fog or volumes behind highlights) is compiled in as constants, which makes the program smaller and faster.
  So the first scene of another kind means another compile. The log names the constants.
  `MRT_GPU_BOUND=0` turns this off: one program for every kind. It is slower (one test scene took 66 s instead of 47), and motion with lamp paths did not
  compile within 14 GB of memory that way.
- Measured on an earlier version of the same programs, with two threads (the most memory the process held):

  | the scene has | compile | memory |
  |---|---|---|
  | none of these | 4 min | 6.7 GB |
  | fog or smoke | 4 min | 6.5 GB |
  | bloom | 4 min | 8.2 GB |
  | spectra | 9 min | 13.5 GB |
  | spectra and fog (one thread) | 10 min | 10.0 GB |
  | hair | 9 min | 9.9 GB |
  | hair and bloom | 7 min | 11.0 GB |
  | motion | 3 min | 5.1 GB |
  | hair and motion | 6 min | 6.9 GB |

  Spectra, hair and motion all together, with lamp paths, did not compile within 14 GB.
- To make a compile shorter, set `MRT_GPU_COMPILE_THREADS=N`: it then runs on N threads. This takes a lot of memory;
  with `MRT_GPU_COMPILE_MB=M` no further thread starts while the process holds more than M megabytes. With
  `MRT_GPU_COMPILE_DIR=DIR` beside it the finished parts are kept in DIR, so a compile that was stopped goes on from there. Delete
  those files when the program or the driver changes.
- **What the card cannot draw is named, never left out in silence.** Look for `gpu: NOT ON THE GPU YET` in the log.
- **The work is cut into short launches**, about 250 ms each, so that a screen on the same card stays usable and Windows does
  not stop the driver. `MRT_GPU_LAUNCH_MS` (50 to 1200) changes that; it does not change the picture.
- With `MRT_GPU_LAUNCH_MS` over 250, what a launch's pixels need on the card (the rays that wait at glass: 480 MiB for 262,144
  pixels) can grow with the launch, up to 8 times as much. The room beyond the first is taken when a launch asks for it, only while
  a sixteenth of the card stays free, and given back where the lamp hits need it.
- Many pictures: `--sequence LIST` and `movie.py --gpu` keep the card's programs loaded between them (not with
  `--ahead`). Long pictures:
  `--pieces N`. Both are in the main README.
- If it stops without a word, `MRT_GPU_TRACE=1` prints each step.

## Building scenes: thin gaps and touching faces

The card counts in single precision, the processor in double.

- A ray starts a tiny step away from the face it leaves, and the step grows with the size of the face: about 1e-4 for a triangle
  400 wide. A gap thinner than that is jumped, so cut a large face into pieces where something thin lies close to it.
- Where faces of two objects lie in one plane, as a glass on a table, the opaque one is hit. This is glass in optical
  contact: its base has no reflection. For glass with air under it, lift it a little.

## Compare the card with the processor

    tools/gpu-sheet.sh OUTDIR scenes/a.ray scenes/b.ray ...

draws each scene both ways with the same seed and samples and writes `OUTDIR/sheet.png` (processor, card, difference x 4) and
`sheet.txt` with the times and two numbers. `bias` is the largest difference after both are blurred to 1/16 size: noise
gives a few levels out of 255, a wrong light or material gives tens. `mean` compares the brightness.

## The code

| file | what |
|---|---|
| `gpu_render.h` | the one call that mray.cc makes |
| `gpu_host.cc` | copies the scene into flat structs, builds the acceleration structures, compiles the programs, runs the launches |
| `programs.cu` | what runs on the card: `tracePath` is path.cc's loop; the `.cuh` files are pieces of it |
| `whitted.cuh` | the Whitted integrator |
| `shared/` | materials, lights, sampling and media, for the card; several files are used by the processor too, so there is one copy of the rule |

The comments speak of feature groups. A is glass, textures and photons; B is hair, thin film and light under the skin; C is
spectra and media (fog, smoke, fire); D is the Whitted integrator, the camera, motion and adaptive sampling.

## Adding a feature

1. **A material**: a `MatKind` (or a flag) and its parameters in `GpuMaterial` (`shared/types.h`), filled in by
   `GpuSceneBuilder::exportMaterial` (`gpu_host.cc`); a `Kind` in `Surface` (`shared/surface.h`, which the processor
   uses too), and what the material says to it in `surfLook` (`shared/bsdf.h`, and `src/surface_look.h` for the processor).
   Never a second version for one tracer only.
2. **A shape**: its own acceleration structure and hit group (see the spheres), an intersection program if OptiX has none
   built in, and a `HIT_*` kind.
3. **The path loop**: `tracePath` in `programs.cu`. Every ray that starts on a surface starts through `leave()`.
4. Draw the feature's scenes with `tools/gpu-sheet.sh` and look at the sheet.
