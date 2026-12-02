# MoRayTracer

A small C++ ray tracer written in 2007 for an Advanced Computer Graphics course, built on J. Edward Swan II's course framework and the `libgm` graphics-math library. It started as spheres and polygons and ended as a non-photorealistic renderer that draws ray-traced **copperplate engravings**.

![copperplate engraving of the desert scene](docs/gallery/images/cp_desert_2.png)

## Build and render

Needs `g++` (C++17) and `make`. ImageMagick (`magick`) is used to convert the output to PNG. [Embree 4](https://www.embree.org/) is optional (Fedora: `sudo dnf install embree-devel`): `make` finds it and says so in its first line of output; without it the build still works and uses the built-in BVH.

```sh
make                              # builds ./mray
./render.sh scenes/ass4_refract.ray   # writes out/ass4_refract.png
```

`./render.sh scene.ray [out.png] [threads]`. Or by hand, from inside `scenes/` (the textures are found relative to the current directory):

```sh
cd scenes && ../mray [threads] < desert_1.ray > desert_1.ppm   # P3 .ppm, bottom row first
```

**Render the showcase:** `make gallery-render` renders the scenes listed in `gallery-scenes.txt` (edit it to change them) with default settings.
PNGs and a thumbnail contact sheet `index.html` land in `renders/<date>/` (git-ignored, on disk); it prints one line per scene and the index path.
Scenes that fail to parse or exceed `SCENE_TIMEOUT` (default 600 s) are listed under Failures.

`./mray` reads one scene on stdin and writes a `.ppm` to stdout, with progress on stderr.

| Flag | |
|---|---|
| `--threads N` | worker threads (default: one per hardware thread) |
| `--seed S` | random seed. The same seed gives the same image for any thread count |
| `--sampling fixed` | take the scene's full `n` x `n` samples in every pixel, as the original did. The default is `adaptive` |
| `--threshold T` | adaptive: colour difference (0 to 1, default 0.06) that triggers full sampling |
| `--accel A` | `brute`, `bvh` or `embree`: how rays find what they hit (below) |

The default build is `-O3 -march=native -flto`, tuned to the machine it is built on. For a portable binary: `make CXXFLAGS=-O2 LDFLAGS=`.

`--accel brute|bvh|embree` picks how rays find the surface they hit (default `embree`, or `bvh` when built without Embree):

| `--accel` | What |
|---|---|
| `brute` | the original loop: every ray tests every object (kept for comparison) |
| `bvh` | our own bounding volume hierarchy (SAH build, `src/accel_bvh.cc`) |
| `embree` | Intel Embree 4 (`src/accel_embree.cc`) |

All three give the same image. `scenes/heavy_field.ray` (about 4000 polygons) shows the difference.

## Features

- Spheres and polygons, Phong shading, point and directional lights, shadows
- Mirror reflection, glossy reflection, refraction through dielectrics (Shirley)
- Stochastic super-sampling (`n` x `n` jittered samples per pixel, `n` set in the view block). Adaptive: 4 samples per pixel first, the full `n` x `n` only where samples or neighbouring pixels differ
- Motion blur: per-ray time and `time_xform` object motion
- Texture-mapped spheres (`.ppm` textures)
- Tone shading and silhouette edges
- Ray-traced **copperplate engraving** hatching (`begin_hatch` / `begin_lamina` blocks)
- BVH / Embree ray acceleration (`--accel`)
- Multi-threaded rendering (16x16 pixel tiles on a work queue across all cores; per-thread random numbers, so renders are reproducible with `--seed`)

The scene format is plain text; see `scenes/ass4_refract.ray` (engraving) and `scenes/desert_1.ray` for annotated examples. Copperplate parameters: `hf`/`hb` set the line thickness, and each lamina has `a` (spacing), `e` (plane coefficients), `c` and `d` (weights).

## Layout

| Path | What |
|---|---|
| `src/` | the ray tracer; `src/libgm/` is the vector/matrix library |
| `scenes/` | `.ray` scene files and the `.ppm` textures they use |
| `docs/gallery/` | **[the gallery](docs/gallery/README.md)**: every render from the project, by topic |
| `docs/final-paper-ray_traced_copperplate_engravings.pdf` | the final paper |
| `docs/presentation/` | the final presentation and multi-threading timings |
| `docs/references/`, `docs/notes/` | Leister's copper-plates paper, the refraction algorithm, the 20-hour render log |

## History

Branch `imported` is the repository exactly as it was first uploaded (code, archives and ~150 images in one tree). `main` is the cleaned version. Nothing was dropped: the archives and older code were unpacked, compared, and the newest version of each feature carried into `main`.
