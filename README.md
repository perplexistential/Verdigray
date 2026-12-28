# Verdigray

*Formerly MoRayTracer.*

Verdigray is my C++ ray tracer. I wrote it in 2007 for a grad-school Advanced Computer Graphics course, on J. Edward Swan II's course framework and the `libgm` graphics-math library, and it ended that year drawing ray-traced **copperplate engravings**. In 2026 I rebuilt it: it still draws those engravings, and it now also has a path tracer with spectral light, hair, fire and smoke, a lens with its own character, movies, an exporter from Blender and room acoustics. It runs on the processor or on an NVIDIA graphics card. The point of it is making art.

[![Dave's eye: a veined eyeball floating by a framed mirror, a green pyramid with a glare above it and a rainbow on a polished stone floor](docs/notes/daves_eye_4k.png)](docs/notes/daves_eye_4k.png)

*A 4K still of Dave's eye ([`scenes/daves_eye_showcase.ray`](scenes/daves_eye_showcase.ray)). I use it to show off path tracing under a studio HDRI, a glass cornea, subsurface scattering, clearcoat and soft plastic, thin-film iridescence, a prism's rainbow, a bumped stone floor, bloom and glare, depth of field with hexagonal bokeh, vignetting, film grain and chromatic aberration.*

**[Wiki](https://github.com/perplexistential/Verdigray/wiki)** · **[Features, one page each](https://github.com/perplexistential/Verdigray/wiki/Features)** · **[Showcase video](https://github.com/perplexistential/Verdigray/wiki/video/daves_eye_showcase_1080p.mp4)** (1080p, 10 s, 23 MB; the link downloads it, and the [wiki home](https://github.com/perplexistential/Verdigray/wiki) shows a looping preview) · [2007 gallery](docs/gallery/README.md)

## Build

```sh
make                                    # builds ./mray
./render.sh scenes/ass4_refract.ray     # writes out/ass4_refract.png
```

| Dependency | Needed for |
|---|---|
| `g++` (C++17) and `make` | the build |
| ImageMagick (`magick`) | PNG output: `render.sh`, movies, the demo sheets |
| [Embree 4](https://www.embree.org/) (optional; Fedora: `embree-devel`) | faster ray queries, and **hair** |
| [Open Image Denoise 2](https://www.openimagedenoise.org/) (optional; Fedora: `oidn-devel`) | `--denoise` |
| [CUDA](https://developer.nvidia.com/cuda-toolkit) and the [OptiX 9 SDK](https://developer.nvidia.com/rtx/ray-tracing/optix) (optional; an NVIDIA card) | `--gpu` |
| `python3` | `movie.py` and the `scenes/make_*.py` scene writers |
| `ffmpeg` | movies, the showcase encodes, hearing a room |
| `curl`, `md5sum`, `unzip` | the fetch targets below |

`make` says in its first lines whether it found Embree and Open Image Denoise. Without Embree it uses my own BVH. [stb_image](third_party/stb), [tinyobjloader](third_party/tinyobjloader) and [meshoptimizer](third_party/meshoptimizer) are included in `third_party/`.

The default build is tuned to the CPU it is built on (`-O3 -march=native -flto`). For a portable binary: `make CXXFLAGS=-O2 LDFLAGS=`. Also: `make EMBREE=0`, `make OIDN=0`, `make debug`, `make clean`.

For an NVIDIA card: `make GPU=1 OPTIX_DIR=/path/to/optix` (and `CUDA_DIR=...`), then add `--gpu`. Hair still needs Embree there, which makes the strands. How it works: [src/gpu/README.md](src/gpu/README.md).

**Assets that are fetched, not committed** (sources and licences in [models/README.md](models/README.md)):

```sh
make fetch-hdri       # two CC0 HDR environment maps from Poly Haven; many path-traced scenes use them
make fetch-textures   # CC0 brick and bark texture sets from Poly Haven; the surface-relief scenes
make fetch-models     # the Aphrodite marble bust scan; the bust scenes
```

## The `mray` command line

`mray` reads one scene on stdin and writes a `.ppm` to stdout (P3, bottom row first), with progress on stderr. Run it from `scenes/`, because textures, meshes and maps are found relative to the current directory:

```sh
cd scenes && ../mray < desert_1.ray > desert_1.ppm && magick desert_1.ppm -flip desert_1.png
```

`./render.sh scene.ray [out.png] [threads]` does the same from anywhere in the repo; put extra flags in `MRAY_FLAGS`, for example `MRAY_FLAGS="--denoise --seed 7"`.

| Flag | What it does |
|---|---|
| `--threads N` | worker threads (default: one per hardware thread). A bare number as the first argument means the same |
| `--seed S` | random seed (default 1). The same seed gives the same image for any thread count |
| `--sampling fixed\|adaptive` | `fixed` (default) takes the full `n` x `n` samples in every pixel; `adaptive` takes them only where 4 trial samples disagree and 4 elsewhere, which is quicker on flat pictures but can leave dark specks in shade |
| `--threshold T` | adaptive sampling: the colour difference (0 to 1, default 0.06) that triggers full sampling |
| `--noise-samples on\|off\|M[,GRAIN]` | more camera samples where the picture is noisy (default `on`, which is `8,0.03`; a scene says `noise_samples off`): in each of the `n` x `n` passes a pixel takes 1 to `M`, by how much the light around it still jumps from pass to pass, until its grain is about `GRAIN` of its light. The picture's light stays right on average, and the same `n` takes longer. Needs `integrator path`; takes the place of a scene's `sampling adaptive` |
| `--stratify on\|off` | stratify lens, area-light and subsurface samples over each pixel's samples (default `on`) |
| `--accel brute\|bvh\|embree` | how rays find what they hit (also written `--accel=NAME`). `embree` is the default, `bvh` (mine) when built without Embree, `brute` tests every object. All three give the same image |
| `--denoise` | run Open Image Denoise on the image (a scene can ask with `denoise on`). In a build without it, `--denoise` stops with an error; `denoise on` renders undenoised, with a warning |
| `--no-denoise` | don't denoise, whatever the scene says |
| `--integrator whitted\|path` | `path` (default) is the path tracer; `whitted` is the original ray tracer. Overrides the scene |
| `--max-bounces N` | path: cut paths after N diffuse and glossy bounces, which loses light (default -1: no limit, paths end by Russian roulette). Overrides the scene |
| `--clamp-indirect X` | path: cap on light found after the first hit (default 0 = off; a cap removes light). Overrides the scene |
| `--tonemap none\|aces\|agx` | tone curve (default `none`). Overrides the scene |
| `--exposure EV` | exposure in stops. Overrides the scene |
| `--bloom S\|eye` | veiling glare, traced: the share of the camera's light that scatters, 0 to 1 (default 0 = off; `eye`: a human eye's share). Overrides the scene |
| `--glare-sky on\|off` | with `--bloom`: look for the bright places of the sky picture too, a sun above all, not for the lamps alone (default off) |
| `--bloom-image` | instead: bloom laid over the finished picture; the next two flags belong to it |
| `--bloom-radius R` | with `--bloom-image`: its widest blur, as a fraction of the image width (default 0.08). Overrides the scene |
| `--bloom-threshold T` | with `--bloom-image`: luminance above which pixels glow (default 1). Overrides the scene |
| `--glare S` | stars around bright points, traced by diffraction at the lens opening (default 0 = off; the view needs a lens or an `aperture`). Overrides the scene |
| `--glare-image` | instead: streaks laid over the finished picture; the next flag belongs to it |
| `--glare-streaks 4\|6\|8` | with `--glare-image`: number of streaks (default 6). Overrides the scene |
| `--lens-model traced\|thin` | `traced` (default): a view with the thin-lens or image-space lens words (`aperture`, `chromatic_aberration`, `vignette`, `natural_vignette`, `lens_distortion`, `bokeh_cat_eye`) and no `lens` is shot through a real lens (`dgauss50`, `wide22` or `tele250`, or the rectilinear ultra-wide `wide14` past a 38° half-diagonal field; the `fisheye10` fisheye only as `lens fisheye10`, scaled to the view's field, aperture and focus); `thin` keeps the old shortcuts, the same image as before byte for byte. Overrides the scene (`lens_model`) |
| `--texture-filter on\|off` | filter image and solid textures over each pixel's footprint (default `on`); `off` point samples them, the same image as before byte for byte. Overrides the scene (`texture_filter off`) |
| `--grain-frame N` | which frame the `film_grain` is drawn for, with `--seed` (`movie.py` passes it) |
| `--gpu` | render on an NVIDIA card (needs `make GPU=1`) |
| `--sequence LIST` | many pictures in one process ([below](#many-pictures-of-one-scene)) |
| `--caustics traced\|photons` | how focused light is found: `traced` (default) or the older photon map. Overrides the scene |
| `--lamp-paths on\|off` | path: trace light from the lamps too (default `on`). Overrides the scene |
| `--lamp-paths-each N` | how many lamp paths for each camera sample (default 8) |
| `--merge X\|off` | radius, in pixels, within which lamp paths are gathered behind glass and in mirrors (default 2) |
| `--lamp-images on\|off` | path: look on purpose for lamps seen through glass or mirrored in it (default `on`) |
| `--lamp-lens on\|off`, `--lens-lamps on\|off` | path, with a lens: join the light from the lamps to the film through the lens; find blurred lamps from their side (both default `on`) |
| `--glow-along-ray on\|off`, `--aim-at-glow on\|off` | path: add up a flame's light along the ray (default `on`); send rays at flames on purpose (default `off`) |
| `--spectral-lanes 1\|4` | wavelengths a path carries in a scene with spectra (default 4) |
| `--film-diffraction on\|off` | lay the lens's diffraction pattern over the finished picture (default `off`) |
| `--noise-target T`, `--max-samples M` | sample each pixel until its noise is under T, at most M samples. Not with lamp paths: `mray` then stops with an error |
| `--relief bump\|displace` | make a texture's `bump` real geometry (default `displace`) or only tilt the shading. Overrides the scene |
| `--linear-out F.pfm`, `--develop F.pfm` | save the picture before the tone curve; make a finished picture from such a file without rendering |
| `--pack-mesh` | turn OBJ files into raw numbers, which load faster ([below](#many-pictures-of-one-scene)) |
| `--merge-limit X` | how much one gathered lamp path may count (default 25) |
| `--second-look on\|off` | gather lamp paths one surface further on as well: for things seen in glass or a mirror that are lit by a wall or a ceiling, which has its light from a lamp behind glass (default off). Not with fog, volumes or spectra |
| `--frost-merged on\|off` | gather lamp paths at rough glass as well, where it is seen through clear glass: for a prism or a block with a frosted side (default off) |
| `--impulse-response OUT.wav` | trace the scene's **sound** instead of its light: write the room's impulse response, no image |
| `--ir-rays N` | impulse response: rays per sound source (default 40000) |
| `--ir-seconds S` | impulse response: longest response (default 0 = up to 8 s, trimmed at -70 dB) |
| `--ir-order K` | impulse response: image-source order for early reflections, 0 to 8 (default 3) |
| `--ir-radius M` | impulse response: receiver radius in metres (default 0 = automatic, 0.3 m) |

**The switches of the wiki's pictures.** Many newer parts of the light method are still off by default. The pictures drawn for the wiki at the end of December 2026 have them on, with fixed sampling and no denoiser:

```sh
--sampling fixed --no-denoise --noise-samples off --lamp-images on --lamp-learn on --merge-limit 6 \
--matt-worked on --gloss-facets on --blur-facets on --facets-both-ends on --matt-lives on --long-lives on \
--relief-mirror on --relief-glass on --relief-wax on --relief-panes on --stand-in-lamps on --moving-lamps on --lamps-pass on \
--fog-rays on --near-all on --near-mirror on --eye-fog on --hair-tips on --far-hair on --flat-found on --thin-moves on \
--lamp-lanes on --even-sets on --top-lane on --rainbow-lanes on --film-lanes on --cloth-dye on --glare-lanes on --lens-lanes on --diffract-lanes on
```

In plain words: the lamps' paths learn where they are needed and also work at bumpy surfaces, in fog, from moving lamps and in scenes with spectra (the last line); rough and coated surfaces keep the light that bounces between their tiny facets; paths that still carry light are not ended by chance; hair is closed at its tips. Some pictures have a flag of their own beside these. The soap bubbles have `--glare-sky on`, or the sun in the sky picture leaves bright dots beside it. The prism on the books has `--lamp-images off --frost-merged on`, or its frosted ends leave bright dots inside the glass.

## Features

Each name links to its wiki page: pictures, how it works, and for most of them the scene-file words. Two integrators matter here: `whitted`, the original (`integrator whitted` in the scene), and `path`, the default (`integrator path` in the scene), which most of the 2026 light and material effects need.

### Engraving and drawn looks

- [Copperplate engraving](https://github.com/perplexistential/Verdigray/wiki/Feature-Copperplate-engraving): the picture as engraved lines, thick in the dark and thin in the light (`begin_hatch`; [parameters below](#copperplate-parameters)).
- [Leister check and fixes](https://github.com/perplexistential/Verdigray/wiki/Feature-Leister-check-and-fixes): the engraving checked against Leister's paper, four deviations fixed, cross-hatching working.
- [Copper colours](https://github.com/perplexistential/Verdigray/wiki/Feature-Copper-colours): ink and paper in any colour, from verdigris to sepia (`ink_color`, `paper_color`, `paper_mix`).
- [Stippling](https://github.com/perplexistential/Verdigray/wiki/Feature-Stippling): tone drawn as ink dots that stay put on the object (`begin_stipple`).
- [Tone shading](https://github.com/perplexistential/Verdigray/wiki/Feature-Tone-shading): a cool-to-warm illustration look.
- [Silhouette edges](https://github.com/perplexistential/Verdigray/wiki/Feature-Silhouette-edges): an ink outline around each shape (`edge_width`, `edge_color`), found by rays per camera sample; `edge_style 2007` keeps the original sphere test and polygon shell.
- [Cel shading and ink lines](https://github.com/perplexistential/Verdigray/wiki/Feature-Cel-shading-and-ink-lines): the 2007 tone shading in a few flat bands, and ink lines of a set width in pixels on any shape, meshes too: silhouettes, creases and where objects meet; both integrators, CPU and GPU (`tone_bands`, `edge_pixels`; [words below](#cel-shading-and-ink-lines)).

### Shapes and surfaces

- [Spheres and polygons](https://github.com/perplexistential/Verdigray/wiki/Feature-Spheres-and-polygons): the two shapes it started with (`begin_sphere`, `begin_poly`).
- [OBJ meshes](https://github.com/perplexistential/Verdigray/wiki/Feature-OBJ-meshes): 3D models from files, such as a 250,000-triangle marble bust (`begin_mesh`).
- [Image textures](https://github.com/perplexistential/Verdigray/wiki/Feature-Image-textures): pictures wrapped around spheres and meshes (`texture`, `texture_map`).
- [Surface relief](https://github.com/perplexistential/Verdigray/wiki/Feature-Surface-relief): brick, bark and hammered copper with normal maps, bump and displacement (`normal_map`, `bump`, `displace`).
- [Texture filtering](https://github.com/perplexistential/Verdigray/wiki/Feature-Texture-filtering): far-off and grazing textures stay calm instead of shimmering in a moving shot: ray differentials through mirrors and glass, mipmapped images with anisotropic (EWA) filtering, and solid textures and bump faded to their average below the pixel size, on the CPU and the GPU (on by default; `texture_filter off`).
- [Hair and fur](https://github.com/perplexistential/Verdigray/wiki/Feature-Hair-and-fur): every strand a curve, shaded like a real fibre (`begin_hair`; path, needs Embree, with `--gpu` too).

### Materials

- [Phong lighting and shading](https://github.com/perplexistential/Verdigray/wiki/Feature-Phong-lighting-and-shading): the soft glow, bright spot and dark side that make a sphere look round (`ambient`, `phong`, `specular`); the bright spot is a GGX microfacet highlight that keeps energy with the diffuse, and `shading phong` in the scene keeps the original Phong highlight.
- [Mirror reflection](https://github.com/perplexistential/Verdigray/wiki/Feature-Mirror-reflection): shiny surfaces that show the rest of the scene (`reflectivity`).
- [Glossy reflection](https://github.com/perplexistential/Verdigray/wiki/Feature-Glossy-reflection): reflections that blur, like brushed metal (`gloss`).
- [Refraction (glass)](https://github.com/perplexistential/Verdigray/wiki/Feature-Refraction): see-through glass that bends the view behind it (`refract_index`).
- [Frosted refraction](https://github.com/perplexistential/Verdigray/wiki/Feature-Frosted-refraction): frosted glass that smears what is behind it (`blur`).
- [Subsurface scattering](https://github.com/perplexistential/Verdigray/wiki/Feature-Subsurface-scattering): light soaking into marble, wax or skin (`subsurface`). The light walks around inside the body (`subsurface_method profile` for the older method).
- [Clearcoat, sheen and soft plastics](https://github.com/perplexistential/Verdigray/wiki/Feature-Clearcoat-sheen-and-soft-plastics): toy plastic, car paint, varnish and velvet, layered over a base that can be a physically based metal (`plastic`, `clearcoat`, `sheen`, `metal`; path). Light refracts into the coat and bounces between it and the base; `layers weighted` in the scene keeps the original weighted sum of the layers.
- Surface relief (`bump` in `begin_texture`): a bump pattern on a sphere, polygon or mesh is displaced into real geometry at load (dice-then-displace, Cook, Carpenter & Catmull 1987), so silhouettes and self-shadowing show it, on the CPU and the GPU. `displace_scale K` and `displace_edge L` tune it; `relief bump` in the scene (or `mray --relief bump`) keeps the original shading-only bump, byte for byte. `mray --relief-check` compares a displaced plane with its height field.
- [Iridescence](https://github.com/perplexistential/Verdigray/wiki/Feature-Iridescence): thin films for soap bubbles, oil slicks and tempered steel (`thin_film`; path).

### Light and shadow

- [Hard shadows](https://github.com/perplexistential/Verdigray/wiki/Feature-Hard-shadows): the floor is dark where something stands between it and the light.
- [Soft shadows (area lights)](https://github.com/perplexistential/Verdigray/wiki/Feature-Soft-shadows): give a light a size and its shadows soften (`radius`, `size`).
- [Path tracing and filmic tone](https://github.com/perplexistential/Verdigray/wiki/Feature-Path-tracing-and-filmic-tone): light that bounces from wall to wall, with ACES or AgX-style tone curves (`integrator path`, `tonemap`).
- [Caustics](https://github.com/perplexistential/Verdigray/wiki/Feature-Caustics): glass and mirrors focusing light into bright shapes, traced by specular manifold sampling (`caustics traced`, the default; path), or by the older photon map (`caustics photons` with `caustic_photons`).
- Lamp paths (`lamp_paths on|off`, on by default; path): light from area lamps and glowing surfaces through smooth glass is also traced from the lamp and joined to the camera, weighted against the path tracer (balance heuristic, Veach 1997). It clears the bright dots from matt surfaces the camera sees directly. Through `subsurface` wax of one colour too, and on from glossy and waxy surfaces to the next one, which clears the dots that such light leaves on a table. With a lens (`lamp_lens on|off`, on by default) the surface is joined to a point on the thin lens (cut by its `bokeh_cat_eye`; `lens_distortion` is undone, for a pinhole too, unless it is -1/3 or less and folds the picture), or through a traced lens's glass to the film. They start from spotlights (over the cone), suns and point lights too: the sun's light by way of smooth glass and sharp mirrors comes from them alone. A sun's paths (two a camera sample where no other light without a size is, unless `--lamp-paths-each` says) are aimed for a half to three quarters, more the more kinds there are, at glass and mirrors, at bright highlights and at all other things small against the scene; the other lights' at glass and mirrors only. They scatter in fog and in volumes, and start there from glowing volumes (not from one with a `light_proxy`); fog seen through glass is merged as surfaces are. In spectral scenes they carry four wavelengths each, and end at dyes, wax, skin, metals and layers. They follow what moves in the shutter: each path has one time and meets everything where it is then (a glowing surface that moves sends none). With `bloom`, `glare` or `diffraction` (`glare_lamp_paths on|off`, on by default) this light is spread by the same patterns as the camera's rays, with the merging through glass, and the lamp images with `bloom` and a pinhole camera alone. Off by itself with fog and spectral rendering together. The log says why. They go towards everything, not glass alone, with or without glass in the scene, and off sharp mirrors: light by way of a brightly lit spot beside a lamp then makes no dots. Through a closed window (a `thin_walled` sheet, with a film too, without relief) they go straight on, each sheet taking 1 - R, or are mirrored; a lamp seen through one or in one stays the camera paths'. Where the camera sees a surface through glass or in a sharp mirror, their hits there are merged with the camera's (vertex merging, Georgiev et al. 2012), within a radius of 2 pixel widths at the first pass that shrinks as pass^(-1/6) (`--merge X` sets the 2, `--merge off` turns it off). They are merged past narrow highlights (polished metal, clear coats) too: each path at the widest of its surfaces, so that light found by way of two highlights makes no bright dots. In fog and in volumes they are collected along the whole ray that a highlight sends on (Krivanek et al. 2014, "Unifying Points, Beams, and Paths"; only with `--fog-rays on`, off by default). Where something moves, all the camera's samples and lamp paths of a pass share one time in the shutter, spread evenly over the passes. Merging needs fixed sampling: where it runs, a scene's `sampling adaptive` gives way to fixed sampling (the log says so; `--merge off` keeps it adaptive). `--lamp-paths-each N` sets how many it sends for each camera sample (8 by default; one costs about a tenth of a camera sample). Light on a surface then leaves out reflections inside a smooth-shaded glass mesh that would come out through its true faces (in the wine under 0.02% of the light). `--lamp-check` (CPU) prints the shared light as each method alone finds it. Where the first point a camera sees, a matt surface or a point of fog or of a volume, lies so close that one lamp path joined to the camera there would bring more than 2% of white to a pixel, that point is also joined by a shadow ray to a place another lamp path has lit, so fog in front of a bright table under a lamp leaves no lone dots; far points pay nothing for it. Not with spectral rendering.
- Both ways at glass (path): until its first matt or glossy surface, a path follows both the reflection and the refraction, each with its share of the light, instead of picking one at random. It removes most of the bright dots where a lamp is mirrored in glass or seen through it. A sample takes longer: a few percent when little of the picture is glass, 3 to 6 times when prisms or thin sheets fill it. Weak branches end by Russian roulette at a floor (Vorba and Krivanek 2016), so the mean light is the same (with `clamp_indirect 0`: the clamp cuts less from a weak branch). At glass and mirrors no path ends while it keeps its light (from the 512th surface on 5% do): before, each surface ended 5% and made the others stronger, and light led round inside a glass came out as bright dots.
- Lens lamps (`lens_lamps on|off`, on by default; path, with a thin or traced lens): a lamp or glowing surface the camera sees directly, sharp or blurred, is also found from the lamp: a point on it is joined through a point on the lens to its pixel, weighted against the camera ray that meets it by chance (balance heuristic). It clears the speckles in blurred lamps. Spot lights and lamps seen through glass are left to the camera. Off by itself with fog, spectral rendering, diffraction, glare, a noise target, guiding, ink lines or a `lens_distortion` of -1/3 or less; the log says why.
- Light samples for rough mirrors (`gloss_light_samples on|off`, on by default; path, CPU and `--gpu`): a mirror with `gloss` (over about .0006) takes light samples as a metal of its roughness does (32 or more of each area light, one of a sun, a point or a spot without a size), weighted against its own bounce. Without them a lamp at the edge of the blur is found by rare rays at full strength: bright dots, and a lamp without a size shows no highlight there. The mean light of lamps with a size is the same with `clamp_indirect 0` (a clamp cuts the bounces and not the samples), but where one `geometry off` light hides another: a bounce stops at the first, light samples reach both, as on matt surfaces.
- Even light samples (`even_light_samples on|off`, off by default; CPU and `--gpu`): with `shadow_samples` that are no power of two (9, 25) each pixel leaves out the same strips of the lamp in every camera sample, a small error that more samples do not lower. On, all of the lamp is used. The mean light of a picture is the same either way, and so is every pixel with 4, 16 or 64.
- Glare aimed at bright places (`glare_aimed on|off`, on by default; path, CPU and `--gpu`, with `bloom`): `bloom` turns a share of the camera rays by the eye's scatter pattern, and the few that meet something bright (a lit table, a lamp mirrored in lacquer) leave a bright dot each. On, a first pass looks how bright the scene is in each direction (1/16 of the samples, at least 2 a pixel, not used in the picture), and the turned rays go where the glare comes from, weighted against the pattern. The glare looks the same and the mean light is the same.
- Wavelengths over the pixel (`glare_wavelengths on|off`, off by default; CPU and `--gpu`, with `diffraction` or `glare` and a traced lens or an aperture): a camera ray carries four wavelengths, but the diffraction pattern is so narrow that nearly every ray kept only one: dots of one pure colour. On, the four are weighted by the pattern averaged over the pixel, and nearly all rays keep all four. The mean light is the same.
- Glow along the ray (`glow_along_ray on|off`, `--glow-along-ray`, on by default; path): a flame's light (`begin_volume` with `temperature` or `emission`) is added up along every ray that crosses it, dimmed by the gas in front, instead of only where a ray happens to stop in the gas. A thin flame then has no dots or grain. Surfaces lit by a flame alone still find it by chance, unless `aim_at_glow` is on. In a scene with lamp spectra a flame with `temperature_law planck` gives Planck's light at every path's own wavelengths; `spectrum temperature` in the volume asks for that without such a lamp, and `spectrum sodium` (or any lamp's) gives a glow that lamp's light.
- Aim at glow (`aim_at_glow on|off`, `--aim-at-glow`, off by default; path, needs `glow_along_ray on`): surfaces and smoke send rays at a flame on purpose, by where its gas glows, and add up all the glow along them, weighted against the bounces that get there by themselves (balance heuristic). It clears the bright dots from everything a small flame lights. A volume with `light_proxy` is left to its lamp.
- Lamp images (`lamp_images on|off`, on by default; path, with lamp paths): every pixel that shows glass or a sharp mirror, or mirrors them in a surface with a little `gloss` (up to about .5), gets film points of its own, followed through the glass both ways at every surface, that look for the lamps seen through glass alone or mirrored in it (spot lights by their cone, glowing surfaces and the environment too), in fog and volumes too. They share the light with the camera's paths, so that one find brings at most 2% of white, and the bright dots that small images of a lamp leave in glass and along its edges are gone. The brighter the lamp, the more points; they do not depend on the number of samples. With an aperture, a traced lens, `diffraction`, `lens_distortion` or `bokeh_cat_eye` a point starts as the camera's own rays do, so lamps mirrored or seen through glass out of focus are found too. With `bloom` each find is spread by the glare's pattern as the camera's rays are turned. Not with `bloom` together with a traced lens or `diffraction`, nor with spectral rendering; the log says why.
- [Studio and sky lighting](https://github.com/perplexistential/Verdigray/wiki/Feature-Studio-and-sky-lighting): light a scene with an HDR photograph of a studio or a sky (`environment`; path).

### Colour by wavelength

- [Dispersion](https://github.com/perplexistential/Verdigray/wiki/Feature-Dispersion): prisms that make rainbows and gems with coloured fire (`dispersion`; path).
- [Fluorescence](https://github.com/perplexistential/Verdigray/wiki/Feature-Fluorescence): highlighters and paper that glow under a blacklight (`fluorescence`; path).
- [Lamps with real spectra](https://github.com/perplexistential/Verdigray/wiki/Feature-Lamps-with-real-spectra): daylight, candle, tungsten, sodium, fluorescent and blacklight lamps that change the colours under them (`spectrum`; path).
- [Metamerism](https://github.com/perplexistential/Verdigray/wiki/Feature-Metamerism): swatches that match in daylight and clash under another lamp (`reflectance`; path).
- [Absorption and mixing paints](https://github.com/perplexistential/Verdigray/wiki/Feature-Absorption-and-mixing-paints): water and glass that absorb by wavelength, and paints that mix like paint (`absorption`, `pigment`; path). It works in any closed shape.

### Air, smoke and fire

- [Fog](https://github.com/perplexistential/Verdigray/wiki/Feature-Fog): haze that fades the distance and makes lights glow (`fog`; path).
- [Smoke, steam and light shafts](https://github.com/perplexistential/Verdigray/wiki/Feature-Smoke-steam-and-light-shafts): steam, clouds, and beams through slats and from spotlights (`begin_volume`, `spot_angle`; path).
- [Fire](https://github.com/perplexistential/Verdigray/wiki/Feature-Fire): a campfire and a candle whose flames light what is around them (`temperature`, `teardrop`; path).

### Camera and picture

- [Rays and the camera](https://github.com/perplexistential/Verdigray/wiki/Feature-Rays-and-camera): one ray per pixel from the eye into the scene (`begin_view`).
- [Supersampling](https://github.com/perplexistential/Verdigray/wiki/Feature-Supersampling): several jittered rays per pixel for smooth edges (`n`).
- [Motion blur](https://github.com/perplexistential/Verdigray/wiki/Feature-Motion-blur): things that move during the exposure smear (`motion_sphere`, `motion_transform`, `shutter` in movies). Meshes too, rigid or bending: `time_xform` / `motion_transform` on a `begin_mesh`, or its shape at several times in the shutter (`motion_file`, one OBJ per key), on the CPU (Embree's motion-blurred triangles) and the GPU (OptiX motion triangles). Each camera sample has one time, and every ray it spawns (shadows, reflections, refraction, subsurface) meets the geometry where it is at that time. The camera moves too: `motion_view EYE COI UP FOCAL VWIDTH FOCUS_DISTANCE APERTURE` (13 numbers) in `begin_view`, one line for each later shutter key, moves, turns, zooms or refocuses it while the shutter is open, and `movie.py --shutter` writes these lines itself. The light brought to the camera from the lamps' side is joined to it where it is at that light's own time.
- [Depth of field](https://github.com/perplexistential/Verdigray/wiki/Feature-Depth-of-field): one distance sharp, the rest blurred (`aperture`, `focus_distance`). Shot through a traced lens by default (`lens_model thin` for the thin lens).
- [Bloom and glare](https://github.com/perplexistential/Verdigray/wiki/Feature-Bloom-and-glare): bright light spilling past its edges, with star-like streaks (`bloom`, `glare`).
- [Lens character](https://github.com/perplexistential/Verdigray/wiki/Feature-Lens-character): shaped bokeh, colour fringes, vignetting, film grain and distortion (`aperture_blades`, `bokeh_cat_eye`, `chromatic_aberration`, `vignette`, `film_grain`, `lens_distortion`). With the traced lens (the default) the glass makes the fringes, falloff, bokeh shape and distortion, and those amounts are ignored; `lens_model thin` keeps them as image-space effects.

### Speed, movies and Blender

- [Speed: threads, adaptive sampling, BVH](https://github.com/perplexistential/Verdigray/wiki/Feature-Speed): the same pictures up to 31 times faster, a 4000-polygon scene 260 times faster (`--accel`), or the work done on an NVIDIA card (`--gpu`).
- [Render the gallery in one command](https://github.com/perplexistential/Verdigray/wiki/Feature-Render-the-gallery): `make gallery-render` renders a list of scenes into a contact sheet.
- [Movies](https://github.com/perplexistential/Verdigray/wiki/Feature-Movies): keyframe a few numbers in a scene and get an animation (`movie.py`).
- [From Blender](https://github.com/perplexistential/Verdigray/wiki/Feature-From-Blender): lay a scene out in Blender, export it with one command, render it here ([details below](#from-blender)).
- [Animated characters](https://github.com/perplexistential/Verdigray/wiki/Feature-Animated-characters): a skinned figure animated in Blender walks through a movie here, one mesh per frame for what bends and the rest sent once; on the GPU only the bending meshes are rebuilt between frames ([details below](#animation)).

### Showpieces

- [Penumbra showcase](https://github.com/perplexistential/Verdigray/wiki/Feature-Penumbra-showcase): a wine still life with shadows sharp at the contact and soft further out.
- [The cheetah](https://github.com/perplexistential/Verdigray/wiki/Feature-Hair-and-fur#a-show-piece-the-cheetah): a cheetah on a rock at golden hour, built entirely from code (`tools/cheetah_hero.sh`).
- [Dave's eye in the mirrors](https://github.com/perplexistential/Verdigray/wiki/Feature-Daves-eye-in-the-mirrors): a scene Dave gave me in 2007, an eye watching itself in framed mirrors.
- [The marble bust](https://github.com/perplexistential/Verdigray/wiki/Feature-The-marble-bust): one scanned statue as marble, engraving and stipple.

### Sound

- **Room acoustics**: sound traced through the same scene as light, so I can hear a clap in a room I rendered (`--impulse-response`, `acoustic`, `begin_sound_source`, `begin_listener`). There is no wiki page for it yet; the scene words and the method are at the top of [`src/acoustics.h`](src/acoustics.h). Demo rooms: [stone hall](scenes/acoustics_stone_hall.ray), [wooden room](scenes/acoustics_wooden_room.ray), [carpeted room](scenes/acoustics_carpet_room.ray), and a [shoebox](scenes/acoustics_shoebox.ray) to check the reverberation time against theory. [How to hear one](#hear-a-room).

## Scene files

A scene is a plain text `.ray` file. The words are documented in three places:

- the "In the scene file" sections of the [wiki feature pages](https://github.com/perplexistential/Verdigray/wiki/Features);
- the comments at the top of the headers in `src/`: render settings in [`scene.h`](src/scene.h), then [`mesh.h`](src/mesh.h), [`procedural_texture.h`](src/procedural_texture.h), [`stipple_set.h`](src/stipple_set.h), [`microfacet.h`](src/microfacet.h) (metals), [`principled.h`](src/principled.h) (plastic, clearcoat, sheen), [`hair.h`](src/hair.h) and [`hair_bsdf.h`](src/hair_bsdf.h), [`volume.h`](src/volume.h), [`env.h`](src/env.h), [`lens.h`](src/lens.h), [`bloom.h`](src/bloom.h), [`tonemap.h`](src/tonemap.h) and [`acoustics.h`](src/acoustics.h);
- the example scenes in [`scenes/`](scenes), such as [`ass4_refract.ray`](scenes/ass4_refract.ray) (engraving) and [`desert_1.ray`](scenes/desert_1.ray).

Movie scenes are described at the top of [`movie.py`](movie.py).

### Copperplate parameters

These follow Leister, ["Computer Generated Copper Plates"](https://doi.org/10.1111/1467-8659.1310069) (1994), Eq.2-5. Each pixel's tone is κ = ∪ᵢ cᵢbᵢ ∪ r·c0 + Σᵢ dᵢbᵢ + r·d0 + (h−hb)·hf. Paper (white) is where κ ≥ 0.5; ink is everywhere else. Background and a recommended recipe are in [docs/notes/leister-check.md](docs/notes/leister-check.md).

```
begin_hatch
  hb 0.35            # brightness offset   } tone term (h - hb)*hf, h = shaded brightness 0..1
  hf 2.4             # brightness factor   }
  begin_lamina       # 1 or 2 laminae (a third is ignored with a warning)
    a 1              # sawtooth period: b = (f mod a)/a, f = e.(x,y,z,1); line spacing = a/|(e1,e2,e3)|
    e 7.07 -7.07 0 0 # plane coefficients; f may be negative
    c 0.0            # weight in the union (cross-hatch, Fig. 2(4): lamina 1 c=1, lamina 2 c=-1)
    d 1.0            # weight in the sum
  end_lamina
  ring 0.5 0 1       # optional: depth rings r = (λ mod a0)/a0 with weights c0 d0 (Eq.2). Off if absent.
  legacy_rings       # optional: the pre-2026-12 look, rings always on using lamina 0's a, c, d
end_hatch
```

- `#` starts a comment only as its own word (`# like this`). Unknown words in a hatch or lamina block (e.g. `#begin_lamina`) are ignored with a warning on stderr that gives the scene line.
- `legacy_rings` restores only the ring term. Before the 2026-12 fix, the tone term and `r·d0` were also added once per lamina. A two-lamina scene therefore will not match its old render exactly. A one-lamina scene with f ≥ 0 will match.
- [`scenes/leister_crosshatch.ray`](scenes/leister_crosshatch.ray) is a minimal cross-hatch example.

### Cel shading and ink lines

Both build on the 2007 words: `tone_bands` bands the [tone shading](https://github.com/perplexistential/Verdigray/wiki/Feature-Tone-shading) (`b y alpha beta`), and `edge_pixels` draws the [edges](https://github.com/perplexistential/Verdigray/wiki/Feature-Silhouette-edges) in `edge_color` a new way. A material without these words renders exactly as before. Examples: [`scenes/cel_shading.ray`](scenes/cel_shading.ray) (the 2007 spheres, banded and inked) and [`scenes/cel_bust.ray`](scenes/cel_bust.ray) (the marble bust, a mesh; set `ambient 0` so the bands carry the shading).

```
begin_material
  color .95 .76 .62
  phong 40
  specular 0                 # no highlight (banded, a highlight is a hard spot)
  tone_bands 3               # 2..8 flat bands of the tone term t = visible x (1 + N.L) / 2;
                             #   turns tone shading on by itself: b, y, alpha, beta not given
                             #   are 0, 0, 0.5, 1 (shadow = half the colour, lit = the colour)
  tone_thresholds .3 .6      # optional: where the bands change, N - 1 rising values of t
                             #   (default: even steps, so 2 bands change at the terminator)
  tone_lit .95 .76 .62       # optional: the top band's colour (else the 2007 warm colour)
  tone_shadow .78 .54 .44    # optional: the bottom band's colour (else the 2007 cool colour)
  tone_rim .25 .9 .9 1       # optional: add R G B (default .25 grey) where |N.V| < W
  edge_color .08 .06 .05     # the ink, as in 2007
  edge_pixels 2              # ink lines this many pixels wide; replaces the 2007 edges
  edge_crease 70             # optional: also where the surface folds by more than DEG
  edge_depth 0.02            # optional: a gap of this x the distance is a silhouette
end_material
```

- **Bands:** each light adds the band its tone term falls in; a light's cast shadow puts the point in the darkest band (2007 tone dropped the light entirely there). Lights are the Whitted ones (directional, point, area), in both integrators; with `integrator path` the banded surface is shaded as the 2007 tone is and the path stops there, while the other materials of the scene are path traced as usual.
- **Ink lines** (after Choudhury and Parker, ["Ray Tracing NPR-Style Feature Lines"](https://www.sci.utah.edu/~roni/website/research/projects/NPR-lines), NPAR 2009): every camera sample that first hits such a material also sends 8 rays on a ring `edge_pixels` wide around it, from the same lens point at the same time. It is ink if one misses, lands behind the sample's tangent plane (a silhouette, drawn on the near side), lands on an object that draws no lines and covers this one, meets another inked object (an intersection or contact line, drawn by the one listed first), or, with `edge_crease`, lands where the normal turns by more than DEG. The samples of a pixel antialias the line. Lines are drawn on what the camera sees directly, not in reflections. A decal lying on a surface (an object without `edge_pixels`) gets no line around it.

## Tools

### Movies

```sh
make movie                                    # scenes/movie_copper_orbit.ray; MOVIE=scenes/x.ray for another
./movie.py scenes/movie_copper_orbit.ray      # -> renders/movies/movie_copper_orbit.mp4, frames beside it
```

`movie.py` flags: `--frames N`, `--fps F`, `--seed S` (frame N takes S + N; `--same-seed`: all take S), `--threads T`, `--out PATH.mp4`, `--still SECONDS` (one frame only), `--shutter S`, `--shutter-steps K` and `--shutter-position start|center|end` (motion blur), `--n N` (n x n samples per pixel; the scene's `n` by default), `--resume` (keep the frames already rendered), `--keep-ray` (keep each frame's expanded scene), `--denoise` (a preview), `--gpu` (one `mray --gpu --sequence` for the whole movie), `--linear` (each frame's linear picture beside it, `.pfm`), `--pieces N` (save the light every N passes, below), `--keep-pieces`, `--cwd DIR` (run mray from DIR, which the scene's paths are relative to; `scenes/` by default). Frames are not denoised. `--noise-target T` samples each pixel until its noise is under T instead; mray stops with an error if the scene has lamp paths (on by default with `integrator path`).

`{expression}` in a movie scene is replaced each frame by its value; `{expression:spec}` formats it with a Python format spec, so a file can change every frame: `file meshes/walker_{frame:04d}.obj` reads `walker_0000.obj`, `walker_0001.obj`, ... A mesh that changes shape like this is marked `deforming` in its `begin_mesh` block. With a shutter, an integer spec names the frame a sub-frame time belongs to (never the next frame's file); a float spec names sub-frames (`walker_{frame:.4f}.obj` reads `walker_11.7500.obj`), and a mesh whose file changes inside the shutter gets the later files as `motion_file` keys, so it blurs. In `mray --sequence` (which `movie.py --gpu` uses) the other OBJ files are read once for the whole movie, and on the GPU the meshes that did not change keep their acceleration structures and their data on the card from frame to frame; only the deforming ones are rebuilt.

### Many pictures of one scene

`mray --sequence LIST` renders a list of pictures in one process. Each line is `scene.ray image.ppm`, then optionally a grain frame, `seed=N` and `linear=FILE.pfm` (that picture's `--seed` and `--linear-out`). While the spheres, polygons, meshes and hair in the next scene file are written exactly as in the last one, and no file they were read from has changed on disk, they stay loaded with their acceleration structures, on the CPU and with `--gpu`. Only the rest is read again, so another camera, crop, size, sample count, seed, light, sky or fog starts tracing almost at once. Every picture has the same bytes as one from a fresh process (`tools/check_sequence.sh [./mray --gpu]` compares them). When only some surfaces changed, the others are kept one by one: a block with the same words and the same files on disk is the object of the last picture. `MRT_KEEP=0` in the environment turns that off, to compare.

**Moving meshes as raw numbers.** An OBJ file is text, and a character of a million triangles takes seconds to read, for every frame and every shutter key. A `begin_mesh` can take two binary files instead:

```
begin_mesh
  shape meshes/body.vshp            # once: triangles, texture coordinates
  file meshes/body_12.0000.vpts     # each frame: positions and normals
  motion_file meshes/body_12.2500.vpts
  deforming
  ...
end_mesh
```

Everything else in the block means what it does with OBJ files, and OBJ stays valid everywhere. While the `shape` is the same one, the mesh keeps its triangles from frame to frame and only gets its points filled in. `mray --pack-mesh body.vshp body_0.obj body_0.vpts body_1.obj body_1.vpts` makes them from OBJ files with mray's own reader, so the picture is the same to the bit; `tools/pack_scene.py DIR/scene.ray` does that for all moving meshes of an exported movie; `export_verdigray.py --raw` writes them straight from Blender, with all digits of its floats instead of OBJ's six. Each file starts with 64 bytes: a magic word (`VGSHAPE` or `VGPOINTS`), the byte order, a version, the counts, the shape's id and a checksum (`src/raw_mesh.h` has the layout). Points name the shape they were made with. If two files do not belong together, or one is cut short, damaged, of another version or missing, mray says which and why, and renders nothing. A mesh whose triangles change during the shot cannot use one shape: the exporter stops and says so.

**Long renders in pieces.** `mray --gpu --pieces N` saves the linear light every N passes in files beside `--linear-out`, named with the seed and the passes in them. Started again after a stop, the same command goes on from the last piece; `movie.py` needs `--resume` for that, and without it refuses to start over where pieces lie. A piece is used only by the same scene, files, options and program; the finished picture is the mean of its pieces.

### The showcase video

```sh
make fetch-hdri
python3 scenes/make_daves_eye_showcase.py                      # writes the scenes and a capped studio map
./movie.py scenes/movie_daves_eye_showcase.ray --resume        # the 4K master: hours
tools/showcase_encode.sh renders/movies/movie_daves_eye_showcase_frames renders/movies/daves_eye_showcase
```

The last line writes a 1080p mp4 and a looping 720p WebP (it needs an `ffmpeg` with libx264 and libwebp).

### Hear a room

```sh
mkdir -p out
(cd scenes && ../mray --impulse-response ../out/hall_ir.wav < acoustics_stone_hall.ray)
tools/make_clap.py out/clap.wav                                    # a synthesised dry hand clap
tools/auralize.sh out/clap.wav out/hall_ir.wav out/hall_clap.wav   # the clap, heard in the hall
```

`auralize.sh` takes an optional gain in dB as a fourth argument. Use the same gain for every room you compare.

### Demo sheets and helpers

- `tools/*_sheet.sh` re-render the comparison sheets in [`docs/notes/`](docs/notes) (volumes, fire, hair, lens, spectral and so on); `tools/cheetah_hero.sh`, `tools/fire_gif.sh` and `tools/candle_gif.sh` make the cheetah and the flame loops. Each script's header says what it needs.
- `scenes/make_*.py` write the generated scenes.
- `tools/metamer_pair.cc` designs a metamer for a colour; `tools/lathe.py` turns a profile into an OBJ.

## From Blender

I lay a scene out in Blender and render it in Verdigray. One command exports the active camera's scene (Blender 5.2, here the flatpak, headless):

```sh
flatpak run --command=/app/blender/blender org.blender.Blender -b room.blend \
    --python tools/blender/export_verdigray.py -- out/room
cd out/room && ../../mray < scene.ray | magick - -flip ../room.png    # render from inside the export
```

(`--command=/app/blender/blender` matters: the flatpak's own launcher changes directory, so relative paths would not be found. With another Blender, just call `blender`.) Add `--samples N` or `--width PX` after the output directory to override the render settings.

[![Blender Cycles and Verdigray, the same test room](docs/notes/blender-bridge.png)](docs/notes/blender-bridge.png)

*Cycles on the left, Verdigray on the right: the test room [`tools/blender/test_room.blend`](tools/blender/test_room.blend), built by [`make_test_room.py`](tools/blender/make_test_room.py).*

**What comes across**

| Blender | Verdigray |
|---|---|
| active camera: place, aim, field of view, resolution; depth of field (f-stop, focus distance or object, blades) | view block with `aperture`, `focus_distance` |
| meshes, curves, text, instances, with render-level modifiers | one OBJ per object and material, transforms baked, Y up, triangulated, Blender's corner normals and the active UVs |
| Principled BSDF: base colour or image texture (Mapping scale becomes `uv_scale`), roughness, IOR, specular level | `plastic` |
| metallic >= 0.5 | `metal R G B` |
| transmission weight >= 0.5 (and the Glass BSDF) | glass: `refract_index`, Beer absorption that leaves the base colour after the object's thinnest dimension, `blur` if rough |
| coat, sheen, emission (and the Emission shader), tangent-space normal map, Diffuse BSDF | `clearcoat`, `sheen`, `emission`, `normal_map`, matte |
| point and spot lights (power, radius, cone, blend) | sphere lights with 1/d² `falloff`, spot cone |
| subsurface, thin cloth (a Diffuse and a Translucent BSDF mixed), roughness and specular maps | `skin`, `cloth`, `roughness_map`, `specular_map` |
| Hair Curves objects | `begin_hair` with a `curves` file |
| area lights (square, rectangle, disk, ellipse) | a one-sided glowing polygon with Cycles' radiance, P / (π A) |
| sun | `direction` light (hard shadows) |
| world: equirectangular environment texture with Z rotation and strength, or a flat colour | `environment` (`.hdr` copied, other formats converted), or `background` |
| Cycles samples (up to 256), exposure | `n`, `exposure`, `integrator path`, `tonemap agx` (no bounce limit, clamp or denoiser: the `verdigray` property can ask for them) |

Any other surface shader (and a missing material) becomes a grey plastic, and any other node driving an input uses a constant instead; the exporter prints a `WARNING:` for each.

**What does not**

- Node maths: mix shaders, node groups, procedural textures, metallic maps, bump and displacement. Bake them to images first, as far as the table allows.
- Alpha, anisotropy, thin film, partial transmission or metallic (rounded at 0.5), textures on metal or glass.
- Cycles' bounce limit and indirect clamp: both throw away light. Scenes exported before December 2026 have them written in as `max_bounces` and `clamp_indirect`; exporting again leaves them out, so such a scene can come out brighter.
- Particles (particle hair too), volumes, point clouds; orthographic or shifted cameras; motion blur of lights and materials. Animation only with `--animation` ([below](#animation)); without it, one frame: the saved one.
- Per-object ray visibility, light linking, light node trees, area-light spread, a sun's angular size.
- Area lights are geometry here: one in view shows as a glowing panel (Cycles hides it; the exporter warns), and it blocks light from behind it.
- The picture is not pixel-identical. Verdigray's AgX is AgX-style, with more contrast than Blender's: a linear 0.01 / 0.03 / 0.18 / 1.0 comes out as 6 / 26 / 118 / 227 of 255 here and 18 / 42 / 118 / 197 in Blender 5.2, so shadows are deeper, highlights brighter and colours stronger.

The structure and unit conversions follow the [Mitsuba 3 Blender add-on](https://github.com/mitsuba-renderer/mitsuba-blender) (`mitsuba_blender/convert/export/`); the code is written for Verdigray, not copied.

**Extra words.** A string custom property `verdigray` on a material is copied into its Verdigray material block, word for word (`;` or a new line between words): that is how I give a Blender material the cel look, e.g. `tone_bands 3; ambient 0 0 0; edge_color .07 .05 .05; edge_pixels 2`. The same property on the scene replaces exported frame settings by keyword, e.g. `integrator whitted; tonemap none`.

### Animation

`--animation` exports the scene's frame range (or `--frames FIRST:LAST`) as a movie for [`movie.py`](#movies):

```sh
flatpak run --command=/app/blender/blender org.blender.Blender -b walk.blend \
    --python tools/blender/export_verdigray.py -- out/walk --animation
./movie.py out/walk/scene.ray --cwd out/walk --gpu
```

The exporter steps through every frame and compares what it gets. A mesh that is the same on every frame (shape, normals, UVs, place) is written once, as before. A mesh that changes, such as a body bent by an armature, is written once per frame (`meshes/body_0007.obj`), and the scene reads it with `file meshes/body_{frame:04d}.obj` and `deforming`; frames where it holds still share a file. Every other number that changes, such as the camera's place and aim, a light, or a material's colour, becomes a keyframe track with a key on every frame where it changes. This is the idea of Alembic and USD caches: write the topology once and only what moves after it. I chose one plain OBJ per frame because Verdigray already reads OBJ, and a few hundred small files are cheap. For a large character add `--raw`: its triangles are then written once and each frame holds only points and normals, as raw numbers ([Movies](#movies)).

**Motion blur.** `--shutter S` (with `--animation`) also evaluates every frame at `--shutter-keys K` times (default 3) spread over a shutter of S frames centred on the frame, as Blender's "Center on Frame" does; 0.5 is a 180-degree film shutter. A mesh that changes is written at each of those times (`meshes/body_11.7500.obj`) and read as `file meshes/body_{frame:.4f}.obj`; the animation block gets `shutter`, `shutter_steps` and `shutter_position center`, so `movie.py` asks for exactly those times and gives the mesh its keys. Three keys make two straight segments per shutter, so a flapping cloth or a swinging arm follows its arc (one segment is a chord: a part turning 5 times a second, at 24 fps with a half-frame shutter, turns 37 degrees while it is open, and one chord misses the arc by 5% of its radius; two chords, 1.3%). Each key is a full copy of the mesh's vertices, so more keys cost memory and export time. `movie.py --shutter 0` renders the same export without blur.

On an RTX 4070 the 48-frame walk takes 0.35 s a frame in one `--sequence` process and 0.70 s with a new process per frame. In front of a 2-million-triangle backdrop it takes 1.45 s a frame, against 1.9 s before this change, sending 0.9 of 176 MB a frame. Movies without `deforming` render exactly as before.

[`tools/blender/make_walker.py`](tools/blender/make_walker.py) builds my test: a simple figure of tubes with a 12-bone armature, walking past a wall, three pillars and a crate. It is all made in the script, and it's mine to give away (CC0).


## Layout

| Path | What |
|---|---|
| [`src/`](src) | the renderer; `src/libgm/` is the vector and matrix library |
| [`scenes/`](scenes) | `.ray` scenes, the `.ppm` textures they use and the Python scripts that write scenes |
| [`models/`](models/README.md) | meshes, and the fetch scripts for the assets that aren't committed |
| [`tools/`](tools) | demo sheets, encodes, the Blender exporter and other helpers |
| [`third_party/`](third_party) | stb_image, tinyobjloader, meshoptimizer; whose code else is in `src/`: [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) |
| [`docs/gallery/`](docs/gallery/README.md) | the renders from the original project, by topic |
| [`docs/notes/`](docs/notes) | notes and a few comparison renders; the sheet scripts write their sheets here |
| [`docs/archive-2026/`](docs/archive-2026/README.md) | the comparison sheets and older renders of 2026 |
| [`docs/final-paper-ray_traced_copperplate_engravings.pdf`](docs/final-paper-ray_traced_copperplate_engravings.pdf) | my final paper from 2007 |
| [`docs/presentation/`](docs/presentation) | the final presentation and multi-threading timings |

## History

Branch [`imported`](https://github.com/perplexistential/Verdigray/tree/imported) is the repository exactly as it was first uploaded (code, archives and ~150 images in one tree). `main` is the cleaned version. Nothing was dropped: the archives and older code were unpacked, compared, and the newest version of each feature carried into `main`.
