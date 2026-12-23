# Verdigray

*Formerly MoRayTracer.*

Verdigray is my C++ ray tracer. I wrote it in 2007 for a grad-school Advanced Computer Graphics course, on J. Edward Swan II's course framework and the `libgm` graphics-math library, and it ended that year drawing ray-traced **copperplate engravings**. In 2026 I rebuilt it: it still draws those engravings, and it now also has a path tracer with spectral light, hair, fire and smoke, a lens with its own character, movies, an exporter from Blender and room acoustics. The point of it is making art.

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
| `python3` | `movie.py` and the `scenes/make_*.py` scene writers |
| `ffmpeg` | movies, the showcase encodes, hearing a room |
| `curl`, `md5sum`, `unzip` | the fetch targets below |

`make` says in its first lines whether it found Embree and Open Image Denoise. Without Embree it uses my own BVH. [stb_image](third_party/stb), [tinyobjloader](third_party/tinyobjloader) and [meshoptimizer](third_party/meshoptimizer) are included in `third_party/`.

The default build is tuned to the CPU it is built on (`-O3 -march=native -flto`). For a portable binary: `make CXXFLAGS=-O2 LDFLAGS=`. Also: `make EMBREE=0`, `make OIDN=0`, `make debug`, `make clean`.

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
| `--stratify on\|off` | stratify lens, area-light and subsurface samples over each pixel's samples (default `on`) |
| `--accel brute\|bvh\|embree` | how rays find what they hit (also written `--accel=NAME`). `embree` is the default, `bvh` (mine) when built without Embree, `brute` tests every object. All three give the same image |
| `--denoise` | run Open Image Denoise on the image (a scene can ask with `denoise on`). In a build without it, `--denoise` stops with an error; `denoise on` renders undenoised, with a warning |
| `--no-denoise` | don't denoise, whatever the scene says |
| `--integrator whitted\|path` | `path` (default) is the path tracer; `whitted` is the original ray tracer. Overrides the scene |
| `--max-bounces N` | path: cut paths after N diffuse and glossy bounces, which loses light (default -1: no limit, paths end by Russian roulette). Overrides the scene |
| `--clamp-indirect X` | path: cap on light found after the first hit (default 0 = off; a cap removes light). Overrides the scene |
| `--tonemap none\|aces\|agx` | tone curve (default `none`). Overrides the scene |
| `--exposure EV` | exposure in stops. Overrides the scene |
| `--bloom S` | glow around bright pixels (default 0 = off). Overrides the scene |
| `--bloom-radius R` | bloom's widest blur, as a fraction of the image width (default 0.08). Overrides the scene |
| `--bloom-threshold T` | luminance above which pixels glow (default 1). Overrides the scene |
| `--glare S` | aperture-style light streaks (default 0 = off). Overrides the scene |
| `--glare-streaks 4\|6\|8` | number of streaks (default 6). Overrides the scene |
| `--lens-model traced\|thin` | `traced` (default): a view with the thin-lens or image-space lens words (`aperture`, `chromatic_aberration`, `vignette`, `natural_vignette`, `lens_distortion`, `bokeh_cat_eye`) and no `lens` is shot through a real lens (`dgauss50`, `wide22` or `tele250`, or the rectilinear ultra-wide `wide14` past a 38° half-diagonal field; the `fisheye10` fisheye only as `lens fisheye10`, scaled to the view's field, aperture and focus); `thin` keeps the old shortcuts, the same image as before byte for byte. Overrides the scene (`lens_model`) |
| `--texture-filter on\|off` | filter image and solid textures over each pixel's footprint (default `on`); `off` point samples them, the same image as before byte for byte. Overrides the scene (`texture_filter off`) |
| `--grain-frame N` | which frame the `film_grain` is drawn for, with `--seed` (`movie.py` passes it) |
| `--impulse-response OUT.wav` | trace the scene's **sound** instead of its light: write the room's impulse response, no image |
| `--ir-rays N` | impulse response: rays per sound source (default 40000) |
| `--ir-seconds S` | impulse response: longest response (default 0 = up to 8 s, trimmed at -70 dB) |
| `--ir-order K` | impulse response: image-source order for early reflections, 0 to 8 (default 3) |
| `--ir-radius M` | impulse response: receiver radius in metres (default 0 = automatic, 0.3 m) |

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
- [Hair and fur](https://github.com/perplexistential/Verdigray/wiki/Feature-Hair-and-fur): every strand a curve, shaded like a real fibre (`begin_hair`; path, needs Embree).

### Materials

- [Phong lighting and shading](https://github.com/perplexistential/Verdigray/wiki/Feature-Phong-lighting-and-shading): the soft glow, bright spot and dark side that make a sphere look round (`ambient`, `phong`, `specular`); the bright spot is a GGX microfacet highlight that keeps energy with the diffuse, and `shading phong` in the scene keeps the original Phong highlight.
- [Mirror reflection](https://github.com/perplexistential/Verdigray/wiki/Feature-Mirror-reflection): shiny surfaces that show the rest of the scene (`reflectivity`).
- [Glossy reflection](https://github.com/perplexistential/Verdigray/wiki/Feature-Glossy-reflection): reflections that blur, like brushed metal (`gloss`).
- [Refraction (glass)](https://github.com/perplexistential/Verdigray/wiki/Feature-Refraction): see-through glass that bends the view behind it (`refract_index`).
- [Frosted refraction](https://github.com/perplexistential/Verdigray/wiki/Feature-Frosted-refraction): frosted glass that smears what is behind it (`blur`).
- [Subsurface scattering](https://github.com/perplexistential/Verdigray/wiki/Feature-Subsurface-scattering): light soaking into marble, wax or skin (`subsurface`).
- [Clearcoat, sheen and soft plastics](https://github.com/perplexistential/Verdigray/wiki/Feature-Clearcoat-sheen-and-soft-plastics): toy plastic, car paint, varnish and velvet, layered over a base that can be a physically based metal (`plastic`, `clearcoat`, `sheen`, `metal`; path). Light refracts into the coat and bounces between it and the base; `layers weighted` in the scene keeps the original weighted sum of the layers.
- Surface relief (`bump` in `begin_texture`): a bump pattern on a sphere, polygon or mesh is displaced into real geometry at load (dice-then-displace, Cook, Carpenter & Catmull 1987), so silhouettes and self-shadowing show it, on the CPU and the GPU. `displace_scale K` and `displace_edge L` tune it; `relief bump` in the scene (or `mray --relief bump`) keeps the original shading-only bump, byte for byte. `mray --relief-check` compares a displaced plane with its height field.
- [Iridescence](https://github.com/perplexistential/Verdigray/wiki/Feature-Iridescence): thin films for soap bubbles, oil slicks and tempered steel (`thin_film`; path).

### Light and shadow

- [Hard shadows](https://github.com/perplexistential/Verdigray/wiki/Feature-Hard-shadows): the floor is dark where something stands between it and the light.
- [Soft shadows (area lights)](https://github.com/perplexistential/Verdigray/wiki/Feature-Soft-shadows): give a light a size and its shadows soften (`radius`, `size`).
- [Path tracing and filmic tone](https://github.com/perplexistential/Verdigray/wiki/Feature-Path-tracing-and-filmic-tone): light that bounces from wall to wall, with ACES or AgX-style tone curves (`integrator path`, `tonemap`).
- [Caustics](https://github.com/perplexistential/Verdigray/wiki/Feature-Caustics): glass and mirrors focusing light into bright shapes, traced by specular manifold sampling (`caustics traced`, the default; path), or by the older photon map (`caustics photons` with `caustic_photons`).
- Lamp paths (`lamp_paths on|off`, on by default; path): light from area lamps and glowing surfaces through smooth glass is also traced from the lamp and joined to the camera, weighted against the path tracer (balance heuristic, Veach 1997). It clears the bright dots from matt surfaces the camera sees directly. Through `subsurface` wax of one colour too (`wax_lamp_paths on|off`, on by default). With `gloss_lamp_paths` (`on|off`, on by default) they also go on from glossy and waxy surfaces to the next one, which clears the dots that such light leaves on a table. With a lens (`lamp_lens on|off`, on by default) the surface is joined to a point on the thin lens, or through a traced lens's glass to the film. Off by itself with fog or spectral rendering, and with `bloom`, `glare` or `diffraction` unless `glare_lamp_paths on` (off by default): then this light is spread by the same patterns as the camera's rays, without the joins through glass balls and meshes and the lamp images. The log says why. They go towards everything, not glass alone, with or without glass in the scene, and off sharp mirrors: light by way of a brightly lit spot beside a lamp then makes no dots (`lamp_paths_everywhere off` / `--lamp-paths-everywhere off` sends them towards glass alone, for comparison). Where the camera sees a surface through glass or in a sharp mirror, their hits there are merged with the camera's (vertex merging, Georgiev et al. 2012), within a radius of 2 pixel widths at the first pass that shrinks as pass^(-1/6) (`--merge X` sets the 2, `--merge off` turns it off). Merging needs fixed sampling: where it runs, a scene's `sampling adaptive` gives way to fixed sampling (the log says so; `--merge off` keeps it adaptive). `--lamp-paths-each N` sets how many it sends for each camera sample (8 by default; one costs about a tenth of a camera sample). Light on a surface then leaves out reflections inside a smooth-shaded glass mesh that would come out through its true faces (in the wine under 0.02% of the light). `--lamp-check` (CPU) prints the shared light as each method alone finds it.
- Both ways at glass (`glass_split on|off`, on by default; path): until its first matt or glossy surface, a path follows both the reflection and the refraction, each with its share of the light, instead of picking one at random. It removes most of the bright dots where a lamp is mirrored in glass or seen through it. A sample takes longer: a few percent when little of the picture is glass, 3 to 6 times when prisms or thin sheets fill it. Weak branches end by Russian roulette at a floor (Vorba and Krivanek 2016), so the mean light is the same (with `clamp_indirect 0`: the clamp cuts less from a weak branch). At glass and mirrors no path ends while it keeps its light (from the 512th surface on 5% do): before, each surface ended 5% and made the others stronger, and light led round inside a glass came out as bright dots.
- Lens lamps (`lens_lamps on|off`, on by default; path, with a thin or traced lens): a lamp or glowing surface the camera sees directly, sharp or blurred, is also found from the lamp: a point on it is joined through a point on the lens to its pixel, weighted against the camera ray that meets it by chance (balance heuristic). It clears the speckles in blurred lamps. Spot lights and lamps seen through glass are left to the camera. Off by itself with fog, spectral rendering, diffraction, glare, a noise target, guiding, lens distortion, a cat's eye or ink lines; the log says why.
- Glass join (`glass_join on|off`, on by default; path, with lamp paths): lamp paths are also joined to surfaces the camera sees in a smooth, unmoving glass ball (`begin_sphere`, a perfect sphere), mirrored or through it, up to three crossings inside. It clears the bright dots inside the ball. Not with a lens or `glare_lamp_paths` (the log says so); rough, moving and dispersive balls render as before.
- Light samples for rough mirrors (`gloss_light_samples on|off`, off by default; path, CPU and `--gpu`): a mirror with `gloss` (over about .006) also takes light samples (32 or more of each area light), weighted against its own bounce. Without them a lamp at the edge of the blur is found by rare rays at full strength: bright dots. The mean light is the same with `clamp_indirect 0` (a clamp cuts the bounces and not the samples), but where one `geometry off` light hides another: a bounce stops at the first, light samples reach both, as on matt surfaces.
- Even light samples (`even_light_samples on|off`, off by default; CPU and `--gpu`): with `shadow_samples` that are no power of two (9, 25) each pixel leaves out the same strips of the lamp in every camera sample, a small error that more samples do not lower. On, all of the lamp is used. The mean light of a picture is the same either way, and so is every pixel with 4, 16 or 64.
- Glare aimed at bright places (`glare_aimed on|off`, off by default; path, CPU and `--gpu`, with `bloom`): `bloom` turns a share of the camera rays by the eye's scatter pattern, and the few that meet something bright (a lit table, a lamp mirrored in lacquer) leave a bright dot each. On, a first pass looks how bright the scene is in each direction (1/16 of the samples, at least 2 a pixel, not used in the picture), and the turned rays go where the glare comes from, weighted against the pattern. The glare looks the same and the mean light is the same.
- Wavelengths over the pixel (`glare_wavelengths on|off`, off by default; CPU and `--gpu`, with `diffraction` or `glare` and a traced lens or an aperture): a camera ray carries four wavelengths, but the diffraction pattern is so narrow that nearly every ray kept only one: dots of one pure colour. On, the four are weighted by the pattern averaged over the pixel, and nearly all rays keep all four. The mean light is the same.
- Mesh join (`mesh_join on|off`, on by default; path, with lamp paths): the same through glass of any shape, up to 12 surfaces deep, for what no single ball takes. Not with a lens or `glare_lamp_paths`. With `--gpu` it needs `glass_split on`. With `mesh_join_fill on` (off by default) it looks for more than one way through the glass per grid cell, at fixed points, and up to 32 surfaces deep: slower to set up, and it finds most of what is missed behind thick, curved glass.
- Glow along the ray (`glow_along_ray on|off`, `--glow-along-ray`, off by default; path): a flame's light (`begin_volume` with `temperature` or `emission`) is added up along every ray that crosses it, dimmed by the gas in front, instead of only where a ray happens to stop in the gas. A thin flame then has no dots or grain. Surfaces lit by a flame alone still find it by chance, unless `aim_at_glow` is on.
- Aim at glow (`aim_at_glow on|off`, `--aim-at-glow`, off by default; path, needs `glow_along_ray on`): surfaces and smoke send rays at a flame on purpose, by where its gas glows, and add up all the glow along them, weighted against the bounces that get there by themselves (balance heuristic). It clears the bright dots from everything a small flame lights. A volume with `light_proxy` is left to its lamp.
- Lamp aim (`lamp_aim on|off`, off by default; path, with lamp paths): where no lamp path can bring the light that falls through glass onto a surface, the path tracer's bounce there is aimed by where lamp paths come from, and split into 16 rays. With `--gpu` it needs `lamp_paths_everywhere on`.
- Lamp images (`lamp_images on|off`, on by default; path, with lamp paths): every pixel that shows glass gets film points of its own, followed through the glass both ways at every surface, that look for the lamps seen through glass alone or mirrored in it. They share the light with the camera's paths, so that one find brings at most 2% of white, and the bright dots that small images of a lamp leave in glass and along its edges are gone. The brighter the lamp, the more points; they do not depend on the number of samples. Not with a lens or `glare_lamp_paths`. With `--gpu` it needs `glass_split on`.
- [Studio and sky lighting](https://github.com/perplexistential/Verdigray/wiki/Feature-Studio-and-sky-lighting): light a scene with an HDR photograph of a studio or a sky (`environment`; path).

### Colour by wavelength

- [Dispersion](https://github.com/perplexistential/Verdigray/wiki/Feature-Dispersion): prisms that make rainbows and gems with coloured fire (`dispersion`; path).
- [Fluorescence](https://github.com/perplexistential/Verdigray/wiki/Feature-Fluorescence): highlighters and paper that glow under a blacklight (`fluorescence`; path).
- [Lamps with real spectra](https://github.com/perplexistential/Verdigray/wiki/Feature-Lamps-with-real-spectra): daylight, candle, tungsten, sodium, fluorescent and blacklight lamps that change the colours under them (`spectrum`; path).
- [Metamerism](https://github.com/perplexistential/Verdigray/wiki/Feature-Metamerism): swatches that match in daylight and clash under another lamp (`reflectance`; path).
- [Absorption and mixing paints](https://github.com/perplexistential/Verdigray/wiki/Feature-Absorption-and-mixing-paints): water and glass that absorb by wavelength, and paints that mix like paint (`absorption`, `pigment`; path). Put `absorption` on a mesh: a glass sphere has an old bug in path mode.

### Air, smoke and fire

- [Fog](https://github.com/perplexistential/Verdigray/wiki/Feature-Fog): haze that fades the distance and makes lights glow (`fog`; path).
- [Smoke, steam and light shafts](https://github.com/perplexistential/Verdigray/wiki/Feature-Smoke-steam-and-light-shafts): steam, clouds, and beams through slats and from spotlights (`begin_volume`, `spot_angle`; path).
- [Fire](https://github.com/perplexistential/Verdigray/wiki/Feature-Fire): a campfire and a candle whose flames light what is around them (`temperature`, `teardrop`; path).

### Camera and picture

- [Rays and the camera](https://github.com/perplexistential/Verdigray/wiki/Feature-Rays-and-camera): one ray per pixel from the eye into the scene (`begin_view`).
- [Supersampling](https://github.com/perplexistential/Verdigray/wiki/Feature-Supersampling): several jittered rays per pixel for smooth edges (`n`).
- [Motion blur](https://github.com/perplexistential/Verdigray/wiki/Feature-Motion-blur): things that move during the exposure smear (`motion_sphere`, `motion_transform`, `shutter` in movies). Meshes too, rigid or bending: `time_xform` / `motion_transform` on a `begin_mesh`, or its shape at several times in the shutter (`motion_file`, one OBJ per key), on the CPU (Embree's motion-blurred triangles) and the GPU (OptiX motion triangles). Each camera sample has one time, and every ray it spawns (shadows, reflections, refraction, subsurface) meets the geometry where it is at that time.
- [Depth of field](https://github.com/perplexistential/Verdigray/wiki/Feature-Depth-of-field): one distance sharp, the rest blurred (`aperture`, `focus_distance`). Shot through a traced lens by default (`lens_model thin` for the thin lens).
- [Bloom and glare](https://github.com/perplexistential/Verdigray/wiki/Feature-Bloom-and-glare): bright light spilling past its edges, with star-like streaks (`bloom`, `glare`).
- [Lens character](https://github.com/perplexistential/Verdigray/wiki/Feature-Lens-character): shaped bokeh, colour fringes, vignetting, film grain and distortion (`aperture_blades`, `bokeh_cat_eye`, `chromatic_aberration`, `vignette`, `film_grain`, `lens_distortion`). With the traced lens (the default) the glass makes the fringes, falloff, bokeh shape and distortion, and those amounts are ignored; `lens_model thin` keeps them as image-space effects.

### Speed, movies and Blender

- [Speed: threads, adaptive sampling, BVH](https://github.com/perplexistential/Verdigray/wiki/Feature-Speed): the same pictures up to 31 times faster, and a 4000-polygon scene 260 times faster (`--accel`).
- [Render the gallery in one command](https://github.com/perplexistential/Verdigray/wiki/Feature-Render-the-gallery): `make gallery-render` renders a list of scenes into a contact sheet.
- [Movies](https://github.com/perplexistential/Verdigray/wiki/Feature-Movies): keyframe a few numbers in a scene and get an animation (`movie.py`).
- [From Blender](https://github.com/perplexistential/Verdigray/wiki/Feature-From-Blender): lay a scene out in Blender, export it with one command, render it here ([details below](#from-blender)).
- [Animated characters](https://github.com/perplexistential/Verdigray/wiki/Feature-Animated-characters): a skinned figure animated in Blender walks through a movie here, one mesh per frame for what bends and the rest sent once; on the GPU only the bending meshes are rebuilt between frames ([details below](#animation)).

### Showpieces

- [Penumbra showcase](https://github.com/perplexistential/Verdigray/wiki/Feature-Penumbra-showcase): a wine still life with shadows sharp at the contact and soft further out.
- [The cheetah](https://github.com/perplexistential/Verdigray/wiki/Feature-The-cheetah): a cheetah on a rock at golden hour, built entirely from code (`tools/cheetah_hero.sh`).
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

These follow Leister, ["Computer Generated Copper Plates"](docs/references/Leister_Computer_Generated_Copper_Plates.pdf) (1994), Eq.2-5. Each pixel's tone is κ = ∪ᵢ cᵢbᵢ ∪ r·c0 + Σᵢ dᵢbᵢ + r·d0 + (h−hb)·hf. Paper (white) is where κ ≥ 0.5; ink is everywhere else. Background and a recommended recipe are in [docs/notes/leister-check.md](docs/notes/leister-check.md).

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

`movie.py` flags: `--frames N`, `--fps F`, `--seed S`, `--threads T`, `--out PATH.mp4`, `--still SECONDS` (one frame only), `--shutter S`, `--shutter-steps K` and `--shutter-position start|center|end` (motion blur), `--resume` (keep the frames already rendered), `--keep-ray` (keep each frame's expanded scene), `--no-denoise`, `--gpu` (one `mray --gpu --sequence` for the whole movie), `--cwd DIR` (run mray from DIR, which the scene's paths are relative to; `scenes/` by default). Frames are denoised by default.

`{expression}` in a movie scene is replaced each frame by its value; `{expression:spec}` formats it with a Python format spec, so a file can change every frame: `file meshes/walker_{frame:04d}.obj` reads `walker_0000.obj`, `walker_0001.obj`, ... A mesh that changes shape like this is marked `deforming` in its `begin_mesh` block. With a shutter, an integer spec names the frame a sub-frame time belongs to (never the next frame's file); a float spec names sub-frames (`walker_{frame:.4f}.obj` reads `walker_11.7500.obj`), and a mesh whose file changes inside the shutter gets the later files as `motion_file` keys, so it blurs. In `mray --sequence` (which `movie.py --gpu` uses) the other OBJ files are read once for the whole movie, and on the GPU the meshes that did not change keep their acceleration structures and their data on the card from frame to frame; only the deforming ones are rebuilt.

### Many pictures of one scene

`mray --sequence LIST` renders a list of pictures in one process. Each line is `scene.ray image.ppm`, then optionally a grain frame, `seed=N` and `linear=FILE.pfm` (that picture's `--seed` and `--linear-out`). While the spheres, polygons, meshes and hair in the next scene file are written exactly as in the last one, and no file they were read from has changed on disk, they stay loaded with their acceleration structures, on the CPU and with `--gpu`. Only the rest is read again, so another camera, crop, size, sample count, seed, light, sky or fog starts tracing almost at once. Every picture has the same bytes as one from a fresh process (`tools/check_sequence.sh [./mray --gpu]` compares them).

### The showcase video

```sh
make fetch-hdri
python3 scenes/make_daves_eye_showcase.py                      # writes the scenes and a capped studio map
./movie.py scenes/movie_daves_eye_showcase.ray --resume        # the 4K master: hours
tools/showcase_encode.sh renders/movies/movie_daves_eye_showcase_frames renders/movies/daves_eye_showcase
```

The last line writes a 1080p mp4 and a looping 720p WebP (it needs an `ffmpeg` with libx264 and libwebp).

### Rendering on another machine

[docs/render-hosts.md](docs/render-hosts.md) covers how I render on a second PC: reaching it, building there, starting a movie that outlives the SSH session with [`tools/render-job.sh`](tools/render-job.sh), and copying the results back.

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
| area lights (square, rectangle, disk, ellipse) | a one-sided glowing polygon with Cycles' radiance, P / (π A) |
| sun | `direction` light (hard shadows) |
| world: equirectangular environment texture with Z rotation and strength, or a flat colour | `environment` (`.hdr` copied, other formats converted), or `background` |
| Cycles samples (up to 256), bounces (up to 8), indirect clamp, exposure | `n`, `max_bounces`, `clamp_indirect`, `exposure`, `integrator path`, `denoise on`, `tonemap agx` |

Any other surface shader (and a missing material) becomes a grey plastic, and any other node driving an input uses a constant instead; the exporter prints a `WARNING:` for each.

**What does not**

- Node maths: mix shaders, node groups, procedural textures, roughness or metallic maps, bump and displacement. Bake them to images first, as far as the table allows.
- Alpha, subsurface, anisotropy, thin film, partial transmission or metallic (rounded at 0.5), textures on metal or glass.
- Hair, particles, volumes, point clouds; orthographic or shifted cameras; motion blur of the camera and lights. Animation only with `--animation` ([below](#animation)); without it, one frame: the saved one.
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

The exporter steps through every frame and compares what it gets. A mesh that is the same on every frame (shape, normals, UVs, place) is written once, as before. A mesh that changes, such as a body bent by an armature, is written once per frame (`meshes/body_0007.obj`), and the scene reads it with `file meshes/body_{frame:04d}.obj` and `deforming`; frames where it holds still share a file. Every other number that changes, such as the camera's place and aim, a light, or a material's colour, becomes a keyframe track with a key on every frame where it changes. This is the idea of Alembic and USD caches: write the topology once and only what moves after it. I chose one plain OBJ per frame because Verdigray already reads OBJ, and a few hundred small files are cheap.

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
| [`third_party/`](third_party) | stb_image, tinyobjloader, meshoptimizer |
| [`docs/gallery/`](docs/gallery/README.md) | the renders from the original project, by topic |
| [`docs/notes/`](docs/notes) | comparison renders and notes |
| [`docs/final-paper-ray_traced_copperplate_engravings.pdf`](docs/final-paper-ray_traced_copperplate_engravings.pdf) | my final paper from 2007 |
| [`docs/presentation/`](docs/presentation) | the final presentation and multi-threading timings |
| [`docs/references/`](docs/references) | Leister's copper-plates paper |

## History

Branch [`imported`](https://github.com/perplexistential/Verdigray/tree/imported) is the repository exactly as it was first uploaded (code, archives and ~150 images in one tree). `main` is the cleaned version. Nothing was dropped: the archives and older code were unpacked, compared, and the newest version of each feature carried into `main`.
