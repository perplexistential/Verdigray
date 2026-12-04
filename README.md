# MoRayTracer

A small C++ ray tracer written in 2007 for an Advanced Computer Graphics course, built on J. Edward Swan II's course framework and the `libgm` graphics-math library. It started as spheres and polygons and ended as a non-photorealistic renderer that draws ray-traced **copperplate engravings**.

![copperplate engraving of the desert scene](docs/gallery/images/cp_desert_2.png)

**Docs:** the [wiki](https://github.com/ThatsAMorais/Verdigray/wiki) (GitHub redirects it after the planned org move). **Newer features:** soft shadows from area lights, depth of field, subsurface scattering, OBJ meshes, animated movies, and copper-engraving looks; details under [Features](#features) below.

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

**Depth of field:** add `aperture <radius>` and `focus_distance <d>` to the view block (thin lens; `d` is measured along the view axis; no aperture = pinhole, scenes render byte-identically). `aperture_blades N` and `aperture_rotation <degrees>` give polygonal bokeh.
Lens samples are stratified over each pixel's samples (below); use a larger `n` for smooth blur (`n 12` in `scenes/depth_of_field.ray`). In a movie, `aperture {a}` / `focus_distance {f}` take track values, so a focus pull is a track.

**Clean at low samples:** lens, area-light and SSS samples are stratified across each pixel's samples (a scrambled Sobol sequence per pixel, fixed by `--seed`; `--stratify off` gives the old independent samples).
`--denoise` (or `denoise on` in the scene) runs [Open Image Denoise](https://www.openimagedenoise.org/) on the float image, guided by first-hit albedo and normal; it is optional like Embree (Fedora: `sudo dnf install oidn-devel`, then `make`) and on by default in `movie.py` (`--no-denoise` to skip).
Hatching, stippling and edge ink are never denoised. Comparison: `docs/notes/denoise.png`.

**Path tracing (light that bounces):** `integrator path` in the scene (or `--integrator path`) renders with a path tracer instead of the original Whitted ray tracer: colour bleeds from wall to wall, corners and ceilings fill with bounced light, glass throws caustics. `integrator whitted` stays the default, so old scenes render byte for byte as before.
Each hit samples the lights directly and takes one sampled bounce, combined with multiple importance sampling; Russian roulette after bounce 3; samples come from the per-pixel Sobol points above. Phong materials bounce as Lambertian diffuse (plus `reflectivity`/`gloss` as a mirror lobe; `ambient` is ignored, the bounces replace it), `metal` through its GGX lobe, glass by Fresnel reflection or refraction. Hatching, stippling, edges and tone shading stay Whitted. Code: `src/path.cc`.
- `max_bounces N` (default 4): diffuse and glossy bounces. Mirror and glass bounces are free up to N + 8, so light gets through a glass of wine.
- `emission R G B` in any `begin_material`: the surface is a light, on its front side (where its normal points: the side from which a `begin_poly` face's vertices run counter-clockwise; a sphere's outside). Emissive polygons, meshes and spheres are also sampled directly. Whitted ignores `emission`.
- `clamp_indirect X` (default 10, 0 = off): light found after the first hit is capped at X, which removes fireflies the denoiser can't.
- Lights keep their old brightness: an area light lights a surface as it does in Whitted. They are invisible to camera rays, as before, and a `size` light emits only on its `normal` side.
- Escaping rays see the sky: `background` at the bottom (−y) to `background2` at the top (+y), in reflections and refractions too (path only; Whitted keeps its flat background). With an `environment` (below) they see the HDR map instead.
- **Fog:** `fog density D` (extinction per scene unit; `0`, `fog off` or no line = no fog), `fog_color R G B` (the fog's scattering albedo, an sRGB colour like a material's; default `1 1 1`) and `fog_g G` (Henyey-Greenstein anisotropy, −0.99 to 0.99; > 0 scatters forward; default 0). A uniform haze filling the scene's bounding box, after pbrt's homogeneous medium: rays scatter at exponentially distributed distances, the lights and emitters are sampled from the fog (so lights glow), and every ray, shadow rays too, is dimmed by exp(−D x). Path only (Whitted ignores it). Uneven fog, smoke, steam and clouds are `begin_volume` (next item); light shafts are the fog plus a light that something partly blocks. Not done: the light reaching Whitted-shaded materials (hatching, stippling, edges, tone shading) and subsurface probe rays is not dimmed by the fog. With and without a light warm haze on `scenes/penumbra_wine.ray`: [docs/notes/fog.png](docs/notes/fog.png).
- **Smoke, steam and clouds (bounded uneven volumes):** `begin_volume` … `end_volume` puts a medium in a `box LO HI` or a `sphere CENTRE RADIUS`: `density D` (its largest extinction per scene unit), `albedo R G B` (an sRGB colour, default white), `g G` (Henyey-Greenstein; > 0 scatters forward, so steam glows against a back light), and a density field from the procedural textures' Perlin noise: `density_noise SCALE OCTAVES TURBULENCE` (fBm; turbulence bends the noise's domain), `density_threshold T` (below it, clear air: the edges break into wisps), `offset X Y Z` (moves the noise; give it movie.py `{expressions}` to make steam rise or smoke drift), `edge_falloff E` (fades to nothing at the bounds over E of the radius or the box's smallest half-size; default 0.25), `height_falloff H` (× exp(−H h), h 0 at the bottom to 1 at the top: steam thins as it rises), `taper T` (a box is narrower at the bottom by T: a plume) and `emission R G B` (glow per unit of extinction, for fire). Every factor is at most 1, so `density` is the majorant: the path tracer finds where a ray scatters by delta (Woodcock) tracking and how much light gets through by ratio tracking, after pbrt-v4's GridMedium and Novák et al., ["Monte Carlo methods for volumetric light transport simulation"](https://wojtek.cs.dartmouth.edu/publications/novak18monte.html) (Eurographics STAR 2018). Lights, emitters and the environment are sampled from inside the volume (so it self-shadows: a cloud's base is dark, its sunlit edges bright), and every shadow ray, from surfaces too, is dimmed by it. Volumes and the `fog` work together. Path only (Whitted says it ignores them). No `begin_volume`: the image is byte for byte as before (the tracking draws from each sample's own random stream, not the Sobol dimensions). **Spotlights:** `spot_angle DEG` (the cone's half-angle), `spot_falloff DEG` (the soft edge inside it) and `spot_direction X Y Z` (default straight down; a `size` rectangle's default is its `normal`) on a `position` light, point, sphere or rectangle; path only. In haze, a spot or a sun through slats draws light shafts. Demo: `scenes/make_volumes.py` writes steam over a cup of tea (studio HDRI and a back light), a cumulus of four noisy spheres under a high sun, the sun through a slatted window into a hazy room, and a spotlight's cone on a dark stage: [docs/notes/volumes.png](docs/notes/volumes.png) (`tools/volumes_sheet.sh`; 480 px, 17 s to 6.5 min each on 8 threads, the cloud the slowest). Known limits: one majorant per volume (a sparse cloud in a big box wastes steps; pbrt-v4 uses a coarse grid of majorants); the extinction is grey (no chromatic media); emission is only found by hitting it, not sampled as a light; dark haze needs `--sampling fixed` (adaptive sampling stops early in it, and the denoiser turns what is left into scribbles); spotlights don't shape the caustic photons, subsurface probes or Whitted-shaded (NPR) materials, and an area spot's cone is measured from the light's centre; no OpenVDB. Code: `src/volume.h`, `src/volume.cc`, `src/path.cc`.
- **Fire and glowing smoke:** a `begin_volume` with `temperature BASE TOP` (kelvin) glows like hot gas. A temperature field, driven by the volume's own noise, falls from BASE at the bottom middle to TOP at the top and sides, and the noise pushes tongues of flame up into the cooler gas (`temperature_noise V`, default 0.35): heat = clamp(e (1 − h) + V (2n − 1)), T = TOP + (BASE − TOP) heat, with h the height (0 to 1), e the edge fade and n the noise before its threshold. The glow per unit of extinction is `emission` (default 1 1 1) × blackbody(T) × (T/BASE)⁴ (Stefan-Boltzmann), fading out between 1000 K and 700 K (Draper's point is about 800 K), so the top of a fire cools into dark smoke. blackbody(T) is Planck's law through the CIE 1931 matching functions (the Wyman-Sloan-Shirley fit dispersion already uses) to linear sRGB, its brightest channel 1, as pbrt-v4's `BlackbodySpectrum` normalises by its peak; it matches Mitchell Charity's [blackbody colour table](http://www.vendian.org/mncharity/dir3/blackbody/) (1000 K: 255 47 0 here, 255 56 0 there; 1900 K: 255 135 0; 6500 K: 255 249 254, his 255 249 253). The glow is added where delta tracking makes a real collision (the collision estimator in Novák et al.'s 2018 STAR; pbrt-v4's `VolPathIntegrator` adds σₐLₑ/σ_maj at every tentative collision instead). Animate it with movie.py: `offset 0 {-1.9*t} 0` makes the flames rise and lick. **Lighting the scene:** a small fire is found rarely by path-traced bounces, so the surfaces near it come out noisy. `light_proxy` on the volume is the cheap fix: put a sphere light at the fire's core with `blackbody K S` (its colour: the same blackbody, times S) and `falloff D` (new on any sphere or rectangle light: its radiance is fixed, so its light falls off as 1/d², and `color` is what it gives D away; without `falloff` mray's lights give the same light at every distance). Next-event estimation then lights the logs, the ground and the smoke with it (shadows from the logs included), and the volume's own glow is counted only where the light cannot stand in for it (seen by the camera or through mirrors and glass), so nothing is lit twice. A flicker is a movie.py expression on S. Smoke above a fire is a second volume. **Flames as ribbons:** `noise_stretch X Y Z` scales each axis of a volume's noise domain (y < 1 draws it out into upright tongues; default 1 1 1), `taper_top T` narrows a box at the top by T, and `flame_sheet LEVEL WIDTH INTERIOR` keeps the gas only in thin sheets near a level set of the noise, σt = density × min(1, gate × (exp(−((n − LEVEL)/WIDTH)²) + INTERIOR)), like a flame's reaction zone, folding and twisting; gate is the envelope (edges, `height_falloff`) torn by a second noise m at half the frequency, smoothstep over 0.25 of e + 0.8 (2m − 1) − `density_threshold`, so licks break off at the top, and m takes n's place in the temperature. All three default off. Demo: `scenes/make_fire.py` writes a campfire at dusk (seven lathe-turned logs leaning in over a bed of glowing coals, three burnt-down ones, a ring of rough stones, two `flame_sheet` volumes, thin smoke, a proxy light in the core and a weak one in front of the logs) and a candle on a dark table (subsurface wax, a cup beside it): [docs/notes/fire.png](docs/notes/fire.png) (`tools/fire_sheet.sh`; 480 px, about 16 s the candle and 84 s the campfire on 8 threads), and a seamless 2 s loop of the campfire, its ribbons rising and its light flickering: [docs/notes/fire.gif](docs/notes/fire.gif) (`tools/fire_gif.sh`: it renders `scenes/movie_campfire.ray` for 4 s and cross-fades the halves, loop(t) = (t/2) F(t) + (1 − t/2) F(t + 2), because the drifting noise never repeats by itself). The candle's flame is a teardrop because its box is `taper`ed and its heat runs out before the top (TOP 300 K); its faint blue base is a second, small sphere volume with a plain blue `emission` (burning gas is not a blackbody), and its halo is `bloom`. Known limits: the volume's glow is not sampled as a light (the proxy is placed by hand; pbrt-v4 does not sample volume emission either); the flame's density shadows its own proxy light a little, so keep a fire's `density` low and its `emission` high; a blackbody flame is orange to yellow-white, never blue (add the blue as a plain `emission` volume); don't put an emitting surface (`emission` on a material) inside a flame: collisions right beside it sample it at almost no distance, the clamp flattens them, and it comes out a flat white patch (the campfire's flame volumes have albedo 0, and its coals and log ends are only dim emitters; no patches seen there). Beside CC0 and public-domain reference photos from Wikimedia Commons ([A campfire in the mountains](https://commons.wikimedia.org/wiki/File:A_campfire_in_the_mountains.jpg), Dudley, public domain; [Fire and logs at night](https://commons.wikimedia.org/wiki/File:Fire_and_logs_at_night_(Unsplash).jpg), Sandis Helvigs, CC0; [Campfire at La Serrana Eco Farm](https://commons.wikimedia.org/wiki/File:Campfire_at_La_Serrana_Eco_Farm_and_Hostel,_near_Salento,_Qu%C3%ADndio,_Colombia_(Unsplash).jpg), Dan Gold, CC0): [docs/notes/fire-vs-ref.png](docs/notes/fire-vs-ref.png). No `temperature`: volumes render byte for byte as before. Code: `src/volume.h`, `src/volume.cc`, `src/spectrum.h` (`blackbodyRGB`), `src/path.cc`.
- **Caustics:** `caustic_photons N` (default 0 = off) adds a caustic photon map (Jensen 1996/2001): N photons are traced from the lights (point, area, directional and emissive) toward the glass, liquid and mirror surfaces, and stored where they land on a diffuse surface after at least one specular bounce. At a path's first diffuse hit the k nearest photons give the light focused there (cone filter); the path tracer no longer adds that same light through glass, so it is not counted twice. `caustic_k K` (default 64) photons per estimate, `caustic_radius R` the largest search radius (default 5% of the glass's bounding radius). The same seed gives the same map for any thread count. A coloured liquid's tint is `refract_extinct R G B` (what is left per unit length, Beer's law). Only glass, liquids and true mirrors (reflectivity >= 0.5, no gloss) count: light through a faintly reflective or glossy surface is path traced as before. Known limits: fog does not dim or scatter the photons (caustics in fog are too bright); metal and NPR surfaces don't receive them; with mray's no-falloff lights the map's caustics are scaled by the whole path length, the path tracer's (at later bounces) by the distance from the glass, so the two differ in brightness (the map's match the direct light). Demo: `scenes/caustics_wine.ray`, a glass of red wine under two warm lamps, whose overlapping shadows hold the red light the wine focuses ([docs/notes/caustics.png](docs/notes/caustics.png): 960 px in about 35 s on 8 threads). Code: `src/photon.cc`.
- **Studio and sky lighting (HDR environment maps):** `environment FILE.hdr` lights the scene with a photograph of a whole surrounding: an equirectangular Radiance `.hdr` (a photo studio's soft boxes, an outdoor sky with the sun). Every ray that leaves the scene (camera, bounce, mirror and glass rays) takes its colour from the map, and every hit (and fog scattering) also samples the map directly, in proportion to its brightness, combined with the bounce by multiple importance sampling, so a small sun or soft box lights cleanly instead of as noise. The sampling follows pbrt-v4's image infinite light (a piecewise-constant 2D distribution over the image), on the equirectangular map with pbrt-v3's sin θ weighting. `environment_rotate DEG` turns the map about +y, `environment_intensity S` scales it (default 1), `environment_visible off` hides it from camera rays (they see `background`; reflections, refraction and the lighting keep the map). The orientation is Blender's and Poly Haven's (the image's centre column looks along +x). The map's values are linear radiance, not decoded from sRGB. Path only (Whitted says it ignores it); no `environment` line: the image is byte for byte as before. Get the two demo maps (CC0, from [Poly Haven](https://polyhaven.com), 2k) with `make fetch-hdri`; `scenes/make_hdr_env.py` writes `metals_path.ray`, `metals_studio.ray`, `metals_sky.ray` and `caustics_studio.ray`: [docs/notes/hdr-env.png](docs/notes/hdr-env.png) (960 px, about 20 s each on 8 threads; the caustics glass about 150 s). The `.hdr` reader is [stb_image](https://github.com/nothings/stb) (public domain / MIT, `third_party/stb/`); OpenEXR is not read. Not done: the map does not emit caustic photons (light it focuses through glass comes from path tracing only, so it is noisier than a lamp's), and pbrt-v4's MIS-compensated distribution. Known limits: `clamp_indirect` caps a sun seen in a mirror, glass or smooth metal (it arrives by the bounce, after the first hit) while a rough surface gets it unclamped by the light sample, so set `clamp_indirect 0` when the sun's exact energy in reflections matters; area lights (`size`/`radius`) don't block the map's light samples, as they already don't block each other's. Code: `src/env.h`, `src/env.cc`.
- **Dispersion (rainbows through glass):** `dispersion ABBE` in a glass or liquid's `begin_material` makes its index depend on the wavelength, so white light through a prism fans out into a rainbow and a cut gem throws coloured fire. `refract_index` is then n_d (the index at 587.6 nm) and ABBE is the Abbe number V_d = (n_d − 1) / (n_F − n_C) that glass catalogues list: about 60 for crown and window glass (BK7 64.2), 25 to 30 for dense flint (SF11 25.7), 55 for diamond and for water; lower means a wider rainbow. From the two, Cauchy's n(λ) = A + B / λ² is fitted (for BK7 it gives 1.53094 at 400 nm, against 1.53085 from Schott's Sellmeier formula). `dispersion 0` or no line: off, and the image is byte for byte as before.
  - How: hero-wavelength spectral sampling (Wilkie et al., "Hero Wavelength Spectral Sampling", EGSR 2014), collapsed to the hero wavelength at a dispersive refraction as pbrt-v4 does (`SampledWavelengths::TerminateSecondary()` in its dielectric BxDF). The renderer stays RGB: a path picks one wavelength at the first dispersive surface it meets (stratified over the pixel's samples like the other path dimensions), its throughput takes that wavelength's RGB weight, and every dispersive surface after that refracts it with n(λ). The caustic photons do the same, so caustics through dispersive glass split into rainbows. Paths that never meet a dispersive surface stay RGB as before.
  - Wavelength to RGB: Wyman, Sloan and Shirley's analytic fit of the CIE 1931 matching functions (JCGT 2013), to linear sRGB, negatives clipped, each channel scaled to a mean of 1, so white light stays white on average. Wavelengths are drawn from 360 to 830 nm in proportion to R + G + B, so the rainbow adds colour noise and no brightness noise. Code: `src/spectrum.h`.
  - Demo: `python3 scenes/make_dispersion.py` writes a flint prism lit through a slit (`scenes/dispersion_prism.ray`), a brilliant-cut gem under the studio HDRI (`scenes/dispersion_gem.ray`; `make fetch-hdri`) and the caustics wine glass with dispersion on (`scenes/caustics_wine_dispersion.ray`, with twice the photons and twice `caustic_k`: each photon through dispersive glass carries one saturated wavelength, so an estimate needs more of them to avoid colour speckle); `tools/dispersion_sheet.sh` renders them into [docs/notes/dispersion.png](docs/notes/dispersion.png) (960 px each, times on the sheet).
  - Not done: Whitted ignores `dispersion`; the full hero scheme (four wavelengths per path, MIS between them) is not used, so a dispersive path carries one wavelength and is noisier in colour than pbrt-v4's; fully spectral lights and materials; the HDR map's light through a gem comes from path tracing only, as for any glass (the map emits no photons).
- Pair it with `--denoise`: about 30 s for the Cornell box at n 4. Comparison: [docs/notes/path-tracing.png](docs/notes/path-tracing.png).
- Known, not tuned: the Cornell cube's contact with the floor reads weak (its cast shadow falls under and behind it with this lighting); at low samples the denoiser leaves a few specks and glints (still life: back wall, table reflection under the glass); contrast is set only by the `agx` curve below.

**Tone mapping:** `tonemap none|aces|agx` and `exposure EV` (in the scene, or `--tonemap`, `--exposure`). Applied after the denoiser, before the 8-bit write. `none` (default) is the old output: ×2^EV, clamped, no sRGB step. `aces` is Stephen Hill's fit of the ACES RRT/ODT (from MJP's BakingLab, MIT licence). `agx` is an **AgX-style** transform written for mray after Troy Sobotka's AgX method (inset, log2 over AgX's 16.5 stops, a sigmoid with deep blacks, outset); it is not bit-exact AgX. Both end in the sRGB transfer, so with them the scene's colours are read as sRGB and decoded to linear first, and look as written. Prefer `agx` for new path-traced scenes. Code: `src/tonemap.h`; curve before and after tuning: [docs/notes/path-tracing-agx-before-after.png](docs/notes/path-tracing-agx-before-after.png).

**Bloom and glare:** a glow around bright things, made on the finished linear image, after the denoiser and before the tone map, so it works in any scene. Off by default; scenes without it render byte for byte as before.
- `bloom S`: strength (0 = off). Adds S x the mean of five Gaussian blurs of the glowing pixels, from `bloom_radius`/16 up to `bloom_radius` wide: a tight core and a wide soft skirt, round even around a square lamp.
- `bloom_radius R`: the widest blur's sigma as a fraction of the image width (default 0.08).
- `bloom_threshold T`: luminance, after `exposure`, above which pixels glow (default 1, with a soft knee from T/2 to 3T/2).
- `glare S` and `glare_streaks N` (4, 6 or 8; default 6): spikes like a camera aperture's diffraction, from the same bright pixels.
- In the scene (frame or scene block) or as `--bloom`, `--bloom-radius`, `--bloom-threshold`, `--glare`, `--glare-streaks`, which override the scene. Whitted's colours stop at 1, so give it a threshold below 1 (about 0.7). In path mode `clamp_indirect` caps how bright a mirrored lamp is, and so how much it glows.
- Before and after on Dave's eye (`tools/bloom_sheet.sh`): [docs/notes/bloom.png](docs/notes/bloom.png). The sheet switches off the Phong highlight of the floor and mirrors, so the only halo is bloom's. At 480 x 480 on 8 threads bloom took about 35 ms and bloom with glare 130 ms; at 1920 x 1920, under 0.5 s.
- Written by hand, no new dependency (`src/bloom.cc`): the sum of widening blurs follows Jimenez (SIGGRAPH 2014), the streaks Kawase's light-streak filter (GDC 2003).

**Stippling:** a `begin_stipple` block in a material (`spacing` in world units, `hb`/`hf` tone as in hatching, `jitter` 0 to 1, `seed`, `ink_color`/`paper_color`/`paper_mix`) draws the shaded tone in ink dots instead of lines; see `src/stipple_set.h`.
Dots are cut from a hashed 3D grid of balls fixed in each object's own frame (Worley's cellular lookup), so they don't swim in movies; darker tone, bigger and more dots. Demos: `scenes/stipple.ray`, `scenes/stipple_copper.ray`, `scenes/marble_bust_stipple.ray`.

**Procedural textures:** a `begin_texture noise|turbulence|marble|wood|checker` ... `end_texture` block in a material sets its colour from a solid 3D pattern (`scale`, `octaves`, `turbulence`, `rings`, `axis`, `seed`, `color_a`/`color_b` or `ramp t r g b` stops; all in `src/procedural_texture.h`).
The pattern is computed in the object's own frame, so it sticks to the object in a movie. `bump S` also tilts the normal by the pattern. It combines with `subsurface` (marble), soft shadows, DOF, hatching and stippling.
The noise is Ken Perlin's Improved Noise (2002), ported from his reference code. Demo: `scenes/procedural_textures.ray` → [docs/notes/procedural-textures.png](docs/notes/procedural-textures.png) (880x400, 12 to 84 s on 4 threads, depending on the load on the shared laptop).

**Surface relief (bricks, bark, hammered metal):** image textures and normal maps on meshes, bump on any material in path mode, and displacement at load.
- In a mesh's `begin_material` (needs OBJ texture coordinates, `vt`): `texture_map FILE` sets the colour from a PNG or JPEG (sRGB, like `color`); `normal_map FILE [strength S]` tilts the normal from a tangent-space normal map in the OpenGL convention (green = +v; Poly Haven's `nor_gl`), S scaling the tilt; `uv_scale SU [SV]` repeats both SU x SV times. Images wrap and are filtered bilinearly; a file named twice is loaded once. Code: `src/image_texture.h`, `src/material.h`.
- Tangents: each face's dP/du from its UVs (Lengyel 2001), summed over the faces that share a vertex and UV, made orthogonal to the corner normal, with the bitangent's sign per face. That is MikkTSpace's idea (Mikkelsen, "Simulation of wrinkled surfaces revisited", 2008; mikktspace.com) without its exact splitting and weighting, so a map baked by MikkTSpace on a low-poly curved mesh can show faint seams. Code: `src/mesh.cc`.
- `displace FILE AMOUNT` and `subdivide N` in `begin_mesh`: at load, every triangle is split into 4, N times (default 6), each vertex moved along the normal by (height − 0.5) × AMOUNT world units (height = the map's red channel at its UV), and the normals recomputed. Real geometry, so it casts shadows and shows a silhouette; the cost is triangles (a 2-triangle panel at `subdivide 8` is 131,072) and load time. Vertices are split where the UVs are, so a UV seam can open a hairline crack if the map does not tile there. See `src/mesh.h`.
- `bump S` in a `begin_texture` (procedural textures, above) now works the same in path mode for plain, `plastic`/`clearcoat` (principled layers) and `metal` materials. In path mode a bumped or normal-mapped surface drops light that would come from below its true surface and softens the shadow terminator, following Chiang, Li and Burley, "Taming the Shadow Terminator" (SIGGRAPH 2019 talk; Cycles uses it too). Without relief the image is byte for byte as before.
- Demo: `make fetch-textures fetch-hdri`, then `tools/surface_relief_sheet.sh` (it runs `scenes/make_surface_relief.py`) → [docs/notes/surface-relief.png](docs/notes/surface-relief.png): a brick panel flat | normal-mapped | displaced, copper plain | hammered (noise bump), and bark on a cylinder, under a raking light; times on the sheet.
- Not done: displacement by a procedural texture (images only), or on the fly; normal maps on spheres and `begin_poly` (no UVs there); Whitted mode uses the maps but not the terminator fix.

**Render a movie:** `make movie` (or `./movie.py scenes/movie_copper_orbit.ray [--frames N] [--fps F] [--seed S] [--still SECONDS]`) renders an animated scene to `renders/movies/<scene>.mp4`, frames beside it.
A movie scene is a normal `.ray` plus a `begin_animation` block of keyframe tracks (`track angle` / `key 0 -40 ease_in_out` / `key 5 320` / `end_track`; eases: linear, ease_in, ease_out, ease_in_out, step).
Anywhere in the scene, `{expression}` is replaced per frame, using the track names, `t` (seconds), `u` (0 to 1) and math: `position {7*sin(rad(angle))} {lift} 0`.
The seed is fixed per movie, so frames don't flicker. Needs `ffmpeg` and `magick`. The format is documented at the top of `movie.py`.

`./mray` reads one scene on stdin and writes a `.ppm` to stdout, with progress on stderr.

| Flag | |
|---|---|
| `--threads N` | worker threads (default: one per hardware thread) |
| `--seed S` | random seed. The same seed gives the same image for any thread count |
| `--sampling fixed` | take the scene's full `n` x `n` samples in every pixel, as the original did. The default is `adaptive` |
| `--threshold T` | adaptive: colour difference (0 to 1, default 0.06) that triggers full sampling |
| `--accel A` | `brute`, `bvh` or `embree`: how rays find what they hit (below) |
| `--integrator I` | `whitted` (default) or `path` (path tracing); overrides the scene. `--max-bounces N`, `--clamp-indirect X` likewise |
| `--tonemap T` | `none` (default), `aces` or `agx`; `--exposure EV`. Override the scene |
| `--bloom S` | glow around bright pixels (0 = off); `--bloom-radius R`, `--bloom-threshold T`, `--glare S`, `--glare-streaks N`. Override the scene |
| `--grain-frame N` | which frame the `film_grain` is for (with `--seed`); `movie.py` passes it |

The default build is `-O3 -march=native -flto`, tuned to the machine it is built on. For a portable binary: `make CXXFLAGS=-O2 LDFLAGS=`.

`--accel brute|bvh|embree` picks how rays find the surface they hit (default `embree`, or `bvh` when built without Embree):

| `--accel` | What |
|---|---|
| `brute` | the original loop: every ray tests every object (kept for comparison) |
| `bvh` | our own bounding volume hierarchy (SAH build, `src/accel_bvh.cc`) |
| `embree` | Intel Embree 4 (`src/accel_embree.cc`) |

All three give the same image. `scenes/heavy_field.ray` (about 4000 polygons) shows the difference.

## From Blender

Lay a scene out in Blender, render it in Verdigray. One command exports the active camera's scene (Blender 5.2, here the flatpak; headless):

```sh
flatpak run --command=/app/blender/blender org.blender.Blender -b room.blend \
    --python tools/blender/export_verdigray.py -- out/room
cd out/room && ../../mray < scene.ray | magick - -flip ../room.png    # render from inside the export
```

(`--command=/app/blender/blender` matters: the flatpak's own launcher changes directory, so relative paths would not be found. With another Blender, just call `blender`.) Add `--samples N` or `--width PX` after the output directory to override the render settings.

![Blender Cycles and Verdigray, the same test room](docs/notes/blender-bridge.png)

The test room is `tools/blender/test_room.blend`, built by `tools/blender/make_test_room.py`; 960 x 640 on a shared 8-thread laptop with other work running (Cycles' time includes Blender starting up).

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
- Hair, particles, volumes, point clouds; orthographic or shifted cameras; motion blur and animation (one frame: the saved one).
- Per-object ray visibility, light linking, light node trees, area-light spread, a sun's angular size.
- Area lights are geometry here: one in view shows as a glowing panel (Cycles hides it; the exporter warns), and it blocks light from behind it.
- The picture is not pixel-identical. Verdigray's AgX is AgX-style, with more contrast than Blender's: a linear 0.01 / 0.03 / 0.18 / 1.0 comes out as 6 / 26 / 118 / 227 of 255 here and 18 / 42 / 118 / 197 in Blender 5.2, so shadows are deeper, highlights brighter and colours stronger.

The structure and unit conversions (walk the evaluated depsgraph, triangulate with corner normals, bake world matrices, point intensity P / 4π, area radiance P / πA, lens radius = focal length / 2N) follow the [Mitsuba 3 Blender add-on](https://github.com/mitsuba-renderer/mitsuba-blender) (`mitsuba_blender/convert/export/`); the code is written for Verdigray, not copied.

## Features

- Spheres and polygons, Phong shading, point and directional lights, shadows; soft shadows from area lights (`radius`, `size`); subsurface scattering (`subsurface`)
- Mirror reflection, glossy reflection, refraction through dielectrics (Shirley)
- Stochastic super-sampling (`n` x `n` jittered samples per pixel, `n` set in the view block). Adaptive: 4 samples per pixel first, the full `n` x `n` only where samples or neighbouring pixels differ
- Motion blur, in Whitted and path mode: per-ray time, moving spheres and polygons (below)
- Hair and fur in path mode (`begin_hair`: Embree curves, the Chiang 2016 hair BSDF; below)
- Lens character: polygonal and cat's-eye bokeh, chromatic aberration, vignetting, film grain, distortion (below)
- Thin-film iridescence in path mode (`thin_film`: soap bubbles, oil slicks, tempered and anodised metal, iridescent clearcoat; Belcour & Barla 2017; below)
- OBJ meshes (`begin_mesh`, tinyobjloader): 250k triangles load in about 0.25 s; see `scenes/marble_bust.ray` and `src/mesh.h`
- Texture-mapped spheres (`.ppm` textures)
- Tone shading and silhouette edges
- Ray-traced **copperplate engraving** hatching (`begin_hatch` / `begin_lamina` blocks)
- BVH / Embree ray acceleration (`--accel`)
- Multi-threaded rendering (16x16 pixel tiles on a work queue across all cores; per-thread random numbers, so renders are reproducible with `--seed`)

The scene format is plain text; see `scenes/ass4_refract.ray` (engraving) and `scenes/desert_1.ray` for annotated examples.

**Motion blur:** every camera sample gets a time in the shutter interval, and moving objects are intersected where they are at that time, so shadows, reflections and refractions of a moving thing smear too. The 2007 renderer had this already (`time_xform`, a 4x4 matrix for where a sphere or polygon has got to at time 1; [gallery](docs/gallery/03-supersampling-and-motion-blur.md)), and path mode uses it as well.
- **In movies:** `shutter S` in the animation block, or `./movie.py ... --shutter S`: the shutter stays open for the fraction S of the frame interval, from the frame's time on (0.5 is a film camera's 180 degree shutter). Default 0 = off: frames are exactly what they were. The script expands the scene at `shutter_steps K` + 1 times across the shutter (default 4) and passes each moving sphere and polygon its later states.
- **In a `.ray` file:** `motion_sphere x y z r` (centre and radius at the next time key) or `motion_transform <16 numbers>` (like `transform`, at the next key), repeated for more keys, equally spaced over the shutter. Points move in straight lines between keys, so a few keys make a turning blade follow its arc. Face normals turn with the object (with the old `time_xform` they stay as at time 0, as in 2007).
- Embree gets moving objects as motion-blurred geometry (one time step per key); `bvh` and `brute` give the same image. In path mode the times come from the per-pixel Sobol sampler (Owen-scrambled), so even the adaptive pass's first 4 samples cover the whole shutter; Whitted keeps its 2007-style shuffled time slices.
- Demo: `tools/motion_blur_sheet.sh` → [docs/notes/motion-blur.png](docs/notes/motion-blur.png): a propeller (`scenes/movie_propeller.ray`) sharp | blurred, and a frame of the Dave's eye orbit. At 24 fps the eye's bob moves under a pixel in half a frame, so the sheet also shows an exaggerated shutter. Propeller 15 s sharp, 22 s blurred (480 px, n 12); Dave's eye 12 s sharp, 19 s with `--shutter 0.5` (640 px, n 6); 8 threads, denoised.
- Not blurred: the camera (so the orbit itself stays sharp), lights, meshes, volumes, materials. `movie.py` names what moves but is not blurred. Moving emissive surfaces are not sampled as lights, and caustic photons see moving objects at time 0. An image texture on a moving sphere is still mapped about its time-0 centre.

**Hair and fur (path mode):** a `begin_hair` ... `end_hair` block in the scene grows strands and draws them as Embree's round B-spline curves; a hair BSDF shades them.
- Where strands grow: `on_sphere CX CY CZ R`, `on_rect P E F` (the parallelogram P + aE + bF, strands along E x F), or `on_previous` (the faces of the poly or mesh just before the block, by area, or that sphere).
- What they look like: `count`, `length`, `length_jitter`, `root_width`/`tip_width` (diameters), `direction X Y Z` (instead of the surface normal), `spread`, `curl R` with `curl_turns T` (a helix), `clump C` with `clump_size K` (tips pulled toward a guide strand), `gravity G` (bends toward -Y by about G radians), `segments`, `seed`. All in `src/hair.h`.
- The material inside the block is a hair fibre: `eumelanin E` and `pheomelanin P` (pigment amounts: blonde about 0.3, brown 1.3, black 8; red hair adds pheomelanin), or `hair_color R G B` directly; `hair_roughness` (longitudinal, default 0.3), `hair_azimuthal_roughness` (0.3), `hair_scale_angle` (cuticle tilt, 2 degrees), `hair_ior` (1.55).
- The BSDF is Chiang, Bitterli, Tappan and Burley, "A Practical and Controllable Hair and Fur Model for Production Path Tracing" (EGSR 2016), on Marschner et al., "Light Scattering from Human Hair Fibers" (SIGGRAPH 2003): the R, TT and TRT lobes plus the rest, so the white primary highlight and the coloured secondary one sit apart along the strand. Ported from pbrt-v4's `HairBxDF` (Apache 2.0, credited in `src/hair_bsdf.h`) rather than derived again; double precision and RGB here.
- A hair block is one object to `--accel` (all three work): inside, the strands are their own Embree scene. So hair needs Embree at build time; without it the block is skipped with a warning. A ray leaving a strand ignores the segment it left (Embree reports a tube's far wall, and the BSDF already covers the light's way through the fibre).
- Fur on boxes: `scenes/make_fur_creature.py` writes `scenes/fur_creature.ray`, a sitting critter of 15 cubes under the studio HDRI and a warm key light (`on_previous` on each box, `on_rect` where one face needs two colours) → [docs/notes/fur-creature.png](docs/notes/fur-creature.png): 106,700 strands, 960 px, 19 CPU-minutes.
- Demo: `tools/hair_sheet.sh` (it runs `scenes/make_hair.py`; `make fetch-hdri` first) → [docs/notes/hair.png](docs/notes/hair.png), under the studio HDRI: a fur ball (40,000 curly, clumped strands on a sphere, 73 s), blonde, brown and black swatches by melanin alone (3 x 6,000 strands, 52 s), a shag rug (60,000 fibres, 185 s); 480 px, 64 samples a pixel, 8 threads, denoised.
- Not done: Cem Yuksel's `.hair` files, colour from root to tip, motion blur of hair, caustic photons on hair. **Whitted has no hair model**: it draws the strands as plain Phong tubes in the material's `color`. Scenes without `begin_hair` render byte for byte as before.

**The cheetah:** `scenes/make_cheetah.py` builds a cheetah sitting on a rock at golden hour, all from code: a smooth blend of ellipsoids and tapered capsules meshed in Python, markings cut into the mesh, fur and grass as `begin_hair`, flat-topped acacias, and a generated sunset `.hdr`. Nothing is downloaded.
- `tools/cheetah_hero.sh` → [docs/notes/cheetah.png](docs/notes/cheetah.png): the view from behind, 1920 x 1080, 261,701 strands, 36 samples a pixel, denoised, light vignette and film grain; 561 s on 8 threads (plus a few minutes of Python to build the scene).
- `tools/cheetah_sheet.sh` → [docs/notes/cheetah-concepts.png](docs/notes/cheetah-concepts.png): the four concepts it was picked from.
- Both use `--sampling fixed`: in sunlit fog the adaptive sampler stops early and the denoiser leaves speckle on dark surfaces.

**Thin-film iridescence (path mode):** `thin_film D N` in a `begin_material` puts a film D nanometres thick, of index N, on the surface. Light reflected by the film's top and bottom interferes, so the Fresnel term becomes a rainbow that shifts with the angle and the thickness: soap bubbles, oil on water, the temper colours of steel, anodised titanium, beetle shells, chameleon car paint.
- The film's reflectance is Belcour and Barla, "A Practical Extension to Microfacet Theory for the Modeling of Varying Iridescence" (SIGGRAPH 2017): the Airy sum of the waves bounced inside the film, integrated against the colour matching functions analytically in Fourier space, so a thick or varying film fades to its mean colour instead of aliasing into colour noise. s and p polarisations are kept apart; the base may be a dielectric or a metal (its complex index from the metal's F0 by Gulbrandsen's "Artist Friendly Metallic Fresnel", JCGT 2014). The result is white-balanced so that no film (or a very thick one) is the ordinary, colourless Fresnel. `tools/thin_film_check.cc` checks it against a brute-force complex Airy integral at every 0.25 nm (agrees to 0.02).
- Where the film goes: on the `clearcoat` if the material has one, else on the `metal` or `plastic` base's specular, else on a glass (`refract_index`). Typical numbers: soap water 1.33 at 300 to 700 nm; oil 1.45 over water (`plastic_ior 1.33`); iron oxide 2.6 at 20 to 60 nm on steel (straw, bronze, purple, blue); titanium dioxide 2.5 at 30 to 150 nm on titanium.
- `thin_film_noise S A`: the thickness varies as D (1 + A w), w a swirled (domain-warped) Perlin fBm at the object-space point times S, so a bubble's colours swirl and a slick has bands.
- `thin_walled on`, on a glass: a sheet with no inside. A soap bubble is one sphere with `refract_index 1.33`, `refract_extinct 0 0 0`, `thin_walled on` and `thin_film 400 1.33`: the sheet is the film (air, film, air), and what it doesn't reflect goes straight through, unbent and unabsorbed. Without `thin_film`, a thin pane of the glass's index (both faces). Shadow rays pass thin-walled sheets, dimmed by their transmission, and what the camera sees through a bubble is still seen directly (lights and the environment keep their camera visibility and MIS weights). I chose one sheet over two concentric spheres because a real bubble wall is far thinner than any gap two spheres could leave, and two spheres would refract twice and add a second film.
- Demo: `tools/iridescence_sheet.sh` (it runs `scenes/make_iridescence.py`; `make fetch-hdri` first) → [docs/notes/iridescence.png](docs/notes/iridescence.png), soap bubbles against the partly cloudy sky HDRI with a softbox behind the camera (3 s); under the studio HDRI, an oil slick on a dark wet floor with a tempered-steel and an anodised-titanium ball (8 s), chameleon car paint and a beetle shell, both a film on the clearcoat (8 s); 480 px, up to 64 samples a pixel, 8 threads, denoised. All three add white softboxes: a film shows its colours only where it reflects something bright, and the studio map is mostly dark.
- Not done: Whitted mode and the caustic photon map ignore the film (the photon map treats a thin-walled sheet as plain glass; the fog's in-scatter shadow rays treat it as opaque), a film on a Phong material, thickness drainage under gravity, multilayer stacks. Materials without these words render byte for byte as before.

**Lens character:** words in the view block that make a picture look filmed. All off by default; old scenes render byte for byte as before (`src/lens.h`).
- Bokeh: `aperture_blades N` makes out-of-focus highlights N-gons, `aperture_rotation D` turns them (degrees), `bokeh_cat_eye C` (0 to 1) clips the aperture toward the frame's edges into cat's eyes. All three need `aperture` and `focus_distance`.
- `chromatic_aberration S`: red magnified by 1 + S, blue by 1 - S (try 0.003). Lateral colour only, done on the finished linear image across a spread of wavelengths: that is exactly what a wavelength-dependent magnification does, and tracing it would cost three rays a sample or add colour noise. No longitudinal (focus) colour.
- `vignette S` (0 to 1): artistic cos^4 darkening, S = 1 leaving the corners 25%. `natural_vignette S`: the physical cos^4 law at the view's real field angle. Both before the tone map.
- `film_grain S [size]`: grain after the tone map, strongest in the mid tones; S about 0.02, `size` in pixels (default 1.5; use about 2 at 4K). Fixed by `--seed` and `--grain-frame N`; `movie.py` passes the frame number, so the grain moves while the sampling noise stays put.
- `lens_distortion K`: K > 0 barrel, K < 0 pincushion.
- Small bright lights far out of focus need `--sampling fixed`: adaptive sampling's 4 first samples mostly miss them, and the bokeh disc comes out blotchy.
- Demo: `tools/lens_sheet.sh` (it runs `scenes/make_lens.py`) → [docs/notes/lens.png](docs/notes/lens.png): the penumbra wine still life with small lamps behind it, clean pinhole | lens character, with enlarged crops.

**Soft shadows:** give a `position` light a size inside `begin_light`: `radius R` (a sphere), or `size W H` with `normal x y z` (a rectangle, default normal `0 -1 0`).
Shadow rays then go to jittered points on the light; `shadow_samples N` per light (default 16, rounded to an n x n grid) sets how many per shading point, and the fraction that gets through dims the light.
Without a size a light is the old point light, unchanged. Demo: `scenes/soft_shadows.ray`, `scenes/soft_shadows_copper.ray`; before/after in [docs/notes/soft-shadows.png](docs/notes/soft-shadows.png).

**Metals:** `metal copper|gold|silver|aluminium|iron` (or `metal R G B`, the F0 colour) in a `begin_material` makes a physically based GGX microfacet metal (Walter 2007; Smith G2, Heitz 2014; Schlick Fresnel; F0 from Hoffman's SIGGRAPH 2012 course notes). `roughness r` runs 0 (mirror) to 1.
Brushed metal: `roughness_uv u v` (u along the grain) with `tangent x y z`, or `brush_center x y z` for spun circles. Reflections use visible-normal sampling (Heitz 2018), `metal_samples N` rays (default 8), seeded like everything else; area lights mix light and BRDF samples (MIS).
Demo: `scenes/metals.ray` → [docs/notes/metals.png](docs/notes/metals.png) (960x640, n 6: 58 s on 6 threads). Code: `src/microfacet.h`, `src/metal.cc`. Other materials are unchanged.

**Clearcoat, sheen and soft plastics (path mode):** principled-style layers in a `begin_material`, after Burley's Disney BRDF (SIGGRAPH 2012, 2015) and Blender Cycles' Principled BSDF, on the GGX code above.
- `plastic`: a dielectric base, the material's `color` (or texture) as a diffuse under a GGX specular with Fresnel (`plastic_ior N`, default 1.5, so F0 = 0.04) and `roughness r` as for metals. The diffuse fades where the reflection grows (Ashikhmin-Shirley coupling, as pbrt-v3's FresnelBlend), so a glossy toy plastic doesn't glow at the edges.
- `clearcoat W` (0 to 1) and `clearcoat_roughness R` (default 0.03): a thin, white second specular lobe (IOR 1.5) over any base, metal included: car paint, varnish. What it reflects is taken from the layers under it (Cycles' albedo scaling).
- `sheen W`, `sheen_tint T` (white to the base colour's hue, default 0.5) and `sheen_roughness R` (default 0.5): a soft rim for cloth and velvet, the "Charlie" sheen (Estevez and Kulla, SIGGRAPH 2017) with Neubelt and Pettineo's visibility, as Filament and glTF's KHR_materials_sheen use it; the base is dimmed by the sheen's own albedo (tabulated per material).
- One lobe is picked per bounce by its albedo (VNDF for the GGX lobes, cosine for the diffuse and sheen) and combined with the light samples by MIS. A layered material has no Phong highlight, `reflectivity` mirror, `subsurface` or caustic-map lookup in path mode. Not done: energy compensation for very rough GGX (Kulla-Conty; a very rough plastic reads slightly dark), coat tint or absorption, metallic flakes. **Whitted ignores the layers**: give the material `ambient`/`phong` too and Whitted shades it as before. Materials without these words render byte for byte as before.
- Demo: `python3 scenes/make_layered.py` writes five shader balls under the studio HDRI (`make fetch-hdri`); `tools/layered_sheet.sh` renders them into [docs/notes/layered-materials.png](docs/notes/layered-materials.png): matte plastic, glossy soft plastic, red car paint (a red metal under a clearcoat), varnished wood (the `wood` solid texture as a rough plastic under a clearcoat), velvet. 480 px, n 6, denoised: 11 to 13 s each on 8 threads. Code: `src/principled.h`, `src/path.cc`.

**Specular strength:** `specular S` in a `begin_material` scales the Phong highlight (default 1; `0` = matte; `phong 6` with `specular 0.1` gives a broad soft sheen). A hatched material with `specular 0` is tone-only, with no highlight spots.

**Subsurface scattering (marble, wax, skin):** in a `begin_material` with `ambient`/`phong`, `subsurface R G B radius strength`: `radius` is the scatter width in scene units, `R G B` scale it per channel (`1 .7 .5`: red travels furthest), `strength` 0..1 is the share of the diffuse that scatters; `subsurface_samples N` (default 16) trades noise for time.
Light entering the surface nearby (Christensen-Burley profile, probe rays as in pbrt) leaves at the shading point, so thin parts glow when lit from behind and the hatching thins where they do.
Demo: `scenes/subsurface.ray`, `scenes/subsurface_copper.ray`; diffuse vs subsurface in [docs/notes/subsurface.png](docs/notes/subsurface.png).

### Copperplate parameters

These follow Leister, "Computer Generated Copper Plates" (1994), Eq.2-5. Each pixel's tone is κ = ∪ᵢ cᵢbᵢ ∪ r·c0 + Σᵢ dᵢbᵢ + r·d0 + (h−hb)·hf. Paper (white) is where κ ≥ 0.5; ink is everywhere else. Background and a recommended recipe are in [docs/notes/leister-check.md](docs/notes/leister-check.md).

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
- `scenes/leister_crosshatch.ray` is a minimal cross-hatch example.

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
