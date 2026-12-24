# mray --gpu

`mray --gpu` renders the image (path tracing or Whitted) on an NVIDIA GPU with OptiX 9 and CUDA. It renders
into mray's own image and AOV buffers, so denoising, chromatic aberration, bloom, vignette,
grain and the tone map are the same CPU code as before. Without `make GPU=1` none of
this is compiled, and the CPU build and its images are unchanged.

## Files

| file | what |
|---|---|
| `gpu_render.h` | the one entry point mray.cc calls: `gpuRender( scene, camera, options, image, AOVs )` |
| `gpu_host.cc` | host side: `GpuSceneBuilder` copies the Scene (materials, triangles, spheres, lights, emitters, environment) into flat GPU structs and names every feature it cannot render yet; then the OptiX context, acceleration structures (triangle GAS + custom-primitive sphere GAS under one IAS), pipeline, SBT and the launch loop |
| `programs.cu` | device side, compiled to OptiX-IR and embedded in the binary: `__raygen__render` runs path.cc's whole path loop (a megakernel); the closest-hit programs only return the hit. The same with the traced camera's extras compiled in: `__raygen__renderStars` (the stars' NEE, mrt-85), `__raygen__renderGlare` and `__raygen__renderStarsGlare` (the veiling glare's scatter and NEE, mrt-92); gpu_host.cc picks one per frame, so scenes without them run the plain raygen's code unchanged |
| `shared/hd.h` | `MRT_HD` (`__host__ __device__` under nvcc) and the float3 maths |
| `shared/types.h` | the flat structs shared by host and device: `GpuMaterial`, `GpuTriangle`, `GpuSphere`, `GpuLight`, `GpuEmitter`, `GpuEnv`, `GpuCamera`, `LaunchParams` |
| `shared/sampling.h` | sampler.h / path.cc's sample sequences: the same hashed, scrambled Sobol dimensions (`PDIM_*`), xoshiro256** fallback |
| `shared/bsdf.h` | `Bsdf`: **the one material dispatch point** (init / evalF / pdf / sample); GGX (microfacet.h) and the layered plastic/clearcoat/sheen model (principled.h) |
| `shared/lights.h` | lights (scene.h, metal.cc), emitter sampling (path.cc), environment lookup and importance sampling (env.cc) |
| `shared/glass.h` | group A: dielectric Fresnel, `glassScatter` (path.cc's glass branch: reflect or refract; `blur` the 2007 cone) and `glassScatterRough` (`blur` as a rough GGX dielectric), Beer, Cauchy IOR and the hero-wavelength pick (spectrum.h's table) |
| `shared/ggx.h` | GGX helpers shared by metals, `gloss` and `blur` (microfacet.h's float twin): VNDF sampling, G2/G1, the gloss/blur knob to α |
| `shared/texture.h` | group A: `surfaceAlbedo` (Scene::surfaceAlbedo): legacy `texture` PPMs, UV colour and normal maps (bilinear, wrapped), procedural textures and their bump (procedural_texture.h, the same Perlin table); the relief shadow terminator |
| `shared/hair.h` | group B: hair_bsdf.h (Chiang 2016 / pbrt-v4) in floats; hair.cc's B-spline centre, tangent and radius; `tubeDistance` for the strand-inside query |
| `shared/thin_film.h` | group B: thin_film.h (Belcour-Barla 2017 in RGB, the swirled-noise thickness with procedural_texture.cc's Perlin table), conductor Fresnel, a metal's n, k from F0 |
| `shared/sss.h` | group B: the Christensen-Burley profile and calcSubsurface's strata (the probe rays are `calcSubsurface` in programs.cu) |
| `shared/sss_walk.h` | the random-walk SSS coefficients and steps (Chiang & Burley 2016, as Cycles' subsurface_random_walk.h), CUDA-free and templated: scene.cc / path.cc use it in doubles, programs.cu (`sssWalk`) in floats |
| `shared/groupc_types.h` | group C: the flat structs for spectra (`GpuSpectral`: one float pool holding every curve) and media (`GpuVolume`, `GpuMedia`), kept out of types.h so that file changes by one include and two `LaunchParams` fields |
| `shared/spectral_gpu.h` | group C: spectral.h on the device: `Curve::at`, the reference white, the three-band RGB upsampler, the camera's wavelength and starting throughput, path.cc's `lightAt` (lamp spectra), the fluorescent dye (absorb, re-emission, source wavelength). Every curve is built by the CPU's own code and copied |
| `shared/glow_grid.h` | `aim_at_glow` (mrt-167): where the glowing gas is, drawing a direction at it and that direction's density; the CPU's code too |
| `shared/volume_gpu.h` | group C: volume.cc's bounds and density field (Perlin fBm, turbulence, threshold, flame sheets, tapers, teardrops), the fire's temperature and blackbody glow (spectrum.h's table, copied), Henyey-Greenstein, the fog's box, ratio tracking (`mediaTr`) and delta tracking (`volCollide`) |
| `shared/lamp.h` | lamp paths (mrt-160): the aim into a glass object's sphere and its pdf, the camera's pixel density at a point, and the balance heuristic's ratio; one copy for CPU and GPU |
| `shared/lamp_draw.h` | `lamp_wavelengths` (mrt-185): a wavelength drawn from the eye times the lamps' spectra; one copy for CPU and GPU, spectral.h `LampDraw` fills its tables |
| `lamp_here.cuh` | a piece of `tracePath`: can a lamp path come to this vertex, and with what density; included before the light samples with `MRT_LAMP_ALL`, after them in every other program |
| `shared/lens_lamps.h` | lamps seen through the lens (mrt-181): how many joins a pixel gets, the even points, the lens's density by direction, and the balance heuristic's ratio; one copy for CPU and GPU |
| `whitted.cuh` | group D: the Whitted integrator (scene.cc castRay / calcPointColor) as OptiX ray type 1, recursing from `__closesthit__whitted`: Phong, metal, reflection with gloss, refraction, shadows through `occluded()`, and the NPR materials (tone shading, edges, hatching with its ink AOV, copper ink, stippling). Included by programs.cu |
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
made at load time, so it needs nothing here. A ray refracted into a *sphere*: the CPU
starts it on the surface, where sphere::intersect calls it outside and drops the near root
at t ~ 0, so it sees no far wall (glass that looks see-through: a4_refract_tex,
ass3_original). Group A took that for a CPU-only bug; it was half a GPU one: OptiX's
built-in sphere reports nothing to a ray starting inside it. Spheres are now custom
primitives (`__intersection__sphere`, mrt-64) with sphere::intersect's rule, an origin
within an offsetRay step of the surface counting as on it, and those scenes match.
dispersion_prism's base lay on the table's plane (z-fighting,
decided differently by Embree and OptiX); the scene now lifts it 1 mm. The beam and its
caustic then match; the prism body is still speckled on the CPU only, likely the same
unoffset restart on its faces (not verified). Not done here (review, mrt-61): `checker`
and procedural bump with a large `seed` offset in float (|q| > ~16) may flicker on cell
walls / grain where the CPU's double does not; ramps past 16 stops are cut; the AOV albedo
of a dielectric with `refract_index 0` is its colour (CPU: 1).

Group B (task mrt-62): hair and fur, thin film / iridescence, thin-walled sheets (bubbles),
subsurface scattering.
- **Hair:** hair.cc's own control points and radii as an OptiX `ROUND_CUBIC_BSPLINE` GAS
  (round end caps); `__anyhit__curve` is hair.cc's hairFilter (a ray leaving a strand skips
  the segment and its two neighbours; bounce and shadow rays). OptiX's curves never report
  the strand a ray *starts inside*, Embree's report its far wall; in dense fur (overlapping
  strands) that made the GPU 3-8% brighter. So every ray in a hair scene also makes a point
  query (a ray of length 1e-20 on visibility mask 2) into a custom-primitive GAS of one box
  per segment: `__intersection__curveInside` tests whether the origin is inside that tube
  and marches out to its wall (steps of the depth inside, then bisection), and the nearest
  such wall competes with the ordinary hit. It costs 1-3x the hair trace time.
  Test scene: a camera inside a thick strand sees its wall on both (CPU 10.98, GPU 10.97).
- **Thin film:** on metal, plastic and clearcoat (the Layered top interface), as principled.h;
  the thickness swirl uses procedural_texture.cc's Perlin table (`params.perm`; texture.h has
  group A's copy of the same noise; merging them is a follow-up). Film on *solid* glass
  (thin_film without thin_walled) is not on the GPU yet (noted).
- **Thin-walled sheets:** reflect (by the mean RGB reflectance) or pass straight through; a
  pass-through is not an MIS vertex (`rdepth`, `tShell`, as path.cc). Shadow rays pass sheets
  x (1 - R) in `__anyhit__triangle` / `__anyhit__sphere` (built with any-hit only when the
  scene has sheets, once per primitive).
- **Subsurface:** two methods, as the CPU. `subsurface_method random_walk` (the default,
  mrt-93): `sssWalk` walks inside the closed surface (only a hit on the same surface is the
  boundary). Whitted: N walks, direct light at each exit. Path: a walk lobe of probability
  `sss` in the diffuse choice; the exit point is re-shaded (`goto shadeVertex`) as a white
  Lambertian vertex that continues the path (`Bsdf::initWalkExit`), as path.cc.
  `subsurface_method profile`: Scene::calcSubsurface's Christensen-Burley probe rays,
  the first hit's direct light only (path.cc), same strata as the CPU (unchanged, byte-identical).
  As scene.cc, that direct light is blocked by thin-walled sheets (CPU `occluded()`); the
  caustic term takes ( 1 - sss ); photons refract through sheets as through solid glass
  (photon.cc has no sheet case). Check scene: `scenes/gpu_sss_sheets.ray`.
- **Open (review, mrt-62), all rare:** the strand-inside march gives up after 64 steps (a ray
  running along a long, thin segment's axis sees through it); each segment's tube has a round
  cap at both ends, so a ray inside a strand near a segment joint may stop at the cap; an SSS
  probe re-starts with `offsetRay` where the CPU steps 1e-4 x d (a grazing triangle could be
  counted twice); shadows pass only `MAT_SHEET` (the CPU's shadowThrough also passes an
  unshaded or NPR thin-walled dielectric, and gives up after 32 sheets); a sheet's 1 - R in a
  shadow ray uses the face normal (CPU: the smooth normal). A **CPU** bug, kept as is: past a
  sheet, path.cc's light-hit test compares a distance from the previous vertex with one from
  the sheet, and adds tShell twice in the light's MIS pdf (path.cc:660 / 746); the GPU does
  the same, so they match.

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
`light_proxy`, only where the proxy light cannot stand in; with `glow_along_ray` it is added up
along the whole ray instead, `volumeGlow` in shared/volume_gpu.h, mrt-187), the throughput takes the albedo,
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

Group D (task mrt-64): the Whitted integrator, the camera, adaptive sampling, movies.
- **Whitted** (`integrator whitted`): whitted.cuh, ray type 1. castRay /
  calcPointColor recurse in closest-hit (maxTraceDepth 13: recursion depth 10, then a shadow
  ray or probe), as NVIDIA's optixWhitted sample. The CPU's quirks are kept so the images
  match: hit distances clamped as castRay, the reflection average leaving out exact
  background results (sharp mirrors and the cone), `eye` normalized for Phong, the `gloss_cone on`
  jitter on a quarter disc (`gloss` and `blur` are rough GGX otherwise, shared/ggx.h), an
  integer Phong exponent, the edge test on the unnormalized direction. NPR: tone shading,
  edges, hatching (+ the ink AOV the denoiser keeps), copper ink and stippling. The path
  integrator's NPR / unshaded branch (path.cc calls calcPointColor) runs the same code.
- **Edge shells** (`edges`: a polygon's outline drawn as a thin shell, mask 4): shadow rays
  see them as occluded() does. A camera ray follows PrimAccel::closest() (accel.cc) exactly:
  the shells in front of the nearest hit, nearest first, the nearest hit's own excluded;
  polygon A's shell counts if A's own faces (a brute loop over A's triangles,
  `GpuWhitted::triFirst/triCount`) are not hit nearer than bA, the nearest hit on an object
  listed before A (the hits walked one by one), and the shell is nearer than bA; otherwise
  A is excluded and the next shell tried (8 owners, as PrimFilter). This matters wherever
  an object listed after A lies inside A's shell (engraved_city's caps on their boxes:
  bias 144 with the old "unless the nearest hit is its own polygon" rule, 9 now).
- **Motion blur:** `time_xform` and `motion_sphere` / `motion_transform` keys (movie.py's
  shutter): each moving run of spheres or polygons is a GAS under an
  OptixMatrixMotionTransform built from the CPU's own keys (key 0 = identity, equally spaced,
  linear; a sphere's key is [s I | Tc - s c] so its centre and radius move as the CPU's).
  Every trace carries the sample's shutter time (sampler.h shutterTimeStratified for path;
  (jitter + slice) / n^2 for Whitted). `time_xform` keeps t = 0 normals, `motion_*` turns
  them (the cofactor: rows c0, c1, c2 of r1 x r2, r2 x r0, r0 x r1; the inverse has them as
  columns over det; both were transposed until mrt-65, so a spinning propeller's blades were
  lit as if turned the other way), as the CPU. Hair never moves, as on the CPU.
- **Mesh motion blur (mrt-135):** a `begin_mesh` with `time_xform` / `motion_transform` is a
  moving run like a polygon's (its normals and normal-map tangents turn with the matrix). One
  with vertex keys (`motion_file`, mesh.h) is its own GAS built with `motionOptions` (OptiX
  motion triangles, one vertex buffer per key); `LaunchParams::deforms` / `deformVerts` /
  `deformNormals` hold its corners and corner normals per key, and decodeKeyedHit blends them
  at the hit's time as polygon::faceAtTime does (face normal, smooth normal, the tangent
  frame's map from key 0, shadowAnyHit's sheet normal). Its walk-SSS GAS is a motion GAS
  too. A moving mesh is not a caustic caster on either side (material::isMovingMesh).
  **Two IRs:** the static pipeline compiles programs.cu as it was; the motion pipeline
  (`PipeSet::motion`) compiles it with `MRT_MESH_KEYS` (Makefile programs_motion.optixir),
  which adds the keyed-mesh code and the moving tangent (texture.h). A scene without motion
  therefore runs the same code as before, byte for byte: one inserted early-return in
  decodeHit had moved OIDN's guide buffers by a level on relief_bark
  (topics/gpu-byte-identity-merged-branch-codegen). New fields go at the end of LaunchParams.
- **Camera:** the thin lens (`aperture`, `focus_distance`), polygonal apertures
  (`aperture_blades`, `aperture_rotation`) and the cat's-eye bokeh (rejection, 32 tries),
  stratified (DIM_LENS) or from the random stream exactly as mray.cc lensPoint. The lens maths
  is in float: double sin/cos there crashed OptiX 9.1's compiler (a host segfault in
  optixModuleCreate).
- **Traced lens** (`lens dgauss50|wide22|tele250|wide14|fisheye10`, mrt-76/85/111): the camera ray goes through
  the real elements by camera_optics.h `heroLens`, the same code as the CPU (float here),
  with hero wavelengths (spectral CA), optical vignetting, bokeh from the stop, distortion,
  `diffraction on` stars (`__raygen__renderStars`) and the mrt-92 glare through it
  (`__raygen__renderGlare`, `renderStarsGlare`). Parity (mrt-99, 36 spp, seed 1): dgauss50
  f/2.8 out of focus bias 1.4, mean 1.000; wide22 0.1, 1.000; dgauss50 f/16 + diffraction +
  `bloom eye` 2.0, 0.999 (linear means within 0.05% per channel).
- **Sampling** is mray.cc's, sample for sample: samplePlan (`shared/pixel_plan.h`: each
  sample's cell and shutter slice), the same draws in the same order (x, y jitter, time, lens), and
  with `--sampling adaptive` the same two passes: a pilot of 4 spread samples
  from its own seed (decides only, then cleared: unbiased, mrt-104), then each pixel's own 4, or
  all n^2 where the pilot's samples or a neighbour's pilot mean differ by more than `--threshold`.
  The flags are computed on the host between the passes; the refined-pixel counts equal the
  CPU's (part2 5579, depth_of_field 54430; part3 12593 vs 12559, float vs double at the
  threshold).
- **Lamp paths** (`lamp_paths`, ../lamp_paths.h): `__raygen__lamps`, launched after the camera samples,
  one path a camera sample, sized so that a launch stays under the watchdog. Their picture is summed in
  64-bit integers (24 bytes a pixel), so the order the threads finish in does not change it, and the host
  adds it at readback. The host decides on or off for both renderers (Scene::buildLampPaths); off, the
  raygen never runs. Through wax (LAMP_WAX) the raygen runs the same `sssWalk` as the camera's path, and
  past the first vertex a glossy or waxy surface passes its weight on as a matt one, with nothing more to evaluate.
  That code is in the programs of `everywhere` alone (below).
- **The first compile of a program** can take many minutes. `MRT_GPU_COMPILE_THREADS=N` (environment) makes it as OptiX tasks on N threads
  (`MRT_GPU_COMPILE_MB=M`: no further one beside others while the process holds over M megabytes),
  and with `MRT_GPU_COMPILE_DIR=DIR` each finished task is kept as a file there, so a compile that is stopped goes on from them (mrt-179).
  Without them it is one `optixModuleCreate`, as before. The files are of no use once the program or the driver changes; delete them then.
- **Lamp paths towards everything** (mrt-180; always since mrt-193): the programs of every picture with lamp paths
  (`MRT_LAMP_ALL`, `PipeSet::all`, with and without `MRT_MESH_KEYS`; and the same again for cameras with stars or glare,
  `MRT_CAMERA_LENS`), with the code of the lamp paths' wax, glossy surfaces, lamp images, the join to a lens and rough
  mirrors in it; `LaunchParams::lampAll` says which of them the picture has on, and how many lamp paths go with a camera
  sample (`--lamp-paths-each`). There the light samples ask for the lamp paths' share too, so tracePath works it out before
  them (lamp_here.cuh, included in one of two places). A picture without lamp paths runs the programs without their code.
  (mrt-193: the programs with some of it alone, `_wax`, `_gloss` and `_join` without `_all`, 20 of 38, are gone.)
- **The join to a camera with a lens** (`lamp_lens`, `lens_lamps`; `MRT_LAMP_LENS`): the programs of `everywhere` have it.
  A picture with a lens and `lens_lamps` but no lamp paths (`lamp_paths off`, `lamp_lens off`, `caustics photons`) runs four
  more (`_eye`, `PipeSet::lens`), with the code of both ways at glass, wax, glossy surfaces, rough mirrors and (those for
  stars or glare) the aimed glare, each switched by `LaunchParams` as there.
- **Both ways at glass** (`glass_split`, shared/glass_split.h): tracePath keeps up to 8 branches a sample and
  takes the next one up in the same loop when one ends, so there is still one trace call. With all 8 places
  taken, or from the 16th vertex on, glass goes back to picking one way. The code is a compile of programs.cu
  of its own (`MRT_GLASS_SPLIT`, `PipeSet::split`), loaded only for a path-traced scene with glass; every other
  scene runs the IR without it. A picture with such glass and wax loads the one with both. The branches (176
  bytes each) are in a buffer, one list per pixel of a launch, and such a scene is traced in launches of at
  most 262144 pixels: 352 MiB. On the thread's stack they made every scene 2 to 3 times slower.
- **Rays aimed at glowing gas** (`aim_at_glow`, mrt-167; shared/glow_grid.h): the CPU makes the grids and the
  host copies them over. The direct-light callable picks the direction; the ray waits in a buffer (8 of 64
  bytes per pixel of the launch, so launches have at most 262144 pixels, or up to 8 times that where they
  are long) until its path has ended, and SBT callable 2 sends it. Without grids none of it runs.
- **Light samples for rough mirrors** (`gloss_light_samples`): programs of their own (`MRT_GLOSS_LIGHTS`,
  the `_rough` ones), so the others don't carry its code. A mirror with gloss takes 32 samples of each area
  light (`ROUGH_LIGHT_SAMPLES`, the same number as path.cc; more with a finer `shadow_samples`), at any depth, and shares the light with its
  own bounce by the balance heuristic (`Bsdf::mirrorF`). Without lamp paths a scene with glass needs `glass_split`;
  without it it is off and the log says so.
- **Glare aimed at bright places, wavelengths over the pixel** (`glare_aimed`, `glare_wavelengths`; glare_aim.h,
  camera_optics.h `psfPixelDensity`): programs of their own (`MRT_CAMERA_AIM`, the `_aim` ones) with both. The first
  pass runs through the same raygen (`GpuCameraAim::hits`: one ray a pixel into a buffer), the host makes the map
  (`AimMap`), and each pixel works out its share of far rays once. A scene with glass needs `glass_split`.
- **Lamps seen through glass alone** (`lamp_images`, lamp_image.h; in gpu/mesh_join.cuh): the host picks the pixels; the
  card weighs the camera's finds and traces the pixels' own points, in doubles, by a ray generation program of their own
  (`__raygen__images`) in a pipeline of their own (its raygen, the misses and hits of ray type 0, the hair's when there is
  hair). A launch does a fixed number of rays a lane and keeps the walks for the next one, so that points that go through
  hundreds of surfaces hold nothing up. Its code is `MRT_MESH_JOIN` (named for mrt-174's join through glass meshes, gone with mrt-193), in the programs of `everywhere`; it needs `glass_split`.
  - **Jobs (mrt-199).** A job is up to 64 points of one cell of one pixel (doubling only when there would be more than 2^28
    jobs). Each point has its own random numbers: xoshiro256**'s state filled by SplitMix64, chained over the render's seed,
    the phase (1 counting, 2 marking), the pixel, the cell and the point's number (a cell's shift: number 0xFFFFFFFF). The
    light is summed by pixel in 64-bit whole numbers of 2^-32, so the picture is the same bytes for any job size, lane
    count, launch length or order. Lanes take the next job of a list: marked cells first, pixels in Z order, the counting
    jobs the costliest first (by the rays of their pixel's marking points). Once the list is dealt a lane stops.
  - Why: with 2048 points a job traced by one lane, most of the phase ran after the last job was dealt, on the last long
    jobs alone. 1080 wine, 576 samples, RTX 4070: points and their marking 263 s before, 122 s after; the whole trace
    715 s before, 541 to 546 s after; the light within 0.03% in every area and the same dots.
  - Measuring switches (environment; none changes the picture): `MRT_IMAGE_JOB=N` points a job (at most 2048);
    `MRT_IMAGE_ORDER=0..3` how jobs are dealt (0 by number, 1 the list, 2 the list in rounds, 3 the default);
    `MRT_IMAGE_LANES=N` the lanes; `MRT_IMAGE_CLOCKS=1` each lane's clock cycles by part (trace, lamps' tests, the rest),
    the most lanes an SM at once and the phase's longest jobs, in the log. `MRT_GPU_COMPILE_ONLY=1` stops after the first
    compile, the programs saved, before anything is traced; `MRT_GPU_LOCK=FILE` takes an exclusive flock on FILE after
    the compile and before the first trace (one card job at a time without holding the card through a compile).
- **Movies:** `mray --sequence LIST` renders many frames in one process (each line:
  `scene.ray image.ppm [grain-frame] [seed=N] [linear=F.pfm]`); with `--gpu` the CUDA/OptiX context and every compiled
  pipeline (per motion / hair / trace depth) stay warm. `movie.py --gpu` uses it. 24 frames
  of movie_copper_orbit on the render PC: 8.2 s warm, 15.5 s with one mray --gpu per frame.
  The CPU path is unchanged (a sequence gives the same bytes as separate runs). Between
  frames `Scene::freeContents` frees the previous frame's surfaces (polygons now free their
  vertices and edge shell), lights, caustic map and environment (20 frames of heavy_field:
  max RSS 1.5 GB before, 0.6 GB after, most of it the CUDA context).
- **Many pictures of one scene** (another view, crop, size, seed, sample count or light): list
  them in one `--sequence`. While the spheres, polygons, meshes and hair are the last picture's and
  none of their files changed on disk, they stay loaded (CPU tree, the GPU's trees and arrays) and
  only the rest of the scene file is read. Same bytes as a fresh process each.
- **Debugging:** `MRT_GPU_TRACE=1` prints each set-up stage, to find where a run stops.
- **Spheres** are custom primitives (`__intersection__sphere`): OptiX's built-in sphere
  reports nothing to a ray that starts inside it (SSS probes, a camera or light inside a
  sphere). The test follows sphere::intersect: an origin outside or on the sphere (within
  1e-4 of radius + |x|, past offsetRay's step) sees only the near root, inside the far one.
  SSS probe restarts step past that band; after entering a sphere at a slant they step
  until 3 bands deep (at most to the chord's middle): a step of step x cos depth stayed in
  the band, counted as outside, and the probe lost its exit point (Whitted SSS on spheres
  was ~2% darker: subsurface 21, now 0.5).
- **Closed in mrt-65:** engraved_city, the propeller and Whitted SSS (above). lens_wine,
  penumbra_wine and absorption_paints differed only where a closed glass mesh rests exactly
  on another surface's plane (the bottle on the cloth, the water cube on the floor), which
  Embree and OptiX decide differently; the scenes now lift them 1 mm (0.01), as groups A and
  C did for the prism, the didymium blocks and the water tank, and they match.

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

renders each scene with the CPU and with `--gpu`, same seed, samples and sampling
(`MRAY_FLAGS`, default `--seed 1 --sampling fixed`; `--sampling adaptive` works on both), and writes `OUTDIR/sheet.png` (CPU | GPU | difference x4)
and `sheet.txt` with both wall times and two mismatch numbers: `bias` (the largest
per-channel difference after blurring both to 1/16 size: noise only is a few levels out of
255, a wrong light or BSDF is tens) and the mean-luminance ratio. `CPU=0` / `GPU=0` render
one side only, so the CPU references can come from another machine.
