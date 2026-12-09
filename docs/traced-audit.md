# Traced audit: every Verdigray feature, traced or not (mrt-83, 2026-12-06)

Each feature on the wiki's Features page (1-49) is marked:

- **traced**: the effect comes from rays carrying light through the scene and the camera;
- **approximation**: computed in the ray tracer, but with a model that stands in for the
  light transport (a fitted profile, a shortcut path, an artistic rule);
- **image-space**: done to the finished picture, after tracing;
- **n/a**: not a rendering effect (tooling, speed, a showcase scene).

For every non-traced row: the traced replacement, a citation, and a rough size
(S = under a day, M = a few days, L = a week or more). "(probed)" means the claim was
checked against the code in this branch on 2026-12-06; other rows come from the code
comments and the wiki page and want a probe before a task is cut from them.

The comparison board for the five camera effects is `tools/physical_camera_sheet.sh`
(image-space left, traced right, render times under each).

| # | Feature | Mark | Why | Traced replacement (citation), size |
|---|---|---|---|---|
| 1 | Rays and the camera | traced | Pinhole camera rays per pixel; `lens …` (mrt-76) traces through real glass. | — |
| 2 | Spheres and polygons | traced | Ray-primitive intersection. | — |
| 3 | Phong lighting and shading | approximation | Phong is an empirical lobe, not energy conserving; in `integrator path` it is still sampled as a BSDF. | Normalised/energy-conserving microfacet (GGX) as the default (Walter et al. 2007; Burley 2012), keep Phong as a labelled look. M |
| 4 | Hard shadows | traced | A shadow ray per light. | — |
| 5 | Mirror reflection | traced | Reflected ray. | — |
| 6 | Glossy reflection | traced (mrt-95) | `gloss` is a rough GGX mirror in both integrators and on the GPU: a visible normal is sampled (Heitz 2018) and the ray weighted G2/G1 (Walter et al. 2007; pbrt-v4 §9.6), α = tan(½·atan(0.365·gloss)) so the median blur of the old cone is kept (src/microfacet.h). The audit's first reading was wrong (probed): path mode did not sample a microfacet lobe for `gloss`, it used the same 2007 cone as Whitted; only metals were GGX. Whitted's glossy average now keeps rays that reach the background (as black, what its sharp mirror shows) instead of dropping them; path mode adds the background colour, so the two agree on a black background. | Done. `gloss_cone on` (scene keyword) restores the 2007 cone byte for byte, as a labelled look. |
| 7 | Supersampling | traced | Many rays per pixel, adaptive. | — |
| 8 | Motion blur | traced | Rays carry a time; transforms interpolated (Cook et al. 1984). | — |
| 9 | Refraction (glass) | traced | Snell + Fresnel refracted rays. | — |
| 10 | Image textures | traced | Looked up at the hit; filtering is #46. | — |
| 11 | Frosted refraction | traced (mrt-95) | `blur` is a rough dielectric (Walter et al. 2007, "Microfacet models for refraction"; pbrt-v4 DielectricBxDF, Mitsuba roughdielectric): reflect or refract about a sampled visible normal, weight G2/G1, in Whitted, path mode and the caustic photons, CPU and GPU. α = tan(atan(0.365·blur)/(1−1/ior)), matched to the cone on entering; it saturates to α = 1 as ior nears 1. Whitted keeps its own frame around the rough transmission: the macro Schlick R mixes in a sharp reflection, and past the macro critical angle it is total internal reflection, so frosted glass seen from inside at grazing angles differs from path mode, which picks R/T by Fresnel at each microfacet. | Done. `gloss_cone on` restores the 2007 cone byte for byte. Open: the Whitted rough transmission inside the macro Schlick/TIR frame. Pre-existing (main): CPU and GPU differ in cone mode on frosted glass (the CPU re-reads its jittered direction each ray). |
| 12 | Tone shading | approximation | Gooch cool-to-warm is an NPR rule on N·L, by design. | None needed: an art style. Label it "non-photoreal". |
| 13 | Silhouette edges | traced (mrt-96) | `edge_color`/`edge_width` edges are drawn by the ray stencil per camera sample (Choudhury & Parker 2009; mray.cc inkSample, mrt-72), 2 pixels wide, silhouettes only, CPU and GPU; meshes get them too. The material stays NPR-shaded. The 2007 edges were not neighbour-pixel tests, as this row said before: they were a sphere |E.N| < width test and a pushed-out polygon shell, kept behind the material keyword `edge_style 2007` (byte-identical to before). | — |
| 14 | Copperplate engraving | approximation | Line patterns drawn from shaded tone per hit (Leister 1994): an NPR style. | None needed: an art style, traced per sample already. |
| 15 | Speed (threads, adaptive, BVH) | n/a | Acceleration, not an effect. Adaptive sampling is traced (more rays). | — |
| 16 | Leister check and fixes | n/a | Corrections to #14. | — |
| 17 | Copper colours | approximation | Ink/paper colours for the engraving style. | None needed: an art style. |
| 18 | Render the gallery | n/a | Tooling. | — |
| 19 | Movies | n/a | Tooling; finals now sample to a noise target (mrt-76), denoise opt-in. | — |
| 20 | OBJ meshes | traced | Triangle intersection. | — |
| 21 | Soft shadows (area lights) | approximation (probed) | Area lights are sampled for shadows but are **not geometry**: invisible to camera and bounce rays (path.cc header: "themselves are invisible to camera rays"). | Area lights as emissive geometry with MIS between light and BSDF sampling (Veach & Guibas 1995; pbrt-v4 DiffuseAreaLight). M |
| 22 | Depth of field | approximation | Thin lens with bladed aperture and `bokeh_cat_eye` (an artistic cut of the disc). | `lens dgauss50|wide22|tele250` (mrt-76) traces the real elements (Kolb et al. 1995; pbrt-v4 RealisticCamera). Done on CPU; GPU uncompiled. |
| 23 | Subsurface scattering | traced (mrt-93; was approximation) | Since mrt-93 the default `subsurface_method random_walk` walks the light through a homogeneous, isotropic medium inside the closed surface until it meets that surface again (Scene::sssWalk, programs.cu sssWalk; maths in src/gpu/shared/sss_walk.h): thin parts glow through and thick ones hide what is behind. The colour and radius map onto the medium per channel (van de Hulst albedo inversion, d'Eon's Hitchhiker's Guide eq. 53.7; mean free path from Christensen & Burley 2015 eq. 6). In path mode the exit continues the path, as in Cycles. CPU and GPU match (gpu_sss_box, subsurface: bias 0.2-0.3 levels, mean 1.000). The Christensen & Burley 2015 diffusion profile, a fitted BSSRDF, stays as the labelled option `subsurface_method profile`, unchanged byte for byte. Board: tools/sss_sheet.sh. | Done: random walk (Chiang, Kutz & Burley 2016, "Practical and controllable subsurface scattering for production path tracing"; ported from Cycles' subsurface_random_walk.h, Apache-2.0). |
| 24 | Stippling | approximation | Dots placed from shaded tone: NPR style. | None needed: an art style. |
| 25 | Path tracing and filmic tone | traced + display step | Path tracing is traced. The tone map (AgX/ACES) is a **display step**: it maps traced radiance to the screen and is not a shortcut. | — (keep; say "display step" in the README). |
| 26 | Fog | traced | Homogeneous medium, HG phase, free-flight sampling, shadow rays through it (path.cc 79-91, after pbrt). | — |
| 27 | Penumbra showcase | traced | Showcase of #21's shadows (shares #21's light-not-geometry gap). | see #21 |
| 28 | Caustics | approximation | Photon map (Jensen 1996) with a density estimate: biased, blurred. | Keep as the fast option; traced alternative: bidirectional / manifold next-event estimation (Veach 1997; Hanika et al. 2015 "Manifold NEE"). L |
| 29 | Studio and sky lighting | traced | HDR environment importance-sampled. | — |
| 30 | Clearcoat, sheen, soft plastics | approximation | Layered stack summed by weights (Burley 2012 / principled), not light bouncing between layers. | Stochastic layered BSDF evaluation (Guo et al. 2018 "Position-free Monte Carlo"; pbrt-v4 CoatedDiffuse). M |
| 31 | Bloom and glare | traced (mrt-92) | Veiling glare (`bloom S`, `bloom eye`): with probability S each camera sample is scattered by the eye's PSF wings, the default scatter model being Vos 1984's eye PSF as used in Spencer et al. 1995 "Physically-Based Glare Effects for Digital Images" (camera_optics.h glareScatter), with next-event estimation to the lamps the camera sees plus 16 lamp rays drawn from the wings per sample, combined by balance MIS (path integrator without fog/volumes or spectral mode; Whitted, spectral and fog/volume scenes use the scattered camera rays alone); `bloom eye` = the wings' own mass (0.616). Glare stars (`glare S`) turn on `diffraction on` (mrt-76, the aperture's Fraunhofer PSF per wavelength). CPU and GPU; scenes without bloom/glare unchanged byte for byte. The old convolutions of the finished image (bloom.h) are opt-in fast options: `bloom_image on`, `glare_image on`. | Done. Light the wings carry past the frame edge is lost, as in an eye (a centred lamp: ~2.35% with `bloom eye`). |
| 32 | Dispersion | traced | Spectral rays, wavelength-dependent IOR. | — |
| 33 | Surface relief | approximation | Bump/normal perturbation: the silhouette and self-shadowing stay flat. | Displacement (tessellate or direct ray-displacement intersection; Smits et al. 2000; pbrt-v4 displacement). M |
| 34 | Smoke, steam, light shafts | traced | Heterogeneous volumes with delta/ratio tracking (volume.h 89-94; Novak et al. 2014). | — |
| 35 | Hair and fur | traced | Chiang et al. 2016 hair BSDF on traced curves (hair_bsdf.h). | — |
| 36 | Iridescence | traced | Thin-film interference per wavelength in the BSDF (Belcour & Barla 2017-style). | — |
| 37a | Lens character: chromatic aberration | image-space (probed) | `chromatic_aberration`: a per-channel scale of the finished image, lateral only (mray.cc, before bloom). | `lens …`: spectral glass gives lateral + longitudinal CA (Kolb et al. 1995). Done on CPU. |
| 37b | Lens character: vignette | image-space (probed) | `vignette`: an artistic falloff multiplied in; `natural_vignette` is the analytic cos⁴ law. | `lens …`: optical vignetting from the barrel/pupil, natural falloff from the geometry (Kolb et al. 1995). Done on CPU. |
| 37c | Lens character: bokeh | approximation | Thin-lens bladed aperture + `bokeh_cat_eye`. | `lens …` (see #22). Done on CPU. |
| 37d | Lens character: distortion | approximation | `lens_distortion`: a radial formula on the camera ray. | `lens …`: distortion from the glass. Done on CPU. |
| 37e | Lens character: film grain | traced (mrt-96) | `film_grains` (Newson et al. 2017) develops grains from the camera samples: every sample is kept by where it hit the film (K x K cells a pixel, K = min(n, 4)), and a grain reads the exposure of the cell it sits in, linear and before the tone map. The cells are scaled so each pixel's area mean is the finished pixel (after denoise, bloom and vignette), so a flat field develops exactly as before. This row said before that grains developed on the tone-mapped image; mrt-85 had already moved them to the linear pixel image, and what mrt-96 changed is the per-sample exposure. `film_grains R [spread] image` keeps the pixel-image development (byte-identical to before). `film_grain` (noise after the tone map) is unchanged and still image-space. | — |
| 38 | Fire | traced | Emissive heterogeneous volume (blackbody), delta tracking. | — |
| 39 | The cheetah | n/a | Showcase scene (fur, SSS: see #23, #35). | — |
| 40 | From Blender | n/a | Exporter. | — |
| 41 | Fluorescence | traced | Spectral re-emission at the hit. | — |
| 42 | Lamps with real spectra | traced | Measured SPDs sampled per wavelength. | — |
| 43 | Metamerism | traced | Spectral reflectance × SPD. | — |
| 44 | Absorption and mixing paints | traced | Beer-Lambert per wavelength; Kubelka-Munk mixing in the material. | — |
| 45 | Dave's eye in the mirrors | n/a | Showcase scene; inherits the marks of what it uses (#23 SSS, #28 caustics, #31 glare). | — |
| 46 | Texture filtering | traced | Ray differentials + EWA (Igehy 1999): footprint carried by the ray. | — |
| 47 | Cel shading and ink lines | approximation | NPR bands and ink, by design; ink lines are a per-sample ray stencil (Choudhury & Parker 2009). | None needed: an art style. |
| 48 | Animated characters | n/a | Deforming meshes per frame. | — |
| 49 | The marble bust (finale) | n/a | Showcase; inherits #23 SSS. | — |

## Cross-cutting

| Item | Mark | Why | Traced replacement, size |
|---|---|---|---|
| Spot lights in path mode | traced (mrt-96) | Direct lighting applies the spot cone (path.cc); since mrt-96 the caustic photons are emitted inside the cone with the spot falloff too (pbrt-v4 SpotLight::SampleLe; photon.cc sampleLightCone, GPU `__raygen__photons`). Before, a spot shot photons in every direction toward the casters, so glass outside its cone cast caustics: a bug, fixed without a switch. | — |
| Denoise | image-space | OIDN on the finished image; mrt-76 made it opt-in, finals sample to a noise target. | Done (noise target); tune the target. S |
| Tone map | display step | Maps traced radiance to display values; every renderer has one. | — |

## Count

Rows (#37 split into five), recounted after mrt-96: traced 29 · approximation 13 (5 of them art styles by design: #12, #14, #17, #24, #47) · image-space 2 (#37a, #37b) plus denoise · n/a 9. (The count before mrt-96 was 27 / 14 / 3 / 9; the line here still said 23 / 17, from before later tasks.)
