# 2026 renders, made with approximations

47 images and clips, copied unchanged from how they were posted. All were rendered before Verdigray traced these effects (pull requests #18 to #20), so read them as approximations. The images posted on the wiki have [their own index](https://github.com/perplexistential/Verdigray/wiki/2026-renders,-made-with-approximations).

Source scenes come from the render scripts, the captions and the commit messages. Nothing was re-rendered to confirm them. The commands are those of the time: some of their switches are gone.

## gallery-2026

| Image | Source scene | Where shown |
|---|---|---|
| [marble_bust_engraving.png](gallery-2026/marble_bust_engraving.png) | scenes/marble_bust_engraving.ray | [wiki: Feature-The-marble-bust](https://github.com/perplexistential/Verdigray/wiki/Feature-The-marble-bust), [wiki: Home](https://github.com/perplexistential/Verdigray/wiki/Home) |
| [marble_bust_hero.png](gallery-2026/marble_bust_hero.png) | scenes/marble_bust_hero.ray | [wiki: Feature-The-marble-bust](https://github.com/perplexistential/Verdigray/wiki/Feature-The-marble-bust), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features), [wiki: Home](https://github.com/perplexistential/Verdigray/wiki/Home) |
| [marble_bust_stipple.png](gallery-2026/marble_bust_stipple.png) | scenes/marble_bust_stipple.ray | [wiki: Feature-The-marble-bust](https://github.com/perplexistential/Verdigray/wiki/Feature-The-marble-bust), [wiki: Home](https://github.com/perplexistential/Verdigray/wiki/Home) |
| [movie_bust_engraving_loop.gif](gallery-2026/movie_bust_engraving_loop.gif) | scenes/movie_bust_engraving.ray (movie.py); make fetch-models | no page links it |
| [movie_bust_engraving_strip.png](gallery-2026/movie_bust_engraving_strip.png) | scenes/movie_bust_engraving.ray (movie.py); make fetch-models | no page links it |
| [movie_bust_marble_strip.png](gallery-2026/movie_bust_marble_strip.png) | scenes/movie_bust_marble.ray (movie.py); make fetch-models | no page links it |

## notes

| Image | Source scene | Where shown |
|---|---|---|
| [blender-bridge.png](notes/blender-bridge.png) | tools/blender/test_room.blend via export_verdigray.py (left half is Blender Cycles) | [README.md](https://github.com/perplexistential/Verdigray/blob/main/README.md), [wiki: Feature-From-Blender](https://github.com/perplexistential/Verdigray/wiki/Feature-From-Blender), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [bloom.png](notes/bloom.png) | scenes/daves_eye.ray, mirror/floor Phong off (tools/bloom_sheet.sh); none \| --bloom 0.4 --bloom-threshold 2 \| + --glare 0.35 --glare-streaks 6 | [wiki: Feature-Bloom-and-glare](https://github.com/perplexistential/Verdigray/wiki/Feature-Bloom-and-glare), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [candle-vs-ref.png](notes/candle-vs-ref.png) | old vs new fire_candle.ray beside reference photos | no page links it |
| [candle.gif](notes/candle.gif) | scenes/movie_candle.ray (tools/candle_gif.sh) | [wiki: Feature-Fire](https://github.com/perplexistential/Verdigray/wiki/Feature-Fire) |
| [candle.png](notes/candle.png) | scenes/fire_candle.ray; --sampling fixed | [wiki: Feature-Fire](https://github.com/perplexistential/Verdigray/wiki/Feature-Fire), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [caustics.png](notes/caustics.png) | scenes/caustics_wine.ray (hero, off, on); off panel: caustic_photons 0; 960x720, n 6, 12M photons | [wiki: Feature-Caustics](https://github.com/perplexistential/Verdigray/wiki/Feature-Caustics), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [cheetah-concepts.png](notes/cheetah-concepts.png) | scenes/cheetah_{a,b,c,d}.ray (make_cheetah.py; tools/cheetah_sheet.sh); --sampling fixed | [wiki: Feature-Hair-and-fur](https://github.com/perplexistential/Verdigray/wiki/Feature-Hair-and-fur) |
| [cheetah.png](notes/cheetah.png) | scenes/cheetah_hero.ray (make_cheetah.py hero; tools/cheetah_hero.sh); --sampling fixed --seed 1 | no page links it |
| [classic-scenes-draft.png](notes/classic-scenes-draft.png) | scenes/cornell_box, whitted_checker, still_life (draft) | no page links it |
| [copper-looks.png](notes/copper-looks.png) | scenes/make_copper_looks.py looks, 6 looks x 3 scenes | no page links it |
| [daves_eye.png](notes/daves_eye.png) | scenes/daves_eye.ray | [wiki: Feature-Daves-eye-in-the-mirrors](https://github.com/perplexistential/Verdigray/wiki/Feature-Daves-eye-in-the-mirrors), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [daves_eye_4k.png](notes/daves_eye_4k.png) | scenes/daves_eye_showcase.ray, orbit frame 8 | [README.md](https://github.com/perplexistential/Verdigray/blob/main/README.md) |
| [denoise-movie-frames.png](notes/denoise-movie-frames.png) | marble bust movie frames t=0/3/5.96 s, noisy (old) vs denoised | no page links it |
| [denoise.png](notes/denoise.png) | scenes/marble_bust_hero.ray, before \| stratified \| denoised; 480x600, n 2, seed 11 | no page links it |
| [depth-of-field.png](notes/depth-of-field.png) | scenes/depth_of_field.ray + depth_of_field_copper.ray; pinhole \| aperture 0.22, 6 blades | [wiki: Feature-Depth-of-field](https://github.com/perplexistential/Verdigray/wiki/Feature-Depth-of-field), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [dispersion.png](notes/dispersion.png) | scenes/dispersion_prism, dispersion_gem, caustics_wine_dispersion (tools/dispersion_sheet.sh) | no page links it |
| [fire-vs-ref.png](notes/fire-vs-ref.png) | old vs new fire_campfire.ray beside reference photos | [wiki: Feature-Fire](https://github.com/perplexistential/Verdigray/wiki/Feature-Fire) |
| [fire.gif](notes/fire.gif) | scenes/movie_campfire.ray (tools/fire_gif.sh) | [wiki: Feature-Fire](https://github.com/perplexistential/Verdigray/wiki/Feature-Fire) |
| [fire.png](notes/fire.png) | scenes/fire_campfire.ray + fire_candle.ray (tools/fire_sheet.sh); candle panel --sampling fixed | [wiki: Feature-Fire](https://github.com/perplexistential/Verdigray/wiki/Feature-Fire) |
| [fog.png](notes/fog.png) | scenes/penumbra_wine.ray \| same plus fog; right: fog density 0.015, fog_color 1 0.85 0.6, fog_g 0.5 | [wiki: Feature-Fog](https://github.com/perplexistential/Verdigray/wiki/Feature-Fog), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [fur-creature.png](notes/fur-creature.png) | scenes/fur_creature.ray | no page links it |
| [hair.png](notes/hair.png) | scenes/hair_furball, hair_swatches, hair_rug (tools/hair_sheet.sh) | no page links it |
| [hdr-env.png](notes/hdr-env.png) | scenes/metals_path, metals_studio, metals_sky, caustics_studio (first is inferred); 960 px, 36 spp | [wiki: Feature-Studio-and-sky-lighting](https://github.com/perplexistential/Verdigray/wiki/Feature-Studio-and-sky-lighting), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [iridescence.png](notes/iridescence.png) | scenes/iridescence_bubbles, _oil, _coat (tools/iridescence_sheet.sh) | no page links it |
| [layered-materials.png](notes/layered-materials.png) | scenes/layered_1..5 (tools/layered_sheet.sh) | [wiki: Feature-Clearcoat-sheen-and-soft-plastics](https://github.com/perplexistential/Verdigray/wiki/Feature-Clearcoat-sheen-and-soft-plastics), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [leister-check-side-by-side.png](notes/leister-check-side-by-side.png) | Leister scenes, code before vs after the fix | [docs/notes/leister-check.md](https://github.com/perplexistential/Verdigray/blob/main/docs/notes/leister-check.md) |
| [leister-fix-side-by-side.png](notes/leister-fix-side-by-side.png) | Leister scenes, code before vs after the fix | [docs/notes/leister-check.md](https://github.com/perplexistential/Verdigray/blob/main/docs/notes/leister-check.md) |
| [lens.png](notes/lens.png) | scenes/lens_wine.ray, clean \| lens + 2 crops (tools/lens_sheet.sh); lens panel --sampling fixed | no page links it |
| [marble-bust-first.png](notes/marble-bust-first.png) | scenes/marble_bust.ray | [wiki: Feature-OBJ-meshes](https://github.com/perplexistential/Verdigray/wiki/Feature-OBJ-meshes), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [metals.png](notes/metals.png) | scenes/metals.ray | no page links it |
| [motion-blur.png](notes/motion-blur.png) | scenes/movie_propeller.ray, movie_daves_eye.ray (tools/motion_blur_sheet.sh); movie.py --still 0 --shutter 0, 0.5, 12 | [wiki: Feature-Motion-blur](https://github.com/perplexistential/Verdigray/wiki/Feature-Motion-blur) |
| [path-tracing-agx-before-after.png](notes/path-tracing-agx-before-after.png) | scenes/cornell_box.ray, AgX curve before and after a code change | no page links it |
| [path-tracing.png](notes/path-tracing.png) | scenes/cornell_box.ray, still_life.ray; whitted \| path, tonemap none \| path, agx; 480 px | [wiki: Feature-Path-tracing-and-filmic-tone](https://github.com/perplexistential/Verdigray/wiki/Feature-Path-tracing-and-filmic-tone), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [penumbra.png](notes/penumbra.png) | scenes/penumbra_wine.ray + light-size strip; point, 0.4x0.25, 1x0.6, 2.5x1.5 | [wiki: Feature-Penumbra-showcase](https://github.com/perplexistential/Verdigray/wiki/Feature-Penumbra-showcase), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [procedural-textures.png](notes/procedural-textures.png) | scenes/procedural_textures.ray | no page links it |
| [soft-shadows.png](notes/soft-shadows.png) | scenes/soft_shadows, soft_shadows_copper, block_corners_soft (third is inferred); hard \| soft | [wiki: Feature-Soft-shadows](https://github.com/perplexistential/Verdigray/wiki/Feature-Soft-shadows), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [spectral.png](notes/spectral.png) | scenes/spectral_*.ray (tools/spectral_sheet.sh); --sampling fixed | no page links it |
| [stippling.png](notes/stippling.png) | scenes/stipple_copper.ray (hatched and stippled), stipple.ray | [wiki: Feature-Stippling](https://github.com/perplexistential/Verdigray/wiki/Feature-Stippling), [wiki: Features](https://github.com/perplexistential/Verdigray/wiki/Features) |
| [subsurface.png](notes/subsurface.png) | scenes/subsurface.ray, subsurface_copper.ray; diffuse \| SSS \| SSS copper | no page links it |
| [surface-relief.png](notes/surface-relief.png) | scenes/relief_* (tools/surface_relief_sheet.sh) | no page links it |
| [volumes.png](notes/volumes.png) | scenes/volumes_steam, _cloud, _shafts, _spot (tools/volumes_sheet.sh); shafts, spot --sampling fixed | no page links it |
