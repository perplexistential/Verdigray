# models/

## aphrodite.obj: marble bust of Aphrodite (Roman copy after Praxiteles, 2nd century)

| | |
|---|---|
| Source | https://threedscans.com/lincoln/aphrodite/ (scan: https://threedscans.com/wp-content/uploads/2016/04/aphrodite.stl.zip, 26.6 MB, binary STL, 691,324 triangles) |
| Object | Roman copy of a Greek sculpture by Praxiteles, 2nd century, marble, 50 x 34 x 24 cm. The Usher Gallery, Lincoln (The Collection, Lincoln) |
| Scan | 2013, Creaform Go!SCAN; published by Three D Scans, an archive started in 2012 by Oliver Laric |
| Licence | **Not stated per model.** The archive calls itself a "Free 3D scan archive" and is described in the press as free to download "without copyright restrictions", but its Info page has no licence text (checked 2026-12-01). Treat as free to use; credit the source. The sculpture itself is 2,000 years old. |
| Used here | `make fetch-models` welds and decimates it to 250,000 triangles with `tools/stl2obj` (quadric edge collapse, meshoptimizer), 8 MB. The scan is y-down: scenes use `rotate 180 0 0`. |

**The OBJ is not in the repo** (git-ignored): the scan's terms are threedscans.com's "free archive", not a stated CC0, so we don't redistribute it. Get it with `make fetch-models` (downloads the zip, converts, writes `models/aphrodite.obj`); the demo scenes need it.
Fetched by hand, once, with an honest client name; the site's robots.txt allows it.

The converter links `third_party/meshoptimizer` (MIT, Arseny Kapoulkine); the mesh loader in `mray` uses `third_party/tinyobjloader` (MIT, Syoyo Fujita and contributors).

## hdri/: two HDR environment maps (studio and sky lighting)

| File | Source | Licence |
|---|---|---|
| `hdri/studio_small_09_2k.hdr` | [Studio Small 09](https://polyhaven.com/a/studio_small_09) by Sergej Majboroda, Poly Haven, 2k Radiance .hdr (6.3 MB): a small photo studio, two soft boxes and two bare lamps | **CC0** ([polyhaven.com/license](https://polyhaven.com/license)) |
| `hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr` | [Kloofendal 48d Partly Cloudy (Pure Sky)](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky) by Greg Zaal (sky edits: Jarod Guest), Poly Haven, 2k Radiance .hdr (5.5 MB): midday sky with the sun 48 degrees up | **CC0** |

**Not in the repo** (git-ignored): both are over 5 MB, so they are fetched rather than committed. `make fetch-hdri` (`models/fetch-hdri.sh`) downloads them one at a time from Poly Haven's file server, with an honest client name, and checks their MD5s against Poly Haven's API (`api.polyhaven.com/files/<asset>`). Used by `scenes/metals_studio.ray`, `metals_sky.ray` and `caustics_studio.ray` (`scenes/make_hdr_env.py`).
The `.hdr` reader in `mray` is `third_party/stb/stb_image.h` (v2.34, Sean Barrett; public domain or MIT, your choice).

## textures/: three PBR texture sets (surface relief)

| Files | Source | Licence |
|---|---|---|
| `textures/red_brick_03_{diff,nor_gl,disp}_1k.png` | [Red Brick 03](https://polyhaven.com/a/red_brick_03) by Rob Tuytel, Poly Haven, 1k PNG (about 2 MB each): colour, OpenGL normal map, displacement; 1 x 1 m | **CC0** ([polyhaven.com/license](https://polyhaven.com/license)) |
| `textures/bark_brown_02_{diff,nor_gl,disp}_1k.png` | [Bark Brown 02](https://polyhaven.com/a/bark_brown_02) by Rob Tuytel, Poly Haven, 1k PNG: the same three maps; 1 x 1 m | **CC0** |
| `textures/tree_bark_03_diff_2k.jpg` (3.8 MB), `textures/tree_bark_03_disp_2k.png` (6.3 MB) | [Tree Bark 03](https://polyhaven.com/a/tree_bark_03) by Rob Tuytel, Poly Haven, 2k: colour and displacement; 1 x 1 m; the full height range is 4.6 cm by our own estimate from its normal map (the files do not say); for `scenes/wiki/make_bark.py` | **CC0** |

**Not in the repo** (git-ignored): about 23 MB in all. `make fetch-textures` (`models/fetch-textures.sh`) downloads them one at a time from Poly Haven's file server, with an honest client name, and checks their MD5s against Poly Haven's API. Used by the `scenes/relief_*.ray` scenes (`scenes/make_surface_relief.py`). PNG and JPEG are read by the same `third_party/stb/stb_image.h`.

## relief/: two small meshes with UVs

`relief/panel.obj` (a 2 x 2 square) and `relief/log.obj` (an open cylinder), written by `scenes/make_surface_relief.py`; in the repo.
