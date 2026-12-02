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
