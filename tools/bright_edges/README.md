# Bright edges (mrt-198): the tests before the build

Why the white window reflections in the wine have stepped edges, and what a lens's diffraction does to
them, worked out from an existing linear picture before any renderer code. Plain python 3 with PIL, no numpy.
These are the model for the build; they are not part of the renderer.

Run them in a folder that holds `glass.pfm` and `bottle.pfm` (on the laptop: `~/renders/mrt-198-bright-edges`):

| | |
|---|---|
| `crop.py IN.pfm OUT.pfm X Y W H` | a crop of a `--linear-out` picture, top row first (glass: 425 245 240 520, bottle: 960 45 180 650 of the 1920x1080 wine) |
| `lib198.py` | the renderer's AgX and 8-bit write (src/tonemap.h, line for line), and the round aperture's pattern summed over a pixel pair (`kernel`) |
| `t1.py` | where the reflections are in the glass crop |
| `t2.py` | the cause: one reflection as rendered and 5 stops darker; a Gaussian filter; a first, coarser diffraction kernel (its f/2.8 sum is wrong: too few points) |
| `t3.py` | the lens at f/4, f/8, f/16 on one reflection, and the same on a picture with nothing over white |
| `t4.py CROP N [R]` | a whole crop before and after at f/N, 3 times the size |

The kernel stops at R pixels (16) and what falls beyond stays in its pixel; the build has to draw the
whole skirt. Findings: folio `topics/verdigray-bright-edges`.
