#!/usr/bin/env python3
"""Spectral demo (src/spectral.h): writes the scenes of docs/notes/spectral.png, four rows, one per effect.

  spectral_fluor_day / spectral_fluor_uv   (1) highlighters, brightened paper and a mineral, under daylight and a blacklight
  spectral_lamp_*                          (2) one still life under daylight, candle, sodium, fluorescent
  spectral_meta_*                          (3) two swatches that match in daylight, under daylight, tungsten, sodium
  spectral_water, spectral_didy_*,         (4) a tank of water, didymium glass under three lamps, four paints
  spectral_paints

Units: 1 = 10 cm, y up. Run from anywhere:  python3 scenes/make_spectral.py [--draft]
  --draft   quick settings: xres 320, n 4 (n 8 for the glass panels); default is xres 640, n 12 (n 16 glass)
Render the sheet:  tools/spectral_sheet.sh [threads] [--draft]
"""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
DRAFT = "--draft" in sys.argv
XRES = 320 if DRAFT else 640
N = 4 if DRAFT else 12
N_GLASS = 8 if DRAFT else 16

# Two reflectances that are the same 50% grey under daylight and part under other lamps (metamers).
# Made by:  tools/metamer_pair 0.5 0.5 0.5 incandescent 1 pair   (build: g++ -O2 -std=gnu++17 -Isrc -Isrc/libgm
#   tools/metamer_pair.cc src/libgm/*.cc -o metamer_pair). Under tungsten A is greener and B pinker; under sodium A is ~5x brighter.
REFL_A = "reflectance 380 0.499 390 0.499 400 0.503 410 0.543 420 0.583 430 0.594 440 0.650 450 0.551 460 0.412 470 0.407 480 0.350 490 0.294 500 0.243 510 0.206 520 0.213 530 0.295 540 0.426 550 0.562 560 0.799 570 0.957 580 0.966 590 0.821 600 0.566 610 0.309 620 0.178 630 0.129 640 0.159 650 0.238 660 0.327 670 0.401 680 0.451 690 0.483 700 0.496 710 0.500 720 0.501 730 0.501"
REFL_B = "reflectance 380 0.501 390 0.501 400 0.497 410 0.457 420 0.417 430 0.406 440 0.350 450 0.449 460 0.588 470 0.593 480 0.650 490 0.706 500 0.757 510 0.794 520 0.787 530 0.705 540 0.574 550 0.438 560 0.201 570 0.043 580 0.034 590 0.179 600 0.434 610 0.691 620 0.822 630 0.871 640 0.841 650 0.762 660 0.673 670 0.599 680 0.549 690 0.517 700 0.504 710 0.500 720 0.499 730 0.499"

# lamp name -> (spectrum, colour scale giving equal luminance)
LAMPS = {"daylight": ("daylight", 1.0), "candle": ("candle", 3.3), "sodium": ("sodium", 0.38),
         "fluorescent": ("fluorescent", 0.51), "incandescent": ("incandescent", 1.37)}


# falloff: the distance at which the traced panel (mrt-86) gives a white card facing it the
#  colour C: set so the subject keeps the brightness the old non-falling light gave it
def light(pos, size, normal, lamp, scale=1.0, samples=16, falloff=None):
    spec, c = LAMPS[lamp]
    c *= scale
    return ("    begin_light\n      position %s\n      size %s\n      normal %s\n      shadow_samples %d\n"
            "      spectrum %s\n      color %.3f %.3f %.3f\n%s    end_light\n"
            % (pos, size, normal, samples, spec, c, c, c, "      falloff %s\n" % falloff if falloff else ""))


def quad(v, material, comment=None):
    """v: four corners, top-left, top-right, bottom-right, bottom-left (a wall seen from +z) or any order giving the right facing."""
    s = ("    # %s\n" % comment) if comment else ""
    s += "    begin_poly\n" + "".join("      vertex %s\n" % p for p in v)
    s += "      poly 3 2 1 0\n      transform 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1\n"
    return s + "      begin_material\n" + material + "      end_material\n    end_poly\n"


def floor(y=-1, material=None):
    return quad(["-30 %s -30" % y, "30 %s -30" % y, "30 %s 30" % y, "-30 %s 30" % y], material or mat(".85 .85 .85"), "floor")


def wall(z, material=None, y0=-1, y1=8):
    return quad(["-30 %s %s" % (y1, z), "30 %s %s" % (y1, z), "30 %s %s" % (y0, z), "-30 %s %s" % (y0, z)],
                material or mat(".8 .8 .8"), "back wall")


def mat(color, extra="", phong=8, spec=.05):
    return "        color %s\n        ambient .1 .1 .1\n        phong %s\n        specular %s\n%s" % (color, phong, spec, extra)


def indent(extra):
    return "".join("        %s\n" % l for l in extra.split("\n") if l)


def box(lo, hi, material, comment=None):
    """Closed axis-aligned box lo..hi, from the unit cube and its transform."""
    c = [(l + h) / 2 for l, h in zip(lo, hi)]
    s = [(h - l) / 2 for l, h in zip(lo, hi)]
    out = ("    # %s\n" % comment) if comment else ""
    out += "    begin_poly\n"
    for v in ["1 1 1", "1 1 -1", "-1 1 -1", "-1 1 1", "1 -1 1", "1 -1 -1", "-1 -1 -1", "-1 -1 1"]:
        out += "      vertex %s\n" % v
    out += "      poly 0 1 2 3\n      poly 4 5 1 0\n      poly 7 6 5 4\n      poly 3 2 6 7\n      poly 0 3 7 4\n      poly 1 5 6 2\n"
    out += "      transform %g 0 0 %g  0 %g 0 %g  0 0 %g %g  0 0 0 1\n" % (s[0], c[0], s[1], c[1], s[2], c[2])
    return out + "      begin_material\n" + material + "      end_material\n    end_poly\n"


def block(center, half, yaw_deg, material, comment=None):
    """Closed box with half-sizes `half`, turned yaw_deg about y, centred at `center` (a mesh: glass spheres
    miss their own exit in path mode, so a sphere would show no `absorption`; see the README)."""
    import math
    c, s_ = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    out = box((-1, -1, -1), (1, 1, 1), material, comment)
    t = "      transform %g 0 %g %g  0 %g 0 %g  %g 0 %g %g  0 0 0 1\n" % (
        c * half[0], s_ * half[2], center[0], half[1], center[1], -s_ * half[0], c * half[2], center[2])
    return out.replace("      transform 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1\n", t)


def sphere(pos, r, material, comment=None):
    s = ("    # %s\n" % comment) if comment else ""
    return s + "    begin_sphere\n      position %s\n      radius %s\n      begin_material\n%s      end_material\n    end_sphere\n" % (pos, r, material)


GLASS = ("        color .02 .02 .02\n        ambient 0 0 0\n        phong 200\n        specular 1\n"
         "        reflectivity .04 .04 .04\n        refract_extinct 1 1 1\n        refract_index %s\n        absorption %s\n")


def write(name, header, body, eye, coi, focal=.8, aspect=1.5, n=None, bg="0 0 0", exposure=None):
    text = "".join("# %s\n" % l for l in header.strip().split("\n"))
    text += "begin_frame\n  integrator path\n  tonemap agx\n"
    if exposure is not None:
        text += "  exposure %s\n" % exposure
    text += "\n  begin_scene\n    background %s\n\n%s\n  end_scene\n" % (bg, body)
    text += ("  begin_view\n    coi %s\n    eye %s\n    vwidth 1\n    aspect %s\n    xres %d\n    focal %s\n    up 0 1 0\n    n %d\n  end_view\nend_frame\n"
             % (coi, eye, aspect, XRES, focal, n or N))
    with open(os.path.join(here, name + ".ray"), "w") as f:
        f.write(text)


# ---------------------------------------------------------------- row 1: fluorescence
def fluor(uv):
    dye = lambda spec, base: mat(base, "        fluorescence %s\n" % spec, phong=4, spec=.02)
    b = ""
    if uv:
        b += ("    # the blacklight tube: a long glowing bar (dim violet to the eye), and the UV-A lamp under it\n"
              # (`size`: along the slope, then along x, scene.cc: a rectangle's edges by its normal)
              "    begin_light\n      position 0 1.45 -2.6\n      size .5 6\n      normal 0 -1 .35\n      shadow_samples 16\n"
              "      spectrum blacklight\n      color 5 5 5\n      falloff 4.52\n    end_light\n"
              "    begin_light\n      position -2 5 5\n      size 3 3\n      normal 0 -.6 -1\n      shadow_samples 4\n"
              "      spectrum daylight\n      color .012 .012 .012\n      falloff 13.3\n    end_light\n")
        tube = "        color .6 .55 .75\n        ambient 0 0 0\n        phong 1\n        emission .9 .35 2.2\n"
    else:
        b += ("    # ordinary light: a big soft daylight lamp (the tube is off)\n"
              "    begin_light\n      position 0 5 2\n      size 5 4\n      normal 0 -1 -.25\n      shadow_samples 16\n"
              "      spectrum daylight\n      color 1.2 1.2 1.2\n      falloff 7.27\n    end_light\n")
        tube = "        color .75 .75 .78\n        ambient .1 .1 .1\n        phong 1\n"
    b += box((-3, 1.55, -2.95), (3, 1.85, -2.65), tube, "the tube fitting (lit violet when the blacklight is on)")
    b += floor(-1, mat(".16 .1 .07", phong=10, spec=.1)).replace("floor", "dark wooden desk")
    b += wall(-4, mat(".12 .12 .14"), -1, 8)
    # the paper, lying flat on the desk, with the optical brightener
    b += box((-2.3, -1, -1.6), (1.1, -.97, 1.7), dye("390 440 0.8 50", ".9 .9 .88"), "a sheet of white paper with an optical brightener")
    # lines of "writing" (dark ink) across the paper
    for i, z in enumerate((-1.1, -.55, 0, .55, 1.1)):
        b += box((-2.0, -.97, z - .04), (.8 - .25 * (i % 2), -.955, z + .04), mat(".03 .03 .05", phong=4), "ink line %d" % (i + 1) if i == 0 else None)
    # highlighter strokes laid over the writing
    b += box((-1.9, -.95, -.62), (-.1, -.93, -.46), dye("470 520 0.9 40", ".9 .9 .88"), "yellow highlighter strokes (green-yellow glow)")
    b += box((-1.9, -.95, -.07), (-.4, -.93, .09), dye("470 520 0.9 40", ".9 .9 .88"))
    b += box((-1.9, -.95, .48), (.2, -.93, .64), dye("560 595 0.8 45", ".95 .85 .85"), "orange-pink highlighter strokes")
    b += box((-1.9, -.95, 1.03), (-.5, -.93, 1.19), dye("560 595 0.8 45", ".95 .85 .85"))
    # a highlighter pen and cap
    b += box((.3, -.97, -1.2), (1.0, -.7, -.9), dye("470 520 0.9 40", ".9 .9 .88"), "the yellow highlighter pen")
    b += box((.3, -.97, -.9), (1.0, -.8, -.7), mat(".1 .1 .1"))
    # a fluorescent mineral, calcite-like, a few lumps on a grey base
    for p, r in (("2.4 -.45 -.6", .5), ("3.0 -.65 .1", .35), ("2.1 -.7 .5", .3), ("2.8 -.78 -1.0", .22)):
        b += sphere(p, r, dye("380 615 0.5 60", ".35 .35 .36"), "calcite-like mineral lump (red glow)" if r == .5 else None)
    head = ("scenes/spectral_fluor_%s.ray: row 1, fluorescence. A desk with a sheet of white paper (optical brightener), ink lines, yellow and\n"
            "orange-pink highlighter strokes, a yellow highlighter and some calcite-like mineral lumps (spectral.h; path mode only).\n" % ("uv" if uv else "day"))
    head += ("Lit by a blacklight tube (spectrum blacklight, a visible violet bar) and almost nothing else: the dyes take in the UV and glow, the\n"
             "ink and bare desk stay dark." if uv else
             "Lit by ordinary daylight: the dyes are pale, the paper white, the mineral grey. Same scene as spectral_fluor_uv.")
    write("spectral_fluor_" + ("uv" if uv else "day"), head, b, "0 3.0 6.5", "0.2 .2 -.5", focal=.9, aspect=1.5)


fluor(False)
fluor(True)


# ---------------------------------------------------------------- row 2: lamp colours
def still_life(lamp):
    b = light("0 3.3 .6", "3.4 2.4", "0 -1 0", lamp, falloff="5.75")
    b += floor(-1, mat(".7 .7 .7")) + wall(-3, mat(".75 .75 .75"))
    b += box((-1.0, -1, -.7), (1.0, -.93, 1.3), mat(".9 .9 .9", phong=60, spec=.2), "a white plate")
    b += sphere("-.3 -.52 .3", .42, mat(".75 .04 .03", phong=60, spec=.25), "a red apple")
    b += sphere(".5 -.65 .55", .33, mat(".95 .8 .05", phong=30, spec=.1), "a lemon")
    b += sphere("1.45 -.62 -.15", .36, mat(".25 .65 .05", phong=30, spec=.1), "a lime")
    b += sphere("-1.7 -.4 -.2", .55, mat(".05 .15 .75", phong=60, spec=.25), "a blue ball")
    head = ("scenes/spectral_lamp_%s.ray: row 2, lamps with real spectra. A small still life (a blue ball, a red apple and a lemon on a white plate,\n"
            "a lime) lit by one %s lamp (spectrum %s, colour scaled to equal brightness) so only the hues change. Sodium is one orange line: every hue collapses." % (lamp, lamp, lamp))
    write("spectral_lamp_" + lamp, head, b, "0 1.5 7.2", "0 -.4 0", focal=1.3)


for lamp in ("daylight", "candle", "sodium", "fluorescent"):
    still_life(lamp)


# ---------------------------------------------------------------- row 3: metamerism
def meta(lamp):
    b = light("0 3 6.5", "4 3", "0 -.55 -1", lamp, falloff="8.6")
    b += quad(["-30 8 -2", "30 8 -2", "30 -30 -2", "-30 -30 -2"], mat(".4 .4 .4"), "neutral grey backdrop")
    b += quad(["-1.15 1.0 0", "-.05 1.0 0", "-.05 -.9 0", "-1.15 -.9 0"],
              mat(".5 .5 .5", "        " + REFL_A + "\n"), "swatch A (left): reflectance A, a 50% grey in daylight")
    b += quad([".05 1.0 0", "1.15 1.0 0", "1.15 -.9 0", ".05 -.9 0"],
              mat(".5 .5 .5", "        " + REFL_B + "\n"), "swatch B (right): reflectance B, the metamer of A for daylight")
    head = ("scenes/spectral_meta_%s.ray: row 3, metamerism. Two fabric swatches, A left and B right, with different reflectance spectra\n"
            "(tools/metamer_pair) that are the same 50%% grey under daylight. Lit here by %s: " % (lamp, lamp))
    head += {"daylight": "identical, one grey panel.", "incandescent": "A goes greener, B pinker.",
             "sodium": "A is about five times brighter than B."}[lamp]
    write("spectral_meta_" + lamp, head, b, "0 .1 8", "0 .05 0", focal=1.7)


for lamp in ("daylight", "incandescent", "sodium"):
    meta(lamp)


# ---------------------------------------------------------------- row 4: absorption and paint
def water():
    b = light("1 6 6", "7 5", "0 -.7 -.7", "daylight", 1.4, falloff="11.2")
    b += floor(-1, mat(".9 .9 .9")) + wall(-4.5, mat(".9 .9 .9"))
    b += sphere("0 -.35 -2.3", .65, mat(".85 .1 .08", phong=30, spec=.1), "a red ball behind the tank, seen through the water")
    # 1 mm above the floor (z-fighting at its base otherwise, as the didymium block)
    b += box((-1, -.999, -1), (1, 3, 1), GLASS % ("1.33", "water 8"), "the tank: 2 x 4 x 2 units of water, 8 m per unit (the colour deepens with depth), 1 mm above the floor")
    b += sphere("2.3 -.3 .5", .7, mat(".9 .9 .9"), "a white ball beside it, for comparison")
    b += sphere("-2.3 -.35 .7", .65, mat(".95 .8 .05", phong=30, spec=.1), "a yellow ball beside it")
    head = ("scenes/spectral_water.ray: row 4, light absorbed by wavelength. A tall tank, 2 x 4 x 2 units of pure water (absorption water 8: 8 m per\n"
            "unit, refract_index 1.33), on white. Red goes first: the red ball behind it dims, and the water turns blue-green with the path length.")
    write("spectral_water", head, b, "0 1.3 11", "0 .9 0", focal=1.3, n=N_GLASS)


def didymium(lamp):
    b = light("0 7 5", "7 5", "0 -.8 -.6", lamp, .9, 25, falloff="11.1")
    b += floor(-1, mat(".9 .9 .9")) + wall(-4, mat(".45 .45 .47"))
    # 1 mm above the floor: a base on the floor's plane is z-fighting, which Embree and
    # OptiX decide differently (the CPU and --gpu then disagree at the block's foot)
    b += block((0, -.049, 0), (1.3, .95, .75), 30, GLASS % ("1.55", "didymium 3"), "a thick block of didymium glass (absorption didymium 3), turned 30 degrees, 1 mm above the floor")
    head = ("scenes/spectral_didy_%s.ray: row 4, didymium glass. A thick glass block (refract_index 1.55, absorption didymium 3) on white under one %s\n"
            "lamp, a large soft light. Didymium absorbs a narrow yellow band: lavender in daylight, pinker under tungsten, nearly black under sodium." % (lamp, lamp))
    write("spectral_didy_" + lamp, head, b, "0 1.4 8.5", "0 .2 0", focal=1.5, n=N_GLASS)


water()
for lamp in ("daylight", "incandescent", "sodium"):
    didymium(lamp)


def paints():
    b = light("0 2.5 8", "7 4", "0 -.35 -1", "daylight", 1.2, falloff="10.4")
    b += quad(["-30 8 -2", "30 8 -2", "30 -30 -2", "-30 -30 -2"], mat(".88 .88 .88"), "white backdrop")
    cells = [("-2.85", ".0 .45 .7", "", "1: the blue paint"),
             ("-.95", ".98 .85 .1", "", "2: the yellow paint"),
             (".95", ".5 .5 .5", "        pigment 1 .0 .45 .7\n        pigment 1 .98 .85 .1\n", "3: the two mixed as paint (pigment lines): green"),
             ("2.85", ".72 .69 .52", "", "4: the RGB average of the two colours: beige")]
    for x, col, extra, label in cells:
        x = float(x)
        m = ("        ambient .1 .1 .1\n        phong 4\n        specular .02\n" + extra) if extra else mat(col, phong=4, spec=.02)
        b += quad(["%g .9 0" % (x - .85), "%g .9 0" % (x + .85), "%g -.9 0" % (x + .85), "%g -.9 0" % (x - .85)], m, "swatch " + label)
    head = ("scenes/spectral_paints.ray: row 4, mixing paints. Four swatches, left to right: (1) the blue paint (colour 0 .45 .7), (2) the yellow paint\n"
            "(colour .98 .85 .1), (3) the two mixed as paint (pigment 1 0 .45 .7 and pigment 1 .98 .85 .1, Kubelka-Munk: green), (4) the naive RGB\n"
            "average of the two (colour .72 .69 .52: beige).")
    write("spectral_paints", head, b, "0 0 9.5", "0 0 0", focal=1.05, aspect=1.5)


paints()
