#!/usr/bin/env python3
"""Writes cornell.ray: the Cornell box from the measured data of Cornell's Program of Computer Graphics
(graphics.cornell.edu/online/box/data.html), with its two blocks, plus one glass ball.
    python3 make_cornell.py [xres] [n]"""
import sys
from rayfile import *

XRES = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
N = int(sys.argv[2]) if len(sys.argv) > 2 else 48


def P(x, y, z):
    """The measured box (millimetres, camera looking +z) in scene units of 100 mm, camera looking -z."""
    return ((278 - x) / 100, y / 100, (279.6 - z) / 100)


white = material((.74, .73, .70))
red = material((.50, .046, .038))
green = material((.11, .36, .073))

W, H, D = 556, 548.8, 559.2
body = ""
body += quad([P(0, 0, 0), P(W, 0, 0), P(W, 0, D), P(0, 0, D)], (0, 1, 0), white)        # floor
body += quad([P(0, H, 0), P(W, H, 0), P(W, H, D), P(0, H, D)], (0, -1, 0), white)       # ceiling
body += quad([P(0, 0, D), P(W, 0, D), P(W, H, D), P(0, H, D)], (0, 0, 1), white)        # back wall
body += quad([P(W, 0, 0), P(W, 0, D), P(W, H, D), P(W, H, 0)], (1, 0, 0), red)          # left in the picture
body += quad([P(0, 0, 0), P(0, 0, D), P(0, H, D), P(0, H, 0)], (-1, 0, 0), green)       # right

# the light: one open panel flush in the ceiling, nothing in front of it. A glowing polygon, sampled directly;
# light through or off the ball is found by ordinary bounced paths.
body += quad([P(343, H - .2, 227), P(343, H - .2, 332), P(213, H - .2, 332), P(213, H - .2, 227)], (0, -1, 0),
             material((.78, .76, .72), extra=["emission 18.4 13 4.7"]))


def block(corners, height):
    """corners: the four (x, z) of the top face in order."""
    top = [P(x, height, z) for x, z in corners]
    base = [P(x, 0, z) for x, z in corners]
    cx = sum(p[0] for p in top) / 4
    cz = sum(p[2] for p in top) / 4
    faces = [(top, (0, 1, 0))]
    for i in range(4):
        j = (i + 1) % 4
        mid = ((base[i][0] + base[j][0]) / 2 - cx, 0, (base[i][2] + base[j][2]) / 2 - cz)
        faces.append(([base[i], base[j], top[j], top[i]], mid))
    return poly(faces, white)


body += block([(130, 65), (82, 225), (240, 272), (290, 114)], 165)      # short block
body += block([(423, 247), (265, 296), (314, 456), (472, 406)], 330)    # tall block

# a solid glass ball on the floor, in front of the tall block
body += sphere(P(432, 76.2, 112), .76, material((0, 0, 0), extra=["refract_index 1.5", "refract_extinct .992 .995 .993"]))

scene("cornell.ray",
      ["The Cornell box: measured geometry and reflectances, one open ceiling light, a glass ball.",
       "Written by make_cornell.py; edit that, not this.",
       "Render (from scenes/showcase/):  ../../mray --no-denoise --sampling fixed --linear-out p.pfm < cornell.ray > /dev/null",
       "then  python3 merge.py srgb 2.2 out.ppm p.pfm && magick out.ppm -flip out.png  (plain sRGB, as Cornell's picture",
       "reads; the tonemap agx line below is only for looking at mray's own output)."],
      ["integrator path", "max_bounces 12", "clamp_indirect 0", "tonemap agx", "exposure 2.3"],
      body,
      view(P(278, 273, -800), P(278, 273, 280), 1.44, XRES, N))
