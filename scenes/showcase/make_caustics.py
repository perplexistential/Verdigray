#!/usr/bin/env python3
"""Writes wine_sun.ray: low sun through a glass of red wine onto a pale cloth, the light it focuses lying
inside its long shadow. The glass and the wine are models/wine (tools/make_wine_models.py); 1 unit = 10 cm.
    python3 make_caustics.py [xres] [n] [sun_radius]"""
import math, os, sys
from rayfile import *
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
from lathe import revolve

# a stemless wine glass, solid on the left of the profile as lathe.py wants: under the foot, up the
# outside, over the lip, down the inside; and the wine a hair inside it
OUTER = [(.30, .03), (.37, .08), (.43, .18), (.47, .32), (.485, .46), (.47, .62), (.44, .80), (.405, .98), (.381, 1.16)]
INNER = [(.365, 1.16), (.385, .98), (.42, .80), (.45, .62), (.465, .46), (.45, .32), (.41, .20), (.33, .11), (.18, .085), (0, .08)]
LEVEL = .66


def spline(pts, per=14):
    p = [pts[0]] + pts + [pts[-1]]
    out = []
    for i in range(1, len(p) - 2):
        for s in range(per):
            t = s / per
            out.append(tuple(.5*(2*p[i][j] + (-p[i-1][j] + p[i+1][j])*t + (2*p[i-1][j] - 5*p[i][j] + 4*p[i+1][j] - p[i+2][j])*t*t
                                 + (-p[i-1][j] + 3*p[i][j] - 3*p[i+1][j] + p[i+2][j])*t**3) for j in range(2)))
    return out + [pts[-1]]


outer, inner = spline(OUTER), spline(INNER)
revolve([(0, .03), (.27, .012), (.30, .012)] + outer + [(.379, 1.170), (.373, 1.174), (.367, 1.170)] + inner,
        os.path.join(HERE, "stemless_glass.obj"), 192)
g = .006
low = [(r, y + g) for r, y in reversed(inner) if y + g < LEVEL]
low = [(max(r - g, 0), y) for r, y in low]
edge = .452 - g
revolve(low + [(edge, LEVEL), (edge, LEVEL), (0, LEVEL)], os.path.join(HERE, "stemless_wine.obj"), 192)

XRES = int(sys.argv[1]) if len(sys.argv) > 1 else 1920
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SUN = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0   # soft sun disk: wide enough for bounced paths to hit

# the sun: a small ball far off, behind the glass and to the right
ELEVATION, AZIMUTH, DIST = math.radians(27), math.radians(128), 60.0   # azimuth from +z (the camera) towards +x
sun = (DIST*math.cos(ELEVATION)*math.sin(AZIMUTH), DIST*math.sin(ELEVATION), DIST*math.cos(ELEVATION)*math.cos(AZIMUTH))

body = ""
body += "    begin_light\n      position %s\n      radius %g\n      shadow_samples 4\n      color 2.3 1.95 1.5\n    end_light\n\n" % (v(sun), SUN)

cloth = material((.80, .78, .74), extra=["begin_texture noise", "  scale 28", "  octaves 3", "  color_a .82 .80 .76",
                                         "  color_b .74 .72 .68", "end_texture"])
body += quad([(-60, 0, -60), (60, 0, -60), (60, 0, 60), (-60, 0, 60)], (0, 1, 0), cloth)

body += mesh("stemless_glass.obj", material((0, 0, 0), extra=["refract_index 1.5", "refract_extinct .985 .99 .985"]))
body += mesh("stemless_wine.obj",
             material((0, 0, 0), extra=["refract_index 1.34", "refract_extinct .72 .04 .06"]))

scene("wine_sun.ray",
      ["Caustics: low sun through a glass of red wine; ordinary bounced paths find the sun through glass and wine.",
       "Written by make_caustics.py (which also writes the two glass meshes: run it first); edit that, not this.",
       "Render (from scenes/showcase/):  ../../mray --no-denoise < wine_sun.ray | magick - -flip out.png"],
      ["integrator path", "max_bounces 10", "clamp_indirect 0", "tonemap agx", "exposure -0.45", "texture_filter off",
       "environment ../../models/hdri/studio_small_09_2k.hdr", "environment_intensity 0.17", "environment_rotate 100"],
      body,
      view((1.3, 4.6, 5.3), (-.95, .2, .65), 1.7, XRES, N, aspect=1.5),
      background=(.16, .19, .26))
