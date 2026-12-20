#!/usr/bin/env python3
"""Writes lamp.ray (and its meshes): a bare bulb in a pendant shade over a table at night, the bloom picture.
    python3 make_lamp.py [xres] [n]
The scene is the same with and without bloom; bloom is a command-line flag (the traced veiling glare)."""
import os, random, sys
from rayfile import *
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import lathe

XRES = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
rng = random.Random(7)


def rounded(profile, k=6):
    """Catmull-Rom through the profile's points, so a turned silhouette is a curve; a doubled point stays a
    hard edge, and straight two-point runs stay straight."""
    runs = [[profile[0]]]
    for p in profile[1:]:
        if p == runs[-1][-1]:
            runs.append([p])
        else:
            runs[-1].append(p)
    out = []
    for run in runs:
        ends = [run[0]] + run + [run[-1]]
        out.append(run[0])
        for a, b, c, d in zip(ends, ends[1:], ends[2:], ends[3:]):
            for i in range(1, k + 1):
                t = i / k
                q = tuple(.5 * (2 * b[j] + (c[j] - a[j]) * t + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t * t
                                + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t ** 3) for j in (0, 1))
                out.append(c if i == k else (max(0.0, q[0]), q[1]))
    return out


def turned(name, profile, segments=128):
    lathe.revolve(rounded(profile), os.path.join(HERE, name), segments)


def plaster(a, b, scale, kind="noise", *more):
    return material(a, extra=["begin_texture " + kind, "  scale %g" % scale, "  color_a " + v(a),
                              "  color_b " + v(b)] + ["  " + m for m in more] + ["end_texture"])


# units of one metre; the table top is y = 0
body = ""

# the table: a dark oiled oak top whose front edge is in the picture
wood = material((.19, .125, .072), phong=90, specular=.04,
                extra=["begin_texture wood", "  scale 7", "  color_a .19 .125 .072", "  color_b .085 .055 .032",
                       "  rings 5", "  axis x", "  turbulence 1.1", "end_texture"])
body += box((-1.4, -.05, -.55), (1.4, 0, .30), wood)
body += quad([(-4, -1.4, -.72), (4, -1.4, -.72), (4, 2.6, -.72), (-4, 2.6, -.72)], (0, 0, 1),
             plaster((.20, .17, .145), (.13, .11, .095), 3.5, "noise", "octaves 6"))

# the shade: spun metal, dark enamel outside, warm cream inside
RIM, TOP, LOW, R = .150, .118, .545, .205
outer = [(R, LOW), (R * .985, LOW + .022), (R * .90, LOW + .062), (R * .70, LOW + .100), (R * .44, LOW + TOP),
         (.036, LOW + TOP + .012), (.030, LOW + TOP + .060), (.000, LOW + TOP + .064)]
inner = [(.000, LOW + TOP - .006), (R * .42, LOW + TOP - .008), (R * .68, LOW + .092), (R * .87, LOW + .056),
         (R * .955, LOW + .020), (R * .965, LOW)]
turned("shade_out.obj", [(R * .965, LOW), (R, LOW), (R, LOW)] + outer[1:])
turned("shade_in.obj", inner)
body += mesh("shade_out.obj", material((.045, .130, .115), phong=18, specular=.10))
body += mesh("shade_in.obj", material((.20, .125, .050), phong=60, specular=.06))
body += box((-.004, LOW + TOP + .06, -.004), (.004, 1.6, .004), material((.015, .013, .012)))

# a faint cool fill from the right, never seen itself: it draws the shade's outline on its dark enamel
body += ("    begin_light\n      position 1.5 1.3 .5\n      radius .18\n      geometry off\n      color .11 .17 .27\n"
         "    end_light\n\n")

# the bulb: a glowing ball at the rim, the only lamp in the room (2700 K)
body += sphere((0, LOW - .002, 0), .031, material((.8, .7, .55), extra=["emission 190 108 46"]))
turned("socket.obj", [(.000, LOW + .044), (.019, LOW + .046), (.019, LOW + .046), (.019, LOW + .108),
                      (.000, LOW + .110)], 48)
body += mesh("socket.obj", material((.012, .010, .008)))

# the window behind: night outside, cool against the lamp
sill, head, left, right, z = .16, .86, -.86, -.42, -.715
body += quad([(left, sill, z), (right, sill, z), (right, head, z), (left, head, z)], (0, 0, 1),
             material((0, 0, 0), extra=["emission .0016 .0042 .013"]))
frame = material((.11, .095, .08), phong=40, specular=.05)
mid = (left + right) / 2
for x in (left - .012, mid, right + .012):
    body += box((x - .014, sill - .02, z), (x + .014, head + .02, z + .03), frame)
for y in (sill - .012, sill + (head - sill) * .6, head + .012):
    body += box((left - .03, y - .012, z), (right + .03, y + .012, z + .035), frame)
body += box((left - .06, sill - .055, z), (right + .06, sill - .025, z + .09), frame)

# a stoneware jug
turned("jug.obj", [(.000, .002), (.055, .000), (.055, .000), (.078, .030), (.088, .075), (.080, .125), (.052, .165),
                   (.037, .195), (.036, .225), (.046, .252), (.046, .252), (.040, .252), (.030, .222),
                   (.000, .215)])
body += mesh("jug.obj", material((.33, .36, .33), phong=120, specular=.12,
                                 extra=["begin_texture noise", "  scale 60", "  color_a .36 .39 .35",
                                        "  color_b .27 .28 .25", "  octaves 3", "end_texture"]),
             translate=(-.275, 0, -.09))
grip = rounded([(.040, .212), (.085, .215), (.110, .185), (.114, .140), (.102, .100), (.072, .082)], 30)
for d, y in grip:
    body += sphere((-.275 - d, y, -.09), .011, material((.33, .36, .33), phong=120, specular=.12))

# a wooden bowl of pears and apples
turned("bowl.obj", [(.000, .006), (.060, .000), (.060, .000), (.110, .022), (.138, .056), (.146, .074),
                    (.146, .074), (.136, .074), (.126, .058), (.098, .030), (.000, .018)])
body += mesh("bowl.obj", material((.20, .085, .035), phong=60, specular=.06), translate=(.10, 0, -.03))
turned("apple.obj", [(.000, .006), (.016, .000), (.034, .010), (.042, .032), (.040, .056), (.027, .070),
                     (.010, .069), (.000, .062)])
turned("pear.obj", [(.000, .004), (.022, .000), (.037, .014), (.040, .034), (.031, .055), (.019, .074),
                    (.015, .090), (.009, .099), (.000, .101)])
for name, x, y, zz, color, turn, tilt in (("apple.obj", .045, .028, -.035, (.42, .028, .018), 20, 6),
                                          ("apple.obj", .135, .026, -.070, (.55, .30, .035), 70, -10),
                                          ("pear.obj", .150, .030, .010, (.45, .36, .045), 0, -14)):
    body += mesh(name, material(color, phong=90, specular=.14), rotate=(tilt, turn, tilt / 2), translate=(x, y, zz))
    body += box((x - .002, y + .060, zz - .002), (x + .002, y + .084, zz + .002), material((.06, .035, .015)))

# two books and a cup
for y0, h, x0, x1, z0, z1, cover in ((0, .034, .27, .50, -.10, .09, (.16, .022, .020)),
                                     (.034, .028, .29, .49, -.09, .075, (.018, .045, .085))):
    board = material(cover, phong=30, specular=.04)
    body += box((x0, y0, z0), (x1, y0 + .005, z1), board)
    body += box((x0, y0 + h - .005, z0), (x1, y0 + h, z1), board)
    body += box((x0, y0 + .005, z0), (x0 + .008, y0 + h - .005, z1), board)
    body += box((x0 + .008, y0 + .005, z0 + .006), (x1 - .006, y0 + h - .005, z1 - .006), material((.62, .55, .42)))
turned("cup.obj", [(.000, .004), (.028, .000), (.028, .000), (.035, .020), (.039, .072), (.039, .072), (.034, .072),
                   (.030, .020), (.000, .012)])
body += mesh("cup.obj", material((.60, .57, .50), phong=160, specular=.12), translate=(.385, .062, -.005))

scene("lamp.ray",
      ["A bare bulb in a pendant shade over a still life: the bloom picture.",
       "Written by make_lamp.py (which also writes its meshes); edit that, not this.",
       "Render (from scenes/showcase/), with bloom:",
       "  ../../mray --no-denoise --sampling fixed --bloom 0.04 < lamp.ray | magick - -flip out.png",
       "without bloom: drop --bloom."],
      ["integrator path", "max_bounces 8", "clamp_indirect 0", "tonemap agx", "exposure 3.2", "texture_filter off"],
      body,
      view((0, .34, 1.62), (0, .352, 0), 1.40, XRES, N, aspect=1.5))
