#!/usr/bin/env python3
"""A glass of water on the sill of an open window, in the sun (wiki: the caustics page). Units of one centimetre; the
sill's top is y = 0, the wall 28 thick, the floor 92 below.

The light is the sky map as it was photographed (common.SKY, strength 1), with its own sun, and nothing else: no lamp, no fill.
It comes in by one window of three lights in a wooden frame. The middle light's casement stands open, outward, on its hinges on
the left, so the sun gets to the glass through air; the lights beside it are shut, each with its pane (single glazing). Behind us
is a closed room. The sun is the map's: 47.9 degrees up and as wide as the real one (four fifths of its light within .27 degrees
of its middle), turned to stand where the picture had it (69.4 degrees from +x, away from us). The picture used to have a sun of
its own, 31 degrees up and yellow. The map has no such sun, so the shadow is now 10 long, not 18, and the light white.

The bright lines: they start from the map's sun. Lamp paths start from the environment too
(src/lamp_paths.cc, lampPathAs, fromEnv; aimed at the glass), go through plain glass and water, and are joined to the
camera where they land; where the sill is seen through the glass they are merged. So the map stays whole and no lamp stands in
for its sun. `caustics photons` could not do it (src/env.h: photons do not start from the map). Two limits of lamp paths:
  - they end at a pane (lampGlass() asks for !isThinWalled()). What little sun reaches the glass by way of a pane is found
    by the camera's paths alone: the right light, but as rare dots. The open casement keeps the main beam clear of this
  - they end at glass with `dispersion`, so water and glass have one index for all colours here. Real ones would give the
    lines thin coloured edges. That is missing, and it is the renderer's limit, not a choice
Worked out by following 60000 rays of the sun through the shapes below: beside the glass, round 48 square centimetres' worth of
sunlight land. A bright line runs from the foot of the glass away from the sun, 10 times as strong as the plain sunlight at the
foot, 4 at 5 cm from the glass's middle, 2 at 6, and stops at 7; then the shadow, the rim's fine line, and its end at 13.

`lamp_images off` is gone. It was set for speed: that search finds, by points of its own, the image of a lamp seen through
glass or mirrored in it. The camera's paths find the same light, and the two share it (src/lamp_image.h), so nothing was lost
by it. It works for lamps only: with none in the scene the renderer leaves it off by itself and says so. The sun's own
glints in glass and water are therefore the camera's alone: expect dots there.

The water touches the glass. The picture had .012 of air between them, two more mirrors at every crossing: by the same count
the bright line lost a tenth to a quarter of its strength, and most of it right at the foot. Now there are three surfaces, each
with the index of its inner side over that of its outer side: glass to air 1.5, water to glass 1.333 / 1.5, water to air 1.333.
One small thing is lost: a way through the glass that ends at the water is not dimmed by the glass (at most half a hundredth).
The water climbs the glass by 1.7 mm all round, as water does (capillary length 2.7 mm; how far it climbs hangs on how clean
the glass is: chosen, not measured). Its colour is that of pure water (Pope and Fry 1997, the table in src/spectral.h: .28 to
.34 per metre in the red, .057 green, .009 blue). The picture's took out two to three times as much.

How much light, in the map's units (1 is about 18000 lux: 4.8 on open level ground, some 85000 lux), on the sill by the glass:
    the sun, 4.52 on a face toward it x sin 47.9                                      3.35
    the sky through the window, added up from the map (frame and panes taken off)      .72
    from the room: some 39000 units cm2 come in, a third is sent back at first, 61 m2 of
        surfaces return 60 %: 39000 x .35 / (607000 x .40)                             .06
    together                                                                          4.13, or 74000 lux; .78 in shadow
The shadow gets 19 % of the light, as it did with the fill (20 %). A white card there sends out 4.13 / pi = 1.31. Exposure .15
brought it to 1.46, and the sill to .75: as bright as the picture was, but nearly white at the right. So half a stop less, -.35: 1.03, .53.
For trying out, from the environment: EXPOSURE."""
from common import *

rng = random.Random(31)
body = ""


def emit(name, m, material_, smooth_=True):
    global body
    body += mesh(m.write(name), material_, smooth_)


def reflects(r, g, b):
    """a `color` for something that sends back these parts of the light (a material's color is read as sRGB)"""
    return tuple(12.92 * c if c < .0031308 else 1.055 * c ** (1 / 2.4) - .055 for c in (r, g, b))


def turned(name, profile, material_, at=(0, 0, 0), segments=180):
    verts, tris, _ = revolve(profile, segments)
    emit(name, Mesh().add(verts, tris, move=at), material_)


# ---- the tumbler and its water, which touches it: three surfaces, glass to air, water to glass, water to air
def wall(y):                                    # the glass's inner radius
    return 3.02 + (y - 1.4) * .0448


GLASS, WATER = 1.5, 1.333                       # refractive indices
LEVEL, CLIMB, REACH = 7.8, .17, .272            # the water's height; how far it climbs the glass, and over what width
TOUCH = LEVEL + CLIMB
# the foot's edge and the lip are quarter and half circles in steps of 7.5 degrees, so that no facet shows close up
arc = lambda x, y, r, a, b: [(x + r * math.cos(math.radians(a + (b - a) * i / round(abs(b - a) / 7.5))),
                              y + r * math.sin(math.radians(a + (b - a) * i / round(abs(b - a) / 7.5)))) for i in range(round(abs(b - a) / 7.5) + 1)]
LIP = (3.65 - wall(11.0)) / 2
glass = [(0, 0), (1.5, 0)] + arc(2.9, .3, .3, -90, 0) + [(3.2 + .45 * t, .4 + 10.6 * t) for t in (0, .02, .25, .5, .75, .98)]
glass += arc(3.65 - LIP, 11.0, LIP, 0, 180) + [(wall(10.8), 10.8), (wall(9.5), 9.5), (wall(TOUCH), TOUCH)]
wet = finer([(0, .93), (1.3, .93), (2.6, .96), (2.92, 1.12), (wall(1.4), 1.4), (wall(1.6), 1.6), (wall(4), 4), (wall(TOUCH), TOUCH)], 64)
# (a second point close to each bend, so that the straight walls keep their true direction: the bright line hangs on it)
top = [(wall(TOUCH) * (1 - (i / 32) ** 2), LEVEL + CLIMB * math.exp(-wall(TOUCH) * (i / 32) ** 2 / REACH)) for i in range(33)]
clear = "refract_extinct 0.997 0.9994 0.9999"   # pure water, what is left after 1 cm
turned("tumbler.obj", glass, mat((0, 0, 0), 300, 0, "refract_index %g" % GLASS, "refract_extinct 0.985 0.995 0.99"), (0, .004, 0))
turned("water.obj", wet, mat((0, 0, 0), 300, 0, "refract_index %.6f" % (WATER / GLASS), clear), (0, .004, 0))
turned("water_top.obj", top, mat((0, 0, 0), 300, 0, "refract_index %g" % WATER, clear), (0, .004, 0))

# ---- the sill: old cream paint over wood, and the window's frame behind
paint_ = patterned((.74, .71, .62), (.62, .58, .49), .22, "noise", 33, 1,
                   "tex octaves 7")
edge = patterned((.70, .67, .58), (.42, .33, .22), .7, "noise", 10, 0, "tex octaves 7")


def bar(name, size, at, material_=paint_, r=.3):
    verts, tris = rounded_box(size, r, 4)
    emit(name, Mesh().add(verts, tris, move=at), material_)


X0, X1, HIGH = -53.5, 51.0, 112.0               # the window's opening: three lights side by side
MID, WIDE = (X0 + X1) / 2, X1 - X0
OUT, IN = -12.8, 15.0                           # the wall's two faces
bar("sill.obj", (WIDE + 6, 3.0, 27), (MID, -1.5, 3.0))
bar("water_rail.obj", (WIDE, 2.6, 2.4), (MID, 1.3, -11.6))
bar("head.obj", (WIDE, 3.0, 2.6), (MID, HIGH - 1.5, -11.8))
bar("jamb0.obj", (3.4, HIGH, 2.6), (-19, HIGH / 2, -11.8))
bar("jamb1.obj", (2.4, HIGH, 2.2), (17, HIGH / 2, -11.8))
bar("side0.obj", (2.6, HIGH, 2.6), (X0 + 1.3, HIGH / 2, -11.8))
bar("side1.obj", (2.6, HIGH, 2.6), (X1 - 1.3, HIGH / 2, -11.8))
bar("lip.obj", (WIDE, .5, 1.0), (MID, -.05, -10.0), edge, .2)
bar("outer_sill.obj", (WIDE, 3.0, 6.6), (MID, -1.55, -13.7))

# the panes of the two shut lights, a little way into the wood all round
pane = mat((0, 0, 0), 300, 0, "refract_index 1.52", "refract_extinct 1 1 1", "thin_walled on")      # single glazing
for a, b in ((X0 + 2.3, -20.4), (17.9, X1 - 2.3)):
    body += quad([(a, 2.4, -11.8), (b, 2.4, -11.8), (b, HIGH - 2.8, -11.8), (a, HIGH - 2.8, -11.8)], (0, 0, 1), pane)

# the middle light's casement, open outward by 105 degrees on its hinges at the left jamb
HINGE, OPEN = (-17.5, 0, -14.6), 105.0
leaf_ = Mesh()
for lo, hi in (((0, 2.9), (4.2, 108.4)), ((28.4, 2.9), (32.6, 108.4)), ((0, 2.9), (32.6, 7.9)), ((0, 104.2), (32.6, 108.4)),
               ((4.0, 56.0), (28.6, 57.8))):
    verts, tris = rounded_box((hi[0] - lo[0], hi[1] - lo[1], 2.4), .3, 3)
    leaf_.add([add(HINGE, rotate(add(p, ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0)), 0, OPEN, 0)) for p in verts], tris)
emit("casement.obj", leaf_, paint_)
for lo, hi in ((7.6, 56.3), (57.5, 104.5)):
    body += quad([add(HINGE, rotate(p, 0, OPEN, 0)) for p in ((3.9, lo, 0), (28.7, lo, 0), (28.7, hi, 0), (3.9, hi, 0))],
                 rotate((0, 0, 1), 0, OPEN, 0), pane)

# ---- the room, closed but for that window. Only the sill is seen; the rest is there for the light it gives back
FLOOR, CEILING, LEFT, RIGHT, FRONT = -92.0, 160.0, -160.0, 240.0, 330.0
plaster = patterned((.86, .84, .79), (.82, .79, .74), .05, "noise", 1, 0, "tex octaves 5")
body += box((LEFT - 20, FLOOR, OUT), (RIGHT + 20, -2.9, IN), plaster) + box((LEFT - 20, HIGH, OUT), (RIGHT + 20, CEILING, IN), plaster)
body += box((LEFT - 20, -2.9, OUT), (X0, HIGH, IN), plaster) + box((X1, -2.9, OUT), (RIGHT + 20, HIGH, IN), plaster)
body += box((LEFT - 20, FLOOR, IN), (LEFT, CEILING, FRONT), plaster) + box((RIGHT, FLOOR, IN), (RIGHT + 20, CEILING, FRONT), plaster)
body += box((LEFT - 20, FLOOR, FRONT), (RIGHT + 20, CEILING, FRONT + 20), plaster)
body += box((LEFT - 20, CEILING, OUT), (RIGHT + 20, CEILING + 20, FRONT + 20), mat((.87, .855, .82)))
body += box((LEFT - 20, FLOOR - 20, OUT), (RIGHT + 20, FLOOR, FRONT + 20),
            patterned((.58, .42, .27), (.46, .32, .19), .1, "wood", 1, 0, "tex axis x"))


# ---- the garden below and beyond
# It runs on to a hedge 30 m off, so that next to nothing of the map shows below its horizon, where it has no real ground.
# The colours are what grass and leaves send back; they used to be read as sRGB and came out some seven to ten times too dark.
GROUND = -102.0


def lawn(u, v):
    s = 2 * u - 1
    x, z = 200 * s + 2800 * s ** 3, -13 - 300 * v - 2700 * v ** 3
    return (x, GROUND + 9 * (fbm(x / 44.0 + 90, -z / 33.0, 4) - .5), z)


def hedge(u, v):
    lump = 60 * (fbm(u * 60, v * 5, 4, 8) - .5)
    a = v * math.pi * .62
    return (-3000 + 6000 * u, GROUND + (125 + lump) * math.sin(a), -2940 - 70 * (1 - math.cos(a)) + lump)


verts, tris, _ = sheet(lawn, 160, 120)
emit("garden.obj", Mesh().add(verts, tris), patterned(reflects(.09, .17, .04), reflects(.025, .055, .012), .06, "noise", 1, 0,
                                                      "tex octaves 7"))
verts, tris, _ = sheet(hedge, 500, 20)
emit("hedge.obj", Mesh().add(verts, tris), patterned(reflects(.07, .13, .03), reflects(.025, .05, .012), .06, "noise", 1, 0,
                                                     "tex octaves 6"))
bush = [Mesh() for _ in range(3)]
# one leaf: pointed at both ends, folded a little along its middle, its tip bent down
LEAF = [(-1.0, .0), (-.55, .42), (0, .58), (.5, .40), (1.0, 0)]
leaf_verts = [(t, -.10 * t * t, 0) for t, _ in LEAF] + [(t, -.10 * t * t + .30 * w, s * w) for s in (-1, 1) for t, w in LEAF[1:4]]
leaf_tris = [(0, 1, 5), (1, 6, 5), (1, 2, 6), (2, 7, 6), (2, 3, 7), (3, 4, 7),
             (0, 8, 1), (1, 8, 9), (1, 9, 2), (2, 9, 10), (2, 10, 3), (3, 10, 4)]
for n in range(5200):
    cx, cz = [(-34, -52), (6, -75), (38, -46), (-10, -110)][n % 4]
    a, b = rng.uniform(0, 6.28), math.acos(rng.uniform(-1, 1))
    rad = 17 * rng.uniform(.6, 1.05)
    c = math.cos(b)                             # round above, and down to the ground below
    p = (cx + rad * math.sin(b) * math.cos(a), -55 + rad * c * (.8 if c > 0 else 2.7), cz + rad * math.sin(b) * math.sin(a))
    q = 2.6
    bush[n % 3].add([mul(p_, q) for p_ in leaf_verts], leaf_tris, turn=(rng.uniform(-60, 60), rng.uniform(0, 360), rng.uniform(-60, 60)),
                    move=p)
for k, color in enumerate(((.07, .18, .035), (.13, .26, .05), (.035, .10, .025))):
    emit("bush%d.obj" % k, bush[k], mat(reflects(*color), 8, 1))


# ---- a lemon and two of its leaves at the side
def lemon(p):
    x, y, z = p
    r = math.sqrt(x * x / 3.6 ** 2 + y * y / 2.6 ** 2 + z * z / 2.6 ** 2)
    tip = .55 * math.exp(-((abs(x) - 3.9) ** 2 + y * y + z * z) / .35)
    return (r - 1) * 2.6 - tip


def skin(way):
    """how far out the lemon's skin lies along a ray from its middle"""
    lo, hi = 2.0, 5.0
    for _ in range(22):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if lemon(mul(way, mid)) < 0 else (lo, mid)
    return lo


# the oil glands: spread over the skin itself, evenly but none in line (a spiral over the ball, each point pushed aside a little), about
# 45 on a square centimetre, .8 to 1.7 mm wide. By eye, after photographs of lemons; no count was found. (There was one in each
# small cube of space before, so few and in clumps that the lemon looked like plastic close up)
CELL, PITS = .10, {}
glands = random.Random(19)
for i in range(5000):
    c, turn = 1 - 2 * (i + .5) / 5000, i * 2.399963
    way = [c, math.sqrt(1 - c * c) * math.cos(turn), math.sqrt(1 - c * c) * math.sin(turn)]
    way = [q + glands.gauss(0, .0085) for q in way]
    way = [q / math.hypot(*way) for q in way]
    at = mul(way, skin(way))
    PITS.setdefault(tuple(math.floor(q / CELL) for q in at), []).append((at, glands.uniform(.040, .085), glands.uniform(.55, 1)))


def pit(p):
    """how deep the peel is pressed in at p by the oil glands near it: a soft round hollow for each"""
    home, deep = [math.floor(c / CELL) for c in p], 0.0
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                for at, wide, much in PITS.get((home[0] + i, home[1] + j, home[2] + k), ()):
                    d = math.dist(p, at) / wide
                    if d < 1:
                        deep = max(deep, much * wide / .062 * (1 - d * d) ** 2)
    return deep


def peel(u, v):
    """the lemon's skin; v runs from one end to the other, closer together at the ends"""
    a, b = 2 * math.pi * u, math.pi * v
    way = (-math.cos(b), math.sin(b) * math.cos(a), math.sin(b) * math.sin(a))
    lo = skin(way)
    p = mul(way, lo)
    swell = .05 * (fbm(p[0] * .7 + 9, p[1] * .7 + p[2] * .5 + 9, 3, 2) - .5)            # no lemon is quite even
    swell += .012 * (fbm(p[0] * 3 + 40, p[1] * 3 + p[2] * 2 + 40, 3, 5) - .5)           # and its peel is a little lumpy between the pits
    return mul(way, lo + swell - .0085 * pit(p))


verts, tris, _ = sheet(peel, 1100 if FINE else 400, 700 if FINE else 250, wrap_u=True)
turn_, move_ = (0, 28, 0), (-9.5, 2.55, -1.5)
emit("lemon.obj", Mesh().add(verts, tris, turn=turn_, move=move_),
     patterned((.870, .738, .280), (.850, .692, .265), 3.5, "noise", 61, 1, "tex octaves 5"))
# (its colour is measured: ripe Eureka lemons in January, HunterLab for illuminant C, L 70, a .3, b 37.5, read off fig. 5 of Porras et al. 2015,
# J. Appl. Bot. Food Qual. 88, "Color in Verna lemon". Their mean in this file's sRGB: .860 .715 .271, a yellow of hue 90; the two colours
# here are the edges of the spread between fruits, about 2 in L, 1 in b and -1.8 to +1.7 in a, as patches on one. It was hue 80, chosen by eye: toward orange)
# what is left of its stalk, a dry button in a small hollow at the left end
button = [(0, 0), (.20, 0), (.23, .03), (.21, .07), (.12, .085), (.10, .13), (0, .14)]
verts, tris, _ = revolve(spline(button, 4), 32)
end = min(peel(u / 8, .004)[0] for u in range(8))
emit("lemonstalk.obj", Mesh().add([(end + .015 - y, x, z) for x, y, z in verts], tris, turn=turn_, move=move_),
     patterned((.33, .30, .13), (.20, .15, .07), 9, "noise", 8, 0, "tex octaves 4"))
leaves = Mesh()
for k, (at, turn) in enumerate((((-13.5, 1.0), (4, 40, 3)), ((-12.0, -4.0), (-3, 140, -5)))):
    def leaf(u, v):
        half = math.sin(math.pi * u) ** .8 * (1 - .3 * u) * 1.6
        side = (v - .5) * 2
        # a groove along the middle, and side veins that run forward from it to the edge; the edge waves a little
        off = abs(side) * half
        vein = abs((u * 6.5 - .75 * off) % .62 - .31)
        low_ = .05 * math.exp(-(off / .05) ** 2) + .022 * math.exp(-(vein / .035) ** 2) * smooth(1.0, .7, abs(side))
        wave = .06 * side * side * math.sin(u * 23 + side)
        return (u * 6.5, side * side * half * .25 + .18 * math.sin(u * 3) - low_ + wave, side * half)
    verts, tris, _ = sheet(leaf, 320, 90, flip=True)
    verts = [rotate(p, *turn) for p in verts]
    lowest = min(p[1] for p in verts)           # each lies on the sill; one used to sink into it
    leaves.add(verts, tris, move=(at[0], .02 - lowest, at[1]))
emit("lemonleaf.obj", leaves, patterned(reflects(.06, .17, .03), reflects(.085, .20, .035), 1.2, "noise", 61, 1, "tex octaves 5"))

# ---- the light: the sky map and its own sun, through the window and nowhere else
MAP_AZ, SUN_AZ = 34.25, -69.44                  # the sun in the map itself; and here, degrees from +x toward the eye (+z)

coi = (-1.6, 4.8, 3.0)
eye = (-4.4, 36.6, 36.0)
scene("water.ray", head("water", "A glass of water on the sill of an open window: the sun drawn into bright lines in its shadow."),
      ["integrator path", "max_bounces -1", "clamp_indirect 0", "tonemap agx",
       "exposure %s" % os.environ.get("EXPOSURE", "-0.35"), "texture_filter off", "environment " + SKY,
       "environment_rotate %.2f" % (MAP_AZ - SUN_AZ)],
      # a 50 mm lens at f/16 (radius 1.6 mm): the sill and the glass stay sharp, the bush outside softens by some 10 pixels
      body, view(eye, coi, 33.0, 1.5, (0, 1, 0), .16, math.dist(eye, (-2.0, 3.0, 1.0)), "lens_model thin"))

# Where things land (fractions from the top left, worked out from eye, coi and width above):
#   glass        rim from .09 to .28 down, its foot at (.55, .65), as before
#   bright line  from the foot at (.51, .65) by (.50, .69) to about (.47, .78)
#   shadow       to the lower left, its end at (.43, .99): just inside the picture; the longer old one ran out of it
#   jambs        their feet at (.10, .33) and (.88, .26), as before; the open casement goes up from about (.07, .19), mostly
#                behind the left jamb
