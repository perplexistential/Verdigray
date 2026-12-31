#!/usr/bin/env python3
"""Writes the subsurface set, one idea per picture, all shapes built here (no downloaded models).
    python3 make_sss.py NAME [xres] [n]
NAME: lithophane jade citrus candle leaf soap grapes plate_drawing (the grapes, drawn in ink, same view)"""
import functools, math, os, random, sys
import rayfile
from rayfile import *
from solids import *

NAME = sys.argv[1]
XRES = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N = int(sys.argv[3]) if len(sys.argv) > 3 else 0


def save(name, body, eye, coi, focal, aspect, what, exposure=0.0, bounces=-1, background=(0, 0, 0), background2=None,
         aperture=0.0, extra=(), n=32, notes=(), focus=None):
    settings = ["integrator path", "max_bounces %d" % bounces, "clamp_indirect 0", "tonemap agx",
                "exposure %g" % exposure, "texture_filter off"] + list(extra)
    top = [what, "Written by make_sss.py %s (which also writes its meshes); edit that, not this." % name,
           "Render (from scenes/showcase/):  ../../mray --no-denoise --sampling fixed < %s.ray | magick - -flip out.png" % name] + list(notes)
    lens = ["aperture %g" % aperture, "focus_distance %.4g" % (focus or math.dist(eye, coi)), "lens_model thin"] if aperture else []
    scene(name + ".ray", top, settings, body, view(eye, coi, focal, XRES or 1600, N or n, aspect=aspect, extra=lens),
          background=background, background2=background2)


def lamp(position, radius, color, falloff=None):
    """An off-picture source (a window, a low sun): sampled directly and never seen itself."""
    return ("    begin_light\n      position %s\n      radius %g\n      geometry off\n      color %s\n"
            "%s    end_light\n\n" % (v(position), radius, v(color), "      falloff %g\n" % falloff if falloff else ""))


# ---- daylight. The sky map as it was photographed (strength 1), with its own sun, is the only light of jade, citrus, grapes
# and leaf: no lamp, no fill. Added up from the map (the sun: all within 3 degrees of its middle):
#   the sun             4.52 on a face toward it, 47.9 degrees up, as wide as the real one
#   level open ground   4.79, of it 3.35 from the sun. For a sun this high that is about 85000 lux (IES clear-sky formula),
#                       so 1 unit of radiance is about 18000 cd/m^2
#   the sky             up to 45 degrees high: .3 to .4 at 90 degrees from the sun, .1 to .3 opposite it, .7 to .8 under it
SKY = "../../models/hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr"      # make fetch-hdri (CC0, Poly Haven)
MAP_AZ, SUN_UP = 34.19, 47.9                             # where the sun stands in the map: degrees from +x toward +z; its height
SUN_CARD = 4.52 / math.pi                                # what a white card facing the sun sends back


DAYLIGHT = ["Light: the sky map with its own sun, through two open windows outside the picture, and nothing else (make_sss.py:",
            "sources). 1 unit of radiance is about 18000 cd/m^2. No lamps, no limit on bounces."]


def sky(azimuth):
    """The settings that light a scene by the map, its sun standing at `azimuth` (degrees from +x toward +z)."""
    return ["environment " + SKY, "environment_rotate %.2f" % (MAP_AZ - azimuth)]


def stops(before, more=0.0):
    """The exposure that shows a white card in the new sun as bright as the old picture showed one before its main lamp
    (`before`: that lamp's `color`, which was what a white card sent back, times 2 ^ the old exposure)."""
    return round(math.log2(before / SUN_CARD) + more + float(os.environ.get("EXPOSURE", "0")), 3)


def pierced(at, u0, u1, v0, v1, hole, deep, facing, mat):
    """A wall at(u, v, w), w = 0 its face in the room, with a window opening `hole` (u0, u1, v0, v1) through it, `deep` thick."""
    a, b, c, d = hole
    rect = lambda p, q, r, s: [at(p, r, 0), at(q, r, 0), at(q, s, 0), at(p, s, 0)]
    out = poly([(r, facing) for r in (rect(u0, a, v0, v1), rect(b, u1, v0, v1), rect(a, b, v0, c), rect(a, b, d, v1))], mat)
    mid = at((a + b) / 2, (c + d) / 2, deep / 2)
    faces = []
    for (p, r), (q, s) in (((a, c), (b, c)), ((a, d), (b, d)), ((a, c), (a, d)), ((b, c), (b, d))):
        pts = [at(p, r, 0), at(q, s, 0), at(q, s, deep), at(p, r, deep)]
        faces.append((pts, [mid[k] - sum(x[k] for x in pts) / 4 for k in range(3)]))
    return out + poly(faces, mat)


def curtain(name, at, hole, cm):
    """A thin white curtain drawn across a window opening: one sheet in soft upright folds, 5 cm deep in the opening, closed from
    side to side and down to the sill, so that no sun comes past it. The cloth is the renderer's (src/cloth.h), measured on a
    white closed plain weave: it sends back 56 % of the light and lets 43 % through, scattered (Kotey, Wright, Collins 2009,
    Table 2). The folds are chosen: some 9 cm apart, 1.5 deep to either side at the hem, less at the rod."""
    a, b, c, d = hole
    nu, nv, over = 720, 24, .1 * cm                      # its edges end just inside the wall

    def point(i, j):
        u, t = a - over + (b - a + 2 * over) * i / nu, j / nv
        x = (u - a) / cm + .8 * (fbm((u - a) / cm / 14, t * 1.2, 3, 71) - .5) * (1 - t)
        turn = 2 * math.pi * (x / 9 + 1.1 * fbm(x / 24, .5, 3, 73))
        fold = (math.sin(turn) + .22 * math.sin(2 * turn + 1.3)) * (.7 + .6 * fbm(x / 13, .5, 2, 79))
        return at(u, c - over + (d - c + 2 * over) * t, (5 + 1.5 * (1 - .45 * t) * fold) * cm)

    k = lambda i, j: j * (nu + 1) + i
    write_obj(name, [point(i, j) for j in range(nv + 1) for i in range(nu + 1)], [t for j in range(nv) for i in range(nu) for t in (
        (k(i, j), k(i + 1, j), k(i + 1, j + 1)), (k(i, j), k(i + 1, j + 1), k(i, j + 1)))])
    return mesh(name, material((.99, .99, .99), extra=["cloth .43"]))


def daylit_room(cm, z, top, paint, sun, sill, drawn=None, sky=None):
    """The room round a table that stands at a window: closed on all sides but for two open windows (no panes), all outside the
    picture. The sun comes in by the one in the back wall and lights the subject from behind; the one beside the table, on
    the side away from the sun, sees only sky and is the picture's soft light. The rest is what the room sends back.
      cm     units in a centimetre        z      the back wall          top   the table's top
      paint  of the back wall             sun    degrees the sun stands to the right of straight behind (left: negative)
      sill   how high over the table's top the back window begins, cm
      drawn  name for the mesh of a thin white curtain. With it the room is another: the back wall is closed, the sun comes in
             by a window 80 wide in the wall beside the table, 40 from the subject and next to the back wall; it has the curtain drawn
      sky    with drawn: how far from the subject the opposite wall stands, cm; it has an open window that sees only sky, 150 wide,
             from 40 behind the subject to 110 before it, from 90 to 214 over the floor. Else that wall is closed, 330 away
    Sizes, common ones, chosen: 385 x 380 cm and 250 high, table 74 high, walls 20 thick; the back window 120 wide, its head
    204 over the floor, the side window 150 wide and 55 from the subject, from 90 to 214. Outside: open ground."""
    side = -1 if (sun > 0) == (not drawn) else 1         # where the window beside the table is
    floor, ceiling, front = top - 74 * cm, top + 176 * cm, z + 380 * cm
    near, far = side * (40 if drawn else 55) * cm, -side * (sky or 330) * cm
    x0, x1 = min(near, far), max(near, far)
    plaster = material(paint, extra=texture("noise", paint, tuple(c * .93 for c in paint), 1.6, "octaves 5"))
    pale = material((.86, .84, .79))                     # sends back 68 % (a `color` is read as sRGB)
    reach = -z * math.tan(math.radians(sun))             # where the sun's way to the subject crosses the back wall
    windows = ((lambda u, v_, w: (u, v_, z - w), (reach - 60 * cm, reach + 60 * cm, top + sill * cm, top + 130 * cm)),
               (lambda u, v_, w: (near + side * w, v_, u),
                (z + 8 * cm, z + 88 * cm, top + sill * cm, top + 130 * cm) if drawn else
                (max(z + 8 * cm, -75 * cm), max(z + 8 * cm, -75 * cm) + 150 * cm, top + 16 * cm, top + 140 * cm)))
    if drawn:
        out = quad([(x0, floor, z), (x1, floor, z), (x1, ceiling, z), (x0, ceiling, z)], (0, 0, 1), plaster)
        out += curtain(drawn, *windows[1], cm)
    else:
        out = pierced(windows[0][0], x0, x1, floor, ceiling, windows[0][1], 20 * cm, (0, 0, 1), plaster)
    out += pierced(windows[1][0], z, front, floor, ceiling, windows[1][1], 20 * cm, (-side, 0, 0), pale)
    if sky:
        out += pierced(lambda u, v_, w: (far - side * w, v_, u), z, front, floor, ceiling,
                       (-40 * cm, 110 * cm, top + 16 * cm, top + 140 * cm), 20 * cm, (side, 0, 0), pale)
    else:
        out += quad([(far, floor, z), (far, floor, front), (far, ceiling, front), (far, ceiling, z)], (side, 0, 0), pale)
    out += quad([(x0, floor, front), (x1, floor, front), (x1, ceiling, front), (x0, ceiling, front)], (0, 0, -1), pale)
    out += quad([(x0, ceiling, z), (x1, ceiling, z), (x1, ceiling, front), (x0, ceiling, front)], (0, -1, 0), pale)
    out += quad([(x0, floor, z), (x1, floor, z), (x1, floor, front), (x0, floor, front)], (0, 1, 0), material((.46, .32, .19)))
    wide, low = 20000 * cm, floor - 60 * cm
    return out + quad([(-wide, low, -wide), (wide, low, -wide), (wide, low, wide), (-wide, low, wide)], (0, 1, 0),
                      material((.45, .47, .36)))         # sends back some 18 %: grass and paving, a common value


def table_top(cm, z, top, sun, wood):
    """A real table's top, 160 x 90 cm and 3 thick, pushed against the back wall."""
    side = -1 if sun > 0 else 1
    a, b = side * 50 * cm, -side * 110 * cm
    return box((min(a, b), top - 3 * cm, z), (max(a, b), top, z + 90 * cm), wood)


def texture(kind, a, b, scale, *more, stops=()):
    """A procedural texture block; stops are (t, colour) pairs, one `ramp` line each."""
    return ["begin_texture " + kind, "  scale %g" % scale, "  color_a " + v(a), "  color_b " + v(b)] \
        + ["  " + m for m in more] + ["  ramp %g %s" % (t, v(c)) for t, c in stops] + ["end_texture"]


def table(y=0.0, a=(.20, .10, .045), b=(.09, .042, .018), gloss=.12):
    wood = material(a, phong=60, specular=gloss, extra=texture("wood", a, b, 1.2, "rings 5", "axis x", "turbulence 1.1"))
    return quad([(-40, y, -40), (40, y, -40), (40, y, 40), (-40, y, 40)], (0, 1, 0), wood)


def wall(z, color):
    plaster = material(color, extra=texture("noise", color, tuple(c * .82 for c in color), 1.6, "octaves 5"))
    return quad([(-30, -2, z), (30, -2, z), (30, 30, z), (-30, 30, z)], (0, 0, 1), plaster)


def path_profile(points, t):
    """The point at fraction t of the way along a polyline."""
    steps = [math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)]
    want = t * sum(steps)
    for i, d in enumerate(steps):
        if want <= d or i == len(steps) - 1:
            f = min(1.0, want / d if d else 0)
            return tuple(a + (b - a) * f for a, b in zip(points[i], points[i + 1]))
        want -= d


def ball(name, nu=64, nv=48):
    turned(name, lambda a, t: (math.sin(math.pi * t) if 0 < t < 1 else 0, -math.cos(math.pi * t)), nu, nv)


# ---------------------------------------------------------------------------------------------- lithophane

def lithophane():
    """A porcelain panel lit from behind: thin porcelain glows, thick stays dark, and the thickness draws
    mountains under a moon.

    The light:
      the light pad   behind the porcelain, 14.5 x 9.5 cm, with a closed back. 5000 lux on its face, as the Daylight Company
                      gives for its Wafer A4 pad; a matt face sends that out as 5000 / pi = 1590 cd/m^2. The maker's figure,
                      not measured here, and some makers measure before the diffuser. Its colour is chosen, not that pad's
                      (6000 K): a black body's at 4000 K, neutral white, close to the old picture's
      the room        by day: sky through one open window, 120 x 130 cm, 3.2 m away to the front and left, where the old blue
                      lamp was; the sun is behind the house. On the porcelain's face .02 from the sky and about .02 from
                      the walls, .04 units or 700 lux (by hand): a white card sends back .012, 14 % of the pad; it was 11 %
      the wall behind is painted dark, so that it stays nearly black, as the emptiness did that was there
    The exposure shows the pad as bright as before (1.87 at exposure 0)."""
    CM, NITS = 1 / 5, 18000.0
    PAD = 5000 / math.pi / NITS                          # its radiance in the map's units
    warm, y4000 = rayfile._light(lambda l: rayfile._planck(l, 4000.0))
    W, H = 3.0, 2.0                                      # units of 5 cm
    THIN, THICK = 0.012, 0.20

    # the ridges: middle height, how rough, how thick, how fine, seed
    RIDGES = ((.92, .62, .36, 1.15, 11), (.70, .50, .52, 1.6, 23), (.47, .34, .72, 2.3, 37), (.22, .22, 1.0, 3.4, 51))
    EDGE = .006                                          # half the width of a ridge's edge, measured across its slope

    @functools.lru_cache(maxsize=None)
    def lines(x):
        """Each ridge's height at x and half its edge's height there. The edge is as wide on a steep slope as on a flat one, so
        that some four cells of the mesh lie across it: with less it breaks into small stairs."""
        def height(base, rough, freq, seed, x):
            return base + rough * (fbm(x * freq, seed, 5, seed) - 0.5) * 2
        out = []
        for base, rough, depth, freq, seed in RIDGES:
            slope = (height(base, rough, freq, seed, x + .01) - height(base, rough, freq, seed, x - .01)) / .02
            out.append((height(base, rough, freq, seed, x), EDGE * math.sqrt(1 + slope * slope), depth))
        return out

    def thickness(u, v_):
        x, y = u * W, v_ * H
        t = 0.30 - 0.16 * smooth(0.45, 1.0, v_)          # the sky, clearer toward the top
        halo = math.hypot(x - 2.12, y - 1.47)
        t -= 0.10 * math.exp(-(halo / 0.34) ** 2)
        t += 0.10 * smooth(.55, .8, fbm(x * 1.4, y * 6.0, 4, 3)) * smooth(.5, .62, v_) * smooth(.2, .0, v_ - .78)
        t = t + (0.02 - t) * smooth(0.165, 0.150, halo)  # the moon
        for ridge, edge, depth in lines(x):
            if y < ridge + edge:
                mist = smooth(0.0, 0.34, ridge - y)      # each ridge pales toward its foot
                t += (depth * (1 - 0.45 * mist) - t) * smooth(ridge + edge, ridge - edge, y)
        return THIN + (THICK - THIN) * min(1.0, max(0.0, t))

    plate("lithophane.obj", lambda u, v_: ((u - .5) * W, v_ * H, thickness(u, v_)),
          lambda u, v_: ((u - .5) * W, v_ * H, 0.0), 1080, 720)
    body = mesh("lithophane.obj", material((.93, .89, .82), phong=60, specular=.15,
                                           extra=["subsurface 1 .82 .62  .022  1.0"]))
    wood = material((.16, .07, .03), phong=60, specular=.2)
    for lo, hi in (((-1.58, -.001, -.11), (-1.44, 2.08, .24)), ((1.44, -.001, -.11), (1.58, 2.08, .24)),
                   ((-1.44, -.001, -.11), (1.44, .09, .24)), ((-1.44, 1.91, -.11), (1.44, 2.08, .24))):
        body += box(lo, hi, wood)
    body += quad([(-1.45, .05, -.08), (1.45, .05, -.08), (1.45, 1.95, -.08), (-1.45, 1.95, -.08)], (0, 0, 1),
                 material((0, 0, 0), extra=["emission " + v([PAD * c / y4000 for c in warm])]))
    body += box((-1.44, .09, -.11), (1.44, 1.91, -.09), material((.08, .08, .08)))     # the pad's closed back
    # the table, against the wall, and the room
    BACK, FRONT, LEFT, RIGHT, TOP = -45 * CM, 350 * CM, -200 * CM, 180 * CM, -.001
    FLOOR, CEILING = TOP - 74 * CM, TOP + 176 * CM
    body += box((-80 * CM, TOP - 3 * CM, BACK), (80 * CM, TOP, BACK + 90 * CM), material(
        (.20, .10, .045), phong=60, specular=.2,
        extra=texture("wood", (.20, .10, .045), (.09, .042, .018), 1.2, "rings 5", "axis x", "turbulence 1.1")))
    pale, dark = material((.86, .84, .79)), material((.16, .17, .19))
    body += pierced(lambda u, v_, w: (LEFT - w, v_, u), BACK, FRONT, FLOOR, CEILING,
                    (190 * CM, 310 * CM, TOP + 16 * CM, TOP + 146 * CM), 20 * CM, (1, 0, 0), pale)
    for pts, facing, paint in (
            ([(LEFT, FLOOR, BACK), (RIGHT, FLOOR, BACK), (RIGHT, CEILING, BACK), (LEFT, CEILING, BACK)], (0, 0, 1), dark),
            ([(LEFT, FLOOR, FRONT), (RIGHT, FLOOR, FRONT), (RIGHT, CEILING, FRONT), (LEFT, CEILING, FRONT)], (0, 0, -1), pale),
            ([(RIGHT, FLOOR, BACK), (RIGHT, FLOOR, FRONT), (RIGHT, CEILING, FRONT), (RIGHT, CEILING, BACK)], (-1, 0, 0), pale),
            ([(LEFT, CEILING, BACK), (RIGHT, CEILING, BACK), (RIGHT, CEILING, FRONT), (LEFT, CEILING, FRONT)], (0, -1, 0), pale),
            ([(LEFT, FLOOR, BACK), (RIGHT, FLOOR, BACK), (RIGHT, FLOOR, FRONT), (LEFT, FLOOR, FRONT)], (0, 1, 0), material((.46, .32, .19)))):
        body += quad(pts, facing, paint)
    wide, low = 20000 * CM, FLOOR - 60 * CM
    body += quad([(-wide, low, -wide), (wide, low, -wide), (wide, low, wide), (-wide, low, wide)], (0, 1, 0), material((.45, .47, .36)))
    save("lithophane", body, (2.3, 1.75, 6.6), (0, .95, 0), 1.95, 1.5,
         "A porcelain lithophane lit from behind: the picture is only the porcelain's thickness.",
         exposure=round(math.log2(1.873 / PAD) + float(os.environ.get("EXPOSURE", "0")), 3), bounces=-1, extra=sky(0),
         notes=["Light: a light pad of 1590 cd/m^2 behind it (5000 lux, its maker's figure) and, by day, sky through one open window",
                "outside the picture (make_sss.py: sources). 1 unit of radiance is about 18000 cd/m^2. No lamps, no limit on bounces."])


# ---------------------------------------------------------------------------------------------------- jade

def jade():
    """A thin hand-carved jade bowl with a window behind it: the light is strong where the wall is thin.

    The light: the map's sun through the window behind, 35 degrees to the left, and sky through a window on the right
    (daylit_room). No lamps. It replaces four that were never seen: two behind (`color` 1.36 and, at the bowl, about 1.0), one
    above (1.08), one in front (.32). The first three gave a white card some 3.4 together, but each from its own way: so 2.2
    (chosen) times the .68 of the old exposure is what the sun is made to show. The wall behind now has the window in it and
    gets only the light of the room; it is painted paler for that."""
    CM, WALL, SUN = 1 / 8, -3.6, -35                     # 1 unit is 8 cm: the bowl is 15 across
    def outer(a, y):
        s = max(0.0, (y - .07) / .55)
        r = .30 + .62 * s ** .55 + .05 * smooth(.85, 1.0, s)
        return r * (1 + .022 * math.sin(2 * a + .7) + .03 * (fbm(a * 1.1, y * 3, 3, 4) - .5))

    def petals(a, y):
        """1 inside one of seven carved lotus petals, pointed at the top, none quite alike."""
        k = a / (2 * math.pi) * 7
        i, f = math.floor(k) % 7, abs(k - math.floor(k) - .5) * 2
        top = .47 + .06 * value_noise(i * 3.3 + .5, .5, 6)
        edge = top - (top - .12) * f ** 2.4
        return smooth(edge + .012, edge - .012, y) * smooth(1.0, .9, f)

    def groove(a, y):
        """The engraved line round each petal."""
        p = petals(a, y)
        return 4 * p * (1 - p)

    def wall_thickness(a, y):
        t = .085 - .068 * smooth(.08, .55, y)                  # thick at the foot, thin at the lip
        t += .034 * petals(a, y)
        t *= 1 + .45 * math.cos(a - 2.2)                       # one side cut thinner than the other
        return max(.024, t + .018 * (fbm(a * 3, y * 9, 3, 9) - .5))

    @functools.lru_cache(maxsize=None)
    def section(a):
        ys = [.07 + .55 * i / 26 for i in range(27)]
        out = [(outer(a, y) + .030 * petals(a, y) - .022 * groove(a, y), y) for y in ys]
        inn = [(outer(a, y) - wall_thickness(a, y), y) for y in reversed(ys[1:])]
        lip = .012 * math.sin(3 * a) + .02 * (fbm(a * 2, 1.5, 3, 2) - .5)
        pts = [(0, .045), (.24, .045), (.265, 0), (.31, 0), (.32, .05)] + out \
            + [(outer(a, .62) - .006, .632)] + inn + [(.24, .10), (.10, .095), (0, .095)]
        return pts, lip

    # a ring of corners on the lip's outer edge, its top and its inner edge, all the way round: spaced evenly from the foot,
    # the rings missed the edge by another bit in every column, and the rim was ragged
    COLS, RINGS, CUTS = 420, 260, (0, 31, 32, 33, 58)      # CUTS: places in section()'s line, from foot over lip to the bottom inside
    long = [sum(sum(math.dist(p[k], p[k + 1]) for k in range(c, d)) for p in (section(i / COLS * 2 * math.pi)[0] for i in range(COLS)))
            for c, d in zip(CUTS, CUTS[1:])]
    lip_rings = [max(1, round(RINGS * x / sum(long))) for x in long[1:3]]
    first = round(RINGS * long[0] / sum(long))
    ring = (0, first, first + lip_rings[0], first + sum(lip_rings), RINGS)

    def profile(a, t):
        pts, lip = section(a)
        at = round(t * RINGS)
        k = next(k for k in range(4) if at <= ring[k + 1])
        r, y = path_profile(pts[CUTS[k]:CUTS[k + 1] + 1], (at - ring[k]) / (ring[k + 1] - ring[k]))
        return r, y + lip * smooth(.45, .62, y)

    turned("jade.obj", profile, COLS, RINGS)
    stone = material((.30, .62, .36), phong=140, specular=.09, extra=texture(
        "marble", (.12, .40, .20), (.22, .48, .26), 1.9, "turbulence 4", "seed 11", "axis y",
        stops=((0, (.015, .15, .07)), (.4, (.04, .25, .12)), (.75, (.08, .34, .16)), (1, (.17, .43, .23))))
        + ["subsurface .25 1 .38  .055  1.0"])
    body = mesh("jade.obj", stone, translate=(0, .15, 0))

    def stand(a, t):
        """A waisted rosewood stand on four low feet, its top dished to take the bowl's foot ring."""
        r, y = path_profile([(0, .03), (.44, .02), (.50, .0), (.55, .03), (.53, .07), (.42, .095), (.42, .115),
                             (.47, .145), (.43, .17), (.36, .165), (.30, .15), (0, .15)], t)
        lift = .045 * smooth(.2, .75, math.cos(2 * a + .5) ** 2) * smooth(.06, .0, y) * smooth(.2, .45, r)
        return r, y + lift

    turned("stand.obj", stand, 200, 120)
    # Brazilian rosewood, heartwood, measured on untreated veneer: 7 % of blue light, 11.5 of green, 24.5 of red (Acta Facultatis
    # Xylologiae Zvolen 59(1), 2017, graph 1, read off by eye; surface shine included). Under daylight that is .519 .364 .278, 13 %. It
    # was .36 .125 .05, 3 %: no rosewood is as dark, and the stand could not be seen
    body += mesh("stand.obj", material((.519, .364, .278), phong=250, specular=.4))
    polish = material((.21, .115, .055), phong=400, specular=.12,
                      extra=["reflectivity .09 .085 .08", "gloss .16"]
                      + texture("wood", (.24, .13, .062), (.12, .060, .028), 1.3, "rings 5", "axis x", "turbulence 1.2"))
    body += table_top(CM, WALL, 0, SUN, polish)
    body += daylit_room(CM, WALL, 0, (.80, .78, .74), SUN, 12)
    save("jade", body, (.7, 1.55, 4.3), (0, .42, 0), 1.85, 1.35,
         "A carved jade bowl on its stand against the light.", exposure=stops(2.2 * 2 ** -.55), bounces=-1, extra=sky(-90 + SUN), aperture=.05,
         notes=DAYLIGHT)


# -------------------------------------------------------------------------------------------------- citrus

def citrus():
    """A slice of orange leaning on a board, lit through from behind; a whole orange keeps it company.

    The light: the map's sun through the window behind, 29 degrees to the right, where the old lamp stood, and sky through a
    window on the left (daylit_room). No lamps. The old main lamp gave a white card 5.7, the sun gives 1.44: that is the
    exposure. It came in 20 degrees up, the map's sun stands at 48, so the shadows are shorter now. The old front lamp gave
    8 % of the main one, the side window gives about 8 (150 x 124 cm of sky at .3, 55 cm away: 1.1 steradian, .35 on a face
    toward it). The wall behind has the window in it and gets only the room's light; it is painted paler for that."""
    CM, WALL, SUN = 1 / 3.5, -4.8, 29
    R = 1.2                                              # units of 3.5 cm
    K, HALF = 10, 0.075
    TILT, TURN = -17.0, -24.0
    rng = random.Random(5)

    def rounded(*edges):
        t = 1.0
        for e, w in edges:
            t *= math.sqrt(max(0.0, 1 - (1 - min(1.0, max(0.0, e) / w)) ** 2))
        return t

    def wheel(name, a0, a1, r0, r1, half, nu, nv, wrap=False, radius=None):
        def face(sign):
            def f(u, v_):
                a = a0 + (a1 - a0) * u
                lo, hi = (r0, r1) if radius is None else radius(u, a)
                r = lo + (hi - lo) * v_
                return (r * math.cos(a), r * math.sin(a), sign * half(a, r, u, v_))
            return f
        plate(name, face(1), face(-1), nu, nv, wrap=wrap)

    lift = R * math.cos(math.radians(TILT)) + .02

    def placed(name, mat):
        return mesh(name, mat, rotate=(TILT, TURN, 0), translate=(0, lift, 0))

    wet = dict(phong=500, specular=.9)
    pith = material((.96, .86, .60), extra=["subsurface 1 .85 .6  .050  1.0"], **wet)
    peel = material((.95, .36, .01), phong=110, specular=.45, extra=["subsurface 1 .5 .15  .020  1.0"])
    body = ""
    turns = [rng.uniform(-.09, .09) for _ in range(K)]
    bounds = [k / K * 2 * math.pi + .21 + turns[k] for k in range(K)]
    bounds.append(bounds[0] + 2 * math.pi)
    for k in range(K):
        a0, a1 = bounds[k], bounds[k + 1]
        grain, swell, long_ = rng.uniform(17, 38), rng.uniform(.3, .65), rng.uniform(.06, .3)
        rim, gap = R - .16 + rng.uniform(-.035, .025), rng.uniform(.009, .022)
        colour = (.98, rng.uniform(.24, .38), .012)

        def span(u, a, rim=rim):
            c = max(0.0, abs(u - .5) * 2 - .5) / .5
            return .15 + .06 * abs(u - .5), rim - .09 * c ** 2.5

        def thick(a, r, u, v_, a0=a0, a1=a1, k=k, grain=grain, swell=swell, long_=long_):
            x, y = (a - (a0 + a1) / 2) * r * grain, r * grain * .33
            sac = value_noise(x + .9 * value_noise(x, y, 5), y + .7 * value_noise(x * .6, y * .6, 9) + x * long_, k)
            t = HALF * (1 - swell + swell * 1.6 * smooth(.0, .65, abs(sac - .5) * 2))
            return .004 + t * rounded((u * (a1 - a0) * r, .045), ((1 - u) * (a1 - a0) * r, .045),
                                      (v_ * .75, .05), ((1 - v_) * .75, .05))

        name = "orange_seg%d.obj" % k
        wheel(name, a0 + .006, a1 - .006, 0, 0, thick, 130, 150, radius=span)
        body += placed(name, material(colour, extra=["subsurface 1 .55 .2  .040  1.0"], **wet))
        name = "orange_wall%d.obj" % k
        wheel(name, a0 - gap, a0 + gap, .16, R - .12,
              lambda a, r, u, v_, k=k: .004 + HALF * (.55 + .5 * value_noise(r * 7, k * 3.1, 8))
              * rounded((u, .3), (1 - u, .3)), 8, 70)
        body += placed(name, pith)
    wheel("orange_core.obj", 0, 2 * math.pi, .02, .17,
          lambda a, r, u, v_: HALF * (.5 + .5 * fbm(a * 3, r * 20, 3, 2)) * rounded((1 - v_, .2)) + .004,
          120, 10, wrap=True)
    wheel("orange_pith.obj", 0, 2 * math.pi, R - .19, R - .065,
          lambda a, r, u, v_: .004 + HALF * rounded((v_, .15), (1 - v_, .15)), 400, 14, wrap=True)
    wheel("orange_peel.obj", 0, 2 * math.pi, 0, 0,
          lambda a, r, u, v_: .004 + HALF * 1.35 * rounded((v_, .25), (1 - v_, .35))
          * (.9 + .2 * value_noise(a * 60, r * 60, 4)),
          600, 16, wrap=True, radius=lambda u, a: (R - .072, R + .012 * (value_noise(u * 160, .5, 8) - .5)))
    body += placed("orange_core.obj", pith) + placed("orange_pith.obj", pith) + placed("orange_peel.obj", peel)
    # the whole orange: the outside colours of the fruit bowl's (scenes/wiki/make_fruit.py: CIELAB hue 65, by eye). It has no clear coat, so
    # what is written is what is seen. It was .93 .34 .008 and .80 .24 .004, hue 50 and 47: a red
    body += sphere((-1.85, 1.08, -1.25), 1.08, material((.89, .46, .04), phong=60, specular=.3, extra=texture(
        "noise", (.92, .525, .055), (.85, .39, .025), 16, "octaves 3", "bump 0.5")))
    board = material((.55, .36, .18), phong=80, specular=.15, extra=texture(
        "wood", (.58, .38, .19), (.40, .24, .11), 1.4, "rings 4", "axis x", "turbulence 1.3"))
    body += box((-3.4, -.22, -2.6), (2.7, 0, 1.6), board) 
    wood = material((.20, .10, .045), phong=60, specular=.15,
                    extra=texture("wood", (.20, .10, .045), (.09, .042, .018), 1.2, "rings 5", "axis x", "turbulence 1.1"))
    body += table_top(CM, WALL, -.22, SUN, wood) + daylit_room(CM, WALL, -.22, (.62, .68, .70), SUN, 9)
    save("citrus", body, (1.9, 2.45, 4.7), (-.35, .95, -.2), 1.75, 1.35,
         "A slice of orange with the sun behind it.", exposure=stops(5.7), bounces=-1, extra=sky(-90 + SUN), aperture=.07,
         notes=DAYLIGHT)


# -------------------------------------------------------------------------------------------------- candle

def candle():
    """A lit candle on a table at nightfall: the flame's light goes down into the wax and out onto what is near.

    The light: the flame's own soot (rayfile.flame, with its sources: 42 mm above the pool, 1.5 cd), the wick's glowing tip,
    and the window. No lamps. The height was measured on a taper 21 mm across, the light on other candles; for a candle as
    thick as this one, 6.6 cm, no measured value was found.
      window    1.0 x 1.2 m, 2.6 m away to the front and left. The sky in it: 3.4 lux on level ground, the end of civil
                twilight (second-hand: Wikipedia, "Lux"), so 3.4 / pi = 1.1 cd/m^2, x .91 for the pane. Its colour, its
                size and its place are chosen, not measured. It gives .15 lux at the candle
      the wax   its rim, 3.1 cm from the middle of the flame: 1.5 / .0308^2 = 1580 lux
      the wall  43 lux, the mean over what the picture shows of it (worked out point by point, the wax's rim in the way).
                The table close to the candle lies in the candle's own shadow
      exposure  halfway, in stops, between the rim and the wall: (1580 x 43)^.5 = 260 lux; a grey card in that light
                comes out mid grey. Chosen, as a camera's always is
    The rest of the room is not built, so it sends nothing back; the candle's light off its walls would be some .3 lux."""
    NITS = 20.0                                          # 1 unit of radiance is 20 cd/m^2
    H = 1.05                                             # units of 6 cm
    LOW = 2.6                                            # the side where the lip has melted away

    def lip_height(a):
        d = ((a - LOW + math.pi) % (2 * math.pi)) - math.pi
        return H + .09 * (fbm(a * 1.3 + 2, .5, 3, 12) - .5) * 2 + .04 * math.sin(a * 2 + 1) \
            - .20 * math.exp(-(d / .42) ** 2)

    def wax(a, t):
        lip = lip_height(a)
        floor = H - .21
        pts = [(0, 0), (.50, 0), (.55, .04), (.55, H * .45), (.545, lip - .08), (.535, lip), (.50, lip + .03),
               (.455, lip), (.42, max(floor + .02, lip - .14)), (.30, floor), (.05, floor - .015), (0, floor - .015)]
        r, y = path_profile(pts, t)
        d = ((a - LOW + .12 + math.pi) % (2 * math.pi)) - math.pi
        if r > .5:                                       # two runs of wax down the low side
            for off, start, wide in ((0, .30, .09), (.62, .55, .06)):
                e = ((d - off + math.pi) % (2 * math.pi)) - math.pi
                r += .06 * math.exp(-(e / wide) ** 2) * smooth(start, start + .2, y) * smooth(lip + .02, lip - .1, y)
            r += .007 * (fbm(a * 9, y * 7, 4, 3) - .5)
        return r, y

    turned("candle.obj", wax, 280, 240)
    turned("pool.obj", lambda a, t: (math.sin(math.pi * t) ** .25 * .385 if 0 < t < 1 else 0,
                                     H - .185 - .012 * math.cos(math.pi * t)), 160, 40)
    body = mesh("candle.obj", material((.96, .78, .48), phong=80, specular=.25,
                                       extra=["subsurface 1 .62 .34  .17  1.0"]))
    body += mesh("pool.obj", material((.93, .72, .40), phong=600, specular=.45,
                                      extra=["subsurface 1 .6 .3  .08  1.0"]))
    wick = material((.012, .010, .009), phong=10, specular=0)
    body += tube([(0, H - .20, 0), (.004, H - .09, 0), (.014, H - .015, .004), (.045, H + .03, .006)],
                 [.014, .013, .012, .009], wick)
    body += tube([(.045, H + .03, .006), (.052, H + .038, .007)], [.009, .007],
                 material((.012, .010, .009), phong=10, specular=0, extra=[ember(NITS)]))
    POOL = H - .173
    body += flame((.008, POOL, 0), 1 / 6, NITS)
    brass = material((.45, .30, .09), phong=40, specular=.15)
    turned("saucer.obj", lambda a, t: path_profile([(0, .0), (.62, .0), (.86, .07), (.93, .13), (.89, .145),
                                                    (.80, .095), (.60, .045), (0, .045)], t), 160, 100)
    body += mesh("saucer.obj", brass)
    for y0, y1, cx, cz, w, d, cover in ((0, .24, -1.70, -.15, .62, .46, (.16, .022, .016)),
                                        (.24, .42, -1.66, -.19, .55, .40, (.022, .060, .048))):
        board = material(cover, phong=60, specular=.2)
        body += box((cx - w, y0, cz - d), (cx + w, y0 + .035, cz + d), board)
        body += box((cx - w, y1 - .035, cz - d), (cx + w, y1, cz + d), board)
        body += box((cx - w, y0 + .035, cz - d), (cx - w + .05, y1 - .035, cz + d), board)
        body += box((cx - w + .05, y0 + .035, cz - d + .03), (cx + w - .04, y1 - .035, cz + d - .03),
                    material((.62, .52, .34)))
    turned("cup.obj", lambda a, t: path_profile([(0, 0), (.24, 0), (.29, .03), (.33, .45), (.355, .62), (.33, .63),
                                                 (.30, .45), (.26, .07), (0, .07)], t), 120, 90)
    body += mesh("cup.obj", material((.10, .17, .22), phong=200, specular=.6), translate=(1.45, 0, -.55))
    body += table(0, (.55, .27, .11), (.24, .105, .04), .10) + wall(-2.1, (.42, .32, .22))
    sky = [3.4 / math.pi * .91 / NITS * c / .151 for c in (.11, .15, .28)]          # (.151: that colour's luminance)
    body += quad([(-36, 4, 11.7), (-36, 24, 11.7), (-36, 24, 28.3), (-36, 4, 28.3)], (1, 0, 0),
                 material((0, 0, 0), extra=["emission " + v(sky)]))
    rim = FLAME_CD / (.06 * math.dist((.008, POOL + FLAME_MIDDLE / 6), (.50, H + .03))) ** 2
    lux = math.sqrt(rim * 43)
    save("candle", body, (1.15, 2.75, 5.0), (-.28, .72, -.2), 1.85, 1.35,
         "A candle on a table at nightfall.", exposure=round(math.log2(NITS * math.pi / lux), 3), bounces=-1,
         aperture=.06, extra=["glow_along_ray on"],
         notes=["Light: the flame's own soot, 1.5 cd (inside the range measured on candles, not on this one), the wick's",
                "glowing tip, and dusk in a window. No lamps. Exposure from %.0f lux (make_sss.py: sources). 1 unit = 6 cm, 1 radiance = %g cd/m^2."
                % (lux, NITS)])


# ---------------------------------------------------------------------------------------------------- leaf

def veins(L, half_width):
    """A branching venation: segments ((x0, y0), (x1, y1), width) that get finer at each fork."""
    rng = random.Random(11)
    segs = []

    def walk(p, angle, width, length, bend, step=.06):
        pts = [p]
        count = max(1, int(length / step))
        for i in range(count):
            angle += bend + rng.uniform(-.05, .05)
            p = (p[0] + step * math.cos(angle), p[1] + step * math.sin(angle))
            if abs(p[0]) > half_width(min(1.0, max(0.0, p[1] / L))) * .95:
                break
            segs.append((pts[-1], p, width * (1 - .72 * i / count)))
            pts.append(p)
        return pts

    mid = [(0.0, 0.0)]
    for i in range(1, 41):
        mid.append((.012 * math.sin(i * .5), i / 40 * L * .97))
        segs.append((mid[-2], mid[-1], .030 * (1 - .8 * i / 40) + .004))
    for side in (-1, 1):
        y = .22 + (.07 if side > 0 else 0)
        while y < L * .88:
            p = (.012 * math.sin(y / (L * .97) * 20), y)
            angle = math.pi / 2 - side * (math.radians(56) + rng.uniform(-.1, .1))
            second = walk(p, angle, .013 * (1 - .35 * y / L), 1.25, side * .028)
            for j in range(2, len(second) - 1, 3):
                for turn in (-1, 1):
                    third = walk(second[j], angle + turn * rng.uniform(1.0, 1.5), .0048, rng.uniform(.1, .26),
                                 rng.uniform(-.1, .1), .035)
                    if len(third) > 3:
                        walk(third[2], angle + rng.uniform(-.3, .3), .0028, .1, rng.uniform(-.2, .2), .025)
            y += rng.uniform(.21, .29)
    return segs


def leaf():
    """A leaf close up with the sun behind it: the blade glows and every branch of every vein stands dark.

    The light: the sky map alone, its sun behind the leaf and 23 degrees to the left, as the old lamp stood (that was 38
    degrees up; the map's sun is 48). No lamps. The old front lamp gave 9 % of the main one; now the open sky and the ground do that.
    Behind it stood a flat blue that was no sky. A real one is brightest just under the sun, several times brighter than a
    leaf that light comes through, and the leaf would stand dark against it. So the leaf now hangs where it would be
    photographed: in the sun, 8 m before the edge of a wood 8.5 m high, whose near side and the grass before it lie in the
    wood's own shadow (8.5 m / tan 47.9 = 7.7 m long). The wood's top is 42 degrees up from the leaf, under the sun.
    Leaves and grass send back 6 % of green light, 3.5 % of red, 2.5 % of blue: estimates for a whole crown with the
    gaps in it, not measured here."""
    L = 2.9                                              # units of 3 cm

    def half_width(v_):
        w = .92 * math.sin(math.pi * min(1.0, v_ * .93 + .02)) ** .75 * (1 - .42 * v_)
        tip = min(1.0, max(0.0, 1 - v_) / .12) ** .7
        f = (v_ * 24) % 1.0
        tooth = f / .75 if f < .75 else (1 - f) / .25
        return max(.004, w * tip * (1 + .045 * (tooth - .5) * smooth(.1, .25, v_)))

    cells = {}
    for seg in veins(L, half_width):
        (x0, y0), (x1, y1), w = seg
        for i in range(math.floor((min(x0, x1) - .05) / .08), math.floor((max(x0, x1) + .05) / .08) + 1):
            for j in range(math.floor((min(y0, y1) - .05) / .08), math.floor((max(y0, y1) + .05) / .08) + 1):
                cells.setdefault((i, j), []).append(seg)

    @functools.lru_cache(maxsize=None)
    def jitter(i, j):
        return (i + .15 + .7 * value_noise(i * 1.71 + .5, j * 2.93 + .5, 31),
                j + .15 + .7 * value_noise(i * 3.17 + .5, j * 1.37 + .5, 47))

    def net(x, y, size):
        """The fine mesh of veinlets: the walls between irregular cells, 1 on a wall."""
        gx, gy = x / size, y / size
        i0, j0 = math.floor(gx), math.floor(gy)
        d = sorted(math.dist((gx, gy), jitter(i, j)) for i in range(i0 - 1, i0 + 2) for j in range(j0 - 1, j0 + 2))
        return smooth(.14, .0, d[1] - d[0])

    made = {}

    def thickness(x, y):
        key = (x, y)
        if key not in made:
            t = .015 + .016 * net(x, y, .085) + .007 * net(x, y, .033) + .004 * (fbm(x * 5, y * 5, 4, 8) - .5)
            for (x0, y0), (x1, y1), w in cells.get((math.floor(x / .08), math.floor(y / .08)), ()):
                dx, dy = x1 - x0, y1 - y0
                f = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)))
                d = math.hypot(x - x0 - f * dx, y - y0 - f * dy)
                if d < w * 1.3:
                    t = max(t, .015 + w * 5.5 * math.sqrt(max(0.0, 1 - (d / (w * 1.3)) ** 2)))
            made[key] = t
        return made[key]

    def point(u, v_, side):
        x, y = (u * 2 - 1) * half_width(v_), v_ * L
        edge = abs(u * 2 - 1)
        z = .26 * edge ** 2 * math.sin(math.pi * v_) + .035 * math.sin(v_ * 17 + u * 3) * edge ** 3     # cupped, wavy
        z += .022 * (fbm(x * 3, y * 3, 3, 5) - .5)
        t = thickness(x, y)
        curl = .75 * smooth(.62, 1.0, v_) ** 1.4                                                            # the tip curls over
        if v_ > .55:
            pivot = .55 * L
            h, c, s = y - pivot, math.cos(curl), math.sin(curl)
            y, z = pivot + h * c - z * s, h * s + z * c
        return (x + .10 * math.sin(v_ * 3.0) - .1, y + .12, z + side * t / 2)

    plate("leaf.obj", lambda u, v_: point(u, v_, 1), lambda u, v_: point(u, v_, -1), 400, 640)
    # mesh blocks are not instanced, so the out-of-focus leaves behind use a coarse copy
    plate("leaf_far.obj", lambda u, v_: point(u, v_, 1), lambda u, v_: point(u, v_, -1), 40, 64)
    blade = material((.20, .52, .03), phong=70, specular=.08, extra=["subsurface .55 1 .14  .018  1.0"])
    body = mesh("leaf.obj", blade)
    stem = material((.22, .24, .035), phong=60, specular=.3, extra=["subsurface .8 1 .4  .03  1.0"])
    body += tube([(.06, -.75, -.14), (-.02, -.45, -.06), (-.08, -.15, -.01), (-.098, .14, 0), (-.075, .45, 0)],
                 [.043, .036, .032, .028, .012], stem)
    # behind: the twig it grows from, and other leaves of the tree, far out of focus
    bark = material((.24, .15, .07))
    body += tube([(-3.0, -1.6, -1.6), (-1.1, -1.0, -.8), (.06, -.75, -.14), (1.5, -.8, -.6)],
                 [.08, .065, .048, .03], bark)
    rng = random.Random(4)
    eye, coi, focal, aspect = (2.1, 1.6, 3.5), (-.05, 1.13, .1), 1.26, .82
    ahead = unit([c - e for c, e in zip(coi, eye)])
    right = unit(cross(ahead, (0, 1, 0)))
    above = cross(right, ahead)
    wide = .5 / focal
    for k in range(26):
        # placed by where it falls in the picture: (sx, sy) in half-widths and half-heights from the middle
        sx = (-1 if k % 2 else 1) * rng.uniform(.95, 1.45) if k % 3 else rng.uniform(-1.3, 1.3)
        sy = rng.uniform(-.7, 1.2) if k % 3 else rng.uniform(1.3, 1.5)
        d = rng.uniform(10, 15)
        at = [eye[i] + d * (ahead[i] + sx * wide * right[i] + sy * wide / aspect * above[i]) for i in range(3)]
        size = rng.uniform(.55, .9)
        body += mesh("leaf_far.obj", blade, scale=size,
                     rotate=(rng.uniform(-60, 40), rng.uniform(-60, 60), rng.uniform(-160, 160)),
                     translate=(at[0], at[1] - 1.5 * size, at[2]))
    # the wood and the grass before it; the lens turns them into soft dark green
    M = 100 / 3                                          # units in a metre
    GROUND, AWAY, TALL = -1.2 * M, 8 * M, 8.5 * M

    def edge_of_wood(u, v_):
        a = math.radians(-122.3 + 130 * (u - .5))        # round the leaf, the middle of the picture in the middle
        crown = .86 + .14 * fbm(u * 26, .5, 3, 61)       # the tops: 7.3 to 8.5 m
        r = AWAY * (1 + .10 * fbm(u * 60, v_ * 5, 4, 67) + .05 * v_ ** 3)
        return (r * math.cos(a), GROUND + TALL * crown * v_, r * math.sin(a))

    nu, nv = 520, 40
    verts = [edge_of_wood(i / nu, j / nv) for j in range(nv + 1) for i in range(nu + 1)]
    at_ = lambda i, j: j * (nu + 1) + i
    write_obj("leaf_wood.obj", verts, [t for j in range(nv) for i in range(nu) for t in (
        (at_(i, j), at_(i + 1, j), at_(i + 1, j + 1)), (at_(i, j), at_(i + 1, j + 1), at_(i, j + 1)))])
    green = (.207, .272, .172)                           # .035 .060 .025 of the light (a `color` is read as sRGB)
    crowns = material(green, extra=texture("noise", tuple(c * 1.15 for c in green), tuple(c * .8 for c in green), .05, "octaves 5"))
    body += mesh("leaf_wood.obj", crowns)
    body += quad([(-600 * M, GROUND, -600 * M), (600 * M, GROUND, -600 * M), (600 * M, GROUND, 600 * M), (-600 * M, GROUND, 600 * M)],
                 (0, 1, 0), crowns)
    save("leaf", body, eye, coi, focal, aspect,
         "A leaf with the sun behind it, before the shaded edge of a wood.", exposure=stops(2.4), bounces=-1,
         extra=sky(-90 - 23.4), aperture=.16,
         notes=["Light: the sky map with its own sun and nothing else (make_sss.py: sources). 1 unit of radiance is about",
                "18000 cd/m^2. No lamps, no limit on bounces."])


# ---------------------------------------------------------------------------------------------------- soap

def soap():
    """Three bars of glycerin soap on a stone sill by a window."""
    def bar(name, hx, hy, hz):
        def profile(a, t):
            phi = -math.pi / 2 + math.pi * t
            flat = lambda c, p: math.copysign(abs(c) ** p, c)
            ring = max(0.0, math.cos(phi)) ** .28 if 0 < t < 1 else 0.0
            r = (abs(math.cos(a) / hx) ** 4 + abs(math.sin(a) / hz) ** 4) ** -.25
            return r * ring, hy * flat(math.sin(phi), .45)
        turned(name, profile, 200, 90)

    bar("soap.obj", .95, .27, .62)
    body = ""
    for p, turn, color, radius in (((-.35, .27, .05), (0, 14, 0), (.96, .46, .05), .34),
                                   ((-.22, .81, -.02), (0, -27, 0), (.92, .14, .20), .36),
                                   ((1.00, .60, .30), (0, 38, 63), (.12, .72, .48), .36)):
        glass = material(color, phong=250, specular=.5, extra=["subsurface 1 .9 .8  %g  1.0" % radius])
        body += mesh("soap.obj", glass, rotate=turn, translate=p)
    sill = material((.34, .32, .29), extra=texture("noise", (.36, .34, .31), (.29, .275, .25), 5, "octaves 4"))
    body += box((-5.0, -.30, -1.7), (5.0, 0, 1.5), sill) + table(-2.4, gloss=0) + wall(-5.5, (.20, .22, .22))
    body += lamp((2.6, 2.9, -3.8), 1.4, (4.6, 4.3, 3.7))       # the window
    body += lamp((-4, 3.5, 3.5), 1.5, (.55, .58, .66))
    save("soap", body, (2.3, 2.7, 4.8), (.12, .42, 0), 1.72, 1.35,
         "Glycerin soap on a sill by the window.", background=(.09, .105, .13), aperture=.05)


# -------------------------------------------------------------------------------------------------- grapes

GRAPE_VIEW = dict(eye=(.7, 2.85, 4.6), coi=(.02, .34, -.12), focal=1.95, aspect=1.35)
RIPENESS = ((.50, .68, .11), (.60, .72, .11), (.70, .74, .12), (.80, .73, .14))   # one variety, small steps


def berry_mesh(name, nu=72, nv=54):
    """An oval berry, long axis y, with the UVs its painted skin needs."""
    verts, tris = turned_mesh(lambda a, t: (math.sin(math.pi * t) if 0 < t < 1 else 0, -1.22 * math.cos(math.pi * t)),
                              nu, nv)
    uvs = [(i / nu, j / nv) for j in range(nv + 1) for i in range(nu + 1)]

    def place(k):                                        # (column, row) of a vertex; the poles have no column
        if k == 0 or k == len(verts) - 1:
            return None, 0 if k == 0 else nv
        return (k - 1) % nu, (k - 1) // nu + 1

    uvtris = []
    for t in tris:
        spots = [place(k) for k in t]
        columns = [i for i, j in spots if i is not None]
        wraps = max(columns) - min(columns) > nu // 2
        corner = []
        for i, j in spots:
            if i is None:
                i = columns[0]
            if wraps and i < nu // 2:
                i += nu
            corner.append(j * (nu + 1) + i)
        uvtris.append(corner)
    write_obj(name, verts, tris, uvs, uvtris)


def berry_skin(name, base, seed, width=256, height=192):
    """A berry's skin as a picture: its colour, a faint dusty bloom and a little mottling."""
    rows = bytearray()
    for row in range(height):
        t = 1 - (row + .5) / height                      # OBJ v runs up, image rows down
        for col in range(width):
            a = (col + .5) / width * 2 * math.pi
            d = (math.sin(math.pi * t) * math.cos(a), -math.cos(math.pi * t), math.sin(math.pi * t) * math.sin(a))
            cloud = sum(fbm(d[k] * 2.2 + 5 * k, d[(k + 1) % 3] * 2.2, 4, seed + k) for k in range(3)) / 3   # no direction
            dust = .14 * smooth(.42, .70, cloud)
            mottle = 1 + .09 * (fbm(d[0] * 5 - d[2] * 2, d[1] * 5 + d[2] * 3, 4, seed + 7) - .5)
            c = [min(1.0, base[k] * mottle) * (1 - dust) + (.66, .72, .74)[k] * dust for k in range(3)]
            rows.extend(int(255 * max(0.0, min(1.0, v_)) + .5) for v_ in c)
    write_png(name, width, height, bytes(rows))


def round_limbs(name, limbs, sides=24, steps=14):
    """Twigs as one smooth mesh: each a curve through its points (Catmull-Rom), swollen a little at every point
    where it joins something, and rounded off at both ends."""
    verts, tris = [], []
    for points, radii in limbs:
        ends = [points[0]] + list(points) + [points[-1]]
        path, thick = [points[0]], [radii[0] * 1.3]
        for i, (a, b, c, d) in enumerate(zip(ends, ends[1:], ends[2:], ends[3:])):
            for n in range(1, steps + 1):
                t = n / steps
                path.append(tuple(.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t
                                        + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3) for k in range(3)))
                knot = math.exp(-(min(t, 1 - t) / .16) ** 2)
                thick.append((radii[i] + (radii[i + 1] - radii[i]) * t) * (1 + .30 * knot))
        for end, step in ((0, 1), (-1, -1)):                                 # domed ends
            away = unit([path[end][k] - path[end + step if end == 0 else -2][k] for k in range(3)])
            tip, r = path[end], thick[end]
            dome = [(tuple(tip[k] + away[k] * r * math.sin(q * math.pi / 10) for k in range(3)),
                     r * max(.06, math.cos(q * math.pi / 10))) for q in range(1, 6)]
            for p, w in dome:
                path.insert(0, p) if end == 0 else path.append(p)
                thick.insert(0, w) if end == 0 else thick.append(w)
        base, e = len(verts), None
        for i, p in enumerate(path):
            a, b = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
            d = unit([b[k] - a[k] for k in range(3)])
            if e is None:
                e = unit(cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)))
            e = unit([e[k] - d[k] * sum(e[m] * d[m] for m in range(3)) for k in range(3)])      # no twisting
            f = cross(d, e)
            verts += [tuple(p[k] + thick[i] * (math.cos(j / sides * 2 * math.pi) * e[k]
                                              + math.sin(j / sides * 2 * math.pi) * f[k]) for k in range(3))
                      for j in range(sides)]
        for i in range(len(path) - 1):
            for j in range(sides):
                q = [base + i * sides + j, base + i * sides + (j + 1) % sides,
                     base + (i + 1) * sides + (j + 1) % sides, base + (i + 1) * sides + j]
                tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        for ring, flip in ((0, True), (len(path) - 1, False)):               # close the last small ring
            centre = len(verts)
            verts.append(path[ring])
            for j in range(sides):
                a, b = base + ring * sides + j, base + ring * sides + (j + 1) % sides
                tris.append((centre, b, a) if flip else (centre, a, b))
    write_obj(name, verts, tris)


def bunch(skin, stalk, limb=tube):
    """A loose bunch laid on a table, stalk to the right, the stems showing between the berries.
    skin(ripeness 0..3, i), stalk: materials; returns the scene body."""
    rng = random.Random(21)
    berry_mesh("grape.obj")
    body, berries = "", []
    for rows, y in ((((-1.22, 1), (-.88, 2), (-.48, 3), (-.04, 3), (.40, 3), (.82, 2)), .20),
                    (((-.90, 1), (-.48, 2), (-.04, 2), (.42, 2), (.80, 1)), .50),
                    (((-.34, 1), (.16, 1), (.56, 1)), .76)):
        for x, count in rows:
            for i in range(count):
                z = (i - (count - 1) / 2) * .43 + rng.uniform(-.09, .09) - .28
                p = (x + rng.uniform(-.09, .09), y + rng.uniform(-.04, .07), z)
                berries.append((p, rng.uniform(.130, .205), rng.randrange(4)))
                rng.random()                             # an unused draw that keeps the accepted arrangement
    for k, (p, r, ripe) in enumerate(berries):
        body += mesh("grape.obj", skin(ripe, k), scale=r,
                     rotate=(rng.uniform(-24, 24), 0, rng.uniform(64, 116)), translate=p)
        hub = (p[0] * .8 + .14, p[1] * .45 + .10, -.28)
        body += limb([hub, ((hub[0] + p[0]) / 2, (hub[1] + p[1]) / 2 + .05, (hub[2] + p[2]) / 2),
                      (p[0] + r * .8, p[1] + .02, p[2])], [.030, .022, .019], stalk, 8)
    body += limb([(-1.0, .15, -.28), (-.35, .24, -.28), (.3, .34, -.29), (.95, .46, -.30), (1.22, .66, -.28),
                  (1.38, .92, -.22), (1.55, 1.02, -.16)], [.030, .048, .062, .068, .058, .050, .047], stalk)
    body += limb([(.95, .46, -.30), (1.20, .40, -.05), (1.42, .24, .12), (1.62, .07, .10)],
                 [.030, .024, .017, .008], stalk, 8)
    return body


def oak_table(cm, z, top, sun, turned=False):
    """The table of table_top, its top of dark stained oak under a satin varnish, with the grain's real relief.

    Colour and relief come from one drawing of the wood, so that the pores lie where the paint is darkest:
      boards   13 cm wide, glued edge to edge, each from another place in a log: chosen
      rings    2.6 mm apart on average: chosen, common for oak. Seen flat they are wide apart over the log's heart
      pores    a vessel of white oak is 130 to 420 micrometres wide, 290 on average (Hamburg wood database, Quercus, white oak).
               Cut open along the top it is a groove. They crowd at each ring's beginning and run with the fibres
      depth    a groove is .30 of its width deep, 87 micrometres on average: JUDGED BY EYE. A vessel cut at its middle would be .5;
               the varnish fills some of it. No measured depth of a varnished pore was found
      waves    each ring's dense late wood stands 25 micrometres proud: judged by eye. Fibres between the pores: 24 micrometres from
               top to bottom, as measured on oak sanded with grit 120 (Gurau 2022, Forests 13, 331)
      colour   the mean of a photographed table, wood_table_001 (Poly Haven, CC0): sRGB .26 .11 .043, as seen through the varnish
      varnish  index 1.5, roughness .42: a satin one, judged by eye
    The relief is the renderer's own: `displace` moves the top's real triangles by a height picture, and a normal map adds only
    what is finer than those (sides of .3 mm across the grain); it holds nothing the heights hold. The pictures cover
    what the camera sees and repeat outside it. Needs numpy.
    turned: the table stands the other way, its 160 cm and its boards running away from the eye; else they run across the view."""
    import numpy as np
    rng = np.random.default_rng(228)
    X0, X1, Z0, Z1 = (-90.0, 270.0, -200.0, 125.0) if turned else (-200.0, 125.0, -270.0, 90.0)
    # mm: the piece that is drawn, here with x along the grain and z across it (turned: x is the scene's -z, z its x)
    PX, PZ = .14, .07                                    # mm in a pixel
    nx, nz = round((X1 - X0) / PX), round((Z1 - Z0) / PZ)
    x, zz = X0 + (np.arange(nx) + .5) * PX, Z0 + (np.arange(nz) + .5) * PZ

    def noise(lx, lz, octaves=1):
        """soft noise, 0 on average and about 1 strong, its patches lx by lz mm"""
        out, strong = np.zeros((nz, nx), np.float32), 0.0
        for o in range(octaves):
            sx, sz = lx / 2 ** o, lz / 2 ** o
            g = rng.standard_normal((int((Z1 - Z0) / sz) + 3, int((X1 - X0) / sx) + 3)).astype(np.float32)
            def cells(p, size):
                f = p / size
                i = f.astype(int)
                f = f - i
                return i, (f * f * (3 - 2 * f)).astype(np.float32)
            (i, fx), (j, fz) = cells(x - X0, sx), cells(zz - Z0, sz)
            row = g[:, i] * (1 - fx) + g[:, i + 1] * fx
            out += .5 ** o * (row[j] * (1 - fz)[:, None] + row[j + 1] * fz[:, None])
            strong += .25 ** o
        return out / (.65 * math.sqrt(strong))

    WIDE = 130.0
    board = np.floor((zz + 65) / WIDE).astype(int)       # one joint 65 mm before, one 65 behind the middle
    sway = 1.6 * noise(170, 45, 2)                       # the fibres' own way across the board, mm
    ring = np.empty((nz, nx), np.float32)
    tint = np.empty(nz, np.float32)
    for b in np.unique(board):
        rows = board == b
        heart = (b + .5) * WIDE - 65 + rng.uniform(-45, 45)
        deep, lean = rng.uniform(22, 55), rng.uniform(.03, .07) * rng.choice((-1, 1))
        across = zz[rows][:, None] - heart + sway[rows]
        ring[rows] = np.hypot(across, deep + lean * x[None, :] + 0 * across)
        tint[rows] = rng.uniform(.86, 1.14)
    ring = ring / 2.6 + .5 * noise(120, 14, 2)
    age = ring - np.floor(ring)                          # 0 where a year begins, 1 where it ends

    # the grooves: each a boat-shaped dent along the fibres
    dent = np.zeros((nz, nx), np.float32)
    tries = int((X1 - X0) * (Z1 - Z0) * .5)
    at_x, at_z = rng.uniform(X0, X1, tries), rng.uniform(Z0, Z1, tries)
    keep = rng.random(tries) < np.where(age[((at_z - Z0) / PZ).astype(int) % nz, ((at_x - X0) / PX).astype(int) % nx] < .30, 1.0, .07)
    for cx, cz in zip(at_x[keep], at_z[keep]):
        wide = min(.42, max(.13, rng.normal(.29, .07)))
        long = min(14.0, max(1.2, rng.lognormal(math.log(3.6), .55)))
        i = np.arange(max(0, int((cx - long / 2 - X0) / PX)), min(nx, int((cx + long / 2 - X0) / PX) + 1))
        row0 = min(nz - 1, max(0, int((cz - Z0) / PZ)))
        if len(i) < 3:
            continue
        along = 1 - np.abs((x[i] - cx) / (long / 2)) ** 4
        middle = cz - (sway[row0, i] - sway[row0, i[len(i) // 2]])
        half = int(wide / PZ / 2) + 2
        j = np.clip(((middle - Z0) / PZ).astype(int)[None, :] + np.arange(-half, half + 1)[:, None], 0, nz - 1)
        off = (zz[j] - middle) / (wide / 2)
        deep = .30 * wide * np.clip(along, 0, 1) * np.sqrt(np.clip(1 - off ** 2, 0, 1))
        dent[j, i[None, :]] = np.maximum(dent[j, i[None, :]], deep)
    for axis in (0, 0, 1):                               # the varnish rounds the grooves' edges
        dent = (np.roll(dent, 1, axis) + 2 * dent + np.roll(dent, -1, axis)) / 4

    late = np.clip((age - .25) / .45, 0, 1) * np.clip((1 - age) / .12, 0, 1)
    late = late * late * (3 - 2 * late)
    fibres = noise(5, .22, 2)
    height = -dent + .025 * late + .004 * fibres         # mm

    # the paint: stain gathers in the pores, the dense late wood takes less; streaks along the grain, no hard lines
    light = tint[:, None] * np.exp(.20 * (late - .5) + .20 * noise(90, 2.4, 3) + .16 * noise(160, 16, 2) + .07 * fibres
                                   - 9.0 * np.minimum(dent, .12))
    light /= light.mean()
    linear = lambda c: ((c + .055) / 1.055) ** 2.4 if c > .04045 else c / 12.92
    warm = np.clip(light, .2, 2.5) ** .22                # paler streaks are yellower
    rows = [np.clip(linear(c) * light * warm ** k, 0, 1) for c, k in zip((.26, .11, .043), (0, 1, 1.6))]
    rgb = np.stack([np.where(c > .0031308, 1.055 * c ** (1 / 2.4) - .055, 12.92 * c) for c in rows], -1)
    write_png("oak_color.png", nx, nz, (rgb * 255 + .5).astype(np.uint8).tobytes())

    # what the triangles carry: the heights averaged over their sides; the rest goes to the normal map
    NX, NZ, FINE, SPAN = 45, round((Z1 - Z0) / 2.4), 3, .2   # base cells, how often they are halved, the picture's range in mm
    ux, uz = NX * 2 ** FINE, NZ * 2 ** FINE
    wide_x, wide_z = np.linspace(0, nx, ux + 1).astype(int), np.linspace(0, nz, uz + 1).astype(int)
    coarse = np.add.reduceat(np.add.reduceat(height, wide_x[:-1], 1), wide_z[:-1], 0) / np.diff(wide_x) / np.diff(wide_z)[:, None]
    steps = np.round((np.clip(coarse / SPAN + .5, 0, 1)) * 65535)
    write_png16("oak_height.png", ux, uz, steps.astype(">u2").tobytes())
    coarse = (steps / 65535 - .5) * SPAN
    def spread(a, n, axis):                              # as the renderer reads it: straight lines between pixel middles
        m = a.shape[axis]
        f = (np.arange(n) + .5) / n * m - .5
        i = np.floor(f).astype(int)
        f = (f - i).astype(np.float32).reshape((-1, 1) if axis == 0 else (1, -1))
        return np.take(a, i % m, axis) * (1 - f) + np.take(a, (i + 1) % m, axis) * f
    rest = height - spread(spread(coarse.astype(np.float32), nz, 0), nx, 1)
    sx = (np.roll(rest, -1, 1) - np.roll(rest, 1, 1)) / (2 * PX)
    sz = (np.roll(rest, -1, 0) - np.roll(rest, 1, 0)) / (2 * PZ)
    n = np.stack([-sx, sz, np.ones_like(sx)], -1)        # v runs up the picture, away from the eye
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    write_png("oak_normal.png", nx, nz, ((n * .5 + .5) * 255 + .5).astype(np.uint8).tobytes())

    side = -1 if sun > 0 else 1
    long, deep = (90, 160) if turned else (160, 90)
    a, b = sorted((side * 36 * cm, side * (36 - long) * cm))
    front, mm = z + deep * cm, cm / 10
    def uv(p):
        along, across = (-p[2] / mm, p[0] / mm) if turned else (p[0] / mm, p[2] / mm)
        return (along - X0) / (X1 - X0), (Z1 - across) / (Z1 - Z0)
    def sheet(name, x0, x1, z0, z1, mx, mz):
        verts = [(x0 + (x1 - x0) * i / mx, top, z0 + (z1 - z0) * j / mz) for j in range(mz + 1) for i in range(mx + 1)]
        k = lambda i, j: j * (mx + 1) + i
        tris = [t for j in range(mz) for i in range(mx) for t in ((k(i, j), k(i, j + 1), k(i + 1, j + 1)), (k(i, j), k(i + 1, j + 1), k(i + 1, j)))]
        write_obj(name, verts, tris, [uv(p) for p in verts], tris)
    finish = ["plastic", "plastic_ior 1.5", "roughness .42", "seen_color", 'texture_map "oak_color.png"', 'normal_map "oak_normal.png"']
    oak = material((1, 1, 1), extra=finish)
    x0, x1, z0, z1 = (c * mm for c in ((Z0, Z1, -X1, -X0) if turned else (X0, X1, Z0, Z1)))
    sheet("oak_top.obj", x0, x1, max(z, z0), z1, *((NZ, NX) if turned else (NX, NZ)))
    out = mesh("oak_top.obj", oak).replace("      smooth 1\n", '      smooth 1\n      displace "oak_height.png" %g\n      subdivide %d\n'
                                           % (SPAN * mm, FINE))
    for i, part in enumerate(((a, x0, z, front), (x1, b, z, front), (x0, x1, z1, front))):    # the top outside the picture
        sheet("oak_rest%d.obj" % i, *part, 1, 1)
        out += mesh("oak_rest%d.obj" % i, oak)
    plain = material((.26, .11, .043), phong=60, specular=.05)
    return out + box((a, top - 3 * cm, z), (b, top - .03 * cm, front), plain)


def grapes():
    """A bunch of grapes on an oak table between a curtained window and an open one.

    The light: the map's sun on a thin white curtain (curtain) in the window on the right, 80 x 124 cm, 40 from the grapes and
    mostly behind them (daylit_room, `drawn`), and the sky alone through an open window on the left, 150 x 124 cm, 160 away
    (`sky`): it lights the berries' other side, and the renderer can aim at it, so they are cleaner too. No lamps. The cloth
    scatters the sun, so that whole window is the light and the shadows are soft. Where it stands was worked out from the
    table's reflection: the varnish
    mirrors to the camera what stands behind the grapes, from 26 degrees left to 10 right of straight on, up to some 35 high.
    A curtain there lays a grey veil on the wood, 7 times as bright as its paint; at 28 to 96 degrees to the right it is
    1.2 times at most and mostly under .6 (by hand, direct light only). The back wall, which is mirrored now, is painted dark:
    chosen. The boards run away from the eye, so that this light crosses the grain and the pores show lit edges.
    The exposure is 2.45 stops longer than in the picture with the sun itself, chosen by eye for the berries."""
    CM, WALL, SUN = 1 / 6, -14, 65                     # 1 unit is 6 cm: a berry is 2 across
    for ripe, base in enumerate(RIPENESS):
        for variant in (0, 1):
            berry_skin("grape_skin%d%d.png" % (ripe, variant), base, 3 + ripe * 4 + variant)

    def skin(ripe, k):
        return material((1, 1, 1), phong=70, specular=.12, extra=[
            'texture_map "grape_skin%d%d.png"' % (ripe, k % 2), "subsurface .9 1 .55  .055  1.0"])

    limbs = []

    def limb(points, radii, mat, sides=0):
        limbs.append((points, radii))
        return ""

    wood = material((.17, .15, .040), phong=18, specular=.05,
                    extra=texture("noise", (.21, .22, .045), (.13, .075, .028), 7, "octaves 5"))
    body = bunch(skin, wood, limb)
    round_limbs("grape_stems.obj", limbs)
    body += mesh("grape_stems.obj", wood)
    body += oak_table(CM, -4.5, 0, -SUN, turned=True) + daylit_room(CM, WALL, 0, (.30, .29, .27), SUN, 6, "curtain.obj", sky=160)
    save("grapes", body, what="Grapes on an oak table between a curtained window and an open one.", exposure=stops(4.7, 2.45), bounces=-1,
         extra=sky(-90 + SUN), aperture=.03, focus=4.9, notes=[
             "Light: the sky map, its sun through a thin white curtain in a window on the right, its sky alone through an open window",
             "on the left, both outside the picture, and nothing else (make_sss.py: sources). 1 unit of radiance is about 18000 cd/m^2.",
             "No lamps, no limit on bounces. Needs numpy to write the table's pictures."], **GRAPE_VIEW)


def plate_drawing():
    """The grapes again from the same seat, drawn: a botanical plate made only of ink dots."""
    paper = (.93, .89, .80)

    def ink(seed, spacing=.012, hb=.43, hf=1.05, edge=True, ambient=.28):
        lines = ["ambient %g %g %g" % ((ambient,) * 3)] + (["edge_color .10 .07 .05"] if edge else [])
        return material((.9, .9, .9), phong=40, specular=.2, extra=lines + [
            "begin_stipple", "  spacing %g" % spacing, "  hb %g" % hb, "  hf %g" % hf, "  jitter 1", "  seed %d" % seed,
            "  ink_color .10 .07 .05", "  paper_color %s" % v(paper), "  paper_mix 0", "end_stipple"])

    body = bunch(lambda ripe, k: ink(1 + k % 5, hb=.36 + .07 * ripe), ink(7, .009, .66))
    body += quad([(-40, -.02, -40), (40, -.02, -40), (40, -.02, 40), (-40, -.02, 40)], (0, 1, 0),
                 ink(13, .016, .05, 1.0, edge=False, ambient=.55))
    body += ("    begin_light\n      position -4 6 4\n      radius 1.6\n      shadow_samples 36\n      color 1 1 1\n"
             "    end_light\n\n")
    g = GRAPE_VIEW
    scene("stipple_grapes.ray",
          ["Stippling used as drawing: the grapes of grapes.ray from the same seat, in ink dots on paper.",
           "Written by make_sss.py plate_drawing (which also writes its meshes); edit that, not this.",
           "Render (from scenes/showcase/):  ../../mray < stipple_grapes.ray | magick - -flip out.png"],
          ["integrator whitted", "tonemap none"], body,
          view(g["eye"], g["coi"], g["focal"], XRES or 1600, N or 6, aspect=g["aspect"]), background=paper)


globals()[NAME]()
