#!/usr/bin/env python3
"""Writes the subsurface set, one idea per picture, all shapes built here (no downloaded models).
    python3 make_sss.py NAME [xres] [n]      NAME: lithophane jade citrus candle leaf grapes soap plate_drawing"""
import math, sys
from rayfile import *
from solids import *

NAME = sys.argv[1]
XRES = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N = int(sys.argv[3]) if len(sys.argv) > 3 else 0


def save(name, body, eye, coi, focal, aspect, what, exposure=0.0, bounces=8, background=(0, 0, 0), xres=1600, n=24):
    scene(name + ".ray",
          [what, "Written by make_sss.py %s (which also writes its meshes); edit that, not this." % name,
           "Render (from scenes/showcase/):  ../../mray --no-denoise --sampling fixed < %s.ray | magick - -flip out.png" % name],
          ["integrator path", "max_bounces %d" % bounces, "clamp_indirect 0", "tonemap agx", "exposure %g" % exposure,
           "texture_filter off"],
          body, view(eye, coi, focal, XRES or xres, N or n, aspect=aspect), background=background)


def glow(x0, y0, x1, y1, z, emission):
    """A glowing panel in the plane z, facing +z (toward the camera side)."""
    return quad([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], (0, 0, 1),
                material((0, 0, 0), extra=["emission " + v(emission)]))


def lithophane():
    """A porcelain panel lit from behind: thin porcelain glows, thick stays dark, and the thickness draws
    mountains under a moon."""
    W, H = 3.0, 2.0                                      # units of 5 cm
    THIN, THICK = 0.012, 0.20

    def thickness(u, v_):
        x, y = u * W, v_ * H
        t = 0.30 - 0.16 * smooth(0.45, 1.0, v_)          # the sky, clearer toward the top
        halo = math.hypot(x - 2.12, y - 1.47)
        t -= 0.10 * math.exp(-(halo / 0.34) ** 2)
        t += 0.10 * smooth(.55, .8, fbm(x * 1.4, y * 6.0, 4, 3)) * smooth(.5, .62, v_) * smooth(.2, .0, v_ - .78)
        t = t + (0.02 - t) * smooth(0.165, 0.150, halo)  # the moon
        for base, rough, depth, freq, seed in ((.92, .62, .36, 1.15, 11), (.70, .50, .52, 1.6, 23),
                                               (.47, .34, .72, 2.3, 37), (.22, .22, 1.0, 3.4, 51)):
            ridge = base + rough * (fbm(x * freq, seed, 5, seed) - 0.5) * 2
            if y < ridge + .004:
                mist = smooth(0.0, 0.34, ridge - y)      # each ridge pales toward its foot
                t += (depth * (1 - 0.45 * mist) - t) * smooth(ridge + .004, ridge - .004, y)
        return THIN + (THICK - THIN) * min(1.0, max(0.0, t))

    plate("lithophane.obj", lambda u, v_: ((u - .5) * W, v_ * H, thickness(u, v_)),
          lambda u, v_: ((u - .5) * W, v_ * H, 0.0), 360, 240)
    porcelain = material((.93, .89, .82), phong=60, specular=.15,
                         extra=["subsurface 1 .82 .62  .022  1.0"])
    body = mesh("lithophane.obj", porcelain)
    wood = material((.055, .030, .018), phong=60, specular=.2)
    for lo, hi in (((-1.58, -.001, -.11), (-1.44, 2.08, .24)), ((1.44, -.001, -.11), (1.58, 2.08, .24)),
                   ((-1.44, -.001, -.11), (1.44, .09, .24)), ((-1.44, 1.91, -.11), (1.44, 2.08, .24))):
        body += box(lo, hi, wood)
    body += glow(-W / 2 + .05, .05, W / 2 - .05, H - .05, -.08, (2.6, 1.75, .95))
    body += quad([(-30, -.001, -30), (30, -.001, -30), (30, -.001, 30), (-30, -.001, 30)], (0, 1, 0),
                 material((.10, .065, .045), phong=80, specular=.3))
    # a dim cool light from the front left, so the dark porcelain and the table read
    body += "    begin_light\n      position -4 4 5\n      radius 1\n      color .10 .12 .17\n    end_light\n\n"
    save("lithophane", body, (.35, 1.45, 7.2), (0, .92, 0), 1.95, 1.5,
         "A porcelain lithophane lit from behind: the picture is only the porcelain's thickness.", exposure=0.0)


def jade():
    """A jade bi disc with raised spiral knobs, lit from behind: the thin field glows, the carving stands dark."""
    R0, R1 = 0.34, 1.2                                   # units of 8 cm
    step = 0.205
    knobs = []
    for row in range(-8, 9):
        for col in range(-8, 9):
            p = ((col + .5 * (row % 2)) * step, row * step * .866)
            if R0 + .17 < math.hypot(*p) < R1 - .19:
                knobs.append(p)

    def relief(x, y):
        r = math.hypot(x, y)
        t = 0.040
        for c in (R0 + .045, R0 + .105, R1 - .055, R1 - .125):       # raised rings at both rims
            t += 0.055 * smooth(.030, .008, abs(r - c))
        for kx, ky in knobs:
            dx, dy = x - kx, y - ky
            d = math.hypot(dx, dy)
            if d < .1:
                t += 0.080 * smooth(.074, .030, d)                   # the knob
                turn = (math.atan2(dy, dx) / (2 * math.pi) - d / .045) % 1.0
                t -= 0.040 * smooth(.20, .06, abs(turn - .5)) * smooth(.012, .022, d) * smooth(.072, .060, d)
        return t + 0.006 * (fbm(x * 5, y * 5, 4, 7) - .5)

    def face(sign):
        def f(u, v_):
            a = u * 2 * math.pi
            edge = smooth(0.0, .025, v_) * smooth(1.0, .975, v_)      # rounded rims
            r = R0 + (R1 - R0) * v_
            x, y = r * math.cos(a), r * math.sin(a)
            return (x, y + 1.32, sign * (0.012 + (relief(x, y) - 0.012) * edge))
        return f

    plate("jade.obj", face(1), face(-1), 900, 170, wrap=True)
    stone = material((.34, .66, .36), phong=250, specular=.5,
                     extra=["begin_texture marble", "  scale 1.1", "  turbulence 6", "  color_a .22 .55 .28",
                            "  color_b .55 .78 .50", "  seed 4", "end_texture", "subsurface .55 1 .6  .022  1.0"])
    body = mesh("jade.obj", stone)
    ring = []
    for i in range(48):
        a, b = i / 48 * 2 * math.pi, (i + 1) / 48 * 2 * math.pi
        pt = lambda ang, r: (r * math.cos(ang), r * math.sin(ang) + 1.32, -.16)
        ring.append(([pt(a, R0 + .08), pt(a, R1 - .08), pt(b, R1 - .08), pt(b, R0 + .08)], (0, 0, 1)))
    body += poly(ring, material((0, 0, 0), extra=["emission 1.5 1.45 1.15"]))
    wood = material((.16, .07, .03), phong=90, specular=.3)
    body += box((-.5, -.001, -.2), (.5, .11, .2), wood) + box((-.3, .11, -.1), (.3, .135, .1), wood)
    body += quad([(-30, -.001, -30), (30, -.001, -30), (30, -.001, 30), (-30, -.001, 30)], (0, 1, 0),
                 material((.045, .032, .028), phong=120, specular=.35))
    body += "    begin_light\n      position -3.5 4 4\n      radius 1.2\n      color .40 .43 .50\n    end_light\n\n"
    save("jade", body, (1.15, 2.0, 5.6), (0, 1.24, 0), 1.62, 1.25,
         "A carved jade disc lit from behind: light passes where the stone is thin.", background=(.004, .005, .006))


def citrus():
    """A slice of orange lit from behind: juice sacs, membranes and pith each let through their own light."""
    R = 1.2                                              # units of 3.5 cm
    CY = 1.22
    K, HALF = 10, 0.075                                  # segments, half thickness

    def wheel(name, a0, a1, r0, r1, half, nu, nv, wrap=False, radius=None):
        """A slice-shaped solid between angles a0..a1 and radii r0..r1; half(a, r) is its half thickness."""
        def face(sign):
            def f(u, v_):
                a = a0 + (a1 - a0) * u
                lo, hi = (r0, r1) if radius is None else radius(u, a)
                r = lo + (hi - lo) * v_
                return (r * math.cos(a), r * math.sin(a) + CY, sign * half(a, r, u, v_))
            return f
        plate(name, face(1), face(-1), nu, nv, wrap=wrap)

    def rounded(*edges):
        t = 1.0
        for e, w in edges:
            t *= math.sqrt(max(0.0, 1 - (1 - min(1.0, e / w)) ** 2))
        return t

    pulp = material((.98, .30, .012), phong=200, specular=.45, extra=["subsurface 1 .55 .2  .040  1.0"])
    pith = material((.96, .86, .60), phong=40, specular=.15, extra=["subsurface 1 .85 .6  .050  1.0"])
    peel = material((.95, .36, .01), phong=90, specular=.3, extra=["subsurface 1 .5 .15  .020  1.0"])
    body = ""
    wobble = lambda k: .012 * math.sin(k * 7.3)
    bounds = [k / K * 2 * math.pi + .21 + wobble(k) * 4 for k in range(K)]
    bounds.append(bounds[0] + 2 * math.pi)
    for k in range(K):
        a0, a1 = bounds[k], bounds[k + 1]

        def span(u, a, a0=a0, a1=a1):                    # inner and outer radius: rounded outer corners
            c = max(0.0, abs(u - .5) * 2 - .55) / .45
            return .15 + .05 * abs(u - .5), R - .155 - .07 * c ** 2.5

        def thick(a, r, u, v_, a0=a0, a1=a1, k=k):
            mid = (a0 + a1) / 2
            x, y = (a - mid) * r * 26, r * 8.5                      # long sacs pointing at the centre
            sac = value_noise(x + .9 * value_noise(x, y, 5), y + .7 * value_noise(x * .6, y * .6, 9) + x * .15, k)
            ridge = abs(sac - .5) * 2
            t = HALF * (.45 + .75 * smooth(.0, .65, ridge))
            return .004 + t * rounded((u * (a1 - a0) * r, .045), ((1 - u) * (a1 - a0) * r, .045),
                                      (v_ * .75, .05), ((1 - v_) * .75, .05))

        name = "orange_seg%d.obj" % k
        wheel(name, a0 + .006, a1 - .006, 0, 0, thick, 130, 150, radius=span)
        body += mesh(name, pulp)
        name = "orange_wall%d.obj" % k                   # the membrane between two segments
        wheel(name, a0 - .017, a0 + .017, .16, R - .12,
              lambda a, r, u, v_: .004 + HALF * .8 * rounded((u, .3), (1 - u, .3)), 6, 60)
        body += mesh(name, pith)
    wheel("orange_core.obj", 0, 2 * math.pi, .02, .17,
          lambda a, r, u, v_: HALF * (.5 + .5 * fbm(a * 3, r * 20, 3, 2)) * rounded((1 - v_, .2)) + .004,
          120, 10, wrap=True)
    body += mesh("orange_core.obj", pith)
    wheel("orange_pith.obj", 0, 2 * math.pi, R - .18, R - .065,
          lambda a, r, u, v_: .004 + HALF * rounded((v_, .15), (1 - v_, .15)), 400, 14, wrap=True)
    body += mesh("orange_pith.obj", pith)
    wheel("orange_peel.obj", 0, 2 * math.pi, 0, 0,
          lambda a, r, u, v_: .004 + HALF * 1.12 * rounded((v_, .25), (1 - v_, .35))
          * (.9 + .2 * value_noise(a * 60, r * 60, 4)),
          600, 16, wrap=True,
          radius=lambda u, a: (R - .072, R + .012 * (value_noise(u * 160, .5, 8) - .5)))
    body += mesh("orange_peel.obj", peel)
    body += quad([(-.82, CY - .82, -.2), (.82, CY - .82, -.2), (.82, CY + .82, -.2), (-.82, CY + .82, -.2)],
                 (0, 0, 1), material((0, 0, 0), extra=["emission 2.8 2.5 2.1"]))
    body += quad([(-30, -.001, -30), (30, -.001, -30), (30, -.001, 30), (-30, -.001, 30)], (0, 1, 0),
                 material((.035, .037, .042), phong=150, specular=.4))
    body += "    begin_light\n      position -3.5 4 4\n      radius 1.2\n      color .42 .44 .50\n    end_light\n\n"
    save("citrus", body, (.9, 1.75, 5.4), (0, 1.17, 0), 1.65, 1.25,
         "A slice of orange lit from behind.", background=(.004, .005, .006))


def path_profile(points, t):
    """The point at fraction t of the way along a polyline."""
    steps = [math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)]
    want = t * sum(steps)
    for i, d in enumerate(steps):
        if want <= d or i == len(steps) - 1:
            f = min(1.0, want / d)
            return tuple(a + (b - a) * f for a, b in zip(points[i], points[i + 1]))
        want -= d


def candle():
    """A lit candle: its own flame is the only warm light, and the wax carries it down."""
    H = 1.7                                              # units of 6 cm

    def wax(a, t):
        lip = H + .10 * (fbm(a * 1.3 + 2, .5, 3, 12) - .5) * 2 + .05 * math.sin(a * 2 + 1)
        pour = .17                                       # where the lip is low and wax has run
        lip -= .16 * math.exp(-((((a - 1.15 + math.pi) % (2 * math.pi)) - math.pi) / pour) ** 2)
        pts = [(0, 0), (.50, 0), (.55, .04), (.55, H * .5), (.545, lip - .08), (.535, lip), (.50, lip + .03),
               (.45, lip - .01), (.40, lip - .13), (.25, H - .25), (.05, H - .27), (0, H - .27)]
        r, y = path_profile(pts, t)
        # a run of wax down the outside below the low point of the lip
        da = ((a - 1.15 + math.pi) % (2 * math.pi)) - math.pi
        if r > .5:
            drop = smooth(H - .95, H - .72, y)
            r += .055 * math.exp(-(da / .09) ** 2) * drop * smooth(lip + .02, lip - .1, y)
            r += .006 * (fbm(a * 9, y * 7, 4, 3) - .5)
        return r, y

    turned("candle.obj", wax, 280, 260)
    turned("flame.obj", lambda a, t: (.062 * math.sin(math.pi * t) ** .8 * (1 - .55 * t),
                                      H - .14 + .36 * t), 48, 40)
    turned("wick.obj", lambda a, t: (.012 if 0 < t < 1 else 0, H - .275 + .135 * t), 12, 12)
    body = mesh("candle.obj", material((.96, .86, .66), phong=60, specular=.25,
                                       extra=["subsurface 1 .60 .30  .18  1.0"]))
    body += mesh("flame.obj", material((0, 0, 0), extra=["emission 46 26 9"]))
    body += mesh("wick.obj", material((.015, .012, .010)))
    body += quad([(-30, -.001, -30), (30, -.001, -30), (30, -.001, 30), (-30, -.001, 30)], (0, 1, 0),
                 material((.25, .12, .055), phong=200, specular=.3,
                          extra=["begin_texture wood", "  scale 1", "  rings 5", "  axis x", "  color_a .30 .16 .075",
                                 "  color_b .17 .08 .036", "end_texture"]))
    body += "    begin_light\n      position -4 3 3\n      radius 1.2\n      color .11 .12 .16\n    end_light\n\n"
    save("candle", body, (.6, 3.0, 5.6), (0, .98, 0), 1.75, 1.25,
         "A lit candle: the flame's light travels down inside the wax.", background=(.004, .005, .008))


def leaf():
    """A leaf with the sun behind it: the blade glows, the veins stand dark."""
    L = 2.9                                              # units of 3 cm

    def half_width(v_):
        w = .92 * math.sin(math.pi * min(1.0, v_ * .93 + .02)) ** .75 * (1 - .42 * v_)
        tip = min(1.0, (1 - v_) / .12) ** .7
        return max(.004, w * tip * (1 + .035 * (((v_ * 26) % 1.0) - .5) * smooth(.1, .25, v_)))

    def point(u, v_, z):
        x = (u * 2 - 1) * half_width(v_)
        y = v_ * L
        bend = .16 * math.sin(v_ * 2.6) * (v_ - .3) + .10 * abs(u * 2 - 1) ** 1.6
        return (x + .10 * math.sin(v_ * 3.0) - .1, y + .12, bend + z)

    def thickness(u, v_):
        x, y = (u * 2 - 1) * half_width(v_), v_ * L
        t = .010 + .085 * (1 - .8 * v_) * smooth(.040 * (1.15 - v_), .004, abs(x))        # midrib
        best = 9.0
        side = 0 if x < 0 else 1
        for k in range(9):                                                               # side veins
            base = .18 + k * .275 + .12 * side
            run = abs(x)
            curve = base + run * .62 + run * run * .45
            best = min(best, abs(y - curve) / 1.25 + .012 * run)
        t += .050 * smooth(.022, .003, best) * (1 - .45 * abs(u * 2 - 1))
        cell = abs(value_noise(x * 17, y * 17, 3) - .5)
        t += .014 * smooth(.055, .0, cell)                                               # the fine net
        return t + .008 * (fbm(x * 6, y * 6, 4, 8) - .5)

    plate("leaf.obj", lambda u, v_: point(u, v_, thickness(u, v_) / 2),
          lambda u, v_: point(u, v_, -thickness(u, v_) / 2), 420, 620)
    plate("leafglow.obj", lambda u, v_: point(.5 + (u - .5) * .93, .02 + v_ * .95, -.13),
          lambda u, v_: point(.5 + (u - .5) * .93, .02 + v_ * .95, -.131), 24, 40)
    green = material((.42, .72, .06), phong=50, specular=.22, extra=["subsurface .7 1 .3  .022  1.0"])
    stem = material((.20, .26, .03), phong=40, specular=.2)
    body = mesh("leaf.obj", green)
    body += mesh("leafglow.obj", material((0, 0, 0), extra=["emission 1.15 1.2 .75"]))
    body += box((-.135, -.45, -.02), (-.085, .17, .02), stem)
    body += "    begin_light\n      position -3.5 5 4\n      radius 1.2\n      color .48 .50 .56\n    end_light\n\n"
    save("leaf", body, (1.0, 1.9, 5.6), (-.02, 1.42, 0), 1.55, .9,
         "A leaf with light behind it.", background=(.004, .005, .006), xres=1600)


def cylinder(a, b, r, mat, sides=10):
    """A closed rod from a to b."""
    d = [b[i] - a[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in d))
    d = [c / n for c in d]
    e = cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0))
    m = math.sqrt(sum(c * c for c in e))
    e = [c / m for c in e]
    f = cross(d, e)
    ring = lambda p, k: tuple(p[i] + r * (math.cos(k / sides * 2 * math.pi) * e[i]
                                          + math.sin(k / sides * 2 * math.pi) * f[i]) for i in range(3))
    faces = []
    for k in range(sides):
        mid = [math.cos((k + .5) / sides * 2 * math.pi) * e[i] + math.sin((k + .5) / sides * 2 * math.pi) * f[i]
               for i in range(3)]
        faces.append(([ring(a, k), ring(a, k + 1), ring(b, k + 1), ring(b, k)], mid))
    return poly(faces, mat)


def bunch(skin, stalk):
    """A cluster of grapes on its stalks, between heights 0.2 and 2.85."""
    def noise(i, k):
        return value_noise(i * 7.31 + .5, k * 3.17 + .5, 21) - .5

    berries = []
    for layer, (count, ring, y) in enumerate(((1, 0, .42), (5, .27, .66), (8, .46, .95), (11, .60, 1.27),
                                              (12, .66, 1.62), (10, .55, 1.94), (6, .34, 2.18))):
        for i in range(count):
            a = i / count * 2 * math.pi + layer * 1.3 + noise(i, layer) * .4
            rr = ring * 1.08 * (1 + .25 * noise(layer, i + 9))
            p = (rr * math.cos(a), y + .2 * noise(i + 3, layer + 5), rr * math.sin(a) * .7)
            berries.append((p, .178 + .04 * noise(i + 11, layer + 2)))
    turned("grape.obj", lambda a, t: (math.sin(math.pi * t) if 0 < t < 1 else 0, -1.18 * math.cos(math.pi * t)), 64, 48)
    body = ""
    for k, (p, r) in enumerate(berries):
        lean = math.degrees(math.atan2(p[0], 1.6) * .9)
        body += mesh("grape.obj", skin, scale=r, rotate=(0, 0, lean), translate=p)
        body += cylinder((p[0] * .2, p[1] + r * 1.25, p[2] * .2), (p[0], p[1] + r, p[2]), .014, stalk)
    body += cylinder((0, .65, 0), (.02, 2.42, 0), .045, stalk) + cylinder((.02, 2.40, 0), (.30, 2.85, .02), .040, stalk)
    return body


def grapes():
    """A bunch of white grapes against the light."""
    body = bunch(material((.72, .86, .20), phong=300, specular=.55, extra=["subsurface .9 1 .5  .16  1.0"]),
                 material((.13, .09, .02), phong=20, specular=.1))
    body += ("    begin_light\n      position 1.2 3.0 -5\n      radius 1.6\n      geometry off\n      color 8.5 7.2 4.6\n    end_light\n\n"
             "    begin_light\n      position -4 2.5 4\n      radius 1.5\n      color .30 .34 .46\n    end_light\n\n")
    save("grapes", body, (.2, 1.6, 6.2), (.02, 1.45, 0), 1.75, .85,
         "Grapes against the light.", background=(.005, .006, .008), xres=1600)


def soap():
    """Three bars of glycerin soap with a low window behind them."""
    def bar(name, hx, hy, hz):
        def profile(a, t):
            phi = -math.pi / 2 + math.pi * t
            flat = lambda c, p: math.copysign(abs(c) ** p, c)
            ring = max(0.0, math.cos(phi)) ** .28 if 0 < t < 1 else 0.0
            c, s_ = math.cos(a), math.sin(a)
            r = (abs(c / hx) ** 4 + abs(s_ / hz) ** 4) ** -.25
            return r * ring, hy * flat(math.sin(phi), .45)
        turned(name, profile, 200, 90)

    bar("soap.obj", .95, .27, .62)
    body = ""
    for x, y, z, turn, color, radius in ((-.05, .27, .0, .16, (.96, .46, .05), .22),
                                         (.10, .81, -.04, -.30, (.92, .14, .20), .24),
                                         (-.02, 1.35, .02, .42, (.12, .72, .48), .24)):
        glass = material(color, phong=250, specular=.5, extra=["subsurface 1 .9 .8  %g  1.0" % radius])
        body += mesh("soap.obj", glass, rotate=(0, math.degrees(turn), 0), translate=(x, y, z))
    body += quad([(-30, -.001, -30), (30, -.001, -30), (30, -.001, 30), (-30, -.001, 30)], (0, 1, 0),
                 material((.10, .095, .09), phong=40, specular=.12))
    body += ("    begin_light\n      position 3.2 2.2 -4.5\n      radius 1.4\n      geometry off\n      color 4.2 3.9 3.4\n    end_light\n\n"
             "    begin_light\n      position -4 3.5 3.5\n      radius 1.5\n      color .32 .34 .40\n    end_light\n\n")
    save("soap", body, (.7, 2.3, 5.4), (0, .72, 0), 1.9, 1.25,
         "Glycerin soap with the light behind it.", background=(.006, .006, .007))


def plate_drawing():
    """The grapes again, drawn: a botanical plate made only of ink dots."""
    paper = (.93, .89, .80)

    def ink(seed, spacing=.015, hb=.43, hf=1.05):
        return material((.9, .9, .9), phong=40, specular=.25, extra=[
            "ambient .28 .28 .28", "edge_color .10 .07 .05", "begin_stipple", "  spacing %g" % spacing, "  hb %g" % hb, "  hf %g" % hf,
            "  jitter 1", "  seed %d" % seed, "  ink_color .10 .07 .05", "  paper_color %s" % v(paper),
            "  paper_mix 0", "end_stipple"])

    body = bunch(ink(1), ink(2, .011, .55))
    body += "    begin_light\n      position -4 5 8\n      radius 1.6\n      shadow_samples 36\n      color 1 1 1\n    end_light\n\n"
    scene("stipple_grapes.ray",
          ["Stippling used as drawing: a bunch of grapes in ink dots on paper.",
           "Written by make_sss.py plate_drawing (which also writes grape.obj); edit that, not this.",
           "Render (from scenes/showcase/):  ../../mray < stipple_grapes.ray | magick - -flip out.png"],
          ["integrator whitted", "tonemap none"], body,
          view((.2, 1.6, 6.2), (.02, 1.45, 0), 1.75, XRES or 1600, N or 6, aspect=.85), background=paper)


globals()[NAME]()
