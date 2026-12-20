#!/usr/bin/env python3
"""Writes the subsurface set, one idea per picture, all shapes built here (no downloaded models).
    python3 make_sss.py NAME [xres] [n]
NAME: lithophane jade citrus candle leaf soap grapes plate_drawing (the grapes, drawn in ink, same view)"""
import functools, math, os, random, struct, sys, zlib
from rayfile import *
from solids import *

NAME = sys.argv[1]
XRES = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N = int(sys.argv[3]) if len(sys.argv) > 3 else 0


def save(name, body, eye, coi, focal, aspect, what, exposure=0.0, bounces=8, background=(0, 0, 0), background2=None,
         aperture=0.0, extra=(), n=32):
    settings = ["integrator path", "max_bounces %d" % bounces, "clamp_indirect 0", "tonemap agx",
                "exposure %g" % exposure, "texture_filter off"] + list(extra)
    top = [what, "Written by make_sss.py %s (which also writes its meshes); edit that, not this." % name,
           "Render (from scenes/showcase/):  ../../mray --no-denoise --sampling fixed < %s.ray | magick - -flip out.png" % name]
    lens = ["aperture %g" % aperture, "focus_distance %.4g" % math.dist(eye, coi), "lens_model thin"] if aperture else []
    scene(name + ".ray", top, settings, body, view(eye, coi, focal, XRES or 1600, N or n, aspect=aspect, extra=lens),
          background=background, background2=background2)


def lamp(position, radius, color, falloff=None):
    """An off-picture source (a window, a low sun): sampled directly and never seen itself."""
    return ("    begin_light\n      position %s\n      radius %g\n      geometry off\n      color %s\n"
            "%s    end_light\n\n" % (v(position), radius, v(color), "      falloff %g\n" % falloff if falloff else ""))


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


def unit(vec):
    n = math.sqrt(sum(c * c for c in vec))
    return [c / n for c in vec]


def tube(points, radii, mat, sides=14):
    """A closed round stalk along a polyline, its radius given at each point."""
    rings = []
    for i, p in enumerate(points):
        a, b = points[max(i - 1, 0)], points[min(i + 1, len(points) - 1)]
        d = unit([b[k] - a[k] for k in range(3)])
        e = unit(cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)))
        f = cross(d, e)
        rings.append([tuple(p[k] + radii[i] * (math.cos(j / sides * 2 * math.pi) * e[k]
                                              + math.sin(j / sides * 2 * math.pi) * f[k]) for k in range(3))
                      for j in range(sides)])
    faces = []
    for i in range(len(points) - 1):
        for j in range(sides):
            side = [rings[i][j], rings[i][(j + 1) % sides], rings[i + 1][(j + 1) % sides], rings[i + 1][j]]
            out = [(side[0][k] + side[2][k]) / 2 - (points[i][k] + points[i + 1][k]) / 2 for k in range(3)]
            faces.append((side, out))
    for end, other in ((0, 1), (len(points) - 1, len(points) - 2)):
        faces.append((rings[end], [points[end][k] - points[other][k] for k in range(3)]))
    return poly(faces, mat)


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
    body = mesh("lithophane.obj", material((.93, .89, .82), phong=60, specular=.15,
                                           extra=["subsurface 1 .82 .62  .022  1.0"]))
    wood = material((.16, .07, .03), phong=60, specular=.2)
    for lo, hi in (((-1.58, -.001, -.11), (-1.44, 2.08, .24)), ((1.44, -.001, -.11), (1.58, 2.08, .24)),
                   ((-1.44, -.001, -.11), (1.44, .09, .24)), ((-1.44, 1.91, -.11), (1.44, 2.08, .24))):
        body += box(lo, hi, wood)
    body += quad([(-1.45, .05, -.08), (1.45, .05, -.08), (1.45, 1.95, -.08), (-1.45, 1.95, -.08)], (0, 0, 1),
                 material((0, 0, 0), extra=["emission 2.6 1.75 .95"]))
    body += table(-.001, gloss=.2)
    body += lamp((-4, 4, 5), 1, (.16, .19, .27))
    save("lithophane", body, (2.3, 1.75, 6.6), (0, .95, 0), 1.95, 1.5,
         "A porcelain lithophane lit from behind: the picture is only the porcelain's thickness.")


# ---------------------------------------------------------------------------------------------------- jade

def jade():
    """A thin hand-carved jade bowl with a window behind it: the light is strong where the wall is thin."""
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

    def profile(a, t):
        pts, lip = section(a)
        r, y = path_profile(pts, t)
        return r, y + lip * smooth(.45, .62, y)

    turned("jade.obj", profile, 420, 260)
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
    body += mesh("stand.obj", material((.36, .125, .05), phong=250, specular=.4))
    polish = material((.21, .115, .055), phong=400, specular=.12,
                      extra=["reflectivity .09 .085 .08", "gloss .16"]
                      + texture("wood", (.24, .13, .062), (.12, .060, .028), 1.3, "rings 5", "axis x", "turbulence 1.2"))
    body += quad([(-40, 0, -40), (40, 0, -40), (40, 0, 40), (-40, 0, 40)], (0, 1, 0), polish)
    body += wall(-3.6, (.30, .29, .27))
    body += lamp((2.2, 2.6, -2.4), .8, (3.6, 3.5, 3.2), falloff=2)   # daylight on the wall
    body += lamp((-4.2, 3.4, -2.4), .9, (1.4, 1.36, 1.16))       # the window, low behind and to the left
    body += lamp((3.0, 3.6, 3.0), 1.4, (.30, .32, .36))
    body += lamp((1.3, 3.4, .9), .8, (1.15, 1.08, .95))       # from above: the shadow under the stand
    save("jade", body, (.7, 1.55, 4.3), (0, .42, 0), 1.85, 1.35,
         "A carved jade bowl on its stand against the light.", exposure=-.55, background=(.02, .022, .026), aperture=.05)


# -------------------------------------------------------------------------------------------------- citrus

def citrus():
    """A slice of orange leaning on a board, lit through from behind; a whole orange keeps it company."""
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
    body += sphere((-1.85, 1.08, -1.25), 1.08, material((.90, .30, .008), phong=60, specular=.3, extra=texture(
        "noise", (.93, .34, .008), (.80, .24, .004), 16, "octaves 3", "bump 0.5")))
    board = material((.55, .36, .18), phong=80, specular=.15, extra=texture(
        "wood", (.58, .38, .19), (.40, .24, .11), 1.4, "rings 4", "axis x", "turbulence 1.3"))
    body += box((-3.4, -.22, -2.6), (2.7, 0, 1.6), board) + table(-.22, gloss=.15) + wall(-4.8, (.16, .19, .20))
    body += lamp((2.0, 2.5, -3.6), 1.1, (6.4, 5.6, 4.3))       # low sun from behind, to the right
    body += lamp((-3.5, 3.5, 4.0), 1.5, (.45, .48, .56))
    save("citrus", body, (1.9, 2.45, 4.7), (-.35, .95, -.2), 1.75, 1.35,
         "A slice of orange with the sun behind it.", background=(.06, .075, .10), aperture=.07)


# -------------------------------------------------------------------------------------------------- candle

def flame(base, height):
    """Verdigray's own candle flame (scenes/make_fire.py's two teardrop volumes), scaled to this height."""
    s = height / 2.75
    out = ""
    for tall, density, edge, shell, emission, ramp, rim in (
            (2.75, 5.5, .55, None, 17, ((0, .015, .006, .001), (.10, .07, .025, .004), (.22, .42, .20, .035),
                                        (.38, 1, .66, .22), (.60, 1, .70, .27), (.74, .72, .34, .06),
                                        (.87, .27, .062, .006), (1, .1, .01, .001)), (.80, .44, .17)),
            (2.30, 7.0, .25, .24, 1, ((0, .02, .15, 1), (.13, .02, .12, .78), (.26, .005, .025, .15), (.33, 0, 0, 0)),
             None)):
        lines = ["teardrop %s  %g %g" % (v(base), .43 * s, tall * s), "sway %g 0" % (.02 * s), "albedo 0 0 0",
                 "density %g" % (density / s), "edge_falloff %g" % edge]
        lines += ["shell %g" % shell] if shell else ["inner_cone 0.80 0.52 0.96"]
        lines += ["emission %g %g %g" % ((emission,) * 3)] + ["glow %g  %g %g %g" % stop for stop in ramp]
        if rim:
            lines.append("rim %g %g %g" % rim)
        out += "    begin_volume\n" + "".join("      %s\n" % l for l in lines + ["light_proxy"]) + "    end_volume\n"
    return out


def candle():
    """A lit candle on a table at night: the flame's light goes down into the wax and out onto what is near."""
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
    body += flame((.008, H - .06, 0), .52)
    body += lamp((.012, H + .10, 0), .065, (3.0, 1.6, .62), falloff=.9)   # stands in for the flame (light_proxy)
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
    body += lamp((-4, 3, 4), 1.5, (.11, .15, .28))             # night from a window
    body += lamp((2.6, 3.4, 1.2), 1.0, (.34, .20, .10))        # the room's own warm spill
    save("candle", body, (1.15, 2.75, 5.0), (-.28, .72, -.2), 1.85, 1.35,
         "A candle on a table at night.", exposure=0.0, background=(.004, .005, .008), aperture=.06,
         extra=["bloom 0.18", "bloom_radius 0.05"])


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
    """A leaf close up with the sun behind it: the blade glows and every branch of every vein stands dark."""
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
    body += lamp((-1.6, 4.2, -3.6), .9, (2.6, 2.4, 1.6))       # the sun, high behind the leaf
    body += lamp((2.5, 2.0, 4.0), 1.5, (.22, .25, .30))
    save("leaf", body, eye, coi, focal, aspect,
         "A leaf against the sky with the sun behind it.", background=(.05, .10, .045), background2=(.42, .56, .72),
         aperture=.16)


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


def write_png(name, width, height, rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    lines = b"".join(b"\0" + rgb[y * width * 3:(y + 1) * width * 3] for y in range(height))
    with open(os.path.join(HERE, name), "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(lines, 9)) + chunk(b"IEND", b""))


def berry_skin(name, base, pips, seed, width=256, height=192):
    """A berry's skin as a picture: a faint dusty bloom and, in some, the dark shadow of two seeds. The seeds
    are painted on the side that faces the camera: hidden geometry does not show in the subsurface walk."""
    facing = unit((.48, -.13, .87))
    along = unit([(0, 1, 0)[k] - facing[1] * facing[k] for k in range(3)])
    across = cross(facing, along)
    rng = random.Random(seed)                            # no two skins carry the pips the same way
    turn, apart, part = rng.uniform(-1.2, 1.2), rng.uniform(.06, .11), rng.uniform(.34, .46)
    rows = bytearray()
    for row in range(height):
        t = 1 - (row + .5) / height                      # OBJ v runs up, image rows down
        for col in range(width):
            a = (col + .5) / width * 2 * math.pi
            d = (math.sin(math.pi * t) * math.cos(a), -math.cos(math.pi * t), math.sin(math.pi * t) * math.sin(a))
            dust = .30 * smooth(.42, .78, fbm(d[0] * 2.6 + d[1] * 1.9, d[2] * 2.6 - d[1] * 1.3, 4, seed))
            mottle = 1 + .16 * (fbm(d[0] * 5 - d[2] * 2, d[1] * 5 + d[2] * 3, 4, seed + 7) - .5)
            c = [min(1.0, base[k] * mottle) * (1 - dust) + (.66, .72, .74)[k] * dust for k in range(3)]
            if pips and sum(d[k] * facing[k] for k in range(3)) > .5:
                px = sum(d[k] * along[k] for k in range(3))
                py = sum(d[k] * across[k] for k in range(3))
                x, y = px * math.cos(turn) - py * math.sin(turn), px * math.sin(turn) + py * math.cos(turn)
                shade = 0.0
                for side in (-1, 1):
                    f = (x + part * .5 - side * .04) / part  # pointed at one end, blunt at the other
                    if 0 < f < 1:
                        half = .10 * math.sin(math.pi * f) ** .6 * (.35 + .65 * f)
                        off = y - side * (apart + .02 * f)
                        shade = max(shade, smooth(half + .12, half - .07, abs(off))
                                    * smooth(0.0, .25, f) * smooth(1.0, .75, f))
                c = [c[k] * (1 - .55 * shade) + (.20, .11, .01)[k] * .55 * shade for k in range(3)]
            rows.extend(int(255 * max(0.0, min(1.0, v_)) + .5) for v_ in c)
    write_png(name, width, height, bytes(rows))


def bunch(skin, stalk):
    """A loose bunch laid on a table, stalk to the right, the stems showing between the berries.
    skin(ripeness 0..3, seeded, i), stalk: materials; returns the scene body."""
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
                berries.append((p, rng.uniform(.130, .205), rng.randrange(4), rng.random() < .45))
    for k, (p, r, ripe, seeded) in enumerate(berries):
        body += mesh("grape.obj", skin(ripe, seeded, k), scale=r,
                     rotate=(rng.uniform(-24, 24), 0, rng.uniform(64, 116)), translate=p)
        hub = (p[0] * .8 + .14, p[1] * .45 + .10, -.28)
        body += tube([hub, ((hub[0] + p[0]) / 2, (hub[1] + p[1]) / 2 + .05, (hub[2] + p[2]) / 2),
                      (p[0] + r * .8, p[1] + .02, p[2])], [.030, .022, .019], stalk, 8)
    body += tube([(-1.0, .15, -.28), (-.35, .24, -.28), (.3, .34, -.29), (.95, .46, -.30), (1.22, .66, -.28),
                  (1.38, .92, -.22), (1.55, 1.02, -.16)], [.030, .048, .062, .068, .058, .050, .047], stalk)
    body += tube([(.95, .46, -.30), (1.20, .40, -.05), (1.42, .24, .12), (1.62, .07, .10)],
                 [.030, .024, .017, .008], stalk, 8)
    return body


def grapes():
    """A bunch of grapes on a table by a window."""
    for ripe, base in enumerate(RIPENESS):
        for seeded in (False, True):
            for variant in (0, 1):
                berry_skin("grape_skin%d%d%d.png" % (ripe, seeded, variant), base, seeded,
                           3 + ripe * 4 + seeded * 2 + variant)

    def skin(ripe, seeded, k):
        return material((1, 1, 1), phong=18, specular=.06, extra=[
            'texture_map "grape_skin%d%d%d.png"' % (ripe, seeded, k % 2), "subsurface .9 1 .55  .085  1.0"])

    body = bunch(skin, material((.28, .34, .055), phong=30, specular=.12,
                                extra=texture("noise", (.32, .38, .06), (.18, .15, .03), 9)))
    body += table(0, (.16, .075, .032), (.075, .034, .015), .18) + wall(-4.5, (.13, .135, .12))
    body += lamp((-2.6, 2.6, -3.2), 1.2, (7.0, 6.3, 4.6))      # the window, behind and to the left
    body += lamp((3.5, 3.5, 3.5), 1.5, (.60, .63, .72))
    save("grapes", body, what="Grapes on a table by the window.", background=(.05, .06, .075), aperture=.05,
         **GRAPE_VIEW)


def plate_drawing():
    """The grapes again from the same seat, drawn: a botanical plate made only of ink dots."""
    paper = (.93, .89, .80)

    def ink(seed, spacing=.012, hb=.43, hf=1.05, edge=True, ambient=.28):
        lines = ["ambient %g %g %g" % ((ambient,) * 3)] + (["edge_color .10 .07 .05"] if edge else [])
        return material((.9, .9, .9), phong=40, specular=.2, extra=lines + [
            "begin_stipple", "  spacing %g" % spacing, "  hb %g" % hb, "  hf %g" % hf, "  jitter 1", "  seed %d" % seed,
            "  ink_color .10 .07 .05", "  paper_color %s" % v(paper), "  paper_mix 0", "end_stipple"])

    body = bunch(lambda ripe, seeded, k: ink(1 + k % 5, hb=.36 + .07 * ripe), ink(7, .009, .66))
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
