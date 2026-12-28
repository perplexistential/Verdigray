#!/usr/bin/env python3
"""Fire and glowing smoke (begin_volume's `temperature`, src/volume.h): writes the models and the
scenes of docs/notes/fire.png.

  models/fire/log.obj, ember.obj, candle/*.obj   lathe-turned (tools/lathe.py)
  models/fire/wick.obj, wick_tip.obj             a curled tube
  scenes/fire_campfire.ray   (1) a campfire at the end of dusk: a teepee of logs in a ring of
                                 stones, flames, smoke rising (metres)
  scenes/fire_candle.ray     (2) a candle in a dark room: flame, wax, dark boards, a cup
                                 (centimetres)
  scenes/movie_candle.ray    the candle breathing and swaying, a seamless 2 s loop
                                 (tools/candle_gif.sh, docs/notes/candle.gif)
  scenes/movie_campfire.ray  the campfire, 4 s at 320 px: the ribbons rise and twist, the light
                             flickers; tools/fire_gif.sh
                             blends its two halves into a seamless 2 s loop (docs/notes/fire.gif)

The light comes from the things that give it: the flames' soot, the embers and, for the campfire,
the dusk sky. No lamps, no painted glow, no bloom. Every number that sets how much light there is
comes from a measurement, cited where it is used, or says that it was not measured. Only the
camera's exposure is free. The shapes (noise, logs, stones, colours of things) are an artist's.
"2nd" after a source: read only through a later paper, a review or a search summary.
Run from anywhere:  python3 scenes/make_fire.py     Render the sheet:  tools/fire_sheet.sh
"""
import math, os, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "tools"))
import lathe

mdir = os.path.join(here, "..", "models", "fire")
os.makedirs(os.path.join(mdir, "candle"), exist_ok=True)

# ---------------------------------------------------------------- light, in physical units
# One unit of scene radiance is UNIT cd/m^2 (linear sRGB, so 0.2126 R + 0.7152 G + 0.0722 B = 1
#  is UNIT cd/m^2). Not 1: the renderer clips background colours at 1, and the dusk sky reaches
#  13 cd/m^2 in blue. The unit changes no light, the exposure takes it out again; but the adaptive
#  sampler's threshold (0.06) is in these units and is above mid grey here (0.047), so render these
#  stills with --sampling fixed.
UNIT = 20.0
# soot absorbs as K fv / lambda (Rayleigh limit; fv its volume fraction). K = 4.8 is what
#  K_planck = 1.27e3 fv T per metre gives (Pagni, Fire Safety Science 2, 1986, eq. 6)
SOOT_K = 4.8


def cie(l):
    """the CIE 1931 matching functions, the fit and the 1 nm steps of src/spectrum.h"""
    def g(mu, s1, s2):
        t = (l - mu) / (s1 if l < mu else s2)
        return math.exp(-0.5 * t * t)
    return (1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2),
            0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1),
            1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8))


CIE = [(360.5 + i, cie(360.5 + i)) for i in range(470)]


def planck(l, T):
    """spectral radiance of a black body, W/(m^2 sr m), l in nm (CODATA h, c, k)"""
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    return 2 * h * c * c / (l * 1e-9) ** 5 / math.expm1(h * c / (l * 1e-9 * k * T))


def light(spectrum):
    """(linear sRGB, luminance in cd/m^2) of a spectral radiance"""
    X, Y, Z = (683.0 * 1e-9 * sum(spectrum(l) * m[i] for l, m in CIE) for i in range(3))
    return ((3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z,
             0.0557 * X - 0.2040 * Y + 1.0570 * Z), Y)


def surface(T, emissivity):
    """the `emission` of a grey surface at T kelvin, in scene units"""
    rgb, _ = light(lambda l: planck(l, T))
    return tuple(max(0.0, emissivity * v / UNIT) for v in rgb)


def soot(T):
    """a flame of soot at T kelvin: (the volume's `emission`, the grey wavelength lambda_eff in m).
    The renderer's extinction is grey, so it takes the soot's absorption averaged over what the eye
    sees, K fv / lambda_eff, and `emission` carries the 1/lambda tilt: thin soot then has the right
    light and colour at T. volume.h multiplies `emission` by a black body's colour at T (largest
    channel 1), so that is divided out here; negative channels are outside sRGB, cut to 0."""
    bb, Y = light(lambda l: planck(l, T))
    tilted, Yt = light(lambda l: planck(l, T) * 600.0 / l)
    lam = 600e-9 * Y / Yt
    top = max(bb)
    return tuple(t * (Y / Yt) / UNIT / (b / top) if b > 0 and t > 0 else 0.0
                 for t, b in zip(tilted, bb)), lam


# char and embers: 750-1070 C, mean 930 C = 1203 K; emissivity x ash transmittance 0.73 (D. K. Kim,
#  PhD dissertation, Univ. of Maryland 2019, "Imaging pyrometry of smoldering wood embers": single
#  maple rods, not a campfire's bed). How the temperatures spread within the range: not measured
EMBER_LO, EMBER_MEAN, EMBER_HI, EMBER_E = 1023.0, 1203.0, 1343.0, 0.73
# a log 0.7 m long, 7.5 cm in radius (along +y from 0): the bark up to 0.58 m, then its charred end,
#  which glows (ember.obj, the same profile on) at the embers' measured temperature
lathe.revolve(lathe.rounded([(0, 0), (0.06, 0.0), (0.075, 0.015), (0.077, 0.3), (0.074, 0.58), (0.074, 0.58), (0, 0.58)]),
              os.path.join(mdir, "log.obj"), segments=40)
lathe.revolve(lathe.rounded([(0, 0.58), (0.074, 0.58), (0.074, 0.58), (0.072, 0.68), (0.055, 0.7), (0, 0.7)]),
              os.path.join(mdir, "ember.obj"), segments=40)
# the candle (cm): a pillar of radius CR and height CH, its top melted into a shallow pool
CR, CH = 1.45, 4.6
lathe.revolve([(CR, 0.0), (CR, CH - 0.04)], os.path.join(mdir, "candle", "side.obj"), segments=96)
# the rim, rounded over, then the wall of the pool and its floor
lathe.revolve(lathe.rounded([(CR, CH - 0.04), (CR - 0.03, CH + 0.04), (CR - 0.09, CH + 0.08), (CR - 0.17, CH + 0.06)]),
              os.path.join(mdir, "candle", "rim.obj"), segments=96)
lathe.revolve(lathe.rounded([(CR - 0.17, CH + 0.06), (CR - 0.30, CH - 0.09), (CR - 0.45, CH - 0.15)]),
              os.path.join(mdir, "candle", "lip.obj"), segments=96)
lathe.revolve([(CR - 0.45, CH - 0.15), (0.45, CH - 0.17), (0, CH - 0.17)],
              os.path.join(mdir, "candle", "pool.obj"), segments=96)


def tube(path, pts, segments=30, per=8):
    """a round tube along the points (x, y, radius) in the z = 0 plane, by a Catmull-Rom curve at `per` steps a span"""
    import math
    P = [pts[0]] + list(pts) + [pts[-1]]
    pts = [tuple(0.5 * (2 * b[j] + (c[j] - a[j]) * t + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t * t
                        + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t ** 3) for j in range(3))
           for a, b, c, d in zip(P, P[1:], P[2:], P[3:]) for t in (k / per for k in range(per))] + [pts[-1]]
    V, N, F = [], [], []
    for i, (x, y, r) in enumerate(pts):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
        tx, ty = b[0] - a[0], b[1] - a[1]
        l = math.hypot(tx, ty)
        ux, uy = ty / l, -tx / l                        # across the thread, in the plane
        for k in range(segments):
            c, s = math.cos(2 * math.pi * k / segments), math.sin(2 * math.pi * k / segments)
            V.append((x + r * c * ux, y + r * c * uy, r * s))
            N.append((c * ux, c * uy, s))
    S = [[0.0] * 3 for _ in V]
    for i in range(len(pts) - 1):
        for k in range(segments):
            q = [i * segments + k, i * segments + (k + 1) % segments,
                 (i + 1) * segments + (k + 1) % segments, (i + 1) * segments + k]
            for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                a, b, c = (V[v] for v in t)
                e1, e2 = [b[j] - a[j] for j in range(3)], [c[j] - a[j] for j in range(3)]
                cr = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
                out = sum(cr[j] * sum(N[v][j] for v in t) for j in range(3))
                w = 1 if out > 0 else -1
                F.append(t if w > 0 else (t[0], t[2], t[1]))
                for v in t:
                    for j in range(3):
                        S[v][j] += w * cr[j]
    # the mean of the faces round each point, by area: straight across the thread is wrong where it gets thinner or curls
    N = [tuple(c / math.hypot(*s) for c in s) for s in S]
    with open(path, "w") as f:
        f.write("".join("v %.5f %.5f %.5f\n" % v for v in V))
        f.write("".join("vn %.5f %.5f %.5f\n" % n for n in N))
        f.write("".join("f " + " ".join("%d//%d" % (v + 1, v + 1) for v in t) + "\n" for t in F))


# the wick: a black thread up out of the pool, curling over to one side; its last bit glows
WICK = [(0.00, CH - 0.2, .09), (-0.01, CH + 0.20, .085), (0.00, CH + 0.50, .082), (0.04, CH + 0.74, .080),
        (0.11, CH + 0.90, .078), (0.21, CH + 0.97, .074)]
tube(os.path.join(mdir, "wick.obj"), WICK)
tube(os.path.join(mdir, "wick_tip.obj"), [(0.21, CH + 0.97, .076), (0.30, CH + 0.95, .068), (0.35, CH + 0.91, .030)])


def camera(N, t, S):
    """the `exposure` of a camera at f/N, t seconds, ISO S: the luminance its meter puts on mid grey,
    12.5 N^2 / (t S) cd/m^2, is shown as linear 0.18 (12.5: the meter constant many makers use,
    inside ISO 2720's range; 2nd)"""
    return math.log2(0.18 * UNIT / (12.5 * N * N / (t * S)))


def frame(name, title, notes, settings, scene, view, n=8, anim=""):
    return """# scenes/%s.ray: %s
# Written by scenes/make_fire.py (edit that, not this).
%s# Render (from the repo):  ./render.sh scenes/%s.ray out.png
begin_frame
%s
  integrator path
  tonemap agx
%s
  begin_scene
%s
  end_scene

  begin_view
%s
    vwidth 1
    aspect 1
    xres 480
    up 0 1 0
    n %d
  end_view

end_frame
""" % (name, title, "".join("# %s\n" % l for l in notes.strip().split("\n")), name, anim, settings, scene, view, n)


def ground(y, half, mat):
    return """    begin_poly
      vertex -%g %g -%g
      vertex  %g %g -%g
      vertex  %g %g  %g
      vertex -%g %g  %g
      poly 3 2 1 0
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
%s
    end_poly
""" % (half, y, half, half, y, half, half, y, half, half, y, half, mat)


def write(name, text):
    with open(os.path.join(here, name + ".ray"), "w") as f:
        f.write(text)


# ---------------------------------------------------------------- (1) campfire
def rock(path, seed, sub=2):
    """a lumpy stone of radius about 1: a subdivided icosahedron pushed in and out"""
    import math, random
    rng = random.Random(seed)
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    v = [tuple(c / math.sqrt(1 + t * t) for c in p) for p in v]
    tri = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
           (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
           (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(sub):
        mid, out = {}, []
        def m(i, j):
            k = (min(i, j), max(i, j))
            if k not in mid:
                p = [(v[i][c] + v[j][c]) / 2 for c in range(3)]
                n = math.sqrt(sum(c * c for c in p))
                v.append(tuple(c / n for c in p))
                mid[k] = len(v) - 1
            return mid[k]
        for i, j, k in tri:
            a, b, c = m(i, j), m(j, k), m(k, i)
            out += [(i, a, c), (j, b, a), (k, c, b), (a, b, c)]
        tri = out
    bumps = [([rng.uniform(-1, 1) for _ in range(3)], rng.uniform(-0.3, 0.3)) for _ in range(9)]
    with open(path, "w") as f:
        for p in v:
            r = 1.0
            for d, h in bumps:
                n = math.sqrt(sum(c * c for c in d))
                r += h * max(0.0, sum(p[c] * d[c] / n for c in range(3))) ** 3
            r *= 1 + rng.uniform(-0.05, 0.05)
            f.write("v %.4f %.4f %.4f\n" % (p[0] * r, p[1] * r * 0.7, p[2] * r))
        for i, j, k in tri:
            f.write("f %d %d %d\n" % (i + 1, j + 1, k + 1))


for i in range(4):
    rock(os.path.join(mdir, "rock%d.obj" % i), 11 + i)


def mesh(path, body, mat):
    return """    begin_mesh
      file "../models/fire/%s"
%s
      begin_material
%s
      end_material
    end_mesh
""" % (path, body, mat)


def campfire(anim):
    """the campfire scene; anim: the flames' and smoke's noise offsets are movie.py {expressions}
    of t (seconds), else their values at t = 0"""
    import random
    rng = random.Random(54)
    # the noise rises: offset y falls by (speed m/s) x scale x stretch_y; z drifts, so the
    #  ribbons fold into new shapes instead of just sliding up
    # wood flames: 873-1303 K (Hagglund and Persson 1976, wood crib flames, 2nd: NBS report "The
    #  burning of wood and plastic cribs in an enclosure", table 6-8), used as they stand: the field's
    #  hot end and its cold end. Rendered, the whole fire gives 5.4 cd (mean of four sides, 1 m from
    #  its middle), inside the 4.5-46 lux that Hoare (J. Paleolithic Archaeology 3, 2020, 537) measured
    #  at 1 m from hearths larger than this fire (35 kg, 1 m across); at its low end, though, and
    #  nearly all of it from the embers: this noise holds most of the gas near the cold end, so the
    #  flames alone give 0.13 cd past the logs (0.56 cd with nothing in the way). How much gas is at
    #  which temperature is not measured
    T_BASE, T_TOP = 1303.0, 873.0
    emit, lam = soot(T_BASE)
    # their soot: volume fraction 0.6 ppm (Pagni 1986, 2nd). At 1100 K that is a Planck mean of 0.84 /m,
    #  Hagglund and Persson's 0.75-1.3. In visible light it absorbs kappa = K fv / lambda = 4.8 /m
    kappa = SOOT_K * 0.6e-6 / lam
    # kappa is the mean over the flame (a measured flame is its whole flickering envelope), so `density`,
    #  the most a sheet can have, is kappa over the noise's mean: Volume::sigmaT at 3e6 points of each
    #  box (narrowed by taper_top), mean sigma / density, mean of 8 times over the movie's 4 s, each
    #  volume at its own offsets (ribbons 0.0107-0.0252, body 0.045-0.140). The body keeps 0.4 of the
    #  ribbons' density (artist's). Change the boxes or the noise and these must be measured again
    s_rib, s_body, v_rib, v_body = 0.0184, 0.092, 0.1404, 0.0270
    d_rib = kappa * v_rib / (s_rib * v_rib + 0.4 * s_body * v_body)
    d_body = 0.4 * d_rib
    fire_off = "0 {-2.1*t} {0.45*t}" if anim else "0 0 0"
    inner_off = "3.1 {7.7-3.0*t} {1.9-0.4*t}" if anim else "3.1 7.7 1.9"
    smoke_off = "0 {-0.9*t} {0.15*t}" if anim else "0 0 0"

    def log(az, tilt, x, y, z, scale, i):
        body = "      scale %.3f\n      rotate %.2f %.2f 0\n      translate %.4f %.4f %.4f" % (scale, tilt, az, x, y, z)
        bark = """        color .22 .15 .10
        ambient .1 .1 .1
        phong 8
        specular .06
        begin_texture turbulence
          scale %g
          octaves 5
          offset %d 0 %d
          color_a .07 .045 .03
          color_b .34 .22 .13
        end_texture""" % (38, i * 3, i * 5)
        char = """        color .09 .05 .035
        ambient .1 .1 .1
        phong 5
        specular 0
        emission %.3f %.3f %.3f""" % surface(EMBER_MEAN, EMBER_E)
        return mesh("log.obj", body, bark) + mesh("ember.obj", body, char)

    logs = []
    # the teepee: seven logs leaning in on each other
    for i in range(7):
        az = 360.0 * i / 7 + 12 + rng.uniform(-9, 9)
        a = math.radians(az)
        r = 0.31 + rng.uniform(-0.03, 0.04)
        logs.append(log(az + 180, 33 + rng.uniform(-5, 6), r * math.sin(a), -0.01, r * math.cos(a),
                        rng.uniform(0.68, 0.86), i))
    # burnt-down logs lying across the coals
    for i, az in enumerate((52, 168, 291)):
        a = math.radians(az)
        r = 0.50
        logs.append(log(az + 180 + rng.uniform(-14, 14), 87, r * math.sin(a), 0.045, r * math.cos(a), 0.55, 7 + i))
    # the coals: a bed of small glowing lumps under the flames. How many, how big and how wide a bed:
    #  NOT measured, and most of the fire's light comes off their surface
    coals = []
    for i in range(110):
        r = 0.30 * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        s = rng.uniform(0.012, 0.03)
        T = rng.triangular(EMBER_LO, EMBER_HI, 3 * EMBER_MEAN - EMBER_LO - EMBER_HI)
        coals.append(mesh("rock%d.obj" % (i % 4), "      scale %.4f\n      rotate 0 %.1f 0\n      translate %.4f %.4f %.4f\n      smooth 0"
                          % (s, rng.uniform(0, 360), r * math.sin(a), s * 0.4, r * math.cos(a)),
                          """        color .035 .025 .02
        ambient .1 .1 .1
        phong 5
        specular 0
        emission %.3f %.3f %.4f""" % surface(T, EMBER_E)))
    stones = []
    for i in range(15):
        a = 2 * math.pi * i / 15 + rng.uniform(-0.06, 0.06)
        r = 0.61 + rng.uniform(-0.025, 0.035)
        rad = rng.uniform(0.075, 0.115)
        g = rng.uniform(0.30, 0.46)
        stones.append(mesh("rock%d.obj" % (i % 4), "      scale %.4f\n      rotate 0 %.1f 0\n      translate %.4f %.4f %.4f\n      smooth 0"
                           % (rad, rng.uniform(0, 360), r * math.cos(a), rad * 0.38, r * math.sin(a)),
                           """        color %.3f %.3f %.3f
        ambient .1 .1 .1
        phong 20
        specular .06""" % (g, g * 0.96, g * 0.9)))
    # pebbles strewn about
    for i in range(160):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.75, 2.3)
        rad = rng.uniform(0.008, 0.03)
        g = rng.uniform(0.22, 0.42)
        stones.append(mesh("rock%d.obj" % (i % 4), "      scale %.4f\n      rotate 0 %.1f 0\n      translate %.4f %.4f %.4f\n      smooth 0"
                           % (rad, rng.uniform(0, 360), r * math.cos(a), rad * 0.25, r * math.sin(a)),
                           """        color %.3f %.3f %.3f
        ambient .1 .1 .1
        phong 10
        specular .03""" % (g, g * 0.9, g * 0.8)))
    anim_block = """
  begin_animation
    duration 4
    fps 12
    seed 7
  end_animation
""" if anim else ""
    # the sky: 3.4 lux on level ground, the end of civil twilight under a clear sky (2nd: Wikipedia,
    #  "Lux"; which evening it is is the artist's). Its colour is not measured (kept from the old scene).
    #  The written colours are sRGB and the renderer lerps them by direction before decoding
    dec = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    enc = lambda v: v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
    low, high = (.24, .27, .40), (.030, .062, .165)

    def scaled(k):
        return [tuple(enc(k * dec(c)) for c in col) for col in (low, high)]

    def lux(k):
        a, b = scaled(k)
        E, m = 0.0, 400
        for i in range(m):
            mu = (i + 0.5) / m
            t = 0.5 * (1 + mu)
            r, g, bl = (dec(x * (1 - t) + y * t) for x, y in zip(a, b))
            E += 2 * math.pi * UNIT * (0.2126 * r + 0.7152 * g + 0.0722 * bl) * mu / m
        return E

    k0, k1 = 0.0, 1.0 / dec(max(low))
    assert lux(k1) > 3.4, "UNIT too small: the sky would be clipped"
    for _ in range(40):
        k = 0.5 * (k0 + k1)
        k0, k1 = (k, k1) if lux(k) < 3.4 else (k0, k)
    sky_low, sky_high = scaled(k0)

    notes = """
The flames' own soot, the embers and the dusk sky light this scene; nothing else does.
Flames: 873-1303 K and soot 0.6 ppm, measured in wood crib flames (second-hand; make_fire.py).
Flame size 0.75 x 0.6 m: NOT measured (Heskestad's flame height, 0.235 Q^0.4 - 1.02 D with Q in kW,
2nd, for about 80 kW, my estimate from a fuel burn).
Checked against Hoare, J. Paleolithic Archaeology 3 (2020) 537: 4.5-46 lux at 1 m, from hearths
larger (35 kg, 1 m across) than this fire. It renders 5.4 cd, mostly from the embers.
Embers and charred log ends: 1023-1343 K x 0.73, measured on single maple embers (Kim 2019).
How much ember there is (110 coals, 1.2-3 cm, within 0.30 m, and the log ends) is NOT measured, and
it sets most of the fire's light.
The smoke only scatters; its density and colour are NOT measured. 1 unit = 1 m, 1 radiance = %g cd/m^2.
Camera: f/2, 1/30 s, ISO 1600.""" % UNIT

    return frame("movie_campfire" if anim else "fire_campfire",
                 "a campfire at dusk: ribbons of flame, smoke, firelight on logs, stones and ground (begin_volume flame_sheet)",
                 notes, """
  exposure %.3f
""" % camera(2.0, 1.0 / 30, 1600), """
    background %.4f %.4f %.4f
    background2 %.4f %.4f %.4f

    # the ground: bare earth
%s
%s
%s
%s
    # the flames: thin glowing sheets (flame_sheet: near a level set of the noise), the noise
    #  drawn out upward (noise_stretch) so they stand as ribbons, folded by the turbulence;
    #  hottest low down, cooler where they tear off at the top
    begin_volume
      box -0.30 0.07 -0.30  0.30 0.82 0.30
      density %.1f
      albedo 0 0 0
      density_noise 7.4 2 0.85
      noise_stretch 1 0.33 1
      flame_sheet 0.58 0.045 0.004
      density_threshold 0.30
      offset %s
      edge_falloff 1
      height_falloff 0.75
      taper 0.05
      taper_top 0.60
      temperature %g %g
      temperature_noise 0.4
      emission %.4g %.4g %.4g
    end_volume

    # the dimmer body of the fire behind the ribbons, low among the logs
    begin_volume
      box -0.17 0.05 -0.17  0.17 0.45 0.17
      density %.1f
      albedo 0 0 0
      density_noise 9 3 0.7
      noise_stretch 1 0.45 1
      flame_sheet 0.50 0.07 0.05
      density_threshold 0.22
      offset %s
      edge_falloff 1
      taper_top 0.5
      temperature %g %g
      temperature_noise 0.2
      emission %.4g %.4g %.4g
    end_volume

    # the smoke: thin, grey, drifting up from above the flames, lit by the fire
    begin_volume
      box -0.55 0.95 -0.55  0.65 2.9 0.55
      density 14
      albedo .82 .81 .82
      g 0.3
      density_noise 3 5 1.3
      noise_stretch 1 0.6 1
      density_threshold 0.28
      offset %s
      edge_falloff 0.9
      height_falloff 0.9
      taper 0.7
    end_volume
""" % ((sky_low + sky_high + (ground(0, 40, """      begin_material
        color .34 .25 .17
        ambient .1 .1 .1
        phong 5
        specular 0
        begin_texture noise
          scale 7
          octaves 5
          color_a .40 .29 .19
          color_b .20 .15 .11
        end_texture
      end_material"""), "".join(logs), "".join(coals), "".join(stones), d_rib, fire_off, T_BASE, T_TOP) +
        emit + (d_body, inner_off, T_BASE, T_TOP) + emit + (smoke_off,))), """    coi 0 0.45 0
    eye 0 1.2 2.85
    focal 1.1""", anim=anim_block)


write("fire_campfire", campfire(False))
write("movie_campfire", campfire(True).replace("xres 480", "xres 320"))  # the GIF's size

# ---------------------------------------------------------------- (2) candle
def wax(path, color, extra=""):
    return mesh(path, "", """        color %.3f %.3f %.3f
        ambient .1 .1 .1
        phong 30
        specular .04%s""" % (color + (extra,)))


def teardrop_volume(R, H, edge, cone_r, cone_h, cone_dim, m=600):
    """the integral of sigma_t / density over an upright teardrop (volume.cc's field): cm^3"""
    smooth = lambda x: min(max(x, 0.0), 1.0) ** 2 * (3 - 2 * min(max(x, 0.0), 1.0))

    def width(h):
        if h <= 0.0 or h >= 1.0:
            return 0.0
        if h < 0.26:
            return math.sqrt(1 - (1 - h / 0.26) ** 2)
        return (1 - ((h - 0.26) / 0.74) ** 2) ** 1.15
    V = 0.0
    for i in range(m):
        h = (i + 0.5) / m
        w = R * width(h)
        wi = R * cone_r * width(h / cone_h)
        for j in range(m // 4):
            r = w * (j + 0.5) / (m // 4)
            e = smooth((1 - r / w) / edge)
            if r < wi:
                e *= 1 - cone_dim * smooth((1 - r / wi) / 0.5)
            V += e * 2 * math.pi * r * w / (m // 4) * H / m
    return V


def candle(anim):
    """the candle scene; anim: the flame breathes and sways and its light with it, as movie.py
    {expressions} with a 2 s period (so the loop closes), else at rest"""
    tall = "{%g*(1 + 0.025*sin(2*pi*t) + 0.012*sin(2*pi*2*t + 1.1))}" if anim else "%g"
    lean = "{0.035*sin(2*pi*0.5*t*2 + 0.7) + 0.015*sin(2*pi*1.5*t)} 0" if anim else "0.02 0"
    base = CH + 0.14                    # the flame's foot, a little over the pool

    # the flame: 42 mm from the wax pool to its tip (Hamins, Bundy and Dillon, J. Fire Prot. Eng. 15,
    #  2005, a 21 mm paraffin taper); width 0.86 cm, within the 4-12 mm of Sunderland et al., Proc.
    #  Combust. Inst. 33 (2011) 2489
    half, height = 0.43, CH - 0.17 + 4.2 - (base + 0.04)
    # its soot at 1700 K, a choice within the range from the 1673 K maximum of a candle flame (Hamins
    #  table 1, 2nd) to 2000-2200 K (Thomsen et al. 2017, 2nd): taken at the low end because only there
    #  is the colour the measured one, so the colour below is not an independent check
    T = 1700.0
    emit, lam = soot(T)
    # how much soot: NOT measured for a candle (none found at source). It is what gives 1.5 cd, within
    #  the 1.0-2.2 cd measured by Jou et al., Build. Environ. 2019 (abstract). Thin soot gives
    #  integral(kappa x luminance of a black body) dV candela; this flame absorbs some of its own light,
    #  so it was rendered and the soot raised until it gives the 1.5 cd (SELF, the share that gets out).
    #  Rendered colour CIE (0.540, 0.409); measured (0.55, 0.41) (Jou). What it radiates in all,
    #  about 16 W, is near Hamins' 13 W (0.17 of 77 W), which was not used to set it
    candela_per_kappa_cm3 = light(lambda l: planck(l, T))[1] * 1e-4        # kappa per cm, V in cm^3
    shape = teardrop_volume(half, height, 0.55, 0.80, 0.52, 0.96)
    SELF = 0.875
    density = 1.5 / SELF / candela_per_kappa_cm3 / shape   # per cm, the soot's absorption where e = 1

    parts = []
    # the wax: lit by the flame like any other surface
    parts.append(wax("candle/side.obj", (.30, .22, .13)))
    parts.append(wax("candle/rim.obj", (.26, .19, .10)))
    parts.append(wax("candle/lip.obj", (.20, .14, .08)))
    parts.append(wax("candle/pool.obj", (.17, .11, .05)))
    parts.append(mesh("wick.obj", "", """        color .012 .01 .01
        ambient .1 .1 .1
        phong 5
        specular 0"""))
    parts.append(mesh("wick_tip.obj", "", """        color .02 .01 .01
        ambient .1 .1 .1
        phong 5
        specular 0
        emission %.3f %.3f %.3f""" % surface(EMBER_MEAN, EMBER_E)))

    # the table: dark boards running left to right, with a thin black gap between them
    table = [ground(-0.06, 200, """      begin_material
        color .02 .012 .008
        ambient .1 .1 .1
        phong 5
        specular 0
      end_material""")]
    width = 7.0
    for i in range(-9, 6):
        z0 = i * width + 2.6
        tone = (1.0, 0.86, 1.10, 0.93, 1.04)[i % 5]
        mat = """      begin_material
        color .36 .23 .14
        ambient .1 .1 .1
        phong 30
        specular .035
        begin_texture wood
          axis x
          rings 3.2
          turbulence 0.38
          octaves 5
          scale 0.42
          offset %.1f %.1f %.1f
          ramp 0.00 %.3f %.3f %.3f
          ramp 0.45 %.3f %.3f %.3f
          ramp 0.80 %.3f %.3f %.3f
          ramp 0.93 %.3f %.3f %.3f
          ramp 1.00 %.3f %.3f %.3f
        end_texture
      end_material""" % ((i * 7.3, -2.0 - (i % 3), -0.42 * (z0 + width / 2) + 0.4 * (i % 4),) +
                         tuple(min(1.0, tone * v) for v in (.39, .28, .19, .34, .24, .16, .28, .20, .13,
                                                            .19, .13, .09, .39, .28, .19)))
        table.append("""    begin_poly
      vertex -200 0 %g
      vertex  200 0 %g
      vertex  200 0 %g
      vertex -200 0 %g
      poly 3 2 1 0
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
%s
    end_poly
""" % (z0 + 0.09, z0 + 0.09, z0 + width, z0 + width, mat))

    flame = """    begin_volume
      teardrop 0 %g 0  %g %s
      sway %s
      albedo 0 0 0
      density %.4f
      edge_falloff 0.55
      inner_cone 0.80 0.52 0.96
      temperature %g %g
      temperature_noise 0
      emission %.4g %.4g %.4g
    end_volume
""" % ((base + 0.04, half, tall % height, lean, density, T, T) + emit)

    notes = """
Only the candle flame and its glowing wick tip light this scene. No room light: there are no walls.
Flame: 42 mm from the pool (Hamins 2005), soot at 1700 K (chosen in the measured range for the
measured colour). Its amount is NOT measured: it is what gives 1.5 cd (measured 1.0-2.2 cd,
Jou 2019); make_fire.py has the sources and checks.
The wick tip: char's measured ember temperature, NOT measured for a wick.
The blue base of the flame is real, left out because no measured value was found.
The glow inside the wax is real and not in this scene: its wax is a plain surface. The renderer can
do it (`subsurface`).
1 unit = 1 cm, 1 radiance = %g cd/m^2. Camera: f/2, 1/30 s, ISO 1600.""" % UNIT

    return frame("movie_candle" if anim else "fire_candle",
                 "a candle in a dark room: a teardrop flame, wax, dark wood (begin_volume teardrop)", notes, """
  exposure %.3f
""" % camera(2.0, 1.0 / 30, 1600), """
    background 0 0 0

    # the table
%s
    # the candle and its wick
%s
    # a stoneware cup, further back in the dark
    begin_mesh
      file "../models/volumes/cup.obj"
      scale 6
      translate -6.8 0 -8
      begin_material
        color .20 .17 .16
        ambient .1 .1 .1
        phong 60
        specular .12
      end_material
    end_mesh

    # the flame
%s""" % ("".join(table), "".join(parts), flame), """    coi -0.75 4.75 0
    eye 0.6 10.3 17.5
    focal 1.38""", n=10 if anim else 16, anim="""
  begin_animation
    duration 2
    fps 12
    seed 7
  end_animation
""" if anim else "")


write("fire_candle", candle(False))
write("movie_candle", candle(True))
