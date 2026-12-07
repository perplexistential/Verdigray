#!/usr/bin/env python3
"""Fire and glowing smoke (begin_volume's `temperature`, src/volume.h): writes the models and the
scenes of docs/notes/fire.png.

  models/fire/log.obj, ember.obj, candle/*.obj   lathe-turned (tools/lathe.py)
  models/fire/wick.obj, wick_tip.obj             a curled tube
  scenes/fire_campfire.ray   (1) a campfire at dusk: a teepee of logs in a ring of stones, flames,
                                 dark smoke rising, the logs and the ground lit orange (metres)
  scenes/fire_candle.ray     (2) a candle in a dark room: flame, glowing wax, dark boards, a cup
                                 (centimetres)
  scenes/movie_candle.ray    the candle breathing and swaying, a seamless 2 s loop
                                 (tools/candle_gif.sh, docs/notes/candle.gif)
  scenes/movie_campfire.ray  the campfire, 4 s at 320 px: the ribbons rise and twist, the light
                             flickers; tools/fire_gif.sh
                             blends its two halves into a seamless 2 s loop (docs/notes/fire.gif)

Each flame is an emitting volume plus sphere lights at its core (`falloff D`) that light the scene
for it (`light_proxy`). The campfire's glow is a `temperature` field (a blackbody, hot at the bottom,
cooling as it rises); the candle's (mrt-56) is two smooth `teardrop` volumes with painted colour
ramps (the body with its dim inner cone, and the blue cup). The campfire (mrt-54) has two `flame_sheet` volumes (thin glowing ribbons and a
dimmer body), a bed of glowing coals, a second weak light in front of the logs, rough stones
(models/fire/rock*.obj) and a thin smoke volume above the flames.
Run from anywhere:  python3 scenes/make_fire.py     Render the sheet:  tools/fire_sheet.sh
"""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "tools"))
import lathe

mdir = os.path.join(here, "..", "models", "fire")
os.makedirs(os.path.join(mdir, "candle"), exist_ok=True)
# a log 0.7 m long, 7.5 cm in radius (along +y from 0): the bark up to 0.58 m, then its charred end,
#  which glows (ember.obj, the same profile on): an orange surface by the fire's light, which lights
#  it about 40x brighter than the ground. Not an `emission`: inside the flames, collisions right next
#  to an emitting surface sample it at d ~ 0 and the clamp turns them into a flat white patch
lathe.revolve([(0, 0), (0.06, 0.0), (0.075, 0.015), (0.077, 0.3), (0.074, 0.58), (0, 0.58)],
              os.path.join(mdir, "log.obj"), segments=40)
lathe.revolve([(0, 0.58), (0.074, 0.58), (0.072, 0.68), (0.055, 0.7), (0, 0.7)],
              os.path.join(mdir, "ember.obj"), segments=40)
# the candle (cm): a pillar of radius CR and height CH, its top melted into a shallow pool. The wax
# glows from within near the flame: the side is cut into thin rings, each with its own `emission`
CR, CH = 1.45, 4.6
NS = 90
# ring heights, finer at the top, up to where the rim starts (CH - 0.04). They used to run to CH with
#  the last one forced down to CH - 0.04: that ring was inside out and the two above the rim's start
#  lay almost on the rim, so the CPU and --gpu picked differently between them (a dark line on --gpu)
CSIDE = [(CH - 0.04) * (1 - (1 - i / float(NS)) ** 1.5) for i in range(NS + 1)]
for i in range(NS):
    lathe.revolve([(CR, CSIDE[i]), (CR, CSIDE[i + 1])], os.path.join(mdir, "candle", "side%02d.obj" % i), segments=96)
# the rim, rounded over, then the wall of the pool and its floor
lathe.revolve([(CR, CH - 0.04), (CR - 0.03, CH + 0.04), (CR - 0.09, CH + 0.08), (CR - 0.17, CH + 0.06)],
              os.path.join(mdir, "candle", "rim.obj"), segments=96)
lathe.revolve([(CR - 0.17, CH + 0.06), (CR - 0.30, CH - 0.09), (CR - 0.45, CH - 0.15)],
              os.path.join(mdir, "candle", "lip.obj"), segments=96)
lathe.revolve([(CR - 0.45, CH - 0.15), (0.45, CH - 0.17), (0, CH - 0.17)],
              os.path.join(mdir, "candle", "pool.obj"), segments=96)


def tube(path, pts, segments=12):
    """a round tube along the points (x, y, radius) in the z = 0 plane"""
    import math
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
    for i in range(len(pts) - 1):
        for k in range(segments):
            q = [i * segments + k, i * segments + (k + 1) % segments,
                 (i + 1) * segments + (k + 1) % segments, (i + 1) * segments + k]
            for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                a, b, c = (V[v] for v in t)
                e1, e2 = [b[j] - a[j] for j in range(3)], [c[j] - a[j] for j in range(3)]
                cr = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
                out = sum(cr[j] * sum(N[v][j] for v in t) for j in range(3))
                F.append(t if out > 0 else (t[0], t[2], t[1]))
    with open(path, "w") as f:
        f.write("".join("v %.5f %.5f %.5f\n" % v for v in V))
        f.write("".join("vn %.5f %.5f %.5f\n" % n for n in N))
        f.write("".join("f " + " ".join("%d//%d" % (v + 1, v + 1) for v in t) + "\n" for t in F))


# the wick: a black thread up out of the pool, curling over to one side; its last bit glows
WICK = [(0.00, CH - 0.2, .09), (-0.01, CH + 0.20, .085), (0.00, CH + 0.50, .082), (0.04, CH + 0.74, .080),
        (0.11, CH + 0.90, .078), (0.21, CH + 0.97, .074)]
tube(os.path.join(mdir, "wick.obj"), WICK)
tube(os.path.join(mdir, "wick_tip.obj"), [(0.21, CH + 0.97, .076), (0.30, CH + 0.95, .068), (0.35, CH + 0.91, .030)])


def frame(name, title, settings, scene, view, n=8, anim=""):
    return """# scenes/%s.ray: %s
# Written by scenes/make_fire.py (edit that, not this).
# Render (from the repo):  ./render.sh scenes/%s.ray out.png
begin_frame
%s
  integrator path
  tonemap agx
  denoise on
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
""" % (name, title, name, anim, settings, scene, view, n)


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
    """the campfire scene; anim: the flames' and smoke's noise offsets and the light's flicker
    are movie.py {expressions} of t (seconds), else their values at t = 0"""
    import math, random
    rng = random.Random(54)
    # the noise rises: offset y falls by (speed m/s) x scale x stretch_y; z drifts, so the
    #  ribbons fold into new shapes instead of just sliding up
    fire_off = "0 {-2.1*t} {0.45*t}" if anim else "0 0 0"
    inner_off = "3.1 {7.7-3.0*t} {1.9-0.4*t}" if anim else "3.1 7.7 1.9"
    smoke_off = "0 {-0.9*t} {0.15*t}" if anim else "0 0 0"
    # flicker: a few incommensurate sines (only in the movie; a still uses the mean)
    S = 9
    flick = "{%g*(1 + 0.10*sin(2*pi*3*t) + 0.06*sin(2*pi*5*t + 1.3) + 0.04*sin(2*pi*7*t + 0.4))}" % S if anim else "%g" % S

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
        emission %.2f %.3f %.3f""" % (0.10, 0.018, 0.002)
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
    # the coals: a bed of small glowing lumps under the flames
    coals = []
    for i in range(110):
        r = 0.30 * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        s = rng.uniform(0.012, 0.03)
        hot = rng.random() ** 2 * (1.2 - 2.5 * r)
        hot = max(0.0, hot)
        coals.append(mesh("rock%d.obj" % (i % 4), "      scale %.4f\n      rotate 0 %.1f 0\n      translate %.4f %.4f %.4f\n      smooth 0"
                          % (s, rng.uniform(0, 360), r * math.sin(a), s * 0.4, r * math.cos(a)),
                          """        color .035 .025 .02
        ambient .1 .1 .1
        phong 5
        specular 0
        emission %.3f %.3f %.4f""" % (1.1 * hot + 0.03, 0.15 * hot + 0.003, 0.006 * hot)))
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
    return frame("movie_campfire" if anim else "fire_campfire",
                 "a campfire at dusk: ribbons of flame, smoke, firelight on logs, stones and ground (begin_volume flame_sheet)", """
  max_bounces 6
  clamp_indirect 10
  exposure 1.0
  bloom 0.22
  bloom_radius 0.035
""", """
    background .24 .27 .40
    background2 .030 .062 .165

    # what is left of the daylight: a blue sky's light from above and behind
    begin_light
      direction -0.3 1 -0.6
      color .14 .22 .42
    end_light

    # the fire's light: a ball in the flames' hot core, blackbody 2000 K, falling off
    #  as 1 / d^2 (`color` S at 1 m), and next-event estimated from every surface and the smoke
    begin_light
      position 0 0.46 0
      radius 0.17
      blackbody 2050 %s
      falloff 1
      shadow_samples 2
      geometry off   # a stand-in, not a lamp: the old invisible light (mrt-86)
    end_light
    # the flames in front of the logs: a weaker light low on the camera's side
    begin_light
      position 0.04 0.30 0.40
      radius 0.12
      blackbody 1950 %g
      falloff 1
      shadow_samples 1
      geometry off   # a stand-in, not a lamp: the old invisible light (mrt-86)
    end_light

    # the ground: bare earth
%s
%s
%s
%s
    # the flames: thin glowing sheets (flame_sheet: near a level set of the noise), the noise
    #  drawn out upward (noise_stretch) so they stand as ribbons, folded by the turbulence;
    #  yellow-white low down, orange, red where they tear off at the top
    begin_volume
      box -0.42 0.07 -0.42  0.42 1.42 0.42
      density 40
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
      temperature 2400 1000
      temperature_noise 0.4
      emission 13 13 13
      light_proxy
    end_volume

    # the dimmer body of the fire behind the ribbons, low among the logs
    begin_volume
      box -0.24 0.05 -0.24  0.24 0.72 0.24
      density 16
      albedo 0 0 0
      density_noise 9 3 0.7
      noise_stretch 1 0.45 1
      flame_sheet 0.50 0.07 0.05
      density_threshold 0.22
      offset %s
      edge_falloff 1
      taper_top 0.5
      temperature 2100 1100
      temperature_noise 0.2
      emission 6 6 6
      light_proxy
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
""" % (flick, S * 0.13, ground(0, 40, """      begin_material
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
      end_material"""), "".join(logs), "".join(coals), "".join(stones), fire_off, inner_off, smoke_off), """    coi 0 0.62 0
    eye 0 1.2 2.85
    focal 1.1""", anim=anim_block)


write("fire_campfire", campfire(False))
write("movie_campfire", campfire(True).replace("xres 480", "xres 320"))  # the GIF's size

# ---------------------------------------------------------------- (2) candle
def wax(path, color, emit, extra=""):
    return mesh(path, "", """        color %.3f %.3f %.3f
        ambient .1 .1 .1
        phong 30
        specular .04
        emission %.4f %.4f %.4f%s""" % (color + emit + (extra,)))


def candle(anim):
    """the candle scene; anim: the flame breathes and sways and its light with it, as movie.py
    {expressions} with a 2 s period (so the loop closes), else at rest"""
    import math
    tall = "{%g*(1 + 0.025*sin(2*pi*t) + 0.012*sin(2*pi*2*t + 1.1))}" if anim else "%g"
    lean = "{0.035*sin(2*pi*0.5*t*2 + 0.7) + 0.015*sin(2*pi*1.5*t)} 0" if anim else "0.02 0"
    flick = (lambda c: "{%g*(1 + 0.035*sin(2*pi*t) + 0.015*sin(2*pi*3*t + 0.5))}" % c) if anim else (lambda c: "%g" % c)
    base = CH + 0.14                    # the flame's foot, a little over the pool

    parts = []
    # the side: light that got into the wax leaves it, strongest just under the flame
    for i in range(NS):
        depth = CH - 0.5 * (CSIDE[i] + CSIDE[i + 1])
        k = 0.66 * math.exp(-depth / 0.52) + 0.19 * math.exp(-depth / 1.9) + 0.008
        warm = math.exp(-depth / 1.2)
        parts.append(wax("candle/side%02d.obj" % i, (.30, .22, .13),
                         (k, k * (0.26 + 0.24 * warm), k * (0.040 + 0.080 * warm))))
    parts.append(wax("candle/rim.obj", (.26, .19, .10), (0.88, 0.46, 0.13)))
    parts.append(wax("candle/lip.obj", (.20, .14, .08), (0.52, 0.24, 0.056)))
    parts.append(wax("candle/pool.obj", (.17, .11, .05), (0.30, 0.125, 0.026),
                     "\n        reflectivity .06\n        gloss .15"))
    parts.append(mesh("wick.obj", "", """        color .012 .01 .01
        ambient .1 .1 .1
        phong 5
        specular 0"""))
    parts.append(mesh("wick_tip.obj", "", """        color .02 .01 .01
        ambient .1 .1 .1
        phong 5
        specular 0
        emission 4.5 0.85 0.07"""))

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

    # the flame's light: three small balls up the flame, so shadows get a soft edge
    lights = "".join("""    begin_light
      position 0 %g 0
      radius %g
      color %s %s %s
      falloff 10
      shadow_samples 2
      geometry off   # a stand-in, not a lamp: the old invisible light (mrt-86)
    end_light
""" % (base + dy, r, flick(s), flick(round(s * .62, 4)), flick(round(s * .28, 4)))
                     for dy, r, s in ((0.80, 0.45, 0.50), (1.50, 0.60, 0.85), (2.50, 0.60, 0.55)))

    def drop(y, r, h, body):
        return """    begin_volume
      teardrop 0 %g 0  %g %s
      sway %s
      albedo 0 0 0
%s
      light_proxy
    end_volume
""" % (y, r, tall % h, lean, body)

    flame = (
        # the bright body: dim and clear low down, white-yellow above, an orange-red point
        drop(base + 0.04, 0.43, 2.75, """      density 5.5
      edge_falloff 0.55
      inner_cone 0.80 0.52 0.96
      emission 17 17 17
      glow 0.00  .015 .006 .001
      glow 0.10  .07 .025 .004
      glow 0.22  .42 .20 .035
      glow 0.38  1.0 .66 .22
      glow 0.60  1.0 .70 .27
      glow 0.74  .72 .34 .060
      glow 0.87  .27 .062 .006
      glow 1.00  .10 .010 .001
      rim .80 .44 .17""") +
        # the blue cup hugging the base, round the wick
        drop(base - 0.05, 0.43, 2.3, """      density 7
      edge_falloff 0.25
      shell 0.24
      emission 1 1 1
      glow 0.00  .02 .15 1.0
      glow 0.13  .02 .12 .78
      glow 0.26  .005 .025 .15
      glow 0.33  0 0 0"""))

    return frame("movie_candle" if anim else "fire_candle",
                 "a candle in a dark room: a teardrop flame, glowing wax, dark wood (begin_volume teardrop)", """
  max_bounces 6
  clamp_indirect 10
  exposure 0.8
  bloom 0.24
  bloom_radius 0.06
""", """
    background .008 .006 .006
    background2 .004 .003 .004

    # the flame's light
%s
    # what the room gives back: a faint warm fill from high in front, softening the shadows
    begin_light
      position 0 13.5 1.5
      radius 4
      color .34 .21 .10
      falloff 10
      shadow_samples 3
      geometry off   # a stand-in, not a lamp: the old invisible light (mrt-86)
    end_light
    begin_light
      position 14 26 22
      radius 8
      color .11 .078 .058
      falloff 36
      shadow_samples 2
      geometry off   # a stand-in, not a lamp: the old invisible light (mrt-86)
    end_light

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
%s""" % (lights, "".join(table), "".join(parts), flame), """    coi -0.75 4.75 0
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
