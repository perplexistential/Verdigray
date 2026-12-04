#!/usr/bin/env python3
"""Fire and glowing smoke (begin_volume's `temperature`, src/volume.h): writes the models and the
scenes of docs/notes/fire.png.

  models/fire/log.obj, ember.obj, candle.obj, wick.obj   lathe-turned (tools/lathe.py)
  scenes/fire_campfire.ray   (1) a campfire at dusk: a teepee of logs in a ring of stones, flames,
                                 dark smoke rising, the logs and the ground lit orange (metres)
  scenes/fire_candle.ray     (2) a candle flame on a dark table, lighting the wax, a cup and the
                                 table warmly (centimetres)
  scenes/movie_campfire.ray  the campfire, 4 s at 320 px: the ribbons rise and twist, the light
                             flickers; tools/fire_gif.sh
                             blends its two halves into a seamless 2 s loop (docs/notes/fire.gif)

Each flame is an emitting volume (temperature BASE TOP: a blackbody glow, hot at the bottom, cooling
as it rises) plus a sphere light at its core (`blackbody K S`, `falloff D`) that lights the scene for
it (`light_proxy`). The campfire (mrt-54) has two `flame_sheet` volumes (thin glowing ribbons and a
dimmer body), a bed of glowing coals, a second weak light in front of the logs, rough stones
(models/fire/rock*.obj) and a thin smoke volume above the flames.
Run from anywhere:  python3 scenes/make_fire.py     Render the sheet:  tools/fire_sheet.sh
"""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "tools"))
import lathe

mdir = os.path.join(here, "..", "models", "fire")
os.makedirs(mdir, exist_ok=True)
# a log 0.7 m long, 7.5 cm in radius (along +y from 0): the bark up to 0.58 m, then its charred end,
#  which glows (ember.obj, the same profile on): an orange surface by the fire's light, which lights
#  it about 40x brighter than the ground. Not an `emission`: inside the flames, collisions right next
#  to an emitting surface sample it at d ~ 0 and the clamp turns them into a flat white patch
lathe.revolve([(0, 0), (0.06, 0.0), (0.075, 0.015), (0.077, 0.3), (0.074, 0.58), (0, 0.58)],
              os.path.join(mdir, "log.obj"), segments=40)
lathe.revolve([(0, 0.58), (0.074, 0.58), (0.072, 0.68), (0.055, 0.7), (0, 0.7)],
              os.path.join(mdir, "ember.obj"), segments=40)
# a candle (cm): radius 1, 6 tall, its top melted into a shallow pool around the wick
lathe.revolve([(0, 0), (1.0, 0), (1.0, 0), (1.0, 6.0), (1.0, 6.0), (0.9, 6.0), (0.6, 5.85), (0.2, 5.8), (0, 5.8)],
              os.path.join(mdir, "candle.obj"), segments=96)
# the wick: a thin black thread, its tip curled over a little (not modelled: straight)
lathe.revolve([(0, 5.7), (0.05, 5.7), (0.05, 5.7), (0.045, 6.45), (0, 6.52)],
              os.path.join(mdir, "wick.obj"), segments=16)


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
    end_light
    # the flames in front of the logs: a weaker light low on the camera's side
    begin_light
      position 0.04 0.30 0.40
      radius 0.12
      blackbody 1950 %g
      falloff 1
      shadow_samples 1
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
write("fire_candle", frame("fire_candle", "a candle flame on a dark table, lighting the wax and the table (begin_volume temperature)", """
  max_bounces 6
  clamp_indirect 10
  exposure 0.6
  bloom 0.35
  bloom_radius 0.05
""", """
    background .004 .004 .006
    background2 .002 .002 .003

    # the flame's light: a small ball in its hot core, blackbody 1850 K, falling off as 1 / d^2
    #  (`color` S at 10 cm)
    begin_light
      position 0 7.5 0
      radius 0.25
      blackbody 2000 2.2
      falloff 10
      shadow_samples 2
    end_light

    # the table: oiled wood
%s
    # the candle: wax that light gets into (subsurface), with a black wick
    begin_mesh
      file "../models/fire/candle.obj"
      begin_material
        color .93 .87 .74
        ambient .1 .1 .1
        phong 30
        specular .15
        subsurface 1 .75 .5  0.6  0.8
      end_material
    end_mesh
    begin_mesh
      file "../models/fire/wick.obj"
      begin_material
        color .03 .03 .03
        ambient .1 .1 .1
        phong 5
        specular 0
      end_material
    end_mesh

    # a cup beside it (make_volumes.py's, 1 = 10 cm: x 7 here)
    begin_mesh
      file "../models/volumes/cup.obj"
      scale 7
      translate -6.5 0 -3
      begin_material
        color .90 .89 .86
        ambient .1 .1 .1
        phong 60
        specular .35
      end_material
    end_mesh

    # the flame: a still, laminar flame (little noise, no turbulence), narrow at the wick,
    #  hottest low in the middle, coming to a point where the heat runs out
    begin_volume
      box -0.6 6.5 -0.6  0.6 9.8 0.6
      density 12
      albedo .2 .2 .2
      density_noise 1.6 2 0
      offset 0 0 0
      edge_falloff 1
      taper 0.65
      temperature 2300 300
      temperature_noise 0.08
      emission 110 110 110
      light_proxy
    end_volume

    # the faint blue at the flame's base (burning gas, not a blackbody: a plain `emission`)
    begin_volume
      sphere 0 6.55 0  0.3
      density 10
      albedo 0 0 0
      edge_falloff 1
      emission .3 .7 3.2
    end_volume
""" % ground(0, 200, """      begin_material
        color .36 .21 .11
        ambient .1 .1 .1
        phong 40
        specular .12
        begin_texture wood
          axis x
          rings 5
          turbulence 0.4
          octaves 4
          scale 0.3
          offset 0 -12 0
          color_a .44 .30 .19
          color_b .34 .22 .13
        end_texture
      end_material"""), """    coi -1.5 4.0 0
    eye 1 10 19
    focal 1.0"""))
