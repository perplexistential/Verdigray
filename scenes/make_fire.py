#!/usr/bin/env python3
"""Fire and glowing smoke (begin_volume's `temperature`, src/volume.h): writes the models and the
scenes of docs/notes/fire.png.

  models/fire/log.obj, ember.obj, candle.obj, wick.obj   lathe-turned (tools/lathe.py)
  scenes/fire_campfire.ray   (1) a campfire at dusk: a teepee of logs in a ring of stones, flames,
                                 dark smoke rising, the logs and the ground lit orange (metres)
  scenes/fire_candle.ray     (2) a candle flame on a dark table, lighting the wax, a cup and the
                                 table warmly (centimetres)
  scenes/movie_campfire.ray  the campfire, 4 s: the flames lick and rise, the light flickers; tools/fire_gif.sh
                             blends its two halves into a seamless 2 s loop (docs/notes/fire.gif)

Each fire is one emitting volume (temperature BASE TOP: a blackbody glow, hot at the bottom, cooling
as it rises) plus a sphere light at its core (`blackbody K S`, `falloff D`) that lights the scene for
it (`light_proxy`). The campfire's smoke is a second, dark volume above the flames.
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
def campfire(anim):
    """the campfire scene; anim: the flames' and smoke's noise offsets and the light's flicker
    are movie.py {expressions} of t (seconds), else their values at t = 0"""
    import math
    fire_off = "0 {-1.9*t} {0.15*sin(2*pi*t)}" if anim else "0 0 0"
    smoke_off = "0 {-0.9*t} 0" if anim else "0 0 0"
    # flicker: a few incommensurate sines (only in the movie; a still uses the mean)
    flick = "{8*(1 + 0.10*sin(2*pi*3*t) + 0.06*sin(2*pi*5*t + 1.3) + 0.04*sin(2*pi*7*t + 0.4))}" if anim else "8"
    logs = []
    for i in range(5):
        az = 360.0 * i / 5 + 18
        a = math.radians(az)
        logs.append("""    begin_mesh
      file "../models/fire/log.obj"
      rotate 32 %.2f 0
      translate %.4f -0.01 %.4f
      begin_material
        color .16 .10 .06
        ambient .1 .1 .1
        phong 8
        specular .05
        begin_texture wood
          scale 14
          rings 2
          turbulence 0.8
          octaves 4
          offset %d 0 %d
          color_a .19 .12 .07
          color_b .06 .04 .03
        end_texture
      end_material
    end_mesh
    begin_mesh
      file "../models/fire/ember.obj"
      rotate 32 %.2f 0
      translate %.4f -0.01 %.4f
      begin_material
        color .55 .16 .03
        ambient .1 .1 .1
        phong 5
        specular 0
      end_material
    end_mesh
""" % (az + 180.0, 0.37 * math.sin(a), 0.37 * math.cos(a), i * 3, i * 5,
         az + 180.0, 0.37 * math.sin(a), 0.37 * math.cos(a)))
    stones = []
    for i in range(14):
        a = 2 * math.pi * i / 14
        r = 0.6 + 0.03 * math.sin(5 * i)
        rad = 0.07 + 0.015 * math.sin(3.7 * i)
        g = 0.36 + 0.06 * math.sin(2.3 * i)
        stones.append("""    begin_sphere
      position %.4f %.4f %.4f
      radius %.4f
      begin_material
        color %.3f %.3f %.3f
        ambient .1 .1 .1
        phong 20
        specular .08
      end_material
    end_sphere
""" % (r * math.cos(a), rad * 0.3, r * math.sin(a), rad, g, g * 0.96, g * 0.9))
    anim_block = """
  begin_animation
    duration 4
    fps 12
    seed 7
  end_animation
""" if anim else ""
    return frame("movie_campfire" if anim else "fire_campfire",
                 "a campfire at dusk: flames, glowing smoke, firelight on logs and ground (begin_volume temperature)", """
  max_bounces 6
  clamp_indirect 10
  exposure 1.5
""", """
    background .30 .22 .30
    background2 .03 .04 .11

    # what is left of the daylight: a dim blue sky from above and behind
    begin_light
      direction -0.3 1 -0.6
      color .07 .09 .17
    end_light

    # the fire's light: a ball the size of the flames' hot core, blackbody 1700 K, falling off
    #  as 1 / d^2 (`color` S at 1 m), and next-event estimated from every surface and the smoke
    begin_light
      position 0 0.38 0
      radius 0.16
      blackbody 1800 %s
      falloff 1
      shadow_samples 2
    end_light

    # the ground: bare earth
%s
%s
%s
    # the flames: hot (1900 K) at the logs, cooling to 500 K at the top of the box; the noise
    #  pushes tongues of flame up (temperature_noise) and its threshold breaks them apart
    begin_volume
      box -0.34 0.0 -0.34  0.34 1.0 0.34
      density 10
      albedo .25 .22 .2
      g 0.2
      density_noise 4.5 4 1.1
      density_threshold 0.12
      offset %s
      edge_falloff 1
      taper 0.15
      temperature 1950 500
      temperature_noise 0.3
      emission 14 14 14
      light_proxy
    end_volume

    # the smoke: dark (it absorbs more than it scatters), spreading and thinning as it rises,
    #  lit from inside by the fire's light
    begin_volume
      box -0.6 0.35 -0.6  0.6 3.2 0.6
      density 22
      albedo .8 .77 .74
      g 0.3
      density_noise 1.8 5 1.3
      density_threshold 0.25
      offset %s
      edge_falloff 0.8
      height_falloff 1.6
      taper 0.65
    end_volume
""" % (flick, ground(0, 40, """      begin_material
        color .24 .18 .13
        ambient .1 .1 .1
        phong 5
        specular 0
      end_material"""), "".join(logs), "".join(stones), fire_off, smoke_off), """    coi 0 0.8 0
    eye 0 1.15 3.1
    focal 1.1""", anim=anim_block)


write("fire_campfire", campfire(False))
write("movie_campfire", campfire(True))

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
