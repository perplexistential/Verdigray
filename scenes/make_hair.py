#!/usr/bin/env python3
"""Hair and fur (begin_hair in src/hair.h, the Chiang 2016 hair BSDF in src/hair_bsdf.h):
writes the three scenes of docs/notes/hair.png, all under the studio HDRI (make fetch-hdri).

  scenes/hair_furball.ray   (1) a fur ball: tens of thousands of short curly, clumped strands on a sphere
  scenes/hair_swatches.ray  (2) three hanging swatches, blonde, brown and black, by melanin only
  scenes/hair_rug.ray       (3) a shag rug: a patch of short coloured fibres (hair_color)

Path traced, AgX. Run from anywhere:  python3 scenes/make_hair.py
Render the sheet:  tools/hair_sheet.sh
"""
import os

here = os.path.dirname(os.path.abspath(__file__))

STUDIO = """  integrator path
  tonemap agx
  exposure %(exposure)s
  environment ../models/hdri/studio_small_09_2k.hdr
  environment_rotate %(rotate)s
  environment_intensity 1
  environment_visible off
"""


def frame(title, settings, scene, eye, coi, n=8, focal=1.4):
    return """# %s
# Written by scenes/make_hair.py (edit that, not this). Needs make fetch-hdri.
# Render (from the repo):  ./render.sh scenes/<this>.ray out.png
begin_frame

%s
  begin_scene
    background .05 .05 .06
    background2 .09 .09 .1

%s
  end_scene

  begin_view
    coi %s
    eye %s
    focal %s
    vwidth 1
    aspect 1
    xres 480
    up 0 1 0
    n %d
  end_view

end_frame
""" % (title, settings, scene, coi, eye, focal, n)


def floor(y, grey=0.35):
    return """    # floor
    begin_poly
      vertex -30 %(y)s -30
      vertex  30 %(y)s -30
      vertex  30 %(y)s  30
      vertex -30 %(y)s  30
      poly 3 2 1 0
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
        color %(g)s %(g)s %(g)s
        ambient .1 .1 .1
        phong 1
        specular 0
      end_material
    end_poly
""" % {"y": y, "g": grey}


def write(name, text):
    with open(os.path.join(here, name + ".ray"), "w") as f:
        f.write(text)


# (1) the fur ball: a dark core, 40000 strands grown on it (on_previous), curly and clumped
FUR_COUNT = 40000
write("hair_furball", frame(
    "scenes/hair_furball.ray: a fur ball (begin_hair on_previous: %d short curly strands on a sphere)" % FUR_COUNT,
    STUDIO % {"exposure": 0.6, "rotate": -100},
    floor(-1.45) + """
    # the core the fur grows from
    begin_sphere
      position 0 0 0
      radius 1
      begin_material
        color .3 .2 .12
        ambient .05 .05 .05
        phong 1
        specular 0
      end_material
    end_sphere

    begin_hair
      on_previous
      count %d
      length 0.42
      length_jitter 0.35
      root_width 0.014
      tip_width 0.002
      spread 0.35
      curl 0.035
      curl_turns 1.5
      clump 0.35
      clump_size 25
      gravity 0.15
      segments 8
      seed 7
      begin_material
        eumelanin 0.2
        pheomelanin 0.45
        hair_roughness 0.35
        hair_azimuthal_roughness 0.5
      end_material
    end_hair
""" % FUR_COUNT,
    eye="0 0.9 5.2", coi="0 -0.05 0"))


# (2) three swatches hanging from a bar: the same strands, only the melanin differs
SWATCH_COUNT = 6000
bar = """    # the bar they hang from (they leave it forward, and fall over in an arc: the
    #  bend is where the R and the coloured TRT highlights show up as bands)
    begin_poly
      vertex -2.0 1.25 -0.1
      vertex  2.0 1.25 -0.1
      vertex  2.0 1.45 -0.1
      vertex -2.0 1.45 -0.1
      vertex -2.0 1.25  0.1
      vertex  2.0 1.25  0.1
      vertex  2.0 1.45  0.1
      vertex -2.0 1.45  0.1
      poly 0 3 2 1
      poly 4 5 6 7
      poly 0 1 5 4
      poly 3 7 6 2
      poly 0 4 7 3
      poly 1 2 6 5
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
        color .08 .08 .09
        ambient .05 .05 .05
        phong 1
        specular 0
      end_material
    end_poly
"""
swatches = ""
for i, (label, eu, pheo) in enumerate([("blonde", 0.3, 0.0), ("brown", 1.3, 0.0), ("black", 8.0, 0.0)]):
    x0 = -1.75 + i * 1.25
    swatches += """
    # %(label)s: eumelanin %(eu)s
    begin_hair
      on_rect %(x0)s 1.25 0.06   1.0 0 0   0 0 -0.12
      direction 0 0.25 1
      gravity 2.4
      count %(n)d
      length 2.6
      length_jitter 0.06
      root_width 0.007
      tip_width 0.004
      spread 0.04
      curl 0.025
      curl_turns 3
      clump 0.25
      clump_size 60
      segments 14
      seed %(seed)d
      begin_material
        eumelanin %(eu)s
        pheomelanin %(pheo)s
        hair_roughness 0.25
        hair_azimuthal_roughness 0.3
      end_material
    end_hair
""" % {"label": label, "eu": eu, "pheo": pheo, "x0": x0, "n": SWATCH_COUNT, "seed": 11 + i}
write("hair_swatches", frame(
    "scenes/hair_swatches.ray: blonde, brown and black hair swatches (eumelanin 0.3, 1.3, 8): %d strands each" % SWATCH_COUNT,
    STUDIO % {"exposure": 0.6, "rotate": -40},
    bar + swatches, eye="0 0.7 6.8", coi="0 0.15 0.4"))


# (3) a shag rug: a patch of short fibres in a direct colour, on a floor
RUG_COUNT = 60000
write("hair_rug", frame(
    "scenes/hair_rug.ray: a shag rug (begin_hair on_rect, hair_color): %d short fibres" % RUG_COUNT,
    STUDIO % {"exposure": 0.6, "rotate": -100},
    floor(0, 0.45) + """
    # the rug's backing
    begin_poly
      vertex -1.5 0.002 -1.0
      vertex  1.5 0.002 -1.0
      vertex  1.5 0.002  1.0
      vertex -1.5 0.002  1.0
      poly 3 2 1 0
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
        color .3 .06 .05
        ambient .1 .1 .1
        phong 1
        specular 0
      end_material
    end_poly

    begin_hair
      on_rect -1.5 0.002 1.0   3.0 0 0   0 0 -2.0
      count %d
      length 0.16
      length_jitter 0.3
      root_width 0.012
      tip_width 0.004
      spread 0.45
      curl 0.015
      curl_turns 1
      clump 0.3
      clump_size 12
      gravity 0.4
      segments 6
      seed 3
      begin_material
        hair_color .55 .1 .08
        hair_roughness 0.45
        hair_azimuthal_roughness 0.6
      end_material
    end_hair
""" % RUG_COUNT, eye="0 2.4 3.8", coi="0 0 -0.1"))

print("wrote scenes/hair_furball.ray, hair_swatches.ray, hair_rug.ray")
