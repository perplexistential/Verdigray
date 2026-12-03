#!/usr/bin/env python3
"""Writes the shader-ball scenes for the principled layers (plastic, clearcoat, sheen; src/principled.h):

  layered_1_matte_plastic.ray    rough plastic: diffuse under a broad GGX/Fresnel specular
  layered_2_soft_plastic.ray     glossy soft plastic, a toy's
  layered_3_car_paint.ray        red metallic base under a clearcoat
  layered_4_varnished_wood.ray   the wood solid texture as a rough plastic, under a clearcoat
  layered_5_velvet.ray           a dark diffuse with a Charlie sheen

One ball each, same camera and floor, lit only by the photo-studio HDRI of mrt-39 (`make fetch-hdri`), path
traced with AgX and the denoiser, so only the material differs. tools/layered_sheet.sh renders them and makes
docs/notes/layered-materials.png. Each material also has `ambient`/`phong`, so Whitted (which ignores the
layers) still shades it. Run from anywhere:  python3 scenes/make_layered.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIO = "../models/hdri/studio_small_09_2k.hdr"

WOOD = """        begin_texture wood
          offset 0.35 0 -0.2
          rings 9
          turbulence 0.35
          octaves 4
        end_texture"""

BALLS = [
    ("1_matte_plastic", "matte plastic", "plastic, roughness 0.6", """        color .18 .42 .78
        ambient .1 .1 .1
        phong 5
        plastic
        roughness 0.6"""),
    ("2_soft_plastic", "glossy soft plastic", "plastic, roughness 0.18", """        color .95 .62 .06
        ambient .1 .1 .1
        phong 40
        plastic
        roughness 0.18"""),
    ("3_car_paint", "red car paint", "metal F0 .85 .08 .06, rough 0.4 + clearcoat 1, 0.03", """        metal .85 .08 .06
        roughness 0.4
        clearcoat 1
        clearcoat_roughness 0.03"""),
    ("4_varnished_wood", "varnished wood", "wood texture, plastic rough 0.55 + clearcoat 1, 0.05", """        ambient .12 .12 .12
        phong 20
        plastic
        roughness 0.55
        clearcoat 1
        clearcoat_roughness 0.05
""" + WOOD),
    ("5_velvet", "velvet", "colour .22 .01 .05 + sheen 0.8, tint 0.9, rough 0.3", """        color .22 .01 .05
        ambient .1 .1 .1
        phong 5
        specular 0
        sheen 0.8
        sheen_tint 0.9
        sheen_roughness 0.3"""),
]

SCENE = """# scenes/layered_{key}.ray: {title} ({desc}), a principled layer (src/principled.h)
# under the photo-studio HDRI (Poly Haven studio_small_09, CC0). One of the five panels of
# docs/notes/layered-materials.png (tools/layered_sheet.sh).
# Written by scenes/make_layered.py; edit that, not this.
# Needs the map: make fetch-hdri.  Render: ./render.sh scenes/layered_{key}.ray out.png
begin_frame

  integrator path
  max_bounces 4
  clamp_indirect 10
  tonemap agx
  denoise on
  exposure 0.5
  environment {env}
  environment_rotate -100
  environment_intensity 1

  begin_scene
    background .62 .64 .68

    # floor: plain neutral grey
    begin_poly
      vertex -30 -1 -30
      vertex  30 -1 -30
      vertex  30 -1  30
      vertex -30 -1  30
      poly 3 2 1 0
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
        color .5 .5 .5
        ambient .12 .12 .12
        phong 5
        specular 0
      end_material
    end_poly

    # the ball: {title}
    begin_sphere
      position 0 0 0
      radius 1
      begin_material
{mat}
      end_material
    end_sphere

  end_scene

  begin_view
    coi    0 -0.1 0
    eye    0 1.1 4.6
    vwidth 1
    aspect 1
    xres   480
    focal  1.75
    up     0 1 0
    n      6
  end_view

end_frame
"""

for key, title, desc, mat in BALLS:
    path = os.path.join(HERE, f"layered_{key}.ray")
    with open(path, "w") as f:
        f.write(SCENE.format(key=key, title=title, desc=desc, env=STUDIO, mat=mat))
    print("wrote", path)
