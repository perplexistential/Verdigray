#!/usr/bin/env python3
"""Surface relief demo (texture_map / normal_map in material.h, displace in mesh.h, bump in
procedural_texture.h): writes the two models and the six scenes of docs/notes/surface-relief.png.

  models/relief/panel.obj     a 2 x 2 square in x-y facing +z, UVs 0..1 over it
  models/relief/log.obj       an open cylinder, radius 0.45, 2.2 tall, standing on y = 0; u around, v up
  scenes/relief_brick_flat.ray      (1a) red brick, colour map only
  scenes/relief_brick_normal.ray    (1b) + normal map
  scenes/relief_brick_displace.ray  (1c) + displacement (tessellated at load) and the normal map
  scenes/relief_copper_plain.ray    (2a) polished copper, no bump (for comparison)
  scenes/relief_copper_hammered.ray (2b) the same copper with a procedural noise bump: hammered
  scenes/relief_bark.ray            (3)  bark on the cylinder: colour, normal map, displacement

Every scene: path traced, AgX, denoised, the studio HDRI dimmed as fill (make fetch-hdri) and one
hard directional light raking across the surface from the left. Textures: make fetch-textures.
Units: 1 = 1 m. Run from anywhere:  python3 scenes/make_surface_relief.py
Render the sheet:  tools/surface_relief_sheet.sh
"""
import math, os

here = os.path.dirname(os.path.abspath(__file__))
mdir = os.path.join(here, "..", "models", "relief")
os.makedirs(mdir, exist_ok=True)

# --- the panel: two triangles, counter-clockwise seen from +z ---
with open(os.path.join(mdir, "panel.obj"), "w") as f:
    f.write("# 2 x 2 panel in x-y facing +z, UVs 0..1; written by scenes/make_surface_relief.py\n")
    for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        f.write("v %d %d 0\n" % (x, y))
    for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
        f.write("vt %d %d\n" % (u, v))
    f.write("f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n")

# --- the log: N segments around, M rings up; the seam (u = 0 = 1) shares its positions ---
N, M, R, H = 96, 24, 0.45, 2.2
with open(os.path.join(mdir, "log.obj"), "w") as f:
    f.write("# open cylinder r %.2f h %.2f, u around (seam at -z), v up; written by scenes/make_surface_relief.py\n" % (R, H))
    for j in range(M + 1):
        for i in range(N):
            a = 2 * math.pi * i / N
            f.write("v %.6f %.6f %.6f\n" % (-R * math.sin(a), H * j / M, -R * math.cos(a)))
    for j in range(M + 1):
        for i in range(N + 1):
            f.write("vt %.6f %.6f\n" % (i / N, j / M))
    V = lambda i, j: j * N + (i % N) + 1
    T = lambda i, j: j * (N + 1) + i + 1
    for j in range(M):
        for i in range(N):
            # outward: u runs clockwise seen from above as x = -R sin a, z = -R cos a
            a, b, c, d = (V(i, j), T(i, j)), (V(i + 1, j), T(i + 1, j)), (V(i + 1, j + 1), T(i + 1, j + 1)), (V(i, j + 1), T(i, j + 1))
            f.write("f %d/%d %d/%d %d/%d\n" % (a + b + c))
            f.write("f %d/%d %d/%d %d/%d\n" % (a + c + d))

HEAD = """# scenes/%(name)s.ray: %(title)s
# Written by scenes/make_surface_relief.py (edit that, not this). Needs make fetch-hdri and make fetch-textures.
# Render (from the repo):  ./render.sh scenes/%(name)s.ray out.png
begin_frame

  integrator path
  max_bounces 4
  clamp_indirect 10
  tonemap agx
  exposure %(exposure)s
  environment ../models/hdri/studio_small_09_2k.hdr
  environment_rotate -100
  environment_intensity %(env)s
  environment_visible off
  denoise on

  begin_scene
    background .05 .05 .055
    background2 .05 .05 .055

    # the raking light: low, from the left, nearly along the surface
    begin_light
      direction %(light)s
      color %(lc)s
    end_light

    # floor
    begin_poly
      vertex -30 0 -30
      vertex  30 0 -30
      vertex  30 0  30
      vertex -30 0  30
      poly 3 2 1 0
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
        color .35 .35 .35
        ambient .1 .1 .1
        phong 5
        specular 0
      end_material
    end_poly
"""
TAIL = """
  end_scene

  begin_view
    coi %(coi)s
    eye %(eye)s
    vwidth 1
    aspect 1
    xres 560
    focal %(focal)s
    up 0 1 0
    n 8
  end_view

end_frame
"""

TEX = "../models/textures/"


def brick(extra_mesh, extra_mat):
    return """
    # a brick wall panel, 2 x 2 m, standing on the floor
    begin_mesh
      file "../models/relief/panel.obj"
      translate 0 1 0
%s      begin_material
        color .6 .3 .2
        ambient .1 .1 .1
        phong 5
        specular 0
        texture_map %sred_brick_03_diff_1k.png
%s      end_material
    end_mesh
""" % (extra_mesh, TEX, extra_mat)


COPPER = """
    # copper (metals.ray's), on a little plinth
    begin_sphere
      position 0 0.75 0
      radius 0.75
      begin_material
        metal copper
        roughness 0.12
%s      end_material
    end_sphere
"""
HAMMER = """        # hammered: blobby noise, only its slope used (bump); the colour is the metal's
        begin_texture noise
          scale 9
          octaves 2
          bump 0.35
        end_texture
"""

BARK = """
    # a log, bark texture: colour, normal map and displacement
    begin_mesh
      file "../models/relief/log.obj"
      displace %sbark_brown_02_disp_1k.png 0.05
      subdivide 3
      begin_material
        color .3 .2 .15
        ambient .1 .1 .1
        phong 5
        specular 0
        uv_scale 2 1.6
        texture_map %sbark_brown_02_diff_1k.png
        normal_map %sbark_brown_02_nor_gl_1k.png strength 1
      end_material
    end_mesh
""" % (TEX, TEX, TEX)

WALL_VIEW = dict(coi="0 1 0", eye="0.9 1.15 3.6", focal=1.65, light="-1 0.3 0.22", lc="5 4.8 4.4", env=0.08, exposure=0)
scenes = {
    "relief_brick_flat": ("surface relief (1a): brick panel, colour map only", brick("", ""), WALL_VIEW),
    "relief_brick_normal": ("surface relief (1b): brick panel, colour + normal map", brick(
        "", "        normal_map %sred_brick_03_nor_gl_1k.png strength 1\n" % TEX), WALL_VIEW),
    "relief_brick_displace": ("surface relief (1c): brick panel, displaced at load + normal map", brick(
        "      displace %sred_brick_03_disp_1k.png 0.1\n      subdivide 8\n" % TEX,
        "        normal_map %sred_brick_03_nor_gl_1k.png strength 1\n" % TEX), WALL_VIEW),
    "relief_copper_plain": ("surface relief (2a): polished copper, no bump", COPPER % "",
                            dict(coi="0 0.75 0", eye="0 1.3 4.2", focal=2.0, light="-1 0.35 0.3", lc="2.4 2.3 2.1", env=1, exposure=0)),
    "relief_copper_hammered": ("surface relief (2b): hammered copper (procedural noise bump)", COPPER % HAMMER,
                               dict(coi="0 0.75 0", eye="0 1.3 4.2", focal=2.0, light="-1 0.35 0.3", lc="2.4 2.3 2.1", env=1, exposure=0)),
    "relief_bark": ("surface relief (3): bark on a mesh (colour, normal map, displacement)", BARK,
                    dict(coi="0 1.1 0", eye="0 1.1 4.0", focal=1.6, light="-1 0.25 0.35", lc="5 4.8 4.4", env=0.08, exposure=0)),
}
for name, (title, body, view) in scenes.items():
    with open(os.path.join(here, name + ".ray"), "w") as f:
        f.write(HEAD % dict(name=name, title=title, **view) + body + TAIL % view)
    print("wrote scenes/%s.ray" % name)
