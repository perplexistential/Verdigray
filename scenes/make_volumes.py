#!/usr/bin/env python3
"""Smoke, steam, clouds and light shafts (begin_volume in src/volume.h, spot_angle on lights, fog):
writes the cup models and the four scenes of docs/notes/volumes.png.

  models/volumes/cup.obj, tea.obj   a tea cup (tools/lathe.py), 1 = 10 cm: radius 0.42, 0.95 tall
  scenes/volumes_steam.ray    (1)  steam rising from a cup of tea, under the studio HDRI, back-lit
  scenes/volumes_cloud.ray    (2)  a cumulus puff (four noisy spheres) in the open sky, lit by a low sun
  scenes/volumes_shafts.ray   (3a) a hazy room; the sun comes in through a slatted window
  scenes/volumes_spot.ray     (3b) a spotlight's cone in haze on a dark stage (spot_angle, spot_falloff)

All path traced, AgX, denoised. The steam and the cloud need make fetch-hdri.
Run from anywhere:  python3 scenes/make_volumes.py     Render the sheet:  tools/volumes_sheet.sh
Animate: a volume's `offset` takes movie.py's {expressions}, e.g. `offset 0 {-0.6*t} 0` makes the
steam's noise drift upward over time t (seconds).
"""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "tools"))
import lathe

mdir = os.path.join(here, "..", "models", "volumes")
os.makedirs(mdir, exist_ok=True)
# the cup: walk the profile with the solid on the left (lathe.py): out along the foot, up the
# outside, over the rim, down the inside, back to the axis
lathe.revolve([(0, 0), (0.30, 0), (0.30, 0), (0.33, 0.04), (0.40, 0.45), (0.42, 0.95), (0.42, 0.95),
               (0.385, 0.95), (0.385, 0.95), (0.36, 0.45), (0.27, 0.10), (0, 0.10)],
              os.path.join(mdir, "cup.obj"), segments=96)
# the tea: a disc facing up just under the rim
lathe.revolve([(0.375, 0.80), (0, 0.80)], os.path.join(mdir, "tea.obj"), segments=96)


def quad_box(lo, hi):
    """vertex and poly lines of an axis-aligned box (for slats, window frames, walls)"""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)]
    return v, faces


def poly_block(boxes, mat, comment):
    lines = ["    # " + comment, "    begin_poly"]
    base = 0
    polys = []
    for lo, hi in boxes:
        v, faces = quad_box(lo, hi)
        lines += ["      vertex %.4f %.4f %.4f" % p for p in v]
        polys += ["      poly " + " ".join(str(base + i) for i in f) for f in faces]
        base += 8
    lines += polys
    lines += ["      transform 1 0 0 0", "                0 1 0 0", "                0 0 1 0",
              "                0 0 0 1", mat, "    end_poly", ""]
    return "\n".join(lines)


def matte(r, g, b):
    return """      begin_material
        color %.3f %.3f %.3f
        ambient .1 .1 .1
        phong 5
        specular 0
      end_material""" % (r, g, b)


def frame(name, title, settings, scene, view, n=8):
    return """# scenes/%s.ray: %s
# Written by scenes/make_volumes.py (edit that, not this).
# Render (from the repo):  ./render.sh scenes/%s.ray out.png
begin_frame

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
""" % (name, title, name, settings, scene, view, n)


def write(name, text):
    with open(os.path.join(here, name + ".ray"), "w") as f:
        f.write(text)


# ---------------------------------------------------------------- (1) steam
write("volumes_steam", frame("volumes_steam", "steam rising from a cup of tea (begin_volume)", """
  max_bounces 6
  exposure 0.3
  environment ../models/hdri/studio_small_09_2k.hdr
  environment_rotate -100
  environment_intensity 0.155
  environment_visible off
""", """
    background .02 .02 .025
    background2 .03 .03 .035

    # the back light the steam glows against (it scatters forward, g 0.45)
    begin_light
      direction -0.35 0.55 -1
      color 1.6 1.5 1.35
    end_light

    # the table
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
%s
    end_poly

    begin_mesh
      file "../models/volumes/cup.obj"
      begin_material
        color .92 .91 .88
        ambient .1 .1 .1
        phong 60
        specular .35
      end_material
    end_mesh
    begin_mesh
      file "../models/volumes/tea.obj"
      begin_material
        color .32 .14 .04
        ambient .1 .1 .1
        phong 120
        specular .6
      end_material
    end_mesh

    # the steam: a plume over the cup, narrow at the tea and spreading as it rises,
    #  thinning with height, broken into wisps by the noise and its threshold
    begin_volume
      box -1.0 0.6 -1.0  1.0 4.2 1.0
      density 20
      albedo .97 .97 .97
      g 0.45
      density_noise 2.4 5 1.3
      density_threshold 0.2
      offset 0 -1.3 0
      edge_falloff 0.8
      height_falloff 2.2
      taper 0.6
    end_volume
""" % matte(.30, .22, .16), """    coi 0 1.35 0
    eye 0 2.0 5.6
    focal 1.4"""))

# ---------------------------------------------------------------- (2) cloud
CLOUD = """    begin_volume
      sphere %s %s
      density 40
      albedo .99 .99 .99
      g 0.6
      density_noise 1.3 5 1.4
      density_threshold 0.3
      offset %s
      edge_falloff 0.55
    end_volume
"""
puffs = [("0 0 0", 1.5, "0 0 0"), ("-1.5 -0.35 0.2", 1.05, "5 1 2"),
         ("1.45 -0.4 -0.1", 1.1, "9 3 7"), ("0.3 0.95 -0.2", 1.0, "13 5 1")]
write("volumes_cloud", frame("volumes_cloud", "a cumulus puff lit by the sun (four noisy begin_volume spheres)", """
  max_bounces 12
  clamp_indirect 20
  exposure -0.6
  environment ../models/hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr
  environment_intensity 0.15
  environment_visible off
""", """
    background .62 .72 .88
    background2 .22 .42 .78

    # the sun, high, to the right and behind the cloud: the top and the right edge light up, the base is in shadow
    begin_light
      direction 0.45 0.85 -0.7
      color 2.4 2.2 1.9
    end_light

    # far-off ground, for a horizon
    begin_poly
      vertex -3000 -40 -3000
      vertex  3000 -40 -3000
      vertex  3000 -40  3000
      vertex -3000 -40  3000
      poly 3 2 1 0
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
%s
    end_poly

""" % matte(.20, .24, .14) + "".join(CLOUD % p for p in puffs), """    coi 0 0.1 0
    eye -0.8 -2.0 9.5
    focal 1.25"""))

# ---------------------------------------------------------------- (3a) shafts through slats
# a room 6 m wide (x), 3 m high, 7 m deep; the window in the left wall (x = -3), with slats
W, H, Z0, Z1 = 3.0, 3.0, -5.0, 2.0
t = 0.1
wz0, wz1, wy0, wy1 = -3.4, -1.2, 0.9, 2.5			# the window opening
walls = [((-W - t, -t, Z0 - t), (W + t, 0, Z1 + t)),	# floor
         ((-W - t, H, Z0 - t), (W + t, H + t, Z1 + t)),	# ceiling
         ((-W - t, 0, Z0 - t), (W + t, H, Z0)),			# back wall
         ((W, 0, Z0), (W + t, H, Z1)),					# right wall
         ((-W - t, 0, Z1), (W + t, H, Z1 + t)),			# front wall (behind the camera)
         # the left wall, around the window
         ((-W - t, 0, Z0), (-W, H, wz0)), ((-W - t, 0, wz1), (-W, H, Z1)),
         ((-W - t, 0, wz0), (-W, wy0, wz1)), ((-W - t, wy1, wz0), (-W, H, wz1))]
slats = [((-W - t, wy0, wz0 + k * 0.275), (-W, wy1, wz0 + k * 0.275 + 0.09)) for k in range(1, 8)]
write("volumes_shafts", frame("volumes_shafts", "sun through a slatted window into a hazy room (fog + slats)", """
  max_bounces 4
  clamp_indirect 3
  exposure 0.6
  fog density 0.22
  fog_color .95 .95 .95
  fog_g 0.65
""", """
    background .55 .7 .95
    background2 .55 .7 .95

    # the sun, low, from beyond the window
    begin_light
      direction -1 0.55 -0.35
      color 3.2 2.8 2.2
    end_light

""" + poly_block(walls, matte(.62, .58, .52), "the room: floor, ceiling and walls, a window hole in the left wall")
    + poly_block(slats, matte(.35, .25, .18), "the slats in the window"), """    coi -2 1.5 -2.6
    eye 2.6 1.1 1.2
    focal 0.75""", n=16))

# ---------------------------------------------------------------- (3b) spotlight in haze
write("volumes_spot", frame("volumes_spot", "a spotlight's cone in haze (spot_angle, spot_falloff)", """
  max_bounces 4
  clamp_indirect 3
  exposure 0.9
  fog density 0.16
  fog_g 0.4
""", """
    background .01 .01 .012

    # a spotlight overhead, a small sphere lamp aimed down and a little forward
    begin_light
      position 0.4 4.2 -0.6
      radius 0.06
      color 2.6 2.4 2.0
      spot_direction -0.08 -1 0.12
      spot_angle 22
      spot_falloff 4
      shadow_samples 4
      falloff 2.97
    end_light

    # the stage: a floor and a back wall (they hold the fog's box)
    begin_poly
      vertex -5 0 -4
      vertex  5 0 -4
      vertex  5 0  4
      vertex -5 0  4
      vertex -5 5 -4
      vertex  5 5 -4
      poly 3 2 1 0
      poly 0 1 5 4
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
%s
    end_poly

    begin_sphere
      position 0 0.6 0
      radius 0.6
      begin_material
        metal copper
        roughness 0.2
      end_material
    end_sphere
""" % matte(.45, .45, .47), """    coi 0 1.6 0
    eye 0 1.9 6.2
    focal 1.0""", n=16))

print("wrote models/volumes/cup.obj, tea.obj and scenes/volumes_{steam,cloud,shafts,spot}.ray")
