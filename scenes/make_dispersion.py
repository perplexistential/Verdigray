#!/usr/bin/env python3
"""Dispersion demo (src/spectrum.h): writes the models and the three scenes of docs/notes/dispersion.png.

  models/dispersion/prism.obj    an equilateral glass prism, 1.2 a side, 1.6 tall, standing on y = 0
  models/dispersion/gem.obj      a round brilliant cut (57 flat facets), girdle radius 1, table up
  scenes/dispersion_prism.ray    (1) a flint-glass prism on a pale table; one small hard lamp shines through a slit
                                 in a black card, and the caustic photon map lays the prism's rainbow fan on the table
  scenes/dispersion_gem.ray      (2) the gem under the studio HDRI (make fetch-hdri): fire
  scenes/caustics_wine_dispersion.ray  (3) scenes/caustics_wine.ray with dispersion on the glass and the wine

Units: 1 = 10 cm, y up. Run from anywhere:  python3 scenes/make_dispersion.py
Render the sheet:  tools/dispersion_sheet.sh
"""
import math, os, re

here = os.path.dirname(os.path.abspath(__file__))
mdir = os.path.join(here, "..", "models", "dispersion")
os.makedirs(mdir, exist_ok=True)


def write_obj(path, verts, tris, inside, note):
    """Flat triangles, each wound counter-clockwise seen from outside (outward normals, as begin_poly):
    a triangle whose normal points toward `inside` (a point inside the convex solid) is flipped."""
    with open(path, "w") as f:
        f.write("# %s\n# written by scenes/make_dispersion.py\n" % note)
        for v in verts:
            f.write("v %.6f %.6f %.6f\n" % v)
        for t in tris:
            a, b, c = (verts[i] for i in t)
            u = [b[k] - a[k] for k in range(3)]
            w = [c[k] - a[k] for k in range(3)]
            n = (u[1]*w[2] - u[2]*w[1], u[2]*w[0] - u[0]*w[2], u[0]*w[1] - u[1]*w[0])
            m = [(a[k] + b[k] + c[k]) / 3 - inside[k] for k in range(3)]
            if sum(n[k] * m[k] for k in range(3)) < 0:
                t = (t[0], t[2], t[1])
            f.write("f %d %d %d\n" % tuple(i + 1 for i in t))


# --- the prism: an equilateral triangle in x-z (one corner toward +z), extruded up y ---
S, H = 1.2, 1.6
R = S / math.sqrt(3)
corners = [(R * math.sin(math.radians(a)), R * math.cos(math.radians(a))) for a in (0, 120, 240)]
pv = [(x, 0.0, z) for x, z in corners] + [(x, H, z) for x, z in corners]
pt = [(0, 1, 2), (3, 4, 5)]
for i in range(3):
    j = (i + 1) % 3
    pt += [(i, j, j + 3), (i, j + 3, i + 3)]
write_obj(os.path.join(mdir, "prism.obj"), pv, pt, (0, H / 2, 0), "equilateral prism, side %.2f, height %.2f" % (S, H))

# --- the gem: a round brilliant (Tolkowsky's proportions): table 56% of the diameter, crown 34.5 deg,
#     pavilion 40.75 deg, a thin girdle. Triangulated so every facet is flat. ---
RT, CROWN, PAV, GIRDLE = 0.56, math.radians(34.5), math.radians(40.75), 0.03
hc = GIRDLE / 2 + (1 - RT) * math.tan(CROWN)          # table height
hp = -GIRDLE / 2 - 1.0 * math.tan(PAV)                # culet depth
gv = []
T = [len(gv) + k for k in range(8)]
gv += [(RT * math.cos(math.radians(45 * k)), hc, RT * math.sin(math.radians(45 * k))) for k in range(8)]
G = [len(gv) + j for j in range(16)]
gv += [(math.cos(math.radians(22.5 * j)), GIRDLE / 2, math.sin(math.radians(22.5 * j))) for j in range(16)]
B = [len(gv) + j for j in range(16)]
gv += [(math.cos(math.radians(22.5 * j)), -GIRDLE / 2, math.sin(math.radians(22.5 * j))) for j in range(16)]
RM = 0.45                                             # where the lower-girdle facets meet the pavilion mains
M = [len(gv) + k for k in range(8)]
hm = -GIRDLE / 2 - (1 - RM) * math.tan(PAV)
gv += [(RM * math.cos(math.radians(45 * k)), hm, RM * math.sin(math.radians(45 * k))) for k in range(8)]
C = len(gv)
gv.append((0.0, hp, 0.0))
gt = [(T[0], T[k], T[k + 1]) for k in range(1, 7)]   # the table
for k in range(8):
    k1 = (k + 1) % 8
    g0, g1, g2 = G[(2 * k - 1) % 16], G[2 * k], G[2 * k + 1]
    gt += [(T[k], g0, g1), (T[k], g1, g2), (T[k], g2, T[k1])]       # bezel and star facets
    b0, b1, b2 = B[(2 * k - 1) % 16], B[2 * k], B[2 * k + 1]
    gt += [(M[k], b0, b1), (M[k], b1, b2), (M[k], b2, M[k1]), (M[k], M[k1], C)]   # lower girdle, mains
for j in range(16):
    j1 = (j + 1) % 16
    gt += [(G[j], G[j1], B[j1]), (G[j], B[j1], B[j])]              # the girdle band
write_obj(os.path.join(mdir, "gem.obj"), gv, gt, (0, (hc + hp) / 2, 0), "round brilliant, girdle radius 1, table up")


def write(name, text):
    with open(os.path.join(here, name), "w") as f:
        f.write(text)
    print("wrote scenes/" + name)


TABLE = """    # pale matte table
    begin_poly
      vertex -80 0 -80
      vertex 80 0 -80
      vertex 80 0 80
      vertex -80 0 80
      poly 3 2 1 0
      transform 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1
      begin_material
        color .9 .88 .83
        ambient .1 .1 .1
        phong 4
        specular 0
      end_material
    end_poly
"""

# --- (1) the prism ---
# The lamp is low (15 degrees up) on the -x side; a black card at x = -2.5 lets it through a slit only, so the table
# past the card is in shadow except where the slit's beam runs to the prism and where the prism throws the light it
# bends: a rainbow fan. The prism is turned near its angle of minimum deviation.
LAMP_EL = math.radians(15)
lamp = (-12 * math.cos(LAMP_EL), 12 * math.sin(LAMP_EL), 0.0)
CARD_X, SLIT, CARD_H, SLIT_H = -2.5, 0.12, 5.0, 2.1


def card(z0, z1, y0, y1):
    # facing the lamp (-x) and the prism (+x): two faces, so it blocks from both sides
    return """    begin_poly
      vertex {x} {y0} {z0}
      vertex {x} {y0} {z1}
      vertex {x} {y1} {z1}
      vertex {x} {y1} {z0}
      poly 0 1 2 3
      poly 3 2 1 0
      transform 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1
      begin_material
        color .02 .02 .02
        ambient 0 0 0
        phong 4
        specular 0
      end_material
    end_poly
""".format(x=CARD_X, y0=y0, y1=y1, z0=z0, z1=z1)


write("dispersion_prism.ray", """# scenes/dispersion_prism.ray: dispersion, a glass prism throwing a rainbow fan onto a table.
# Written by scenes/make_dispersion.py (edit that, not this).
# A dense flint prism (SF11-like: refract_index 1.785, dispersion 25.7, the Abbe number) stands on a pale table. One
# small hard lamp, low on the left, shines through a vertical slit in a black card; the beam runs along the table into
# the prism, which bends it about 65 degrees and spreads it by wavelength (violet most) into a fan of colour. The fan
# is the caustic photon map (caustic_photons): photons through a dispersive glass each take one wavelength (src/spectrum.h).
# Path traced, AgX. Units: 1 = 10 cm, y up.
# Render (from scenes/):  ../mray < dispersion_prism.ray | magick - -flip out.png
begin_frame

  integrator path
  tonemap agx
  exposure 0

  caustic_photons 6000000
  caustic_k 60
  caustic_radius 0.04

  begin_scene
    background 0.28 0.28 0.29
    background2 0.32 0.32 0.33

    # the lamp: small and hard
    begin_light
      position {lx:.3f} {ly:.3f} {lz:.3f}
      radius 0.02
      shadow_samples 4
      color 1.0 0.97 0.92
      power 7651.16
    end_light

{table}
    # the black card and its slit (|z| < {slit}, up to y = {slit_h})
{card_l}{card_r}{card_t}
    # the prism (flint glass, faintly reflective)
    begin_mesh
      file "../models/dispersion/prism.obj"
      smooth 0
      rotate 0 {prot} 0
      # 1 mm above the table: a base on the table's plane is z-fighting (which of the
      #  two a ray finds is up to the BVH: Embree and OptiX choose differently)
      translate 0 0.001 0
      begin_material
        color .01 .01 .01
        ambient 0 0 0
        phong 300
        specular 1
        reflectivity .04 .04 .04
        refract_extinct .99 .99 .99
        refract_index 1.785
        dispersion 25.7
      end_material
    end_mesh

  end_scene

  begin_view
    coi 1.8 0.0 -2.2
    eye 7.0 11.0 4.5
    vwidth 1
    aspect 1.333
    xres 960
    focal 0.85
    up 0 1 0
    n 6
  end_view

end_frame
""".format(lx=lamp[0], ly=lamp[1], lz=lamp[2], table=TABLE, slit=SLIT, slit_h=SLIT_H,
           card_l=card(-8, -SLIT, 0, CARD_H), card_r=card(SLIT, 8, 0, CARD_H), card_t=card(-SLIT, SLIT, SLIT_H, CARD_H),
           prot=33))

# --- (2) the gem ---
write("dispersion_gem.ray", """# scenes/dispersion_gem.ray: dispersion, the fire of a cut gem under studio lights.
# Written by scenes/make_dispersion.py (edit that, not this).
# A round brilliant (models/dispersion/gem.obj, Tolkowsky's proportions), table up, tilted toward the camera, under
# the studio HDRI (make fetch-hdri). Light enters the crown, reflects off the pavilion's facets and leaves through the
# crown again, split by wavelength: the coloured flashes are the "fire". Diamond's index (2.42) with a lower Abbe number
# (20 against diamond's 55, about twice its spread) so the fire reads at this size; the map is hidden from the camera.
# Path traced, AgX. Render (from scenes/):  ../mray < dispersion_gem.ray | magick - -flip out.png
begin_frame

  integrator path
  tonemap agx
  exposure -1
  environment ../models/hdri/studio_small_09_2k.hdr
  environment_rotate 30
  environment_intensity 1.0
  environment_visible off

  begin_scene
    background 0.01 0.01 0.012
    background2 0.01 0.01 0.012

    begin_mesh
      file "../models/dispersion/gem.obj"
      smooth 0
      rotate -20 0 0
      begin_material
        color .01 .01 .01
        ambient 0 0 0
        phong 300
        specular 1
        refract_extinct 1 1 1
        refract_index 2.42
        dispersion 20
      end_material
    end_mesh

  end_scene

  begin_view
    coi 0 -0.1 0
    eye 0 3.9 3.0
    vwidth 1
    aspect 1.333
    xres 960
    focal 1.1
    up 0 1 0
    n 8
  end_view

end_frame
""")

# --- (3) the wine glass, dispersion on ---
src = open(os.path.join(here, "caustics_wine.ray")).read()
src = src.replace("# scenes/caustics_wine.ray: caustics, the light a glass of red wine focuses onto the table.",
                  "# scenes/caustics_wine_dispersion.ray: scenes/caustics_wine.ray with dispersion on (written by"
                  " scenes/make_dispersion.py).\n# The glass has Abbe number 45 (a lead glass, between window glass's 60 and dense"
                  " flint's 25), the wine water's 55:\n# the caustic's white rims take a subtle rainbow edge.\n#", 1)
src = re.sub(r"(refract_index 1\.5\n)", r"\1        dispersion 45\n", src, count=1)
src = re.sub(r"(refract_index 1\.34\n)", r"\1        dispersion 55\n", src, count=1)
# each photon through the glass carries one saturated wavelength, so an estimate needs more of them than a white map
#  to keep the caustic free of colour speckle: twice the photons and twice the photons per estimate
src = src.replace("caustic_photons 12000000", "caustic_photons 24000000").replace("caustic_k 100", "caustic_k 200")
assert src.count("dispersion 45") == 1 and src.count("dispersion 55") == 1 and src.count("caustic_k 200") == 1
write("caustics_wine_dispersion.ray", src)
