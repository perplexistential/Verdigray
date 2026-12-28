#!/usr/bin/env python3
"""Thin-film iridescence (thin_film, thin_film_noise, thin_walled in src/thin_film.h; the
Belcour & Barla 2017 Airy Fresnel): writes the three scenes of docs/notes/iridescence.png,
under the studio HDRI, the bubbles under the sky HDRI (make fetch-hdri).

  scenes/iridescence_bubbles.ray   (1) soap bubbles against the sky HDRI: thin-walled spheres, a swirling 1.33 film
  scenes/iridescence_oil.ray       (2) an oil slick on a dark wet floor, tempered steel, anodised titanium
  scenes/iridescence_coat.ray      (3) a film on the clearcoat: chameleon car paint, a beetle shell

Path traced, AgX. Run from anywhere:  python3 scenes/make_iridescence.py
Render the sheet:  tools/iridescence_sheet.sh
"""
import os

here = os.path.dirname(os.path.abspath(__file__))

STUDIO = """  integrator path
  tonemap agx
  exposure %(exposure)s
  environment ../models/hdri/studio_small_09_2k.hdr
  environment_rotate %(rotate)s
  environment_intensity 1
  environment_visible %(visible)s
"""


def frame(title, settings, scene, eye, coi, bg=".05 .05 .06", bg2=".09 .09 .1", n=8, focal=1.4):
    return """# %s
# Written by scenes/make_iridescence.py (edit that, not this). Needs make fetch-hdri.
# Render (from the repo):  ./render.sh scenes/<this>.ray out.png
begin_frame

%s
  begin_scene
    background %s
    background2 %s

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
""" % (title, settings, bg, bg2, scene, coi, eye, focal, n)


def quad(x0, x1, y, z0, z1, material, label):
    return """    # %(label)s
    begin_poly
      vertex %(x0)s %(y)s %(z0)s
      vertex %(x1)s %(y)s %(z0)s
      vertex %(x1)s %(y)s %(z1)s
      vertex %(x0)s %(y)s %(z1)s
      poly 3 2 1 0
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
%(m)s
      end_material
    end_poly
""" % {"x0": x0, "x1": x1, "y": y, "z0": z0, "z1": z1, "m": material, "label": label}


def sphere(pos, r, material, label):
    return """    # %(label)s
    begin_sphere
      position %(pos)s
      radius %(r)s
      begin_material
%(m)s
      end_material
    end_sphere
""" % {"pos": pos, "r": r, "m": material, "label": label}


def panel(x0, x1, y0, y1, z, emission, label, back=False):
    """a glowing softbox: a vertical rectangle at z, facing +z (toward the camera);
    back: facing -z (a softbox behind the camera, lighting the scene's front)"""
    return """    # %(label)s
    begin_poly
      vertex %(x0)s %(y0)s %(z)s
      vertex %(x1)s %(y0)s %(z)s
      vertex %(x1)s %(y1)s %(z)s
      vertex %(x0)s %(y1)s %(z)s
      poly 0 1 2 3
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
        color 0 0 0
        ambient 0 0 0
        phong 1
        specular 0
        emission %(e)s %(e)s %(e)s
      end_material
    end_poly
""" % {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "z": z, "e": emission, "label": label,
       } if not back else panel(x0, x1, y0, y1, z, emission, label).replace("poly 0 1 2 3", "poly 3 2 1 0")


def ceiling(x0, x1, y, z0, z1, emission, label):
    """a glowing softbox overhead, facing down"""
    return quad(x0, x1, y, z0, z1, """        color 0 0 0
        ambient 0 0 0
        phong 1
        specular 0
        emission %s %s %s""" % (emission, emission, emission), label).replace("poly 3 2 1 0", "poly 0 1 2 3")


def write(name, text):
    with open(os.path.join(here, name + ".ray"), "w") as f:
        f.write(text)


MATTE = """        color %(g)s
        ambient .1 .1 .1
        phong 1
        specular 0"""

# (1) soap bubbles: one sphere each, thin-walled, the sheet is a ~400 nm water film whose
#  thickness swirls (thin_film_noise), each at another scale and seed point
BUBBLE = """        color 1 1 1
        ambient 0 0 0
        phong 300
        specular 0
        refract_index 1.33
        refract_extinct 0 0 0
        thin_walled on
        thin_film %(d)s 1.33
        thin_film_noise %(s)s %(a)s"""
bubbles = [("-0.55 0.35 0.3", 0.95, 420, 1.3, 0.65),
           ("1.05 1.05 -0.6", 0.6, 520, 2.0, 0.6),
           ("0.95 -0.35 0.9", 0.38, 350, 2.4, 0.7),
           ("-1.35 1.35 -1.2", 0.42, 600, 1.8, 0.6)]
# Real bubble photos are bright: the partly cloudy sky HDRI (kloofendal, CC0) is the
#  visible backdrop, and a big softbox behind the camera puts a window in each bubble,
#  so the swirls read as colour over light. No floor: they float in the sky.
# The sun is mirrored in every wall, images far smaller than a pixel: `bloom eye` spreads each into a soft glow, as an eye does.
SKY = STUDIO.replace("studio_small_09_2k.hdr", "kloofendal_48d_partly_cloudy_puresky_2k.hdr")
scene1 = panel(-5, 5, -2, 5, 7.5, 2.5, "a softbox behind the camera: a window in each bubble", back=True)
for i, (pos, r, d, s, a) in enumerate(bubbles):
    scene1 += sphere(pos, r, BUBBLE % {"d": d, "s": s, "a": a}, "bubble %d: %s nm film" % (i + 1, d))
write("iridescence_bubbles", frame(
    "scenes/iridescence_bubbles.ray: soap bubbles against the sky (thin_walled on, thin_film 350-600 1.33, thin_film_noise)",
    SKY % {"exposure": -0.3, "rotate": 40, "visible": "on"} + "  bloom eye\n",
    scene1, eye="0 -0.4 5.4", coi="0 0.45 0"))

# (2) an oil slick: a ~450 nm oil film (1.47) on a dark wet patch (water, plastic_ior 1.33),
#  on a dull floor; and two balls of metal under a thin oxide film: tempered steel (iron
#  oxide, n 2.6, 15 - 65 nm: straw, bronze, purple, blue, as a blade's temper colours)
#  and anodised titanium (titanium dioxide, n 2.5, 55 nm: an even blue). A white
#  softbox wall behind gives the wet floor something bright to reflect.
OIL = """        color .015 .015 .018
        plastic
        plastic_ior 1.33
        roughness 0.04
        thin_film 450 1.47
        thin_film_noise 0.55 0.75"""
STEEL = """        metal iron
        roughness 0.18
        thin_film 40 2.6
        thin_film_noise 0.7 0.6"""
TITANIUM = """        metal .62 .58 .55
        roughness 0.12
        thin_film 55 2.5"""
scene2 = quad(-30, 30, -1.0, -30, 30, MATTE % {"g": ".22 .21 .2"}, "a concrete-grey floor")
scene2 += quad(-3.2, 3.2, -0.995, -2.6, 2.4, OIL, "the wet patch with an oil slick on it")
scene2 += panel(-9, 9, -1, 7, -7, 1.6, "a white softbox wall behind")
scene2 += panel(-7, 7, -1, 8, 6.5, 1.6, "a softbox behind the camera, for the balls", back=True)
scene2 += sphere("-0.95 -0.25 -0.3", 0.75, STEEL, "tempered steel")
scene2 += sphere("0.95 -0.25 -0.3", 0.75, TITANIUM, "anodised titanium")
write("iridescence_oil", frame(
    "scenes/iridescence_oil.ray: an oil slick (thin_film 450 1.47 over water), tempered steel, anodised titanium",
    STUDIO % {"exposure": 0.5, "rotate": -60, "visible": "on"},
    scene2, eye="0 1.6 4.6", coi="0 -0.55 -0.2"))

# (3) the film on the clearcoat: chameleon car paint (a dark metallic base, a 330 nm
#  film of index 2.4, like the titanium-dioxide interference pigments of such paints:
#  magenta face-on, gold and green toward the rim) and a beetle shell (a black plastic
#  base, 270 nm: green face-on, blue and violet at the rim). A softbox overhead.
PAINT = """        metal .08 .08 .1
        roughness 0.35
        clearcoat 1
        clearcoat_roughness 0.03
        thin_film 330 2.4"""
BEETLE = """        color .01 .015 .01
        plastic
        roughness 0.25
        clearcoat 1
        clearcoat_roughness 0.06
        thin_film 270 2.4
        thin_film_noise 3 0.08"""
scene3 = quad(-30, 30, -1.0, -30, 30, MATTE % {"g": ".45 .45 .45"}, "a plain grey floor")
scene3 += ceiling(-5, 5, 5, -3, 5, 2.5, "a softbox overhead")
scene3 += sphere("-1.08 0 0", 1.0, PAINT, "chameleon car paint")
scene3 += sphere("1.08 0 0", 1.0, BEETLE, "beetle shell")
write("iridescence_coat", frame(
    "scenes/iridescence_coat.ray: iridescent clearcoat (thin_film on clearcoat): chameleon car paint, beetle shell",
    STUDIO % {"exposure": 0.5, "rotate": -100, "visible": "on"},
    scene3, eye="0 1.4 5.8", coi="0 -0.1 0"))

print("wrote scenes/iridescence_bubbles.ray, iridescence_oil.ray, iridescence_coat.ray")
