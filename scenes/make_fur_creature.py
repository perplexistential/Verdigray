#!/usr/bin/env python3
"""A furry creature made of cubes (begin_hair on boxes): writes scenes/fur_creature.ray,
a sitting fox-like critter of 15 boxes, every one covered in fur, with two sphere eyes.

Path traced under the studio HDRI (make fetch-hdri) and a warm key light, AgX, denoised.
  python3 scenes/make_fur_creature.py
  ./render.sh scenes/fur_creature.ray out.png
"""
import math
import os

here = os.path.dirname(os.path.abspath(__file__))


def add(a, b): return [a[i] + b[i] for i in range(3)]
def sub(a, b): return [a[i] - b[i] for i in range(3)]
def mul(a, s): return [x * s for x in a]


def rot(pitch=0, yaw=0, roll=0):
    """3x3 matrix, degrees: roll about z, then pitch about x, then yaw about y"""
    p, y, r = (math.radians(v) for v in (pitch, yaw, roll))
    def mm(a, b): return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    Rz = [[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]]
    Rx = [[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]]
    Ry = [[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]]
    return mm(Ry, mm(Rx, Rz))


def ap(R, v): return [sum(R[i][k] * v[k] for k in range(3)) for i in range(3)]


class Box:
    def __init__(self, c, half, R=None):
        self.c, self.h, self.R = c, half, R or rot()

    def at(self, local):
        """a point given in the box's own axes (scene units from its centre)"""
        return add(self.c, ap(self.R, local))

    def child(self, local, half, **angles):
        """a box placed in this box's frame"""
        r = rot(**angles)
        R = [[sum(self.R[i][k] * r[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        return Box(self.at(local), half, R)

    def corners(self):
        h = self.h
        return [self.at([sx * h[0], sy * h[1], sz * h[2]]) for sz in (-1, 1)
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def v3(p): return "%.4f %.4f %.4f" % tuple(p)


# colours (hair_color): a russet back, a cream belly, dark ears and socks
RUSSET = (.47, .145, .035)
CREAM = (.95, .79, .52)
DARK = (.05, .022, .012)
NOSE = (.07, .05, .05)

parts = []      # scene text
strands = 0
seed = 100


def box(name, b, colour):
    """the skin: a matte box in the fur's colour (phong: path mode lights it;
    without a shading word the colour is drawn flat)"""
    vs = "\n".join("      vertex " + v3(p) for p in b.corners())
    parts.append("""    # %s
    begin_poly
%s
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
        color %s
        ambient .1 .1 .1
        phong 1
        specular 0
      end_material
    end_poly
""" % (name, vs, v3([c * 0.8 for c in colour])))


def hair(grow, colour, count, length, root=0.011, tip=0.0015, spread=0.3, gravity=0.5,
         clump=0.35, clump_size=20, curl=0.008, segments=6, direction=None):
    global strands, seed
    strands += count
    seed += 1
    d = "      direction %s\n" % v3(direction) if direction else ""
    parts.append("""    begin_hair
      %s
%s      count %d
      length %g
      length_jitter 0.3
      root_width %g
      tip_width %g
      spread %g
      gravity %g
      clump %g
      clump_size %d
      curl %g
      curl_turns 1.2
      segments %d
      seed %d
      begin_material
        hair_color %s
        hair_roughness 0.4
        hair_azimuthal_roughness 0.6
      end_material
    end_hair
""" % (grow, d, count, length, root, tip, spread, gravity, clump, clump_size, curl, segments, seed,
       v3(colour)))


def furry(name, b, colour, count, length, **kw):
    """a box with fur on all six faces, by area"""
    box(name, b, colour)
    hair("on_previous", colour, count, length, **kw)


def face(b, which, lo=0.0, hi=1.0):
    """on_rect over one face of a box (lo..hi: a band of it, along the box's y or z);
    E x F points out of the box"""
    hx, hy, hz = b.h
    P, E, F = {
        "front":  ((-hx, -hy, hz),  (2 * hx, 0, 0),  (0, 2 * hy, 0)),
        "back":   ((hx, -hy, -hz),  (-2 * hx, 0, 0), (0, 2 * hy, 0)),
        "right":  ((hx, -hy, hz),   (0, 0, -2 * hz), (0, 2 * hy, 0)),
        "left":   ((-hx, -hy, -hz), (0, 0, 2 * hz),  (0, 2 * hy, 0)),
        "top":    ((-hx, hy, hz),   (2 * hx, 0, 0),  (0, 0, -2 * hz)),
        "bottom": ((-hx, -hy, -hz), (2 * hx, 0, 0),  (0, 0, 2 * hz)),
    }[which]
    P = add(P, mul(F, lo))
    F = mul(F, hi - lo)
    return "on_rect %s   %s   %s" % (v3(b.at(P)), v3(ap(b.R, E)), v3(ap(b.R, F)))


def skin(b, which, colour, lo=0.0, hi=1.0):
    """a second skin just off one face (or a band of it), under fur of another colour"""
    w = face(b, which, lo, hi).split()
    P, E, F = ([float(x) for x in w[i:i + 3]] for i in (1, 4, 7))
    n = [E[1] * F[2] - E[2] * F[1], E[2] * F[0] - E[0] * F[2], E[0] * F[1] - E[1] * F[0]]
    P = add(P, mul(n, 0.002 / math.sqrt(sum(x * x for x in n))))
    vs = "\n".join("      vertex " + v3(p) for p in (P, add(P, E), add(add(P, E), F), add(P, F)))
    parts.append("""    begin_poly
%s
      poly 0 1 2 3
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
        color %s
        ambient .1 .1 .1
        phong 1
        specular 0
      end_material
    end_poly
""" % (vs, v3([c * 0.8 for c in colour])))


# --- the creature: sitting on the floor (y 0), facing +z ---

# 1 body, leaning forward as a sitting animal does; 2 the cream chest ruff
body = Box([0, 0.86, -0.14], [0.50, 0.64, 0.44], rot(pitch=17))
furry("1 body", body, RUSSET, 17000, 0.20, gravity=0.8)
chest = body.child([0, -0.02, 0.48], [0.31, 0.45, 0.07])
furry("2 chest ruff", chest, CREAM, 6500, 0.21, gravity=1.1, clump=0.45)

# 3 head, tilted; its front face has short fur so the eyes show
head = Box([0.02, 1.90, 0.28], [0.55, 0.45, 0.43], rot(yaw=10, roll=-8))
box("3 head", head, RUSSET)
for f, n, L in (("back", 2600, 0.15), ("left", 2800, 0.15), ("right", 2800, 0.15),
                ("top", 3000, 0.12), ("bottom", 1500, 0.10)):
    hair(face(head, f), RUSSET, n, L, gravity=0.5)
hair(face(head, "front", 0.34, 1.0), RUSSET, 4800, 0.055, root=0.009, gravity=0.7, spread=0.2)
skin(head, "front", CREAM, 0.0, 0.34)
hair(face(head, "front", 0.0, 0.34), CREAM, 4000, 0.07, root=0.009, gravity=0.8, spread=0.25)

# 4 muzzle (short), 5 nose (velvet)
muzzle = head.child([0, -0.21, 0.54], [0.25, 0.165, 0.14])
furry("4 muzzle", muzzle, CREAM, 4200, 0.038, root=0.008, gravity=0.5, spread=0.2, clump=0.2, segments=4)
nose = head.child([0, -0.10, 0.70], [0.095, 0.065, 0.055])
furry("5 nose", nose, NOSE, 1500, 0.012, root=0.007, tip=0.003, spread=0.2, gravity=0.2, clump=0, curl=0,
      segments=3)

# 6, 7 ears: russet behind, cream inside, long dark tufts on top
for i, s in enumerate((-1, 1)):
    ear = head.child([s * 0.38, 0.66, -0.06], [0.17, 0.25, 0.085], roll=-s * 17)
    box("%d ear" % (6 + i), ear, RUSSET)
    for f, n in (("back", 900), ("left", 350), ("right", 350)):
        hair(face(ear, f), RUSSET, n, 0.075, gravity=0.3)
    skin(ear, "front", CREAM)
    hair(face(ear, "front"), CREAM, 1300, 0.065, gravity=0.2, spread=0.35)
    hair(face(ear, "top"), DARK, 650, 0.25, root=0.009, gravity=0.15, spread=0.22, clump=0.8,
         clump_size=130, segments=8)

# 8, 9 front legs, with cream socks
for i, s in enumerate((-1, 1)):
    leg = Box([s * 0.27, 0.43, 0.47], [0.145, 0.41, 0.15], rot(roll=s * 3))
    box("%d front leg" % (8 + i), leg, RUSSET)
    for f in ("front", "back", "left", "right"):
        hair(face(leg, f, 0.36, 1.0), RUSSET, 1100, 0.09, gravity=1.3, spread=0.2)
        skin(leg, f, CREAM, 0.0, 0.36)
        hair(face(leg, f, 0.0, 0.36), CREAM, 950, 0.075, gravity=1.0, spread=0.25)
    hair(face(leg, "bottom"), CREAM, 200, 0.04)
    hair(face(leg, "top"), RUSSET, 600, 0.09, gravity=0.8)

# 10, 11 haunches; 12, 13 hind feet
for i, s in enumerate((-1, 1)):
    furry("%d haunch" % (10 + i), Box([s * 0.58, 0.43, -0.17], [0.20, 0.37, 0.39], rot(pitch=-8, yaw=s * 8)),
          RUSSET, 6000, 0.16, gravity=0.9)
for i, s in enumerate((-1, 1)):
    furry("%d hind foot" % (12 + i), Box([s * 0.64, 0.12, 0.34], [0.17, 0.11, 0.25], rot(yaw=s * 14)),
          CREAM, 2600, 0.075, gravity=0.8, spread=0.25)

# 14 tail, sweeping out and up to the creature's left; 15 its cream tip
tail = Box([0.86, 0.46, -0.72], [0.23, 0.23, 0.47], rot(pitch=-30, yaw=108))
furry("14 tail", tail, RUSSET, 9500, 0.30, root=0.012, gravity=0.35, spread=0.3, segments=8,
      direction=None)
tip = tail.child([0, 0.07, 0.62], [0.18, 0.18, 0.21], pitch=-22)
furry("15 tail tip", tip, CREAM, 4200, 0.27, root=0.012, gravity=0.25, spread=0.3, clump=0.5, segments=8)

# the eyes: dark glossy spheres (no fur)
for s in (-1, 1):
    parts.append("""    begin_sphere
      position %s
      radius 0.105
      begin_material
        color .035 .022 .018
        ambient 0 0 0
        specular 0
        plastic
        roughness 0.04
        clearcoat 1
        clearcoat_roughness 0.02
      end_material
    end_sphere
""" % v3(head.at([s * 0.235, 0.055, 0.455])))

# camera: a 3/4 view from the front right
YAW, DIST = math.radians(33), 7.0
coi = [0.17, 1.28, -0.05]
eye = [coi[0] + DIST * math.sin(YAW), 2.65, coi[2] + DIST * math.cos(YAW)]



def sweep(near=14.0, start=-2.6, radius=3.5, steps=40, height=14.0, width=18.0):
    """a studio paper sweep, square to the camera: floor, a quarter circle, a wall.
    Thin strips, so the bend shows no facets"""
    side, front = (math.cos(YAW), 0, -math.sin(YAW)), (math.sin(YAW), 0, math.cos(YAW))
    prof = [(near, 0.0)]
    for i in range(steps + 1):
        a = 0.5 * math.pi * i / steps
        prof.append((start - radius * math.sin(a), radius * (1 - math.cos(a))))
    prof.append((start - radius, height))
    vs = [add(add(mul(side, u), mul(front, w)), [0, y, 0]) for w, y in prof for u in (-width, width)]
    faces = "\n".join("      poly %d %d %d %d" % (2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2)
                      for i in range(len(prof) - 1))
    return """    # the paper sweep
    begin_poly
%s
%s
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
        color .50 .43 .38
        ambient .1 .1 .1
        phong 1
        specular 0
      end_material
    end_poly
""" % ("\n".join("      vertex " + v3(p) for p in vs), faces)


scene = """# scenes/fur_creature.ray: a furry creature made of 15 cubes (begin_hair; %d strands), two glossy eyes
# Written by scenes/make_fur_creature.py (edit that, not this). Needs make fetch-hdri.
# Render (from the repo):  ./render.sh scenes/fur_creature.ray out.png
begin_frame

  integrator path
  max_bounces 10
  clamp_indirect 10
  tonemap agx
  denoise on
  exposure 0.25
  environment ../models/hdri/studio_small_09_2k.hdr
  environment_rotate -100
  environment_intensity 0.75
  environment_visible off

  begin_scene
    background .12 .12 .15
    background2 .30 .27 .26

    # warm key light, up and to the front
    begin_light
      position -2.6 5.0 4.4
      radius 0.7
      shadow_samples 4
      color 1.35 1.02 0.70
      falloff 7.9
    end_light

%s
%s
  end_scene

  begin_view
    coi %s
    eye %s
    focal 1.72
    vwidth 1
    aspect 1
    xres 960
    up 0 1 0
    n 4
  end_view

end_frame
""" % (strands, sweep(), "".join(parts), v3(coi), v3(eye))

with open(os.path.join(here, "fur_creature.ray"), "w") as f:
    f.write(scene)
print("wrote scenes/fur_creature.ray: 15 boxes, %d strands" % strands)
