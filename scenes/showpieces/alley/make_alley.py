#!/usr/bin/env python3
"""scenes/showpieces/alley/make_alley.py: the rain-soaked alley (Verdigray's first GPU film).

A night alley at the moment the rain stops: wet asphalt, an oil slick on a puddle
(thin_film), litter, sewer steam backlit by an old streetlight (begin_volume, spectral
lamps), a dusty car in a dark garage with only its tail end lit, light rain
(motion-blurred spheres), lens character and film grain.

    python3 scenes/showpieces/alley/make_alley.py            # writes alley.ray + obj/ + tex/
    python3 scenes/showpieces/alley/make_alley.py --check    # prints where key points land
    cd scenes && ../mray --gpu < showpieces/alley/alley.ray > alley.ppm

Units are metres; y is up; the alley runs along -z away from the camera. Every path in the
.ray is relative to scenes/ (mray runs from there). Pure Python, no dependencies.
"""
import math
import os
import random
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REL = "showpieces/alley"            # HERE as seen from scenes/
OBJ_DIR = os.path.join(HERE, "obj")
TEX_DIR = os.path.join(HERE, "tex")
BRICK = "../models/textures/red_brick_03"   # make fetch-textures

# ---------------------------------------------------------------- the layout
LW, RW = -2.1, 2.9          # left and right wall faces (x)
Z_NEAR, Z_FAR = 4.0, -64.0  # alley extent
WALL_H = 10.0
CURB_X, CURB_H = -1.45, 0.17
GAR_Z0, GAR_Z1 = -1.8, -6.3  # garage opening along the right wall (near, far)
GAR_H, GAR_D = 2.7, 7.0      # its height and depth (into +x)
MANHOLE = (0.2, -10.5)

EYE = (0.35, 0.32, 0.9)
COI = (2.05, -0.35, -19.0)
FOCAL, VWIDTH, ASPECT = 0.66, 1.0, 16 / 9


def vsub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def vadd(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def vmul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def norm(a):
    l = math.sqrt(dot(a, a))
    return (a[0] / l, a[1] / l, a[2] / l)


def project(p, eye=EYE, coi=COI):
    """(u, v) in 0..1 from the top-left, as mray's pinhole camera sees p (None if behind)."""
    w = norm(vsub(coi, eye))
    u = norm(cross(w, (0, 1, 0)))
    v = cross(u, w)
    d = vsub(p, eye)
    z = dot(d, w)
    if z <= 0:
        return None
    x = dot(d, u) / z * FOCAL
    y = dot(d, v) / z * FOCAL
    hw, hh = VWIDTH / 2, VWIDTH / ASPECT / 2
    return (0.5 + x / (2 * hw), 0.5 - y / (2 * hh))


# ---------------------------------------------------------------- OBJ writing
class Mesh:
    def __init__(self):
        self.v, self.vt, self.f = [], [], []

    def add_v(self, p, uv=None):
        self.v.append(p)
        if uv is not None:
            self.vt.append(uv)
        return len(self.v)  # 1-based

    def quad(self, a, b, c, d, uvs=None):
        """a b c d counter-clockwise seen from the front (the side the normal points to)."""
        ids = [self.add_v(p, uvs[i] if uvs else None) for i, p in enumerate((a, b, c, d))]
        self.f.append(ids)

    def tri(self, a, b, c):
        self.f.append([self.add_v(a), self.add_v(b), self.add_v(c)])

    def box(self, lo, hi, faces="xXyYzZ"):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        P = lambda x, y, z: (x, y, z)
        if "X" in faces: self.quad(P(x1, y0, z1), P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1))
        if "x" in faces: self.quad(P(x0, y0, z0), P(x0, y0, z1), P(x0, y1, z1), P(x0, y1, z0))
        if "Y" in faces: self.quad(P(x0, y1, z1), P(x1, y1, z1), P(x1, y1, z0), P(x0, y1, z0))
        if "y" in faces: self.quad(P(x0, y0, z0), P(x1, y0, z0), P(x1, y0, z1), P(x0, y0, z1))
        if "Z" in faces: self.quad(P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1))
        if "z" in faces: self.quad(P(x1, y0, z0), P(x0, y0, z0), P(x0, y1, z0), P(x1, y1, z0))

    def tube(self, pts, r, segs=12, cap=True):
        """A round tube along a polyline (ring frames by parallel transport)."""
        rings = []
        t0 = norm(vsub(pts[1], pts[0]))
        ref = (0, 0, 1) if abs(t0[2]) < 0.9 else (1, 0, 0)
        n = norm(cross(t0, ref))
        for i, p in enumerate(pts):
            if i == 0:
                t = t0
            elif i == len(pts) - 1:
                t = norm(vsub(pts[i], pts[i - 1]))
            else:
                t = norm(vadd(norm(vsub(pts[i], pts[i - 1])), norm(vsub(pts[i + 1], pts[i]))))
            n = norm(vsub(n, vmul(t, dot(n, t))))
            b = cross(t, n)
            ring = []
            for k in range(segs):
                a = 2 * math.pi * k / segs
                ring.append(self.add_v(vadd(p, vadd(vmul(n, r * math.cos(a)), vmul(b, r * math.sin(a))))))
            rings.append(ring)
        for i in range(len(rings) - 1):
            for k in range(segs):
                k2 = (k + 1) % segs
                self.f.append([rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]])
        if cap:
            self.f.append(list(reversed(rings[0])))
            self.f.append(list(rings[-1]))

    def cylinder(self, base, r, h, segs=24, top=True, bottom=True, dent=None):
        """Upright cylinder from base (x, y, z) up h; dent(a, y) -> radius scale."""
        rows = 8
        rings = []
        for j in range(rows + 1):
            y = base[1] + h * j / rows
            ring = []
            for k in range(segs):
                a = 2 * math.pi * k / segs
                rr = r * (dent(a, j / rows) if dent else 1.0)
                ring.append(self.add_v((base[0] + rr * math.cos(a), y, base[2] + rr * math.sin(a))))
            rings.append(ring)
        for j in range(rows):
            for k in range(segs):
                k2 = (k + 1) % segs
                self.f.append([rings[j][k], rings[j + 1][k], rings[j + 1][k2], rings[j][k2]])
        if top:
            self.f.append(list(reversed(rings[-1])))
        if bottom:
            self.f.append(list(rings[0]))

    def write(self, name):
        os.makedirs(OBJ_DIR, exist_ok=True)
        path = os.path.join(OBJ_DIR, name + ".obj")
        uv = len(self.vt) == len(self.v) and self.vt
        with open(path, "w") as f:
            f.write("# written by make_alley.py\n")
            for p in self.v:
                f.write("v %.5f %.5f %.5f\n" % p)
            if uv:
                for t in self.vt:
                    f.write("vt %.5f %.5f\n" % t)
            for face in self.f:
                if uv:
                    f.write("f " + " ".join("%d/%d" % (i, i) for i in face) + "\n")
                else:
                    f.write("f " + " ".join(str(i) for i in face) + "\n")
        return "%s/obj/%s.obj" % (REL, name)


# ---------------------------------------------------------------- noise (value noise, for shapes)
def hash3(i, j, k, seed=0):
    h = (i * 374761393 + j * 668265263 + k * 2147483647 + seed * 144269504) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def vnoise2(x, y, seed=0):
    i, j = math.floor(x), math.floor(y)
    fx, fy = x - i, y - j
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a = hash3(i, j, 0, seed); b = hash3(i + 1, j, 0, seed)
    c = hash3(i, j + 1, 0, seed); d = hash3(i + 1, j + 1, 0, seed)
    return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy


def fbm2(x, y, oct=4, seed=0):
    s, amp, tot = 0.0, 1.0, 0.0
    for o in range(oct):
        s += amp * vnoise2(x * 2 ** o, y * 2 ** o, seed + o)
        tot += amp
        amp *= 0.5
    return s / tot


# ---------------------------------------------------------------- PNG writing (newsprint)
def write_png(path, w, h, px):
    raw = b"".join(b"\x00" + bytes(px[y * w * 3:(y + 1) * w * 3]) for y in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def newsprint(path, w=512, h=384, seed=3):
    """A soggy broadsheet page: masthead, headline bars, columns of 'text', a photo, water stains."""
    rnd = random.Random(seed)
    paper = [0.0] * (w * h)
    for y in range(h):
        for x in range(w):
            stain = fbm2(x / 70.0, y / 70.0, 4, seed)
            paper[y * w + x] = 0.80 - 0.22 * max(0.0, stain - 0.45) * 2.2
    ink = [0.0] * (w * h)

    def rect(x0, y0, x1, y1, a=1.0):
        for y in range(max(0, int(y0)), min(h, int(y1))):
            for x in range(max(0, int(x0)), min(w, int(x1))):
                ink[y * w + x] = max(ink[y * w + x], a)
    m = 14
    rect(m, 10, w - m, 40, 0.95)                    # masthead
    rect(m, 46, w - m, 48, 0.8)
    rect(m, 56, w * 0.72, 74, 0.9)                  # headline
    rect(m, 80, w * 0.55, 92, 0.85)
    ph = (w * 0.56, 100, w - m, 220)                # photo
    for y in range(int(ph[1]), int(ph[3])):
        for x in range(int(ph[0]), int(ph[2])):
            ink[y * w + x] = 0.25 + 0.6 * fbm2(x / 18.0, y / 18.0, 3, seed + 9)
    cols = 4
    cw = (w - 2 * m) / cols
    for c in range(cols):
        x0 = m + c * cw + 4
        x1 = m + (c + 1) * cw - 4
        y = 100
        while y < h - 12:
            if c >= 2 and ph[1] - 4 < y < ph[3] + 6:
                y += 7
                continue
            if rnd.random() < 0.06:
                rect(x0, y, x1 - rnd.random() * 30, y + 6, 0.75)   # sub-head
                y += 11
                continue
            x = x0
            while x < x1:
                wl = rnd.randint(4, 16)
                rect(x, y, min(x + wl, x1), y + 3, 0.55)
                x += wl + 3
            y += 6
    px = bytearray(w * h * 3)
    for i in range(w * h):
        v = paper[i] * (1 - ink[i]) + 0.08 * ink[i]
        px[3 * i] = int(255 * min(1, v * 1.00))
        px[3 * i + 1] = int(255 * min(1, v * 0.98))
        px[3 * i + 2] = int(255 * min(1, v * 0.90))
    write_png(path, w, h, px)


# ---------------------------------------------------------------- materials
def mat(*lines):
    return "      begin_material\n" + "".join("        %s\n" % l for l in lines) + "      end_material\n"


ASPHALT = mat(
    "color .05 .05 .05", "plastic", "plastic_ior 1.33", "roughness 0.26",
    "begin_texture noise", "  scale 40", "  octaves 6", "  ramp 0 .03 .03 .032", "  ramp 0.45 .075 .072 .07",
    "  ramp 0.7 .11 .105 .1", "  ramp 1 .17 .165 .155", "  bump 0.07", "end_texture")
WATER = mat("color .012 .012 .013", "plastic", "plastic_ior 1.33", "roughness 0.006")
# plastic_ior 2.0 under the film (water is 1.33): an artistic liberty so the bands read at this grazing angle
OIL = mat("color .01 .01 .011", "plastic", "plastic_ior 2.0", "roughness 0.008",
          "thin_film 260 1.49", "thin_film_noise 2.4 0.9")
CONCRETE = mat(
    "color .2 .2 .2", "plastic", "plastic_ior 1.33", "roughness 0.3",
    "begin_texture noise", "  scale 5", "  octaves 5", "  ramp 0 .08 .078 .075", "  ramp 1 .2 .195 .185",
    "  bump 0.2", "end_texture")
BRICK_MAT = mat("color .4 .25 .2", "plastic", "plastic_ior 1.4", "roughness 0.32",
                "texture_map %s_diff_1k.png" % BRICK, "normal_map %s_nor_gl_1k.png strength 1.2" % BRICK)
GARAGE_DARK = mat("color .025 .024 .023", "specular 0")
GARAGE_FLOOR = mat("color .04 .04 .039", "plastic", "roughness 0.45")
PEEL_PAINT = mat(
    "color .5 .48 .42", "plastic", "roughness 0.5",
    "begin_texture turbulence", "  scale 6", "  octaves 5", "  ramp 0 .62 .6 .52", "  ramp 0.45 .55 .52 .45",
    "  ramp 0.55 .22 .1 .05", "  ramp 1 .14 .07 .04", "  bump 0.2", "end_texture")
RUST_PIPE = mat(
    "color .2 .1 .06", "plastic", "roughness 0.35",
    "begin_texture turbulence", "  scale 9", "  octaves 4", "  ramp 0 .07 .05 .045", "  ramp 0.5 .22 .1 .05",
    "  ramp 1 .3 .14 .06", "  bump 0.15", "end_texture")
GALV = mat("metal .45 .45 .44", "roughness 0.38",
           "begin_texture noise", "  scale 14", "  ramp 0 .25 .25 .24", "  ramp 1 .55 .55 .53", "  bump 0.1", "end_texture")
BAG = mat("color .012 .012 .014", "plastic", "plastic_ior 1.5", "roughness 0.12")
LAMP_SHADE = mat("color .05 .07 .06", "plastic", "roughness 0.35")
LAMP_ARM = mat("color .03 .03 .03", "plastic", "roughness 0.4")
PAPER = mat("color .5 .48 .42", "plastic", "plastic_ior 1.33", "roughness 0.35",
            "texture_map %s/tex/newsprint.png" % REL)
CAN = mat("metal .75 .74 .72", "roughness 0.22")
LEAF = mat("color .16 .08 .03", "plastic", "plastic_ior 1.33", "roughness 0.15")
CAR_PARTS = [
    ("car_body", mat(
        "color .2 .18 .14", "plastic", "roughness 0.7", "sheen 0.6", "sheen_tint 0.3",
        "begin_texture turbulence", "  scale 3", "  octaves 5", "  ramp 0 .12 .11 .08", "  ramp 0.45 .2 .185 .15",
        "  ramp 0.7 .27 .25 .21", "  ramp 0.85 .22 .11 .05", "  ramp 1 .16 .07 .03", "  bump 0.06", "end_texture"),
     "dusty olive-brown paint, rust at the edges of the dust"),
    ("car_glass", mat("color .03 .03 .03", "plastic", "roughness 0.3", "sheen 0.4"), "dusty glass"),
    ("car_chrome", mat(
        "metal .62 .6 .56", "roughness 0.3",
        "begin_texture noise", "  scale 12", "  ramp 0 .35 .3 .25", "  ramp 0.5 .6 .58 .54", "  ramp 1 .7 .68 .64",
        "  bump 0.05", "end_texture"), "dull chrome: bumper, overriders, bezels"),
    ("car_lens", mat("color .5 .03 .02", "plastic", "plastic_ior 1.5", "roughness 0.12"), "red tail-light lenses"),
    ("car_plate", mat("color .5 .47 .36", "plastic", "roughness 0.55"), "faded licence plate"),
    ("car_rubber", mat("color .02 .02 .02", "plastic", "roughness 0.75"), "tyres"),
    ("car_trim", mat("color .01 .01 .01", "specular 0"), "seams, recess, exhaust"),
]
RAIN = mat("color 1 1 1", "reflectivity .04 .04 .04", "refract_extinct 1 1 1", "refract_index 1.33", "specular 0")


# ---------------------------------------------------------------- the pieces
def mesh_block(path, material, comment):
    return "    # %s\n    begin_mesh\n      file %s\n      smooth 0\n%s    end_mesh\n" % (comment, path, material)


def mesh_block_smooth(path, material, comment):
    return "    # %s\n    begin_mesh\n      file %s\n      smooth 1\n%s    end_mesh\n" % (comment, path, material)


def build_walls():
    out = []
    # left wall, facing +x; UVs in metres (the brick texture is 1 x 1 m)
    m = Mesh()
    def wall_x(x, z0, z1, y0, y1, face_plus):
        a, b, c, d = (x, y0, z0), (x, y0, z1), (x, y1, z1), (x, y1, z0)
        uv = [(z0 * -1, y0), (z1 * -1, y0), (z1 * -1, y1), (z0 * -1, y1)]
        if face_plus:   # normal +x: counter-clockwise seen from +x
            m.quad(a, b, c, d, uv)
        else:
            m.quad(b, a, d, c, [uv[1], uv[0], uv[3], uv[2]])
    wall_x(LW, Z_NEAR, Z_FAR, CURB_H, WALL_H, True)
    out.append(mesh_block(m.write("wall_left"), BRICK_MAT, "left wall (brick)"))
    m = Mesh()
    wall_x(RW, Z_NEAR, GAR_Z0, 0, WALL_H, False)
    wall_x(RW, GAR_Z0, GAR_Z1, GAR_H, WALL_H, False)
    wall_x(RW, GAR_Z1, Z_FAR, 0, WALL_H, False)
    out.append(mesh_block(m.write("wall_right"), BRICK_MAT, "right wall (brick), with the garage opening"))
    # far end: a wall across the alley, lost in the haze
    m = Mesh()
    m.quad((LW, 0, Z_FAR), (RW, 0, Z_FAR), (RW, WALL_H, Z_FAR), (LW, WALL_H, Z_FAR),
           [(0, 0), (RW - LW, 0), (RW - LW, WALL_H), (0, WALL_H)])
    out.append(mesh_block(m.write("wall_far"), BRICK_MAT, "far wall"))
    # the curb / raised walk along the left wall
    m = Mesh()
    m.box((LW, 0, Z_FAR), (CURB_X, CURB_H, Z_NEAR), faces="XY")
    out.append(mesh_block(m.write("curb"), CONCRETE, "raised walk along the left wall"))
    return "".join(out)


def build_ground():
    out = []
    m = Mesh()
    m.quad((LW, 0, Z_NEAR), (RW, 0, Z_NEAR), (RW, 0, Z_FAR), (LW, 0, Z_FAR))
    out.append(mesh_block(m.write("ground"), ASPHALT, "wet asphalt"))
    # puddles: star-shaped outlines from noise, triangulated as fans
    def puddle(name, cx, cz, rx, rz, seed, y=0.002, mat_=WATER, comment="puddle"):
        m = Mesh()
        c = m.add_v((cx, y, cz))
        N = 96
        ids = []
        for k in range(N):
            a = 2 * math.pi * k / N
            r = 0.62 + 0.55 * fbm2(math.cos(a) * 1.6 + 7, math.sin(a) * 1.6 + 3, 4, seed)
            ids.append(m.add_v((cx + rx * r * math.cos(a), y, cz + rz * r * math.sin(a))))
        for k in range(N):
            m.f.append([c, ids[(k + 1) % N], ids[k]])  # counter-clockwise from above
        out.append(mesh_block(m.write(name), mat_, comment))
    puddle("puddle_main", -0.05, -1.6, 1.45, 2.45, 11, comment="the big puddle in front of the camera")
    puddle("puddle_oil", 0.42, -0.2, 0.72, 0.55, 23, y=0.0032, mat_=OIL,
           comment="motor oil on the puddle: a thin film that swirls into rainbows")
    puddle("puddle_mid", -0.2, -8.0, 1.4, 2.0, 5, comment="puddle mirroring the lamp and the steam")
    puddle("puddle_far1", 0.8, -15.5, 1.6, 2.6, 7, comment="far puddle")
    puddle("puddle_far2", -0.6, -24.0, 1.3, 3.2, 9, comment="far puddle")
    puddle("puddle_curb", -1.3, -5.0, 0.45, 3.5, 13, comment="water along the curb")
    # the manhole cover the steam comes out of
    m = Mesh()
    m.cylinder((MANHOLE[0], -0.02, MANHOLE[1]), 0.34, 0.028, segs=40, bottom=False)
    out.append(mesh_block(m.write("manhole"), mat(
        "metal .3 .29 .28", "roughness 0.45",
        "begin_texture checker", "  scale 22", "  color_a .18 .17 .16", "  color_b .32 .3 .28", "  bump 0.25",
        "end_texture"), "manhole cover"))
    return "".join(out)


def build_garage():
    out = []
    x0, x1 = RW, RW + GAR_D
    z0, z1 = GAR_Z0, GAR_Z1
    m = Mesh()
    m.box((x0, 0.03, z1), (x1, GAR_H + 0.4, z0), faces="")   # placeholder to keep indices simple
    # interior shell faces pointing inward
    m.quad((x1, 0, z0), (x1, 0, z1), (x1, GAR_H, z1), (x1, GAR_H, z0))           # back wall, faces -x
    m.quad((x0, 0, z0), (x1, 0, z0), (x1, GAR_H, z0), (x0, GAR_H, z0))           # near side wall faces -z
    m.quad((x1, 0, z1), (x0, 0, z1), (x0, GAR_H, z1), (x1, GAR_H, z1))           # far side wall faces +z
    m.quad((x0, GAR_H, z0), (x1, GAR_H, z0), (x1, GAR_H, z1), (x0, GAR_H, z1))   # ceiling faces -y
    out.append(mesh_block(m.write("garage_shell"), GARAGE_DARK, "garage inside: dark, so only the car's tail catches light"))
    m = Mesh()
    m.quad((x0 - 0.02, 0.03, z0), (x0 - 0.02, 0.03, z1), (x1, 0.03, z1), (x1, 0.03, z0))
    out.append(mesh_block(m.write("garage_floor"), GARAGE_FLOOR, "garage floor (oil-stained concrete)"))
    # door frame: two posts and a lintel standing proud of the wall, peeling paint
    m = Mesh()
    m.box((RW - 0.12, 0, z0 - 0.0), (RW + 0.1, GAR_H + 0.25, z0 + 0.24))
    m.box((RW - 0.12, 0, z1 - 0.24), (RW + 0.1, GAR_H + 0.25, z1))
    m.box((RW - 0.12, GAR_H, z1 - 0.24), (RW + 0.1, GAR_H + 0.28, z0 + 0.24))
    out.append(mesh_block(m.write("garage_frame"), PEEL_PAINT, "garage door frame, peeling paint over rust"))
    # the roll-up door, rolled up into the top of the opening
    m = Mesh()
    m.box((RW + 0.05, GAR_H - 0.42, z1 + 0.02), (RW + 0.35, GAR_H, z0 - 0.02))
    out.append(mesh_block(m.write("garage_door"), mat(
        "metal .35 .33 .3", "roughness 0.55",
        "begin_texture turbulence", "  scale 4", "  ramp 0 .3 .28 .25", "  ramp 0.6 .22 .12 .06", "  ramp 1 .12 .07 .04",
        "  bump 0.2", "end_texture"), "roll-up door, rolled into the top of the opening"))
    # the car: traced from its six-view model sheet (car_build.py writes obj/car_*.obj); y up,
    #  tail toward -z, 5.2 m long, centred. Turned so the tail faces the alley, parked nose-in.
    cz = (z0 + z1) / 2
    tail = RW + 0.55
    for part, material, comment in CAR_PARTS:
        out.append("    # car: %s\n    begin_mesh\n      file %s/obj/%s.obj\n      smooth 1\n      rotate 0 90 0\n"
                   "      translate %.3f 0 %.3f\n%s    end_mesh\n" % (comment, REL, part, tail + 2.6, cz, material))
    return "".join(out)


def build_props(rnd):
    out = []
    # downspout on the left wall, with its elbow onto the walk
    m = Mesh()
    px, pz = LW + 0.12, -3.4
    m.tube([(px, WALL_H, pz), (px, 0.75, pz), (px + 0.06, 0.5, pz), (px + 0.28, 0.32, pz), (px + 0.42, 0.27, pz)],
           0.055, segs=16)
    for y in (1.2, 3.4, 5.6, 7.8):
        m.tube([(px - 0.02, y, pz), (px + 0.005, y, pz)], 0.07, segs=16)       # brackets
    out.append(mesh_block_smooth(m.write("downspout"), RUST_PIPE, "rusty downspout"))
    # trash can and a garbage bag against the right wall
    m = Mesh()
    dent = lambda a, t: 1.0 + 0.04 * math.sin(3 * a + 1.3) * math.sin(math.pi * t) - 0.03 * math.cos(7 * a) * t
    m.cylinder((RW - 0.34, 0, -6.6), 0.27, 0.74, segs=32, dent=dent)
    m.cylinder((RW - 0.34, 0.74, -6.6), 0.29, 0.05, segs=32)
    out.append(mesh_block_smooth(m.write("trash_can"), GALV, "galvanised trash can"))
    m = Mesh()
    # the bag: a squashed blob
    cx, cz = RW - 0.85, -7.05
    rows, segs = 12, 24
    rings = []
    for j in range(rows + 1):
        th = math.pi * j / rows
        ring = []
        for k in range(segs):
            ph = 2 * math.pi * k / segs
            r = 0.36 * (1 + 0.18 * (fbm2(k * 0.4, j * 0.4, 3, 5) - 0.5))
            y = 0.3 * (1 - math.cos(th)) * (0.8 + 0.2 * math.sin(th))
            rr = r * math.sin(th) * (1.0 if y > 0.05 else 1.08)
            ring.append(m.add_v((cx + rr * math.cos(ph), max(0.0, y), cz + rr * math.sin(ph))))
        rings.append(ring)
    for j in range(rows):
        for k in range(segs):
            k2 = (k + 1) % segs
            m.f.append([rings[j][k], rings[j][k2], rings[j + 1][k2], rings[j + 1][k]])
    out.append(mesh_block_smooth(m.write("garbage_bag"), BAG, "black garbage bag"))
    # electrical box and conduit on the right wall
    m = Mesh()
    m.box((RW - 0.12, 2.0, -7.9), (RW, 2.55, -7.5))
    m.tube([(RW - 0.05, 2.55, -7.7), (RW - 0.05, WALL_H, -7.7)], 0.02, segs=8)
    out.append(mesh_block(m.write("electric_box"), mat("metal .4 .4 .38", "roughness 0.5"), "electrical box"))
    # the newspaper: a soggy, crumpled broadsheet in the left foreground
    newsprint(os.path.join(TEX_DIR, "newsprint.png"))
    m = Mesh()
    cx, cz, ang = -0.42, -0.28, math.radians(-18)
    W, H, nu, nv = 0.62, 0.46, 30, 22
    grid = []
    for j in range(nv + 1):
        row = []
        for i in range(nu + 1):
            u, v = i / nu, j / nv
            lx, lz = (u - 0.5) * W, (v - 0.5) * H
            crumple = 0.028 * (fbm2(u * 7, v * 7, 4, 17) - 0.35) + 0.012 * abs(math.sin(u * 13 + 1.2) * math.sin(v * 9))
            fold = 0.035 * max(0.0, 1 - abs(v - 0.3) * 6) * u * u          # a fold lifting one corner
            y = max(0.004, 0.004 + crumple + fold)
            x = cx + lx * math.cos(ang) - lz * math.sin(ang)
            z = cz + lx * math.sin(ang) + lz * math.cos(ang)
            row.append(m.add_v((x, y, z), (u, 1 - v)))
        grid.append(row)
    for j in range(nv):
        for i in range(nu):
            m.f.append([grid[j][i], grid[j + 1][i], grid[j + 1][i + 1], grid[j][i + 1]])
    out.append(mesh_block_smooth(m.write("newspaper"), PAPER, "soggy newspaper"))
    # a crushed can on its side by the curb, and one near the puddle
    for name, (x, z, rot) in (("can1", (-1.35, -1.6, 30)), ("can2", (1.9, -4.3, -60))):
        m = Mesh()
        segs, rows = 20, 10
        a0 = math.radians(rot)
        rings = []
        for j in range(rows + 1):
            t = j / rows
            ring = []
            for k in range(segs):
                ph = 2 * math.pi * k / segs
                squash = 1 - 0.35 * math.exp(-((t - 0.55) / 0.15) ** 2) * (0.5 + 0.5 * math.cos(ph))
                r = 0.033 * squash
                lx = (t - 0.5) * 0.122
                ly = 0.031 + r * math.sin(ph)
                lz = r * math.cos(ph)
                ring.append(m.add_v((x + lx * math.cos(a0) - lz * math.sin(a0), ly, z + lx * math.sin(a0) + lz * math.cos(a0))))
            rings.append(ring)
        for j in range(rows):
            for k in range(segs):
                k2 = (k + 1) % segs
                m.f.append([rings[j][k], rings[j][k2], rings[j + 1][k2], rings[j + 1][k]])
        m.f.append(list(reversed(rings[0])))
        m.f.append(list(rings[-1]))
        out.append(mesh_block_smooth(m.write(name), CAN, "crushed can"))
    # wet leaves: along the curb, the puddle's edge and the wall
    m = Mesh()
    for _ in range(140):
        side = rnd.random()
        if side < 0.5:
            x, z = CURB_X + rnd.uniform(0.0, 0.5), rnd.uniform(-14, 1.5)
        elif side < 0.8:
            x, z = rnd.uniform(-1.6, 2.6), rnd.uniform(-6, 1.5)
        else:
            x, z = RW - rnd.uniform(0.05, 0.5), rnd.uniform(-12, 0)
        s = rnd.uniform(0.035, 0.07)
        a = rnd.uniform(0, 2 * math.pi)
        y = 0.0045 + rnd.uniform(0, 0.004)
        pts = []
        for k in range(6):
            t = 2 * math.pi * k / 6
            r = s * (1.0 if k in (0, 3) else 0.45)
            pts.append((x + r * math.cos(t + a), y + (0.006 if k == 0 else 0), z + r * math.sin(t + a)))
        c = m.add_v((x, y + 0.002, z))
        ids = [m.add_v(p) for p in pts]
        for k in range(6):
            m.f.append([c, ids[(k + 1) % 6], ids[k]])
    out.append(mesh_block(m.write("leaves"), LEAF, "wet leaves"))
    return "".join(out)


LAMPS = [
    # x, y, z of the bulb, spectrum, light strength, bulb radiance
    ((-1.05, 4.5, -12.2), "incandescent", 1.4, (60, 36, 15)),     # the hero lamp, behind the steam
    ((-1.3, 4.4, -0.6), "blackbody 2100", 1.1, (60, 28, 7)),       # above the frame: lights the foreground, reaches the car tail
    ((-1.3, 4.6, -6.5), "blackbody 2200", 0.9, (60, 29, 8)),       # just above the frame: the lower walls the puddle mirrors
    ((-1.45, 4.6, -24.0), "sodium", 0.55, (40, 22, 4)),
    ((-1.45, 4.6, -36.0), "sodium", 0.5, (40, 22, 4)),
    ((2.45, 4.6, -46.0), "sodium", 0.45, (40, 22, 4)),
    ((-1.45, 4.6, -56.0), "sodium", 0.45, (40, 22, 4)),
]


def build_lamps():
    out = []
    shade, arm = Mesh(), Mesh()
    for (x, y, z), spec, strength, bulb in LAMPS:
        wall = LW if x < 0.5 else RW
        sgn = 1 if wall == LW else -1
        # gooseneck: from the wall up and out, over and down to the shade
        arm.tube([(wall, y - 0.6, z), (wall + sgn * 0.15, y - 0.2, z), (wall + sgn * 0.35, y + 0.35, z),
                  (x - sgn * 0.35, y + 0.42, z), (x, y + 0.3, z), (x, y + 0.2, z)], 0.025, segs=10)
        # the shade: a shallow cone, open downward, enamel outside
        segs = 28
        top = [shade.add_v((x + 0.06 * math.cos(2 * math.pi * k / segs), y + 0.2, z + 0.06 * math.sin(2 * math.pi * k / segs))) for k in range(segs)]
        rim = [shade.add_v((x + 0.3 * math.cos(2 * math.pi * k / segs), y - 0.02, z + 0.3 * math.sin(2 * math.pi * k / segs))) for k in range(segs)]
        for k in range(segs):
            k2 = (k + 1) % segs
            shade.f.append([top[k], top[k2], rim[k2], rim[k]])
        shade.f.append(list(top))
        out.append(
            "    # lamp at z %.0f: %s\n"
            "    begin_light\n      position %.3f %.3f %.3f\n      radius 0.075\n      falloff 4\n"
            "      spectrum %s\n      color %.3f %.3f %.3f\n      shadow_samples 4\n    end_light\n"
            "    begin_sphere\n      position %.3f %.3f %.3f\n      radius 0.055\n%s    end_sphere\n"
            % (z, spec, x, y, z, spec, 0.9 * strength, 0.9 * strength, 0.9 * strength, x, y, z,
               mat("color 0 0 0", "specular 0", "emission %.2f %.2f %.2f" % bulb)))
    out.append(mesh_block(shade.write("lamp_shades"), LAMP_SHADE, "lamp shades"))
    out.append(mesh_block_smooth(arm.write("lamp_arms"), LAMP_ARM, "gooseneck arms"))
    # a lit window high on the right wall: a cool old fluorescent tube behind dirty glass
    wz0, wz1, wy0, wy1 = -17.6, -16.4, 3.3, 4.6
    out.append(
        "    # a lit window up on the right wall (cool fluorescent): the one cold light\n"
        "    begin_light\n      position %.3f %.3f %.3f\n      size 1.1 1.2\n      normal -1 0 0\n      falloff 3\n"
        "      spectrum fluorescent\n      color .3 .3 .3\n      shadow_samples 4\n    end_light\n"
        % (RW - 0.03, (wy0 + wy1) / 2, (wz0 + wz1) / 2))
    m = Mesh()
    m.quad((RW - 0.01, wy0, wz0), (RW - 0.01, wy0, wz1), (RW - 0.01, wy1, wz1), (RW - 0.01, wy1, wz0))
    out.append(mesh_block(m.write("window"), mat("color 0 0 0", "specular 0", "emission 1.7 2.1 1.95"), "the window's glow"))
    return "".join(out)


def build_steam(rise=0.6):
    """Sewer steam from the manhole: three overlapping noisy spheres, rising and drifting toward
    the garage side and widening as they go, so no bound shows a straight edge. Backlit by the
    hero lamp, the steam scatters forward (g) into a glowing curtain. `rise` is how far the
    noise has risen (an expression in a movie)."""
    mx, mz = MANHOLE
    puffs = [  # centre offset from the manhole (dx, y, dz), radius, density, threshold, noise scale
        ((0.0, 0.5, 0.0), 0.75, 12, 0.26, 2.2),
        ((0.12, 1.2, -0.05), 1.05, 9, 0.29, 2.0),
        ((0.3, 2.0, -0.15), 1.35, 7, 0.32, 1.8),
        ((0.55, 2.9, -0.3), 1.65, 5, 0.34, 1.6),
        ((0.85, 3.9, -0.5), 1.9, 3.5, 0.37, 1.4),
    ]
    out = []
    for i, ((dx, y, dz), r, dens, thr, sc) in enumerate(puffs):
        out.append(
            "    # steam puff %d of 5: rising from the manhole\n"
            "    begin_volume\n      sphere %.2f %.2f %.2f  %.2f\n      density %g\n      albedo .96 .96 .96\n"
            "      g 0.6\n      density_noise %g 6 1.2\n      noise_stretch 1 0.7 1\n      density_threshold %g\n"
            "      offset %d %s %d\n      edge_falloff 0.95\n      height_falloff 0.6\n    end_volume\n"
            % (i + 1, mx + dx, y, mz + dz, r, dens, sc, thr, 11 * i,
               "%.3f" % -rise if isinstance(rise, (int, float)) else "{-(%s)}" % rise, 5 * i))
    return "".join(out)


def build_rain(rnd, count, shutter_dt=1 / 48.0, still=True):
    """Light rain: small glass drops, each streaked by its motion over the shutter."""
    vel = (0.35, -6.5, 0.0)
    lines = ["    # light rain: %d drops, each blurred along its fall during a 1/48 s shutter\n" % count]
    for _ in range(count):
        # more drops near the camera (where they're big enough to read)
        z = EYE[2] - 0.6 - 26 * rnd.random() ** 1.6
        x = rnd.uniform(LW + 0.05, RW - 0.05)
        y = rnd.uniform(0.05, 7.0)
        r = rnd.uniform(0.0035, 0.0055)
        e = vadd((x, y, z), vmul(vel, shutter_dt))
        lines.append(
            "    begin_sphere\n      position %.3f %.3f %.3f\n      radius %.4f\n      motion_sphere %.3f %.3f %.3f %.4f\n%s    end_sphere\n"
            % (x, y, z, r, e[0], e[1], e[2], r, RAIN))
    return "".join(lines)


def scene(xres=1280, n=8, rain=1400, seed=66):
    rnd = random.Random(seed)
    os.makedirs(TEX_DIR, exist_ok=True)
    body = "".join([build_walls(), build_ground(), build_garage(), build_props(rnd), build_lamps(), build_steam(),
                    build_rain(rnd, rain)])
    return """# scenes/showpieces/alley/alley.ray: the rain-soaked alley (mrt-66), the still
# Written by scenes/showpieces/alley/make_alley.py (edit that, not this). Needs make fetch-textures.
# Render (from scenes/):  ../mray --gpu < showpieces/alley/alley.ray > alley.ppm
begin_frame

  integrator path
  max_bounces 6
  clamp_indirect 6
  tonemap agx
  exposure 1.0
  denoise on
  fog density 0.006
  fog_color .85 .84 .82
  fog_g 0.6
  bloom 0.12
  bloom_radius 0.06
  bloom_threshold 1.0

  begin_scene
    background .004 .004 .005
    background2 .075 .05 .032

%s
  end_scene

  begin_view
    eye %.3f %.3f %.3f
    coi %.3f %.3f %.3f
    up 0 1 0
    focal %.3f
    vwidth %.3f
    aspect %.5f
    xres %d
    n %d
    aperture 0.003
    focus_distance 3.2
    aperture_blades 7
    bokeh_cat_eye 0.3
    chromatic_aberration 0.0015
    vignette 0.3
    film_grain 0.018 1.3
  end_view

end_frame
""" % (body, *EYE, *COI, FOCAL, VWIDTH, ASPECT, xres, n)


def check():
    pts = {
        "vanishing point (far end, mid, eye height)": (0.4, EYE[1], -400),
        "hero lamp bulb": LAMPS[0][0],
        "manhole": (MANHOLE[0], 0, MANHOLE[1]),
        "garage opening near-top": (RW, GAR_H, GAR_Z0),
        "garage opening far-top": (RW, GAR_H, GAR_Z1),
        "garage opening far-bottom": (RW, 0, GAR_Z1),
        "car tail centre (bumper)": (RW + 0.55, 0.6, (GAR_Z0 + GAR_Z1) / 2),
        "trash can": (RW - 0.34, 0.4, -6.6),
        "downspout at 1 m": (LW + 0.12, 1.0, -3.4),
        "curb edge at z=-2": (CURB_X, CURB_H, -2),
        "newspaper": (-0.42, 0.0, -0.28),
        "oil patch centre": (0.42, 0, -0.2),
        "puddle near edge": (0.15, 0, -0.2),
    }
    for k, p in pts.items():
        uv = project(p)
        print("%-44s %s" % (k, "behind" if uv is None else "x %.3f  y %.3f" % uv))


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
        sys.exit(0)
    xres = int(os.environ.get("XRES", 1280))
    n = int(os.environ.get("N", 8))
    rain = int(os.environ.get("RAIN", 1400))
    out = os.path.join(HERE, "alley.ray")
    with open(out, "w") as f:
        f.write(scene(xres, n, rain))
    print("wrote", out)
