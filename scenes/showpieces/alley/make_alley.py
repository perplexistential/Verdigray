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
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REL = "showpieces/alley"            # HERE as seen from scenes/
OBJ_DIR = os.path.join(HERE, "obj")
TEX_DIR = os.path.join(HERE, "tex")
BRICK = "../models/textures/red_brick_03"   # make fetch-textures
WET_BRICK = 0.72                             # wet brick is darker: every tile variant x this

# ---------------------------------------------------------------- the layout
LW, RW = -2.1, 2.9          # left and right wall faces (x)
Z_NEAR, Z_FAR = 4.0, -64.0  # alley extent
LW_H = 11.0                 # the left wall's height; the right one is 8 m, 6.5 m past STEP_Z
STEP_Z = -21.0
GAP, GAP_D = (-31.0, -34.0), 6.0     # a cross passage through the left wall (z from, to; depth)
CURB_X, CURB_H = -1.45, 0.17
GAR_Z0, GAR_Z1 = -4.5, -9.3  # garage opening along the right wall (near, far)
GAR_H, GAR_D = 2.7, 7.0      # its height and depth (into +x)
DOOR_B = 1.5                 # the roll-up door is stuck with its bottom edge here
CAR_TAIL = RW + 1.1          # the car's tail, back in the garage
CAR_Z = GAR_Z1 + 1.25        # its centre line: over to the far side, so it shows past the near post
DOOR_L = (-7.6, -8.55, CURB_H, 2.25)   # the back door in the left wall: z from, to, y from, to
GRATE = (0.65, -10.5, 0.62, 0.42)      # the storm grate: centre x z, size x z
FIRE_Z = (-15.2, -19.8)                # the fire escape's span along the left wall
SIDE_DOOR = (-12.7, -13.65)             # a side door in the right wall (z from, to)
SIDE_TUBE = (-12.45, -13.9, 2.6)        # the fluorescent tube over it: z from, to, height

EYE = (0.35, 0.52, 0.9)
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
def bends(pts, widest, step=10.0):
    """The polyline with each bend over 15 degrees turned into an arc in steps of at most `step` degrees; it starts at
    most `widest` from the bend, and never past 0.45 of the shorter side (the next bend has its arc too)."""
    out = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        u, v = norm(vsub(b, a)), norm(vsub(c, b))
        t = math.acos(max(-1.0, min(1.0, dot(u, v))))
        if t <= math.radians(15):
            out.append(b)
            continue
        d = min(widest, 0.45 * math.dist(a, b), 0.45 * math.dist(b, c))
        r = d / math.tan(t / 2)
        w = norm(vsub(v, vmul(u, dot(u, v))))              # square to u, toward the bend's inside
        p = vsub(b, vmul(u, d))
        n = math.ceil(math.degrees(t) / step)
        for k in range(n + 1):
            x = t * k / n
            out.append(vadd(p, vadd(vmul(u, r * math.sin(x)), vmul(w, r * (1 - math.cos(x))))))
    return out + [pts[-1]]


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

    def tube(self, pts, r, segs=24, cap=True):
        """A round tube along a polyline, its bends rounded (ring frames by parallel transport)."""
        pts = bends(pts, 6 * r)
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
            paper[y * w + x] = 0.46 - 0.16 * max(0.0, stain - 0.4) * 2.2     # soaked: grey, stained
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
        v = paper[i] * (1 - 0.8 * ink[i]) + 0.06 * ink[i]                   # the ink soft with wet
        px[3 * i] = int(255 * min(1, v * 1.00))
        px[3 * i + 1] = int(255 * min(1, v * 0.98))
        px[3 * i + 2] = int(255 * min(1, v * 0.90))
    write_png(path, w, h, px)


# ---------------------------------------------------------------- PNG reading (the brick photo, for its grimy variants)
def read_png(path):
    """8-bit RGB / RGBA, non-interlaced PNG -> (w, h, RGB bytearray)."""
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    pos, idat = 8, []
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        typ, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + ln]
        if typ == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", body)
        elif typ == b"IDAT":
            idat.append(body)
        pos += 12 + ln
    assert bd == 8 and il == 0 and ct in (2, 6), "%s: only 8-bit RGB(A) PNGs" % path
    bpp = 3 if ct == 2 else 4
    raw = zlib.decompress(b"".join(idat))
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)
    p = 0
    for y in range(h):
        ft = raw[p]
        line = bytearray(raw[p + 1:p + 1 + stride])
        p += 1 + stride
        if ft == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif ft == 2:
            line = bytearray((a + b) & 255 for a, b in zip(line, prev))
        elif ft == 3:
            for i in range(stride):
                line[i] = (line[i] + ((line[i - bpp] if i >= bpp else 0) + prev[i]) // 2) & 255
        elif ft == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    if bpp == 4:
        out = bytearray(b for i, b in enumerate(out) if i % 4 != 3)
    return w, h, out


def pnoise2(x, y, period, seed=0):
    """Value noise that tiles every `period` lattice cells (for textures that wrap)."""
    i, j = math.floor(x), math.floor(y)
    fx, fy = x - i, y - j
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    h = lambda a, b: hash3(a % period, b % period, 0, seed)
    a, b, c, d = h(i, j), h(i + 1, j), h(i, j + 1), h(i + 1, j + 1)
    return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy


def pfbm2(x, y, period, oct=4, seed=0):
    s, amp, tot = 0.0, 1.0, 0.0
    for o in range(oct):
        f = 2 ** o
        s += amp * pnoise2(x * f, y * f, period * f, seed + o)
        tot += amp
        amp *= 0.5
    return s / tot


def smoothstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


BRICK_VARIANTS = ("base1", "base2", "streak1", "streak2", "soot")


def brick_variants():
    """Grimy versions of the 1 m brick tile, each still tiling: base (the wet, dirty band
    splashed up from the ground, for the bottom metre), streak (dark runs down from the
    roof and the sills) and soot. Made once from the photo (make fetch-textures)."""
    src = os.path.normpath(os.path.join(HERE, "..", "..", "..", "models", "textures", "red_brick_03_diff_1k.png"))
    names = BRICK_VARIANTS + ("clean",)
    want = [os.path.join(TEX_DIR, "brick_%s.png" % v) for v in names]
    if all(os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(__file__) for p in want):
        return
    if not os.path.exists(src):
        sys.exit("make_alley: %s missing: run make fetch-textures" % src)
    w, h, rgb = read_png(src)
    L = 64                                   # the factor is made at L x L and stretched
    for name, path in zip(names, want):
        seed = names.index(name) * 17 + 3
        fac = [[1.0] * L for _ in range(L)]  # fac[row from the bottom][column]
        tint = (1.0, 1.0, 1.0)
        for j in range(L):
            v = (j + 0.5) / L
            for i in range(L):
                u = (i + 0.5) / L
                mott = pfbm2(u * 4, v * 4, 4, 4, seed)
                if name == "clean":
                    f = 1.0
                elif name.startswith("base"):
                    edge = 0.55 + 0.3 * (pfbm2(u * 4, 0.5, 4, 3, seed + 1) - 0.5) * 2
                    f = 0.38 + 0.62 * smoothstep(edge - 0.3, edge + 0.12, v)
                    f *= 0.85 + 0.25 * mott
                elif name.startswith("streak"):
                    f = 0.9 + 0.15 * mott
                    for k in range(3):
                        cx = hash3(k, seed, 1, 5)
                        wd = 0.03 + 0.07 * hash3(k, seed, 2, 5)
                        du = min(abs(u - cx), 1 - abs(u - cx))
                        wob = 0.5 + 0.5 * pnoise2(v * 6, k * 3.1, 6, seed + 9)
                        f *= 1 - 0.5 * wob * smoothstep(wd, wd * 0.3, du)
                else:
                    f = 0.55 + 0.4 * mott
                fac[j][i] = f
        if name.startswith("base"):
            tint = (0.92, 0.96, 0.9)
        out = bytearray(w * h * 3)
        for y in range(h):
            fy = (1 - (y + 0.5) / h) * L - 0.5        # image row 0 is the top
            j0 = int(math.floor(fy)) % L
            j1 = (j0 + 1) % L
            ty = fy - math.floor(fy)
            row = [fac[j0][i] * (1 - ty) + fac[j1][i] * ty for i in range(L)]
            fx_ = [0.0] * w
            for x in range(w):
                gx = (x + 0.5) / w * L - 0.5
                i0 = int(math.floor(gx)) % L
                tx = gx - math.floor(gx)
                fx_[x] = row[i0] * (1 - tx) + row[(i0 + 1) % L] * tx
            o = y * w * 3
            seg = rgb[o:o + w * 3]
            out[o:o + w * 3] = bytes(min(255, int(seg[k] * fx_[k // 3] * tint[k % 3] * WET_BRICK)) for k in range(w * 3))
        write_png(path, w, h, out)
        print("  wrote", os.path.relpath(path, HERE))


# ---------------------------------------------------------------- materials
def mat(*lines):
    return "      begin_material\n" + "".join("        %s\n" % l for l in lines) + "      end_material\n"


ASPHALT = mat(
    "color .05 .05 .05", "plastic", "plastic_ior 1.33", "roughness 0.6",
    "begin_texture noise", "  scale 30", "  octaves 6", "  ramp 0 .025 .025 .027", "  ramp 0.45 .06 .058 .056",
    "  ramp 0.7 .095 .09 .085", "  ramp 1 .15 .145 .135", "  bump 0.32", "end_texture")
WATER = mat("color .008 .008 .009", "plastic", "plastic_ior 1.33", "roughness 0.004")
WATER_FAR = mat("color .008 .008 .009", "plastic", "plastic_ior 1.33", "roughness 0.006",
                "begin_texture noise", "  scale 30", "  octaves 3", "  bump 0.012", "end_texture")
# plastic_ior 3.5 under the film (water is 1.33) and a little roughness (oil on water is smooth): artistic
#  liberties. At this grazing angle the film's top face reflects far more than its bottom face over water,
#  so the two waves hardly interfere and the colours wash out; a strong bottom reflection brings them back
OIL = mat("color .008 .008 .009", "plastic", "plastic_ior 3.5", "roughness 0.03",
          "thin_film 360 1.47", "thin_film_noise 1.3 0.7")
CONCRETE = mat(
    "color .2 .2 .2", "plastic", "plastic_ior 1.33", "roughness 0.18",
    "begin_texture noise", "  scale 5", "  octaves 5", "  ramp 0 .06 .058 .055", "  ramp 1 .17 .165 .155",
    "  bump 0.2", "end_texture")


def brick_mat(variant):
    """Wet brick: darker (the textures, WET_BRICK) and matte; only the runs of water down the
    streak panels keep a thin, sharper highlight."""
    tex = "%s/tex/brick_%s.png" % (REL, variant)
    rough = {"streak1": 0.28, "streak2": 0.28}.get(variant, 0.5)
    return mat("color .4 .25 .2", "plastic", "plastic_ior 1.2", "roughness %g" % rough,
               "texture_map %s" % tex, "normal_map %s_nor_gl_1k.png strength 1.2" % BRICK)


GARAGE_DARK = mat("color .012 .012 .011", "ambient 0 0 0", "phong 1", "specular 0")
GARAGE_FLOOR = mat("color .03 .03 .029", "plastic", "roughness 0.45")
PEEL_PAINT = mat(
    "color .5 .48 .42", "plastic", "roughness 0.5",
    "begin_texture turbulence", "  scale 6", "  octaves 5", "  ramp 0 .5 .48 .41", "  ramp 0.42 .42 .4 .34",
    "  ramp 0.52 .2 .09 .045", "  ramp 1 .11 .055 .03", "  bump 0.25", "end_texture")
RUST = mat(
    "color .2 .1 .06", "plastic", "roughness 0.5",
    "begin_texture turbulence", "  scale 5", "  octaves 5", "  ramp 0 .09 .06 .045", "  ramp 0.45 .2 .09 .045",
    "  ramp 0.75 .26 .12 .05", "  ramp 1 .14 .08 .05", "  bump 0.25", "end_texture")
RUST_PIPE = mat(
    "color .2 .1 .06", "plastic", "roughness 0.35",
    "begin_texture turbulence", "  scale 9", "  octaves 4", "  ramp 0 .07 .05 .045", "  ramp 0.5 .22 .1 .05",
    "  ramp 1 .3 .14 .06", "  bump 0.15", "end_texture")
IRON = mat(
    "color .05 .045 .04", "plastic", "roughness 0.45",
    "begin_texture turbulence", "  scale 7", "  octaves 4", "  ramp 0 .03 .03 .03", "  ramp 0.6 .06 .05 .045",
    "  ramp 1 .16 .08 .04", "  bump 0.15", "end_texture")
GALV = mat("metal .45 .45 .44", "roughness 0.38",
           "begin_texture noise", "  scale 14", "  ramp 0 .25 .25 .24", "  ramp 1 .55 .55 .53", "  bump 0.1", "end_texture")
DUMPSTER = mat(
    "color .05 .12 .07", "plastic", "roughness 0.4",
    "begin_texture turbulence", "  scale 4", "  octaves 5", "  ramp 0 .05 .13 .075", "  ramp 0.5 .045 .1 .06",
    "  ramp 0.62 .16 .08 .04", "  ramp 1 .09 .05 .03", "  bump 0.2", "end_texture")
DOOR_STEEL = mat(
    "color .15 .18 .2", "plastic", "roughness 0.4",
    "begin_texture turbulence", "  scale 5", "  octaves 5", "  ramp 0 .14 .17 .19", "  ramp 0.5 .11 .13 .15",
    "  ramp 0.6 .18 .085 .04", "  ramp 1 .1 .05 .03", "  bump 0.2", "end_texture")
BAG = mat("color .012 .012 .014", "plastic", "plastic_ior 1.5", "roughness 0.12")
LAMP_SHADE = mat("color .05 .07 .06", "plastic", "roughness 0.35")
LAMP_ARM = mat("color .03 .03 .03", "plastic", "roughness 0.4")
PAPER = mat("color .5 .48 .42", "plastic", "plastic_ior 1.33", "roughness 0.12",     # wet: glossy
            "texture_map %s/tex/newsprint.png" % REL)
CAN = mat("metal .75 .74 .72", "roughness 0.22")
CAN_RED = mat("color .35 .03 .02", "plastic", "plastic_ior 1.5", "roughness 0.2")
PACK = mat("color .5 .04 .03", "plastic", "plastic_ior 1.45", "roughness 0.3")
PACK_WHITE = mat("color .6 .58 .52", "plastic", "plastic_ior 1.45", "roughness 0.3")
BUTT = mat("color .55 .5 .4", "plastic", "roughness 0.6")
LEAF = mat("color .16 .08 .03", "plastic", "plastic_ior 1.33", "roughness 0.15")
# a film of water running down the bricks: a clear sheet, so the brick shows through and the
#  sheet adds a wet sheen (thin_walled: no inside, rays go straight through)
WET_SHEET = mat("color 1 1 1", "ambient 0 0 0", "phong 1", "reflectivity .04 .04 .04", "refract_extinct 1 1 1", "refract_index 1.33",
                "thin_walled on", "specular 0")
CAR_PARTS = [
    ("car_body", mat(
        "color .1 .09 .07", "plastic", "roughness 0.75", "sheen 0.25", "sheen_tint 0.5",
        "begin_texture turbulence", "  scale 3", "  octaves 5", "  ramp 0 .06 .055 .04", "  ramp 0.45 .1 .09 .07",
        "  ramp 0.7 .14 .13 .1", "  ramp 0.85 .12 .06 .03", "  ramp 1 .08 .04 .02", "  bump 0.06", "end_texture"),
     "dusty olive-brown paint, rust at the edges of the dust"),
    ("car_glass", mat("color .02 .02 .02", "plastic", "roughness 0.35", "sheen 0.4"), "dusty glass"),
    ("car_chrome", mat(
        "metal .62 .6 .56", "roughness 0.28",
        "begin_texture noise", "  scale 12", "  ramp 0 .35 .3 .25", "  ramp 0.5 .6 .58 .54", "  ramp 1 .7 .68 .64",
        "  bump 0.05", "end_texture"), "dull chrome: bumper, overriders, bezels"),
    ("car_lens", mat("color .5 .03 .02", "plastic", "plastic_ior 1.5", "roughness 0.1"), "red tail-light lenses"),
    ("car_plate", mat("color .35 .33 .25", "plastic", "roughness 0.55"), "faded licence plate"),
    ("car_rubber", mat("color .02 .02 .02", "plastic", "roughness 0.75"), "tyres"),
    ("car_trim", mat("color .01 .01 .01", "ambient 0 0 0", "phong 1", "specular 0"), "seams, recess, exhaust"),
]
RAIN = mat("color 1 1 1", "ambient 0 0 0", "phong 1", "reflectivity .04 .04 .04", "refract_extinct 1 1 1", "refract_index 1.33", "specular 0")


def glow(r, g, b):
    """A glowing surface: black, its emission only. It needs shading on (ambient and phong both given): a
    material with none is drawn unshaded (the path tracer's Whitted branch), and that
    ignores emission."""
    return mat("color 0 0 0", "ambient 0 0 0", "phong 1", "specular 0", "emission %.4g %.4g %.4g" % (r, g, b))


# ---------------------------------------------------------------- the pieces
def mesh_block(path, material, comment, smooth=0):
    return "    # %s\n    begin_mesh\n      file %s\n      smooth %d\n%s    end_mesh\n" % (comment, path, smooth, material)


def mesh_block_smooth(path, material, comment):
    return mesh_block(path, material, comment, 1)


def build_walls(rnd):
    """Brick walls in 1 m panels, each panel one of the grimy variants of the tile: the
    bottom metre the splashed band, whole columns streaked from the roof down, soot."""
    brick_variants()
    meshes = {v: Mesh() for v in ("clean",) + BRICK_VARIANTS}

    def variant(wall, col, row, top_row):
        if row == 0:
            return "base1" if hash3(col, wall, 0, 31) < 0.5 else "base2"
        hc = hash3(col, wall, 1, 31)
        if hc < 0.24 and row >= int(top_row * hash3(col, wall, 2, 31)):
            return "streak1" if hc < 0.12 else "streak2"
        if hash3(col, row, wall, 37) < 0.2:
            return "soot"
        return "clean"

    def wall_x(wall, x, z0, z1, y0, y1, face_plus, holes=()):
        """Panels on the plane x, z from z0 to z1 (z0 > z1), y0..y1; holes: (za, zb, ya, yb)."""
        zs = sorted({z0, z1} | {float(k) for k in range(int(math.floor(z1)) + 1, int(math.ceil(z0)))}
                    | {e for hz in holes for e in hz[:2] if z1 < e < z0}, reverse=True)
        ys = sorted({y0, y1} | {float(k) for k in range(int(math.ceil(y0)), int(math.floor(y1)) + 1) if y0 < k < y1}
                    | {e for hz in holes for e in hz[2:] if y0 < e < y1})
        top = int(y1)
        for a, b in zip(zs, zs[1:]):            # a > b
            for c, d in zip(ys, ys[1:]):
                zm, ym = (a + b) / 2, (c + d) / 2
                if any(hb < zm < ha and hc < ym < hd for ha, hb, hc, hd in holes):
                    continue
                m = meshes[variant(wall, int(math.floor(-zm)), int(math.floor(ym)), top)]
                pa, pb, pc, pd = (x, c, a), (x, c, b), (x, d, b), (x, d, a)
                uv = [(-a, c), (-b, c), (-b, d), (-a, d)]
                if face_plus:
                    m.quad(pa, pb, pc, pd, uv)
                else:
                    m.quad(pb, pa, pd, pc, [uv[1], uv[0], uv[3], uv[2]])

    def wall_z(wall, z, x0, x1, y0, y1, face_plus):
        """A wall across the alley on the plane z (x0 < x1), facing +z or -z."""
        xs = sorted({x0, x1} | {float(k) for k in range(int(math.ceil(x0)), int(math.floor(x1)) + 1) if x0 < k < x1})
        ys = sorted({y0, y1} | {float(k) for k in range(int(math.ceil(y0)), int(math.floor(y1)) + 1) if y0 < k < y1})
        for a, b in zip(xs, xs[1:]):
            for c, d in zip(ys, ys[1:]):
                m = meshes[variant(wall, int(math.floor(a)), int(math.floor((c + d) / 2)), int(y1))]
                pa, pb, pc, pd = (a, c, z), (b, c, z), (b, d, z), (a, d, z)
                uv = [(a, c), (b, c), (b, d), (a, d)]
                if face_plus:
                    m.quad(pa, pb, pc, pd, uv)
                else:
                    m.quad(pb, pa, pd, pc, [uv[1], uv[0], uv[3], uv[2]])

    g0, g1 = GAP
    # left wall, facing +x, broken by the cross passage
    wall_x(1, LW, Z_NEAR, g0, CURB_H, LW_H, True, holes=[DOOR_L])
    wall_x(1, LW, g1, Z_FAR, CURB_H, LW_H, True)
    # the cross passage: its two side walls and the far wall, lost in the dark
    wall_z(2, g0, LW - GAP_D, LW, 0, LW_H, False)
    wall_z(3, g1, LW - GAP_D, LW, 0, LW_H, True)
    wall_x(4, LW - GAP_D, g0, g1, 0, LW_H, True)
    # right wall, facing -x: the garage opening; it steps down at STEP_Z
    wall_x(5, RW, Z_NEAR, STEP_Z, 0, 8.0, False, holes=[(GAR_Z0, GAR_Z1, 0, GAR_H)])
    wall_x(5, RW, STEP_Z, Z_FAR, 0, 6.5, False)
    wall_z(6, STEP_Z, RW, RW + 4, 6.5, 8.0, False)              # the taller building's end
    # the far end: a wall across the alley, in the haze
    wall_z(7, Z_FAR, LW, RW, 0, 9.0, True)
    out = []
    for v, m in meshes.items():
        if m.f:
            out.append(mesh_block(m.write("wall_" + v), brick_mat(v), "brick walls: %s panels" % v))
    # copings along the wall tops: a ledge of concrete against the sky
    m = Mesh()
    m.box((LW - 0.05, LW_H, g0), (LW + 0.22, LW_H + 0.25, Z_NEAR))
    m.box((LW - 0.05, LW_H, Z_FAR), (LW + 0.22, LW_H + 0.25, g1))
    m.box((RW - 0.22, 8.0, STEP_Z), (RW + 0.05, 8.25, Z_NEAR))
    m.box((RW - 0.22, 6.5, Z_FAR), (RW + 0.05, 6.75, STEP_Z))
    out.append(mesh_block(m.write("copings"), CONCRETE, "copings on the wall tops"))
    # the curb / raised walk along the left wall, broken by the passage
    m = Mesh()
    m.box((LW, 0, g0), (CURB_X, CURB_H, Z_NEAR), faces="XYz")
    m.box((LW, 0, Z_FAR), (CURB_X, CURB_H, g1), faces="XYZ")
    out.append(mesh_block(m.write("curb"), CONCRETE, "raised walk along the left wall"))
    # the passage's floor
    m = Mesh()
    m.quad((LW - GAP_D, 0.004, g0), (LW + 0.01, 0.004, g0), (LW + 0.01, 0.004, g1), (LW - GAP_D, 0.004, g1))
    out.append(mesh_block(m.write("passage_floor"), ASPHALT, "the cross passage's floor"))
    return "".join(out)


def build_wet_streaks(rnd):
    """Water running down the walls: clear sheets just off the brick, wobbled, so they
    catch the lamps as streaks of sheen (the brick shows through)."""
    m = Mesh()

    def strip(x, sgn, z, w, ytop, ybot, seed):
        rows = max(2, int((ytop - ybot) / 0.05))
        cols = 3
        grid = []
        for j in range(rows + 1):
            y = ybot + (ytop - ybot) * j / rows
            t = j / rows
            # wider at the bottom where it spreads, narrowing to a trickle at the top
            ww = w * (0.35 + 0.65 * (1 - t)) * (0.7 + 0.6 * fbm2(y * 2.3, seed, 3, seed))
            zc = z + 0.04 * (fbm2(y * 1.7, seed + 4, 3, seed) - 0.5)
            row = []
            for i in range(cols + 1):
                s = i / cols - 0.5
                off = 0.0025 + 0.0015 * fbm2(y * 9, s * 4 + seed, 2, seed + 7)
                row.append(m.add_v((x + sgn * off, y, zc + s * ww)))
            grid.append(row)
        for j in range(rows):
            for i in range(cols):
                a, b, c, d = grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]
                m.f.append([a, d, c, b] if sgn > 0 else [a, b, c, d])

    for k in range(18):                      # left wall, the near stretch
        z = rnd.uniform(-17, 2.5)
        strip(LW, 1, z, rnd.uniform(0.08, 0.3), rnd.uniform(1.2, 7.5), CURB_H, 100 + k)
    strip(LW, 1, -3.4, 0.45, 1.6, CURB_H, 99)            # round the downspout's foot
    for k in range(10):                      # right wall
        z = rnd.choice([rnd.uniform(-1.6, 3.0), rnd.uniform(-20, -6.6)])
        strip(RW, -1, z, rnd.uniform(0.08, 0.28), rnd.uniform(1.0, 6.0), 0.0, 200 + k)
    return mesh_block_smooth(m.write("wet_streaks"), WET_SHEET, "water running down the walls (clear sheets: sheen)")


# ---------------------------------------------------------------- the ground: relief, puddles, oil
BASINS = [  # centre x z, radii x z, depth: dips in the asphalt where the water stands
    (0.45, -1.5, 1.0, 2.3, 0.03, 11),     # the big puddle in front of the camera (the oil is on it)
    (-0.35, -7.6, 1.2, 1.9, 0.022, 5),      # mirrors the lamp and the steam
    (0.9, -15.0, 1.4, 2.4, 0.02, 7),
    (-0.5, -22.5, 1.2, 3.0, 0.02, 9),
    (1.2, -31.0, 1.1, 2.6, 0.02, 3),
    (2.25, -6.6, 0.5, 1.3, 0.015, 15),      # in front of the garage
]
OIL_C, OIL_R = (0.55, -1.1), (0.6, 0.8)    # where it mirrors the cool side-door tube


def voronoi_edge(x, z, cell, seed):
    """Distance (metres) to the nearest cell border of a jittered grid, and the cell's id."""
    gx, gz = x / cell, z / cell
    ix, iz = math.floor(gx), math.floor(gz)
    d1 = d2 = 1e9
    id1 = 0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            cx, cz = ix + di, iz + dj
            px = cx + 0.15 + 0.7 * hash3(cx, cz, 1, seed)
            pz = cz + 0.15 + 0.7 * hash3(cx, cz, 2, seed)
            d = (px - gx) ** 2 + (pz - gz) ** 2
            if d < d1:
                d2, d1, id1 = d1, d, cx * 7919 + cz
            elif d < d2:
                d2 = d
    return (math.sqrt(d2) - math.sqrt(d1)) * 0.5 * cell, id1


def ground_h(x, z, crack_w):
    n1 = fbm2(x * 1.1 + 3, z * 1.1 + 5, 4, 1)
    n2 = fbm2(x * 7.0, z * 7.0, 3, 2)
    h = 0.012 + 0.008 * (n1 - 0.5) + 0.005 * (n2 - 0.5)
    t = (x - CURB_X) / 0.42                       # the gutter along the curb
    if t < 1:
        h -= 0.016 * (1 - t) ** 2
    for cx, cz, rx, rz, depth, seed in BASINS:
        dx, dz = (x - cx) / rx, (z - cz) / rz
        d2 = dx * dx + dz * dz
        if d2 < 3.0:
            d = math.sqrt(d2) + 0.5 * (fbm2(x * 1.7 + seed, z * 1.7 - seed, 4, seed) - 0.5)
            if d < 1:
                h -= depth * min(1.0, (1 - d) / 0.28)
    # cracked asphalt: plates at slightly different heights with grooves between them,
    #  where a mask says the surface has broken up (the rest is merely rough)
    mask = smoothstep(0.4, 0.58, fbm2(x * 0.55 + 11, z * 0.55 + 2, 3, 4))
    if mask > 0:
        wx = x + 0.07 * (fbm2(x * 2.5, z * 2.5, 3, 7) - 0.5)
        wz = z + 0.07 * (fbm2(x * 2.5 + 9, z * 2.5, 3, 8) - 0.5)
        e, cid = voronoi_edge(wx, wz, 0.5, 9)
        h += mask * (0.003 * (hash3(cid, 0, 0, 3) - 0.5) * 2 - 0.011 * max(0.0, 1 - e / crack_w))
    return h


def in_grate(x, z, pad=0.0):
    gx, gz, sx, sz = GRATE
    return abs(x - gx) < sx / 2 + pad and abs(z - gz) < sz / 2 + pad


def ripple(x, z, drops, cell=0.25):
    """Rain rings on the puddles: each drop a crest and a trough running outward."""
    h = 0.0
    for d in drops.get((int(math.floor(x / cell)), int(math.floor(z / cell))), ()):
        cx, cz, R, a = d
        r = math.sqrt((x - cx) ** 2 + (z - cz) ** 2)
        if r < R + 0.05:
            q = r - R
            h += a * (math.exp(-(q / 0.011) ** 2) - 0.55 * math.exp(-((q + 0.03) / 0.011) ** 2))
    return h


def oil_in(x, z):
    dx, dz = (x - OIL_C[0]) / OIL_R[0], (z - OIL_C[1]) / OIL_R[1]
    return math.sqrt(dx * dx + dz * dz) + 0.55 * (fbm2(x * 2.2 + 4, z * 2.2, 4, 41) - 0.5) < 1


def build_ground(rnd):
    out = []
    # rain drops on the near water, hashed into 0.25 m cells for the ripple sum
    drops = {}
    for _ in range(260):
        cx, cz = rnd.uniform(CURB_X, RW - 0.3), rnd.uniform(-5.5, 1.2)
        R = rnd.uniform(0.006, 0.1)
        a = 0.0022 * (1 - R / 0.13)
        for i in range(int(math.floor((cx - 0.16) / 0.25)), int(math.floor((cx + 0.16) / 0.25)) + 1):
            for j in range(int(math.floor((cz - 0.16) / 0.25)), int(math.floor((cz + 0.16) / 0.25)) + 1):
                drops.setdefault((i, j), []).append((cx, cz, R, a))
    zones = [  # z from, z to, step, height offset (each zone tucks 1 mm under the nearer one)
        (1.6, -7.0, 0.02, 0.0),
        (-6.95, -30.0, 0.05, -0.001),
        (-29.9, Z_FAR, 0.15, -0.002),
    ]
    water_near, water_far, oil = Mesh(), Mesh(), Mesh()
    wn_ids, wf_ids, oil_ids = {}, {}, {}

    def vid(mesh, ids, key, p):
        i = ids.get(key)
        if i is None:
            i = ids[key] = mesh.add_v(p)
        return i

    for zi, (za, zb, step, dy) in enumerate(zones):
        nx = int(round((RW - CURB_X) / step))
        nz = int(round((za - zb) / step))
        xs = [CURB_X + (RW - CURB_X) * i / nx for i in range(nx + 1)]
        zs = [za - (za - zb) * j / nz for j in range(nz + 1)]
        cw = max(0.012, 0.6 * step)
        H = [[ground_h(x, z, cw) + dy for x in xs] for z in zs]
        m = Mesh()
        base = len(m.v)
        for j, z in enumerate(zs):
            for i, x in enumerate(xs):
                m.v.append((x, H[j][i], z))
        for j in range(nz):
            for i in range(nx):
                xm, zm = (xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
                if in_grate(xm, zm):
                    continue
                a = base + j * (nx + 1) + i + 1
                # counter-clockwise from above: z decreases with j
                m.f.append([a, a + 1, a + nx + 2, a + nx + 1])
                if min(H[j][i], H[j][i + 1], H[j + 1][i], H[j + 1][i + 1]) > 0.0015 or in_grate(xm, zm, 0.02):
                    continue
                if zi == 0 and zm > -5.5:
                    # near water: each cell split 2 x 2 for the ripples; oil where the slick is
                    for sj in range(2):
                        for si in range(2):
                            xa = xs[i] + (xs[i + 1] - xs[i]) * si / 2
                            xb = xs[i] + (xs[i + 1] - xs[i]) * (si + 1) / 2
                            zA = zs[j] + (zs[j + 1] - zs[j]) * sj / 2
                            zB = zs[j] + (zs[j + 1] - zs[j]) * (sj + 1) / 2
                            on_oil = oil_in((xa + xb) / 2, (zA + zB) / 2)
                            mesh, ids = (oil, oil_ids) if on_oil else (water_near, wn_ids)
                            lift = 0.0005 if on_oil else 0.0
                            corners = []
                            for (px, pz) in ((xa, zA), (xb, zA), (xb, zB), (xa, zB)):
                                key = (round(px * 1000), round(pz * 1000))
                                corners.append(vid(mesh, ids, key, (px, lift + ripple(px, pz, drops), pz)))
                            mesh.f.append(corners)
                else:
                    corners = []
                    for (px, pz) in ((xs[i], zs[j]), (xs[i + 1], zs[j]), (xs[i + 1], zs[j + 1]), (xs[i], zs[j + 1])):
                        key = (zi, round(px * 1000), round(pz * 1000))
                        corners.append(vid(water_far, wf_ids, key, (px, dy * 0.5, pz)))
                    water_far.f.append(corners)
        out.append(mesh_block_smooth(m.write("ground_%d" % zi), ASPHALT,
                                     "asphalt, %.0f cm grid: dips, broken plates, cracks, the gutter" % (step * 100)))
    out.append(mesh_block_smooth(water_near.write("water_near"), WATER, "standing water in the dips, rain rings"))
    out.append(mesh_block_smooth(oil.write("oil"), OIL, "motor oil on the near puddle: a thin film that swirls into rainbows"))
    out.append(mesh_block(water_far.write("water_far"), WATER_FAR, "standing water further off"))
    return "".join(out)


def build_grate():
    """The storm grate the steam comes up through: an iron frame and bars over a pit,
    and a faint warm glow down in it (hot pipes) lighting the steam from below."""
    gx, gz, sx, sz = GRATE
    out = []
    m = Mesh()
    x0, x1, z0, z1 = gx - sx / 2, gx + sx / 2, gz - sz / 2, gz + sz / 2
    d = 0.6
    m.quad((x0, -d, z1), (x1, -d, z1), (x1, -d, z0), (x0, -d, z0))      # pit floor, faces up
    m.quad((x0, -d, z0), (x1, -d, z0), (x1, 0, z0), (x0, 0, z0))        # walls facing in
    m.quad((x1, -d, z1), (x0, -d, z1), (x0, 0, z1), (x1, 0, z1))
    m.quad((x0, -d, z1), (x0, -d, z0), (x0, 0, z0), (x0, 0, z1))
    m.quad((x1, -d, z0), (x1, -d, z1), (x1, 0, z1), (x1, 0, z0))
    out.append(mesh_block(m.write("grate_pit"), mat("color .03 .03 .03", "plastic", "roughness 0.6"), "the pit under the grate"))
    m = Mesh()
    f = 0.035
    m.box((x0 - f, -0.03, z0 - f), (x1 + f, 0.009, z0))
    m.box((x0 - f, -0.03, z1), (x1 + f, 0.009, z1 + f))
    m.box((x0 - f, -0.03, z0), (x0, 0.009, z1))
    m.box((x1, -0.03, z0), (x1 + f, 0.009, z1))
    nb = 11
    for k in range(nb):
        xc = x0 + sx * (k + 0.5) / nb
        m.box((xc - 0.011, -0.05, z0), (xc + 0.011, 0.008, z1))
    m.box((x0, -0.05, gz - 0.012), (x1, 0.0, gz + 0.012))
    out.append(mesh_block(m.write("grate"), IRON, "storm grate: frame and bars"))
    out.append("    # warm glow down in the pit: lights the steam from below through the bars\n"
               "    begin_light\n      position %.3f -0.35 %.3f\n      radius 0.06\n      falloff 0.6\n"
               "      spectrum blackbody 1700\n      color .5 .5 .5\n      shadow_samples 4\n    end_light\n" % (gx, gz))
    return "".join(out)


def build_garage():
    out = []
    x0, x1 = RW, RW + GAR_D
    z0, z1 = GAR_Z0, GAR_Z1
    m = Mesh()
    m.quad((x1, 0, z0), (x1, 0, z1), (x1, GAR_H, z1), (x1, GAR_H, z0))           # back wall, faces -x
    m.quad((x0, 0, z0), (x1, 0, z0), (x1, GAR_H, z0), (x0, GAR_H, z0))           # near side wall faces -z
    m.quad((x1, 0, z1), (x0, 0, z1), (x0, GAR_H, z1), (x1, GAR_H, z1))           # far side wall faces +z
    m.quad((x0, GAR_H, z0), (x1, GAR_H, z0), (x1, GAR_H, z1), (x0, GAR_H, z1))   # ceiling faces -y
    out.append(mesh_block(m.write("garage_shell"), GARAGE_DARK, "garage inside: dark, so only the car's tail catches light"))
    m = Mesh()
    m.quad((x0 - 0.02, 0.012, z0), (x1, 0.012, z0), (x1, 0.012, z1), (x0 - 0.02, 0.012, z1))
    out.append(mesh_block(m.write("garage_floor"), GARAGE_FLOOR, "garage floor (oil-stained concrete)"))
    # door frame: two posts and a lintel standing proud of the wall, rust under peeling paint
    m = Mesh()
    m.box((RW - 0.14, 0, z0 - 0.0), (RW + 0.1, GAR_H + 0.25, z0 + 0.26))
    m.box((RW - 0.14, 0, z1 - 0.26), (RW + 0.1, GAR_H + 0.25, z1))
    m.box((RW - 0.14, GAR_H, z1 - 0.26), (RW + 0.1, GAR_H + 0.3, z0 + 0.26))
    out.append(mesh_block(m.write("garage_frame"), PEEL_PAINT, "garage door frame, peeling paint over rust"))
    # the roll-up door, stuck part way down: corrugated slats, rusted through at the bottom
    m = Mesh()
    y = DOOR_B
    k = 0
    while y < GAR_H - 0.01:
        dx = 0.018 if k % 2 else 0.0
        m.box((RW + 0.12 + dx, y, z1 + 0.03), (RW + 0.15 + dx, min(GAR_H, y + 0.078), z0 - 0.03))
        y += 0.078
        k += 1
    m.box((RW + 0.1, DOOR_B - 0.05, z1 + 0.03), (RW + 0.19, DOOR_B, z0 - 0.03))            # bottom bar
    m.box((RW + 0.2, GAR_H - 0.05, z1 + 0.02), (RW + 0.62, GAR_H + 0.3, z0 - 0.02))         # the drum's housing
    out.append(mesh_block(m.write("garage_door"), RUST, "roll-up door, stuck part way down"))
    # the car: traced from its six-view model sheet (car_build.py writes obj/car_*.obj); y up,
    #  tail toward -z, 5.2 m long, centred. Turned so the tail faces the alley, parked nose-in.
    cz = CAR_Z
    for part, material, comment in CAR_PARTS:
        out.append("    # car: %s\n    begin_mesh\n      file %s/obj/%s.obj\n      smooth 1\n      rotate 0 90 0\n"
                   "      translate %.3f 0 %.3f\n%s    end_mesh\n" % (comment, REL, part, CAR_TAIL + 2.6, cz, material))
    return "".join(out)


def crumple_sheet(m, cx, cz, ang, W, Hh, amp, seed, lift_fn=None, nu=34, nv=26, y0=0.0025):
    grid = []
    for j in range(nv + 1):
        row = []
        for i in range(nu + 1):
            u, v = i / nu, j / nv
            lx, lz = (u - 0.5) * W, (v - 0.5) * Hh
            crumple = amp * (fbm2(u * 6, v * 6, 4, seed) - 0.4) \
                + 0.45 * amp * abs(math.sin(u * 11 + 1.2 + 3 * v) * math.sin(v * 8 - 2 * u)) \
                + 0.5 * amp * max(0.0, 1 - abs(u - 0.52 - 0.1 * v) * 14)        # a hard crease
            lift = lift_fn(u, v) if lift_fn else 0.0
            x = cx + lx * math.cos(ang) - lz * math.sin(ang)
            z = cz + lx * math.sin(ang) + lz * math.cos(ang)
            # soggy: it lies on the asphalt (or floats on the puddle), only wrinkled
            y = max(0.0, ground_h(x, z, 0.02)) + y0 + max(0.0, crumple + lift)
            row.append(m.add_v((x, y, z), (u, 1 - v)))
        grid.append(row)
    for j in range(nv):
        for i in range(nu):
            m.f.append([grid[j][i], grid[j + 1][i], grid[j + 1][i + 1], grid[j][i + 1]])


def paper_ball(m, c, r, seed):
    rows, segs = 14, 24
    rings = []
    for j in range(rows + 1):
        th = math.pi * j / rows
        ring = []
        for k in range(segs + 1):
            ph = 2 * math.pi * k / segs
            kk = k % segs
            rr = r * (0.75 + 0.5 * fbm2(kk * 0.55 + seed, j * 0.6, 3, seed)
                      + 0.12 * abs(math.sin(kk * 1.9 + j * 1.3)))
            if j in (0, rows):
                rr = r * 0.8
            ring.append(m.add_v((c[0] + rr * math.sin(th) * math.cos(ph), c[1] + 0.8 * rr * math.cos(th),
                                 c[2] + rr * math.sin(th) * math.sin(ph)), (k / segs, 1 - j / rows)))
        rings.append(ring)
    for j in range(rows):
        for k in range(segs):
            m.f.append([rings[j][k], rings[j][k + 1], rings[j + 1][k + 1], rings[j + 1][k]])


def build_props(rnd):
    out = []
    # downspout on the left wall, with its elbow onto the walk
    m = Mesh()
    for px, pz in ((LW + 0.12, -3.4), (LW + 0.12, -13.3)):
        m.tube([(px, LW_H, pz), (px, 0.75, pz), (px + 0.06, 0.5, pz), (px + 0.28, 0.32, pz), (px + 0.42, 0.27, pz)],
               0.055, segs=24)
        for y in (1.2, 3.4, 5.6, 7.8, 10.0):
            m.tube([(px - 0.02, y, pz), (px + 0.005, y, pz)], 0.07, segs=24)       # brackets
    # pipes along the right wall: a run at 3.2 m and risers, and a gas pipe low on the left
    for y, za, zb, r in ((3.25, -9.6, -40.0, 0.05), (4.1, -21.5, -48.0, 0.035)):
        m.tube([(RW - 0.09, y, za), (RW - 0.09, y, zb)], r, segs=24)
        z = za
        while z > zb:
            m.tube([(RW - 0.09, y, z), (RW, y, z)], r * 1.4, segs=24)
            z -= 2.2
    for z in (-13.4, -18.2, -27.0):
        m.tube([(RW - 0.08, 0.05, z), (RW - 0.08, 3.25, z), (RW - 0.03, 3.25 + 0.05, z)], 0.04, segs=24)
    m.tube([(LW + 0.08, CURB_H + 0.45, 2.0), (LW + 0.08, CURB_H + 0.45, -12.6), (LW + 0.08, 2.4, -12.9),
            (LW + 0.08, 2.4, -26.0)], 0.03, segs=24)
    out.append(mesh_block_smooth(m.write("pipes"), RUST_PIPE, "downspouts, pipe runs and risers"))
    # the back door on the left wall with its wall-pack light (it lights the car's tail
    #  through the gap under the garage door)
    za, zb, ya, yb = DOOR_L
    m = Mesh()
    m.box((LW - 0.04, ya, zb), (LW + 0.035, yb, za))
    out.append(mesh_block(m.write("back_door"), DOOR_STEEL, "steel back door"))
    m = Mesh()
    m.box((LW, ya, za), (LW + 0.07, yb + 0.07, za + 0.07))
    m.box((LW, ya, zb - 0.07), (LW + 0.07, yb + 0.07, zb))
    m.box((LW, yb, zb - 0.07), (LW + 0.07, yb + 0.07, za + 0.07))
    m.box((LW, yb + 0.35, (za + zb) / 2 - 0.13), (LW + 0.16, yb + 0.6, (za + zb) / 2 + 0.13))   # the wall pack
    out.append(mesh_block(m.write("back_door_frame"), IRON, "door frame and the wall-pack's housing"))
    # the trash can, and a dumpster against the right wall
    m = Mesh()
    dent = lambda a, t: 1.0 + 0.04 * math.sin(3 * a + 1.3) * math.sin(math.pi * t) - 0.03 * math.cos(7 * a) * t
    m.cylinder((RW - 0.34, 0, -10.0), 0.27, 0.74, segs=32, dent=dent)
    m.cylinder((RW - 0.34, 0.74, -10.0), 0.29, 0.05, segs=32)
    out.append(mesh_block_smooth(m.write("trash_can"), GALV, "galvanised trash can"))
    m = Mesh()
    dz0, dz1, dx0, dx1 = -10.55, -12.45, RW - 1.15, RW - 0.06
    m.box((dx0 + 0.04, 0.16, dz1), (dx1, 1.12, dz0))                 # the body
    m.box((dx0, 0.95, dz1 - 0.03), (dx0 + 0.04, 1.15, dz0 + 0.03))   # the lip
    m.box((dx0 - 0.06, 0.55, dz1 + 0.3), (dx0 + 0.04, 0.62, dz0 - 0.3))   # the side bar
    out.append(mesh_block(m.write("dumpster"), DUMPSTER, "dumpster: green paint gone to rust"))
    m = Mesh()
    # its lids: two plastic flaps, one propped open on a bag
    m.quad((dx0, 1.16, dz0), (dx1, 1.2, dz0), (dx1, 1.2, (dz0 + dz1) / 2), (dx0, 1.16, (dz0 + dz1) / 2))
    m.quad((dx0, 1.16, (dz0 + dz1) / 2), (dx1, 1.2, (dz0 + dz1) / 2), (dx1, 1.38, dz1), (dx0, 1.3, dz1))
    for x in (dx0 + 0.1, dx1 - 0.1):
        for z in (dz0 - 0.1, dz1 + 0.1):
            m.cylinder((x, 0.0, z), 0.07, 0.16, segs=12)
    out.append(mesh_block(m.write("dumpster_lids"), BAG, "dumpster lids and casters"))
    m = Mesh()
    cx, cz = RW - 0.45, -12.85         # a bag slumped at the dumpster's end
    rows, segs = 12, 24
    rings = []
    for j in range(rows + 1):
        th = math.pi * j / rows
        ring = []
        for k in range(segs):
            ph = 2 * math.pi * k / segs
            r = 0.3 * (1 + 0.22 * (fbm2(k * 0.4, j * 0.4, 3, 5) - 0.5))
            y = 0.26 * (1 - math.cos(th)) * (0.8 + 0.2 * math.sin(th))
            rr = r * math.sin(th) * (1.0 if y > 0.05 else 1.08)
            ring.append(m.add_v((cx + rr * math.cos(ph), max(0.0, y), cz + rr * math.sin(ph))))
        rings.append(ring)
    for j in range(rows):
        for k in range(segs):
            k2 = (k + 1) % segs
            m.f.append([rings[j][k], rings[j][k2], rings[j + 1][k2], rings[j + 1][k]])
    out.append(mesh_block_smooth(m.write("garbage_bag"), BAG, "black garbage bag"))
    # electrical box and conduit on the right wall, near the garage
    m = Mesh()
    m.box((RW - 0.12, 2.0, -3.5), (RW, 2.55, -3.1))
    m.tube([(RW - 0.05, 2.55, -3.3), (RW - 0.05, 8.0, -3.3)], 0.02, segs=8)
    out.append(mesh_block(m.write("electric_box"), mat("metal .4 .4 .38", "roughness 0.5"), "electrical box"))
    # the side door in the plastered patch (the fluorescent tube is over it: build_lamps)
    m = Mesh()
    m.box((RW - 0.04, 0.0, SIDE_DOOR[1]), (RW - 0.005, 2.15, SIDE_DOOR[0]))
    out.append(mesh_block(m.write("side_door"), DOOR_STEEL, "steel side door"))
    m = Mesh()
    m.box((RW - 0.07, 0.0, SIDE_DOOR[0]), (RW - 0.01, 2.22, SIDE_DOOR[0] + 0.07))
    m.box((RW - 0.07, 0.0, SIDE_DOOR[1] - 0.07), (RW - 0.01, 2.22, SIDE_DOOR[1]))
    m.box((RW - 0.07, 2.15, SIDE_DOOR[1] - 0.07), (RW - 0.01, 2.22, SIDE_DOOR[0] + 0.07))
    out.append(mesh_block(m.write("side_door_frame"), IRON, "its frame"))
    # a plastered patch on the right wall, its paint peeling
    m = Mesh()
    m.quad((RW - 0.015, 0.0, -11.2), (RW - 0.015, 0.0, -14.6), (RW - 0.015, 3.6, -14.6), (RW - 0.015, 3.8, -11.2))
    out.append(mesh_block(m.write("plaster_patch"), PEEL_PAINT, "a plastered patch, its paint peeling"))
    out.append(build_fire_escape())
    # newspapers: the soggy broadsheet in the left foreground, a second sheet up the alley,
    #  two crumpled balls of it
    newsprint(os.path.join(TEX_DIR, "newsprint.png"))
    m = Mesh()
    crumple_sheet(m, -0.3, -0.2, math.radians(-18), 0.8, 0.58, 0.009, 17,
                  lambda u, v: 0.012 * max(0.0, u - 0.85) / 0.15, nu=60, nv=44)    # one corner curls
    crumple_sheet(m, 1.95, -3.2, math.radians(25), 0.6, 0.44, 0.008, 29, nu=30, nv=22)
    crumple_sheet(m, -1.2, -2.6, math.radians(70), 0.45, 0.35, 0.012, 37, nu=24, nv=18,
                  lift_fn=lambda u, v: 0.015 * u)
    paper_ball(m, (-1.05, 0.06, -1.25), 0.075, 3)
    paper_ball(m, (2.35, 0.05, -2.9), 0.065, 8)
    out.append(mesh_block_smooth(m.write("newspaper"), PAPER, "soggy newspaper: sheets and crumpled balls"))
    # crushed cans along the gutter, by the puddle and by the can
    plain, red = Mesh(), Mesh()
    for k, (x, z, rot) in enumerate(((-1.33, -1.55, 30), (-1.25, -4.6, 75), (1.9, -3.6, -60), (2.45, -9.5, 15),
                                     (-1.38, -0.4, -40))):
        m = red if k in (1, 3) else plain
        segs, rows = 20, 10
        a0 = math.radians(rot)
        rings = []
        for j in range(rows + 1):
            t = j / rows
            ring = []
            for kk in range(segs):
                ph = 2 * math.pi * kk / segs
                squash = 1 - 0.35 * math.exp(-((t - 0.55) / 0.15) ** 2) * (0.5 + 0.5 * math.cos(ph))
                r = 0.033 * squash
                lx = (t - 0.5) * 0.122
                ly = 0.031 + r * math.sin(ph)
                lz = r * math.cos(ph)
                ring.append(m.add_v((x + lx * math.cos(a0) - lz * math.sin(a0), ly, z + lx * math.sin(a0) + lz * math.cos(a0))))
            rings.append(ring)
        for j in range(rows):
            for kk in range(segs):
                k2 = (kk + 1) % segs
                m.f.append([rings[j][kk], rings[j][k2], rings[j + 1][k2], rings[j + 1][kk]])
        m.f.append(list(reversed(rings[0])))
        m.f.append(list(rings[-1]))
    out.append(mesh_block_smooth(plain.write("cans"), CAN, "crushed cans"))
    out.append(mesh_block_smooth(red.write("cans_red"), CAN_RED, "crushed cans, red paint"))
    # a crushed cigarette pack in the gutter and butts along it
    m, top = Mesh(), Mesh()
    px, pz, a = -1.22, -0.95, math.radians(35)
    def rot(lx, ly, lz):
        return (px + lx * math.cos(a) - lz * math.sin(a), ly, pz + lx * math.sin(a) + lz * math.cos(a))
    W, Hh, D = 0.056, 0.022, 0.088
    corners = lambda x0, x1, y0, y1, z0, z1: [rot(x, y, z) for x, y, z in (
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))]
    def boxr(mesh, c, sq=0.0):
        c = [(p[0], p[1] - (sq if p[1] > 0.012 and i in (2, 6) else 0), p[2]) for i, p in enumerate(c)]
        for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (3, 7, 6, 2), (0, 4, 7, 3), (1, 2, 6, 5)):
            mesh.f.append([mesh.add_v(c[i]) for i in f])
    boxr(m, corners(-W / 2, W / 2, 0.003, Hh, -D / 2, D * 0.2), 0.008)
    boxr(top, corners(-W / 2, W / 2, 0.003, Hh * 0.9, D * 0.2, D / 2), 0.006)
    out.append(mesh_block(m.write("pack"), PACK, "a crushed cigarette pack"))
    out.append(mesh_block(top.write("pack_top"), PACK_WHITE, "its white top"))
    m = Mesh()
    for k in range(9):
        x = CURB_X + rnd.uniform(0.03, 0.4) if k < 6 else rnd.uniform(-0.6, 2.5)
        z = rnd.uniform(-6, 0.8) if k < 6 else rnd.uniform(-3, 0.5)
        a = rnd.uniform(0, math.pi)
        e = (x + 0.03 * math.cos(a), 0.008, z + 0.03 * math.sin(a))
        m.tube([(x, 0.008, z), e], 0.0042, segs=24)
    out.append(mesh_block_smooth(m.write("butts"), BUTT, "cigarette butts"))
    # wet leaves: along the curb, the puddle's edge and the wall
    m = Mesh()
    for _ in range(260):
        side = rnd.random()
        if side < 0.5:
            x, z = CURB_X + rnd.uniform(0.0, 0.5), rnd.uniform(-14, 1.5)
        elif side < 0.8:
            x, z = rnd.uniform(-1.6, 2.6), rnd.uniform(-6, 1.5)
        else:
            x, z = RW - rnd.uniform(0.05, 0.5), rnd.uniform(-12, 0)
        s = rnd.uniform(0.035, 0.07)
        a = rnd.uniform(0, 2 * math.pi)
        y = max(0.0, ground_h(x, z, 0.012)) + 0.0025 + rnd.uniform(0, 0.003)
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


def build_fire_escape():
    """An iron fire escape on the left wall: landings, railings and stairs between them."""
    m = Mesh()
    za, zb = FIRE_Z
    dep = 1.05
    xa, xb = LW, LW + dep
    for k, y in enumerate((3.6, 6.4, 9.2)):
        m.box((xa, y - 0.06, zb), (xb, y, za))                       # the landing's frame edge
        for i in range(14):                                          # slats
            z = zb + (za - zb) * (i + 0.5) / 14
            m.box((xa, y - 0.02, z - 0.015), (xb, y, z + 0.015))
        for z in [zb + (za - zb) * i / 6 for i in range(7)]:         # posts
            m.box((xb - 0.03, y, z - 0.015), (xb, y + 0.95, z + 0.015))
        m.box((xb - 0.035, y + 0.92, zb), (xb + 0.005, y + 0.97, za))   # top rail
        m.box((xb - 0.03, y + 0.45, zb), (xb, y + 0.48, za))             # mid rail
        for z in (za, zb):
            m.box((xa, y + 0.92, z - 0.015), (xb, y + 0.97, z + 0.015))
        # brackets under the landing
        for z in (za - 0.2, zb + 0.2):
            m.tube([(xa, y - 0.8, z), (xb - 0.1, y - 0.05, z)], 0.02, segs=6)
        if k < 2:   # the stair up to the next landing, along the wall
            y1 = y + 2.8
            s0, s1 = (za - 0.15, zb + 1.2) if k % 2 == 0 else (zb + 1.2, za - 0.15)
            for x in (xa + 0.12, xa + 0.72):
                m.tube([(x, y, s0), (x, y1, s1)], 0.025, segs=6)
            for i in range(14):
                t = (i + 0.5) / 14
                zz, yy = s0 + (s1 - s0) * t, y + (y1 - y) * t
                m.box((xa + 0.12, yy - 0.015, zz - 0.06), (xa + 0.72, yy + 0.005, zz + 0.06))
    # the drop ladder, drawn up under the first landing
    for x in (xa + 0.75, xa + 0.98):
        m.tube([(x, 1.9, zb + 0.3), (x, 3.55, zb + 0.3)], 0.016, segs=6)
    for i in range(7):
        y = 2.0 + i * 0.24
        m.tube([(xa + 0.75, y, zb + 0.3), (xa + 0.98, y, zb + 0.3)], 0.011, segs=6)
    return mesh_block(m.write("fire_escape"), IRON, "fire escape")


LAMP_CONE = (34, 12)          # the shaded lamps' cone: half-angle, soft edge (degrees)
LAMPS = [
    # x, y, z of the bulb, spectrum, light strength, bulb radiance
    ((-0.95, 4.35, -14.6), "blackbody 2300", 2.3, (60, 30, 9)),    # the hero lamp, behind the steam (the oil's colours come from the tube)
    ((-1.3, 4.4, -0.6), "blackbody 2100", 0.6, (60, 28, 7)),       # above the frame: the foreground
    ((-1.3, 4.6, -7.0), "blackbody 2200", 0.75, (60, 29, 8)),      # just above the frame
    ((-1.25, 4.4, -21.5), "blackbody 2200", 0.8, (50, 26, 8)),
    ((-1.3, 4.5, -28.5), "blackbody 2000", 0.55, (40, 18, 3)),
    ((-1.3, 4.5, -37.0), "blackbody 2000", 0.5, (40, 18, 3)),
    ((-1.3, 4.5, -45.5), "blackbody 2000", 0.45, (40, 18, 3)),
    ((-1.3, 4.5, -54.0), "blackbody 2000", 0.45, (40, 18, 3)),
]


def build_lamps():
    out = []
    shade, arm = Mesh(), Mesh()
    for (x, y, z), spec, strength, bulb in LAMPS:
        wall = LW if x < 0.5 else RW
        sgn = 1 if wall == LW else -1
        arm.tube([(wall, y - 0.6, z), (wall + sgn * 0.15, y - 0.2, z), (wall + sgn * 0.35, y + 0.35, z),
                  (x - sgn * 0.35, y + 0.42, z), (x, y + 0.3, z), (x, y + 0.2, z)], 0.025, segs=24)
        segs = 28
        top = [shade.add_v((x + 0.06 * math.cos(2 * math.pi * k / segs), y + 0.2, z + 0.06 * math.sin(2 * math.pi * k / segs))) for k in range(segs)]
        rim = [shade.add_v((x + 0.3 * math.cos(2 * math.pi * k / segs), y - 0.02, z + 0.3 * math.sin(2 * math.pi * k / segs))) for k in range(segs)]
        for k in range(segs):
            k2 = (k + 1) % segs
            shade.f.append([top[k], top[k2], rim[k2], rim[k]])
        shade.f.append(list(top))
        # a shaded lamp throws a cone: a pool of light on the street, dark between the lamps,
        #  the far wall above the pool and the garage side outside it. The hero lamp's cone
        #  leans toward the camera, so it backlights the steam over the grate
        if (x, y, z) == LAMPS[0][0]:                      # through the steam, toward the camera
            gx, gz = GRATE[:2]
            aim = "%.3f %.3f %.3f" % norm(vsub((gx, 1.2, gz), (x, y, z)))
        elif z > -2:                                       # the foreground lamp: on the street, not the wall
            aim = "0.45 -1 -0.15"
        else:
            aim = "0.1 -1 0"
        out.append(
            "    # lamp at z %.0f: %s\n"
            "    begin_light\n      position %.3f %.3f %.3f\n      radius 0.075\n      falloff 4\n"
            "      spot_direction %s\n      spot_angle %g\n      spot_falloff %g\n"
            "      spectrum %s\n      color %.3f %.3f %.3f\n      shadow_samples 4\n    end_light\n"
            "    begin_sphere\n      position %.3f %.3f %.3f\n      radius 0.055\n%s    end_sphere\n"
            % (z, spec, x, y, z, aim, LAMP_CONE[0], LAMP_CONE[1], spec, 1.5 * strength, 1.5 * strength, 1.5 * strength,
               x, y, z, glow(*bulb)))
    out.append(mesh_block(shade.write("lamp_shades"), LAMP_SHADE, "lamp shades"))
    out.append(mesh_block_smooth(arm.write("lamp_arms"), LAMP_ARM, "gooseneck arms"))
    # the wall pack over the back door: low and warm, it reaches under the garage door
    za, zb, ya, yb = DOOR_L
    wz = (za + zb) / 2
    out.append(
        "    # the wall pack over the back door (it lights the car's tail under the garage door)\n"
        "    begin_light\n      position %.3f %.3f %.3f\n      radius 0.04\n      falloff 3\n"
        "      spot_direction %.3f %.3f %.3f\n      spot_angle 16\n      spot_falloff 6\n"
        "      spectrum blackbody 2500\n      color .9 .9 .9\n      shadow_samples 4\n    end_light\n"
        % (LW + 0.2, yb + 0.33, wz, *norm(vsub((CAR_TAIL, 0.55, CAR_Z), (LW + 0.2, yb + 0.33, wz)))))
    m = Mesh()
    m.quad((LW + 0.161, yb + 0.37, wz + 0.1), (LW + 0.161, yb + 0.37, wz - 0.1), (LW + 0.161, yb + 0.58, wz - 0.1),
           (LW + 0.161, yb + 0.58, wz + 0.1))
    out.append(mesh_block(m.write("wall_pack_lens"), glow(14, 9, 4), "the wall pack's lens"))
    # a side door on the right wall with a bare fluorescent tube over it: the one broad-spectrum,
    #  cool light in the alley. Sodium is nearly one wavelength, so a thin film can't split it; this
    #  tube is placed where its reflection crosses the oil slick (mirror image found with project())
    tz0, tz1, ty = SIDE_TUBE
    out.append(
        "    # the fluorescent tube over the side door (cool, broad spectrum: the oil's colours)\n"
        "    begin_light\n      position %.3f %.3f %.3f\n      size %.2f 0.05\n      normal -1 0 0\n      falloff 3\n"
        "      spectrum fluorescent\n      color .7 .7 .7\n      shadow_samples 4\n    end_light\n"
        % (RW - 0.09, ty, (tz0 + tz1) / 2, tz0 - tz1))
    m = Mesh()
    m.tube([(RW - 0.07, ty, tz0), (RW - 0.07, ty, tz1)], 0.017, segs=24)
    out.append(mesh_block_smooth(m.write("side_tube"), glow(2.2, 2.6, 2.8),
                                 "the tube's glow"))
    m = Mesh()
    m.box((RW - 0.05, ty + 0.03, tz1 - 0.05), (RW, ty + 0.07, tz0 + 0.05))           # the batten
    for z in (tz0 + 0.02, tz1 - 0.02):
        m.box((RW - 0.09, ty - 0.03, z - 0.02), (RW, ty + 0.05, z + 0.02))           # end caps
    out.append(mesh_block(m.write("side_tube_fixture"), IRON, "the tube's batten and caps"))
    # the cross passage: a sodium lamp down it, spilling out across the alley
    out.append(
        "    # a sodium lamp down the cross passage\n"
        "    begin_light\n      position %.3f 3.6 %.3f\n      radius 0.08\n      falloff 4\n"
        "      spectrum sodium\n      color .5 .5 .5\n      shadow_samples 4\n    end_light\n"
        % (LW - 3.0, (GAP[0] + GAP[1]) / 2))
    # lit windows up on the right wall: an old tungsten bulb behind dirty glass
    m, frames = Mesh(), Mesh()
    for wz0, wz1, wy0, wy1, c in ((-17.6, -16.2, 3.3, 4.8, .3), (-25.2, -24.0, 4.6, 5.9, .18)):
        out.append(
            "    # a lit window up on the right wall (tungsten behind dirty glass)\n"
            "    begin_light\n      position %.3f %.3f %.3f\n      size %.2f %.2f\n      normal -1 0 0\n      falloff 3\n"
            "      spectrum blackbody 2600\n      color %g %g %g\n      shadow_samples 4\n    end_light\n"
            % (RW - 0.05, (wy0 + wy1) / 2, (wz0 + wz1) / 2, wz0 - wz1 - 0.1, wy1 - wy0 - 0.1, c, c, c))
        m.quad((RW - 0.01, wy0, wz0), (RW - 0.01, wy0, wz1), (RW - 0.01, wy1, wz1), (RW - 0.01, wy1, wz0))
        frames.box((RW - 0.1, wy0 - 0.08, wz1 - 0.06), (RW, wy0, wz0 + 0.06))           # sill
        frames.box((RW - 0.06, wy1, wz1 - 0.06), (RW, wy1 + 0.1, wz0 + 0.06))           # lintel
        frames.box((RW - 0.04, wy0, (wz0 + wz1) / 2 - 0.025), (RW - 0.01, wy1, (wz0 + wz1) / 2 + 0.025))   # mullion
        frames.box((RW - 0.04, (wy0 + wy1) / 2 - 0.02, wz1), (RW - 0.01, (wy0 + wy1) / 2 + 0.02, wz0))
    out.append(mesh_block(m.write("window"), glow(1.9, 1.2, 0.55), "the windows' glow"))
    out.append(mesh_block(frames.write("window_frames"), CONCRETE, "sills, lintels and mullions"))
    return "".join(out)


def build_steam(rise=0.6, drift=0.0):
    """Sewer steam up through the grate: thin, torn curtains (the noise's level set, as flame
    sheets but cold and white, at low density so the core stays translucent), drawn out
    upward, narrow at the grate and spreading as they rise. Backlit by the hero lamp behind
    it, the steam scatters forward (g) so its edges glow. `rise` is how far the noise has
    risen and `drift` how far a slight breeze has carried it toward +x (numbers for the
    still, expressions over t in a movie)."""
    gx, gz, sx, sz = GRATE

    def ex(v, k):            # -v + k, as a number or a movie.py {expression}
        return "%.3f" % (k - v) if isinstance(v, (int, float)) else "{%g-(%s)}" % (k, v)
    out = []
    for i, (lo, hi, dens, sheet, scale, taper, ef, hf, thr) in enumerate((
            # bounds (box), density, flame_sheet T W I (thin sheets of the noise's level set),
            #  noise scale, taper, edge falloff, height falloff, threshold (tears the sheets)
            ((gx - 0.6, -0.9, gz - 0.65), (gx + 0.75, 4.6, gz + 0.65), 0.85, "0.5 0.035 0.0", 2.6, 0.55, 1.0, 1.4, 0.28),
            ((gx - 0.35, -0.35, gz - 0.28), (gx + 0.45, 1.3, gz + 0.28), 0.8, "0.5 0.035 0.01", 3.0, 0.0, 1.0, 1.0, 0.2),
    )):
        out.append(
            "    # steam %d: curtains rising from the grate\n"
            "    begin_volume\n      box %.2f %.2f %.2f  %.2f %.2f %.2f\n      density %g\n      albedo .97 .97 .97\n"
            "      g 0.86\n      density_noise %g 6 2.2\n      noise_stretch 1 0.38 1\n      flame_sheet %s\n"
            "      density_threshold %g\n      offset %s %s %d\n      edge_falloff %g\n      height_falloff %g\n"
            "      taper %g\n    end_volume\n"
            % (i + 1, lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], dens, scale, sheet, thr,
               ex(drift, 13 * i), ex(rise, 0), 7 * i, ef, hf, taper))
    return "".join(out)


def build_rain(rnd, count, shutter_dt=1 / 48.0, still=True):
    """Light rain: small glass drops, each streaked by its motion over the shutter."""
    vel = (0.35, -6.5, 0.0)
    lines = ["    # light rain: %d drops, each blurred along its fall during a 1/48 s shutter\n" % count]
    for _ in range(count):
        z = EYE[2] - 0.6 - 26 * rnd.random() ** 1.6
        x = rnd.uniform(LW + 0.05, RW - 0.05)
        y = rnd.uniform(0.05, 7.0)
        r = rnd.uniform(0.0018, 0.003)
        e = vadd((x, y, z), vmul(vel, shutter_dt))
        lines.append(
            "    begin_sphere\n      position %.3f %.3f %.3f\n      radius %.4f\n      motion_sphere %.3f %.3f %.3f %.4f\n%s    end_sphere\n"
            % (x, y, z, r, e[0], e[1], e[2], r, RAIN))
    return "".join(lines)


def scene(xres=1280, n=8, rain=1400, seed=66, movie=None):
    """The scene as .ray text: the still, or with `movie` (alley_movie.py) the movie's
    scene for movie.py: its animation block, the event's objects and the moving camera,
    rain and steam as {expressions} over t."""
    rnd = random.Random(seed)
    os.makedirs(TEX_DIR, exist_ok=True)
    parts = []
    for name, f in (("walls", lambda: build_walls(rnd)),
                    ("ground", lambda: build_ground(rnd)), ("grate", build_grate), ("garage", build_garage),
                    ("props", lambda: build_props(rnd)), ("lamps", build_lamps),
                    ("steam", (lambda: build_steam(*movie.steam)) if movie else build_steam),
                    ("rain", (lambda: movie.rain(rnd, rain)) if movie else (lambda: build_rain(rnd, rain)))):
        t0 = time.time()
        parts.append(f())
        print("  %-8s %.1f s" % (name, time.time() - t0))
    body = "".join(parts)
    if movie:
        body += movie.extra()
        head = movie.head
        anim = movie.anim()
        eye, coi, focus = "{eye}", "{coi}", "{focus}"
    else:
        head = ("# scenes/showpieces/alley/alley.ray: the rain-soaked alley (mrt-66), the still\n"
                "# Written by scenes/showpieces/alley/make_alley.py (edit that, not this). Needs make fetch-textures.\n"
                "# Render (from scenes/):  ../mray --gpu < showpieces/alley/alley.ray > alley.ppm\n")
        anim = ""
        eye, coi, focus = "%.3f %.3f %.3f" % EYE, "%.3f %.3f %.3f" % COI, "3.2"
    return head + """begin_frame
%s

  integrator path
  tonemap agx
  exposure 1.7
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
    eye %s
    coi %s
    up 0 1 0
    focal %.3f
    vwidth %.3f
    aspect %.5f
    xres %d
    n %d
    aperture 0.003
    focus_distance %s
    aperture_blades 7
    bokeh_cat_eye 0.3
    chromatic_aberration 0.0015
    vignette 0.3
    film_grain 0.018 1.3
  end_view

end_frame
""" % (anim, body, eye, coi, FOCAL, VWIDTH, ASPECT, xres, n, focus)


def check():
    gx, gz = GRATE[:2]
    pts = {
        "vanishing point (far end, mid, eye height)": (0.4, EYE[1], -400),
        "hero lamp bulb": LAMPS[0][0],
        "grate": (gx, 0, gz),
        "steam top": (gx + 0.15, 4.0, gz),
        "garage opening near-top": (RW, GAR_H, GAR_Z0),
        "garage opening far-top": (RW, GAR_H, GAR_Z1),
        "garage door bottom, near": (RW, DOOR_B, GAR_Z0),
        "car tail centre (bumper)": (CAR_TAIL, 0.6, CAR_Z),
        "trash can": (RW - 0.34, 0.4, -10.0),
        "dumpster near top": (RW - 1.15, 1.15, -10.55),
        "wall pack": (LW + 0.16, DOOR_L[3] + 0.45, (DOOR_L[0] + DOOR_L[1]) / 2),
        "fire escape near-top": (LW + 1.05, 9.2, FIRE_Z[0]),
        "curb edge at z=-2": (CURB_X, CURB_H, -2),
        "newspaper": (-0.3, 0.0, -0.2),
        "oil centre": (OIL_C[0], 0, OIL_C[1]),
        "oil near edge": (OIL_C[0], 0, OIL_C[1] + OIL_R[1]),
        "oil far edge": (OIL_C[0], 0, OIL_C[1] - OIL_R[1]),
        "oil left / right": (OIL_C[0] - OIL_R[0], 0, OIL_C[1]),
        "oil right": (OIL_C[0] + OIL_R[0], 0, OIL_C[1]),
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
