#!/usr/bin/env python3
"""The foot of an old tree in a wood in late autumn, a low sun raking across its bark (wiki: the surface relief page).
Units of one centimetre; the ground at the tree is y = 0, the tree stands at the origin, the eye looks along -z.

The bark is the renderer's own displacement (src/mesh.h). The trunk's file is a plain, smooth column of 14 000 triangles;
two lines in the .ray make it bark:
      displace "bark_height.png" 7
      subdivide 3                          (4 in a final: sides of 1 mm)
Each triangle is split into 64 (sides of 2 mm) and every point moved along its normal by the 16 bit height picture. So the
furrows are really there: the sun is stopped by the ridges, and the outline is rough too. A normal map adds only what is
finer than those triangles; it holds nothing the height picture holds.

The height picture and the colours are a scan of real bark: Tree Bark 03 by Rob Tuytel, Poly Haven, CC0
(https://polyhaven.com/a/tree_bark_03; models/fetch-textures.sh gets it), 1 x 1 m, laid on in its own size. What is done to it:
  depth      OUR ESTIMATE: the scan says nothing in centimetres about its heights. Its own normal map does: the slopes in both agree when
             the height picture's whole range is 4.6 cm (4.4 to 4.8, compared at five finenesses); furrows are then some 1.2 deep
  patches    the trunk is 2.6 m round, the scan 1 m wide with moss on one edge. Strips of it 46 wide, each from another height,
             are laid side by side; where two meet, the higher bark wins, so that a furrow runs on, and every other strip
             is a mirror image, so that like colours meet. The lit side takes the bare part of the scan, the shaded side the mossy part
  moss       more of it on the damp side and round the foot, as cushions that fill the furrows: added here
The scan's colour is laid on as it is, without tinting. It is not named as oak; the leaves and acorns on the ground are an oak's.
The scan's roughness picture (about .8 to 1, matt) is not used: the bark here is matt all over.
Needs numpy and ImageMagick.

Real sizes (cm), and where they are from
  trunk      84 across above the flare: a big old tree; common size, not measured. Flare, roots running out into
             the litter, moss on one side and thickest at the foot: bark_foot.jpg
  bark       the scan's own: ridges 2 to 3 wide, furrows about 1.2 deep
  oak leaf   8 to 11 long, 4 to 5 lobes a side; beech leaf 6; acorn 2.6 x 1.5: common sizes, not measured
  the wood   straight trunks 14 to 50 across, 3 to 6 m apart, young beeches that keep their russet leaves, a floor of
             pale brown leaves up to the trunks: bark_foot.jpg

Light: the sky map as it was photographed and nothing else; its sun, 48 degrees up, is turned to the left and 26 degrees to
the eye's side of the trunk's face.
For trying out, from the environment: EXPOSURE, and SUN=low: a sun of our own
18 degrees up, and a copy of the map (bark_sky.hdr) in which its own sun and the glare round it are no brighter than the sky
beside them. That is not a real sky, so it is not the default."""
import array, bisect, struct, subprocess, zlib
import numpy as np
from common import *

rng = random.Random(41)
body = ""
count = 0
SUN_UP, SUN_SIDE = 18.0, 26.0                    # degrees above the horizon; from the picture's plane toward the eye
MAP_SUN = os.environ.get("SUN", "map") == "map"     # the sky as it was photographed, its one sun with it; SUN=low: the other


def emit(name, m, material_, *extra, times=1):
    """extra: lines for begin_mesh (displace, subdivide); times: what subdivide does to the number of triangles"""
    global body, count
    file = m.write(name)
    count += len(m.tris) * times
    body += '    begin_mesh\n      file "%s"\n      smooth 1\n' % file
    body += "".join("      %s\n" % e for e in extra) + material_ + "    end_mesh\n\n"


def png16(name, w, h, values, colour):
    """16 bits a channel: 8 would leave steps on the plates' faces"""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    if sys.byteorder == "little":
        values.byteswap()
    raw, row = values.tobytes(), w * (6 if colour else 2)
    lines = b"".join(b"\0" + raw[y * row:(y + 1) * row] for y in range(h))
    with open(os.path.join(HERE, own(name)), "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2 if colour else 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(lines, 4)) + chunk(b"IEND", b""))


def normal_png(name, w, h, height, du, dv, steepest):
    """height[row * w + col], row 0 at the top (v = 1), as a tangent-space normal map; du, dv: a texel's size"""
    out = array.array("H")
    for row in range(h):
        up, down, here = max(row - 1, 0) * w, min(row + 1, h - 1) * w, row * w
        for col in range(w):
            a = (height[here + (col + 1) % w] - height[here + (col - 1) % w]) / (2 * du)
            b = (height[up + col] - height[down + col]) / (2 * dv)
            a, b = max(-steepest, min(steepest, a)), max(-steepest, min(steepest, b))
            d = 32767.0 / math.sqrt(1 + a * a + b * b)
            out.extend((int(32768 - a * d), int(32768 - b * d), int(32768 + d)))
    png16(name, w, h, out, True)


# ---- a smooth noise, 0..1, on whole pictures at once
_t = random.Random(7)
TABLE = np.array([_t.random() for _ in range(4096)])
ORDER = np.array([_t.randrange(4096) for _ in range(4096)])


def vn(x, y, s=0):
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - i, y - j
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = ORDER[(j + 57 * s) & 4095] + i, ORDER[(j + 1 + 57 * s) & 4095] + i
    p = TABLE[a & 4095] * (1 - fx) + TABLE[(a + 1) & 4095] * fx
    q = TABLE[b & 4095] * (1 - fx) + TABLE[(b + 1) & 4095] * fx
    return p + (q - p) * fy


def vf(x, y, s=0):
    """three layers of it"""
    return (vn(x, y, s) + .5 * vn(2 * x, 2 * y, s + 1) + .25 * vn(4 * x, 4 * y, s + 2)) / 1.75


def ramp(a, b, x):
    q = np.clip((x - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)


# ---- the bark
TEXEL = .08 if FINE else .12                    # cm; the picture's pixel at the trunk is .08 at 1920
AMOUNT = 7.0                                    # the height picture spans -3.5 to 3.5 cm; half grey is the file's surface
DEPTH = 4.6                                     # cm from black to white in the scan, see above
MOSS = np.array(((.265, .325, .085), (.475, .515, .165)))
TILE = round(100 / TEXEL)                       # the scan is 1 m square; it repeats without a seam


def scan(what, form, kind, channels):
    file = os.path.join(HERE, "..", "..", "models", "textures", "tree_bark_03_" + what)
    raw = subprocess.run(["magick", file, "-filter", "Box", "-resize", "%dx%d!" % (TILE, TILE), "-depth", str(8 * np.dtype(kind).itemsize),
                          "-endian", "LSB", form + ":-"], stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, kind).reshape(TILE, TILE, channels) / float(np.iinfo(kind).max)


SCAN_H = scan("disp_2k.png", "gray", "<u2", 1)[..., 0]
SCAN_H = DEPTH * (SCAN_H - np.median(SCAN_H))
SCAN_C = scan("diff_2k.jpg", "rgb", "u1", 3)


def soften(a, r):
    """a box of 2 r + 1 texels, twice; left and right edges meet"""
    for _ in range(2):
        for axis in (0, 1):
            a = sum(np.roll(a, k, axis) for k in range(-r, r + 1)) / (2 * r + 1)
    return a


class Bark:
    """the bark on a sheet `around` by `tall` cm, its left edge meeting its right one. moss(x, y): how much moss likes a place
    (about 0 to 1); mossy(x): whether the strip in the middle of which x lies is taken from the scan's mossy part"""

    def __init__(self, seed, around, tall, low, moss, mossy):
        self.seed, self.around, self.tall, self.low, self.moss = seed % 997, around, tall, low, moss
        self.w, self.h = round(around / TEXEL), round(tall / TEXEL)
        r = random.Random(seed)
        n = max(2, round(around / 46))
        self.strips = []                        # (its middle, that place in the scan from the left, how far up it is shifted), cm
        for i in range(n):
            x = (i + .5) * around / n
            self.strips.append((x, r.uniform(-2, 6) if mossy(x) else r.uniform(55, 59), 100 * (i * .382 + r.uniform(0, .1))))
        self.half = around / n / 2

    def draw(self, name):
        """NAME_height.png, NAME_skin.png and NAME_grain.png; keeps the heights and the moss"""
        s, around = self.seed, self.around
        x, y = np.meshgrid(around * (np.arange(self.w) + .5) / self.w, self.low + self.tall * (1 - (np.arange(self.h) + .5) / self.h))
        best, top, skin = np.full(x.shape, -1e9), np.zeros(x.shape), np.zeros(x.shape + (3,))
        for i, (middle, there, up) in enumerate(self.strips):
            d = (x - middle + around / 2) % around - around / 2
            col = np.floor((there + (d if i % 2 else -d)) / TEXEL).astype(int) % TILE
            row = np.floor((up - y) / TEXEL).astype(int) % TILE
            h, c = SCAN_H[row, col], SCAN_C[row, col]
            edge = self.half - np.abs(d) + 7 * (vf(x * .09, y * .05, 60 + s) - .5) * np.sign(d)       # cm inside its border
            claim = np.clip(edge / 3.5, -3, 3) + 1.1 * h                                             # near the border the higher one wins
            claim = np.where(edge < -10, -1e9, claim)
            take = ramp(-.12, .12, claim - best)
            top = top * (1 - take) + h * take
            skin = skin * (1 - take[..., None]) + c * take[..., None]
            best = np.maximum(best, claim)
        # cushions of moss: they fill the furrows and round them off
        gx, gy = np.arange(0, around + 2), np.arange(self.low, self.low + self.tall + 2)
        rough = np.array([[self.moss(a, b) for a in gx] for b in gy])
        i, j = np.floor(x).astype(int), np.floor(y - self.low).astype(int)
        fx, fy = x - i, y - self.low - j
        likes = ((rough[j, i] * (1 - fx) + rough[j, i + 1] * fx) * (1 - fy) + (rough[j + 1, i] * (1 - fx) + rough[j + 1, i + 1] * fx) * fy)
        m = ramp(.35, .52, likes + .56 * (vf(x * .075, y * .05 + s, 37) - .5) + .12 * (vn(x * .7, y * .6, 40) - .5))
        lump, grit = vf(x * .55, y * .5 + s, 41), vn(x * 7.7 + s, y * 7.1, 30)
        coarse = soften(top, 1)
        fine = (top - coarse) * (1 - m) + m * (.075 * grit + .04 * vn(x * 8.1, y * 8.3 + s, 44))
        top = top * (1 - .45 * m) + m * (.12 + .85 * lump)
        green = MOSS[0] + (MOSS[1] - MOSS[0]) * np.clip(1.5 * lump + .7 * grit - .55, 0, 1)[..., None]
        skin += (green - skin) * ramp(.15, .7, m)[..., None]
        self.heights = array.array("H", (65535 * np.clip(.5 + top / AMOUNT, 0, 1) + .5).astype("u2").tobytes())
        self.mossy = (255 * m).astype("u1").tobytes()
        solids.write_png(os.path.relpath(os.path.join(HERE, own(name + "_skin.png")), solids.HERE), self.w, self.h,
                         (255 * np.clip(skin, 0, 1) + .5).astype("u1").tobytes())
        normal_png(name + "_grain.png", self.w, self.h, fine.ravel().tolist(), TEXEL, TEXEL, .9)
        png16(name + "_height.png", self.w, self.h, self.heights[:], False)     # a copy: png16 turns the bytes round
        return self

    def look(self, u, v):
        """(how far the bark stands out in cm, how mossy it is) at a place"""
        k = max(0, min(self.h - 1, int((1 - v) * self.h))) * self.w + int(u * self.w) % self.w
        return (self.heights[k] / 65535 - .5) * AMOUNT, self.mossy[k] / 255


def bark_material(name):
    return mat((1, 1, 1), 1, 0, 'texture_map "%s_skin.png"' % name, 'normal_map "%s_grain.png"' % name)


# ---- the trunk: not round, a little fluted, and spreading at the foot, most of all where a root leaves it.
# Angles are measured from the side that faces the eye, + to the right.
AROUND, LOW, TALL = 276.0, -10.0, 120.0
ROOTS = [(-72, 12, 1.0), (-24, 13, 1.0), (40, 14, .95), (88, 11, 1.1), (152, 13, 1), (-134, 12, 1)]  # degrees, swelling, reach


def trunk_r(a, y):
    q = max(y, -2.0)
    r = 42 * (1 + .028 * math.cos(2 * a + .7) + .020 * math.cos(3 * a + 2.1) + .010 * math.cos(5 * a + .4)) * (1 - .00035 * q)
    r += .9 * math.sin(.045 * q + 1.0 + math.cos(a)) + 7 * math.exp(-q / 20)
    for deg, swell, _ in ROOTS:
        d = (a - math.radians(deg) + math.pi) % (2 * math.pi) - math.pi
        r += swell * math.exp(-(d / .33) ** 2 - q / 26)
    return r


def trunk(a, y):
    r = trunk_r(a, y)
    return (r * math.sin(a), y, r * math.cos(a))


def trunk_uv(a, y):
    return (a / (2 * math.pi) + .5, (y - LOW) / TALL)


def trunk_moss(x, y):
    a = 360 * x / AROUND - 180                  # the shaded side, and all round the foot
    side = smooth(5, 70, a) * (1 - smooth(165, 180, a))
    return .62 * side * (1 - .35 * y / 120) + .42 * math.exp(-max(y, 0) / 16) * (.45 + .55 * side) + .02


old = Bark(1202, AROUND, TALL, LOW, trunk_moss, lambda x: 35 < 360 * x / AROUND - 180 < 170).draw("bark")


def column(a0, a1, y0, y1, nu, nv):
    """part of the trunk, as the smooth file that the renderer turns into bark"""
    p = lambda u, v_: (math.radians(a0 + (a1 - a0) * u), y0 + (y1 - y0) * v_)
    verts, tris, uvs = sheet(lambda u, v_: trunk(*p(u, v_)), nu, nv)
    return Mesh().add(verts, tris, [trunk_uv(*p(u, v_)) for u, v_ in uvs])


bark = bark_material("bark")
displaced = 'displace "bark_height.png" %g' % AMOUNT
emit("bark_trunk.obj", column(-92, 92, -5, 101, 100, 70), bark, displaced, "subdivide %d" % (4 if FINE else 3), times=256 if FINE else 64)
emit("bark_trunk_back.obj", column(91, 269, -5, 101, 66, 48), bark, displaced, "subdivide 1", times=4)     # out of sight
emit("bark_trunk_top.obj", column(-180, 180, 100.5, 640, 56, 90), bark, displaced, "subdivide 1", times=4)  # above the picture


# ---- the roots: they come out of the flare and go down under the leaves; bark on them is finer, moss lies along their tops
class Root:
    def __init__(self, k, deg, reach, sway):
        self.k, a = k, math.radians(deg)
        line = [(33, 42, 0, 7.5), (42, 27, 0, 9.5), (54, 14, .2, 10.2), (68, 6.0, .6, 9.4), (86, 1.6, 1.0, 8.0), (103, -1.6, .8, 6.6),
                (120, -5.5, .2, 5.4), (138, -12, -.6, 4.4)]
        points = []
        for r, y, side, thick in line:
            r = 42 + (r - 42) * reach if r > 42 else r
            points.append((math.sin(a) * r + math.cos(a) * side * sway, y, math.cos(a) * r - math.sin(a) * side * sway, thick))
        self.path = spline(points, 9)
        self.run = [0.0]
        for p, q in zip(self.path, self.path[1:]):
            self.run.append(self.run[-1] + math.dist(p[:3], q[:3]))
        self.long = self.run[-1]
        self.bark = None

    def frame(self, d):
        """the middle, the thickness, the way sideways and the way up at d along it"""
        d = max(0.0, min(self.long, d))
        i = max(0, min(len(self.path) - 2, bisect.bisect(self.run, d) - 1))
        t = (d - self.run[i]) / (self.run[i + 1] - self.run[i])
        p = tuple(self.path[i][n] + (self.path[i + 1][n] - self.path[i][n]) * t for n in range(4))
        lo, hi = self.path[max(0, i - 2)], self.path[min(len(self.path) - 1, i + 3)]
        way = unit(sub(hi, lo))
        side = unit(cross(way, (0, 1, 0)))
        return p[:3], p[3], side, cross(side, way)

    def at(self, u, v_, out=0.0):
        """u across, over the top from side to side; v along"""
        phi, d = math.radians(-125 + 250 * u), v_ * self.long
        c, thick, side, up = self.frame(d)
        lumps = 1 + .13 * math.sin(d * .11 + self.k * 2) * math.cos(phi * 1.5 + self.k) + .16 * (fbm(d * .05, 2 * u + 5, 2, self.k) - .5)
        r = thick * lumps + out
        return add(c, add(mul(side, r * math.sin(phi)), mul(up, .94 * r * math.cos(phi))))


roots = []
for k, sway in ((0, 14), (1, -17), (2, 12), (3, -10)):
    deg, _, reach = ROOTS[k]
    root = Root(k, deg, reach, sway)
    damp = (.03, .05, .22, .30)[k]              # the right-hand ones are in the shade
    root.bark = Bark(310 + k, 42.0, root.long, 0.0,
                     lambda x, y, damp=damp: damp + .24 * math.sin(math.pi * x / 42.0) * (1 - .4 * smooth(50, 120, y)),
                     lambda x, k=k: k > 1).draw("bark_root%d" % k)
    verts, tris, uvs = sheet(root.at, 14 if k < 3 else 16, 50, flip=False)
    level = (4 if FINE else 3) if k < 3 else 2
    emit("bark_root%d.obj" % k, Mesh().add(verts, tris, [(max(.002, min(.998, a)), max(.002, min(.998, b))) for a, b in uvs]),
         bark_material("bark_root%d" % k), 'displace "bark_root%d_height.png" %g' % (k, AMOUNT), "subdivide %d" % level, times=4 ** level)
    roots.append(root)


# ---- moss is not a green coat of paint: where it is thick, its shoots stand up from it
def shoots(m, place, bark_, uv, many, r):
    """place(p, q, out): a point `out` cm above the surface; uv(p, q): where that is in the bark's picture"""
    while many > 0:
        many -= 1
        p, q = r.random(), r.random()
        out, m_ = bark_.look(*uv(p, q))
        if r.random() > (m_ - .3) * 1.7:
            continue
        foot, high = place(p, q, out - .08), place(p, q, out + 1)
        n = unit(sub(high, foot))
        for _ in range(3):
            way = unit(add(add(n, (0, .35, 0)), (r.gauss(0, .55), r.gauss(0, .55), r.gauss(0, .55))))
            side = unit(cross(way, (r.gauss(0, 1), r.gauss(0, 1), r.gauss(0, 1))))
            long_, wide = r.uniform(.30, .85), r.uniform(.045, .075)
            i = len(m.verts)
            m.verts += [add(foot, mul(side, wide)), add(foot, mul(side, -wide)), add(foot, mul(way, long_))]
            m.uvs += [(0.0, 0.0)] * 3
            m.tris.append((i, i + 1, i + 2))


def on_trunk(p, q, out):
    a, y = math.radians(-60 + 152 * p), -2 + 100 * q
    c, da, dy = trunk(a, y), sub(trunk(a + .01, y), trunk(a - .01, y)), sub(trunk(a, y + .5), trunk(a, y - .5))
    return add(c, mul(unit(cross(da, dy)), out))


tufts = [Mesh(), Mesh()]
_r = random.Random(52)
for m in tufts:
    shoots(m, on_trunk, old, lambda p, q: trunk_uv(math.radians(-60 + 152 * p), -2 + 100 * q), 30000, _r)
    for root in roots:
        shoots(m, root.at, root.bark, lambda p, q: (p, q), 3500, _r)
emit("bark_moss0.obj", tufts[0], patterned((.47, .52, .16), (.35, .42, .11), .30, "noise", 1, 0))
emit("bark_moss1.obj", tufts[1], patterned((.38, .45, .12), (.53, .54, .20), .22, "noise", 1, 0))


# ---- the ground: nearly level here, rising to a low ridge 90 m away that shuts the wood in
def ground(x, z):
    d = math.hypot(x, z)
    y = 2.6 * math.exp(-max(0.0, d - 48) / 24) + 9 * (fbm(x * .008 + 7, z * .008 + 3, 3, 2) - .47) * smooth(70, 420, d)
    if d > 400:
        y += 70 * (fbm(x * .0011 + 5, z * .0011 + 9, 3, 4) - .47) * smooth(400, 2600, d) + 540 * smooth(1700, 9300, d)
    return y


def floor(u, w):
    x, z = (9600 * (2 * t - 1) ** 3 * .985 + 144 * (2 * t - 1) for t in (u, 1 - w))         # small steps near the tree
    return (x, ground(x, z), z)


verts, tris, _ = sheet(floor, 170, 170)
emit("bark_floor.obj", Mesh().add(verts, tris), patterned((.47, .345, .24), (.22, .155, .105), .22, "noise", 1, 0, "tex octaves 7"))


def on_root(x, z):
    """the top of a root here, or None"""
    best = None
    for root in roots:
        for p in root.path[::2]:
            d = math.hypot(x - p[0], z - p[2])
            if d < p[3] * 1.05:
                top = p[1] + math.sqrt(max(0.0, p[3] ** 2 - d * d)) + .6
                best = top if best is None else max(best, top)
    return best if best is not None and best > ground(x, z) else None


# ---- fallen leaves
def veined(pale, dark, seed, pairs):
    def shade(u, w):
        q = abs(2 * w - 1)
        side = (u - .30 * q) * pairs
        vein = max(1 - smooth(.0, .035, q), .75 * (1 - smooth(.05, .16, abs(side - round(side)))) * (1 - .5 * q))
        c = mix(pale, dark, smooth(.35, .75, fbm(u * 5 + 3, w * 3.5, 4, seed)))
        c = mix(c, mul(dark, .55), .75 * smooth(.68, .80, fbm(u * 11, w * 8 + 5, 3, seed + 9)))      # spots of mould
        return mul(mix(c, mul(pale, 1.12), .55 * vein), .93 + .14 * value_noise(u * 60, w * 50, seed))
    return shade


KINDS = [((.735, .565, .400), (.560, .385, .245)), ((.640, .455, .300), (.430, .275, .170)),
         ((.530, .365, .240), (.330, .215, .140)), ((.760, .610, .445), (.620, .420, .250))]      # the last: beech
for k, (a, b) in enumerate(KINDS):
    png("bark_leaf%d.png" % k, 300, 170, veined(a, b, 60 + 13 * k, 6 if k < 3 else 9))
litter = [Mesh() for _ in KINDS]


def leaf(kind, long_, nu, nv, r):
    """a dry leaf, its stalk toward -x, curled its own way: an oak's with lobes, or a beech's"""
    lobes, phase = r.uniform(4.1, 5.0), (r.uniform(0, .10), r.uniform(0, .10))
    fold, curl, cup, twist, wave = r.uniform(.0, .30), r.uniform(-.25, .75), r.uniform(-.3, .8), r.gauss(0, .35), r.uniform(0, 6.28)

    def f(u, w):
        q = 2 * w - 1
        side = 0 if q < 0 else 1
        if kind < 3:
            half = .250 * math.sin(math.pi * min(1.0, .012 + .986 * u) ** 1.35) ** .72
            half *= 1 + (.05 + .27 * smooth(.02, .3, u)) * math.cos(2 * math.pi * lobes * (u - .10 - phase[side]))
        else:
            half = .31 * math.sin(math.pi * min(1.0, .010 + .988 * u) ** .92) ** .85
        s = q * (half + .006)
        y = fold * abs(s) + curl * (u - .5) ** 2 + cup * 1.6 * s * s + twist * (u - .5) * s
        y += .022 * math.sin(9 * u + 5 * s + wave) + .010 * abs(q) * math.cos(2 * math.pi * lobes * 1.5 * u + wave)
        return ((u - .5) * long_, y * long_, -s * long_)
    return sheet(f, nu, nv)


def lay(kind, x, z, long_, nu, nv, r, high, stalk=False):
    y = ground(x, z)
    top = on_root(x, z) if math.hypot(x, z) < 160 else None
    if top is not None:
        if r.random() > .16:
            return
        y, high = top, 0.0
    verts, tris, uvs = leaf(kind, long_, nu, nv, r)
    tilt = 7 if top is not None else 15
    turn = (r.gauss(0, tilt), r.uniform(0, 360), r.gauss(0, tilt))
    if stalk:
        n = len(verts)
        a = r.gauss(0, .10)
        more = pipe(spline([(-.485 * long_, verts[0][1], 0), (-.58 * long_, verts[0][1] + .01 * long_, a * long_ * .5),
                            (-.70 * long_, verts[0][1] - .01 * long_, a * long_)], 3), .055, 5)
        verts, tris = verts + more[0], tris + [tuple(n + i for i in t) for t in more[1]]
        uvs = uvs + [(.02, .5)] * len(more[0])
    verts = [rotate(p, *turn) for p in verts]
    low = min(p[1] for p in verts)
    litter[kind].add(verts, tris, uvs, move=(x, y - low * (.55 if top is None else .9) + high, z))


def clear(x, z, room=1.5):
    return math.hypot(x, z) > trunk_r(math.atan2(x, z), 1.0) + room


_r = random.Random(77)
pick = lambda: _r.choice((0, 0, 1, 1, 1, 2, 3, 3))
size = lambda k: _r.uniform(5.0, 7.0) if k == 3 else _r.uniform(7.2, 11.2)
near = 0
while near < 1050:                              # round the foot: the lower ones plainer, for they are mostly hidden
    x, z = _r.uniform(-112, 98), _r.uniform(-6, 132)
    if clear(x, z):
        k, fine_ = pick(), near >= 480
        lay(k, x, z, size(k), 26 if fine_ else 18, 4 if fine_ else 2, _r, _r.uniform(1.0, 2.9) if fine_ else _r.uniform(0, 1.3), fine_)
        near += 1
for _ in range(900):                            # beside and behind the tree
    x, z = _r.uniform(-230, 200), _r.uniform(-330, 0)
    if clear(x, z) and abs(x + 10) < .30 * (345 - z) + 30:
        k = pick()
        lay(k, x, z, size(k), 14, 2, _r, _r.uniform(0, 2.4))
for _ in range(1300):                           # what lies out of the picture sends light up into the shade as well
    x, z = _r.uniform(-420, 300), _r.uniform(-60, 420)
    if clear(x, z) and not (-112 < x < 98 and z < 132):
        k = pick()
        lay(k, x, z, 1.2 * size(k), 6, 2, _r, _r.uniform(0, 2))


def small_leaf(m, c, n, along, long_, wide):
    """four triangles: a point at each end, folded along the middle"""
    side = cross(n, along)
    i = len(m.verts)
    m.verts += [sub(c, mul(along, long_ * .5)), add(add(c, mul(side, wide)), mul(n, wide * .35)), c,
                sub(add(c, mul(n, wide * .35)), mul(side, wide)), add(c, mul(along, long_ * .5))]
    m.uvs += [(.03, .5), (.5, .1), (.5, .5), (.5, .9), (.97, .5)]
    m.tris += [(i, i + 2, i + 1), (i, i + 3, i + 2), (i + 2, i + 4, i + 1), (i + 2, i + 3, i + 4)]


for _ in range(9500):                           # the far floor
    d = 640 + 2300 * _r.random() ** .8
    x, z = -10 + d * _r.uniform(-.31, .31), 345 - d
    n = unit((_r.gauss(0, .35), 1, _r.gauss(0, .35)))
    along = unit(cross(n, unit((_r.gauss(0, 1), .01, _r.gauss(0, 1)))))
    small_leaf(litter[pick()], (x, ground(x, z) + _r.uniform(.6, 3.5), z), n, along, _r.uniform(8, 13), _r.uniform(2.2, 3.4))

# two leaves stand on edge against the foot of the trunk, where the wind left them
for kind, a, y, turn in ((0, -8, 7.0, (62, 14, 9)), (1, 22, 7.5, (70, -20, 14))):
    verts, tris, uvs = leaf(kind, 8.6, 26, 4, _r)
    out = old.look(*trunk_uv(math.radians(a), y))[0]
    p = trunk(math.radians(a), y)
    way = unit((p[0], 0, p[2]))
    litter[kind].add(verts, tris, uvs, turn=turn, move=add(p, mul(way, max(out, 0) + 1.7)))
# a dry leaf has a thin wax and shines a little; the darkest kind is wet from the ground and shines more
for k, m in enumerate(litter):
    emit("bark_leaves%d.obj" % k, m, mat((1, 1, 1), 1, 0, "plastic", "roughness %g" % (.30 if k == 2 else .52),
                                          'texture_map "bark_leaf%d.png"' % k))

# crumbs of bark and leaf, twigs, acorns
crumbs = Mesh()
for _ in range(2600):
    x, z = _r.uniform(-112, 98), _r.uniform(0, 132)
    if clear(x, z, .2) and on_root(x, z) is None:
        n = unit((_r.gauss(0, .5), 1, _r.gauss(0, .5)))
        small_leaf(crumbs, (x, ground(x, z) + _r.uniform(.1, 1.6), z), n, unit(cross(n, unit((_r.gauss(0, 1), .01, _r.gauss(0, 1))))),
                   _r.uniform(.5, 2.4), _r.uniform(.15, .6))
emit("bark_crumbs.obj", crumbs, patterned((.44, .32, .23), (.23, .165, .12), .5, "noise", 1, 0))
sticks = Mesh()
for x, z, turn, long_, thick in ((-58, 78, 24, 34, .55), (-20, 101, -9, 23, .34), (46, 92, 61, 27, .42), (64, 58, -35, 38, .6),
                                 (-88, 40, 80, 45, .75), (12, 82, 38, 15, .26), (-76, -30, 5, 60, 1.0), (88, -10, -20, 50, .9)):
    line = []
    for i in range(8):
        t = i / 7 - .5
        p = rotate((t * long_, 0, 1.6 * math.sin(5 * t + x) + 1.1 * math.sin(11 * t + z)), 0, turn, 0)
        line.append((x + p[0], ground(x + p[0], z + p[2]) + 2.7 + .8 * math.sin(3 * t + x), z + p[2]))
    sticks.add(*pipe(line, [thick * (1 - .55 * i / 7) * (1 + .12 * (i % 2)) for i in range(8)], 9))
    if thick > .5:
        a = line[4]
        sticks.add(*pipe([a, add(a, rotate((long_ * .12, 1.2, 2.0), 0, turn + 25, 0)), add(a, rotate((long_ * .24, 1.4, 5.5), 0, turn + 25, 0))],
                         [thick * .5, thick * .4, thick * .22], 7))
emit("bark_sticks.obj", sticks, patterned((.40, .32, .25), (.24, .185, .14), .8, "noise", 1, 0, "tex octaves 5"))
nut = spline([(0, -1.30), (.10, -1.24), (.22, -1.14), (.52, -.86), (.72, -.30), (.75, .25), (.62, .72), (.30, .98), (0, 1.02)], 5)
cup = spline([(.60, .10), (.84, .12), (.90, .28), (.84, .72), (.58, 1.10), (.20, 1.26), (.09, 1.34), (.10, 1.75), (0, 1.78)], 5)
acorns, cups = Mesh(), Mesh()
for x, z, turn, has_cup in ((-31, 87, (78, 20, 0), True), (-26.5, 91.5, (96, 118, 0), False), (31, 85, (84, 230, 0), True),
                            (20, 93, (100, 75, 0), False)):
    at = (x, ground(x, z) + 3.5, z)
    verts, tris, _ = revolve(nut, 40)
    acorns.add(verts, tris, turn=turn, move=at)
    if has_cup:
        verts, tris, _ = revolve(cup, 40)
        cups.add([(p[0] * (1 + .03 * math.sin(14 * p[1])), p[1], p[2] * (1 + .03 * math.sin(14 * p[1]))) for p in verts], tris, turn=turn, move=at)
emit("bark_acorns.obj", acorns, patterned((.50, .335, .165), (.37, .225, .105), .9, "noise", 1, 0, "plastic", "roughness 0.22"))
emit("bark_cups.obj", cups, patterned((.47, .40, .31), (.31, .25, .185), 3.0, "noise", 1, 0))

# ---- the wood. Trees differ in girth, lean and branching; about half stand in the same bark, half smooth grey beeches
oaks, beeches, twigs = Mesh(), Mesh(), Mesh()


def stem(m, points, radii, sides, u_wide=1.0):
    """a trunk or a limb that carries the bark's picture round it, uneven in the round"""
    rows, along, seed = len(points), 0.0, rng.randrange(9999)
    verts, uvs, tris = [], [], []
    e = (1.0, 0.0, 0.0)
    shift = rng.random()
    for j, p in enumerate(points):
        way = unit(sub(points[min(j + 1, rows - 1)], points[max(j - 1, 0)]))
        e = unit(sub(e, mul(way, sum(e[n] * way[n] for n in range(3))))) if abs(sum(e[n] * way[n] for n in range(3))) < .98 else unit(cross(way, (0, 0, 1)))
        f = cross(way, e)
        if j:
            along += math.dist(p, points[j - 1])
        for i in range(sides + 1):
            a = 2 * math.pi * i / sides
            r = radii[j] * (.92 + .16 * value_noise(1.3 * math.cos(a) + 5, 1.3 * math.sin(a) + along * .006 + 5, seed))
            verts.append(add(p, mul(add(mul(e, math.cos(a)), mul(f, math.sin(a))), r)))
            uvs.append((shift + u_wide * i / sides, along / 75))
    for j in range(rows - 1):
        for i in range(sides):
            a, b = j * (sides + 1) + i, j * (sides + 1) + i + 1
            tris += [(a, b, b + sides + 1), (a, b + sides + 1, a + sides + 1)]
    m.add(verts, tris, uvs)


def limb(m, start, way, long_, thick, r, shoots_=5):
    """a branch that bends up toward the light, with its side shoots"""
    line, p, d = [start], start, way
    for i in range(5):
        d = unit(add(d, (r.gauss(0, .20), r.uniform(-.02, .22), r.gauss(0, .20))))
        p = add(p, mul(d, long_ / 5))
        line.append(p)
    stem(m, line, [thick * (1 - .82 * i / 5) for i in range(6)], 6, .25)
    for _ in range(shoots_):
        i = r.randrange(1, 5)
        a = mix(line[i], line[i + 1], r.random())
        d = unit(add(unit(sub(line[i + 1], line[i])), (r.gauss(0, .7), r.uniform(-.2, .7), r.gauss(0, .7))))
        b = add(a, mul(d, long_ * r.uniform(.16, .34)))
        c = add(b, mul(unit(add(d, (r.gauss(0, .5), .3, r.gauss(0, .5)))), long_ * r.uniform(.12, .25)))
        q = thick * (1 - .82 * i / 5) * .45
        twigs.add(*pipe([a, b, c], [q, q * .6, q * .25], 3))
    return line


def tree(x, z, girth, tall, r, sides=14):
    m = oaks if r.random() < .55 else beeches
    g, lean, bend = ground(x, z), (r.gauss(0, .028), r.gauss(0, .028)), r.uniform(0, 6.28)
    ys = [-25, 4, 18, 45, 90, 170, 280, 420, 600, 850, 1150, 1500]
    ys = [y for y in ys if y < tall * .92] + [tall]
    line = [(x + lean[0] * y + .012 * y * math.sin(bend + y * .004), g + y, z + lean[1] * y + .012 * y * math.cos(bend + y * .005)) for y in ys]
    stem(m, line, [girth * (1 + .60 * math.exp(-max(y, 0) / 22)) * (1 - .80 * max(y, 0) / tall) for y in ys], sides,
         max(.2, 2 * math.pi * girth / AROUND * 1.5))
    where = lambda y: next(mix(a, b, (y - p) / (q - p)) for a, b, p, q in zip(line, line[1:], ys, ys[1:]) if p <= y <= q)
    for _ in range(r.randrange(6, 10)):         # the crown, mostly above the picture: it breaks up the light
        y, a = tall * r.uniform(.34, .93), r.uniform(0, 6.28)
        limb(m, where(y), unit((math.cos(a), r.uniform(.25, .9), math.sin(a))), (tall - y) * .45 + 130, girth * .34 * (1.15 - y / tall), r)
    for _ in range(r.randrange(1, 4)):          # thin low branches, some dead
        y, a = r.uniform(130, 460), r.uniform(0, 6.28)
        limb(twigs, where(min(y, tall * .8)), unit((math.cos(a), r.uniform(-.1, .5), math.sin(a))), r.uniform(70, 230), r.uniform(.8, 1.9), r, 3)


side_, up_ = math.radians(SUN_SIDE), math.radians(SUN_UP)
TO_SUN = (-math.cos(side_), math.sin(side_))    # over the ground: x, z
wood = random.Random(1313)
stand = [(0.0, 0.0, 300.0)]


def free(x, z, room):
    """not on top of another tree, not before the eye, not in the gap the sun comes through"""
    if any(math.hypot(x - a, z - b) < max(room, c) for a, b, c in stand):
        return False
    ahead = 345 - z
    if math.hypot(x + 10, z - 345) < 190 or (0 < ahead < 800 and abs(x + 10) < .33 * ahead + 40):
        return False
    along, off = x * TO_SUN[0] + (z - 42) * TO_SUN[1], abs(x * TO_SUN[1] - (z - 42) * TO_SUN[0])
    return not (0 < along < 5600 and off < 190)


# three that count in the picture, then the rest as they come
for x, z, girth, tall in ((-196, -560, 17.0, 1500), (-205, -1010, 24.0, 1900), (245, -830, 20.0, 1700)):
    tree(x, z, girth, tall, wood, 20)
    stand.append((x, z, 250.0))
seen = around_ = tries = 0
while (seen < 62 or around_ < 34) and tries < 20000:
    tries += 1
    if seen < 62:
        d = 1000 + 7600 * wood.random() ** .75
        x, z = -10 + d * wood.uniform(-.34, .34), 345 - d
    else:
        a, d = wood.uniform(0, 6.28), 420 + 2900 * wood.random() ** .7
        x, z = d * math.sin(a), d * math.cos(a)
        if z < 0 and abs(x + 10) < .34 * (345 - z):
            continue
    if not free(x, z, wood.uniform(240, 420)):
        continue
    girth = wood.uniform(7, 25)
    tree(x, z, girth, 700 + 45 * girth + wood.uniform(-120, 300), wood, 14 if d < 3000 else 9)
    stand.append((x, z, 0.0))
    if seen < 62:
        seen += 1
    else:
        around_ += 1
# this tree's own crown
for _ in range(9):
    y, a = wood.uniform(420, 630), wood.uniform(0, 6.28)
    limb(oaks, (0, y, 0), unit((math.cos(a), wood.uniform(.3, 1.0), math.sin(a))), wood.uniform(350, 620), wood.uniform(9, 17), wood, 8)
for _ in range(190):                            # young growth, thin and close together, on the way up to the ridge
    d = 1500 + 7000 * wood.random()
    x, z = -10 + d * wood.uniform(-.33, .33), 345 - d
    g, h, thick = ground(x, z), wood.uniform(250, 900), wood.uniform(1.2, 4.2)
    a, b = wood.gauss(0, .07), wood.gauss(0, .07)
    line = [(x, g - 5, z), (x + a * h * .4, g + h * .45, z + b * h * .3), (x + a * h, g + h, z + b * h)]
    twigs.add(*pipe(line, [thick, thick * .7, thick * .2], 5))
    for _ in range(5):
        p = mix(line[1], line[2], wood.random())
        q = add(p, mul(unit((wood.gauss(0, 1), wood.uniform(.1, .9), wood.gauss(0, 1))), h * wood.uniform(.08, .22)))
        twigs.add(*pipe([p, mix(p, q, .5), q], [thick * .4, thick * .28, thick * .1], 3))
# a fallen trunk, half sunk in the leaves
line = [(-420, ground(-420, -640) + 13, -640), (-330, ground(-330, -668) + 15, -668), (-235, ground(-235, -690) + 14, -690), (-130, ground(-130, -722) + 11, -722)]
stem(oaks, line, [17, 16, 14.5, 12], 18, .5)

# ---- young beeches: they keep their dead leaves all winter
russet = [Mesh(), Mesh()]


def sapling(x, z, tall, many, r, foot=None, leafy=(.18, 1.0)):
    g = ground(x, z) if foot is None else foot
    a, b = r.gauss(0, .10), r.gauss(0, .10)
    line = spline([(x, g - 3, z), (x + a * tall * .3, g + tall * .35, z + b * tall * .2), (x + a * tall * .5, g + tall * .7, z + b * tall * .7),
                   (x + a * tall, g + tall, z + b * tall)], 4)
    thick = .55 + tall * .0065
    twigs.add(*pipe(line, [thick * (1 - .85 * i / (len(line) - 1)) for i in range(len(line))], 6))
    ways = []
    for _ in range(max(6, int(tall / 14))):
        t = r.uniform(*leafy)
        i = min(len(line) - 2, int(t * (len(line) - 1)))
        s, w = mix(line[i], line[i + 1], r.random()), r.uniform(0, 6.28)
        d, reach = unit((math.cos(w), r.uniform(.05, .55), math.sin(w))), tall * .36 * (1.15 - t) + 14
        m_ = add(s, mul(d, reach * .55))
        e = add(m_, mul(unit(add(d, (r.gauss(0, .3), r.uniform(-.25, .15), r.gauss(0, .3)))), reach * .45))
        twigs.add(*pipe([s, m_, e], [thick * .34, thick * .22, thick * .08], 4))
        ways.append((s, m_, e))
        for _ in range(3):
            p = mix(m_, e, r.random()) if r.random() < .7 else mix(s, m_, r.uniform(.4, 1))
            q = add(p, mul(unit(add(d, (r.gauss(0, .8), r.gauss(0, .25), r.gauss(0, .8)))), reach * r.uniform(.18, .4)))
            twigs.add(*pipe([p, mix(p, q, .5), q], [thick * .14, thick * .10, thick * .05], 3))
            ways.append((p, mix(p, q, .5), q))
    for _ in range(many):                       # flat sprays: beech leaves lie either side of a shoot, near its end
        s, m_, e = ways[r.randrange(len(ways))]
        t = r.random() ** .6
        c = mix(s, m_, 2 * t) if t < .5 else mix(m_, e, 2 * t - 1)
        d = unit(sub(e, s))
        out = unit(add(mul(d, .6), mul(unit(cross(d, (0, 1, 0))), r.choice((-1, 1)) * r.uniform(.5, 1.2))))
        out = unit(add(out, (0, r.uniform(-.7, .1), 0)))
        n = unit(cross(out, unit(cross((r.gauss(0, .4), 1, r.gauss(0, .4)), out))))
        long_ = r.uniform(4.2, 7.0)
        small_leaf(russet[r.randrange(2)], add(c, mul(out, long_ * .55)), n, out, long_, long_ * r.uniform(.22, .31))


for x, z, tall, many in ((-150, -330, 175, 300), (-190, -470, 230, 420), (-160, -720, 200, 330), (-260, -880, 280, 420),
                         (165, -420, 150, 260), (215, -640, 240, 380), (330, -1150, 260, 380), (-190, -1330, 260, 360),
                         (-330, -1500, 300, 380), (380, -1500, 230, 300), (480, -1750, 300, 340), (-330, -1900, 280, 320),
                         (560, -2300, 300, 300), (-700, -2500, 340, 320), (700, -2700, 340, 300)):
    sapling(x, z, tall, many, wood)
# one stands out of the picture, 5.4 m toward the sun: its top leaves dapple the light on the trunk's upper left
ax, az = 540 * TO_SUN[0] - 60 * TO_SUN[1], 42 + 540 * TO_SUN[1] + 60 * TO_SUN[0]
sapling(ax, az, 320, 220, random.Random(5), leafy=(.74, 1.0))
for k, (m, c, d) in enumerate(zip(russet, ((.72, .43, .235), (.64, .345, .175)), ((.58, .315, .16), (.76, .50, .30)))):
    emit("bark_russet%d.obj" % k, m, patterned(c, d, .13, "noise", 1, 0, "plastic", "roughness 0.5", "tex octaves 4"))

emit("bark_oaks.obj", oaks, mat((1, 1, 1), 1, 0, 'texture_map "bark_skin.png"'))
emit("bark_beeches.obj", beeches, patterned((.55, .54, .49), (.37, .38, .30), .06, "noise", 1, 0, "tex octaves 6"))
emit("bark_twigs.obj", twigs, patterned((.36, .30, .25), (.24, .195, .16), .12, "noise", 1, 0))


# ---- the light: a low sun, and the sky
def low_sky(name="bark_sky.hdr"):
    """the sky map with its own sun taken out: within 13 degrees of it nothing is brighter than the sky 9 to 13 away"""
    with open(os.path.join(HERE, SKY), "rb") as f:
        head_ = b""
        while True:
            line_ = f.readline()
            head_ += line_
            if not line_.strip():
                break
        size_ = f.readline()
        data = f.read()
    h, w = int(size_.split()[1]), int(size_.split()[3])
    at, rows, raw = 0, [], []
    for _ in range(h):                          # each line: 4 bytes, then the four channels, run-length coded
        first, planes = at, []
        at += 4
        for _ in range(4):
            line_ = bytearray()
            while len(line_) < w:
                n = data[at]
                if n > 128:
                    line_ += data[at + 1:at + 2] * (n - 128)
                    at += 2
                else:
                    line_ += data[at + 1:at + 1 + n]
                    at += n + 1
            planes.append(line_)
        rows.append(planes)
        raw.append(data[first:at])

    def light(x, y):
        r, g, b, e = (rows[y][n][x] for n in range(4))
        return (.2126 * r + .7152 * g + .0722 * b) * math.ldexp(1.0, e - 136)

    def way(x, y):
        a, t = 2 * math.pi * ((x + .5) / w - .5), math.pi * (y + .5) / h
        return (math.sin(t) * math.cos(a), math.cos(t), math.sin(t) * math.sin(a))
    peak = max(max(row[3]) for row in rows)     # the sun is the only thing at the top of the scale
    hot = [(light(x, y), x, y) for y in range(h) if max(rows[y][3]) >= peak - 2 for x in range(w) if rows[y][3][x] >= peak - 2]
    middle = unit(tuple(sum(q * way(x, y)[n] for q, x, y in hot) for n in range(3)))
    close = []
    for y in range(h):
        if abs(math.asin(middle[1]) - math.pi * (.5 - (y + .5) / h)) < math.radians(13):
            for x in range(w):
                d = way(x, y)
                near_ = sum(d[n] * middle[n] for n in range(3))
                if near_ > math.cos(math.radians(13)):
                    close.append((near_, x, y))
    ring = sorted(light(x, y) for near_, x, y in close if near_ < math.cos(math.radians(9)))
    most = ring[int(.9 * len(ring))]
    changed = set()
    for _, x, y in close:
        q = light(x, y)
        if q > most:
            rgb = [rows[y][n][x] * math.ldexp(1.0, rows[y][3][x] - 136) * most / q for n in range(3)]
            m_, e = math.frexp(max(rgb))
            for n in range(3):
                rows[y][n][x] = min(255, int(rgb[n] / max(rgb) * m_ * 256))
            rows[y][3][x] = e + 128
            changed.add(y)
    with open(os.path.join(HERE, own(name)), "wb") as f:
        f.write(head_ + size_)
        for y in range(h):
            if y not in changed:
                f.write(raw[y])
                continue
            f.write(bytes((2, 2, w >> 8, w & 255)))
            for plane in rows[y]:
                for k in range(0, w, 128):
                    part = bytes(plane[k:k + 128])
                    f.write(bytes((len(part),)) + part)
    return own(name)


SUN = (math.cos(up_) * TO_SUN[0], math.sin(up_), math.cos(up_) * TO_SUN[1])
ROTATE = 34.2 - math.degrees(math.atan2(SUN[2], SUN[0]))        # the map's sun, or the sky's bright side, over there too
if not MAP_SUN:
    body += sun(SUN, (3.3, 2.7, 1.95), distance=300000.0, samples=2)    # 3 km off: the wood is 90 m deep

# ---- the picture: a 70 mm lens at f/2.8, held at knee height
eye = (-10.0, 53.0, 345.0)
coi = (-10.0, 33.0, 42.0)
scene("bark.ray", head("bark", "The foot of an old tree in a low sun; its bark is a displaced mesh."),
      ["integrator path", "max_bounces -1", "clamp_indirect 0", "tonemap agx", "exposure %s" % os.environ.get("EXPOSURE", "-0.6"),
       "texture_filter off", "environment " + (SKY if MAP_SUN else low_sky()), "environment_rotate %.2f" % ROTATE],
      body, view(eye, coi, 156.0, 1.5, (0, 1, 0), 1.25, 308.0, "lens_model thin"))
print("triangles after subdivision", count)

# Where things land (fractions from the top left, worked out from eye, coi and width above; the picture is 156 cm wide at
# the trunk's face, which is .08 cm a pixel at 1920):
#   trunk     leaves at the top from about .32 to .79; the flare .25 to .86 at 8 cm above the ground; its foot at .83
#   sun       lights the trunk from its left edge to about .69, more and more aslant; past that only ridges catch it
#   moss      scattered from about .70, close from .75 to the right edge of the trunk, and along the foot
#   roots     left one from (.20, .62) to (.04, .73), going out of the picture; front one from (.39, .66) to (.22, .93);
#             right one from (.83, .65) to (.97, .79); a fourth behind it, its start at (.92, .61)
#   leaves    those in focus from .77 down to the lower edge; two stand against the foot at (.51, .77) and (.71, .76)
#   acorns    (.34, .86), (.36, .86), (.80, .85), (.73, .87)
#   far wood  eye level at .31, the ridge that shuts it in at about .15; trunks at .10 (foot at .45), .22 (.38), .92 (.39);
#             a fallen trunk from (.08, .42) to (.28, .42); young beeches at .07 to .23 and .91 to .95
#   the lens  spreads a far point over about 30 pixels of 1920, the trunk's outline over about 4
