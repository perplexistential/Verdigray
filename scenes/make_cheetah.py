#!/usr/bin/env python3
"""A cheetah sitting on a rock at golden hour, looking at the horizon: four concept scenes.

Everything is generated here (pure Python): the cheetah (smooth union of ellipsoids and
tapered capsules, meshed with surface nets), its markings (the triangles are cut along
the spot outlines, one mesh per colour), the rock, the acacias, the ground, the grass
roots and the sunset sky (a Radiance .hdr). No downloads, no downloaded models.

  python3 scenes/make_cheetah.py [a b c d hero]  writes scenes/cheetah_X.ray, models/cheetah/
  (no argument: all five; "hero" is concept (d), polished, at 1920 x 1080)
  ./render.sh scenes/cheetah_a.ray out.png
"""
import math
import os
import random
import struct
import sys

here = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(here, "..", "models", "cheetah")
rel = "../models/cheetah/"


# ---------------------------------------------------------------- vectors
def add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
def length(a): return math.sqrt(dot(a, a))
def norm(a):
    l = length(a) or 1.0
    return (a[0] / l, a[1] / l, a[2] / l)
def lerp(a, b, t): return add(a, mul(sub(b, a), t))
def yaw(p, deg):
    """the same turn as begin_mesh's `rotate 0 deg 0`: +x goes to (cos, 0, -sin)"""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c)
def v3(p): return "%.4f %.4f %.4f" % tuple(p)


# ---------------------------------------------------------------- noise
def _hash(i, j, k):
    n = (i * 374761393 + j * 668265263 + k * 1274126177) & 0xffffffff
    n = ((n ^ (n >> 13)) * 1103515245) & 0xffffffff
    return ((n ^ (n >> 16)) & 0xffffff) / 0xffffff


def vnoise(x, y, z):
    i, j, k = math.floor(x), math.floor(y), math.floor(z)
    u, v, w = x - i, y - j, z - k
    u, v, w = u * u * (3 - 2 * u), v * v * (3 - 2 * v), w * w * (3 - 2 * w)
    def L(a, b, t): return a + (b - a) * t
    return L(L(L(_hash(i, j, k), _hash(i + 1, j, k), u), L(_hash(i, j + 1, k), _hash(i + 1, j + 1, k), u), v),
             L(L(_hash(i, j, k + 1), _hash(i + 1, j, k + 1), u),
               L(_hash(i, j + 1, k + 1), _hash(i + 1, j + 1, k + 1), u), v), w)


# ---------------------------------------------------------------- signed distances
def ellipsoid(c, r, roll=0.0):
    """roll: degrees about z (positive: +x tips up)"""
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cx, cy, cz = c
    rx, ry, rz = r
    def f(p):
        x, y, z = p[0] - cx, p[1] - cy, p[2] - cz
        x, y = x * cr + y * sr, -x * sr + y * cr
        k0 = math.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2)
        k1 = math.sqrt((x / rx ** 2) ** 2 + (y / ry ** 2) ** 2 + (z / rz ** 2) ** 2)
        return k0 * (k0 - 1) / k1 if k1 > 1e-12 else -min(r)
    return f


def capsule(a, b, ra, rb):
    ab = sub(b, a)
    l2 = dot(ab, ab)
    def f(p):
        t = ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / l2
        t = 0.0 if t < 0 else 1.0 if t > 1 else t
        x, y, z = p[0] - a[0] - ab[0] * t, p[1] - a[1] - ab[1] * t, p[2] - a[2] - ab[2] * t
        return math.sqrt(x * x + y * y + z * z) - (ra + (rb - ra) * t)
    return f


def smin(a, b, k):
    h = k - abs(a - b)
    if h <= 0:
        return a if a < b else b
    return min(a, b) - h * h * 0.25 / k


def catmull(pts, per=6):
    out = []
    P = [pts[0]] + pts + [pts[-1]]
    for i in range(1, len(P) - 2):
        for s in range(per):
            t = s / per
            out.append(tuple(0.5 * (2 * P[i][k] + (-P[i - 1][k] + P[i + 1][k]) * t
                                    + (2 * P[i - 1][k] - 5 * P[i][k] + 4 * P[i + 1][k] - P[i + 2][k]) * t * t
                                    + (-P[i - 1][k] + 3 * P[i][k] - 3 * P[i + 1][k] + P[i + 2][k]) * t ** 3)
                             for k in range(3)))
    out.append(pts[-1])
    return out


def seg_dist(p, a, b):
    ab = sub(b, a)
    t = max(0.0, min(1.0, dot(sub(p, a), ab) / (dot(ab, ab) or 1e-12)))
    return length(sub(p, add(a, mul(ab, t)))), t


# ---------------------------------------------------------------- surface nets
def surface_nets(f, lo, hi, h, top=16):
    """mesh f = 0 on a grid of spacing h; blocks far from the surface are skipped"""
    n = [int(math.ceil((hi[a] - lo[a]) / h / top)) * top for a in range(3)]
    val = {}

    def F(i, j, k):
        v = val.get((i, j, k))
        if v is None:
            v = val[(i, j, k)] = f((lo[0] + i * h, lo[1] + j * h, lo[2] + k * h))
        return v
    cells = []

    def walk(i, j, k, s):
        if s == 1:
            cells.append((i, j, k))
            return
        c = (lo[0] + (i + s / 2) * h, lo[1] + (j + s / 2) * h, lo[2] + (k + s / 2) * h)
        if abs(f(c)) > 1.35 * s * h * 0.866:
            return
        s //= 2
        for di in (0, s):
            for dj in (0, s):
                for dk in (0, s):
                    walk(i + di, j + dj, k + dk, s)
    for i in range(0, n[0], top):
        for j in range(0, n[1], top):
            for k in range(0, n[2], top):
                walk(i, j, k, top)

    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    edges = [(p, q) for p in range(8) for q in range(p + 1, 8)
             if sum(abs(corners[p][a] - corners[q][a]) for a in range(3)) == 1]
    V, index = [], {}
    for (i, j, k) in cells:
        v = [F(i + a, j + b, k + c) for a, b, c in corners]
        if all(x < 0 for x in v) or all(x >= 0 for x in v):
            continue
        s, m = [0.0, 0.0, 0.0], 0
        for p, q in edges:
            if (v[p] < 0) != (v[q] < 0):
                t = v[p] / (v[p] - v[q])
                for a in range(3):
                    s[a] += corners[p][a] + (corners[q][a] - corners[p][a]) * t
                m += 1
        index[(i, j, k)] = len(V)
        V.append(tuple(lo[a] + ((i, j, k)[a] + s[a] / m) * h for a in range(3)))

    def grad(p):
        e = h * 0.35
        return norm((f((p[0] + e, p[1], p[2])) - f((p[0] - e, p[1], p[2])),
                     f((p[0], p[1] + e, p[2])) - f((p[0], p[1] - e, p[2])),
                     f((p[0], p[1], p[2] + e)) - f((p[0], p[1], p[2] - e))))
    N = [grad(p) for p in V]
    T = []
    for (i, j, k) in list(index):
        v0 = F(i, j, k)
        for ax in range(3):
            q = [i, j, k]
            q[ax] += 1
            v1 = F(*q)
            if (v0 < 0) == (v1 < 0):
                continue
            u, w = (ax + 1) % 3, (ax + 2) % 3
            ring = []
            for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = [i, j, k]
                c[u] -= du
                c[w] -= dw
                ring.append(index.get(tuple(c)))
            if None in ring:
                continue
            for tri in ((ring[0], ring[1], ring[2]), (ring[0], ring[2], ring[3])):
                a, b, c = (V[t] for t in tri)
                fn = cross(sub(b, a), sub(c, a))
                avg = add(add(N[tri[0]], N[tri[1]]), N[tri[2]])
                if dot(fn, avg) < 0:
                    tri = (tri[0], tri[2], tri[1])
                T.append(tuple((V[t], N[t]) for t in tri))
    return T


# ---------------------------------------------------------------- meshes on disk
def write_obj(name, tris, normals=True):
    """tris: ((p, n), (p, n), (p, n)), counter-clockwise from outside"""
    idx, V, F = {}, [], []
    for tri in tris:
        face = []
        for p, n in tri:
            key = (round(p[0], 5), round(p[1], 5), round(p[2], 5))
            i = idx.get(key)
            if i is None:
                i = idx[key] = len(V)
                V.append((p, n))
            face.append(i + 1)
        if len(set(face)) == 3:
            F.append(face)
    with open(os.path.join(outdir, name), "w") as o:
        for p, _ in V:
            o.write("v %.5f %.5f %.5f\n" % p)
        if normals:
            for _, n in V:
                o.write("vn %.4f %.4f %.4f\n" % n)
            for f in F:
                o.write("f %d//%d %d//%d %d//%d\n" % (f[0], f[0], f[1], f[1], f[2], f[2]))
        else:
            for f in F:
                o.write("f %d %d %d\n" % tuple(f))
    return rel + name


def area(tris):
    return sum(0.5 * length(cross(sub(t[1][0], t[0][0]), sub(t[2][0], t[0][0]))) for t in tris)


def subdivide(tris, levels):
    for _ in range(levels):
        out = []
        for t in tris:
            m = [(lerp(t[i][0], t[(i + 1) % 3][0], 0.5), norm(add(t[i][1], t[(i + 1) % 3][1]))) for i in range(3)]
            out += [(t[0], m[0], m[2]), (m[0], t[1], m[1]), (m[2], m[1], t[2]), (m[0], m[1], m[2])]
        tris = out
    return tris


def cut(tris, field):
    """split triangles along field = 0: (inside, outside)"""
    cache = {}
    def F(v):
        x = cache.get(v[0])
        if x is None:
            x = cache[v[0]] = field(v[0], v[1])
        return x
    inside, outside = [], []
    for t in tris:
        d = [F(v) for v in t]
        neg = [x < 0 for x in d]
        if all(neg):
            inside.append(t)
            continue
        if not any(neg):
            outside.append(t)
            continue
        polys = ([], [])		# in, out
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            da, db = d[i], d[(i + 1) % 3]
            polys[0 if da < 0 else 1].append(a)
            if (da < 0) != (db < 0):
                s = da / (da - db)
                m = (lerp(a[0], b[0], s), norm(lerp(a[1], b[1], s)))
                polys[0].append(m)
                polys[1].append(m)
        for poly, out in zip(polys, (inside, outside)):
            for i in range(1, len(poly) - 1):
                out.append((poly[0], poly[i], poly[i + 1]))
    return inside, outside


# ---------------------------------------------------------------- the cheetah
# local frame: sitting on y = 0, facing +x
TAIL = [(-0.30, 0.13, 0.0), (-0.45, 0.06, 0.04), (-0.59, 0.00, 0.10), (-0.68, -0.16, 0.15),
        (-0.69, -0.32, 0.18), (-0.75, -0.42, 0.20), (-0.85, -0.40, 0.21), (-0.90, -0.30, 0.21)]


class Cheetah:
    def __init__(self, head_yaw=0.0, head_pitch=0.0, seed=7):
        self.hy, self.hp = head_yaw, head_pitch
        self.hc = (0.225, 0.835, 0.0)		# head centre
        self.seed = seed
        parts = []		# (sdf, blend)

        def P(fn, k=0.045):
            parts.append((fn, k))
        P(ellipsoid((-0.21, 0.175, 0), (0.17, 0.145, 0.125), 35))		# pelvis
        P(capsule((-0.19, 0.23, 0), (-0.06, 0.37, 0), 0.115, 0.092), 0.06)	# loin (the tucked waist)
        P(capsule((-0.06, 0.37, 0), (0.07, 0.52, 0), 0.092, 0.112), 0.06)	# back
        P(ellipsoid((0.10, 0.455, 0), (0.115, 0.185, 0.112), -20), 0.06)	# deep chest
        P(capsule((0.10, 0.56, 0), (0.19, 0.765, 0), 0.088, 0.054), 0.05)	# neck
        for s in (-1, 1):
            P(ellipsoid((0.095, 0.47, s * 0.082), (0.062, 0.13, 0.045), -18), 0.035)	# shoulder
            P(capsule((0.115, 0.42, s * 0.083), (0.125, 0.265, s * 0.080), 0.050, 0.035), 0.03)
            P(capsule((0.125, 0.265, s * 0.080), (0.195, 0.062, s * 0.072), 0.036, 0.0245), 0.018)
            P(ellipsoid((0.225, 0.029, s * 0.072), (0.058, 0.031, 0.036)), 0.025)	# fore paw
            P(ellipsoid((-0.115, 0.17, s * 0.108), (0.155, 0.105, 0.062), 28), 0.03)	# thigh
            P(capsule((0.015, 0.205, s * 0.122), (-0.150, 0.045, s * 0.132), 0.050, 0.028), 0.025)
            P(capsule((-0.150, 0.040, s * 0.132), (0.060, 0.026, s * 0.143), 0.029, 0.024), 0.015)
            P(ellipsoid((0.085, 0.026, s * 0.145), (0.052, 0.027, 0.032)), 0.018)	# hind paw
        self.tail = catmull(TAIL, 5)
        m = len(self.tail) - 1
        segs = [capsule(self.tail[i], self.tail[i + 1], self.trad(i / m), self.trad((i + 1) / m)) for i in range(m)]
        P(lambda p: min(s(p) for s in segs), 0.035)
        self.body_parts = parts

        # the head, in its own frame (origin at its centre, facing +x)
        hp = []
        hp.append((ellipsoid((0.0, 0.004, 0), (0.083, 0.072, 0.074)), 0.02))
        hp.append((ellipsoid((0.060, -0.022, 0), (0.050, 0.033, 0.040)), 0.022))	# muzzle
        hp.append((ellipsoid((0.052, -0.050, 0), (0.034, 0.016, 0.028)), 0.014))	# chin
        for s in (-1, 1):
            hp.append((ellipsoid((0.016, -0.026, s * 0.043), (0.044, 0.035, 0.033)), 0.022))	# cheek
            hp.append((ellipsoid((0.050, 0.034, s * 0.032), (0.030, 0.016, 0.022), -12), 0.018))	# brow
            hp.append((ellipsoid((-0.030, 0.076, s * 0.056), (0.017, 0.034, 0.029), 14), 0.012))	# ear
        self.head_parts = hp
        self.eyes = [(0.067, 0.010, s * 0.036) for s in (-1, 1)]

    @staticmethod
    def trad(s):
        return 0.050 - 0.018 * min(1.0, s * 2.2) + (0.008 if s > 0.7 else 0.0) * min(1.0, (s - 0.7) * 6)

    def to_head(self, p):
        q = yaw(sub(p, self.hc), -self.hy)
        c, s = math.cos(math.radians(self.hp)), math.sin(math.radians(self.hp))
        return (q[0] * c + q[1] * s, -q[0] * s + q[1] * c, q[2])

    def from_head(self, q):
        c, s = math.cos(math.radians(self.hp)), math.sin(math.radians(self.hp))
        return add(self.hc, yaw((q[0] * c - q[1] * s, q[0] * s + q[1] * c, q[2]), self.hy))

    def head_sdf(self, p):
        q = self.to_head(p)
        d = 1e9
        for fn, k in self.head_parts:
            d = smin(d, fn(q), k)
        for e in self.eyes:		# shallow sockets
            r = length(sub(q, (e[0] + 0.010, e[1], e[2] * 1.05)))
            d = max(d, 0.0135 - r)
        return d

    def sdf(self, p):
        d = 1e9
        for fn, k in self.body_parts:
            d = smin(d, fn(p), k)
        if length(sub(p, self.hc)) < 0.30:
            d = smin(d, self.head_sdf(p), 0.028)
        else:
            d = min(d, length(sub(p, self.hc)) - 0.16)
        return d

    def tail_at(self, p):
        """(distance outside the tail's surface, position 0..1 along it)"""
        m = len(self.tail) - 1
        best, at = 1e9, 0.0
        for i in range(m):
            d, t = seg_dist(p, self.tail[i], self.tail[i + 1])
            d -= self.trad((i + t) / m)
            if d < best:
                best, at = d, (i + t) / m
        return best, at

    def meshes(self, h, spot_scale=1.0):
        """{(colour, region): triangles}"""
        T = surface_nets(self.sdf, (-1.0, -0.52, -0.30), (0.46, 1.02, 0.34), h)
        if h > 0.015:
            T = subdivide(T, 2)		# flat facets, but fine enough to carry round spots
        rnd = random.Random(self.seed)

        def is_head(p):
            return length(sub(p, self.hc)) < 0.135

        # spots: dart throwing over the surface's own points
        pts = [v for t in T for v in t]
        rnd.shuffle(pts)
        cell = 0.06
        grid = {}
        spots = []

        def near(p, reach=1):
            c = tuple(int(math.floor(p[a] / cell)) for a in range(3))
            for i in range(c[0] - reach, c[0] + reach + 1):
                for j in range(c[1] - reach, c[1] + reach + 1):
                    for k in range(c[2] - reach, c[2] + reach + 1):
                        yield from grid.get((i, j, k), ())

        def cream_field(p, n):
            """< 0: the pale underside, chin and muzzle"""
            d = 1e9
            if is_head(p):
                q = self.to_head(p)
                d = min(length(sub(q, (0.085, -0.040, 0))) - 0.052, q[1] + 0.045 - 0.25 * q[0])
                return d
            if self.tail_at(p)[0] < 0.006:
                return max(0.93 - self.tail_at(p)[1], -1) * 0.4	# the white tip
            front = (0.62 * n[0] - 0.55 * n[1])		# faces forward and down
            if -0.12 < p[0] and 0.2 < p[1] < 0.80:
                d = min(d, (0.48 - front) * 0.08 + max(0.0, abs(p[2]) - 0.075))
            d = min(d, (n[1] + 0.55) * 0.08)		# undersides
            return d

        def spot_ok(p, n):
            if is_head(p):
                q = self.to_head(p)
                if q[0] > 0.035 and q[1] < 0.045:
                    return False		# keep the face clean for eyes and tear marks
                if q[1] > 0.062 and abs(q[2]) > 0.035:
                    return False		# ears
            return cream_field(p, n) > 0.012 or (not is_head(p) and p[1] < 0.3 and n[1] > -0.7)

        for p, n in pts:
            small = is_head(p) or (p[1] < 0.24 and p[0] > 0.06)
            r = (rnd.uniform(0.0045, 0.0075) if small else rnd.uniform(0.0105, 0.0195)) * spot_scale
            gap = (0.011 if small else 0.017) * spot_scale
            td, ts = self.tail_at(p)
            if td < 0.006 and ts > 0.62:
                continue		# the tail's end has rings instead
            if not spot_ok(p, n):
                continue
            if all(length(sub(p, c)) > r + rr + gap for c, rr in near(p)):
                spots.append((p, r))
                grid.setdefault(tuple(int(math.floor(p[a] / cell)) for a in range(3)), []).append((p, r))

        tear = []
        for s in (-1, 1):
            tear.append(catmull([(0.064, 0.004, s * 0.022), (0.082, -0.010, s * 0.029), (0.084, -0.028, s * 0.036),
                                 (0.070, -0.041, s * 0.040), (0.050, -0.047, s * 0.044)], 4))

        def dark_field(p, n):
            d = 0.03
            if is_head(p):
                q = self.to_head(p)
                for line in tear:
                    for i in range(len(line) - 1):
                        d = min(d, seg_dist(q, line[i], line[i + 1])[0] - 0.0074)
                for e in self.eyes:		# the eye's dark rim
                    d = min(d, length(sub(q, e)) - 0.019)
                d = min(d, length(((q[0] - 0.110), (q[1] + 0.008) * 1.5, q[2] * 0.75)) - 0.018)	# nose
                d = min(d, seg_dist(q, (0.098, -0.040, -0.022), (0.098, -0.040, 0.022))[0] - 0.0032)	# mouth
                if q[1] > 0.070 and abs(q[2]) > 0.03:
                    d = min(d, (q[0] + 0.022) * 0.6)		# the ears' dark backs
            td, ts = self.tail_at(p)
            if td < 0.006 and 0.62 < ts < 0.93:
                d = min(d, math.cos((ts - 0.62) / 0.31 * math.pi * 7) * 0.012 + 0.002)
            for c, r in near(p):
                w = 1 + 0.35 * (vnoise(p[0] * 90, p[1] * 90, p[2] * 90) - 0.5)	# not quite round
                d = min(d, length(sub(p, c)) - r * w)
            return d

        dark, rest = cut(T, dark_field)
        cream, tawny = cut(rest, cream_field)
        out = {}
        for colour, tris in (("tawny", tawny), ("cream", cream), ("dark", dark)):
            for t in tris:
                c = mul(add(add(t[0][0], t[1][0]), t[2][0]), 1 / 3)
                out.setdefault((colour, "head" if is_head(c) else "body"), []).append(t)
        return out


# ---------------------------------------------------------------- the world
def rock_mesh(ground, seed=3, h=0.065):
    # (h only sets the detail; the shape is the same)
    """a flat-topped boulder under the cheetah (its top at y = 0), faceted"""
    hh = -ground
    blobs = [ellipsoid((0.14, -0.36, -0.02), (0.70, 0.50, 0.50)),
             ellipsoid((-0.22, -0.60, 0.00), (0.50, 0.46, 0.46)),
             ellipsoid((0.62, -0.58, 0.05), (0.42, 0.36, 0.42), 20),
             ellipsoid((0.05, -hh, 0.0), (1.05, hh * 0.75, 0.80))]
    if hh > 1.2:
        blobs += [ellipsoid((0.45, -hh * 0.55, -0.15), (0.75, hh * 0.42, 0.70), 15),
                  ellipsoid((-0.35, -hh * 0.75, 0.20), (0.85, hh * 0.40, 0.75), -10),
                  ellipsoid((1.0, -hh, 0.30), (0.85, hh * 0.45, 0.70))]

    def f(p):
        d = 1e9
        for b in blobs:
            d = smin(d, b(p), 0.07)
        nz = vnoise(p[0] * 3.1 + seed, p[1] * 4.3, p[2] * 3.1) - 0.5
        nz2 = vnoise(p[0] * 8 + 11, p[1] * 11, p[2] * 8) - 0.5
        d += 0.17 * nz + 0.05 * nz2
        top = p[1] + 0.004 + 0.02 * max(0.0, nz2)
        return max(d, top)
    ext = 2.2 if hh > 1.2 else 1.4
    return surface_nets(f, (-ext, ground - 0.2, -1.2), (ext + 0.4, 0.1, 1.2), h)


def tube(tris, pts, radii, sides=6):
    rings = []
    for i, p in enumerate(pts):
        d = norm(sub(pts[min(i + 1, len(pts) - 1)], pts[max(i - 1, 0)]))
        a = norm(cross(d, (0.3, 0.1, 0.9)))
        b = cross(d, a)
        rings.append([(add(p, mul(add(mul(a, math.cos(t)), mul(b, math.sin(t))), radii[i])),
                       add(mul(a, math.cos(t)), mul(b, math.sin(t))))
                      for t in (2 * math.pi * k / sides for k in range(sides))])
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(sides):
            j = (k + 1) % sides
            tris.append((r0[k], r0[j], r1[j]))
            tris.append((r0[k], r1[j], r1[k]))


def leaf(tris, p, size, rnd):
    pts = []
    for k in range(3):
        a = 2.1 * k + rnd.uniform(0, 6.3)
        pts.append(add(p, (math.cos(a) * size, rnd.uniform(-0.35, 0.35) * size, math.sin(a) * size)))
    n = norm(cross(sub(pts[1], pts[0]), sub(pts[2], pts[0])))
    tris.append(tuple((q, n) for q in pts))


def acacia(tris, base, height, rnd, leaves=2600, flat=False):
    """an umbrella thorn: a leaning trunk that forks into limbs under flat pads of leaves"""
    H = height
    fork = add(base, (rnd.uniform(-0.05, 0.05) * H, 0.34 * H, rnd.uniform(-0.05, 0.05) * H))
    tube(tris, [add(base, (0, -0.05 * H, 0)), lerp(base, fork, 0.5), fork], [0.045 * H, 0.032 * H, 0.028 * H])
    pads = []
    nl = 8 if flat else 6
    for i in range(nl):
        a = 2 * math.pi * i / nl + rnd.uniform(-0.3, 0.3)
        reach = rnd.uniform(0.28, 0.62) * H
        end = add(base, (math.cos(a) * reach, (rnd.uniform(0.84, 0.90) if flat else rnd.uniform(0.80, 0.93)) * H,
                         math.sin(a) * reach * 0.8))
        mid = add(lerp(fork, end, 0.45), (0, 0.10 * H, 0))
        path = catmull([fork, mid, end], 5)
        tube(tris, path, [0.022 * H * (1 - 0.75 * k / (len(path) - 1)) for k in range(len(path))], 5)
        for _ in range(2):
            e2 = add(end, (rnd.uniform(-0.2, 0.2) * H, rnd.uniform(0.02, 0.10) * H * (0.6 if flat else 1.0),
                           rnd.uniform(-0.15, 0.15) * H))
            tube(tris, [mid, lerp(mid, e2, 0.6), e2], [0.010 * H, 0.007 * H, 0.003 * H], 4)
            pads.append((e2, rnd.uniform(0.15, 0.27) * H))
        pads.append((end, rnd.uniform(0.18, 0.30) * H))
    pads.append((add(base, (0, (0.93 if flat else 0.98) * H, 0)), 0.34 * H))
    for c, r in pads:
        for _ in range(leaves // len(pads) * 3):
            a, q = rnd.uniform(0, 6.2832), math.sqrt(rnd.random())
            if flat:		# a level top, the underside ragged
                y = rnd.uniform(-0.65, 0.20) * 0.30 * r * (1 - q * q * 0.8) + 0.08 * r * (1 - q ** 4)
                leaf(tris, add(c, (math.cos(a) * q * r * 1.15, y, math.sin(a) * q * r * 0.9)), 0.0115 * H, rnd)
                continue
            y = rnd.uniform(-0.5, 0.5) * 0.20 * r + 0.22 * r * (1 - q * q)
            leaf(tris, add(c, (math.cos(a) * q * r, y, math.sin(a) * q * r * 0.8)), 0.017 * H, rnd)


def ground_height(x, z, ground):
    far = min(1.0, max(0.0, (math.hypot(x, z) - 8) / 25))
    return ground + far * (vnoise(x * 0.07 + 5, 0, z * 0.07) - 0.5) * 1.4


def ground_mesh(ground, R=90.0):
    def axis(n=90):
        return [R * math.copysign(abs(2 * i / n - 1) ** 1.8, 2 * i / n - 1) for i in range(n + 1)]
    xs = axis()
    V = [[(x, ground_height(x, z, ground), z) for x in xs] for z in xs]
    T = []
    for j in range(len(xs) - 1):
        for i in range(len(xs) - 1):
            a, b, c, d = V[j][i], V[j + 1][i], V[j + 1][i + 1], V[j][i + 1]
            for t in ((a, b, c), (a, c, d)):
                T.append(tuple((p, (0, 1, 0)) for p in t))
    return T


def ridge(tris, cam, dist, height, ground, seed, steps=160):
    """a far range of hills: a wavy wall, an arc about the camera's view"""
    eye, fwd = cam.eye, cam.fh
    base = math.atan2(fwd[2], fwd[0])
    prev = None
    for i in range(steps + 1):
        a = base + math.radians(-75 + 150 * i / steps)
        x, z = eye[0] + dist * math.cos(a), eye[2] + dist * math.sin(a)
        t = i / steps * 14 + seed * 7.3
        y = ground + height * max(0.06, 1.6 * (vnoise(t, seed, 0) - 0.3) + 0.35 * vnoise(t * 3.7, seed, 2))
        cur = ((x, ground - 1.0, z), (x, y, z))
        if prev:
            n = (-math.cos(a), 0, -math.sin(a))
            tris.append(((prev[0], n), (cur[0], n), (cur[1], n)))
            tris.append(((prev[0], n), (cur[1], n), (prev[1], n)))
        prev = cur


def grass_roots(cam, ground, rnd, tufts, near, far, size=(0.025, 0.07)):
    """small flat triangles on the ground, in view: the hair block grows tufts on them"""
    T = []
    while len(T) < tufts:
        d = near * (far / near) ** rnd.random()
        sx = rnd.uniform(-1.15, 1.15)
        p = cam.ground_point(sx, d)
        if math.hypot((p[0] - 0.1) / 1.0, p[2] / 0.75) < 1.0:
            continue
        y = ground_height(p[0], p[2], ground) + 0.004
        s = rnd.uniform(*size)
        q = [(p[0] + s, y, p[2]), (p[0] - s * 0.6, y, p[2] + s * 0.8), (p[0] - s * 0.6, y, p[2] - s * 0.8)]
        T.append(((q[0], (0, 1, 0)), (q[2], (0, 1, 0)), (q[1], (0, 1, 0))))
    return T


# ---------------------------------------------------------------- camera and sky
class Camera:
    def __init__(self, eye, coi, focal, ground):
        self.eye, self.coi, self.focal, self.ground = eye, coi, focal, ground
        f = sub(coi, eye)
        self.fh = norm((f[0], 0, f[2]))
        self.right = norm(cross(self.fh, (0, 1, 0)))

    def direction(self, sx):
        """the level direction seen at screen x = sx (-1 left edge .. 1 right edge)"""
        return norm(add(self.fh, mul(self.right, sx * 0.5 / self.focal)))

    def ground_point(self, sx, dist):
        p = add(self.eye, mul(self.direction(sx), dist))
        return (p[0], self.ground, p[2])

    def sun(self, sx, elev):
        d = self.direction(sx)
        e = math.radians(elev)
        return (d[0] * math.cos(e), math.sin(e), d[2] * math.cos(e))


def write_hdr(path, sun, p):
    """an equirectangular sunset: gradient by height, glow about the sun, its disk,
    streaks of cloud (mray's mapping: u = 1/2 + atan2(z, x) / 2pi, v = acos(y) / pi)"""
    W, H = p.get("size", (1024, 512))
    stops = p["sky"]		# (elevation degrees, rgb)
    rad = math.radians(p["sun_radius"])
    with open(path, "wb") as o:
        o.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (H, W))
        for j in range(H):
            th = (j + 0.5) / H * math.pi
            el = 90 - math.degrees(th)
            row = bytearray()
            base = stops[0][1]
            for (e0, c0), (e1, c1) in zip(stops, stops[1:]):
                if el >= e0:
                    t = min(1.0, (el - e0) / (e1 - e0))
                    base = lerp(c0, c1, t)
            y, st = math.cos(th), math.sin(th)
            for i in range(W):
                az = ((i + 0.5) / W - 0.5) * 2 * math.pi
                d = (st * math.cos(az), y, st * math.sin(az))
                ang = math.acos(max(-1.0, min(1.0, dot(d, sun))))
                deg = math.degrees(ang)
                if el < -0.3:
                    c = p["below"]
                else:
                    g1, g2 = math.exp(-max(0.0, deg - p["sun_radius"]) / 5.0), math.exp(-deg / 24.0)
                    c = add(base, add(mul(p["glow"], g1), mul(p["glow"], 0.28 * g2)))
                    if p["clouds"] > 0 and 1.5 < el < 40:
                        n = (vnoise(d[0] * 5, y * 55, d[2] * 5) * 0.65 + vnoise(d[0] * 13, y * 120, d[2] * 13) * 0.35)
                        k = max(0.0, n - 0.52) * 3.2 * p["clouds"] * min(1.0, (el - 1.5) / 4) * max(0.0, 1 - el / 40)
                        lit = add(p["cloud"], mul(p["glow"], 0.5 * math.exp(-deg / 22.0)))
                        c = lerp(c, lit, min(1.0, k))
                    if ang < rad * 1.04:
                        t = min(1.0, (rad * 1.04 - ang) / (rad * 0.08))
                        q = (ang / rad) ** 2
                        disk = lerp(p["disk"], p["disk_edge"], min(1.0, q))
                        c = lerp(c, disk, t)
                m = max(c)
                if m < 1e-32:
                    row += b"\0\0\0\0"
                else:
                    f, e = math.frexp(m)
                    s = f * 256.0 / m
                    row += struct.pack("4B", int(c[0] * s), int(c[1] * s), int(c[2] * s), e + 128)
            o.write(row)


# ---------------------------------------------------------------- scene text
def matte(c):
    return "color %s\n        ambient .1 .1 .1\n        phong 1\n        specular 0" % v3(c)


def mesh_block(path, material, smooth=True, turn=0.0):
    return """    begin_mesh
      file %s
      rotate 0 %g 0
      smooth %d
      begin_material
        %s
      end_material
    end_mesh
""" % (path, turn, 1 if smooth else 0, material)


def hair_block(colour, count, length_, root, seed, gravity=1.2, spread=0.35, segments=4, tip=None,
               clump=0.2, jitter=0.35, rough=0.35, direction=None, curl=0.0):
    d = "      direction %s\n" % v3(direction) if direction else ""
    return """    begin_hair
      on_previous
%s      count %d
      length %g
      length_jitter %g
      root_width %g
      tip_width %g
      spread %g
      gravity %g
      clump %g
      clump_size 14
      curl %g
      segments %d
      seed %d
      begin_material
        hair_color %s
        hair_roughness %g
        hair_azimuthal_roughness 0.6
      end_material
    end_hair
""" % (d, count, length_, jitter, root, tip if tip else root * 0.18, spread, gravity, clump, curl, segments, seed,
       v3(colour), rough)


GOLDEN = dict(
    sky=[(0, (1.05, 0.52, 0.19)), (4, (0.98, 0.50, 0.22)), (11, (0.66, 0.38, 0.30)), (22, (0.34, 0.27, 0.36)),
         (45, (0.14, 0.18, 0.34)), (90, (0.06, 0.10, 0.26))],
    glow=(1.10, 0.52, 0.13), disk=(9.0, 6.0, 2.4), disk_edge=(6.0, 2.6, 0.55), sun_radius=1.7,
    cloud=(0.55, 0.22, 0.20), clouds=0.9, below=(0.10, 0.06, 0.025))
EMBER = dict(
    sky=[(0, (0.52, 0.125, 0.020)), (3, (0.56, 0.150, 0.028)), (8, (0.30, 0.070, 0.045)), (16, (0.12, 0.030, 0.060)),
         (40, (0.045, 0.022, 0.07)), (90, (0.015, 0.015, 0.05))],
    glow=(0.20, 0.060, 0.006), disk=(3.6, 1.9, 0.40), disk_edge=(2.2, 0.62, 0.05), sun_radius=5.6,
    cloud=(0.14, 0.03, 0.05), clouds=1.1, below=(0.015, 0.007, 0.004))
ROSE = dict(
    sky=[(0, (1.05, 0.58, 0.30)), (3, (1.00, 0.55, 0.33)), (9, (0.72, 0.40, 0.40)), (20, (0.33, 0.28, 0.45)),
         (45, (0.13, 0.19, 0.40)), (90, (0.05, 0.10, 0.28))],
    glow=(1.15, 0.58, 0.17), disk=(10.0, 7.0, 3.2), disk_edge=(7.0, 3.4, 0.9), sun_radius=1.5,
    cloud=(0.80, 0.34, 0.27), clouds=1.15, below=(0.10, 0.06, 0.03))

TAWNY, CREAM, DARK = (0.66, 0.40, 0.135), (0.90, 0.78, 0.56), (0.030, 0.018, 0.010)


def skin_material(style, colour):
    c = {"tawny": TAWNY, "cream": CREAM, "dark": DARK}[colour]
    if style == "facet":
        if colour == "tawny":
            return ("color .80 .52 .20\n        ambient .1 .1 .1\n        metal .93 .64 .27\n        roughness 0.34\n"
                    "        clearcoat 0.6\n        clearcoat_roughness 0.08")
        if colour == "dark":
            return ("color .018 .012 .008\n        ambient .1 .1 .1\n        plastic\n        roughness 0.22\n"
                    "        clearcoat 1\n        clearcoat_roughness 0.05")
        return ("color .86 .74 .52\n        ambient .1 .1 .1\n        plastic\n        roughness 0.3\n"
                "        clearcoat 0.8\n        clearcoat_roughness 0.06")
    return matte(mul(c, 0.82))


def build(key, c):
    rnd = random.Random(c.get("seed", 11))
    ground = c["ground"]
    cam = Camera(c["eye"], c["coi"], c["focal"], ground)
    sun = cam.sun(c["sun_x"], c["sun_el"])
    sky = c["sky"]
    write_hdr(os.path.join(outdir, "sky_%s.hdr" % key), sun, sky)
    body = []

    # the cheetah
    cat = Cheetah(c["head_yaw"], c.get("head_pitch", 0.0))
    style = c["style"]
    hero = c.get("hero", False)
    m = cat.meshes(0.043 if style == "facet" else 0.0070 if hero else 0.0095, 1.12)
    if hero:		# the ears get their own, longer fringe, to catch the sun
        for colour in ("tawny", "cream", "dark"):
            head = m.pop((colour, "head"), [])
            for t in head:
                q = cat.to_head(mul(add(add(t[0][0], t[1][0]), t[2][0]), 1 / 3))
                m.setdefault((colour, "ear" if q[1] > 0.058 and abs(q[2]) > 0.028 else "head"), []).append(t)
    turn = c["turn"]
    strands = 0
    for n, ((colour, region), tris) in enumerate(sorted(m.items())):
        path = write_obj("%s_%s_%s.obj" % (key, colour, region), tris, normals=(style != "facet"))
        body.append(mesh_block(path, skin_material(style, colour), style != "facet", turn))
        if hero:
            L, w, density = {"head": (0.0065, 0.0011, 220000), "ear": (0.013, 0.0011, 200000),
                             "body": (0.019, 0.0014, 150000)}[region]
            col = {"tawny": (0.70, 0.40, 0.11), "cream": (0.92, 0.78, 0.52), "dark": (0.016, 0.009, 0.004)}[colour]
            if colour == "dark":
                L *= 0.7
            count = int(area(tris) * density)
            if count > 20:
                body.append(hair_block(col, count, L, w, 40 + n, gravity=1.5, spread=0.30, segments=4))
                strands += count
        elif style in ("fur", "rim"):
            a = area(tris)
            head = region == "head"
            if style == "fur":
                L, w, density = (0.0065, 0.0017, 100000) if head else (0.017, 0.0022, 70000)
                col = {"tawny": TAWNY, "cream": CREAM, "dark": DARK}[colour]
            else:
                L, w, density = (0.008, 0.0015, 80000) if head else (0.030, 0.0017, 55000)
                col = {"tawny": (0.62, 0.34, 0.09), "cream": (0.85, 0.66, 0.38), "dark": (0.05, 0.025, 0.01)}[colour]
            if colour == "dark":
                L *= 0.8
            count = int(a * density)
            if count > 20:
                body.append(hair_block(col, count, L, w, 40 + n, gravity=1.5, spread=0.30, segments=3))
                strands += count
    for e in cat.eyes:
        p = yaw(cat.from_head((e[0] - 0.0045, e[1], e[2])), turn)
        body.append("""    begin_sphere
      position %s
      radius 0.0128
      begin_material
        color .30 .13 .015
        ambient 0 0 0
        specular 0
        plastic
        roughness 0.03
        clearcoat 1
        clearcoat_roughness 0.02
      end_material
    end_sphere
""" % v3(p))

    # the rock, the ground, the grass
    body.append(mesh_block(write_obj("%s_rock.obj" % key, rock_mesh(ground, h=0.040 if hero else 0.065), normals=False),
                           matte(c.get("rock", (0.23, 0.145, 0.095))), False, turn * c.get("rock_turn", 1.0)))
    body.append(mesh_block(write_obj("%s_ground.obj" % key, ground_mesh(ground)),
                           matte(c.get("earth", (0.40, 0.255, 0.095)))))
    grass = c.get("grass", (0.80, 0.57, 0.22))
    for n, (tufts, near, far, count, L, w) in enumerate(c.get("grass_bands", [])):
        roots = grass_roots(cam, ground, rnd, tufts, near, far)
        body.append(mesh_block(write_obj("%s_roots%d.obj" % (key, n), roots), matte(mul(grass, 0.45))))
        body.append(hair_block(grass, count, L, w, 90 + n, gravity=0.35, spread=0.38, segments=4, clump=0.0,
                               jitter=0.6, rough=0.45, direction=(0, 1, 0)))
        strands += count

    for n, g in enumerate(c.get("grass_mix", [])):
        roots = grass_roots(cam, ground, rnd, g["tufts"], g["near"], g["far"], g["size"])
        body.append(mesh_block(write_obj("%s_tufts%d.obj" % (key, n), roots), matte(mul(g["colour"], 0.5))))
        body.append(hair_block(g["colour"], g["count"], g["length"], g["width"], 120 + n, gravity=g["bend"],
                               spread=g["spread"], segments=6, clump=0.0, jitter=0.75, rough=0.6,
                               direction=g["lean"]))
        strands += g["count"]

    # acacias and hills
    trees = []
    trnd = random.Random(31)
    for n, (sx, dist, height, leaves) in enumerate(c["acacias"]):
        p = cam.ground_point(sx, dist)
        base = (p[0], ground_height(p[0], p[2], ground), p[2])
        if not hero:
            acacia(trees, base, height, rnd, leaves)
            continue
        # a crisp silhouette: a flat (unlit) colour, paler the farther the tree
        one = []
        acacia(one, base, height, trnd, leaves * 7, flat=True)
        t = 1 - math.exp(-max(0.0, dist - 15) / 48)
        shade = lerp((0.010, 0.0045, 0.002), (0.30, 0.13, 0.052), t)
        body.append(mesh_block(write_obj("%s_acacia%d.obj" % (key, n), one, normals=False),
                               "color %s\n        ambient 0 0 0\n        specular 0" % v3(shade), False))
    if trees:
        body.append(mesh_block(write_obj("%s_acacia.obj" % key, trees, normals=False),
                               matte((0.055, 0.045, 0.018)), False))
    for n, (dist, height, colour) in enumerate(c["ridges"]):
        t = []
        ridge(t, cam, dist, height, ground, n + 2, 720 if hero else 160)
        body.append(mesh_block(write_obj("%s_ridge%d.obj" % (key, n), t), matte(colour)))

    lights = []
    far = 150.0
    keys = [(cam.sun(sx, el), colour, ang) for sx, el, colour, ang in c["lights"]]
    for r, u, back, colour, ang in c["fills"]:		# from the camera's side
        keys.append((norm(add(add(mul(cam.right, r), (0, u, 0)), mul(cam.fh, -back))), colour, ang))
    for d, colour, ang in keys:
        at = mul(d, far)
        watts = 4 * math.pi ** 2 * sum(x * x for x in sub(at, cam.coi))		# so `color` is what the cheetah gets
        lights.append("""    begin_light
      position %s
      radius %.1f
      shadow_samples 1
      color %s
      power %.6g
    end_light
""" % (v3(at), far * math.tan(math.radians(ang)), v3(colour), watts))

    text = """# scenes/cheetah_%s.ray: %s
# Written by scenes/make_cheetah.py (edit that, not this; it also writes models/cheetah/).
begin_frame

  integrator path
  tonemap %s
  exposure %g
  bloom %g
  bloom_radius 0.5
  bloom_threshold 1.4
  environment %ssky_%s.hdr
  environment_intensity %g
  environment_visible on
  fog density %g
  fog_color %s
  fog_g %g

  begin_scene
    background .2 .1 .05
    background2 .2 .1 .05

%s
%s
  end_scene

  begin_view
    coi %s
    eye %s
    focal %g
    vwidth 1
    aspect 1.7777778
    xres %d
    up 0 1 0
    n %d
%s  end_view

end_frame
""" % (key, c["title"], c.get("tonemap", "aces"), c.get("exposure", 0.0), c.get("bloom", 0.12), rel, key,
       c.get("env", 1.0), c["fog"], v3(c["fog_color"]), c.get("fog_g", 0.6),
       "".join(lights), "".join(body), v3(cam.coi), v3(cam.eye), cam.focal, c.get("xres", 480), c.get("n", 5), c.get("lens", ""))
    with open(os.path.join(here, "cheetah_%s.ray" % key), "w") as o:
        o.write(text)
    print("wrote scenes/cheetah_%s.ray (%d strands)" % (key, strands))


HILLS = [(46.0, 2.3, (0.16, 0.085, 0.055)), (72.0, 4.2, (0.22, 0.13, 0.12))]

CONCEPTS = {
    "a": dict(
        title="(a) sculptural smooth forms with short fur, side light",
        style="fur", ground=-0.78, eye=(1.40, 0.56, 4.90), coi=(0.40, 0.335, 0.0), focal=1.62,
        turn=8, head_yaw=-13, sky=GOLDEN, sun_x=0.66, sun_el=5.2,
        lights=[(2.9, 17, (3.5, 2.05, 0.85), 1.6)], fills=[(0.55, 0.5, 0.65, (0.85, 0.52, 0.27), 5), (-0.8, 0.5, 0.5, (0.16, 0.16, 0.30), 8)],
        fog=0.011, fog_color=(0.96, 0.74, 0.52), env=0.85, exposure=0.0, rock=(0.34, 0.215, 0.14),
        grass=(0.36, 0.215, 0.065),
        grass_bands=[(300, 3.0, 9, 8000, 0.15, 0.005), (550, 9, 26, 8000, 0.22, 0.014)],
        acacias=[(0.34, 27, 3.7, 3200), (-0.80, 36, 4.0, 1800), (0.95, 42, 3.2, 1200)], ridges=HILLS),
    "b": dict(
        title="(b) faceted low-poly, gold metal under clearcoat",
        style="facet", ground=-0.80, eye=(2.30, 0.80, 3.95), coi=(-0.22, 0.31, 0.0), focal=1.72,
        turn=-14, head_yaw=44, sky=ROSE, sun_x=-0.60, sun_el=6.5,
        lights=[(2.4, 28, (2.7, 1.75, 0.95), 2.0), (-1.5, 11, (2.2, 1.0, 0.35), 1.5)], fills=[(-0.5, 0.7, 0.55, (0.95, 0.62, 0.50), 4)],
        fog=0.010, fog_color=(0.96, 0.70, 0.55), env=1.1, exposure=0.0, rock=(0.19, 0.10, 0.12),
        grass=(0.40, 0.19, 0.085),
        grass_bands=[(220, 2.4, 8, 6500, 0.16, 0.008), (500, 8, 24, 7000, 0.22, 0.018)],
        acacias=[(-0.52, 18, 3.8, 3200), (0.55, 30, 3.8, 1600), (0.93, 21, 2.6, 1300)],
        ridges=[(46.0, 2.3, (0.17, 0.075, 0.085)), (72.0, 4.2, (0.23, 0.12, 0.16))]),
    "c": dict(
        title="(c) a silhouette against a huge setting sun, rim-lit fur",
        style="rim", ground=-0.76, eye=(0.05, 0.02, 7.0), coi=(0.05, 0.29, 0.0), focal=2.75,
        turn=0, head_yaw=5, sky=EMBER, sun_x=0.12, sun_el=5.0,
        lights=[(1.25, 9, (3.6, 1.45, 0.28), 2.0), (-1.30, 16, (1.9, 0.70, 0.18), 2.0)],
        fog=0.008, fog_color=(0.90, 0.46, 0.22), fog_g=0.65, env=1.0, exposure=-0.15, bloom=0.09, fills=[(-0.4, 0.5, 0.8, (0.10, 0.045, 0.045), 8)],
        rock=(0.07, 0.035, 0.022), earth=(0.11, 0.055, 0.022), grass=(0.17, 0.070, 0.018),
        grass_bands=[(260, 4.6, 11, 9000, 0.19, 0.006), (600, 11, 28, 9000, 0.24, 0.017)],
        acacias=[(-0.68, 25, 3.5, 3000), (0.78, 38, 3.4, 1800)],
        ridges=[(55.0, 1.7, (0.05, 0.016, 0.012)), (80.0, 3.8, (0.09, 0.03, 0.028))]),
    "d": dict(
        title="(d) the lookout: from behind, high on a kopje over the plains",
        style="fur", ground=-2.55, eye=(-1.35, 0.98, 3.65), coi=(0.55, 0.50, -0.45), focal=1.36,
        turn=24, head_yaw=-4, rock_turn=0.6, sky=GOLDEN, sun_x=0.50, sun_el=4.6,
        lights=[(1.9, 15, (3.8, 2.1, 0.75), 1.4)], fills=[(-0.7, 0.6, 0.45, (0.40, 0.27, 0.24), 6)],
        fog=0.016, fog_color=(0.98, 0.72, 0.46), fog_g=0.7, env=0.85, exposure=-0.1, grass=(0.30, 0.175, 0.052), rock=(0.34, 0.215, 0.14),
        grass_bands=[(900, 4, 16, 13000, 0.20, 0.011), (900, 16, 40, 8000, 0.28, 0.028)],
        acacias=[(0.27, 27, 3.9, 3000), (0.84, 19, 3.1, 2600), (-0.05, 44, 3.6, 1500), (-0.66, 30, 3.8, 1700),
                 (-0.30, 52, 3.4, 900), (0.60, 36, 2.9, 900), (-0.90, 44, 3.5, 900), (0.97, 55, 3.4, 700)],
        ridges=[(48.0, 2.2, (0.17, 0.09, 0.065)), (74.0, 4.6, (0.22, 0.14, 0.15))]),
}

# the hero: the chosen one, (d), with its composition and mood
CONCEPTS["hero"] = dict(CONCEPTS["d"])
CONCEPTS["hero"].update(
    title="the lookout: a cheetah on a kopje looks over the plains at golden hour",
    hero=True, xres=1920, n=6, lens="    vignette 0.32\n    film_grain 0.018 1.5\n",
    sky=dict(GOLDEN, glow=(0.72, 0.34, 0.085), disk=(17.0, 12.0, 6.0), disk_edge=(14.0, 7.5, 2.3),
             sun_radius=1.25, size=(4096, 2048)),
    sun_el=4.3, bloom=0.07, fog=0.0095, exposure=-0.62, env=0.9,
    # the key, and a low warm rim from the sun's side for the back, ears and shoulders
    lights=[(1.9, 15, (2.5, 1.35, 0.48), 1.4), (0.85, 19, (2.9, 1.35, 0.34), 1.0)],
    fills=[(-0.7, 0.6, 0.45, (0.66, 0.45, 0.36), 6)],
    grass_bands=[],
    # dry grass: mixed heights, warm and dark tones, some blades bent over
    grass_mix=[
        dict(tufts=800, near=4, far=15, size=(0.015, 0.065), count=11000, length=0.22, width=0.0065,
             colour=(0.22, 0.100, 0.022), bend=0.55, spread=0.34, lean=(0.08, 1, 0.0)),
        dict(tufts=380, near=4, far=16, size=(0.03, 0.09), count=5000, length=0.30, width=0.0060,
             colour=(0.31, 0.150, 0.032), bend=2.1, spread=0.50, lean=(0.45, 1, 0.12)),
        dict(tufts=1300, near=4, far=17, size=(0.03, 0.11), count=12000, length=0.095, width=0.0070,
             colour=(0.090, 0.043, 0.016), bend=1.1, spread=0.65, lean=(-0.2, 1, 0.1)),
        dict(tufts=170, near=5, far=18, size=(0.02, 0.05), count=2200, length=0.40, width=0.0055,
             colour=(0.14, 0.068, 0.024), bend=0.8, spread=0.24, lean=(-0.1, 1, -0.05)),
        dict(tufts=1400, near=15, far=42, size=(0.04, 0.14), count=13000, length=0.24, width=0.017,
             colour=(0.19, 0.088, 0.024), bend=0.8, spread=0.45, lean=(0.1, 1, 0.0)),
        dict(tufts=900, near=15, far=45, size=(0.08, 0.2), count=7000, length=0.12, width=0.022,
             colour=(0.080, 0.038, 0.016), bend=1.2, spread=0.65, lean=(-0.15, 1, 0.1)),
    ])

if __name__ == "__main__":
    os.makedirs(outdir, exist_ok=True)
    for key in (sys.argv[1:] or sorted(CONCEPTS)):
        build(key, CONCEPTS[key])
