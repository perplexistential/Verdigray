#!/usr/bin/env python3
"""Red fox fur, close up (wiki: Hair and fur). No animal: the coat grows on a gently curved surface that is never seen.
One unit is 10 cm; the frame is about 15 cm wide. Two coats grow together: dense crimped underfur, and longer, thicker
guard hairs over it. Every strand has its own length, width, lean and pigment, drawn at random around its lock's.
    python3 make_fox_fur.py [STYLE] [xres] [n]
    ../../mray --no-denoise --sampling fixed --lamp-learn off --lamp-images off --lamp-paths-each 1 < fox_fur_STYLE.ray \\
        | magick - -flip -rotate 90 out.png
STYLE   locks (pointed locks that lie like shingles) or smooth (a summer coat: short, sleek, one even flow)
The camera lies on its side, so the picture is turned back afterwards; xres is the finished picture's HEIGHT. Light goes
on for very many bounces in the pale hairs along the right edge, and a graphics card waits for its longest path: on its
side the picture has rows of their own for that edge and took half the time.

Colour comes from the two natural pigments alone. A point's concentrations of eumelanin and pheomelanin give its
absorption (src/hair_bsdf.h), and that is written as the hair_color which gives exactly the same absorption.
Lengths, widths and colours were set by eye beside photographs of red fox fur, not measured.
Light: a warm lamp low behind the coat, and a soft computed sky. Needs numpy and about 1 GB of memory while it writes."""
import math, os, sys
import numpy as np

STYLE = sys.argv[1] if len(sys.argv) > 1 else "locks"
XRES = int(sys.argv[2]) if len(sys.argv) > 2 else 1280
N = int(sys.argv[3]) if len(sys.argv) > 3 else 32
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ---- the coats. Lengths and widths in units of 10 cm, angles in radians, spreads as standard deviations.
#  guard / under: strands before the cut to the view; margin: how far outside the frame hair still grows
#  focus: how far in front of the middle of the surface the lens is sharp; flow: how much the lie wanders over the frame
#  cell: a lock's width; length, length_lock, length_hair: of a strand, its spread from lock to lock and from hair to hair
#  rise, lie: the angle to the skin at the root and at the tip; lie_wave, lie_lock, lie_hair, rise_hair: their spread
#  turn_*: sideways off the lie; bend_*: sideways curve
#  gather: how strongly the hairs of a lock are drawn together (least, most), over which part of their length (span)
#  point: how much earlier the outer hairs of a lock end; wild: share of hairs that go their own way
#  crimp: waver; width: a strand's; blotch, dark_locks: colour from lock to lock
STYLES = {
    "locks": dict(
        guard=640000, under=1500000, margin=0.36, focus=0.08, flow=1.0,
        g=dict(cell=0.070, length=0.40, length_lock=0.12, length_hair=0.07, rise=1.0, rise_hair=0.08,
               lie=0.15, lie_wave=0.03, lie_lock=0.045, lie_hair=0.03, turn_lock=0.07, turn_hair=0.05,
               bend_lock=0.18, bend_hair=0.12, gather=(0.62, 0.90), span=(0.42, 0.95), point=0.42, wild=0.02,
               crimp=0.0035, width=0.0015, blotch=0.22, dark_locks=0.16),
        u=dict(cell=0.035, length=0.18, length_lock=0.12, length_hair=0.16, rise=1.15, rise_hair=0.2,
               lie=0.26, lie_lock=0.06, lie_hair=0.16, turn_lock=0.18, turn_hair=0.25,
               bend_lock=0.35, bend_hair=0.4, gather=(0.15, 0.5), span=(0.2, 1.0),
               crimp=0.0065, width=0.0009, blotch=0.22)),
    "smooth": dict(
        guard=1100000, under=1500000, margin=0.28, focus=0.03, flow=0.45,
        g=dict(cell=0.050, length=0.24, length_lock=0.03, length_hair=0.09, rise=0.55, rise_hair=0.05,
               lie=0.05, lie_wave=0.008, lie_lock=0.008, lie_hair=0.015, turn_lock=0.015, turn_hair=0.030,
               bend_lock=0.03, bend_hair=0.05, gather=(0.0, 0.12), span=(0.6, 1.0), point=0.05, wild=0.004,
               crimp=0.0012, width=0.0013, blotch=0.05, dark_locks=0.0),
        u=dict(cell=0.035, length=0.10, length_lock=0.05, length_hair=0.14, rise=0.8, rise_hair=0.15,
               lie=0.12, lie_lock=0.03, lie_hair=0.08, turn_lock=0.08, turn_hair=0.15,
               bend_lock=0.15, bend_hair=0.2, gather=(0.0, 0.25), span=(0.2, 1.0),
               crimp=0.0040, width=0.0009, blotch=0.08)),
}
ST = STYLES[STYLE]
rng = np.random.default_rng(222)

# ---- the camera, as the finished picture shows it: 50 degrees above the coat
ASPECT, FOCAL, PITCH, DIST = 1.5, 3.0, 50.0, 4.5
coi = np.array([0, 0.14, 0.0])
p = math.radians(PITCH)
eye = coi + DIST * np.array([0, math.sin(p), math.cos(p)])
fwd = (coi - eye) / DIST
right = np.array([1.0, 0, 0])
up = np.cross(right, fwd)


# ---- the surface and the lie of the coat
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def waves(seed, f, n=7):
    """a soft random pattern over (x, z): n sine waves of about the frequency f"""
    r = np.random.default_rng(seed)
    a, k, ph = r.uniform(0, 2 * np.pi, n), f * r.uniform(0.6, 1.5, n), r.uniform(0, 7, n)
    return lambda x, z: sum(np.sin(k[i] * (x * np.cos(a[i]) + z * np.sin(a[i])) + ph[i]) for i in range(n)) / math.sqrt(n / 2)


n_dir, n_dir2, n_elev, n_len, n_col, n_edge = (waves(s, f) for s, f in ((1, 2.2), (2, 9), (3, 6), (4, 5), (5, 4), (6, 5)))


def height(x, z):
    return -0.055 * (x * x + z * z)


def normal(x, z):
    n = np.stack([0.11 * x, np.ones_like(x), 0.11 * z], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def lie(x, z):
    """the lie of the coat: an angle in (x, z); one sweep over the whole frame, small changes in it"""
    return (math.radians(58) + 0.34 * np.sin(1.25 * x - 0.8 * z + 0.2)
            + ST["flow"] * 0.09 * n_dir(x, z) + ST["flow"] * 0.03 * n_dir2(x, z))


def grow(x, z, L, turn, bend, e0, e1, steps):
    """points (n, steps, 3) of strands that rise at the angle e0 and lay themselves down to e1 along the lie, bending sideways"""
    P = np.zeros((len(x), steps, 3))
    P[:, 0] = np.stack([x, height(x, z), z], -1)
    ds = L / (steps - 1)
    for i in range(1, steps):
        q = P[:, i - 1]
        u = (i - 0.5) / (steps - 1)
        a = lie(q[:, 0], q[:, 2]) + turn + bend * (u - 0.3)
        e = e0 + (e1 - e0) * u ** 0.5
        n = normal(q[:, 0], q[:, 2])
        d = np.stack([np.cos(a), np.zeros_like(a), np.sin(a)], -1)
        d -= n * (d * n).sum(-1, keepdims=True)
        P[:, i] = q + ds[:, None] * (np.cos(e)[:, None] * d + np.sin(e)[:, None] * n)
    return P


def roots(n):
    """n random places, less those too far outside the frame"""
    x, z = rng.uniform(-1.6, 1.6, n), rng.uniform(-1.75, 1.6, n)
    v = np.stack([x, height(x, z), z], -1) - eye
    dep = v @ fwd
    m = ST["margin"]
    k = (np.abs(v @ right) < 0.5 * dep / FOCAL + m) & (np.abs(v @ up) < 0.5 / ASPECT * dep / FOCAL + 0.75 * m)
    return x[k], z[k]


class Locks:
    """middles of locks, one at a random place in each cell of a grid"""
    def __init__(self, cell, seed):
        r = np.random.default_rng(seed)
        self.c, self.n, self.r = cell, int(4.4 / cell), r
        n = self.n
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        self.x = ((i + r.uniform(0, 1, (n, n))) * cell - 2.2).ravel()
        self.z = ((j + r.uniform(0, 1, (n, n))) * cell - 2.2).ravel()

    def nearest(self, x, z):
        i, j = ((x + 2.2) / self.c).astype(int), ((z + 2.2) / self.c).astype(int)
        best, who = np.full(len(x), 9.0), np.zeros(len(x), int)
        for a in range(-1, 2):
            for b in range(-1, 2):
                k = np.clip(i + a, 0, self.n - 1) * self.n + np.clip(j + b, 0, self.n - 1)
                d = np.hypot(self.x[k] - x, self.z[k] - z)
                m = d < best
                best[m] = d[m]
                who[m] = k[m]
        return who


def gather(P, A, off, c, reach, span):
    """draw strands P towards their locks' middle lines A (n, steps, 3), more towards the tip; reach: where on A the strand ends"""
    steps = P.shape[1]
    u = np.linspace(0, 1, steps)
    f = np.clip(u[None] * reach[:, None], 0, 1) * (steps - 1)
    i = np.minimum(f.astype(int), steps - 2)
    t = (f - i)[..., None]
    k = np.arange(len(P))[:, None]
    a = A[k, i] * (1 - t) + A[k, i + 1] * t
    a = a + off[:, None] * (1 - 0.97 * u[None, :, None] ** 1.2)     # a lock narrows to a point
    w = (c[:, None] * smooth(*span, u)[None])[..., None]
    return P * (1 - w) + a * w


# ---- pigment to colour (src/hair_bsdf.h: absorption from the concentrations, then hair_color's formula the other way)
def colour(eu, ph, bn):
    s = eu[..., None] * np.array([0.419, 0.697, 1.37]) + ph[..., None] * np.array([0.187, 0.4, 1.05])
    k = 5.969 - 0.215 * bn + 2.532 * bn**2 - 10.73 * bn**3 + 5.574 * bn**4 + 0.245 * bn**5
    return np.exp(-np.sqrt(s) * k)


def mix(a, b, t):
    return np.exp(np.log(a) * (1 - t) + np.log(b) * t)


def cream(x, z, j):
    """0 russet .. 1 cream, along the right side"""
    return smooth(-0.10, 0.12, x - 0.60 + 0.20 * z + 0.03 * n_edge(x, z) + j)


def write(name, P, R, C):
    """a binary `curves` file (src/hair.h): points, half widths, colours"""
    n, k, _ = P.shape
    with open(name, "wb") as f:
        f.write(b"VCRV" + np.array([1, n, n * k, 7], "<u4").tobytes())
        f.write(np.full(n, k, "<u4").tobytes())
        f.write(np.concatenate([P, R[..., None], C], -1).astype("<f4").tobytes())
    print(name, n, "strands,", k, "points each")
    return n


def coat(count, steps, seed, guard):
    """one coat: points, half widths and colours of its strands. The order of the random numbers is part of the scene."""
    S = ST["g" if guard else "u"]
    cell = S["cell"]
    x, z = roots(count)
    n, g = len(x), rng.normal
    K = Locks(cell, seed)
    who, m, r = K.nearest(x, z), len(K.x), K.r
    dist = np.hypot(x - K.x[who], z - K.z[who]) / cell
    # of each lock, then of each hair in it
    ll = S["length"] * np.exp(r.normal(0, S["length_lock"], m))
    if guard:
        ll = ll * (1 + 0.08 * n_len(K.x, K.z))
    lturn, lbend, lel = r.normal(0, S["turn_lock"], m), r.normal(0, S["bend_lock"], m), r.normal(0, S["lie_lock"], m)
    lc = r.uniform(*S["gather"], m)
    L = ll[who] * np.exp(g(0, S["length_hair"], n))
    turn = lturn[who] + g(0, S["turn_hair"], n)
    bend = lbend[who] + g(0, S["bend_hair"], n)
    e0 = S["rise"] + g(0, S["rise_hair"], n)
    if guard:
        e1 = S["lie"] + S["lie_wave"] * n_elev(x, z) + lel[who] + g(0, S["lie_hair"], n)
        ae1 = S["lie"] + S["lie_wave"] * n_elev(K.x, K.z) + lel
        c = lc[who] * rng.uniform(0.9, 1.03, n)
        wild = rng.random(n) < S["wild"]
        c[wild] *= 0.4
        turn[wild] += g(0, 0.12, wild.sum())
        e1[wild] += rng.uniform(0, 0.25, wild.sum())
        L[wild] *= rng.uniform(0.95, 1.15, wild.sum())
        reach = (1.02 - S["point"] * np.clip(dist, 0, 1)) * np.exp(g(0, 0.06, n))     # the outer hairs of a lock end first
    else:
        e1 = S["lie"] + lel[who] + g(0, S["lie_hair"], n)
        ae1 = S["lie"] + lel
        c = lc[who] * rng.uniform(0.6, 1.0, n)
        reach = np.clip(L / ll[who], 0.3, 1.0)
    P = grow(x, z, L, turn, bend, e0, e1, steps)
    A = grow(K.x, K.z, ll, lturn, lbend, np.full(m, S["rise"]), ae1, steps)[who]
    off = P[:, 0] - A[:, 0]
    P = gather(P, A, off, np.clip(c, 0, 0.97), np.clip(reach, 0.3, 1.0), S["span"])
    del A
    u = np.linspace(0, 1, steps)[None]
    # crimp and slow waver
    turns = 0.7 if guard else 2.6
    a = 2 * np.pi * (turns * rng.uniform(0.6, 1.4, n)[:, None] * u + rng.random(n)[:, None])
    h = (S["crimp"] * rng.uniform(0.2, 1.6, n))[:, None] * smooth(0, 0.3, u)
    P[..., 0] += h * np.cos(a)
    P[..., 1] += 0.7 * h * np.sin(a)
    P[..., 2] += h * np.sin(a + 1)
    # half widths, root to tip
    if guard:
        R = 0.5 * S["width"] * np.exp(g(0, 0.2, n))[:, None] * (0.5 + 0.5 * smooth(0, 0.45, u)) * (1 - 0.86 * smooth(0.6, 1, u))
    else:
        R = 0.5 * S["width"] * np.exp(g(0, 0.15, n))[:, None] * (1 - 0.6 * smooth(0.5, 1, u))
    # pigment
    lcol, lcr = r.normal(0, S["blotch"], m)[who], r.normal(0, 0.035, m)[who]
    cr = cream(x, z, lcr + g(0, 0.035, n))[:, None]
    if guard:
        ph = (1.6 * np.exp(g(0, 0.22, n) + lcol + 0.15 * n_col(x, z)))[:, None]
        eu = 0.03 * np.exp(g(0, 0.5, n))[:, None]
        body = smooth(0.05, 0.32, u)
        PH, EU = mix(0.12, ph, body), mix(0.03, eu, body)
        kind = rng.random(n)[:, None]
        tip = smooth(0.70, 0.9, u + g(0, 0.04, n)[:, None])
        dark = (r.random(m) < S["dark_locks"])[who][:, None]
        PH = np.where(kind < 0.35, mix(PH, ph * 0.45, smooth(0.6, 0.85, u)), PH)               # lighter tips
        EU = np.where((kind > 0.88) | (dark & (kind > 0.3)), mix(EU, 0.9, tip), EU)            # dark tips, some by the lock
        PH = mix(PH, 0.006 * np.exp(g(0, 0.3, n))[:, None], cr)
        EU = mix(EU, 0.010, cr)
        bn = 0.3
    else:
        PH = mix(0.10, 1.0 * np.exp(g(0, 0.3, n) + lcol)[:, None], smooth(0.2, 0.8, u))
        EU = mix(0.015 * np.exp(g(0, 0.3, n))[:, None], 0.012, smooth(0.0, 0.6, u))
        PH, EU = mix(PH, 0.005, cr), mix(EU, 0.010, cr)
        bn = 0.4
    return P, R, colour(EU + 0 * PH, PH + 0 * EU, bn)


nu = write("fox_fur_%s_under.vcrv" % STYLE, *coat(ST["under"], 8, 11, False))
ng = write("fox_fur_%s_guard.vcrv" % STYLE, *coat(ST["guard"], 13, 12, True))

# ---- the sky: a soft cool dome, brighter overhead, nothing from below
W, H = 256, 128
el = 90 - (np.arange(H) + 0.5) / H * 180
k = smooth(-2, 70, el)[:, None]
sky = np.where(el[:, None] > 0, (1 - k) * np.array([0.20, 0.22, 0.27]) + k * np.array([0.42, 0.50, 0.66]), 0.02)
ex = np.ceil(np.log2(sky.max(1)))
b = np.concatenate([np.floor(sky / (2.0 ** ex)[:, None] * 255.99), (ex + 128)[:, None]], 1).astype(np.uint8)
with open("fox_fur_sky.hdr", "wb") as f:
    f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (H, W))
    for j in range(H):              # each row has one colour: for each channel, runs of 127, 127 and 2
        f.write(bytes([2, 2, W >> 8, W & 255]))
        for c in range(4):
            f.write(bytes([255, b[j, c], 255, b[j, c], 128 + W - 254, b[j, c]]))

# ---- the surface the coat grows on, and the lamp: low, warm, behind the coat on the left; 5 degrees in radius
g = np.linspace(-2.6, 2.6, 27)
mesh = ["v %.4f %.5f %.4f" % (xx, height(xx, zz), zz) for zz in g for xx in g]
for j in range(26):
    for i in range(26):
        a = j * 27 + i + 1
        mesh += ["f %d %d %d" % (a, a + 27, a + 1), "f %d %d %d" % (a + 1, a + 27, a + 28)]
with open("fox_fur_skin.obj", "w") as f:
    f.write("\n".join(mesh) + "\n")
az, le, ld = math.radians(-20), math.radians(21), 12.0
lamp = ld * np.array([math.sin(az) * math.cos(le), math.sin(le), -math.cos(az) * math.cos(le)])


def v(a):
    return " ".join("%.5f" % q for q in a)


def hair(coat_name, rough):
    return """    begin_hair
      curves fox_fur_%s_%s.vcrv
      begin_material
        hair_color .5 .3 .15
        hair_roughness %s
        hair_azimuthal_roughness %s
      end_material
    end_hair
""" % (STYLE, coat_name, rough, rough)


with open("fox_fur_%s.ray" % STYLE, "w") as f:
    f.write("""# Red fox fur, close up (%s): %d underfur strands and %d guard hairs
# Written by make_fox_fur.py (edit that, not this)
# The camera lies on its side: turn the picture back with  magick - -flip -rotate 90 out.png
begin_frame

  integrator path
  tonemap agx
  exposure 0.45
  environment fox_fur_sky.hdr
  environment_intensity 3.2
  environment_visible on

  begin_scene
    background 0 0 0
    background2 0 0 0

    begin_light
      position %s
      radius 1.05
      shadow_samples 1
      color 1.4 1.0 0.70
      power 6200
    end_light

    # the skin the coat grows on
    begin_mesh
      file fox_fur_skin.obj
      smooth 1
      begin_material
        color .30 .24 .20
        ambient .1 .1 .1
        phong 1
        specular 0
      end_material
    end_mesh
%s%s  end_scene

  begin_view
    coi %s
    eye %s
    focal %s
    vwidth 1
    aspect %.8f
    aperture 0.055
    focus_distance %s
    lens_model thin
    xres %d
    up 1 0 0
    n %d
  end_view

end_frame
""" % (STYLE, nu, ng, v(lamp), hair("under", 0.4), hair("guard", 0.3), v(coi), v(eye),
       FOCAL * ASPECT, 1 / ASPECT, DIST - ST["focus"], XRES, N))
