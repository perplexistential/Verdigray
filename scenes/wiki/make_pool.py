#!/usr/bin/env python3
"""The steps of a tiled swimming pool in the sun, going down into clear water (wiki: the spectral absorption page).
Units of one metre; the still water is y = 0, the rim's edge x = 0, the steps go down toward +x and run along z.

The lesson. Every tile here has the same white glaze, the two handrails are one steel, the three diving rings one red. Out
of the water they look it. Under it each step is a little more blue-green than the last, because water swallows red light
first; the rings lose their red. Nothing is tinted: `absorption water 1` is pure water at its true strength, one metre
to the unit: Pope and Fry 1997 (Applied Optics 36(33), 380 to 727.5 nm), the table in src/spectral.h. A real pool has a
little more in it (chlorine, dust); that is left out.

What that does to a white tile, by arithmetic: the sun 48 degrees up goes down through the water at 30 degrees from
upright (1.16 x the depth), the light comes up to the eye aslant; the water keeps exp(-a(nm) x way), summed over the
renderer's own matching functions. `once`: what is left of white light after that one trip (linear red, green, blue).
    step    depth   way, about              once                sRGB of a white tile (.80)
    rim     above   0                       1    1    1         231 231 231
    1       .075     .18                    .96  .99  1.00      227 230 231
    2       .225     .55                    .89  .97  1.00      220 228 231
    3       .375     .92                    .83  .95   .99      213 226 230
    4       .525    1.30                    .77  .93   .99      206 224 230
    5       .675    1.68                    .71  .91   .99      199 222 230
    6       .825    2.06                    .66  .90   .98      193 220 229
    7       .975    2.45                    .62  .88   .98      187 218 229
    8       1.125   2.83                    .58  .86   .98      181 216 229
    floor   1.275   3.25                    .54  .84   .97      175 214 228
    deep    1.75    4.58 (a flat view)      .43  .79   .96      159 208 227
So 0.1 to 1.1 m alone is a gentle change. It is not made stronger; two true things help. The view is low and goes on past
the steps along a floor that falls to 1.75 m, where the light has 4 m and more behind it. And a white pool is a box of
mirrors for its own light: about half of what a tile sends up is turned back by the surface and crosses the water again,
losing red each time (a rough estimate only: at the eighth step red over blue falls from .59 to about .47).

How the light lines are carried. They are the sun, bent by the waves of the water's mesh, and nothing else: no texture,
no lamp with a pattern. The sun is the sky map's own. Lamp paths start from it, go down through the water and meet the
camera's paths on the tiles (src/lamp_paths.cc).

The waves. A clean sea's slopes have a mean square of .003 + .00512 W, W the wind in m/s (Cox and Munk
1954). A garden pool has no room for a sea, so this is the nearest measured rule and not a measurement of a pool: a
breath of .6 m/s, .0061. All of it is in the mesh, none in the material's roughness, which would smear the lines: so light
a wind raises no ripples finer than the mesh. The waves are 9 to 50 cm long, most near 16, from all sides, as walls throw
them back; their heights follow from the slopes (some 2.5 mm root mean square). By the arithmetic of a lens such water
begins to draw sharp lines about half a metre down, so the first steps have soft ones: that is as it should be.

What it follows (titles, makers and licences in PHOTOS.md; looked at only):
  pool_treppe_nicht.jpg (Sciencia58, CC BY-SA 4.0)  the steps along a pool's whole side, two tiles to a tread and one to a
      riser, a dark strip at each edge, each step bluer than the last; pale stone paving, a rail standing on the rim
  pool_treppe.jpg (Sciencia58, CC BY-SA 4.0)        the rail: a tube bent down from its post, a thinner one below it, both
      silver in the air and blue under the water, the kink where they go in; the tile joints drawn wavy by the surface
  pool_ladder.jpg (Douglaseru, CC BY-SA 4.0)        how such a pool sits in its garden, wall and sky beyond
Real sizes (m), and where they are from
  tiles     .146 with joints of .004, the 15 cm grid of common pool tiles; proportions of tread and riser from the photograph
  steps     tread .30, riser .15: ordinary public-pool steps, not measured
  rail      42.4 mm and 33.7 mm tube, the two common handrail sizes; .85 above the steps' edges; flanges .10 across
  rings     .17 across, 27 mm thick; slabs .60 x .40; towel .28 x .40 folded; sandals .27; feet .24: ordinary sizes
  hedge     1.8 high, leaves 5 to 8 cm (beech or hornbeam): ordinary sizes

Light: the sky map as it was photographed, with its own sun, 48 degrees up. No other light. The exposure is worked out from
the light in it, added up here when the scene is built.
For trying out, from the environment: EXPOSURE (stops added), SUN=lamp (for a build whose lamp
paths cannot start from the map: the sun is taken out of the map and exactly that light, per colour, put back as a lamp of its
size in its place; the scene's own header then gives the numbers), GLAZE=on (a clear skin over the tiles, a way round the missing
absorption, for comparing only)."""
from common import *

rng = random.Random(97)
body = ""
count = 0


def emit(name, m, material_, smooth_=True):
    global body, count
    if m.tris:
        count += len(m.tris)
        body += mesh(m.write(name), material_, smooth_)


EYE, COI, WIDE_ = (-1.20, 1.30, .90), (1.30, .15, -.40), 3.6      # near and low, straight down the steps: their change of colour is the picture
WATER_N, GLAZE_N = 1.333, 1.5
SKIN = os.environ.get("GLAZE", "off") == "on"
AS_LAMP = os.environ.get("SUN", "map") == "lamp"
G = .002                                        # the skin's depth
CLEAR = .0012                                   # it ends this far below the water's surface

# ---- the pool: eight treads and the floor
STEP, RISE, STEPS = .30, .15, 8
X1, Z0, Z1 = 7.05, -6.45, 3.60                  # its far side and its two ends (whole tiles)
DECK = .075                                     # the rim and paving above the water
FLOOR0, FLOOR1 = 2.40, -1.75                    # where the floor begins; how deep it is at X1


def level(k):
    """the height of tread k; 0 is the rim, 9 the start of the floor"""
    return DECK - RISE * k


FALL = (level(9) - FLOOR1) / (X1 - FLOOR0)
FLAT = math.hypot(1.0, FALL)


def bottom(x):
    """the pool's bottom under a point"""
    if x >= FLOOR0:
        return level(9) - FALL * (x - FLOOR0)
    return level(1 + max(0, int(x / STEP)))


# ---- the water's surface
WIND = .6
SLOPES = .003 + .00512 * WIND
waves = []
wild = random.Random(1954)
_share = []
for _ in range(44):
    long_ = min(.50, max(.09, math.exp(wild.gauss(math.log(.16), .45))))
    k_, way = 2 * math.pi / long_, wild.uniform(0, 2 * math.pi)
    waves.append((k_ * math.cos(way), k_ * math.sin(way), wild.uniform(0, 2 * math.pi)))
    _share.append(wild.uniform(.5, 1.5))
# height of each: a sine of height a and wave number k has a mean square slope of (a k)^2 / 2
HIGH = [math.sqrt(2 * SLOPES * s / sum(_share)) / math.hypot(w[0], w[1]) for s, w in zip(_share, waves)]


def water(x, z):
    return sum(a * math.sin(kx * x + kz * z + ph) for a, (kx, kz, ph) in zip(HIGH, waves))


def nodes(lo, a, b, hi, h, most, grow=1.04):
    """places along a line: h apart from a to b, wider and wider outside, never more than `most`"""
    n = max(1, round((b - a) / h))
    mid = [a + (b - a) * i / n for i in range(n + 1)]

    def out(start, end):
        s, at, side, line = h, start, 1 if end > start else -1, []
        while abs(end - at) > 1e-9:
            s = min(most, s * grow)
            at = end if abs(end - at) < 1.5 * s else at + side * s
            line.append(at)
        return line
    return out(a, lo)[::-1] + mid + out(b, hi)


def surface():
    """the water's top, a sheet that runs a hair into the walls; its front looks up"""
    xs = nodes(-.012, -.012, 3.2, X1 + .012, .012, .022)
    zs = nodes(Z0 - .012, -2.6, 1.2, Z1 + .012, .012, .022)
    column = [[f(kx * x + ph) for f in (math.sin, math.cos) for kx, _, ph in waves] for x in xs]
    verts = []
    for z in zs:
        row = [a * math.cos(kz * z) for a, (_, kz, _) in zip(HIGH, waves)]
        row += [a * math.sin(kz * z) for a, (_, kz, _) in zip(HIGH, waves)]
        verts += [(x, sum(p * q for p, q in zip(row, c)), z) for x, c in zip(xs, column)]
    n, tris = len(xs), []
    for j in range(len(zs) - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i
            tris += [(a, c, b), (a, d, c)]
    return Mesh().add(verts, tris)


# ---- tiles and slabs: flat plates with softened edges, each lying a little differently
def outline(u0, u1, v0, v1, r=0.0, k=2, step=0.0):
    """a rectangle, anticlockwise, its corners rounded; step: more points along the sides"""
    if r <= 0:
        pts = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    else:
        pts = []
        for cu, cv, start in ((u1 - r, v0 + r, -90), (u1 - r, v1 - r, 0), (u0 + r, v1 - r, 90), (u0 + r, v0 + r, 180)):
            for i in range(k + 1):
                a = math.radians(start + 90 * i / k)
                pts.append((cu + r * math.cos(a), cv + r * math.sin(a)))
    if not step:
        return pts
    out = []
    for p, q in zip(pts, pts[1:] + pts[:1]):
        n = max(1, int(math.dist(p, q) / step))
        out += [(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n) for i in range(n)]
    return out


def inset(pts, d):
    out = []
    for i, b in enumerate(pts):
        a, c = pts[i - 1], pts[(i + 1) % len(pts)]
        l1, l2 = math.dist(a, b) or 1.0, math.dist(b, c) or 1.0
        n1, n2 = (-(b[1] - a[1]) / l1, (b[0] - a[0]) / l1), (-(c[1] - b[1]) / l2, (c[0] - b[0]) / l2)
        s = d / max(.3, 1 + n1[0] * n2[0] + n1[1] * n2[1])
        out.append((b[0] + (n1[0] + n2[0]) * s, b[1] + (n1[1] + n2[1]) * s))
    return out


def cut(pts, at, way, gap):
    """the part of a convex outline on the side of the line through `at` that `way` points to, less gap"""
    side = lambda p: (p[0] - at[0]) * way[0] + (p[1] - at[1]) * way[1] - gap
    out = []
    for p, q in zip(pts, pts[1:] + pts[:1]):
        a, b = side(p), side(q)
        if a >= 0:
            out.append(p)
        if a * b < 0:
            t = a / (a - b)
            out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    return out


def plate(m, frame, pts, top, low, bevel, tilt=(0.0, 0.0), chips=None, broken=None):
    """pts: the outline on the plane `frame` (origin, u, v); top, low: heights over it. broken: (place on the outline,
    how far round, chips mesh): there the edge has come off and shows the clay"""
    o, u, v_ = frame
    n = cross(u, v_)
    cu, cv = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)

    def at(p, h):
        return add(add(o, mul(u, p[0])), add(mul(v_, p[1]), mul(n, h)))

    def over(p):
        return top + tilt[0] * (p[0] - cu) + tilt[1] * (p[1] - cv)
    inner = inset(pts, bevel)
    drop, off = [0.0] * len(pts), [False] * len(pts)
    if broken:
        place, far = broken
        for i, p in enumerate(pts):
            d = math.dist(p, place) / far
            if d < 1:
                q = (1 - d * d) * rng.uniform(.75, 1.1)
                long_ = math.dist(inner[i], (cu, cv)) or 1.0
                inner[i] = (inner[i][0] + (cu - inner[i][0]) / long_ * q * far * .55,
                            inner[i][1] + (cv - inner[i][1]) / long_ * q * far * .55)
                drop[i], off[i] = .0010 * q, True
    k = len(pts)
    rings = [at(p, low) for p in pts] + [at(p, max(low, over(p) - bevel - e)) for p, e in zip(pts, drop)] + \
            [at(p, over(p)) for p in inner]
    whole, gone = [], []
    for i in range(k):
        j = (i + 1) % k
        whole += [(i, j, k + j), (i, k + j, k + i)]
        (gone if off[i] or off[j] else whole).extend([(k + i, k + j, 2 * k + j), (k + i, 2 * k + j, 2 * k + i)])
    m.add(rings, whole)
    if gone:
        chips.add(rings, gone)
    m.add(rings[2 * k:] + [at((cu, cv), top)], [(k, i, (i + 1) % k) for i in range(k)])     # its own flat face


SHADES = [((.930, .930, .920), 30), ((.915, .920, .915), 30), ((.940, .934, .918), 22), ((.905, .905, .888), 16)]
PICK = [i for i, (_, w) in enumerate(SHADES) for _ in range(w)]
white = {(c, i): Mesh() for c in ("wet", "line", "dry") for i in range(len(SHADES))}
grey = {c: Mesh() for c in ("wet", "dry")}      # the strips at the edges
clay = {c: Mesh() for c in ("wet", "dry")}
grout = {c: Mesh() for c in ("wet", "dry")}
TILE, JOINT, SUNK = .150, .004, .0015           # the grid, the joint, how deep the grout lies


def tile(kind, frame, u0, u1, v0, v1, strip=False):
    """one tile on its place in the grid; kind: under water, across the waterline, or dry"""
    a, b = JOINT / 2 + rng.gauss(0, .0003), JOINT / 2 + rng.gauss(0, .0003)
    u0, u1, v0, v1 = u0 + a, u1 - JOINT + a, v0 + b, v1 - JOINT + b
    o, u, v_ = frame
    middle = add(add(o, mul(u, (u0 + u1) / 2)), mul(v_, (v0 + v1) / 2))
    far = math.dist(middle, EYE)
    top, tilt = max(-.0005, min(.0005, rng.gauss(0, .00022))), (rng.gauss(0, .0016), rng.gauss(0, .0016))
    dull = "dry" if kind == "dry" else "wet"
    m = grey[dull] if strip else white[(kind, PICK[rng.randrange(len(PICK))])]
    luck = rng.random()
    if far > 5.5:
        plate(m, frame, outline(u0, u1, v0, v1), top, -SUNK - .0006, .0011, tilt)
    elif not strip and luck < .011:                                     # cracked across, both halves still in place
        where_ = ((u0 + u1) / 2 + rng.uniform(-.03, .03), (v0 + v1) / 2 + rng.uniform(-.03, .03))
        w = rng.uniform(0, 2 * math.pi)
        for side in (1, -1):
            half = cut(outline(u0, u1, v0, v1, .0015), where_, (side * math.cos(w), side * math.sin(w)), .00035)
            if len(half) > 2:
                plate(m, frame, half, top + rng.uniform(-.0002, .0002), -SUNK - .0006, .0004, tilt)
    elif luck < .045:                                                   # chipped at a corner or along an edge
        pts = outline(u0, u1, v0, v1, .0015, 2, .004)
        place = pts[rng.randrange(len(pts))]
        plate(m, frame, pts, top, -SUNK - .0006, .0011, tilt, clay[dull], (place, rng.uniform(.006, .017)))
    else:
        plate(m, frame, outline(u0, u1, v0, v1, .0015), top, -SUNK - .0006, .0011, tilt)


def face(m, pts, look):
    """a flat four-cornered face that looks along `look`"""
    n = cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]))
    if sum(n[k] * look[k] for k in range(3)) < 0:
        pts = pts[::-1]
    m.add(list(pts), [(0, 1, 2), (0, 2, 3)])


UP, RIGHT_, TOWARD = (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
rows = round((Z1 - Z0) / TILE)
for k in range(STEPS + 1):                      # the rim (0) and the treads, each with the riser below its edge
    kind = "wet" if k else "dry"
    front = STEP * k
    frame = ((front - STEP, level(k), Z0), TOWARD, RIGHT_)
    below = ((front, level(k + 1), Z0), UP, TOWARD)
    for i in range(rows):
        a = i * TILE
        tile(kind, frame, a, a + TILE, 0, .150)
        tile(kind, frame, a, a + TILE, .150, .272)
        tile(kind, frame, a, a + TILE, .272, .300, True)
        tile("wet" if k else "line", below, 0, TILE, a, a + TILE)
    face(grout[kind], [(front - STEP - .01, level(k) - SUNK, Z0 - .01), (front - SUNK, level(k) - SUNK, Z0 - .01),
                       (front - SUNK, level(k) - SUNK, Z1 + .01), (front - STEP - .01, level(k) - SUNK, Z1 + .01)], UP)
    face(grout["wet"], [(front - SUNK, level(k) - SUNK, Z0 - .01), (front - SUNK, level(k + 1) - .01, Z0 - .01),
                        (front - SUNK, level(k + 1) - .01, Z1 + .01), (front - SUNK, level(k) - SUNK, Z1 + .01)], RIGHT_)
slope = (1 / FLAT, -FALL / FLAT, 0.0)           # the floor
frame = ((FLOOR0, level(9), Z0), TOWARD, slope)
columns = math.ceil((X1 - FLOOR0) * FLAT / TILE)
for j in range(columns):
    for i in range(rows):
        tile("wet", frame, i * TILE, (i + 1) * TILE, j * TILE, (j + 1) * TILE)
N_FLOOR = cross(TOWARD, slope)
face(grout["wet"], [add(mul(N_FLOOR, -SUNK), p) for p in
                    ((FLOOR0 - .01, level(9) + .01 * FALL, Z0 - .01), (X1 + .01, FLOOR1 - .01 * FALL, Z0 - .01),
                     (X1 + .01, FLOOR1 - .01 * FALL, Z1 + .01), (FLOOR0 - .01, level(9) + .01 * FALL, Z1 + .01))], UP)
down = math.ceil((DECK - FLOOR1) / TILE)        # the walls: the two ends and the far side
for j in range(down):
    y = DECK - (j + 1) * TILE
    kind = "line" if j == 0 else "wet"
    for i in range(round(X1 / TILE)):
        if y + TILE > bottom((i + .5) * TILE) + .001:
            tile(kind, ((0.0, y, Z0), RIGHT_, UP), i * TILE, (i + 1) * TILE, 0, TILE)
            tile(kind, ((0.0, y, Z1), UP, RIGHT_), 0, TILE, i * TILE, (i + 1) * TILE)
    for i in range(rows):
        tile(kind, ((X1, y, Z0), TOWARD, UP), i * TILE, (i + 1) * TILE, 0, TILE)
for z, look, s in ((Z0, TOWARD, -1), (Z1, (0, 0, -1), 1)):
    face(grout["wet"], [(-.01, -2.0, z + s * SUNK), (X1 + .01, -2.0, z + s * SUNK), (X1 + .01, DECK - SUNK, z + s * SUNK),
                        (-.01, DECK - SUNK, z + s * SUNK)], look)
face(grout["wet"], [(X1 + SUNK, -2.0, Z0 - .01), (X1 + SUNK, -2.0, Z1 + .01), (X1 + SUNK, DECK - SUNK, Z1 + .01),
                    (X1 + SUNK, DECK - SUNK, Z0 - .01)], (-1, 0, 0))
# the rim along the other three sides, two tiles wide
for j in range(2):
    for i in range(round((X1 + 2 * STEP) / TILE)):
        for z in (Z0 - STEP, Z1):
            tile("dry", ((-STEP, DECK, z), TOWARD, RIGHT_), j * TILE, (j + 1) * TILE, i * TILE, (i + 1) * TILE)
    for i in range(rows):
        tile("dry", ((X1, DECK, Z0), TOWARD, RIGHT_), i * TILE, (i + 1) * TILE, j * TILE, (j + 1) * TILE)
for x0, x1, z0, z1 in ((-STEP, X1 + STEP, Z0 - STEP, Z0 - SUNK), (-STEP, X1 + STEP, Z1 + SUNK, Z1 + STEP), (X1 + SUNK, X1 + STEP, Z0, Z1)):
    face(grout["dry"], [(x0, DECK - SUNK, z0), (x1, DECK - SUNK, z0), (x1, DECK - SUNK, z1), (x0, DECK - SUNK, z1)], UP)

for (kind, i), m in white.items():
    c = SHADES[i][0]
    shine = {"wet": (1, 0), "line": (300, 1), "dry": (1, 0, "plastic", "roughness 0.24")}[kind]
    emit("pool_tile_%s%d.obj" % (kind, i), m, patterned(c, mul(c, .955), 14, "noise", *shine, "tex octaves 5"))
for kind in ("wet", "dry"):
    shine = (1, 0) if kind == "wet" else (1, 0, "plastic", "roughness 0.45")
    emit("pool_strip_%s.obj" % kind, grey[kind], patterned((.43, .44, .45), (.37, .38, .39), 120, "noise", *shine, "tex octaves 3"))
    emit("pool_clay_%s.obj" % kind, clay[kind], patterned((.76, .69, .60), (.62, .54, .46), 260, "noise", 1, 0), False)
    emit("pool_grout_%s.obj" % kind, grout[kind], patterned((.72, .72, .69), (.50, .50, .47), 5, "noise", 1, 0, "tex octaves 6"), False)

# ---- the water: its top, and the skin over all it touches (faces look away from the water, into the tiles)
emit("pool_water.obj", surface(), mat((0, 0, 0), 300, 0, "refract_extinct 1 1 1", "refract_index %g" % WATER_N, "absorption water 1"))
skin = Mesh()


def wavy_wall(at, stations, foot, look):
    """the skin on a wall, from its foot up to just under the waves. at(s, y): a point of it"""
    for a, b in zip(stations, stations[1:]):
        ends = []
        for s in (a, b):
            p = at(s, 0.0)
            ends.append((at(s, foot(s, (a + b) / 2)), at(s, water(p[0], p[2]) - CLEAR)))
        face(skin, [ends[0][0], ends[1][0], ends[1][1], ends[0][1]], look)


def skin_bottom(s, middle):
    if middle > FLOOR0 + G:
        return level(9) - FALL * (s - FLOOR0) + G * FLAT
    return level(1 + max(0, int((middle - G) / STEP))) + G


za, zb, xb = Z0 + G, Z1 - G, X1 - G
along = [za + (zb - za) * i / 420 for i in range(421)]
for k in range(1, STEPS + 1):
    x0, x1 = STEP * (k - 1) + G, STEP * k + G
    face(skin, [(x0, level(k) + G, za), (x1, level(k) + G, za), (x1, level(k) + G, zb), (x0, level(k) + G, zb)], (0, -1, 0))
    low_ = level(k + 1) + (G if k < STEPS else skin_bottom(x1, X1) - level(9))
    face(skin, [(x1, level(k) + G, za), (x1, low_, za), (x1, low_, zb), (x1, level(k) + G, zb)], (-1, 0, 0))
face(skin, [(FLOOR0 + G, skin_bottom(FLOOR0 + G, X1), za), (xb, skin_bottom(xb, X1), za), (xb, skin_bottom(xb, X1), zb),
            (FLOOR0 + G, skin_bottom(FLOOR0 + G, X1), zb)], (0, -1, 0))
wavy_wall(lambda s, y: (G, y, s), along, lambda s, middle: level(1) + G, (-1, 0, 0))
wavy_wall(lambda s, y: (xb, y, s), along, lambda s, middle: skin_bottom(xb, X1), (1, 0, 0))
across = [G] + [STEP * k + G + STEP * i / 12 for k in range(STEPS) for i in range(1, 13)]
across += [across[-1] + (xb - across[-1]) * i / 190 for i in range(1, 191)]
wavy_wall(lambda s, y: (s, y, za), across, skin_bottom, (0, 0, -1))
wavy_wall(lambda s, y: (s, y, zb), across, skin_bottom, (0, 0, 1))


# ---- the handrails
def bent(corners, r, step=.012):
    """a line in the x-y plane, its corners rounded to radius r, as points about `step` apart"""
    raw = [corners[0]]
    for a, b, c in zip(corners, corners[1:], corners[2:]):
        u, w = unit((a[0] - b[0], a[1] - b[1], 0)), unit((c[0] - b[0], c[1] - b[1], 0))
        half = math.acos(max(-1.0, min(1.0, u[0] * w[0] + u[1] * w[1]))) / 2
        run, mid = r / math.tan(half), unit((u[0] + w[0], u[1] + w[1], 0))
        centre = (b[0] + mid[0] * r / math.sin(half), b[1] + mid[1] * r / math.sin(half))
        p, q = (b[0] + u[0] * run, b[1] + u[1] * run), (b[0] + w[0] * run, b[1] + w[1] * run)
        a0 = math.atan2(p[1] - centre[1], p[0] - centre[0])
        turn = (math.atan2(q[1] - centre[1], q[0] - centre[0]) - a0 + math.pi) % (2 * math.pi) - math.pi
        raw += [(centre[0] + r * math.cos(a0 + turn * i / 16), centre[1] + r * math.sin(a0 + turn * i / 16)) for i in range(17)]
    raw.append(corners[-1])
    out = [raw[0]]
    for p, q in zip(raw, raw[1:]):
        n = max(1, round(math.dist(p, q) / step))
        out += [(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n) for i in range(1, n + 1)]
    return out


def tube_at(path, z, r, sides=32, under=False):
    """a round tube along a line in the plane at z. under: only what is below the waves, its faces turned inwards"""
    rings = []
    for i, p in enumerate(path):
        a, b = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
        d = unit((b[0] - a[0], b[1] - a[1], 0))
        side = (d[1], -d[0])                    # d x z
        rings.append([(p[0] + r * math.sin(t) * side[0], p[1] + r * math.sin(t) * side[1], z + r * math.cos(t))
                      for t in (2 * math.pi * j / sides for j in range(sides))])
    if under:
        for j in range(sides):                  # each line along the tube starts where it meets the water
            depth = [ring_[j][1] - water(ring_[j][0], ring_[j][2]) + CLEAR for ring_ in rings]
            first = next(i for i, e in enumerate(depth) if e <= 0)
            if first:
                t = depth[first - 1] / (depth[first - 1] - depth[first])
                start = mix(rings[first - 1][j], rings[first][j], t)
                for i in range(first):
                    rings[i][j] = start
    tris = []
    for i in range(len(rings) - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            c, d = b + sides, a + sides
            tris += [(a, c, b), (a, d, c)] if under else [(a, b, c), (a, c, d)]
    return [p for ring_ in rings for p in ring_], tris


POST, END, THICK, THIN = -.17, 2.02, .0212, .01685
FOOT = level(7)                                 # the lower post stands on the seventh step
steel = Mesh()
for z in (-.35, -3.90):
    upper = bent([(POST, DECK + .002), (POST, .985), (END, -.110), (END, FOOT + .003)], .12)
    lower = bent([(POST, .500), (END, -.595)], .12)
    steel.add(*tube_at(upper, z, THICK))
    steel.add(*tube_at(lower, z, THIN))
    verts, tris, _ = revolve([(0, .0006), (.050, .0006), (.050, .0006), (.0503, .005), (.047, .008), (.022, .0086), (0, .0086)], 64)
    steel.add(verts, tris, move=(POST, DECK, z))
    verts, tris, _ = revolve([(0, .0006), (.045, .0006), (.045, .0006), (.0453, .004), (.042, .0066), (.022, .007), (0, .007)], 64)
    steel.add(verts, tris, move=(END, FOOT, z))
    # the skin over what is under water (the parts under the other parts' skins do no harm: they are inside the steel)
    skin.add(*tube_at(upper, z, THICK + G, under=True))
    skin.add(*tube_at(lower, z, THIN + G, under=True))
    verts, tris, _ = revolve([(.045 + G, .001), (.0453 + G, .004 + G), (.042 + G, .0066 + G), (.022, .007 + G)], 64)
    skin.add(verts, [(a, c, b) for a, b, c in tris], move=(END, FOOT, z))
# polished stainless steel, 18/8: reflects about .58 .55 .51 of red, green and blue
emit("pool_steel.obj", steel, mat((0, 0, 0), 60, 0, "metal .785 .768 .742", "roughness 0.13"))


# ---- three diving rings: on the rim, on the sixth step, on the floor
def torus(big, small, inwards=False, nu=96, nv=28):
    verts, tris = [], []
    for i in range(nu):
        a = 2 * math.pi * i / nu
        for j in range(nv):
            b = 2 * math.pi * j / nv
            q = big + small * math.cos(b)
            verts.append((q * math.cos(a), small * math.sin(b), q * math.sin(a)))
    for i in range(nu):
        for j in range(nv):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv
            tris += [(a, b, c), (a, c, d)] if inwards else [(a, c, b), (a, d, c)]
    return verts, tris


RED = (.79, .085, .055)
OUT, RUBBER = .0715, .0135
dry_ring, wet_ring = Mesh(), Mesh()
dry_ring.add(*torus(OUT, RUBBER), move=(-.150, DECK + RUBBER + .001, -1.02))
LIFT = 2 * G + .0005                            # under water a ring stands that far off, room for both skins
for x, z, lean in ((1.65, -1.25, 0.0), (4.10, -2.30, -math.degrees(math.atan(FALL)))):
    at = (x, bottom(x) + (RUBBER + LIFT) * (1.0 if x < FLOOR0 else FLAT), z)
    wet_ring.add(*torus(OUT, RUBBER), turn=(0, 0, lean), move=at)
    skin.add(*torus(OUT, RUBBER + G, True), turn=(0, 0, lean), move=at)
emit("pool_ring_dry.obj", dry_ring, mat(RED, 1, 0, "plastic", "roughness 0.36"))
emit("pool_ring_wet.obj", wet_ring, mat(RED, 1, 0))
if SKIN:
    emit("pool_skin.obj", skin, mat((0, 0, 0), 300, 0, "refract_extinct 1 1 1", "refract_index %.5f" % (WATER_N / GLAZE_N),
                                    "absorption water 1"))

# ---- the paving: sandstone slabs, one row shifted against the next
SLAB_X, SLAB_Z, SPLIT = .40, .60, .006
EDGE = -STEP                                    # the first row begins at the tiles
STONE = [((.735, .665, .555), (.640, .565, .455)), ((.700, .625, .510), (.610, .530, .420)),
         ((.755, .695, .595), (.665, .595, .490)), ((.680, .615, .515), (.585, .515, .420))]
slabs = [Mesh() for _ in STONE]
bed = Mesh()


def pave(x0, x1, z0, z1):
    for i in range(math.ceil((x1 - x0) / SLAB_X)):
        b = x1 - i * SLAB_X
        a = max(x0, b - SLAB_X)
        z = z0 - (i % 2) * SLAB_Z / 2
        while z < z1 - .02:
            lo, hi = max(z0, z), min(z1, z + SLAB_Z)
            if hi - lo > .03 and b - a > .03:
                near_ = math.dist(((a + b) / 2, DECK, (lo + hi) / 2), EYE) < 6
                e = SPLIT / 2
                pts = outline(lo + e, hi - e, a + e, b - e, .004 if near_ else 0, 3)
                plate(slabs[rng.randrange(4)], ((0.0, DECK, 0.0), TOWARD, RIGHT_), pts, rng.uniform(-.0005, .0005), -.009, .0035,
                      (rng.gauss(0, .0006), rng.gauss(0, .0006)))
            z += SLAB_Z
    face(bed, [(x0, DECK - .007, z0), (x1, DECK - .007, z0), (x1, DECK - .007, z1), (x0, DECK - .007, z1)], UP)


PZ0 = -9.15
pave(-4.30, EDGE, PZ0, 3.90)
pave(EDGE, 10.05, PZ0, Z0 - STEP)
pave(X1 + STEP, 10.05, Z0 - STEP, 3.90)


def in_joint(x, z, room=.0045):
    """is that point of the paving beside the steps in a joint?"""
    i = math.floor((EDGE - x) / SLAB_X)
    a = (EDGE - x) - i * SLAB_X
    b = (z - PZ0 + (i % 2) * SLAB_Z / 2) % SLAB_Z
    return min(a, SLAB_X - a) < room or min(b, SLAB_Z - b) < room


for k, (m, (c, d)) in enumerate(zip(slabs, STONE)):
    emit("pool_slab%d.obj" % k, m, patterned(c, d, 9, "noise", 1, 0, "tex octaves 7"))
emit("pool_bed.obj", bed, patterned((.46, .41, .34), (.33, .29, .235), 60, "noise", 1, 0), False)

# ---- wet footprints from the steps to the towel, each a little drier; and some drops
TOES = [((.222, .027), (.018, .0130)), ((.227, .006), (.0098, .0088)), ((.221, -.010), (.0090, .0082)),
        ((.211, -.0235), (.0082, .0076)), ((.198, -.0345), (.0078, .0070))]
SOLE = [((.036, 0.0), (.036, .0290)), ((.100, -.0165), (.075, .0165)), ((.168, .0035), (.040, .0430)), ((.155, -.018), (.05, .026))]
wet = Mesh()
CELL = .002


def footprint(x, z, heading, left, gone):
    """heading: degrees, 0 toward -z, more to the left; gone: 0 just made .. 1 nearly dry"""
    a = math.radians(heading)
    ahead, aside = (-math.sin(a), -math.cos(a)), (-math.cos(a), math.sin(a))        # forwards, to the left
    mirror = -1 if left else 1                  # a right foot's big toe is on its left
    seed = rng.randrange(1000)
    index, verts, tris = {}, [], []

    def place(i, j):
        u, w = i * CELL - .01, j * CELL - .06
        return x + ahead[0] * u + aside[0] * w, z + ahead[1] * u + aside[1] * w

    def corner(i, j):
        if (i, j) not in index:
            index[(i, j)] = len(verts)
            p = place(i, j)
            verts.append((p[0], DECK + .0015, p[1]))
        return index[(i, j)]
    for i in range(132):
        for j in range(60):
            u, w = (i + .5) * CELL - .01, ((j + .5) * CELL - .06) * mirror
            near_ = min(math.hypot((u - c[0]) / r[0], (w - c[1]) / r[1]) for c, r in SOLE + TOES)
            if near_ > 1.1:
                continue
            patchy = fbm(u * 70 + 3, w * 70 + 9, 4, seed)
            if near_ + (patchy - .5) * (.35 + .9 * gone) > 1.0 - .22 * gone or patchy < .60 * gone:
                continue
            if in_joint(*place(i + .5, j + .5)):
                continue
            p = [corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)]
            tris += [(p[0], p[1], p[2]), (p[0], p[2], p[3])]
    if tris:
        q = [verts[n] for n in tris[0]]
        if cross(sub(q[1], q[0]), sub(q[2], q[0]))[1] < 0:
            tris = [(t[0], t[2], t[1]) for t in tris]
        wet.add(verts, tris)


for where_ in ((-.44, .10, 12, False, 0.0), (-.63, -.34, 8, True, .12), (-.45, -.80, 2, False, .30), (-.64, -1.18, -6, True, .52)):
    footprint(*where_)
for _ in range(70):
    x, z = -.33 - abs(rng.gauss(0, .20)), .15 - abs(rng.gauss(0, .75)) + rng.uniform(-.1, .25)
    r = math.exp(rng.gauss(math.log(.0055), .45))
    if in_joint(x, z, r + .005) or x < -1.2:
        continue
    n, turn = 18, rng.uniform(0, 6.28)
    spot = [(x + r * (1 + .16 * math.sin(2 * a + turn) + .07 * math.sin(3 * a)) * math.cos(a), DECK + .0014,
             z - r * (1 + .16 * math.sin(2 * a + turn) + .07 * math.sin(3 * a)) * math.sin(a)) for a in (2 * math.pi * i / n for i in range(n))]
    wet.add([(x, DECK + .0014, z)] + spot, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)])
emit("pool_wet.obj", wet, patterned((.455, .385, .285), (.375, .305, .215), 9, "noise", 1, 0, "plastic", "plastic_ior 1.33",
                                    "roughness 0.24", "tex octaves 7"), False)

# ---- a folded towel, one long cloth laid back and forth
TX, TZ, LAYERS, DEEP, WIDE, HALF = -.56, -1.72, 6, .28, .40, .0047
SPACE = .0113
line_ = []
for k in range(LAYERS):
    xs = [-DEEP / 2 + DEEP * i / 52 for i in range(53)]
    line_ += [(x if k % 2 == 0 else -x, .0062 + SPACE * k) for x in xs]
    if k < LAYERS - 1:
        s = 1 if k % 2 == 0 else -1
        line_ += [(s * (DEEP / 2 + SPACE / 2 * math.sin(a)), .0062 + SPACE * (k + .5) - SPACE / 2 * math.cos(a))
                  for a in (math.pi * i / 7 for i in range(1, 7))]
loop = []
for turn in (1, -1):
    run = list(range(len(line_)))[::turn]
    for i in run:
        a, b = line_[max(i - 1, 0)], line_[min(i + 1, len(line_) - 1)]
        d = math.dist(a, b) or 1.0
        loop.append((line_[i], (-(b[1] - a[1]) / d * turn, (b[0] - a[0]) / d * turn), i))
stations = [(0, 0.0), (.0015, .6), (.004, .9)] + [(.008 + (WIDE - .016) * i / 76, 1.0) for i in range(77)]
stations += [(WIDE - .004, .9), (WIDE - .0015, .6), (WIDE, 0.0)]
verts, uvs, tris = [], [], []
for w, full in stations:
    for (p, out_, i) in loop:
        high = p[1] / (SPACE * LAYERS)
        pile = .0009 * (rng.random() - .5)
        h = HALF * full + pile
        x = p[0] + out_[0] * h + .010 * high * (fbm(w * 7 + 3, high * 9, 2, 61) - .5)
        y = p[1] + out_[1] * h + .007 * high * (fbm(w * 6 + 5, p[0] * 7 + 5, 2, 62) - .5)
        z = w - WIDE / 2 + .008 * (value_noise(high * 14, 3, 63) - .5)
        verts.append((x, max(.0004, y), z))
        uvs.append((i / len(line_), w / WIDE))
n = len(loop)
for j in range(len(stations) - 1):
    for i in range(n):
        a, b = j * n + i, j * n + (i + 1) % n
        tris += [(a, b + n, b), (a, a + n, b + n)]


def cloth(u, w):
    c = (.905, .880, .815)
    for a, b, stripe in ((.13, .23, (.80, .37, .235)), (.255, .270, (.22, .30, .42)), (.745, .760, (.22, .30, .42)), (.785, .885, (.80, .37, .235))):
        if a < w < b:
            c = stripe
    return mul(c, .93 + .12 * value_noise(u * 420, w * 150, 71))


png("pool_towel.png", px(1280), px(640), cloth)
emit("pool_towel.obj", Mesh().add(verts, tris, uvs, turn=(0, 9, 0), move=(TX, DECK + .0008, TZ)), mat((1, 1, 1), 1, 0, 'texture_map "pool_towel.png"'))

# ---- sandals, kicked off side by side
FOOTBED = [(0, 0), (.012, -.026), (.055, -.0345), (.120, -.0310), (.180, -.0420), (.222, -.0400), (.256, -.0230), (.270, .0060),
           (.256, .0340), (.220, .0480), (.180, .0465), (.120, .0310), (.055, .0340), (.012, .0260)]
rubber, bedding, straps = Mesh(), Mesh(), Mesh()


def strap(m, path, wide, thick, place):
    """a flat band with rounded edges along a line of (ahead, aside, up)"""
    pts, sides = spline(path, 9), 14
    across_ = unit(cross((path[-1][0] - path[0][0], path[-1][1] - path[0][1], 0.0), (0, 0, 1)))
    ring_ = []
    for i, p in enumerate(pts):
        d = unit(sub(pts[min(i + 1, len(pts) - 1)], pts[max(i - 1, 0)]))
        off_ = unit(cross(across_, d))
        grow = .55 + .45 * smooth(0, .35, i / (len(pts) - 1))           # narrow at the toes
        for t in (2 * math.pi * j / sides for j in range(sides)):
            ring_.append(place(add(p, add(mul(across_, wide / 2 * grow * math.cos(t)), mul(off_, thick / 2 * math.sin(t))))))
    m.add(ring_, [t for i in range(len(pts) - 1) for j in range(sides) for t in
                  ((i * sides + j, (i + 1) * sides + (j + 1) % sides, i * sides + (j + 1) % sides),
                   (i * sides + j, (i + 1) * sides + j, (i + 1) * sides + (j + 1) % sides))])


for x, z, heading, left in ((-.71, .02, 158, False), (-.85, -.05, 171, True)):
    a = math.radians(heading)
    ahead = (-math.sin(a), 0.0, -math.cos(a))
    aside = cross(UP, ahead)                    # to the left
    o = add((x, DECK + .0012, z), mul(ahead, -.135))
    shape_ = [(u, -w) for u, w in FOOTBED][::-1] if left else FOOTBED   # as drawn, the big toe is on the left: a right foot
    ring_ = spline(shape_[-1:] + shape_ + shape_[:2], 5)[5:5 * (len(shape_) + 1)]        # closed, no corner at the heel
    plate(rubber, (o, ahead, aside), ring_, .0165, 0.0, .003)
    plate(bedding, (o, ahead, aside), inset(ring_, .0035), .0190, .0155, .0012)
    s = -1 if left else 1
    place = lambda p, o=o, ahead=ahead, aside=aside: add(o, add(mul(ahead, p[0]), add(mul(aside, p[1]), (0, p[2], 0))))
    for side, back in ((.0245, .112), (-.0245, .098)):
        strap(straps, [(.208, .013 * s, .012), (.205, .014 * s, .034), (.178, (.013 + side * .55) * s, .050),
                       (.142, side * 1.35 * s, .040), (back, side * s, .012)], .021, .0034, place)
emit("pool_rubber.obj", rubber, patterned((.20, .21, .23), (.15, .16, .18), 90, "noise", 1, 0, "plastic", "roughness 0.55"))
emit("pool_bedding.obj", bedding, patterned((.62, .52, .39), (.50, .41, .30), 120, "noise", 1, 0, "tex octaves 5"))
emit("pool_straps.obj", straps, patterned((.42, .26, .16), (.34, .20, .115), 70, "noise", 1, 0, "plastic", "roughness 0.42", "tex octaves 5"))

# ---- the hedge along two sides, and grass beyond the paving
leaves, core = [Mesh() for _ in range(3)], Mesh()
TALL, DEPTH = 1.72, .72


def hedge_shape(t):
    """once over the hedge: t 0 at the foot of its near face .. 1 at the back of its top: (out, up, normal)"""
    if t < .68:
        return 0.0, .04 + (TALL - .18) * t / .68, (1.0, 0.0)
    a = (t - .68) / .32
    if a < .45:
        b = a / .45 * math.pi / 2
        return -.14 + .14 * math.cos(b), TALL - .14 + .14 * math.sin(b), (math.cos(b), math.sin(b))
    return -.14 - (DEPTH - .2) * (a - .45) / .55, TALL, (0.0, 1.0)


def hedge(origin, along_, out_, long_, seed):
    """along_, out_: level directions; out_ points to the pool"""
    r = random.Random(seed)

    def bulge(s, t):
        return .17 * (fbm(s * 1.7 + seed, t * 4.0, 3, seed) - .5) + .10 * (fbm(s * .45, t * 1.2 + 7, 2, seed + 1) - .5)

    def at(s, t, back):
        out, up, n = hedge_shape(t)
        d = bulge(s, t) - back
        o_, y_ = out + n[0] * d, up + n[1] * d
        return add(add(origin, mul(along_, s)), add(mul(out_, o_), (0, y_, 0))), add(mul(out_, n[0]), (0, n[1], 0))
    nu, nv = int(long_ / .10), 26
    verts, tris, _ = sheet(lambda u, w: at(u * long_, w, .13)[0], nu, nv, flip=sum(cross(along_, UP)[k] * out_[k] for k in range(3)) < 0)
    core.add(verts, tris)
    for _ in range(int(long_ * 2350)):
        s, t = r.uniform(0, long_), r.random()
        sprig = t > .74 and r.random() < .10                            # young shoots stand up out of the top
        p, n = at(s, t, r.uniform(-.015, .10) if not sprig else -r.uniform(.02, .10))
        n = unit(add(n, (r.gauss(0, .55), r.gauss(.15, .5), r.gauss(0, .55))))
        stem = unit(cross(n, unit((r.gauss(0, 1), r.gauss(0, .5), r.gauss(0, 1)))))
        w = cross(n, stem)
        size, fold = r.uniform(.052, .078), r.uniform(.12, .4)
        q = lambda a, b, c: add(p, add(mul(stem, a * size), add(mul(w, b * size), mul(n, c * size))))
        half = r.uniform(.27, .33)
        m = leaves[min(2, int(3 * (.55 * r.random() + .45 * fbm(s * 2.1, t * 3 + 2, 2, seed + 9))))]
        m.add([q(-.5, 0, 0), q(-.18, half, fold * half), q(.2, half * .85, fold * half), q(.5, 0, -.06), q(.2, -half * .85, fold * half),
               q(-.18, -half, fold * half), q(0, 0, .02)],
              [(6, 0, 5), (6, 5, 4), (6, 4, 3), (6, 3, 2), (6, 2, 1), (6, 1, 0)])


GROUND = DECK - .02
hedge((-2.2, GROUND, -9.52), RIGHT_, TOWARD, 12.7, 11)
hedge((10.42, GROUND, -9.9), TOWARD, (-1.0, 0.0, 0.0), 11.5, 23)
for k, c in enumerate(((.275, .405, .130), (.345, .475, .165), (.425, .535, .215))):
    emit("pool_leaves%d.obj" % k, leaves[k], patterned(c, mul(c, .8), 9, "noise", 22, .6), False)
emit("pool_core.obj", core, patterned((.175, .255, .085), (.120, .170, .065), 16, "noise", 1, 0, "tex octaves 5"))
grass = Mesh()
for x0, x1, z0, z1 in ((-60, 60, -60, PZ0), (-60, 60, 3.9, 60), (-60, -4.3, PZ0, 3.9), (10.05, 60, PZ0, 3.9)):
    face(grass, [(x0, GROUND, z0), (x1, GROUND, z0), (x1, GROUND, z1), (x0, GROUND, z1)], UP)
emit("pool_grass.obj", grass, patterned((.30, .39, .14), (.20, .27, .10), 6, "noise", 1, 0, "tex octaves 7"), False)


# ---- the light
def sky_and_sun(name="pool_sky.hdr", reach=13.0, ring_=9.0):
    """The sky map with its sun taken out: within `reach` degrees of it nothing stays brighter than the sky `ring_` to
    `reach` away (as in make_bark.py). Gives the new map's name, the sun's direction in the map, the light taken out
    (irradiance on a surface facing it, red green blue) and what the sky left gives level ground."""
    with open(os.path.join(HERE, SKY), "rb") as f:
        head_ = b""
        while True:
            text = f.readline()
            head_ += text
            if not text.strip():
                break
        size_ = f.readline()
        data = f.read()
    h, w = int(size_.split()[1]), int(size_.split()[3])
    at, rows_, raw = 0, [], []
    for _ in range(h):                          # each line: 4 bytes, then the four channels, run-length coded
        first, planes = at, []
        at += 4
        for _ in range(4):
            plane = bytearray()
            while len(plane) < w:
                n_ = data[at]
                if n_ > 128:
                    plane += data[at + 1:at + 2] * (n_ - 128)
                    at += 2
                else:
                    plane += data[at + 1:at + 1 + n_]
                    at += n_ + 1
            planes.append(plane)
        rows_.append(planes)
        raw.append(data[first:at])

    def rgb(x, y):
        s = math.ldexp(1.0, rows_[y][3][x] - 136)
        return tuple(rows_[y][n_][x] * s for n_ in range(3))

    def bright(c):
        return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]

    def way(x, y):
        a, t = 2 * math.pi * ((x + .5) / w - .5), math.pi * (y + .5) / h
        return (math.sin(t) * math.cos(a), math.cos(t), math.sin(t) * math.sin(a))

    def patch(y):                               # the solid angle of one of that line's points
        return 2 * math.pi / w * math.pi / h * math.sin(math.pi * (y + .5) / h)
    peak = max(max(row[3]) for row in rows_)
    hot = [(bright(rgb(x, y)), x, y) for y in range(h) if max(rows_[y][3]) >= peak - 2 for x in range(w) if rows_[y][3][x] >= peak - 2]
    middle = unit(tuple(sum(q * way(x, y)[n_] for q, x, y in hot) for n_ in range(3)))
    close = []
    for y in range(h):
        if abs(math.asin(middle[1]) - math.pi * (.5 - (y + .5) / h)) < math.radians(reach):
            for x in range(w):
                d = way(x, y)
                near_ = sum(d[n_] * middle[n_] for n_ in range(3))
                if near_ > math.cos(math.radians(reach)):
                    close.append((near_, x, y))
    around = sorted(bright(rgb(x, y)) for near_, x, y in close if near_ < math.cos(math.radians(ring_)))
    most = around[int(.9 * len(around))]
    taken, changed = [0.0, 0.0, 0.0], set()
    for near_, x, y in close:
        c = rgb(x, y)
        q = bright(c)
        if q > most:
            for n_ in range(3):
                taken[n_] += c[n_] * (1 - most / q) * patch(y) * near_
            left = [v_ * most / q for v_ in c]
            m_, e = math.frexp(max(left))
            for n_ in range(3):
                rows_[y][n_][x] = min(255, int(left[n_] / max(left) * m_ * 256))
            rows_[y][3][x] = e + 128
            changed.add(y)
    sky = [0.0, 0.0, 0.0]
    for y in range(1, h // 2, 4):
        for x in range(1, w, 4):
            c = rgb(x, y)
            for n_ in range(3):
                sky[n_] += 16 * c[n_] * patch(y) * math.cos(math.pi * (y + .5) / h)
    with open(os.path.join(HERE, own(name)), "wb") as f:
        f.write(head_ + size_)
        for y in range(h):
            if y not in changed:
                f.write(raw[y])
                continue
            f.write(bytes((2, 2, w >> 8, w & 255)))
            for plane in rows_[y]:
                for k in range(0, w, 128):
                    part = bytes(plane[k:k + 128])
                    f.write(bytes((len(part),)) + part)
    return own(name), middle, taken, sky


def lum(c):
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


map_, in_map, sun_e, sky_e = sky_and_sun()
found = lum(sun_e) / lum(sky_e)
SUN_AZ = 40.0                                   # the sun, degrees from +x toward the eye (+z): from the right, a little behind
high_ = math.asin(in_map[1])
SUN = (math.cos(high_) * math.cos(math.radians(SUN_AZ)), math.sin(high_), math.cos(high_) * math.sin(math.radians(SUN_AZ)))
ROTATE = math.degrees(math.atan2(in_map[2], in_map[0])) - SUN_AZ
FAR = 150.0
at = add(COI, mul(SUN, FAR))
side_ = FAR * math.sqrt(6.79e-5)                # a square of the sun's own solid angle (half a degree across)
if AS_LAMP:
    body += ("    begin_light\n      position %.4f %.4f %.4f\n      size %.5f %.5f\n      normal %.6f %.6f %.6f\n      color %s\n"
             "      shadow_samples 1\n    end_light\n\n" % (at + (side_, side_) + mul(SUN, -1.0) + (v([c / math.pi for c in sun_e]),)))

# the exposure, as from a meter: a white tile lying in the sun comes out at 1.4 before the tone map
lit = .80 * (lum(sun_e) * SUN[1] + lum(sky_e)) / math.pi
STOPS = math.log2(1.4 / lit) + float(os.environ.get("EXPOSURE", "0"))

scene("pool.ray", head("pool", "The steps of a white tiled pool: water takes the red out of sunlight, a little more with every step down.") +
      (["The sun was taken out of the sky map and stands as a lamp in its place, of its size. Light taken out, and put back,",
        "on a surface facing it (red green blue): %s; the sky left gives level ground %s." % (v(sun_e), v(sky_e))] if AS_LAMP else
       ["Light: the sky map alone, whole, with its own sun."]),
      ["integrator path", "max_bounces -1", "clamp_indirect 0", *(["caustics traced"] if AS_LAMP else ["lamp_paths on"]), "tonemap agx", "exposure %.2f" % STOPS,
       "texture_filter off", "environment " + (map_ if AS_LAMP else SKY), "environment_rotate %.2f" % ROTATE],
      body, view(EYE, COI, WIDE_))
print("triangles", count)
print("sun %.1f degrees up; sun over sky %.2f in the map; exposure %.2f" % (math.degrees(high_), found, STOPS))
print("waves: mean square slope %.4f, height %.1f mm root mean square" % (SLOPES, 1000 * math.sqrt(sum(a * a / 2 for a in HIGH))))

# Where things land (fractions from the top left, worked out from EYE, COI and WIDE_ above; what is under water at the place
# where the still surface shows it, which the waves shift a little). Nothing here has been drawn yet.
#   hedge     its top from (.04, .11) to the corner (.66, .12) and on past the right edge; sky above it
#   pool      the rim's edge from (.48, .93) through (.37, .77) and (.18, .49) to the far corner (.10, .37); far right corner
#             (.63, .30); the right rim leaves the picture below (.84, .35)
#   steps     their middles at z = 0, from the first to the eighth: (.41, .79) (.47, .78) (.53, .78) (.58, .77) (.63, .77)
#             (.67, .76) (.72, .75) (.75, .75); at z = -1.5 from (.28, .61) to (.58, .60); at z = -4 (.17, .46) to (.41, .46)
#   floor     begins at (.79, .74) for z = 0; deep water at (.70, .45) and (.63, .34)
#   rail      foot (.30, .73), bend (.30, .42), into the water at (.65, .61), the thin one at (.50, .67); lower foot (.68, .71)
#   far rail  foot (.13, .46), bend (.13, .28), into the water at (.37, .42)
#   rings     on the rim (.25, .64); on the sixth step (.53, .62); on the floor (.69, .50)
#   prints    (.25, .82) (.17, .76) (.19, .68) (.13, .65), ending at the towel (.10 to .16, .57 to .62)
#   sandals   (.12 to .20, .82 to .89)
