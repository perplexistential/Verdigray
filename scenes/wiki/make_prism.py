#!/usr/bin/env python3
"""A glass prism set in the gap between two books, the sun going through it and onto the wall (wiki: the dispersion
page). Units of one centimetre. x right, y up, z toward us; y = 0 is the table's top, z = 0 the wall behind it.

The spectrum is nowhere in this file: no colour of it is painted. One sky and one sun: the sky map kloofendal, strength 1,
and its own sun, 47.9 degrees up. The sun comes in by a window on our left, going to the right, down, and toward the wall.
It lights the left of the table; the wall is above and beyond the window's patch of sun, so what the prism throws there
falls in shade. The prism lies with an edge down, so it bends the light up: from 48 degrees down to 18 (red) and 28
(violet) degrees up. (Lying flat on a face it makes no spectrum of a sun this high: the light is mirrored inside and comes
out white. Standing on its end it lets nothing through its two side faces at all: total reflection.)

The glass: Schott N-SF11, a dense flint. n = 1.7847 (587.6 nm), Abbe number 25.68. Its index from the maker's
Sellmeier formula (refractiveindex.info, glass / SCHOTT / N-SF11), beside what the renderer makes of the two numbers
(Cauchy, n = A + B / lambda^2, src/spectrum.h), and the ray through the middle, worked out by hand with the latter. The
prism's length lies square to the ray, which so stays in one upright plane; it meets the first face at 57.5 degrees:
    nm                          650     588     532     486     450     430
    index, maker                1.7766  1.7847  1.7948  1.8066  1.8192  1.8281
    index, renderer             1.7762  1.7847  1.7949  1.8061  1.8174  1.8249     (spreads the far violet a little too little)
    meets the second face at    31.7    31.8    32.0    32.2    32.4    32.5    degrees
    total reflection from       34.3    34.1    33.9    33.6    33.4    33.2    (never reached, down to 410 nm)
    leaves it at                68.8    70.1    71.9    74.0    76.5    78.5
    climbs at                   18.4    19.7    21.5    23.7    26.1    28.1
    gets through both faces     .71     .69     .67     .63     .59     .55     of the light
    lands on the wall, x = 7.3, at y =
                                13.0    13.8    14.8    16.1    17.6    18.8
The books cover the lower third of the first face; of the sun on the rest some 65 % reaches the wall, 7.6 square
centimetres of sunshine. It paints a slanting band 12 wide (the beam meets the wall at 40 degrees from square), red below
and violet above, 6 to 7 high at any one place, from y = 11 to 21. The sun is half a degree wide: over the 31 to the wall
that smears each colour by .3, a twentieth of the height. The strongest red and green are .47 of what the sun gives a
surface facing it (rays followed by plain arithmetic). Below the band, at y = 7 to 9.5, lies a pale strip without colours:
the sun mirrored by the prism's top face, .12 as strong as the sun. It is real, and so are the colours beside the prism on
the right-hand book, from light that went in by the top face.

How the light is carried: by lamp paths, which start from the map's own sun and go through dispersive glass one wavelength at
a time (src/lamp_paths.cc). PHOTONS=40000000 takes the older way instead:
`caustics photons` with caustic_photons, caustic_k and caustic_radius (src/photon.cc). The photon map is read on plain Phong
surfaces only, so the wall, the table, the paper and the books' cloth are such.

The sun with PHOTONS: photons start from lamps and glowing surfaces only, never from the sky map (src/photon.cc: its sources are
lightsInScene and the emitters; src/env.h says so too). With the whole map the photon map is therefore empty and the sun
goes through the prism only where a bounce happens to hit it: the right light, but as rare dots. So then the sun is
taken out of the map and exactly that light, per colour, is put back as a lamp in its place, of its size: nothing corrected,
moved or made stronger. The .ray's header gives the numbers. Without PHOTONS the map stays whole and there
is no lamp. SUN=lamp or SUN=map chooses by hand.

Sizes: the prism 4 a side and 8 long, a common size of school and bench prism, its edges ground off by half a
millimetre; the books 9.5 x 15, pocket size, 3.0 and 2.6 thick; the paper ISO A6, 14.8 x 10.5; the pencil .72 across and
used down to 12.4 (17.5 when new); the rubber 4.3 x 1.7 x 1.1; table 75 high; all ordinary sizes, not measured.

After three photographs (Wikimedia Commons, for looking only): prism_wall1 (Pittigrilli, CC BY-SA 4.0): the spectrum on
a matt pale wall in shade, soft at the edges; prism_sf10 (Hankwang, CC BY 2.5): the prism's proportions, its ground
edges; prism_flat (Kelvinsong, CC0): the order of the colours, the colourless patch beside them.

For trying out, from the environment: PHOTONS and SUN (above), EXPOSURE, DIST (how far off the lamp stands).

THE WIKI'S PICTURE NEEDS COMMIT 05ae1c38, drawn with `--lamp-images off --frost-merged on`. This version has no
--frost-merged: drawn with it, the frosted ends leave bright dots inside the glass."""
from common import *

rng = random.Random(71)
body = ""
count = 0


def emit(name, m, material_, smooth_=True):
    global body, count
    count += len(m.tris)
    body += mesh(m.write(name), material_, smooth_)


# ---- the prism, one edge down in the gap between two books, its length square to the sun
HIGH, MEETS = 47.89, 57.5                       # the map's sun; the angle at which it meets the first face
PX, PZ, SIDE, LONG = -12.0, 23.0, 4.0, 8.0
WAY = math.radians(50)                          # the sun goes to the right and, by this angle, toward the wall
EDGE = 360 - HIGH + MEETS - 120                 # from the prism's middle to its lower edge, degrees in the plane of the sun
LOW = 1.8                                       # that edge's height above the table
CUT = .05                                       # the ground-off edges
MIDDLE = LOW - SIDE / math.sqrt(3) * math.sin(math.radians(EDGE))


def place(u, y, w):
    """u along the sun's way over the table, y up, w along the prism"""
    return (PX + math.cos(WAY) * u + math.sin(WAY) * w, y, PZ - math.sin(WAY) * u + math.cos(WAY) * w)


def ring(inset):
    """the six corners of a cut across the prism: three faces, and the three narrow ones where the edges were ground off"""
    r = SIDE / math.sqrt(3)
    lines = []
    for k in range(3):
        a = math.radians(EDGE + 120 * k)
        lines.append((a, r - CUT * math.sqrt(3) / 2 - inset * 1.5))
        lines.append((a + math.pi / 3, r / 2 - inset))
    out = []
    for (a, p), (b, q) in zip(lines, lines[1:] + lines[:1]):
        d = math.cos(a) * math.sin(b) - math.sin(a) * math.cos(b)
        out.append(((p * math.sin(b) - q * math.sin(a)) / d, (q * math.cos(a) - p * math.cos(b)) / d))
    return out


prism, ends = Mesh(), Mesh()
middle = (PX, MIDDLE, PZ)


def facet(points, mesh=prism):
    """one flat face with corners of its own, looking outward"""
    n = cross(sub(points[1], points[0]), sub(points[2], points[0]))
    if sum(n[k] * (points[0][k] - middle[k]) for k in range(3)) < 0:
        points = points[::-1]
    mesh.add(points, [(0, i, i + 1) for i in range(1, len(points) - 1)])


levels = [[place(u, MIDDLE + y, w) for u, y in ring(inset)]
          for w, inset in ((-LONG / 2, CUT), (-LONG / 2 + CUT, 0), (LONG / 2 - CUT, 0), (LONG / 2, CUT))]
facet(levels[0], ends)
facet(levels[3], ends)
for low, high in zip(levels, levels[1:]):
    for i in range(6):
        j = (i + 1) % 6
        facet([low[i], low[j], high[j], high[i]])
# refract_extinct: the light left after 1 cm of glass, from the maker's own k (4 pi k / lambda)
CLEAR = (1, 1, 1), 300, 0, "refract_extinct .992 .991 .955", "refract_index 1.78472", "dispersion 25.68"
glass = mat(*CLEAR)
emit("glass.obj", prism, "      smooth 0\n" + glass, False)
# The two triangular ends are ground, not polished, as on many real prisms: no light that makes the spectrum goes through them, and
# their matt faces show the glass's shape. blur .456 is a GGX roughness of .394 for this glass: ground glass as Walter et al.
# fitted it (2007, Microfacet Models for Refraction through Rough Surfaces); the renderer's rule from one to the other is in
# src/gpu/shared/ggx.h, blurAlpha.
emit("glass_ends.obj", ends, "      smooth 0\n" + mat(*CLEAR, "blur 0.456"), False)


# ---- the two books, cloth-bound, their fore-edges to the gap; the prism rests on an edge of each, 1.25 up its faces
HOLD, DEEP_, WIDE_ = 1.25, 15.0, 9.5
low_u = SIDE / math.sqrt(3) * math.cos(math.radians(EDGE))
rests = [(low_u + HOLD * math.cos(math.radians(a)), LOW + HOLD * math.sin(math.radians(a)) - .02) for a in (EDGE - 150, EDGE - 210)]


def book(name, u, thick, spine, cloth, askew):
    """its fore-edge at u, its spine toward -u or +u"""
    m = Mesh()
    mid = u + spine * WIDE_ / 2
    for y in (.13, thick - .13):                # the boards
        verts, tris = rounded_box((WIDE_, .26, DEEP_), .07, 4)
        m.add(verts, tris, move=(mid, y, askew))
    round_ = lambda a, b: (mid + spine * (WIDE_ / 2 - .12 + .42 * math.sin(math.pi * a) ** .8), .02 + (thick - .04) * a,
                           askew + DEEP_ * (b - .5))
    m.add(*sheet(round_, 28, 20, flip=spine < 0))
    turn = (0, math.degrees(WAY), 0)
    emit(name + "_cloth.obj", Mesh().add(m.verts, m.tris, turn=turn, move=(PX, 0, PZ)), cloth)
    verts, tris = rounded_box((WIDE_ - .45, thick - .5, DEEP_ - .55), .05, 3)
    verts = [(x, y + .03 * math.sin(3 * z), z) if abs(y) < thick / 2 - .3 else (x, y, z) for x, y, z in verts]
    emit(name + "_leaves.obj", Mesh().add([(x + mid + spine * .15, y + thick / 2, z + askew) for x, y, z in verts], tris,
                                          turn=turn, move=(PX, 0, PZ)),
         patterned((.86, .81, .68), (.72, .65, .51), 6, "marble", 1, 0, "tex axis y", "tex turbulence 1.2", "tex octaves 4"))


book("left", rests[0][0], rests[0][1], -1, patterned((.20, .33, .36), (.29, .41, .42), 1.6, "noise", 12, .02, "tex octaves 7"), .3)
book("right", rests[1][0], rests[1][1], 1, patterned((.47, .40, .32), (.56, .49, .40), 1.4, "noise", 12, .02, "tex octaves 7"), -.4)

# ---- the table: oak planks along the wall, oiled, worn paler in front
X0, X1, Z0, Z1, WIDE = -57.0, 100.0, .4, 60.4, 12.0
TX, TZ, TW, TD = -33.0, Z0, 68.0, 48.0          # the part the texture covers, all that is in the picture


def oak(u, v):
    x, z = TX + TW * u, TZ + TD * v
    k = min(3, int((z - Z0) / WIDE))
    across = (z - Z0) - WIDE * k
    r = random.Random(k * 13 + 5)
    seed, tone, heart = r.randrange(999), r.uniform(.88, 1.08), r.uniform(-3, WIDE + 3)
    bend = 2.4 * fbm(x * .024, across * .10, 3, seed)
    rings = math.sqrt((across - heart) ** 2 + (2.4 + .035 * (x + 45)) ** 2) * 1.05 + bend * 1.7
    late = rings % 1.0
    late = smooth(.35, .92, late) * smooth(1.0, .95, late)
    c = mix((.64, .465, .295), (.45, .295, .165), late * .70)
    pores = value_noise(x * 1.0, z * 15, seed + 5)
    c = mul(c, tone * (.93 + .14 * fbm(x * .05, z * .16, 3, seed + 1)) * (1 - .28 * smooth(.64, .95, pores)))
    worn = smooth(.40, .70, fbm(x * .05 + 3, z * .08, 3, 41)) * smooth(6, 26, z)
    c = mix(c, (.68, .54, .39), .28 * worn)
    ringed = math.hypot(x - 9.5, z - 11.5)     # a cup stood here
    stain = math.exp(-((ringed - 3.8 - .12 * value_noise(x, z, 5)) / .12) ** 2) * smooth(.25, .6, value_noise(x * .5, z * .5, 6))
    c = mul(c, 1 - .26 * stain)
    c = mul(c, 1 + .12 * smooth(.93, .99, value_noise(x * .22 + z * .5, z * 5.5 - x * .9, 31)))      # scratches
    dust = smooth(5.0, .5, z) * (.5 + .5 * value_noise(x * 2.1, z * 2.6, 12))                        # along the wall
    c = mix(c, (.62, .58, .52), .22 * dust)
    return mul(c, .50 + .50 * smooth(0, .28, min(across, WIDE - across)))                             # dirt in the seams


png("table.png", px(3400), px(2400), oak)
top = Mesh()
for k in range(5):
    lift = 0 if k in (1, 2) else rng.uniform(-.03, 0)       # no two planks are quite level
    verts, tris = rounded_box((X1 - X0, 3.0, WIDE - .12), .20 if k < 4 else .5, 4)
    verts = [add(p, ((X0 + X1) / 2, -1.5 + lift, Z0 + WIDE * (k + .5))) for p in verts]
    top.add(verts, tris, [((p[0] - TX) / TW, (p[2] - TZ) / TD) for p in verts])
emit("table.obj", top, mat((1, 1, 1), 30, .03, 'texture_map "table.png"'))
body += box((X0 + 4, -11, Z0 + 4), (X1 - 4, -2.9, Z1 - 4), mat((.30, .20, .12)))
for x in (X0 + 9, X1 - 9):
    for z in (Z0 + 9, Z1 - 9):
        body += box((x - 3.5, -75, z - 3.5), (x + 3.5, -11, z + 3.5), mat((.46, .31, .19)))

# ---- a sheet from a small pad, with a pencil sketch of what is going on: a triangle, a line in, a fan of lines out
AW, AH = 14.8, 10.5


def stroke(p, a, b, seed, wide=.028):
    """how dark a hand-drawn pencil line from a to b is at p"""
    d = (b[0] - a[0], b[1] - a[1])
    long_ = math.hypot(*d)
    t = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / long_
    if not -.1 < t < long_ + .1:
        return 0.0
    off = ((p[0] - a[0]) * d[1] - (p[1] - a[1]) * d[0]) / long_ + .05 * (value_noise(t * .5, seed, seed) - .5)
    grain = .55 + .45 * value_noise(p[0] * 22, p[1] * 22, 9)
    return math.exp(-(off / wide) ** 2) * smooth(-.1, .15, t) * smooth(long_ + .1, long_ - .4, t) * grain


A, B, C = (4.4, 3.2), (8.4, 3.35), (6.45, 6.75)
LINES = [(A, B, 1), (B, C, 2), (C, A, 3), ((4.3, 3.15), (8.5, 3.3), 4), ((1.2, 3.9), (5.35, 4.95), 5), ((5.35, 4.95), (7.4, 5.05), 6)]
LINES += [((7.4, 5.05), (12.9, 4.45 - .62 * i), 7 + i) for i in range(5)]


def paper(u, v):
    p = (AW * u, AH * v)
    c = mul((.90, .885, .84), .975 + .025 * fbm(u * 60, v * 45, 3, 2))
    dark = max(stroke(p, a, b, s) for a, b, s in LINES)
    smudge = .05 * smooth(.45, .8, fbm(u * 5, v * 4, 3, 6)) * smooth(.5, .1, math.hypot(u - .6, v - .4))
    return mix(c, (.26, .26, .28), min(1, .78 * dark + smudge))


png("paper.png", px(1480), px(1050), paper)


def leaf(u, v):
    x, z = AW * (u - .5), -AH * (v - .5)
    curl = 1.0 * smooth(.62, 1.05, u * .6 + (1 - v) * .5) ** 2 + .25 * smooth(.25, 0, u) ** 2
    return (x, .035 + curl + .05 * fbm(u * 3, v * 3, 2, 8), z)


verts, tris, uvs = sheet(leaf, 90, 64)
emit("paper.obj", Mesh().add(verts, tris, uvs, turn=(0, 14, 0), move=(13.0, 0, 28.5)),
     mat((1, 1, 1), 1, 0, 'texture_map "paper.png"'))


# ---- the pencil that drew it
def pencil(name, a, b, paint, r=.36):
    """six-sided, painted, sharpened at b"""
    skin, wood, lead = sharpened(a, b, r, 2.1, .088)
    emit(name + "_paint.obj", skin, mat(paint, 1, 0, "plastic", "roughness 0.28"))
    emit(name + "_wood.obj", wood, patterned((.82, .64, .45), (.72, .53, .35), 5, "wood", 1, 0, "tex rings 3", "tex turbulence 1.0"))
    emit(name + "_lead.obj", lead, mat((.17, .17, .18), 40, .12))


pencil("pencil", (-7.0, .315, 33.8), (5.2, .315, 35.9), (.62, .13, .09))

# ---- a rubber, one end worn round, and what it left behind


def worn(p):
    x, y, z = p
    away = smooth(.9, 2.15, x)
    return (x - .25 * away * (y + .55) ** 2, y - .30 * away * away * (y + .55), z * (1 - .10 * away))


verts, tris = rounded_box((4.3, 1.1, 1.7), .17, 5, worn)
emit("rubber.obj", Mesh().add(verts, tris, turn=(0, 24, 0), move=(20.0, .56, 16.0)),
     patterned((.88, .86, .82), (.70, .69, .67), 1.3, "noise", 1, 0, "tex octaves 5"))
crumbs = Mesh()
for _ in range(38):
    x, z = 18.0 + rng.gauss(0, 2.4), 18.6 + rng.gauss(0, .9)
    verts, tris = rounded_box((rng.uniform(.10, .34), rng.uniform(.05, .09), rng.uniform(.05, .09)), .04, 2)
    crumbs.add(verts, tris, turn=(0, rng.uniform(0, 180), 0), move=(x, .05, z))
emit("crumbs.obj", crumbs, mat((.55, .54, .53)))

# ---- a small glazed stoneware pot with brushes and pencils, back in the shade
JX, JZ = -23.3, 7.0
profile = spline([(0, .12), (2.35, .12), (2.42, 0), (2.62, 0), (2.76, .22), (3.0, 1.6), (3.1, 4.0), (2.92, 6.8), (2.72, 8.2),
                  (2.80, 8.85), (2.72, 9.0), (2.58, 8.88), (2.50, 8.2), (2.68, 6.8), (2.86, 4.0), (2.7, 1.4), (2.2, .75), (0, .7)], 7)
verts, tris, uvs = revolve(profile, 160)
emit("pot.obj", Mesh().add(verts, tris, uvs, move=(JX, 0, JZ)),
     patterned((.66, .68, .66), (.50, .53, .52), .55, "noise", 1, 0, "plastic", "roughness 0.24", "tex octaves 6"))


def standing(foot, lean, long_):
    """from a point on the pot's floor through one at its mouth"""
    a = (JX + foot[0], 1.0, JZ + foot[1])
    d = unit(sub((JX + lean[0], 8.7, JZ + lean[1]), a))
    return a, add(a, mul(d, long_)), d


for i, (foot, lean, long_, paint) in enumerate((((1.6, .6), (-2.0, -.4), 17.5, (.16, .25, .20)),
                                                ((-1.3, 1.0), (1.9, -.6), 19.0, (.58, .33, .15)))):
    a, b, d = standing(foot, lean, long_)
    at = lambda s: add(a, mul(d, s))
    handle = spline([(0, .13), (4, .24), (9, .34), (long_ - 4.5, .27)], 6)
    emit("brush%d_handle.obj" % i, Mesh().add(*pipe([at(s) for s, _ in handle], [r for _, r in handle], 20)),
         mat(paint, 1, 0, "plastic", "roughness 0.22"))
    emit("brush%d_band.obj" % i, Mesh().add(*pipe([at(long_ - 4.6), at(long_ - 2.4)], [.29, .33], 24)),
         mat((0, 0, 0), 60, 0, "metal .78 .77 .74", "roughness 0.25"))
    emit("brush%d_tip.obj" % i, Mesh().add(*pipe([at(long_ - 2.42), at(long_ - 1.6), at(long_ - .6), at(long_)], [.31, .36, .22, .03], 20)),
         mat((.30, .19, .11)))
a, b, _ = standing((.2, -1.5), (.5, 2.0), 13.5)
pencil("spare", a, b, (.10, .19, .33))
a, b, _ = standing((-1.4, -.9), (-1.2, 1.6), 12.0)
pencil("stub", a, b, (.78, .58, .12))

# ---- the wall behind: old limewashed plaster, a hairline crack, a hole where a nail was
CRACK = spline([(-3.5, 22.0), (-2.2, 17.5), (-3.0, 14.0), (-1.2, 10.4), (-1.7, 7.6), (-.6, 5.2)], 12)
PATCH = (-46.0, 46.0, 0.0, 30.0)                # the part that is in the picture


def plaster_at(u, v):
    x, y = PATCH[0] + (PATCH[1] - PATCH[0]) * u, PATCH[3] * v
    c = mix((.87, .85, .80), (.80, .775, .72), smooth(.30, .75, fbm(x * .07, y * .08, 5, 14)))
    c = mul(c, .975 + .05 * value_noise(x * 1.3 + 2 * value_noise(x * .4, y * .4, 3), y * 5.5, 22) * value_noise(x * .2, y * .2, 23))
    for (ax, ay), (bx, by) in zip(CRACK, CRACK[1:]):
        if by <= y <= ay:                       # each piece only between its own ends: overlapping, they made small stairs
            t = (ay - y) / (ay - by)
            off = abs(x - ax - (bx - ax) * t - .10 * (value_noise(y * 3.1, 0, 4) - .5))
            c = mul(c, 1 - .42 * math.exp(-(off / .035) ** 2) * smooth(4.9, 7.5, y))
            break
    hole = math.hypot(x + 1.2, y - 10.5)
    c = mul(c, 1 - .75 * smooth(.16, .08, hole + .05 * value_noise(x * 9, y * 9, 2)))
    c = mix(c, (.66, .62, .56), .30 * smooth(1.6, .1, y) * (.4 + .6 * value_noise(x * .9, y * 2.5, 17)))     # rubbed by the table
    return c


png("wall.png", px(3680), px(1200), plaster_at)
verts, tris, uvs = sheet(lambda u, v: (PATCH[0] + (PATCH[1] - PATCH[0]) * u, PATCH[3] * v, 0.0), 8, 4)
emit("wall.obj", Mesh().add(verts, tris, uvs), mat((1, 1, 1), 1, 0, 'texture_map "wall.png"'))

# ---- the room, closed but for its window: all the light comes in there
FLOOR, CEILING, LEFT, RIGHT, FRONT = -75.0, 170.0, -60.0, 250.0, 300.0
WZ0, WZ1, WY0, WY1 = 70.0, 154.0, 3.0, 136.0     # the opening in the left wall, 20 thick
plaster = patterned((.86, .84, .79), (.82, .79, .74), .05, "noise", 1, 0, "tex octaves 5")
paint = mat((.86, .85, .80), 1, 0, "plastic", "roughness 0.35")
body += box((LEFT - 20, FLOOR, -20), (PATCH[0], CEILING, 0), plaster) + box((PATCH[1], FLOOR, -20), (RIGHT + 20, CEILING, 0), plaster)
body += box((PATCH[0], FLOOR, -20), (PATCH[1], PATCH[2], 0), plaster) + box((PATCH[0], PATCH[3], -20), (PATCH[1], CEILING, 0), plaster)
body += box((PATCH[0], PATCH[2], -20), (PATCH[1], PATCH[3], -.5), plaster)
body += box((LEFT - 20, FLOOR, 0), (LEFT, CEILING, WZ0), plaster) + box((LEFT - 20, FLOOR, WZ1), (LEFT, CEILING, FRONT), plaster)
body += box((LEFT - 20, FLOOR, WZ0), (LEFT, WY0 - 2.6, WZ1), plaster) + box((LEFT - 20, WY1, WZ0), (LEFT, CEILING, WZ1), plaster)
body += box((RIGHT, FLOOR, 0), (RIGHT + 20, CEILING, FRONT), plaster)
body += box((LEFT - 20, FLOOR, FRONT), (RIGHT + 20, CEILING, FRONT + 20), plaster)
body += box((LEFT - 20, CEILING, -20), (RIGHT + 20, CEILING + 20, FRONT + 20), plaster)
body += box((LEFT - 20, FLOOR - 20, -20), (RIGHT + 20, FLOOR, FRONT + 20),
            patterned((.58, .42, .27), (.46, .32, .19), .1, "wood", 1, 0, "tex axis x"))

# The window stands wide open on a warm day: its two casements open outward and are folded right back against the
# outside of the wall, where nothing in the room can see them, so they are not built. This is not to save dots. A
# photon refracts at a single-sheet pane as if into solid glass (src/gpu/programs.cu says so; photon.cc does the same), so
# through a closed window the spectrum would land in the wrong place.
frame = Mesh()


def bar(lo, hi, r=.35):
    verts, tris = rounded_box(sub(hi, lo), r, 3)
    frame.add(verts, tris, move=mul(add(lo, hi), .5))


bar((LEFT - 23, WY0 - 2.6, WZ0 - 3), (LEFT + 1.6, WY0, WZ1 + 3), .6)            # the sill
IN, EX = LEFT - 6.0, LEFT - 12.0
bar((EX, WY0 - .2, WZ0), (IN, WY0 + 4, WZ1))
bar((EX, WY1 - 4, WZ0), (IN, WY1, WZ1))
bar((EX, WY0, WZ0), (IN, WY1, WZ0 + 4))
bar((EX, WY0, WZ1 - 4), (IN, WY1, WZ1))
bar((EX + .5, WY0, 110), (IN - .5, WY1, 114))                                   # the post between the casements
emit("window.obj", frame, paint)

# ---- the light: the sky map and its sun, through the window and nowhere else
def sky_and_sun(name="sky.hdr", reach=3.0, ring_=2.0):
    """The sky map with its sun taken out: within `reach` degrees of it nothing stays brighter than the sky `ring_` to
    `reach` away (from make_pool.py). Gives the new map's name, the sun's direction in the map, the light taken out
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


PHOTONS = os.environ.get("PHOTONS")
AS_LAMP = os.environ.get("SUN", "lamp" if PHOTONS else "map") != "map"
TOWARD_AZ = 180 - math.degrees(WAY)             # the sun, degrees from +x toward us (+z)
if AS_LAMP:
    map_, in_map, sun_e, sky_e = sky_and_sun()
    up_ = math.asin(in_map[1])
    if abs(math.degrees(up_) - HIGH) > .1:
        raise SystemExit("the map's sun is %.2f degrees up, the prism was set for %.2f" % (math.degrees(up_), HIGH))
    ROTATE = math.degrees(math.atan2(in_map[2], in_map[0])) - TOWARD_AZ
    a = math.radians(TOWARD_AZ)
    # A sphere of the sun's size, half a degree. It stands 10 m off, measured from the prism, so that the angle there is
    # exact; at the table's far end it is 3 degrees out. Farther would be better still, but the graphics card aims its
    # photons in single precision and at 100 m has too few directions left. `geometry off`: the same strength at every
    # distance, as the sun's, and photons leave only from the side that faces the prism.
    DIST = float(os.environ.get("DIST", "1000"))
    stands = add(middle, mul((math.cos(up_) * math.cos(a), math.sin(up_), math.cos(up_) * math.sin(a)), DIST))
    body += sun(stands, tuple(c / math.pi for c in sun_e), math.dist(stands, (0, 0, 0)), 4).replace(
        "shadow_samples", "geometry off\n      shadow_samples")
    note = ["The sun was taken out of the sky map and stands as a lamp in its place, of its size (photons do not start from the map).",
            "Light taken out, and put back, on a surface facing it (red green blue): %s; the sky left gives level ground %s."
            % (v(sun_e), v(sky_e))]
else:
    map_, ROTATE = SKY, 34.255 - TOWARD_AZ      # where the sun stands in the map: found as above
    note = ["Light: the sky map alone, whole, with its own sun."]

eye = (12.0, 30.0, 92.0)
coi = (-2.5, 8.5, 14.0)
scene("prism.ray", head("prism", "A glass prism between two books: the sun goes in white and comes out as a spectrum on the wall.") + note,
      ["integrator path", "max_bounces -1", "clamp_indirect 0",
       *(["caustics photons", "caustic_photons " + PHOTONS, "caustic_k 1000", "caustic_radius 0.08", "lamp_images off"] if PHOTONS else []),
       "tonemap agx", "exposure %s" % os.environ.get("EXPOSURE", "1.5"), "texture_filter off",
       "environment " + map_, "environment_rotate %.3f" % ROTATE],
      body, view(eye, coi, 46.0))
print("triangles", count)
