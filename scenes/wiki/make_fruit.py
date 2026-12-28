#!/usr/bin/env python3
"""One bowl of fruit on a kitchen table under four lamps (wiki: the spectral light page).

    python3 make_fruit.py [xres] [n]
Writes fruit_daylight.ray, fruit_candle.ray, fruit_fluorescent.ray and fruit_sodium.ray: one room, one table, one camera
and the same mesh files; only the lamp differs. Units of one centimetre; the table top is y = 0, the floor 75 below it.

Real sizes (cm), and where they are from
  oranges   8.2 across: a middling navel orange. All the other fruit is measured against it in fruit_dish.jpg
            (oranges, plums, a lemon, a green and a red apple in one dish): apples .65 to .75 of it, here .88 (7.2,
            the common shop size), plums .47 to .5 (4.2)
  lemon     5.9 across and 9.7 long: its outline, knob and nipple are traced from fruit_lemon.jpg (1.65 to 1)
  apples    outline, stalk pit, 2 cm stalk with its thick end, streaks and pale dots from fruit_apple.jpg
  cut half  fruit_orange_cut.jpg: ten segments, white pith 11 % of the radius, peel 4 %, a core .15 across
  plums     fruit_plums.jpg: dark red skin, grey-blue bloom rubbed off in patches, the seam down one side
  bowl      white enamel with a blue rim, 29 across and 8 tall; towel 34 wide, folded; table 75 high, planks 14.1 wide;
            window 120 wide, its sill 87 above the floor: common sizes, not measured
  candles   three ivory table candles 2.2 across, burnt down to 8, 17 and 13 cm. The ragged lip, the hollow with its pool
            and the crumbled black wick are from fruit_candle_holder.jpg. Each stands in a
            chamberstick: a pan with a socket in the middle, as in fruit_candle_stick.jpg, but plain, of white
            enamel with a blue rim and a ring to carry it by, 14 across (a common size, not measured)

What each surface sends back at each wavelength is worked out by the renderer from the colours below (spectral.h, its three
smooth bands); the fruit's own spectra were not measured.

The four lamps, each something a kitchen has, mostly to the left and a little in front, with their real strengths:
  daylight     an overcast sky of 3000 cd/m2 behind the window (single glazing, in all four), `spectrum daylight` (6504 K)
  candle       the three candles on the table, 1.5 candela each: the flames' own glowing soot, no lamp. One stands in the
               picture, behind the bowl on the left; the other two are outside it, on the left and in front. In the
               other three pictures they stand in the same places, not lit, their pools set hard
  fluorescent  a 36 W tube behind a milky cover on the ceiling, 1.2 m long, 2600 lumen, `spectrum fluorescent`
  sodium       a street lamp 9 m off, shining in at the same window: a 35 W low-pressure sodium lamp, 500 candela
               toward the house, `spectrum sodium`
At night the window is black, and the other lamps are off.

The flames (rayfile.py's flame(), with the sources), as high as those of a measured candle of 2.1 cm (these are 2.2):
  size      4.2 from the molten wax to the tip: measured; .86 wide: chosen, inside the measured .4 to 1.2. The flames in the
            photographs above are shorter, some 3
  heat      soot at 1700 K: chosen, inside the measured 1673 to 2200 K (read second-hand)
  light     1.5 candela: chosen, inside the 1.0 to 2.2 measured on candles; how much soot that takes was not measured
  spectrum  Planck's law at each path's own wavelengths (`spectrum temperature`). The scene says
            1820 K: thin soot glows as
            Planck's law / wavelength, the renderer's gas is grey, and 1700 K soot has the spectrum of a black body at
            1820 K within 5 % (420 to 700 nm). It is the soot's colour, not its heat
  wick tip  char at 1203 K x .73, 108 cd/m2: measured on wood embers, not on a wick; about 1 % as bright as the flame
  left out  the blue foot of the flame, though real: no measured value was found
  on the fruit, at the meter by the bowl: 2.1 lux from the candle in the picture, 4.3 from the left one, 6.8 from the one
            in front, and 1.1 back from the walls (a rule of thumb, room() below): 14 lux, so exposure 5.19

The camera. Its exposure time is set for each lamp by a meter reading at the bowl (meter() below), then trimmed by eye
(TRIM): half a stop down under the tube, a whole stop under the sodium lamp, whose one yellow otherwise runs into the
screen's brightest red on the white cloth. Its white balance is NOT touched: it stands at daylight in all four, as the renderer's
white is the 6504 K daylight spectrum. So each lamp keeps its own colour in the picture.
For trying out, from the environment: EXPOSURE, stops added to all four."""
import bisect, traceback
from common import *
from rayfile import FLAME_CD, FLAME_MIDDLE, ember, flame

rng = random.Random(42)
body = ""
count = 0


def emit(name, m, material_, smooth_=True):
    global body, count
    count += len(m.tris)
    body += mesh(m.write(name), material_, smooth_)


def emit_round(name, m, material_):
    """as emit, but with one normal for all the points at one place: no seam where a skin's picture closes"""
    global body, count
    name = own(name)
    at, normals = {}, []
    key = [at.setdefault(tuple(round(c, 4) for c in p), len(at)) for p in m.verts]
    normals = [[0.0, 0.0, 0.0] for _ in at]
    keep = []
    for t in m.tris:
        a, b, c = (m.verts[i] for i in t)
        n = cross(sub(b, a), sub(c, a))
        if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < 1e-18:
            continue
        keep.append(t)
        for i in t:
            s = normals[key[i]]
            for k in range(3):
                s[k] += n[k]
    normals = [unit(n) if any(n) else (0, 1, 0) for n in normals]
    with open(os.path.join(HERE, name), "w") as f:
        f.write("# generated by scenes/wiki\n")
        f.writelines("v %.5f %.5f %.5f\n" % tuple(p) for p in m.verts)
        f.writelines("vn %.5f %.5f %.5f\n" % tuple(n) for n in normals)
        f.writelines("vt %.5f %.5f\n" % tuple(uv) for uv in m.uvs)
        f.writelines("f " + " ".join("%d/%d/%d" % (i + 1, i + 1, key[i] + 1) for i in t) + "\n" for t in keep)
    count += len(keep)
    body += mesh(name, material_)


PICTURES = []


def later(name, job, *args):
    """a picture to paint at the end, beside the others: together they take many minutes"""
    own(name)
    PICTURES.append((job, (name,) + args))


def paint_all():
    """one process for each picture, JOBS (2) at a time"""
    running, bad = 0, 0
    for job, args in PICTURES + [(None, ())] * len(PICTURES):
        if running and (job is None or running >= int(os.environ.get("JOBS", "2"))):
            bad += os.wait()[1] != 0
            running -= 1
        if job:
            sys.stdout.flush()
            if os.fork() == 0:
                try:
                    job(*args)
                    os._exit(0)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
            running += 1
    if bad:
        raise SystemExit("%d pictures failed" % bad)


# ---- the shapes of the fruit: how far the skin is from the middle, by the angle from the stalk (degrees), traced from the
# photographs; the longest way across is 1. TALL stretches the fruit along its stalk.
OUTLINE = {
    "apple": [(0, .50), (6, .53), (12, .655), (18, .78), (25, .872), (35, .94), (50, .985), (70, 1.0), (90, .985),
              (110, .945), (130, .90), (145, .875), (155, .865), (163, .84), (170, .77), (176, .70), (180, .68)],
    "orange": [(0, .905), (5, .915), (12, .945), (25, .965), (45, .98), (70, 1.0), (90, 1.0), (110, 1.0), (140, .985),
               (165, .965), (180, .955)],
    "lemon": [(0, 1.62), (5, 1.60), (9, 1.50), (13, 1.35), (18, 1.255), (25, 1.21), (35, 1.16), (50, 1.09), (70, 1.02),
              (90, 1.0), (110, 1.02), (130, 1.09), (145, 1.16), (155, 1.21), (162, 1.255), (168, 1.33), (173, 1.46),
              (177, 1.60), (180, 1.66)],
    "plum": [(0, .925), (6, .955), (14, 1.0), (30, 1.03), (50, 1.02), (90, 1.0), (130, 1.02), (150, 1.03), (170, 1.02),
             (180, 1.015)]}
TALL = {"apple": 1.10, "orange": 1.0, "lemon": 1.0, "plum": 1.08}
ANGLES = {k: [p[0] for p in t] for k, t in OUTLINE.items()}


def outline(kind, deg):
    """a smooth curve through the table (cubic, level at both ends)"""
    t, xs = OUTLINE[kind], ANGLES[kind]
    i = max(0, min(len(t) - 2, bisect.bisect_right(xs, deg) - 1))

    def slope(j):
        return 0.0 if j in (0, len(t) - 1) else (t[j + 1][1] - t[j - 1][1]) / (t[j + 1][0] - t[j - 1][0])
    (x0, y0), (x1, y1) = t[i], t[i + 1]
    d = x1 - x0
    s = (deg - x0) / d
    return ((2 * s ** 3 - 3 * s * s + 1) * y0 + (s ** 3 - 2 * s * s + s) * d * slope(i)
            + (3 * s * s - 2 * s ** 3) * y1 + (s ** 3 - s * s) * d * slope(i + 1))


class Fruit:
    """One whole fruit. tilt: how far its stalk leans from upright; yaw: which way, 0 toward the eye (+z), 90 to the right;
    spin: turned about its own stalk before that."""

    def __init__(self, kind, radius, seed, spin, tilt, yaw, at):
        self.kind, self.radius, self.spin, self.turn, self.at = kind, radius, spin, (tilt, yaw, 0), at
        r = random.Random(seed)
        self.s = [r.uniform(0, 2 * math.pi) for _ in range(5)]

    def away(self, a, phi):
        """the skin's distance from the middle toward azimuth a (radians), phi degrees from the stalk"""
        s, w = self.s, math.sin(math.radians(phi))
        r = outline(self.kind, phi)
        if self.kind == "apple":
            r *= 1 + .022 * w * math.cos(a - s[0]) + .014 * w * w * math.cos(2 * a + s[1])
            r *= 1 + .030 * math.cos(5 * a + s[2]) * smooth(95, 160, phi) * smooth(180, 171, phi)
            r *= 1 + .020 * math.cos(3 * a + s[3]) * smooth(4, 20, phi) * smooth(60, 30, phi)
        elif self.kind == "orange":
            r *= 1 + .010 * w * math.cos(a - s[0]) + .008 * w * w * math.cos(3 * a + s[1] + .03 * phi)
            r -= .020 * max(0.0, math.cos(7 * a + s[2])) ** 6 * smooth(5, 12, phi) * smooth(38, 14, phi)
        elif self.kind == "lemon":
            r *= 1 + .016 * w * math.cos(a - s[0]) + .016 * w * w * math.cos(3 * a + s[1] + .02 * phi)
            r *= 1 + .030 * math.cos(5 * a + s[2]) * smooth(6, 12, phi) * smooth(34, 18, phi)
        else:
            d = math.atan2(math.sin(a - 1.2), math.cos(a - 1.2))
            r -= .030 * math.exp(-(d / .10) ** 2) * smooth(5, 22, phi) * smooth(179, 150, phi)
            r *= 1 + .014 * w * math.cos(a - s[0]) + .010 * w * w * math.cos(2 * a + s[1])
        return self.radius * r

    def local(self, a, phi):
        r, p = self.away(a, phi), math.radians(phi)
        return (r * math.sin(p) * math.cos(a), TALL[self.kind] * r * math.cos(p), r * math.sin(p) * math.sin(a))

    def place(self, p):
        return add(rotate(rotate(p, 0, self.spin, 0), *self.turn), self.at)

    def surface(self, nu, nv, top=0.0):
        """points, triangles, uv; u runs round the stalk, v from 0 opposite it to 1 at it"""
        def f(u, v):
            return self.local(-2 * math.pi * u, 180 - (180 - top) * v)
        verts, tris, uvs = sheet(f, nu, nv)
        return [self.place(p) for p in verts], tris, [(u, v * (180 - top) / 180) for u, v in uvs]


# where they lie. The ones in the bowl were let settle on each other by a small sum of their real outlines
# (resting on the bowl and on one another, none inside another); the loose ones stand on the table or the towel.
BOWL = (-6.0, 0.0, -6.0)
FRUIT = {
    #                kind    radius seed spin tilt  yaw  middle
    "orange_a": Fruit("orange", 4.10, 1, 20, 52, -50, (-12.07, 4.79, -2.84)),
    "lemon": Fruit("lemon", 2.95, 4, 0, 84, 112, (-5.27, 3.56, -0.21)),
    "apple_a": Fruit("apple", 3.60, 3, 200, 48, 5, (0.82, 4.03, -5.78)),
    "orange_c": Fruit("orange", 4.00, 15, 120, 65, 70, (-2.97, 4.62, -12.04)),
    "apple_g": Fruit("apple", 3.70, 2, 60, 44, -15, (-10.3, 4, -10.32)),
    "apple_b": Fruit("apple", 3.65, 5, 150, 52, -22, (-5.39, 7.6, -5.69)),
    "plum_a": Fruit("plum", 2.15, 6, 30, 40, 20, (-10.2, 4.88, 3.24)),
    "plum_b": Fruit("plum", 2.05, 7, 200, 70, 60, (0.95, 3.84, 0.01)),
    "plum_c": Fruit("plum", 2.10, 8, 100, 60, -40, (-15.77, 4.57, -7.83)),
    "plum_d": Fruit("plum", 2.10, 9, 300, 35, 80, (-1.01, 7.25, -1.53)),
    "plum_g": Fruit("plum", 2.10, 13, 240, 50, 40, (2.98, 4.88, -10.81)),
    "orange_b": Fruit("orange", 4.05, 10, 75, 38, 28, (21, 4.4, -4.2)),
    "plum_e": Fruit("plum", 2.15, 11, 150, 75, -35, (-15.6, 2.1, 12.4)),
    "plum_f": Fruit("plum", 2.05, 12, 10, 62, 48, (-10.9, 2.0, 15.4)),
}
LOOSE = {"orange_b": .33, "plum_e": 0.0, "plum_f": 0.0}         # what each stands on: the towel, the table
# ---- (end of the shapes)

for name, y in LOOSE.items():
    f = FRUIT[name]
    low = min(p[1] for p in f.surface(48, 32)[0])
    f.at = (f.at[0], f.at[1] + y - low, f.at[2])


# ---- skins: pictures wrapped round the fruit, the stalk at the top edge
def cloud(d, k, octaves, seed):
    """noise on a ball, 0..1, with no seam: three flat noises, one across each axis"""
    x, y, z = d[0] * k + 31, d[1] * k + 37, d[2] * k + 41
    s = fbm(x, y, octaves, seed) + fbm(y, z, octaves, seed + 11) + fbm(z, x, octaves, seed + 23)
    return .5 + (s - 1.5) * .62


def stamp(w, h, radius, a, phi, size):
    """the texels within `size` cm of a point of a skin `radius` cm from the middle: (index, distance 0..1)"""
    c, r, dr = (-a / (2 * math.pi)) % 1.0 * w, phi / math.pi * h, size / radius / math.pi * h
    for row in range(max(0, int(r - dr)), min(h, int(r + dr) + 2)):
        dy = (row + .5 - r) / dr
        if abs(dy) >= 1:
            continue
        hc = min(w / 2 - 1, size / (radius * math.sin((row + .5) / h * math.pi)) / (2 * math.pi) * w)
        for col in range(int(math.floor(c - hc)), int(c + hc) + 2):
            d = math.hypot((col + .5 - c) / hc, dy)
            if d < 1:
                yield row * w + col % w, d


def scatter(n, r):
    """n points spread evenly but not regularly over a ball: (a, phi in radians)"""
    step = math.sqrt(4 * math.pi / n)
    for i in range(n):
        y = 1 - 2 * (i + .5) / n
        phi = math.acos(max(-1.0, min(1.0, y))) + r.uniform(-.42, .42) * step
        a = i * 2.399963 + r.uniform(-.42, .42) * step / max(.2, math.sin(phi))
        yield a, min(max(phi, .02), math.pi - .02)


def skin(name, w, h, colour, dots=()):
    """colour(d, a, phi in degrees) for every texel, then dots: (a, phi, size, colour, strength), sizes in radii"""
    pixels = []
    for row in range(h):
        p = (row + .5) / h * math.pi
        for col in range(w):
            a = -(col + .5) / w * 2 * math.pi
            d = (math.sin(p) * math.cos(a), math.cos(p), math.sin(p) * math.sin(a))
            pixels.append(colour(d, a, math.degrees(p)))
    for a, phi, size, c, strength in dots:
        for i, dist in stamp(w, h, 1.0, a, phi, size):
            pixels[i] = mix(pixels[i], c, strength * (1 - dist * dist))
    return png(name, w, h, lambda u, v: pixels[min(h - 1, int((1 - v) * h)) * w + min(w - 1, int(u * w))])


def pits(name, w, h, radius, n, size, deep, seed):
    """a citrus peel's oil pits as a normal map, and where they are"""
    r = random.Random(seed)
    height, where = [0.0] * (w * h), []
    for a, phi in scatter(n, r):
        s = size * r.uniform(.65, 1.3)
        where.append((a, phi, s))
        g = deep * s / size * r.uniform(.6, 1.2)
        for i, d in stamp(w, h, radius, a, phi, s):
            height[i] -= g * (1 - d * d) ** 2

    def normal(u, v):
        row, col = min(h - 1, int((1 - v) * h)), min(w - 1, int(u * w))
        du = 2 * math.pi * radius * max(.03, math.sin((row + .5) / h * math.pi)) / w
        dv = math.pi * radius / h
        x = (height[row * w + (col + 1) % w] - height[row * w + col - 1 + (w if col == 0 else 0)]) / (2 * du)
        y = (height[max(row - 1, 0) * w + col] - height[min(row + 1, h - 1) * w + col]) / (2 * dv)
        x, y = max(-.5, min(.5, x)), max(-.5, min(.5, y))
        k = .5 / math.sqrt(1 + x * x + y * y)
        return (.5 - x * k, .5 - y * k, .5 + k)
    png(name, w, h, normal)
    return where


def apple_skin(name, seed, pale, w=px(1600), h=px(800)):
    """red over yellow: streaks running down from the stalk, a pale side at azimuth `pale`, dots, a green-gold pit"""
    r = random.Random(seed)

    def colour(d, a, phi):
        x, z = math.cos(a), math.sin(a)
        streak = fbm(x * 8 + phi * .012 + 20, z * 8 - phi * .009 + 20, 4, seed)
        fine = value_noise(x * 34 + phi * .05 + 50, z * 34 + 50, seed + 1)
        patch = cloud(d, 1.7, 3, seed + 2)
        red = .74 - .34 * max(0.0, math.cos(a - pale)) * smooth(15, 60, phi) + 1.0 * (patch - .5) + .9 * (streak - .5)
        red += .18 * (fine - .5)
        c = mix((.86, .66, .27), (.84, .33, .15), smooth(.22, .50, red))
        c = mix(c, (.67, .085, .075), smooth(.42, .80, red))
        c = mix(c, (.80, .36, .27), .30 * smooth(.72, .92, fine) * smooth(.30, .55, patch))          # pale fine lines
        c = mix(c, (.62, .55, .18), .85 * smooth(27, 11, phi + 16 * (streak - .5)))
        c = mix(c, (.60, .52, .20), .6 * smooth(158, 172, phi + 14 * (streak - .5)))
        return mix(c, (.33, .23, .10), smooth(9, 3, phi) + smooth(174, 178, phi))
    dots = [(a, p, r.uniform(.008, .017), (.90, .74, .47), r.uniform(.35, .85)) for a, p in scatter(420, r)]
    return skin(name, w, h, colour, dots)


def green_skin(name, seed, w=px(1600), h=px(800)):
    r = random.Random(seed)

    def colour(d, a, phi):
        x, z = math.cos(a), math.sin(a)
        streak = fbm(x * 6 + phi * .01 + 20, z * 6 + 20, 4, seed)
        c = mix((.44, .60, .18), (.60, .70, .30), smooth(.3, .7, cloud(d, 1.5, 3, seed + 1) + .5 * (streak - .5)))
        scuff = smooth(.66, .80, cloud((d[0], d[1] * 3, d[2]), 5, 3, seed + 4))
        c = mix(c, (.60, .60, .40), .45 * scuff)
        c = mix(c, (.50, .43, .22), .7 * smooth(20, 6, phi + 22 * (streak - .5)))
        return mix(c, (.30, .22, .11), smooth(8, 3, phi) + smooth(174, 178, phi))
    dots = [(a, p, r.uniform(.007, .015), (.77, .82, .56), r.uniform(.3, .8)) for a, p in scatter(480, r)]
    dots += [(a, p, r.uniform(.012, .03), (.34, .27, .13), .8) for a, p in scatter(9, r)]
    return skin(name, w, h, colour, dots)


def citrus_skin(name, where, radius, seed, base, deep, w, h, ends):
    """base colour, a little uneven, deeper in every pit; ends: how the two ends are tinted"""
    r = random.Random(seed)

    def colour(d, a, phi):
        c = mix(base, mix(base, deep, .55), smooth(.30, .72, cloud(d, 1.6, 2, seed)))
        return mix(mix(c, ends[0], .55 * smooth(16, 5, phi)), ends[1], .5 * smooth(168, 178, phi))
    dots = [(a, p, s / radius, deep, .55) for a, p, s in where]
    dots += [(a, p, r.uniform(.010, .028), (.47, .33, .16), r.uniform(.4, .8)) for a, p in scatter(11, r)]
    return skin(name, w, h, colour, dots)


def plum_skin(name, seed, w=px(1200), h=px(600)):
    """dark red under a grey-blue bloom that hands and leaves have rubbed off in patches"""
    r = random.Random(seed)

    def colour(d, a, phi):
        under = mix((.15, .055, .10), (.34, .075, .10), smooth(.52, .82, cloud(d, 1.3, 3, seed)))
        left = cloud(d, 2.2, 4, seed + 1)
        rub = value_noise(d[0] * 5 + d[1] * 17 + 40, d[2] * 6 - d[1] * 3 + 40, seed + 2)             # wiped along
        grain = value_noise(d[0] * 46 + 90, d[1] * 46 + d[2] * 31 + 90, seed + 3)
        cover = smooth(.31, .55, left + .20 * (rub - .5) + .10 * (grain - .5)) * (.80 + .30 * (grain - .5))
        c = mix(under, mix((.36, .385, .55), (.46, .475, .60), smooth(.45, .7, left)), .88 * cover)
        return mix(c, (.36, .25, .15), smooth(7, 3, phi))
    dots = [(a, p, r.uniform(.010, .020), (.52, .36, .34), r.uniform(.2, .5)) for a, p in scatter(260, r)]
    return skin(name, w, h, colour, dots)


later("apple_a.png", apple_skin, 21, 2.6)
later("apple_b.png", apple_skin, 34, 1.0)
later("apple_g.png", green_skin, 47)
later("plum0.png", plum_skin, 61)
later("plum1.png", plum_skin, 75)
where = pits("orange_n.png", 1600, 800, 4.1, 6500, .076, .0105, 5)


def under(c):
    """the pigment (sRGB) that looks like c (sRGB) from outside, through the clear skin over it (`plastic`, index 1.5): of the light the
    pigment sends up, .6 is thrown back down by the skin's inner side and takes the pigment's colour once more. Without this the skin
    deepened the oranges from hue 65 to 47 (CIELAB, measured in the preview of 12-26 against the linen): red, not orange"""
    out = []
    for k in c:
        e = k / 12.92 if k < .04045 else ((k + .055) / 1.055) ** 2.4
        a = e / (.37 + .6 * e)
        out.append(12.92 * a if a < .0031308 else 1.055 * a ** (1 / 2.4) - .055)
    return tuple(out)


# The orange's colour is by eye (CIELAB hue 65), not measured. The one table found, Fattahi et al. 2011 (South West J. Hortic. Biol. Environ. 2(2),
# table 2: Thomson navel, December, L 68, a 8.5, b 75), contradicts itself: it prints hue 77, its own a and b give 84, a yellow
later("orange.png", citrus_skin, where, 4.1, 6, under((.92, .525, .055)), under((.85, .39, .025)), px(1800), px(900),
      (under((.80, .56, .12)), under((.90, .56, .10))))
where = pits("lemon_n.png", 1400, 700, 3.3, 3000, .088, .0100, 7)
# the lemon's colour is measured, as in make_water.py (ripe Eureka, Porras et al. 2015): its mean, and the redder edge of the spread in the pits
later("lemon.png", citrus_skin, where, 3.3, 8, under((.860, .715, .271)), under((.850, .692, .265)), px(1600), px(800),
      (under((.74, .70, .20)), under((.72, .66, .17))))

def coated(roughness, *extra, color=(1, 1, 1)):
    """colour under a clear skin of its own: fruit wax, enamel, varnish, paint (`plastic`, principled.h)"""
    return mat(color, 1, 0, "plastic", "roughness %g" % roughness, *extra)


wax = lambda picture: coated(.28, 'texture_map "%s"' % picture)
peel = lambda kind: coated(.40, 'texture_map "%s.png"' % kind, 'normal_map "%s_n.png"' % kind)
dusty = lambda n: coated(.52, 'texture_map "plum%d.png"' % n)
LOOK = {"orange_c": peel("orange"), "plum_g": dusty(1),
        "apple_a": wax("apple_a.png"), "apple_b": wax("apple_b.png"), "apple_g": wax("apple_g.png"),
        "orange_a": peel("orange"), "orange_b": peel("orange"), "lemon": peel("lemon"),
        "plum_a": dusty(0), "plum_b": dusty(1), "plum_c": dusty(1), "plum_d": dusty(0), "plum_e": dusty(0), "plum_f": dusty(1)}
for name, f in FRUIT.items():
    emit_round(name + ".obj", Mesh().add(*(f.surface(180, 120) if f.kind == "plum" else f.surface(260, 180))), LOOK[name])


# ---- stalks
def stalk(f, points, radii, name, material_, sides=12):
    """points: (height above the pit's floor, bend to one side)"""
    y0 = f.local(0.0, 0.0)[1]
    path = spline([(x, y0 + y, .3 * x * x) for y, x in points], 6)
    rs = [q[0] for q in spline([(q,) for q in radii], 6)]
    verts, tris = pipe(path, rs, sides)
    emit(name, Mesh().add([f.place(p) for p in verts], tris), material_)


bark = patterned((.44, .37, .15), (.27, .19, .09), 2.6, "noise", 12, .15, "tex octaves 4")
dead = patterned((.36, .27, .16), (.20, .14, .085), 4.0, "noise", 6, .08, "tex octaves 4")
stalk(FRUIT["apple_a"], [(-.15, 0), (.7, .02), (1.4, .14), (2.0, .36)], [.17, .145, .15, .22], "stalk_a.obj", bark)
stalk(FRUIT["apple_b"], [(-.15, 0), (.6, -.04), (1.3, -.17), (1.9, -.42)], [.18, .15, .155, .23], "stalk_b.obj", bark)
stalk(FRUIT["apple_g"], [(-.15, 0), (.5, .03), (1.1, .16), (1.6, .38)], [.16, .14, .145, .20], "stalk_g.obj", bark)
stalk(FRUIT["plum_a"], [(-.1, 0), (.18, .01), (.36, .04)], [.13, .10, .12], "stalk_pa.obj", dead)
stalk(FRUIT["plum_f"], [(-.1, 0), (.35, .02), (.8, .10), (1.2, .24)], [.12, .075, .07, .10], "stalk_pf.obj", dead)


def button(f, name, material_):
    """what an orange keeps of its stalk: a small five-cornered plate with a stub on it"""
    y0 = f.local(0.0, 0.0)[1]

    def plate(u, v):
        a, r = -2 * math.pi * u, .43 * v * (1 + .16 * v * math.cos(5 * (2 * math.pi * u)))
        return (r * math.cos(a), y0 - .05 + .16 * math.sqrt(max(0.0, 1 - v ** 3)) + .10 * v * v, r * math.sin(a))
    m = Mesh()
    verts, tris, _ = sheet(plate, 60, 12, flip=True)
    m.add([f.place(p) for p in verts], tris)
    verts, tris = pipe([(0, y0 + .05, 0), (.01, y0 + .19, .01), (.03, y0 + .27, .01)], [.13, .11, .10], 12)
    m.add([f.place(p) for p in verts], tris)
    emit(name, m, material_)


button(FRUIT["orange_a"], "button_a.obj", patterned((.34, .30, .20), (.18, .16, .11), 5, "noise", 6, .1))
button(FRUIT["orange_b"], "button_b.obj", patterned((.46, .52, .25), (.60, .60, .40), 3, "noise", 8, .1))

# ---- the cut half: the peel is an orange's lower half; in it lies the flesh, a closed body whose top is the cut face, its
# segments a little proud of the walls. Light goes into the flesh and comes out again a little further on (`subsurface`)
HALF = Fruit("orange", 4.05, 14, 0, 42, -14, (18.4, 4.41, 3.42))
CUTS = [k * 36 + rng.uniform(-4.5, 4.5) for k in range(10)]
WALLS = [math.radians(c) for c in CUTS] + [math.radians(CUTS[0] + 360)]
PITH, PEEL = (.95, .895, .72), (.90, .50, .06)


def cut(q, a):
    """the cut face, q of the way out from the middle toward a: (colour, height in cm)"""
    a = (a - WALLS[0]) % (2 * math.pi) + WALLS[0]
    k = min(9, bisect.bisect_right(WALLS, a) - 1)
    a0, a1 = WALLS[k], WALLS[k + 1]
    mid = (a0 + a1) / 2
    ca, sa = math.cos(a), math.sin(a)
    wander = value_noise(ca * 9 + 20, sa * 9 + 20, 3) - .5
    # how far into the flesh this is, in radii: from the walls between the segments, the white rind and the core
    side = min(a - a0, a1 - a) * q - (.0065 + .006 * value_noise(q * 9, k * 3.1 + (a > mid), 8))
    corner = max(0.0, abs((a - a0) / (a1 - a0) - .5) * 2 - .55) / .45
    rim = .850 + .014 * wander - .070 * corner ** 2.6 - q
    core = q - (.115 + .11 * (value_noise(ca * 3.5 + 7, sa * 3.5 + 7, 5) - .3))
    inside = smooth(-.004, .009, min(side, rim, core))
    # juice sacs: long drops pointing to the middle, shorter near the rind
    along, across = q * 5.2, (a - mid) * (5 + 26 * q)
    warp = value_noise(along * 1.3 + k * 7, across * .6, 12)
    sac = value_noise(across + 1.1 * warp + 60, along + .8 * warp + k * 11, 13)
    fine = value_noise(across * 2.7 + 60, along * 1.8 + k * 5, 14)
    flesh = mix((.93, .565, .10), (.86, .41, .03), smooth(.25, .85, sac))
    flesh = mix(flesh, (.97, .75, .33), .55 * smooth(.80, .95, fine) * smooth(.2, .5, q))            # pale sac skins
    flesh = mix(flesh, (.95, .67, .22), .5 * smooth(.05, .0, min(side, rim, core)))
    white = mix(PITH, (.93, .83, .58), smooth(.35, .8, fbm(ca * q * 14 + 30, sa * q * 14 + 30, 3, 6)))
    c = mix(white, flesh, inside)
    c = mix(c, PEEL, smooth(.950, .966, q + .008 * wander))
    h = .035 * inside * (.4 + 1.1 * abs(sac - .5) * 2 + .35 * fine) - .02 * inside
    h += .012 * fbm(ca * q * 20 + 30, sa * q * 20 + 30, 2, 9) * (1 - inside)
    return c, h * smooth(1.0, .95, q)


FACE = 1100
later("cut.png", png, FACE, FACE, lambda u, v: cut(min(1.0, 2.04 * math.hypot(u - .5, v - .5)), math.atan2(v - .5, u - .5))[0])


def face(u, v):
    a, q = 2 * math.pi * u, v ** .85
    x, _, z = HALF.local(a, 90)
    return (x * q, cut(q, a)[1], z * q)


low = min(p[1] for p in HALF.surface(60, 24, 90.0)[0])
HALF.at = (HALF.at[0], HALF.at[1] + .34 - low, HALF.at[2])
emit_round("half_peel.obj", Mesh().add(*HALF.surface(260, 90, 90.0)), peel("orange"))


def inside(u, v):
    """the flesh's underside, just within the peel; it starts at the edge of the cut face"""
    return mul(HALF.local(2 * math.pi * u, 90 + 90 * v), 1 - .016 * smooth(0, .05, v))


verts, tris, uvs = sheet(face, 640, 130)
uvs = [(.5 + (v ** .85) / 2.04 * math.cos(2 * math.pi * u), .5 + (v ** .85) / 2.04 * math.sin(2 * math.pi * u)) for u, v in uvs]
m = Mesh().add([HALF.place(p) for p in verts], tris, uvs)
verts, tris, uvs = sheet(inside, 640, 20)
m.add([HALF.place(p) for p in verts], tris, [(.5 + .92 / 2.04 * math.cos(2 * math.pi * u), .5 + .92 / 2.04 * math.sin(2 * math.pi * u))
                                             for u, v in uvs])                  # white rind all the way round
emit_round("half_cut.obj", m, mat((1, 1, 1), 500, .9, 'texture_map "cut.png"', "subsurface 1 .55 .2  .14  1.0"))

# ---- the bowl: white enamel on steel, the rolled rim blue, chipped to the dark iron in a few places
enamel = coated(.12, color=(.90, .895, .865))
m = Mesh()
for profile in ([(0, .45), (6.1, .45), (6.35, .02), (6.75, 0), (7.05, .35), (9.7, 1.40), (12.1, 3.55), (13.6, 6.1), (14.15, 7.62)],
                [(13.98, 7.62), (13.42, 6.15), (11.92, 3.68), (9.6, 1.58), (7.0, .62), (3.5, .58), (0, .58)]):
    verts, tris, _ = revolve(spline(profile, 8), 220)
    m.add(verts, tris, move=BOWL)
emit("bowl.obj", m, enamel)


def rim(u, v):
    a, t = -2 * math.pi * u, 2 * math.pi * v
    r = .27 + .004 * math.sin(9 * a)
    return add(BOWL, ((14.22 + r * math.cos(t)) * math.cos(a), 7.80 + r * math.sin(t), (14.22 + r * math.cos(t)) * math.sin(a)))


CHIPS = [(rng.random(), rng.uniform(.0, .45), rng.uniform(.0012, .0035)) for _ in range(9)]
CHIPS.append((.80, .2, .0045))                  # this one shows, in front


def rim_paint(u, v):
    c = mix((.105, .205, .49), (.13, .25, .55), value_noise(u * 40, v * 3, 4))
    for cu, cv, size in CHIPS:
        d = math.hypot((u - cu) / size, (v - cv) / (size * 44)) + .5 * (value_noise(u * 1400, v * 24, 5) - .5)
        c = mix(c, (.085, .07, .065), smooth(1.15, .9, d))
    return c


png("rim.png", 2400, 48, rim_paint)
verts, tris, uvs = sheet(rim, 420, 18)
emit_round("rim.obj", Mesh().add(verts, tris, uvs), coated(.12, 'texture_map "rim.png"'))

# ---- the towel: linen with blue stripes, folded in two, its folds not yet gone, lying a little askew
TW, TD, TURN, TAT = 34.0, 46.0, -13.0, (24.5, 0.0, 1.5)
flat_spots = [(rotate(sub(p, TAT), 0, -TURN, 0), r) for p, r in ((FRUIT["orange_b"].at, 5.0), (HALF.at, 5.5))]


def towel(u, v, lower):
    x, z = (u - .5) * TW, (v - .5) * TD
    away = min(TW / 2 - abs(x), TD / 2 - abs(z))
    x += .25 * math.sin(z * .21 + 1) + .12 * math.sin(z * .55)
    z += .22 * math.sin(x * .26 + 2)
    calm = min(smooth(r, r + 5, math.hypot(x - p[0], z - p[2])) for p, r in flat_spots)
    puff = .55 * max(0.0, fbm(x * .11 + 9, z * .10 + 9, 3, 15) - .42) + .16 * math.exp(-((x + 1.5 + .04 * z) / .55) ** 2)
    puff += .22 * math.exp(-((z - 9 + .25 * x) / .8) ** 2) * smooth(2, -12, x) + .13 * math.exp(-((z + 11) / .6) ** 2)
    edge = math.sqrt(max(0.0, 1 - (1 - min(1.0, away / .16)) ** 2))
    if lower:                                   # the under layer looks out a little at the front and the left; its stripes run on in line with
        out = .39 * smooth(1.8, 0, u * TW)      # the upper one's (the whole layer used to lie .3 to the left: at the front they jumped)
        return (x - out, .17 * edge + .004, z * 1.010 + .15)
    return (x, .17 + .17 * edge + puff * calm * smooth(0, 2.5, away), z)


def linen(u, v):
    x = u * TW
    weave = .93 + .08 * value_noise(u * 620, v * 60, 1) + .07 * value_noise(u * 60, v * 820, 2)
    c = mix((.86, .835, .77), (.80, .77, .69), fbm(u * 5, v * 6, 2, 3))
    wave = .03 * math.sin(v * 31)
    for lo, hi in ((2.2, 2.6), (3.2, 5.6), (6.2, 6.6), (27.4, 27.8), (28.4, 30.8), (31.4, 31.8)):
        c = mix(c, (.17, .27, .50), smooth(lo - .03, lo + .03, x + wave) * smooth(hi + .03, hi - .03, x + wave))
    hem = 1 - .16 * smooth(.09, .03, abs(min(v, 1 - v) * TD - 1.1))
    return mul(c, weave * hem)


later("linen.png", png, px(2200), px(2600), linen)
m = Mesh()
for lower in (True, False):
    verts, tris, uvs = sheet(lambda u, v: towel(u, v, lower), 240, 310, flip=True)
    m.add(verts, tris, uvs, turn=(0, TURN, 0), move=TAT)
emit("towel.obj", m, mat((1, 1, 1), 1, 0, 'texture_map "linen.png"', "sheen 0.2"))

# ---- the table: six scrubbed pine planks, waxed once, with knots, knife marks and the ring of a wet cup
X0, X1, Z0, Z1, WIDE = -95.0, 85.0, -43.0, 41.6, 14.1
PX0, PWIDE = -52.0, 108.0                       # the picture of the wood spans what is seen, and repeats beyond
KNOTS = [(-24, -22.3, 1.0), (-31.0, 6.5, .75), (-2.5, 19.5, .8), (36.5, -36, 1.1), (1.5, -36.0, .6), (-39.5, 21.0, .5)]


def pine(u, v):
    x, z = PX0 + PWIDE * u, Z0 + (Z1 - Z0) * v
    k = min(5, int((z - Z0) / WIDE))
    across = (z - Z0) - WIDE * k
    r = random.Random(k * 7 + 5)
    seed, tone, heart = r.randrange(999), r.uniform(.90, 1.07), r.uniform(-4, WIDE + 4)
    ring = math.sqrt((across - heart) ** 2 + (3 + .028 * (x + 50)) ** 2) * .82 + 2.6 * fbm(x * .018, across * .09, 2, seed)
    heartwood = 0.0
    for kx, kz, kr in KNOTS:
        if int((kz - Z0) / WIDE) == k and abs(x - kx) < 14:
            d = math.hypot((x - kx) / 1.25, z - kz) / kr
            ring += 2.2 * math.exp(-(math.hypot((x - kx) / 2.6, z - kz) / (1.7 * kr)) ** 2)
            heartwood = max(heartwood, smooth(1.12, .88, d + .12 * value_noise(x * 3, z * 3, 9)))
    late = ring % 1.0
    late = smooth(.25, .90, late) * smooth(1.0, .93, late)
    c = mix((.755, .615, .435), (.60, .425, .255), late * .8)
    c = mul(c, tone * (.94 + .12 * fbm(x * .06, z * .2, 2, seed + 1)) * (.96 + .07 * value_noise(x * .8, z * 11, seed + 2)))
    c = mix(c, mix((.40, .235, .125), (.27, .15, .08), late), .9 * heartwood)
    c = mix(c, (.52, .43, .33), .22 * smooth(.50, .75, fbm(x * .05 + 3, z * .07 + 3, 3, 77)))   # worn grey
    ringed = math.hypot(x + 25.5, z + 5.0)
    c = mul(c, 1 - .22 * math.exp(-((ringed - 4.1 - .1 * value_noise(x, z, 5)) / .14) ** 2)
            * smooth(.25, .6, value_noise(x * .5 + 9, z * .5 + 9, 6)))
    mark = value_noise(x * .20 + z * .6 + 50, z * 4.6 - x * 1.1 + 90, 31)
    c = mul(c, 1 - .16 * smooth(.95, .995, mark))
    return mul(c, .42 + .58 * smooth(0, .30, min(across, WIDE - across)))


later("table.png", png, px(4000), px(3134), pine)
top = Mesh()
for k in range(6):
    lift = 0 if k in (2, 3, 4) else rng.uniform(-.04, 0)
    verts, tris = rounded_box((X1 - X0, 3.2, WIDE - .13), .24 if k else .5, 4)
    verts = [add(p, ((X0 + X1) / 2, -1.6 + lift, Z0 + WIDE * (k + .5))) for p in verts]
    top.add(verts, tris, [((p[0] - PX0) / PWIDE, (p[2] - Z0) / (Z1 - Z0)) for p in verts])
emit("table.obj", top, coated(.42, 'texture_map "table.png"'))
leg = coated(.5, color=(.68, .53, .36))
body += box((X0 + 5, -12, Z0 + 3), (X1 - 5, -3.1, Z1 - 5), leg)
for x in (X0 + 9, X1 - 9):
    for z in (Z0 + 8, Z1 - 9):
        body += box((x - 3.4, -75, z - 3.4), (x + 3.4, -12, z + 3.4), leg)

# ---- the candles, the same three in all four pictures. The wax is truly translucent: a closed body that light walks through
# (`subsurface`, the renderer's random walk; how far it gets per colour is the showcase candle's, make_sss.py, not measured).
CANDLES = [((-22.0, 0.0, -25.0), 8.0, 1.6, -127, 220),            # foot, height of the wax above it, the side where the lip
           ((-42.0, 0.0, 8.0), 17.0, .7, 200, 72),               # has melted low, which way the ring points, fineness
           ((-28.0, 0.0, 30.0), 13.0, -.4, 150, 72)]
STAND, THICK, SUNK = .5, 1.1, .50               # the socket's floor above the table; the candle's radius; lip to pool
bee = lambda *extra: mat((.95, .92, .80), 80, .25, "subsurface 1 .62 .34  1.0  1.0", *extra)


def candle(height, low, seed, nu):
    """a burnt candle from its foot (y = 0) up over the ragged lip and down into the hollow where the pool lies"""
    runs = [(0.0, 2.95, .17), (.75, height - 2.6, .13)]             # beside the low side, down to where, how wide (radians)
    columns = []
    for i in range(nu):
        a = -2 * math.pi * i / nu
        d = math.atan2(math.sin(a - low), math.cos(a - low))
        ca, sa = math.cos(a), math.sin(a)
        lip = height + .16 * (fbm(ca * 2.2 + 9, sa * 2.2 + 9, 3, seed) - .5) - .27 * math.exp(-(d / .42) ** 2)

        def side(y):
            r = THICK + .012 * (value_noise(a * 3 + 20, y * 1.3, seed + 1) - .5) * math.sin(a / 2) ** 2
            for off, end, wide in runs:
                e = math.atan2(math.sin(d - off), math.cos(d - off)) / wide
                r += .10 * math.exp(-e * e) * smooth(end - .12, end + .25, y) * smooth(lip + .05, lip - .35, y)
                r += .07 * math.exp(-e * e - ((y - end - .22) / .24) ** 2)                  # the drop it ends in
            return r
        n = 34
        points = [(0, 0), (.6, 0), (THICK - .06, 0), (THICK, .06)]
        points += [(side(y), y) for y in (.3 + (lip - .45) * k / n for k in range(n + 1))]
        points += [(THICK - .03, lip - .05), (THICK - .10, lip), (THICK - .18, lip - .05), (.86, min(lip - .11, height - .40)),
                   (.79, height - SUNK - .09), (.50, height - .73), (.15, height - .76), (0, height - .76)]
        columns.append(spline(points, 4))
    return sheet(lambda u, v: (lambda q: (q[0] * math.cos(-2 * math.pi * u), q[1], q[0] * math.sin(-2 * math.pi * u)))(
        columns[round(u * nu) % nu][round(v * (len(columns[0]) - 1))]), nu, len(columns[0]) - 1, wrap_u=True)


wicks, tips, pools, sticks, rings = Mesh(), Mesh(), Mesh(), Mesh(), Mesh()
for k, (foot, height, low, yaw, nu) in enumerate(CANDLES):
    at = add(foot, (0, STAND, 0))
    emit("candle_%d.obj" % k, Mesh().add(*candle(height, low, 40 + 7 * k, nu), move=at), bee())
    top = height - SUNK                         # the pool: flat, creeping up a little where it wets the wall
    verts, tris, _ = revolve(spline([(0, top - .32), (.50, top - .28), (.80, top - .13), (.885, top + .025), (.83, top + .008),
                                     (.70, top), (.35, top), (0, top)], 5), 90)
    pools.add(verts, tris, move=at)
    lean = low + 1.2                            # the wick curls over, its end a little thicker and ragged
    path = spline([(out * math.cos(lean), top + y, out * math.sin(lean)) for out, y in
                   ((0, -.35), (.01, .10), (.03, .42), (.10, .68), (.24, .82), (.33, .80))], 5)
    thick = [(.085 if i < 14 else .10) * (1 + .5 * (value_noise(i * .9, k * 5.0, 3) - .5)) for i in range(len(path))]
    for m, part in ((wicks, slice(0, -5)), (tips, slice(-6, None))):       # its last millimetre glows while it burns
        m.add(*pipe(path[part], thick[part], 12), move=at)
    for profile in ([(0, .25), (4.6, .25), (4.9, .02), (5.2, 0), (5.5, .22), (6.5, 1.10), (6.95, 1.72)],
                    [(6.85, 1.74), (6.38, 1.16), (5.35, .46), (4.7, .34), (1.80, .34), (1.54, .46), (1.42, .75), (1.40, 2.0),
                     (1.41, 2.85), (1.52, 3.02), (1.44, 3.12), (1.30, 3.05), (1.21, 2.80), (1.20, 1.6), (1.20, .50)],
                    [(1.20, .50), (.6, .50), (0, .50)]):
        verts, tris, _ = revolve(spline(profile, 4), 110)
        sticks.add(verts, tris, move=foot)
    verts, tris, _ = sheet(lambda u, v: ((6.95 + .17 * math.cos(2 * math.pi * v)) * math.cos(2 * math.pi * u),
                                         1.80 + .17 * math.sin(2 * math.pi * v),
                                         (6.95 + .17 * math.cos(2 * math.pi * v)) * math.sin(2 * math.pi * u)),
                           160, 14, wrap_u=True, flip=True)
    rings.add(verts, tris, move=foot)
    ring = [(8.32 + 1.30 * math.cos(q), 1.95 + 1.30 * math.sin(q), 0) for q in (2 * math.pi * i / 48 for i in range(49))]
    rings.add(*pipe(ring, .23, 14), turn=(0, yaw, 0), move=foot)
char = lambda *extra: mat((.10, .09, .085), 8, .1, *extra)
emit("wicks.obj", wicks, char())
emit("sticks.obj", sticks, enamel)
emit("stick_rims.obj", rings, coated(.12, color=(.115, .22, .51)))
count += len(pools.tris) + len(tips.tris)
pools, tips = pools.write("pools.obj"), tips.write("wick_tips.obj")
SET = mesh(pools, bee()) + mesh(tips, char())   # gone hard again: the same wax
# melted wax is as clear as oil: a true liquid, its index 1.43, and the light wax under it shows through
MELTED = mesh(pools, mat((0, 0, 0), 300, 0, "refract_index 1.43", "refract_extinct 0.98 0.97 0.93")) + mesh(tips, char(ember(100)))

# ---- the kitchen: painted boards behind the table, the window wall on the left, and the rest, for the light it gives back
LEFT, RIGHT, WALL, FRONT, FLOOR, CEILING = -130.0, 170.0, -44.0, 260.0, -75.0, 165.0
duck = patterned((.60, .70, .715), (.545, .655, .675), .35, "noise", 1, 0, "tex octaves 6", "plastic", "roughness 0.42")
cream = patterned((.86, .84, .775), (.81, .785, .71), .30, "noise", 1, 0, "tex octaves 6", "plastic", "roughness 0.65")
gloss = coated(.18, color=(.885, .875, .835))
line, x = [], LEFT
while x < RIGHT:                                # tongue and groove, a V between every two boards
    wide = 8.6 + rng.uniform(-.05, .05)
    lift = rng.uniform(-.05, .05)
    line += [(x, -.42), (x + .10, -.38), (x + .42, lift - .03), (x + .62, lift), (x + wide - .62, lift), (x + wide - .42, lift - .03),
             (x + wide - .10, -.38)]
    x += wide
m = Mesh()
for (xa, za), (xb, zb) in zip(line, line[1:]):
    m.add([(xa, FLOOR, WALL + za), (xb, FLOOR, WALL + zb), (xb, CEILING, WALL + zb), (xa, CEILING, WALL + za)], [(0, 1, 2), (0, 2, 3)])
emit("boards.obj", m, duck, False)
body += box((LEFT, FLOOR, WALL - 3), (RIGHT + 5, CEILING, WALL - .5), cream)

WZ0, WZ1, WY0, WY1, OUT = -20.0, 100.0, 12.0, 150.0, -148.0      # the window's opening, and the wall's outer face
body += box((OUT, FLOOR, WALL - 3), (LEFT, CEILING, WZ0), cream) + box((OUT, FLOOR, WZ1), (LEFT, CEILING, FRONT), cream)
body += box((OUT, FLOOR, WZ0), (LEFT, WY0, WZ1), cream) + box((OUT, WY1, WZ0), (LEFT, CEILING, WZ1), cream)
body += box((OUT + 1, WY0, WZ0), (LEFT + 3, WY0 + 1.5, WZ1), gloss)                              # the sill
F0, F1 = -144.0, -139.0                         # the frame: a border, and a bar under the top light
body += box((F0, WY0 + 1.5, WZ0), (F1, WY1, WZ0 + 5), gloss) + box((F0, WY0 + 1.5, WZ1 - 5), (F1, WY1, WZ1), gloss)
body += box((F0, WY0 + 1.5, WZ0 + 5), (F1, WY0 + 6.5, WZ1 - 5), gloss) + box((F0, WY1 - 5, WZ0 + 5), (F1, WY1, WZ1 - 5), gloss)
body += box((F0, 124, WZ0 + 5), (F1, 129, WZ1 - 5), gloss)
pane = mat((0, 0, 0), 300, 0, "refract_index 1.52", "refract_extinct 1 1 1", "thin_walled on")    # single glazing
for y0, y1 in ((WY0 + 6.5, 124), (129, WY1 - 5)):
    x = (F0 + F1) / 2
    body += quad([(x, y0, WZ0 + 5), (x, y1, WZ0 + 5), (x, y1, WZ1 - 5), (x, y0, WZ1 - 5)], (1, 0, 0), pane)
body += quad([(RIGHT, FLOOR, WALL), (RIGHT, FLOOR, FRONT), (RIGHT, CEILING, FRONT), (RIGHT, CEILING, WALL)], (-1, 0, 0), cream)
body += quad([(LEFT, FLOOR, FRONT), (RIGHT, FLOOR, FRONT), (RIGHT, CEILING, FRONT), (LEFT, CEILING, FRONT)], (0, 0, -1), cream)
body += quad([(LEFT, CEILING, WALL), (RIGHT, CEILING, WALL), (RIGHT, CEILING, FRONT), (LEFT, CEILING, FRONT)], (0, -1, 0),
             mat((.90, .895, .875)))
body += quad([(LEFT, FLOOR, WALL), (RIGHT, FLOOR, WALL), (RIGHT, FLOOR, FRONT), (LEFT, FLOOR, FRONT)], (0, 1, 0),
             patterned((.55, .40, .27), (.44, .31, .20), .15, "wood", 1, 0, "tex axis x", "plastic", "roughness 0.5"))
batten = (-35.0, 157.4, 35.0)                   # the tube's fitting, on the ceiling in all four pictures
body += box((batten[0] - 6.4, batten[1] + .3, batten[2] - 61), (batten[0] + 6.4, CEILING, batten[2] + 61), gloss)

# ---- the camera
eye = (14.0, 45.0, 78.0)
coi = (1.2, 4.0, -2.5)

# ---- the light. One unit of radiance here is 100 cd/m2. LUMA: how bright the renderer's spectrum looks for `color 1`
# (the luminance of spectral.h's rgbOf(), worked out from its tables), so that a lamp gets the candelas it is meant to have.
LUMA = {"daylight": 1.0, "fluorescent": 1.969, "sodium": 2.6278}
METRE = 100.0


def lit(spectrum, position, candela, normal=None, size=None, radius=0, samples=4):
    """a lamp of so many candelas (straight ahead, for a panel)"""
    c = candela / (100 * math.pi * LUMA[spectrum])             # what a white card one metre off would send back
    text = lamp(position, radius, (c, c, c), METRE, normal=normal, size=size, samples=16 if size else samples)
    return text.replace("      color ", "      spectrum %s\n      color " % spectrum)


def meter(position, candela, normal=None, size=None, at=(0.0, 5.0, 0.0), k=8):
    """lux on a photographer's incident-light meter at the bowl, its white dome toward the eye"""
    dome, total = unit(sub(eye, at)), 0.0
    if size:                                    # as the renderer lays a panel out: size[0] level, size[1] across it
        ref = (0, 1, 0) if abs(normal[1]) < .9 else (1, 0, 0)
        e = unit(cross(ref, normal))
        g = cross(normal, e)
        points = [add(position, add(mul(e, ((i + .5) / k - .5) * size[0]), mul(g, ((j + .5) / k - .5) * size[1])))
                  for i in range(k) for j in range(k)]
    else:
        points = [position]
    for p in points:
        w = sub(p, at)
        d = math.sqrt(sum(c * c for c in w))
        w = mul(w, 1 / d)
        ahead = max(0.0, -sum(w[i] * normal[i] for i in range(3))) if size else 1.0
        total += candela / len(points) * ahead * (1 + sum(w[i] * dome[i] for i in range(3))) / 2 / (d / METRE) ** 2
    return total


def room(lumens):
    """lux that the walls send back: the integrating-sphere rule for 53 m2 of walls that return half the light"""
    return lumens * .5 / (53 * (1 - .5))


SKY_AT, SKY_SIZE = (OUT - .5, (WY0 + WY1) / 2, (WZ0 + WZ1) / 2), (WZ1 - WZ0, WY1 - WY0)
sky_cd = 3000 * SKY_SIZE[0] * SKY_SIZE[1] / METRE ** 2
PANE = .91                                      # what one pane of window glass lets through, at these slants


FLAMES = [add(foot, (0, STAND + height - SUNK, 0)) for foot, height, *_ in CANDLES]       # each over its molten wax
AIM = (2.0, 3.0, 2.0)
STREET = (-750.6, 451.0, 272.9)                 # 9.2 m from the table, its lantern 5.3 m above the kitchen floor
street_way = unit(sub(AIM, STREET))
through = 500 / 9.2 ** 2 * street_way[0] * 1.10 * 1.05 * PANE   # lumens that come in at the lower pane

SCENES = {
    "daylight": ("an overcast sky in the window", "daylight", [dict(position=SKY_AT, candela=sky_cd, normal=(1, 0, 0), size=SKY_SIZE)],
                 math.pi * sky_cd * .8 * PANE, PANE, SET),
    "candle": ("three candles on the table", None,              # no lamps: these places are only for the meter
               [dict(position=add(p, (0, FLAME_MIDDLE, 0)), candela=FLAME_CD) for p in FLAMES],
               3 * 4 * math.pi * FLAME_CD, 1, MELTED + "".join(flame(p, 1, 100, spectral=True) for p in FLAMES)),
    "fluorescent": ("a fluorescent tube on the ceiling", "fluorescent",
                    [dict(position=batten, candela=2600 / math.pi, normal=(0, -1, 0), size=(120.0, 12.0))], 2600, 1, SET),
    "sodium": ("a low-pressure sodium street lamp outside the window", "sodium",
               [dict(position=STREET, candela=500.0, normal=street_way, size=(45.0, 17.0))], through, PANE, SET),
}
paint_all()
CARD = 1.654                                    # how bright a white card comes out: mid grey is .18. (It was .95; daylight looked like dusk, so
                                                # .8 stops more: for all four lamps)
TRIM = {"fluorescent": -.5, "sodium": -1.0}      # stops, by eye: so the lamp and the camera's exposure change, not the lamp alone
for name, (what, spectrum, lamps, lumens, glass, more) in SCENES.items():
    lux = glass * sum(meter(l["position"], l["candela"], l.get("normal"), l.get("size")) for l in lamps) + room(lumens)
    stops = math.log2(CARD / (lux / (100 * math.pi))) + TRIM.get(name, 0) + float(os.environ.get("EXPOSURE", "0"))
    print("%-12s %8.2f lux at the bowl, exposure %.2f" % (name, lux, stops))
    scene("fruit_%s.ray" % name,
          [t.replace("fruit.ray", "fruit_%s.ray" % name) for t in head("fruit", "A bowl of fruit lit by %s alone." % what)]
          + ["Four scenes share these meshes; only the lamp, the exposure and the candles (lit or not) differ.",
             "Here the meter reads %.3g lux. The white balance stays at daylight." % lux]
          + ([] if spectrum else ["The flames are the only light, %g candela each, by wavelength." % FLAME_CD]),
          ["integrator path", "max_bounces -1", "clamp_indirect 0", "tonemap agx", "exposure %.3f" % stops, "texture_filter off"]
          + ([] if spectrum else ["glow_along_ray on", "aim_at_glow on"]),
          "".join(lit(spectrum, **l) for l in lamps if spectrum) + body + more,
          view(eye, coi, 57.0, 1.5, (0, 1, 0), .22, math.dist(eye, (0, 6, 1)), "lens_model thin"))
print("triangles", count)

# Where things land (fractions from the top left, worked out from eye, coi and width above; the picture is 57 cm wide at
# the bowl):
#   bowl        rim from (.15, .34) to (.64, .38), its far edge at (.44, .23), its near edge at (.33, .53); foot at (.37, .62)
#   in the bowl top apple (.33, .28) to (.46, .46), its stalk pit at (.38, .35); green apple (.28, .30) to (.40, .48);
#               left orange (.21, .35) to (.34, .56); lemon (.29, .45) to (.46, .60), the bowl's edge hides its underside;
#               right apple (.44, .37) to (.56, .55); back orange (.40, .28) to (.52, .47); plums at (.24, .40), (.28, .52),
#               (.46, .43), (.49, .54) and (.55, .39)
#   whole orange on the towel  (.78, .40) to (.93, .62), its button at (.88, .47)
#   cut half                   (.73, .50) to (.89, .72), touching the whole orange behind it
#   loose plums                (.08, .65) to (.17, .77) and (.15, .71) to (.24, .83)
#   towel       corners (.72, .38), (.46, .94), the other two outside on the right and below
#   table       its back edge from (.09, .19) to (.56, .23) and on to the right; painted boards above it
#   candle      behind the bowl on the left: its pan (.14, .29) to (.33, .38), partly behind the bowl's rim, the ring at
#               (.11, .35), the wax (.23, .27) up to (.224, .166), the flame from (.224, .169) up to (.220, .089)
#   lamps       all others outside: the window and the other two candles to the left, the tube overhead. They show only
#               as shines on the fruit and the enamel.
#   the street lamp's light comes through the lower pane and covers all of the table that is seen; on the boards behind it
#               ends 20 cm up at x = 35, so the top right corner may darken a little.
