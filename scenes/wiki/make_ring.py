#!/usr/bin/env python3
"""A gold ring standing in the gutter of an open book under one bare bulb: the reflected caustic (wiki: Caustics).
Units of one centimetre. The ring stands at the origin, the table top is y = -0.42, the floor 75 below it.

The lamp: a clear 60 W incandescent bulb, bare, in a small wooden table lamp behind the book. Its filament hangs where the
middle of the old glowing ball was: 40 cm from the ring, 34 degrees up. It is the only light. The room is closed, it is
evening and the curtain is drawn (the window behind the curtain is not built).
  bulb      55 across, 94 mm long, 710 lm, 230 V, E27: Osram's catalogue for CLASSIC A CL 60, as quoted by a web search
            (its page did not open here); 2700 K: retailers of the same lamp. The outline between those sizes is estimated
  filament  a coil of a coil. A GE 60 W, 120 V one is 53 cm of .046 mm wire wound twice, to 2 cm ("Basic physics of the
            incandescent lamp", as quoted by a web search). Here 2.5 cm long, .75 mm thick, a little bowed: estimated
  glass     .5 mm thick, index 1.52: usual values, not measured
The room, table and lamp stand have common sizes, not measured.

How much light. 710 lm leave the bulb (the filament gives 3 % more, which cap, stem and wires take: an estimate). A thin
glowing rod sends lumens / pi^2 = 72 cd square to its length; toward the ring this bowed one sends 69.
    a white card at the ring, facing the bulb              69 / .40^2          = 431 lux
    on the page, which it meets at 56 degrees off square   431 x .557          = 240 lux
    from the room: 75 m2 that return about 42 %            710 x .42 / (75 x .58) = 7 lux
    together                                                                     247 lux
A white card there has 247 / pi = 79 cd/m2 = .79 units (UNIT). The old picture showed it at .82; exposure 0.1 gives .84.

What carries the caustic (lamp, ring, page, eye), read in the renderer's source:
  lamp paths (lamp_paths.cc). They start on the filament, pass the bulb's two glass faces, are mirrored by the ring and are
      joined to the camera from the page. A third of them is aimed at the ring. This is the method, with GLASS=solid,
      the default
  not the caustics solver (path.cc, buildMnee): it counts `begin_light` lamps only, and a filament is an `emission` mesh;
      with a lamp it could reach, its last leg to the lamp is stopped by any glass (mneeDirect: occluded())
  not photons: `caustics photons` would switch the lamp paths off
The page's plain light comes the same way, for a light sample cannot pass a solid glass wall: so expect even, fine
grain on the page away from the ring (by count some 14 lamp paths a pixel at 1024 samples, so about a quarter), and
little at the ring, where the aimed third falls; no lone dots.
GLASS=thin makes the bulb a `thin_walled` sheet. Light samples pass that, so the page is clean, but where lamp paths end
at a sheet (lampGlass) the caustic is left to lucky bounces: bright dots.

The colour is that of 2700 K. The picture is DEVELOPED for a camera set to 3200 K (its lamp-light setting), so that paper reads as
warm paper: the renderer has no white balance yet, so this is done on the linear picture, a Bradford transform from 3200 K to
6504 K before the tone curve. For trying out, from the environment: EXPOSURE, GLASS.

THIS SCENE NEEDS COMMIT 05ae1c38 and `--second-look on --lamp-learn all` for its cleanest picture. This version has no
--second-look: drawn with it, the page beside the ring keeps coloured dots."""
import subprocess
from common import *

GUTTER_Y = .2


def page_y(x):
    a = abs(x)
    return GUTTER_Y + 1.2 * (1 - math.exp(-a / 1.2)) - .35 * smooth(3, 14, a)


# Jane Austen, Pride and Prejudice (1813), chapter 1; public domain
STORY = [
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
    "However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered as the rightful property of some one or other of their daughters.",
    "\u201cMy dear Mr. Bennet,\u201d said his lady to him one day, \u201chave you heard that Netherfield Park is let at last?\u201d",
    "Mr. Bennet replied that he had not.",
    "\u201cBut it is,\u201d returned she; \u201cfor Mrs. Long has just been here, and she told me all about it.\u201d",
    "Mr. Bennet made no answer.",
    "\u201cDo not you want to know who has taken it?\u201d cried his wife impatiently.",
    "\u201cYou want to tell me, and I have no objection to hearing it.\u201d",
    "This was invitation enough.",
    "\u201cWhy, my dear, you must know, Mrs. Long says that Netherfield is taken by a young man of large fortune from the north of England; that he came down on Monday in a chaise and four to see the place, and was so much delighted with it, that he agreed with Mr. Morris immediately; that he is to take possession before Michaelmas, and some of his servants are to be in the house by the end of next week.\u201d",
    "\u201cWhat is his name?\u201d",
    "\u201cBingley.\u201d",
    "\u201cIs he married or single?\u201d",
    "\u201cOh! Single, my dear, to be sure! A single man of large fortune; four or five thousand a year. What a fine thing for our girls!\u201d",
    "\u201cHow so? How can it affect them?\u201d",
    "\u201cMy dear Mr. Bennet,\u201d replied his wife, \u201chow can you be so tiresome! You must know that I am thinking of his marrying one of them.\u201d",
    "\u201cIs that his design in settling here?\u201d",
    "\u201cDesign! Nonsense, how can you talk so! But it is very likely that he may fall in love with one of them, and therefore you must visit him as soon as he comes.\u201d",
    "\u201cI see no occasion for that. You and the girls may go, or you may send them by themselves, which perhaps will be still better, for as you are as handsome as any of them, Mr. Bingley may like you the best of the party.\u201d",
    "\u201cMy dear, you flatter me. I certainly have had my share of beauty, but I do not pretend to be anything extraordinary now. When a woman has five grown-up daughters, she ought to give over thinking of her own beauty.\u201d",
    "\u201cIn such cases, a woman has not often much beauty to think of.\u201d",
    "\u201cBut, my dear, you must indeed go and see Mr. Bingley when he comes into the neighbourhood.\u201d",
    "\u201cIt is more than I engage for, I assure you.\u201d",
    "\u201cBut consider your daughters. Only think what an establishment it would be for one of them. Sir William and Lady Lucas are determined to go, merely on that account, for in general, you know, they visit no newcomers. Indeed you must go, for it will be impossible for us to visit him if you do not.\u201d",
    "\u201cYou are over-scrupulous, surely. I dare say Mr. Bingley will be very glad to see you; and I will send a few lines by you to assure him of my hearty consent to his marrying whichever he chooses of the girls; though I must throw in a good word for my little Lizzy.\u201d",
]
SCALE = 2 if FINE else 1                        # a final shows some 185 pixels to a centimetre of page
PW, PH, SIZE, LEAD, SIDE, TOP = (SCALE * q for q in (2100, 3150, 68, 88, 190, 260))     # 14 x 21 cm, 300 px a centimetre
FONT = next(f for f in (os.environ.get("FONT_DIR", ".") + "/LiberationSerif-Regular.ttf",
                        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                        "/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Regular.ttf") if os.path.exists(f))


def set_pages():
    """the story as justified lines, [[(x, y, word)], ...] for two pages"""
    words = sorted({w for para in STORY for w in para.split()})
    cmd = ["magick", "-font", FONT, "-pointsize", str(SIZE)] + ["label:" + w for w in words + ["a a", "aa"]]
    widths = [int(w) for w in subprocess.check_output(cmd + ["-format", "%w\\n", "info:"]).split()]
    wide, space = dict(zip(words, widths)), widths[-2] - widths[-1]
    lines = []
    for para in STORY:
        line, used, indent = [], 0, 90 * SCALE
        for w in para.split():
            if line and indent + used + space * len(line) + wide[w] > PW - 2 * SIDE:
                lines.append((indent, line, True))
                line, used, indent = [], 0, 0
            line.append(w)
            used += wide[w]
        lines.append((indent, line, False))
    pages, each = [[], []], (PH - 2 * TOP) // LEAD
    for n, (indent, line, full) in enumerate(lines[:2 * each]):
        x, y = SIDE + indent, TOP + (n % each + 1) * LEAD
        gap = (PW - 2 * SIDE - indent - sum(wide[w] for w in line)) / (len(line) - 1) if full and len(line) > 1 else space
        for w in line:
            pages[n // each].append((round(x), y, w))
            x += wide[w] + gap
    return pages


def printed_page(name, seed, words, number):
    def paper(u, v):
        tone = value_noise(u * 14, v * 21, seed)
        fibre = value_noise(u * 420, v * 630, seed + 7)
        return [c * (.93 + .09 * tone + .05 * fibre) for c in (.80, .74, .60)]
    png("blank.png", PW // 2, PH // 2, paper)
    cmd = ["magick", os.path.join(HERE, own("blank.png")), "-resize", "%dx%d!" % (PW, PH), "-font", FONT, "-fill",
           "#241c13", "-pointsize", str(SIZE)]
    for x, y, w in words:
        cmd += ["-annotate", "+%d+%d" % (x, y), w]
    head_ = "PRIDE AND PREJUDICE" if number % 2 == 0 else "CHAPTER I"
    cmd += ["-pointsize", str(46 * SCALE), "-gravity", "north", "-annotate", "+0+%d" % (120 * SCALE), head_, "-gravity", "south",
            "-annotate", "+0+%d" % (110 * SCALE), str(number), "-strip", os.path.join(HERE, own(name))]
    subprocess.check_call(cmd)
    return name


def edges(name):
    def shade(u, v):
        t = value_noise(u * 6, v * 90, 3) - .5
        return [c + t * .22 for c in (.66, .58, .42)]
    return png(name, 256, 512, shade)


body = ""
cover = patterned((.13, .025, .018), (.075, .014, .012), 3.0, "noise", 30, .03)
PAGES = set_pages()
for side in (-1, 1):
    printed_page("page%d.png" % (side > 0), 5 + side, PAGES[side > 0], 4 + (side > 0))
    m = Mesh()

    def top(u, v, side=side):
        # u runs from the left of the page to the right, whichever page it is
        x = u * 14.0 if side > 0 else -14.0 + u * 14.0
        z = 10.5 - v * 21.0
        return (x, page_y(x) + .025 * (fbm(x * .7, z * .7, 3, 9) - .5), z)

    verts, tris, uvs = sheet(top, 180, 120)
    m.add(verts, tris, uvs)
    body += mesh(m.write("page%d.obj" % (side > 0)),
                 mat((1, 1, 1), 8, .0, 'texture_map "page%d.png"' % (side > 0)))

    # the block of pages under it, seen on its front, back and outer edges
    block = Mesh()
    for z in (-10.5, 10.5):
        def wall(u, v, z=z, side=side):
            x = side * u * 14.0
            return (x, .05 + (page_y(x) - .05) * v, z)
        verts, tris, uvs = sheet(wall, 90, 4, flip=(side * (1 if z > 0 else -1)) < 0)
        block.add(verts, tris, uvs)

    def outer(u, v, side=side):
        return (side * 14.0, .05 + (page_y(14) - .05) * v, side * (10.5 - u * 21.0))
    verts, tris, uvs = sheet(outer, 8, 4)
    block.add(verts, tris, uvs)
    edges("edges.png")
    body += mesh(block.write("block%d.obj" % (side > 0)), mat((1, 1, 1), 8, 0, 'texture_map "edges.png"'))

verts, tris = rounded_box((29.4, .45, 22.2), .18)
m = Mesh().add(verts, tris, move=(0, -.19, 0))
body += mesh(m.write("cover.obj"), cover)

# the table
oak = patterned((.20, .115, .055), (.085, .045, .022), .22, "wood", 60, .04, "tex rings 4", "tex axis x", "tex turbulence 1.4")
FLOOR = -75.42
body += box((-60, -3, -45), (60, -.42, 35), oak)
body += box((-54, -11, -39), (54, -3, 29), oak)
for x in (-54, 54):
    for z in (-39, 29):
        body += box((x - 3, FLOOR, z - 3), (x + 3, -3, z + 3), oak)

# the ring: a flat band with rounded edges, 2 cm across
R0, R1, H0, E = .90, 1.04, .44, .055


def band():
    """the band's cross-section, rounded at all four corners"""
    pts = []
    for cr, cy, a0 in ((R1 - E, E, -90), (R1 - E, H0 - E, 0), (R0 + E, H0 - E, 90), (R0 + E, E, 180)):
        for i in range(7):
            a = math.radians(a0 + i * 15)
            pts.append((cr + E * math.cos(a), cy + E * math.sin(a)))
    pts.append(pts[0])
    return pts


verts, tris, uvs = revolve(band(), 256)
foot = page_y(R1) - .004
m = Mesh().add(verts, tris, move=(0, foot, 0))
body += mesh(m.write("ring.obj"), mat((0, 0, 0), 200, 0, "reflectivity 1 .77 .34"))

# a silk bookmark lying down the right page from the gutter
def ribbon(u, v):
    x = .55 + 5.6 * v ** 1.5 + .6 * u
    z = -10.5 + 19.5 * v
    return (x, page_y(x) + .045 + .02 * math.sin(9 * v), z)


m = Mesh().add(*sheet(ribbon, 8, 90, flip=True))
body += mesh(m.write("ribbon.obj"), mat((.30, .012, .018), 30, 0, "sheen 1", "sheen_tint 1", "sheen_roughness 0.35"))

# ---- the bulb, in its own frame: the filament's middle is the origin, the cap is down
UNIT = 100.0                                    # one unit of radiance is 100 cd/m2
LUMENS, KELVIN = 710.0, 2700.0
LOST = .03                                      # of the filament's light, in the cap, the stem and the wires (estimate)


def planck(kelvin):
    """the colour of a glowing body as linear sRGB of luminance 1 (CIE 1931 by the fits of Wyman, Sloan, Shirley 2013)"""
    def g(x, m, a, b):
        return math.exp(-.5 * ((x - m) * (a if x < m else b)) ** 2)
    s = [0.0, 0.0, 0.0]
    for l in range(380, 781):
        p = (l * 1e-9) ** -5 / (math.exp(1.4388e-2 / (l * 1e-9 * kelvin)) - 1)
        s[0] += p * (1.056 * g(l, 599.8, .0264, .0323) + .362 * g(l, 442, .0624, .0374) - .065 * g(l, 501.1, .0490, .0382))
        s[1] += p * (.821 * g(l, 568.8, .0213, .0247) + .286 * g(l, 530.9, .0613, .0322))
        s[2] += p * (1.217 * g(l, 437, .0845, .0278) + .681 * g(l, 459, .0385, .0725))
    x, y, z = (c / s[1] for c in s)
    return (3.2406 * x - 1.5372 * y - .4986 * z, -.9689 * x + 1.8758 * y + .0415 * z, .0557 * x - .2040 * y + 1.0570 * z)


GLOW = planck(KELVIN)
if os.environ.get("WHITE"):                     # a camera's white balance: the one lamp makes all the light there is, so
    GLOW = tuple(a / b for a, b in zip(GLOW, planck(float(os.environ["WHITE"]))))       # its colour is the place for it
WALL_ = .05                                     # the glass, half a millimetre
OUTLINE = [(1.27, -4.42), (1.29, -4.1), (1.42, -3.4), (1.85, -2.5), (2.40, -1.6), (2.71, -.7), (2.75, -.2), (2.60, .65),
           (2.18, 1.42), (1.43, 2.10), (.66, 2.42), (0, 2.50)]


def bulb(at, turn, glass):
    """an A55 bulb in a black holder; at: where the filament is; turn: degrees about x, y, z; glass: "solid" (a blown
    wall with two faces) or "thin" (the renderer's sheet: mirrors a little, lets the rest straight through)"""
    s = ""

    def part(name, pieces, material_):
        m = Mesh()
        for p in pieces:
            m.add(p[0], p[1], turn=turn, move=at)
        return mesh(m.write(name), material_)

    outer = spline(OUTLINE, 8)
    if glass == "thin":
        s += part("bulbglass.obj", [revolve(outer, 160)],
                  mat((0, 0, 0), 300, 0, "refract_index 1.52", "refract_extinct 1 1 1", "thin_walled on"))
    else:
        inner = []
        for i, (r, y) in enumerate(outer):
            a, b = outer[max(i - 1, 0)], outer[min(i + 1, len(outer) - 1)]
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            inner.append((r - WALL_ * (b[1] - a[1]) / d, y + WALL_ * (b[0] - a[0]) / d))
        inner[0], inner[-1] = (outer[0][0] - WALL_, outer[0][1]), (0, outer[-1][1] - WALL_)
        s += part("bulbglass.obj", [revolve(outer, 160), revolve(inner[::-1], 160), revolve([inner[0], outer[0]], 160)],
                  mat((0, 0, 0), 300, 0, "refract_index 1.52", "refract_extinct .99 .995 .99"))
    # the glass foot that carries the wires (drawn solid; a real one is hollow lower down)
    s += part("bulbstem.obj", [revolve(spline([(0, -4.4), (1.1, -4.4), (1.1, -4.4), (.55, -3.95), (.33, -3.4), (.29, -2.1),
                                              (.20, -1.80), (0, -1.74)], 5), 48)],
              mat((0, 0, 0), 300, 0, "refract_index 1.52", "refract_extinct .99 .995 .99"))
    # the filament: a coil of a coil, drawn as the smooth rod it fills; its light from the mesh's own area
    chord, sag = 2.4, .35
    bow = ((chord / 2) ** 2 + sag ** 2) / (2 * sag)
    half = math.asin(chord / 2 / bow)
    arc = [(bow * math.sin(half * k / 16), 0.0, bow * (1 - math.cos(half * k / 16)) - sag / 2) for k in range(-16, 17)]
    verts, tris = pipe(arc, .0375, 12)
    area = 0.0
    for a, b, c in tris:
        w = cross(sub(verts[b], verts[a]), sub(verts[c], verts[a]))
        area += .5 * math.sqrt(sum(x * x for x in w))
    bright = LUMENS / (1 - LOST) / (math.pi * area * 1e-4)              # cd/m2, a surface equally bright from all sides
    print("filament: %.3f cm2, %.3g cd/m2" % (area, bright))
    s += part("filament.obj", [(verts, tris)],
              mat((.66, .65, .63), 1, 0, "emission %.6g %.6g %.6g" % mul(GLOW, bright / UNIT)))
    wires = []
    for end, side in ((arc[0], -1), (arc[-1], 1)):
        wires.append(pipe(spline([(side * .16, -1.95, 0), (side * .22, -1.55, 0), (side * .95, -.45, end[2]),
                                  (end[0], -.03, end[2])], 5), .02, 8))
    mid = arc[len(arc) // 2]
    wires.append(pipe([(0, -1.80, 0), (0, -.60, mid[2] * .6), (0, -.055, mid[2])], .010, 6))
    s += part("bulbwires.obj", wires, mat((0, 0, 0), 60, 0, "metal .78 .76 .72", "roughness 0.35"))
    # the E27 cap, 2.7 long, its thread drawn as rings, and the holder round it
    cap = [(0, -6.9), (.45, -6.9), (.60, -6.75), (1.05, -6.45), (1.05, -6.45)]
    cap += [(1.27 + .055 * math.sin(k * math.pi / 3), -6.35 + k * .06) for k in range(31)]
    cap += [(1.34, -4.40), (1.36, -4.16), (1.34, -4.05), (1.31, -4.05)]
    s += part("bulbcap.obj", [revolve(cap, 96)], mat((0, 0, 0), 60, 0, "metal .86 .85 .82", "roughness 0.30"))
    s += part("holder.obj", [revolve([(0, -8), (1.3, -8), (1.3, -8), (1.75, -7.7), (1.95, -7.2), (1.98, -6.0), (1.95, -4.7),
                                      (1.88, -4.55), (1.55, -4.55), (1.45, -4.70), (1.45, -7.1), (1.45, -7.1), (0, -7.1)],
                                     96)], mat((.055, .050, .048), 1, 0, "plastic", "roughness 0.28"))
    return s


# the table lamp: a turned beech foot, the holder and the bare bulb, cap down
toward = unit((-.10, .56, -.83))
LAMP = add((0, 1, 0), mul(toward, 40))
body += bulb(LAMP, (0, 0, 0), os.environ.get("GLASS", "solid"))
T, NECK = -.42, LAMP[1] - 8.0                   # the table top; the holder's underside
foot_ = spline([(0, T), (5.6, T), (5.6, T), (5.8, T + .25), (5.8, T + 1.5), (5.4, T + 1.95), (1.8, T + 2.4), (1.0, T + 3.4),
                (.85, T + 8.0), (1.15, NECK - .5), (1.2, NECK - .2), (1.2, NECK - .2), (0, NECK - .2)], 6)
body += mesh(Mesh().add(*revolve(foot_, 96), move=(LAMP[0], 0, LAMP[2])).write("lampfoot.obj"),
             patterned((.76, .60, .42), (.66, .49, .32), .5, "wood", 40, .3, "tex rings 3", "tex axis y"))
body += mesh(Mesh().add(*revolve([(0, NECK - .2), (1.05, NECK - .2), (1.05, NECK - .2), (1.05, NECK), (1.05, NECK), (0, NECK)],
                                 64), move=(LAMP[0], 0, LAMP[2])).write("lampwasher.obj"),
             mat((0, 0, 0), 60, 0, "metal .86 .72 .44", "roughness 0.3"))
cord = spline([(LAMP[0], T + .5, LAMP[2] - 5.6), (LAMP[0] + .3, T + .32, -40.5), (LAMP[0] + 1.5, T + .32, -44.0),
               (LAMP[0] + 1.7, T + .32, -45.15), (LAMP[0] + 1.9, T - .05, -45.55), (LAMP[0] + 2.0, T - 2, -45.8),
               (LAMP[0] + 2.4, -30, -46.5), (LAMP[0] + 6, FLOOR + 1, -60),
               (LAMP[0] + 14, FLOOR + .4, -126)], 10)
body += mesh(Mesh().add(*pipe(cord, .30, 10)).write("lampcord.obj"), mat((.10, .09, .085)))

# ---- the room, 420 x 400 and 250 high: all of it is behind the picture or in the ring's mirror
X0, X1, Y0, Y1, Z0, Z1 = -190.0, 230.0, FLOOR, FLOOR + 250, -130.0, 270.0
plaster = patterned((.81, .77, .68), (.78, .74, .65), .05, "noise", 1, 0, "tex octaves 5")
white = mat((.90, .89, .85))
paint = mat((.84, .82, .76), 1, 0, "plastic", "roughness 0.4")
body += quad([(X0, Y1, Z0), (X1, Y1, Z0), (X1, Y1, Z1), (X0, Y1, Z1)], (0, -1, 0), white)
body += quad([(X0, Y0, Z0), (X1, Y0, Z0), (X1, Y0, Z1), (X0, Y0, Z1)], (0, 1, 0),
             patterned((.46, .31, .19), (.34, .22, .13), .06, "wood", 30, .3, "tex rings 4", "tex axis x", "tex turbulence 1.2"))
body += quad([(X0, Y0, Z0), (X1, Y0, Z0), (X1, Y1, Z0), (X0, Y1, Z0)], (0, 0, 1), plaster)
body += quad([(X0, Y0, Z1), (X1, Y0, Z1), (X1, Y1, Z1), (X0, Y1, Z1)], (0, 0, -1), plaster)
body += quad([(X0, Y0, Z0), (X0, Y1, Z0), (X0, Y1, Z1), (X0, Y0, Z1)], (1, 0, 0), plaster)
body += quad([(X1, Y0, Z0), (X1, Y1, Z0), (X1, Y1, Z1), (X1, Y0, Z1)], (-1, 0, 0), plaster)
for lo, hi in (((X0, Y0, Z0), (X1, Y0 + 9, Z0 + 1.6)), ((X0, Y0, Z1 - 1.6), (X1, Y0 + 9, Z1)),
               ((X0, Y0, Z0), (X0 + 1.6, Y0 + 9, 60)), ((X0, Y0, 162), (X0 + 1.6, Y0 + 9, Z1)),
               ((X1 - 1.6, Y0, Z0), (X1, Y0 + 9, Z1))):
    body += box(lo, hi, paint)                  # skirting boards
# the door, in the left wall: its leaf, its frame, a knob
body += box((X0, Y0, 68), (X0 + 2.5, Y0 + 203, 154), paint)
for lo, hi in (((X0, Y0, 60), (X0 + 4, Y0 + 211, 68)), ((X0, Y0, 154), (X0 + 4, Y0 + 211, 162)),
               ((X0, Y0 + 203, 68), (X0 + 4, Y0 + 211, 154))):
    body += box(lo, hi, paint)
body += sphere((X0 + 7.0, Y0 + 102, 146), 2.7, mat((0, 0, 0), 60, 0, "metal .86 .72 .44", "roughness 0.25"))
body += box((X0 + 2.5, Y0 + 101, 145), (X0 + 5.2, Y0 + 103, 147), mat((0, 0, 0), 60, 0, "metal .86 .72 .44", "roughness 0.25"))


# the curtain, drawn over the window in the back wall, on a brass rod
def curtain(u, v):
    x = -120 + 150 * u
    deep = 3.2 + 1.2 * math.sin(3 * u + 1)
    fold = math.sin(2 * math.pi * 17 * u + .8 * math.sin(9 * u)) * (1 - .35 * v)
    return (x + 1.5 * math.sin(44 * u), Y0 + 6 + 204 * v, Z0 + 9 + deep * fold)


body += mesh(Mesh().add(*sheet(curtain, 510, 12)).write("curtain.obj"), mat((.36, .44, .40)))
body += mesh(Mesh().add(*pipe([(-130, Y0 + 211.5, Z0 + 9), (40, Y0 + 211.5, Z0 + 9)], 1.2, 16)).write("rod.obj"),
             mat((0, 0, 0), 60, 0, "metal .86 .72 .44", "roughness 0.3"))

# a bookcase along the right wall
rng = random.Random(12)
case = mat((.44, .30, .19), 40, .3)
for z in (-61, 59):
    body += box((X1 - 29, Y0, z), (X1 - 1.7, Y0 + 122, z + 2), case)
for k in range(5):
    body += box((X1 - 28, Y0 + 7 + 28 * k, -59), (X1 - 1.7, Y0 + 9 + 28 * k, 59), case)
SPINES = ((.45, .11, .09), (.12, .20, .33), (.17, .28, .18), (.74, .66, .50), (.30, .20, .13), (.13, .12, .12))
books = [Mesh() for _ in SPINES]
for k in range(4):
    z = -58.5
    while z < 52:
        thick, tall, wide = rng.uniform(1.6, 4.4), rng.uniform(17.5, 24.5), rng.uniform(12, 17)
        verts, tris = rounded_box((wide, tall, thick - .08), .25, 2)
        books[rng.randrange(len(SPINES))].add(verts, tris, move=(X1 - 27 + wide / 2 + rng.uniform(0, 1.2),
                                                                Y0 + 9 + 28 * k + tall / 2, z + thick / 2))
        z += thick + (rng.uniform(3, 14) if rng.random() < .05 else 0)
for k, m in enumerate(books):
    body += mesh(m.write("books%d.obj" % k), mat(SPINES[k], 20, .3))

el = math.radians(50)
eye = (0, .9 + 36 * math.sin(el), 36 * math.cos(el))
scene("ring.ray", head("ring", "A gold ring in the gutter of an open book, one bare bulb behind it.")
      + ["Light: a clear 60 W bulb of 710 lm and nothing else; 247 lux on the page; 1 unit of radiance = %g cd/m2." % UNIT],
      ["integrator path", "max_bounces -1", "clamp_indirect 0", "tonemap agx",
       "exposure %s" % os.environ.get("EXPOSURE", "0.1"), "texture_filter off"],
      body, view(eye, (0.6, .8, -.6), 10.5, aperture=.22))
