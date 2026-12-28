#!/usr/bin/env python3
"""A magnifying glass on a brass stand gathering the sun onto newsprint, on a table by an open window (wiki: the caustics
page). Units of one centimetre; the table's top is y = 0, the floor 75 below, the window in the wall on the left.

The light is the sky map as it was photographed (common.SKY, strength 1), with its own sun, and nothing else: no lamp, no fill.
It comes in by one window, 90 wide and 130 high, its sill 4 above the table, in a wall 16 thick. Its two casements stand open,
folded back flat against the outside of the wall; they are built, panes and all, though only the brass could show them. The room
is closed. The sun is the map's: 47.9 degrees up and as wide as the real one (four fifths of its light within .27 degrees of its
middle), turned to where the picture's own sun stood (which was 47.7 degrees up).

The bright spot: it starts from the map's sun. Lamp paths start from the environment too
(src/lamp_paths.cc, lampPathAs, fromEnv; aimed at the glass), go through plain glass, and are joined to the camera where they
land; what is seen through the lens is merged. So the map stays whole and no lamp stands in for its sun. `caustics photons`
could not do it (src/env.h: photons do not start from the map). Two limits of lamp paths:
  - they end at a pane (lampGlass() asks for !isThinWalled()): through a shut window the spot would be the camera's paths'
    alone, the right light but as rare, very bright dots. On a warm day the window is open, and the sun comes through air
  - they end at glass with `dispersion`, so the lens has one index for all colours. A real lens of crown glass bends blue
    more (its focus is 1.6 % nearer than for red), which gives the spot a coloured edge about .1 wide. That is missing,
    and it is the renderer's limit, not a choice
Worked out by following 60000 rays of the sun through the lens: 30 square centimetres of sun go through it (9 % is mirrored
away) and land round (4.3, -.5), most of it on 1.6 x 1.5. The lens leans 22 degrees from the sun, so the spot is no disc but a
bright point with a tail, as a tilted lens makes: at its strongest place some 65 times the plain sunlight, far over white.

`lamp_images off` is gone. It was set for speed: that search finds, by points of its own, the image of a lamp seen through
glass or mirrored in it. The camera's paths find the same light, and the two share it (src/lamp_image.h), so nothing was lost
by it. It works for lamps only: with none in the scene the renderer leaves it off by itself and says so. The sun's own
glint in the lens is therefore the camera's alone: expect dots there.

How much light, in the map's units (1 is about 18000 lux: 4.8 on open level ground, some 85000 lux), on the newspaper:
    the sun, 4.52 on a face toward it x sin 47.9                                      3.35
    the sky through the window, added up from the map                                  .43
    from the room: some 41000 units cm2 come in, a quarter is sent back at first, 62 m2 of
        surfaces return 60 %: 41000 x .26 / (620000 x .40)                             .04
    together                                                                          3.82, or 69000 lux; .47 in shadow
The shadow gets 12 % of the light (7 % with the fill it had). A white card there sends out 3.82 / pi = 1.22. Exposure .5 brought
it to 1.72, and the paper to 1.2, nearly white, with little left for the spot to stand out from. So half a stop less, 0.
For trying out, from the environment: EXPOSURE."""
import subprocess
import textwrap
from common import *

rng = random.Random(13)
body = ""


def emit(name, m, material_, smooth_=True):
    global body
    body += mesh(m.write(name), material_, smooth_)


# ---- the newsprint: a made-up local paper, its words set by ImageMagick, 200 pixels to the centimetre
# (100 in a preview): the lens shows it twice as large, and a final has some 85 pixels to a centimetre of table
FONTS = (os.environ.get("FONT_DIR", ".") + "/", "/usr/share/fonts/liberation-serif-fonts/", "/usr/share/fonts/truetype/liberation/",
         "/usr/share/fonts/truetype/liberation2/")
NEWS = [
    "The town clock above the corn market struck noon on Monday for the first time since the spring, after six "
    "weeks of patient work by two menders from the valley.",
    "The trouble lay in a worn pallet, a small steel tooth that lets the great wheel move one step at a time. A "
    "new one was cut by hand and fitted before breakfast.",
    "Children from the school in Mill Lane were let up the stair in pairs to watch the weights rise. The elder "
    "mender said the works were older than anyone in the room.",
    "Shopkeepers had grown used to asking one another the hour. Several said they would miss the quiet, though "
    "not the arguments about when to close.",
    "The garden show will be held in the long barn on Saturday. Entries of beans, marrows, dahlias and jam must "
    "reach the stewards by nine.",
    "Rain is expected from the west late on Tuesday, clearing by the middle of Wednesday. Mornings stay cool, "
    "with mist along the river.",
    "The library will open an hour later on Fridays through the winter. Books may still be left in the box "
    "beside the door at any time.",
    "A ferry of the old pattern, flat and broad, was launched at the lower landing. It will carry eight people, "
    "a cart and, on calm days, one patient horse.",
    "The bakers report that the price of rye has eased since the harvest, and that the small round loaf will "
    "stay as it is until the new year.",
    "Work on the footbridge is half done. The old planks have gone to the allotments, where they now edge the "
    "paths between the plots.",
]


def larger(cmd, k):
    """the same page with k times as many pixels each way: every length in the command times k"""
    out, last = [], ""
    for word in cmd:
        if last in ("-size", "-pointsize", "-annotate", "-geometry"):
            word = re.sub(r"\d+", lambda n: str(k * int(n.group())), word)
        elif last == "-draw" and word.startswith("text"):
            place, words = word.split(" '", 1)
            word = re.sub(r"\d+", lambda n: str(k * int(n.group())), place) + " '" + words
        elif last == "-draw":
            word = re.sub(r"\d+", lambda n: str(k * int(n.group())), word)
        out.append(word)
        last = word if word.startswith("-") else ""
    return out


def newsprint(name):
    path = os.path.join(HERE, name)
    font = next((d for d in FONTS if os.path.exists(d + "LiberationSerif-Regular.ttf")), None)
    if not font:                                        # a machine without the font keeps the page it was sent
        if os.path.exists(path):
            return
        raise SystemExit("make_lens.py: no Liberation Serif here; copy %s from a machine that has it" % name)
    ink, width, gap = "#2b2a26", 3800, 70
    k = 2 if FINE else 1
    cw = (width - 240 - 4 * gap) // 5
    cmd = ["magick", "-size", "%dx2840" % width, "xc:#dcd9cf", "-fill", ink, "-font", font + "LiberationSerif-Bold.ttf",
           "-pointsize", "250", "-gravity", "north", "-annotate", "+0+110", "TOWN CLOCK RUNS AGAIN",
           "-font", font + "LiberationSerif-Regular.ttf", "-pointsize", "110", "-annotate", "+0+420",
           "Six weeks of silence end above the corn market", "-gravity", "northwest",
           "-draw", "rectangle 120,390 3680,402 rectangle 120,575 3680,581"]
    cmd += ["-pointsize", "50"]
    for c in range(5):
        x, y, i = 120 + c * (cw + gap), 690, 3 * c
        while y < 2740:                                 # whole lines only, at one spacing
            for line in textwrap.wrap(NEWS[i % len(NEWS)], 29):
                if y < 2740 and not (c == 3 and 1880 < y < 2520):          # room for the picture
                    cmd += ["-draw", "text %d,%d '%s'" % (x, y, line)]
                y += 58
            i += 1
        if c:
            cmd += ["-fill", "#77746c", "-draw", "rectangle %d,640 %d,2750" % (x - gap // 2, x - gap // 2 + 3),
                    "-fill", ink]
    # one picture: hills under a pale sky
    cmd += ["(", "-size", "%dx520" % cw, "gradient:#c9c8c0-#96958d", "-fill", "#77776f", "-draw",
            "polygon 0,330 150,210 300,300 470,180 %d,290 %d,520 0,520" % (cw, cw), "-fill", "#4d4d47", "-draw",
            "polygon 0,420 220,340 420,430 %d,370 %d,520 0,520" % (cw, cw), "-attenuate", ".6", "+noise",
            "Gaussian", "-colorspace", "gray", "-colorspace", "sRGB", ")", "-gravity", "northwest", "-geometry",
            "+%d+1910" % (120 + 3 * (cw + gap)), "-compose", "over", "-composite", "-depth", "8", "PNG24:" + path]
    if k > 1:
        cmd = larger(cmd, k)
    subprocess.run(cmd, check=True)


newsprint(own("news.png"))


def paper(u, v):
    x, z = -19 + 38 * u, 13 - 28.4 * v
    far = max(0.0, math.hypot(x, z) - 9) / 10
    lift = .035 + .55 * far * far * max(0.0, math.sin(u * 3.0 + 1.2) * math.sin(v * 2.6 + .4))
    return (x, lift + .03 * far * math.sin(x * .7 + z * .9), z)


verts, tris, uvs = sheet(paper, 150, 110)
emit("paper.obj", Mesh().add(verts, tris, uvs, turn=(0, 4, 0)), mat((1, 1, 1), 1, 0, "texture_map news.png"))
for k in range(2):
    a, b = paper, k

    def under(u, v, b=b):
        x, y, z = paper(u, v)
        return (x + .5 * (b + 1), y * .4 - .0 - .012 * (b + 1), z - .4 * (b + 1))
    verts, tris, uvs = sheet(under, 40, 30)
    emit("paper%d.obj" % k, Mesh().add(verts, tris, uvs, turn=(0, 4 + 2.5 * (k + 1), 0)),
         mat((.70, .68, .60), 1, 0))
body += box((-60, -3, -50), (60, -.08, 40), patterned((.20, .095, .04), (.085, .04, .018), .16, "wood", 61, 1, "tex rings 4", "tex axis x",
                                                      "tex turbulence 2.2", "tex seed 17"))

for x in (-54.0, 54.0):                          # the table's legs, out of the picture
    for z in (-44.0, 34.0):
        body += box((x - 3, -75, z - 3), (x + 3, -2.9, z + 3), mat((.20, .095, .04), 61, 1))

# ---- the glass: biconvex, f = R / (2 (n - 1)), tilted to face the sun
# The glass faces half way between the sun and the eye. It stands 7.5 cm up, inside its focal length of 15.4 cm:
# the print under it shows about twice as large, and the sun's bright spot falls on the paper beside it.
MAP_AZ, SUN_AZ, SUN_UP = 34.25, 157.25, 47.88   # the sun in the map itself; here, degrees from +x toward the eye (+z); its height
SUN = (math.cos(math.radians(SUN_UP)) * math.cos(math.radians(SUN_AZ)), math.sin(math.radians(SUN_UP)),
       math.cos(math.radians(SUN_UP)) * math.sin(math.radians(SUN_AZ)))
A, R, EDGE = 3.4, 16.0, .12
C = (-2.0, 7.5, 2.0)                                # the lens centre
coi = (-1.0, 1.5, -2.5)
eye = add(coi, mul(unit((0, .77, .64)), 45.0))
N_ = unit(add(SUN, unit(sub(eye, C))))              # the glass's axis
U = unit(cross(N_, (0, 1, 0)))
W = unit(cross(U, N_))                              # up the lens's face


def place(p):
    """a point given in the lens's own frame (its axis y)"""
    return add(C, add(add(mul(U, p[0]), mul(N_, p[1])), mul(W, p[2])))


sag = math.sqrt(R * R - A * A)
profile = [(A * i / 28, -(math.sqrt(R * R - (A * i / 28) ** 2) - sag) - EDGE / 2) for i in range(29)]
profile += [profile[-1], (A, EDGE / 2)]
profile += [(A, EDGE / 2)] + [(A * i / 28, math.sqrt(R * R - (A * i / 28) ** 2) - sag + EDGE / 2)
                              for i in range(27, -1, -1)]
verts, tris, _ = revolve(profile, 180)
emit("lensglass.obj", Mesh().add([place(p) for p in verts], tris),
     mat((0, 0, 0), 300, 0, "refract_index 1.52", "refract_extinct 0.99 0.995 0.99"))

brass = mat((0, 0, 0), 60, 0, "metal 0.91 0.70 0.38", "roughness 0.22")
black = mat((.14, .13, .125), 128, 1)              # black lacquer sends back 1.5 to 2 % (as sRGB; it was .1 %)
ring_ = [(A + .24 + .25 * math.cos(math.radians(t)), .25 * math.sin(math.radians(t))) for t in range(-180, 181, 15)]
verts, tris, _ = revolve(ring_, 180)
emit("rim.obj", Mesh().add([place(p) for p in verts], tris), brass)

# the handle runs from the rim down to the stand's clamp
foot = (-11.0, 0.0, -7.5)
to_foot = sub(add(foot, (0, 6.5, 0)), C)
out = unit(sub(to_foot, mul(N_, sum(to_foot[k] * N_[k] for k in range(3)))))   # in the plane of the glass
low = add(C, mul(out, A + .45))
neck = add(low, mul(out, 1.1))
end = add(neck, mul(out, 4.0))
emit("neck.obj", Mesh().add(*pipe([low, neck], .24, 24)), brass)
emit("grip.obj", Mesh().add(*pipe([neck, add(neck, mul(out, .4)), add(neck, mul(out, 2.3)), add(neck, mul(out, 3.6)), end],
                                  [.34, .52, .56, .46, .30], 36)), black)
elbow = (-11.6, 6.2, -8.6)
emit("rod.obj", Mesh().add(*pipe([(foot[0], 1.0, foot[2]), elbow], .28, 20)).add(*pipe([elbow, end], .24, 20)), brass)
for name, p, r in (("joint.obj", elbow, .55), ("clamp.obj", end, .48)):
    body += sphere(p, r, brass)
disc = [(0, 0), (2.9, 0), (2.9, 0), (3.1, .35), (2.95, .75), (2.95, .75), (1.0, 1.0), (.55, 1.5), (0, 1.55)]
verts, tris, _ = revolve(finer(disc, 64), 192)
emit("foot.obj", Mesh().add(verts, tris, move=foot), brass)

# ---- a pencil across the page and a cup of coffee at the back
a, b = (3.5, .385, 6.2), (11.0, .385, 2.6)
d = unit(sub(b, a))
tip = sub(a, mul(d, 1.6))
paint_, wood_, lead_ = sharpened(b, tip, .38, 1.9, .10)
emit("pencil.obj", paint_, mat((.75, .42, .03), 128, 1))
emit("pwood.obj", wood_, patterned((.66, .45, .27), (.54, .35, .19), 5, "wood", 4, 0, "tex rings 3", "tex turbulence 1.0"))
emit("lead.obj", lead_, mat((.22, .22, .23), 80, 1))
# the ferrule: two rolled ridges at either end and a plain band between; the eraser's end is worn round
ridges = [(0, .33)] + [(s + .025 * k, .33 + .016 * math.sin(math.pi * k / 4)) for s in (.06, .17, .62, .73) for k in range(5)] + [(.9, .33)]
emit("ferrule.obj", Mesh().add(*pipe([add(b, mul(d, s)) for s, _ in ridges], [r for _, r in ridges], 64)),
     mat((0, 0, 0), 60, 0, "metal 0.75 0.74 0.72", "roughness 0.3"))
worn = [(.88, .315), (1.40, .315)] + [(1.40 + .16 * math.sin(math.radians(t)), .155 + .16 * math.cos(math.radians(t))) for t in range(15, 91, 15)]
emit("eraser.obj", Mesh().add(*pipe([add(b, mul(d, s)) for s, _ in worn], [r for _, r in worn], 64)), mat((.55, .16, .14), 4, 0))

cx, cz = 7.5, -7.0
saucer = [(0, .05), (3.0, .05), (3.0, .05), (6.0, .9), (6.0, 1.15), (3.4, .55), (3.4, .55), (0, .55)]
lip = [(3.525 + .175 * math.cos(math.radians(t)), 6.03 + .175 * math.sin(math.radians(t))) for t in range(0, 181, 30)]
cup = [(0, .55), (2.3, .55), (2.3, .55), (3.3, 2.0), lip[0], *lip, lip[-1], (2.95, 2.2),
       (2.0, 1.15), (0, 1.1)]
china = mat((.80, .78, .72), 4999, 1)
for name, prof in (("saucer.obj", saucer), ("cup.obj", cup)):
    verts, tris, _ = revolve(spline(prof, 6), 192)
    emit(name, Mesh().add(verts, tris, move=(cx, 0, cz)), china)
verts, tris, _ = revolve([(0, 5.4), (3.3, 5.4)], 192)
emit("lens_coffee.obj", Mesh().add(verts, tris, move=(cx, 0, cz)), mat((.06, .026, .008), 79999, .5))    # water mirrors 2 %, half of what `specular 1` does
emit("cuphandle.obj", Mesh().add(*pipe(spline([(cx + 3.55, 5.3, cz), (cx + 5.3, 5.0, cz), (cx + 5.2, 3.0, cz),
                                               (cx + 3.3, 2.2, cz)], 16), .42, 40)), china)

# ---- the room, closed but for its window: all the light comes in there. Never seen, but for the brass and the coffee
WALL, OUT, WZ0, WZ1, WY0, WY1 = -66.0, -82.0, -12.0, 78.0, 4.0, 134.0           # the left wall's two faces, the opening
FLOOR, CEILING, RIGHT, BACK, FRONT = -75.0, 175.0, 260.0, -190.0, 210.0
plaster = patterned((.86, .84, .79), (.82, .79, .74), .05, "noise", 1, 0, "tex octaves 5")
paint = mat((.87, .855, .815), 19, 1)
body += box((OUT, FLOOR, BACK - 20), (WALL, CEILING, WZ0), plaster) + box((OUT, FLOOR, WZ1), (WALL, CEILING, FRONT + 20), plaster)
body += box((OUT, FLOOR, WZ0), (WALL, WY0 - 2.6, WZ1), plaster) + box((OUT, WY1, WZ0), (WALL, CEILING, WZ1), plaster)
body += box((RIGHT, FLOOR, BACK - 20), (RIGHT + 20, CEILING, FRONT + 20), plaster)
body += box((WALL, FLOOR, BACK - 20), (RIGHT, CEILING, BACK), plaster) + box((WALL, FLOOR, FRONT), (RIGHT, CEILING, FRONT + 20), plaster)
body += box((OUT, CEILING, BACK - 20), (RIGHT + 20, CEILING + 20, FRONT + 20), mat((.87, .855, .82)))
body += box((OUT, FLOOR - 20, BACK - 20), (RIGHT + 20, FLOOR, FRONT + 20),
            patterned((.58, .42, .27), (.46, .32, .19), .1, "wood", 1, 0, "tex axis x"))

frame = Mesh()


def bar(lo, hi, r=.35):
    verts, tris = rounded_box(sub(hi, lo), r, 3)
    frame.add(verts, tris, move=mul(add(lo, hi), .5))


bar((OUT - 3, WY0 - 2.6, WZ0 - 3), (WALL + 1.6, WY0, WZ1 + 3), .6)              # the sill
for lo, hi in (((WY0 - .2, WZ0), (WY0 + 3, WZ1)), ((WY1 - 4, WZ0), (WY1, WZ1)), ((WY0, WZ0), (WY1, WZ0 + 4)),
               ((WY0, WZ1 - 4), (WY1, WZ1))):
    bar((OUT + 2, lo[0], lo[1]), (OUT + 8, hi[0], hi[1]))
pane = mat((0, 0, 0), 300, 0, "refract_index 1.52", "refract_extinct 1 1 1", "thin_walled on")      # single glazing
X = OUT - 3.0                                   # the casements, folded right back: they meet the wall beside the opening
for z0, z1 in ((WZ0 - 43.0, WZ0 - 1.0), (WZ1 + 1.0, WZ1 + 43.0)):
    y0, y1 = WY0 + 2.0, WY1 - 1.0
    for lo, hi in (((y0, z0), (y0 + 5, z1)), ((y1 - 4, z0), (y1, z1)), ((y0, z0), (y1, z0 + 4)), ((y0, z1 - 4), (y1, z1)),
                   ((68.0, z0 + 3.8), (69.8, z1 - 3.8))):
        bar((X - 1.5, lo[0], lo[1]), (X + 1.5, hi[0], hi[1]))
    for lo, hi in ((y0 + 4.7, 68.3), (69.5, y1 - 3.7)):
        body += quad([(X, lo, z0 + 3.7), (X, hi, z0 + 3.7), (X, hi, z1 - 3.7), (X, lo, z1 - 3.7)], (1, 0, 0), pane)
emit("window.obj", frame, paint)

# ---- outside: a lawn running to a hedge, for the light they send up into the room
GROUND = -100.0
verts, tris, _ = sheet(lambda u, v: (OUT - 1 - 3400 * v, GROUND + 10 * (fbm(u * 30, v * 20, 3, 4) - .5) - 5, 3000 - 6000 * u), 160, 100)
emit("lawn.obj", Mesh().add(verts, tris), patterned((.33, .42, .15), (.24, .33, .11), .035, "noise", 1, 0, "tex octaves 7"))


def hedge(u, v):
    lump = 60 * (fbm(u * 60, v * 5, 4, 8) - .5)
    a = v * math.pi * .62
    return (OUT - 3300 - 70 * (1 - math.cos(a)) + lump, GROUND + (125 + lump) * math.sin(a), 3000 - 6000 * u)


verts, tris, _ = sheet(hedge, 500, 20)
emit("hedge.obj", Mesh().add(verts, tris), patterned((.32, .40, .17), (.13, .19, .07), .06, "noise", 1, 0, "tex octaves 6"))

# ---- the light: the sky map and its own sun, through the window and nowhere else
scene("lens.ray", head("lens", "A magnifying glass by an open window, gathering the sun onto a sheet of newsprint."),
      ["integrator path", "max_bounces -1", "clamp_indirect 0", "tonemap agx",
       "exposure %s" % os.environ.get("EXPOSURE", "0"), "texture_filter off", "environment " + SKY,
       "environment_rotate %.2f" % (MAP_AZ - SUN_AZ)],
      body, view(eye, coi, 30.0))

# Where things land (fractions from the top left, worked out from eye, coi and width above): all as before.
#   lens (.46, .48), the bright spot (.68, .63), the foot of the stand (.20, .37), the cup (.79, .17)
#   the sun through the opening covers all of the table that is seen: from there its rays cross the wall between y = 55 and
#   119 and z = -1 and 50, and the frame leaves 7 to 130 and -8 to 74 open
