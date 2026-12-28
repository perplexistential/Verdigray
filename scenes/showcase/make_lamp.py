#!/usr/bin/env python3
"""Writes lamp.ray (and its meshes): a bare bulb in a pendant shade over a table at night, the bloom picture.
    python3 make_lamp.py [xres] [n]
The scene is the same with and without bloom; bloom is a command-line flag (the traced veiling glare).

The light: the bulb, the dusk, and a few lit windows far off. No lamps besides. One unit of radiance is 50 cd/m^2.
  the bulb      a 40 W bulb with a squirrel-cage filament: 180 lm at 2200 K (the seller's figures for the Bedford globe, lights.com;
                its glass is larger than this one). Spread evenly over the filament drawn here, 13 cm^2, that is 44000 cd/m^2. A
                real wire is far thinner and brighter; drawn this thick it gives the same light with a softer edge
  the dusk      the old picture's colours, now on a half ball round everything instead of a board outside the window. They
                give level ground .8 lux, a clear evening after the end of civil twilight (3.4 lux with the sun 6 degrees
                down, second-hand: Wikipedia, "Lux"; under .03 at 12 degrees). How the colours lie on the sky is chosen
  the windows   over the way: 8.7 cd/m^2, what a pale wall sends back in some 40 lux. Chosen
  the room      is closed now and its unseen walls are pale. What they send back takes the place of the blue lamp that drew the
                shade's outline: by hand some 5 lux, the lamp gave 25, so the shade's outside is darker than it was
The houses and the tree stood as models 2 to 4 m away, in reach of the kitchen's light. They are now 25 times as far from the
eye and as large, so they look the same and only the dusk lights them. No limit on bounces."""
import math, os, random, sys
import rayfile
from rayfile import *
from solids import fbm, smooth, value_noise, write_obj, write_png
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import lathe

XRES = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
NITS = 50.0                                              # cd/m^2 in one unit of radiance
EYE = (0, .34, 1.62)
FAR = 25                                                 # the outside is this many times as far away and as large


def away(p):
    """A point outside the window moved straight away from the eye: it stays where it was in the picture."""
    return tuple(EYE[k] + FAR * (p[k] - EYE[k]) for k in range(3))


def rounded(profile, k=6):
    """Catmull-Rom through the profile's points, so a turned silhouette is a curve; a doubled point stays a
    hard edge, and straight two-point runs stay straight."""
    runs = [[profile[0]]]
    for p in profile[1:]:
        if p == runs[-1][-1]:
            runs.append([p])
        else:
            runs[-1].append(p)
    out = []
    for run in runs:
        ends = [run[0]] + run + [run[-1]]
        out.append(run[0])
        for a, b, c, d in zip(ends, ends[1:], ends[2:], ends[3:]):
            for i in range(1, k + 1):
                t = i / k
                q = tuple(.5 * (2 * b[j] + (c[j] - a[j]) * t + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t * t
                                + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t ** 3) for j in (0, 1))
                out.append(c if i == k else (max(0.0, q[0]), q[1]))
    return out


def turned(name, profile, segments=128):
    lathe.revolve(rounded(profile), os.path.join(HERE, name), segments)


def plaster(a, b, scale, kind="noise", *more):
    return material(a, extra=["begin_texture " + kind, "  scale %g" % scale, "  color_a " + v(a),
                              "  color_b " + v(b)] + ["  " + m for m in more] + ["end_texture"])


# units of one metre; the table top is y = 0
body = ""

# the table: a dark oiled oak top whose front edge is in the picture
wood = material((.19, .125, .072), phong=90, specular=.04,
                extra=["begin_texture wood", "  scale 7", "  color_a .19 .125 .072", "  color_b .085 .055 .032",
                       "  rings 5", "  axis x", "  turbulence 1.1", "end_texture"])
body += box((-1.4, -.05, -.55), (1.4, 0, .30), wood)
# the wall, with the window's opening in it
SILL, HEAD, LEFT, RIGHT, WALL = .16, .86, -.86, -.42, -.72
paint = plaster((.20, .17, .145), (.13, .11, .095), 3.5, "noise", "octaves 6")
for x0, x1, y0, y1 in ((-4, LEFT, -1.4, 2.6), (RIGHT, 4, -1.4, 2.6), (LEFT, RIGHT, -1.4, SILL), (LEFT, RIGHT, HEAD, 2.6)):
    body += quad([(x0, y0, WALL), (x1, y0, WALL), (x1, y1, WALL), (x0, y1, WALL)], (0, 0, 1), paint)

# the shade: spun metal, dark enamel outside, warm cream inside
RIM, TOP, LOW, R = .150, .118, .545, .205
outer = [(R, LOW), (R * .985, LOW + .022), (R * .90, LOW + .062), (R * .70, LOW + .100), (R * .44, LOW + TOP),
         (.036, LOW + TOP + .012), (.030, LOW + TOP + .060), (.000, LOW + TOP + .064)]
inner = [(.000, LOW + TOP - .006), (R * .42, LOW + TOP - .008), (R * .68, LOW + .092), (R * .87, LOW + .056),
         (R * .955, LOW + .020), (R * .965, LOW)]
turned("shade_out.obj", [(R * .965, LOW), (R, LOW), (R, LOW)] + outer[1:])
turned("shade_in.obj", inner)
body += mesh("shade_out.obj", material((.045, .130, .115), phong=18, specular=.10))
body += mesh("shade_in.obj", material((.20, .125, .050), phong=60, specular=.06))
body += box((-.004, LOW + TOP + .06, -.004), (.004, 1.6, .004), material((.015, .013, .012)))

# the rest of the kitchen, 4.4 x 3.3 m and 2.34 high, never seen: it closes the room and sends light back
pale, FLOOR, CEILING, SIDE, FRONT = material((.86, .84, .79)), -.74, 1.6, 2.2, 2.6
for x in (-SIDE, SIDE):
    body += quad([(x, FLOOR, WALL), (x, FLOOR, FRONT), (x, CEILING, FRONT), (x, CEILING, WALL)], (-x, 0, 0), pale)
body += quad([(-SIDE, FLOOR, FRONT), (SIDE, FLOOR, FRONT), (SIDE, CEILING, FRONT), (-SIDE, CEILING, FRONT)], (0, 0, -1), pale)
body += quad([(-SIDE, CEILING, WALL), (SIDE, CEILING, WALL), (SIDE, CEILING, FRONT), (-SIDE, CEILING, FRONT)], (0, -1, 0), pale)
body += quad([(-SIDE, FLOOR, WALL), (SIDE, FLOOR, WALL), (SIDE, FLOOR, FRONT), (-SIDE, FLOOR, FRONT)], (0, 1, 0), material((.46, .32, .19)))

# the bulb, the only lamp in the room: a clear glass pear round a squirrel-cage filament. The glass is a
# thin-walled sheet, so shadow rays pass through it and the filament still lights the room directly.
BULB = LOW - .012                                        # the centre of the globe
glass = material((1, 1, 1), phong=300, specular=0, extra=["refract_index 1.5", "refract_extinct 0 0 0",
                                                          "thin_walled on"])
turned("bulb.obj", [(.000, BULB - .048), (.022, BULB - .043), (.036, BULB - .026), (.040, BULB - .005),
                    (.035, BULB + .016), (.023, BULB + .033), (.0175, BULB + .048), (.017, BULB + .058)])
body += mesh("bulb.obj", glass)


def zigzag(low, high, uprights=5, gap=.0105):
    """The filament's path: up one upright, a short bend, down the next, side by side."""
    pts = []
    for i in range(uprights):
        x = (i - (uprights - 1) / 2) * gap
        z = .006 if i % 2 else -.006
        ends = (low, high) if i % 2 == 0 else (high, low)
        pts += [(x, ends[0] + (ends[1] - ends[0]) * k / 6, z) for k in range(7)]
        if i < uprights - 1:
            bend = .0035 if ends[1] == high else -.0035
            pts += [(x + gap * k / 4, ends[1] + bend * math.sin(math.pi * k / 4), z - 2 * z * k / 4) for k in (1, 2, 3)]
    return pts


wire = zigzag(BULB - .030, BULB + .010)
THICK, LUMENS, KELVIN = .0008, 180.0, 2200.0
area = sum(math.dist(a, b) for a, b in zip(wire, wire[1:])) * 6 * THICK        # six flat sides, each as wide as the radius
warm, bright = rayfile._light(lambda l: rayfile._planck(l, KELVIN))
filament = [max(0.0, c) / bright * LUMENS / math.pi / area / NITS for c in warm]
body += tube(wire, [THICK] * len(wire), material((0, 0, 0), extra=["emission " + v(filament)]), sides=6)
holder = material((0, 0, 0))                             # black: anything pale this close to the filament sparkles
body += tube([(0, BULB + .056, 0), (0, BULB - .006, 0)], [.0045, .0022], holder, sides=8)
for lead in (wire[0], wire[-1]):
    body += tube([(0, BULB + .030, 0), (lead[0] * .6, BULB + .018, lead[2] * .6), lead], [.0006] * 3, holder, sides=5)
turned("socket.obj", [(.000, BULB + .050), (.021, BULB + .052), (.021, BULB + .052), (.021, LOW + .108),
                      (.000, LOW + .110)], 48)
body += mesh("socket.obj", material((.012, .010, .008)))

# outside the window: dusk. The sky is a half ball of thin glowing bands, warm at the horizon (eye height) and deep blue above;
# in front of it two rows of roofs, a bare tree and a few lit windows, so there is distance to look into.
SKY = ((-.30, (.010, .006, .008)), (0.0, (.075, .030, .016)), (.10, (.060, .028, .026)), (.24, (.028, .024, .046)),
       (.45, (.010, .018, .052)), (.80, (.004, .010, .038)), (1.80, (.002, .004, .018)))


def sky(h):
    for (a, c), (b, d) in zip(SKY, SKY[1:]):
        if h <= b:
            f = max(0.0, (h - a) / (b - a))
            return tuple(c[k] + (d[k] - c[k]) * f for k in range(3))
    return SKY[-1][1]


def glow(c):
    return material((0, 0, 0), extra=["emission %.5g %.5g %.5g" % tuple(c)])


def on_sky(height, turn, r=1500.0):
    """A point of the sky: degrees above the horizon, and degrees round from straight out of the window."""
    h, t = math.radians(height), math.radians(turn)
    return (EYE[0] + r * math.cos(h) * math.sin(t), EYE[1] + r * math.sin(h), EYE[2] - r * math.cos(h) * math.cos(t))


# bands of a tenth of a degree as far up as the window shows, so that no edge is seen; then coarser ones. The colours
# are those of the old board, 4.52 m from the eye, by the height at which they were seen. The warm glow is on this side
# of the sky, where the sun went down, and is gone at 120 degrees from it
heights = [-.9] + [.1 * i for i in range(131)] + [15, 18, 22, 30, 40, 50, 60, 75, 90]
for turn in range(0, 360, 15):
    round_ = abs((turn + 7.5 + 180) % 360 - 180)
    fade = smooth(45, 120, round_)
    bands = heights if round_ < 45 else heights[1:132:10] + heights[132:]
    for h0, h1 in zip(bands, bands[1:]):
        c = sky(4.52 * math.tan(math.radians(max(0.0, min(80.0, (h0 + h1) / 2)))))
        c = [c[k] + (SKY[-1][1][k] - c[k]) * fade for k in range(3)]
        pts = [on_sky(h0, turn), on_sky(h0, turn + 15), on_sky(h1, turn + 15), on_sky(h1, turn)][:4 if h1 < 90 else 3]
        body += quad(pts, [EYE[k] - pts[0][k] for k in range(3)], glow(c))
GROUND = away((0, -.4, 0))[1]
body += quad([(-1600, GROUND, -1600), (1600, GROUND, -1600), (1600, GROUND, 1600), (-1600, GROUND, 1600)], (0, 1, 0),
             material((.24, .25, .20)))


def house(x, width, eave, ridge, z, colour):
    pts = [(x, -.4, z), (x + width, -.4, z), (x + width, eave, z), (x + width / 2, ridge, z), (x, eave, z)]
    return poly([([away(p) for p in pts], (0, 0, 1))], material(colour))


far, near = (.20, .22, .30), (.035, .035, .045)
for x, width, eave, ridge, dz in ((-1.62, .22, .30, .40, 0), (-1.42, .17, .38, .50, .02), (-1.27, .24, .26, .33, .04),
                                  (-1.05, .14, .40, .55, .01), (-.93, .26, .29, .38, .05)):
    body += house(x, width, eave, ridge, -2.45 + dz, far)
body += tube([away((-.985, y, -2.42)) for y in (.45, .62, .80)], [r * FAR for r in (.028, .016, .001)], material(far), sides=6)
for x, y in ((-1.36, .29), (-1.36 + .045, .29), (-1.16, .20), (-.83, .22), (-1.53, .22)):
    body += quad([away(p) for p in ((x, y, -2.37), (x + .022, y, -2.37), (x + .022, y + .032, -2.37), (x, y + .032, -2.37))], (0, 0, 1),
                 glow((.30, .15, .045)))
body += house(-1.25, .36, .12, .27, -1.75, near)
body += house(-.82, .30, .08, .19, -1.70, near)
body += box(away((-1.14, .14, -1.76)), away((-1.09, .31, -1.73)), material(near))


def branch(base, direction, length, radius, depth, rng):
    tip = tuple(base[k] + direction[k] * length for k in range(3))
    s = tube([away(base), away(tip)], [radius * FAR, radius * .65 * FAR], material((.020, .016, .014)), sides=4)
    if depth:
        for side in (-1, 1):
            a = side * rng.uniform(.35, .75)
            d = unit((direction[0] * math.cos(a) - direction[1] * math.sin(a),
                      direction[0] * math.sin(a) + direction[1] * math.cos(a), rng.uniform(-.15, .15)))
            s += branch(tip, d, length * rng.uniform(.68, .82), radius * .65, depth - 1, rng)
    return s


body += branch((-.70, -.05, -1.45), unit((-.12, 1, 0)), .20, .013, 5, random.Random(5))

# the window itself: a deep reveal, a painted frame, a flat pane on the left and on the right a casement swung
# a little into the room, where it catches the lamp. The panes are thin-walled glass, so they really reflect.
DEEP = WALL - .10
reveal = material((.20, .17, .145))
body += quad([(LEFT, SILL, WALL), (RIGHT, SILL, WALL), (RIGHT, SILL, DEEP), (LEFT, SILL, DEEP)], (0, 1, 0), reveal)
body += quad([(LEFT, HEAD, WALL), (RIGHT, HEAD, WALL), (RIGHT, HEAD, DEEP), (LEFT, HEAD, DEEP)], (0, -1, 0), reveal)
body += quad([(LEFT, SILL, WALL), (LEFT, HEAD, WALL), (LEFT, HEAD, DEEP), (LEFT, SILL, DEEP)], (1, 0, 0), reveal)
body += quad([(RIGHT, SILL, WALL), (RIGHT, HEAD, WALL), (RIGHT, HEAD, DEEP), (RIGHT, SILL, DEEP)], (-1, 0, 0), reveal)
frame = material((.11, .095, .08), phong=40, specular=.05)
MID, BAR, z = (LEFT + RIGHT) / 2, SILL + (HEAD - SILL) * .6, DEEP + .012
for x0, x1, y0, y1 in ((LEFT, LEFT + .022, SILL, HEAD), (MID - .011, MID + .011, SILL, HEAD),
                       (RIGHT - .022, RIGHT, SILL, HEAD), (LEFT, RIGHT, SILL, SILL + .024), (LEFT, RIGHT, HEAD - .022, HEAD),
                       (LEFT, MID, BAR - .009, BAR + .009)):
    body += box((x0, y0, z - .012), (x1, y1, z + .012), frame)
body += quad([(LEFT, SILL, z), (MID, SILL, z), (MID, HEAD, z), (LEFT, HEAD, z)], (0, 0, 1), glass)
body += box((LEFT - .06, SILL - .032, WALL - .01), (RIGHT + .06, SILL - .002, WALL + .055), frame)

SWING, HINGE, width = math.radians(23), (RIGHT - .022, DEEP + .035), RIGHT - .022 - (MID + .011)


def sash(u0, u1, y0, y1, thick, mat):
    """A bar of the casement: u is measured from the hinge towards the free edge, which stands into the room."""
    def at(u, y, w):
        return (HINGE[0] - u * math.cos(SWING) + w * math.sin(SWING), y,
                HINGE[1] + u * math.sin(SWING) + w * math.cos(SWING))
    c = [at(u, y, w) for w in (-thick, thick) for y in (y0, y1) for u in (u0, u1)]
    mid = [sum(p[k] for p in c) / 8 for k in range(3)]
    faces = []
    for f in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
        pts = [c[i] for i in f]
        faces.append((pts, [sum(p[k] for p in pts) / 4 - mid[k] for k in range(3)]))
    return poly(faces, mat)


low, top = SILL + .026, HEAD - .024
for u0, u1, y0, y1 in ((0, .018, low, top), (width - .018, width, low, top), (0, width, low, low + .020),
                       (0, width, top - .018, top), (0, width, BAR - .008, BAR + .008)):
    body += sash(u0, u1, y0, y1, .010, frame)
corners = [(HINGE[0] - u * math.cos(SWING), y, HINGE[1] + u * math.sin(SWING))
           for u, y in ((0, low), (width, low), (width, top), (0, top))]
body += quad(corners, (math.sin(SWING), 0, math.cos(SWING)), glass)

# a stoneware jug
turned("jug.obj", [(.000, .002), (.055, .000), (.055, .000), (.078, .030), (.088, .075), (.080, .125), (.052, .165),
                   (.037, .195), (.036, .225), (.046, .252), (.046, .252), (.040, .252), (.030, .222),
                   (.000, .215)])
body += mesh("jug.obj", material((.33, .36, .33), phong=120, specular=.12,
                                 extra=["begin_texture noise", "  scale 60", "  color_a .36 .39 .35",
                                        "  color_b .27 .28 .25", "  octaves 3", "end_texture"]),
             translate=(-.275, 0, -.09))
grip = rounded([(.040, .212), (.085, .215), (.110, .185), (.114, .140), (.102, .100), (.072, .082)], 30)
for d, y in grip:
    body += sphere((-.275 - d, y, -.09), .011, material((.33, .36, .33), phong=120, specular=.12))

# a wooden bowl of apples and pears
turned("bowl.obj", [(.000, .006), (.060, .000), (.060, .000), (.110, .016), (.138, .040), (.146, .054),
                    (.146, .054), (.136, .054), (.126, .042), (.098, .024), (.000, .016)])
body += mesh("bowl.obj", material((.17, .072, .030), phong=60, specular=.06), translate=(.10, 0, -.03))

APPLE = rounded([(.000, .006), (.016, .000), (.034, .010), (.043, .032), (.041, .056), (.028, .071), (.012, .070),
                 (.000, .061)], 10)
PEAR = rounded([(.000, .004), (.022, .000), (.037, .014), (.040, .034), (.031, .055), (.020, .073), (.016, .089),
                (.010, .099), (.000, .100)], 10)


def mix(a, b, f):
    return [a[k] + (b[k] - a[k]) * f for k in range(3)]


def skin(name, ground, blush, amount, seed, width=384, height=256):
    """A fruit's own colour as a picture: ground colour, a streaked blush on one side, freckles and russet."""
    rows = bytearray()
    for row in range(height):
        t = 1 - (row + .5) / height
        for col in range(width):
            a = (col + .5) / width * 2 * math.pi
            x, z = math.cos(a), math.sin(a)                      # noise on the circle closes on itself
            patch = fbm(x * 1.6 + t * 1.3, z * 1.6 - t * 2.1, 4, seed)
            streak = fbm(x * 11 + t * .9, z * 11 - t * .7, 4, seed + 3)
            red = smooth(.40, .66, amount + .55 * (patch - .5) + .10 * x) * smooth(.02, .30, t)
            red = max(0.0, min(1.0, red * (1 + 1.7 * (streak - .5))))
            c = mix(mix(ground, [g * .62 for g in ground], smooth(.35, .75, fbm(x * 4 + 7, z * 4 + t * 5, 4, seed + 5))),
                    blush, red)
            if value_noise((x + 2) * 38, (z + t * 3) * 38, seed + 9) > .80:
                c = mix(c, (.62, .50, .22), .45)                 # freckles
            russet = smooth(.82, .97, t + .10 * (streak - .5)) + .7 * smooth(.10, .0, t)
            c = mix(c, (.16, .095, .030), min(1.0, russet))
            rows.extend(int(255 * max(0.0, min(1.0, q)) + .5) for q in c)
    write_png(name, width, height, bytes(rows))


def fruit(name, profile, at, angles, lobes, seed, nu=96, nv=64):
    """A fruit that is not quite round, turned by `angles` (x, then y, then z, radians) and stood at `at`.
    Returns where its stalk starts and the direction the stalk leaves in."""
    rng = random.Random(seed)
    lean = rng.uniform(0, 2 * math.pi)

    def turn(p):
        x, y, z = p
        ax, ay, az = angles
        y, z = y * math.cos(ax) - z * math.sin(ax), y * math.sin(ax) + z * math.cos(ax)
        x, z = x * math.cos(ay) + z * math.sin(ay), -x * math.sin(ay) + z * math.cos(ay)
        x, y = x * math.cos(az) - y * math.sin(az), x * math.sin(az) + y * math.cos(az)
        return (x, y, z)

    def point(j, i):
        r, y = profile[round(j / nv * (len(profile) - 1))]
        a = i / nu * 2 * math.pi
        r *= 1 + .035 * math.cos(5 * a + lean) * (1 - j / nv) + .05 * math.cos(a - lean)
        return tuple(at[k] + turn((r * math.cos(a), y, r * math.sin(a)))[k] for k in range(3))

    verts = [point(0, 0)] + [point(j, i) for j in range(1, nv) for i in range(nu)] + [point(nv, 0)]
    uvs = [(i / nu, j / nv) for j in range(nv + 1) for i in range(nu + 1)]
    index = lambda j, i: 0 if j == 0 else len(verts) - 1 if j == nv else 1 + (j - 1) * nu + i % nu
    uv = lambda j, i: j * (nu + 1) + i
    tris, uvtris = [], []
    for j in range(nv):
        for i in range(nu):
            corners = ((j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1))
            for t in ((0, 1, 2), (0, 2, 3)):
                tris.append(tuple(index(*corners[k]) for k in t))
                uvtris.append(tuple(uv(*corners[k]) for k in t))
    write_obj(name, verts, tris, uvs, uvtris)
    top = profile[-1][1]
    return tuple(at[k] + turn((0, top - .002, 0))[k] for k in range(3)), turn((0, 1, 0)), turn((1, 0, 0))


stalk = material((.075, .042, .016), phong=20, specular=.04)
for n, (profile, at, angles, ground, blush, amount) in enumerate((
        (APPLE, (.040, .020, -.030), (.16, .5, .20), (.48, .42, .055), (.34, .022, .016), .66),
        (APPLE, (.128, .022, -.075), (-.10, 2.2, -.22), (.42, .40, .050), (.36, .075, .018), .40),
        (PEAR, (.163, .030, .012), (.10, .3, -.38), (.46, .40, .060), (.40, .13, .025), .34),
        (APPLE, (.088, .022, .048), (.32, 4.1, -.08), (.52, .38, .045), (.30, .018, .016), .55))):
    skin("fruit_skin%d.png" % n, ground, blush, amount, 11 + 7 * n)
    base, up, side = fruit("fruit%d.obj" % n, profile, at, angles, 5, 31 + n)
    body += mesh("fruit%d.obj" % n, material((1, 1, 1), phong=30, specular=.05, extra=['texture_map "fruit_skin%d.png"' % n]))
    pts = [tuple(base[k] + up[k] * h + side[k] * bend for k in range(3)) for h, bend in ((0, 0), (.009, .001), (.017, .004), (.023, .009))]
    body += tube(pts, [.0020, .0017, .0018, .0026], stalk, sides=7)

# two books and a cup
for y0, h, x0, x1, z0, z1, cover in ((0, .034, .27, .50, -.10, .09, (.16, .022, .020)),
                                     (.034, .028, .29, .49, -.09, .075, (.018, .045, .085))):
    board = material(cover, phong=30, specular=.04)
    body += box((x0, y0, z0), (x1, y0 + .005, z1), board)
    body += box((x0, y0 + h - .005, z0), (x1, y0 + h, z1), board)
    body += box((x0, y0 + .005, z0), (x0 + .008, y0 + h - .005, z1), board)
    body += box((x0 + .008, y0 + .005, z0 + .006), (x1 - .006, y0 + h - .005, z1 - .006), material((.62, .55, .42)))
turned("cup.obj", [(.000, .004), (.028, .000), (.028, .000), (.035, .020), (.039, .072), (.039, .072), (.034, .072),
                   (.030, .020), (.000, .012)])
body += mesh("cup.obj", material((.60, .57, .50), phong=160, specular=.12), translate=(.385, .062, -.005))

scene("lamp.ray",
      ["A bare bulb in a pendant shade over a still life: the bloom picture.",
       "Written by make_lamp.py (which also writes its meshes); edit that, not this.",
       "Render (from scenes/showcase/), with bloom:",
       "  ../../mray --no-denoise --sampling fixed --bloom 0.04 < lamp.ray | magick - -flip out.png",
       "without bloom: drop --bloom.",
       "Light: a 40 W squirrel-cage bulb (180 lm, 2200 K), the dusk and a few far windows (make_lamp.py: sources); 1 unit of",
       "radiance is 50 cd/m^2. No other lamps, no limit on bounces."],
      ["integrator path", "max_bounces -1", "clamp_indirect 0", "tonemap agx",
       "exposure %.3g" % (3.53 + float(os.environ.get("EXPOSURE", "0"))), "texture_filter off"],
      body,
      view(EYE, (0, .352, 0), 1.40, XRES, N, aspect=1.5))
