#!/usr/bin/env python3
"""Write scenes/daves_eye_showcase.ray (the 4K still) and scenes/movie_daves_eye_showcase.ray.

Dave's eye (scenes/make_daves_eye.py) with the newer features on: studio HDRI, clearcoat and soft plastic,
bloom and glare, a flint prism whose rainbow comes from the caustic photon map, a real-glass cornea,
subsurface on the sclera and gentle depth of field. The movie keeps the eye bob, the barely drifting shards
and one 360 degree orbit; the orbit rises on the far side to look over the left mirror.
Needs the studio map (make fetch-hdri) and writes a copy of it with the softboxes capped.
Run from anywhere:  python3 scenes/make_daves_eye_showcase.py [--xres N] [--samples N] [--seconds S]
"""
import argparse, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--xres", type=int, default=3840)
ap.add_argument("--samples", type=int, default=6, help="n: up to n x n samples per pixel")
ap.add_argument("--seconds", type=float, default=10.0, help="length of the one-orbit loop")
args = ap.parse_args()
DUR = args.seconds
CYCLE = DUR / max(1, round(DUR / 5))     # the eye and shards: whole cycles per orbit, near the old movie's 5 s
W = f"(2*pi*t/{CYCLE:.8g})"

# camera: a circle of radius ORBIT about x = -0.5, rising from LOW to LOW + RISE around PEAK (about 2/3 of the orbit),
# where the camera passes behind the left mirror
ORBIT, LOW, RISE, COI_Y = 11.0, 2.0, 7.0, -0.6
PEAK = 246                       # degrees: the orbit is highest where the left mirror faces the camera most
STILL_ANGLE = 12.0


STUDIO = os.path.join(HERE, "..", "models", "hdri", "studio_small_09_2k.hdr")
SOFT = "studio_small_09_2k_soft.hdr"
ENV_PEAK = 5.0                   # the softboxes' cap: uncapped, the polished floor mirrors them as blown-out pools


def soften_studio():
    """Write SOFT beside the studio map (make fetch-hdri): the same Radiance .hdr with no channel above ENV_PEAK."""
    data = open(STUDIO, "rb").read()
    head = data.index(b"\n\n") + 2
    eol = data.index(b"\n", head)
    _, h, _, w = data[head:eol].split()
    h, w, i = int(h), int(w), eol + 1
    out = bytearray(data[:eol + 1])
    for _ in range(h):
        assert data[i] == 2 and data[i + 1] == 2, "expected a run-length coded .hdr"
        i += 4
        chans = []
        for _c in range(4):
            line = bytearray()
            while len(line) < w:
                n = data[i]
                if n > 128:
                    line += data[i + 1:i + 2] * (n - 128)
                    i += 2
                else:
                    line += data[i + 1:i + 1 + n]
                    i += 1 + n
            chans.append(line)
        out += bytes((2, 2, w >> 8, w & 255))
        r, g, b, e = chans
        for x in range(w):
            if e[x]:
                scale = math.ldexp(1.0, e[x] - 136)
                top = max(r[x], g[x], b[x]) * scale
                if top > ENV_PEAK:
                    k = ENV_PEAK / top * scale
                    m, ex = math.frexp(ENV_PEAK)
                    f = m * 256.0 / ENV_PEAK
                    r[x], g[x], b[x] = (min(255, int(c[x] * k * f)) for c in (r, g, b))
                    e[x] = ex + 128
        for c in chans:                      # stored as literal runs
            for x in range(0, w, 128):
                out.append(len(c[x:x + 128]))
                out += c[x:x + 128]
    open(os.path.join(os.path.dirname(STUDIO), SOFT), "wb").write(out)


def num(x):
    return f"{x:.6g}"


# --- vectors ---
def add(*v): return tuple(map(sum, zip(*v)))
def mul(v, s): return tuple(x * s for x in v)
def sub(a, b): return add(a, mul(b, -1))
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def cross(a, b): return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])
def unit(a): return mul(a, 1 / math.sqrt(dot(a, a)))


def poly(verts, faces, mat, note=None, inside=None):
    """A begin_poly in world coordinates. With `inside`, faces are wound counter-clockwise seen from outside."""
    out = ([f"    # {note}"] if note else []) + ["    begin_poly"]
    out += ["      vertex " + " ".join(f"{c:.7f}" for c in v) for v in verts]
    for f in faces:
        if inside is not None:
            a, b, c = (verts[i] for i in f[:3])
            mid = mul(add(*(verts[i] for i in f)), 1 / len(f))
            if dot(cross(sub(b, a), sub(c, a)), sub(mid, inside)) < 0:
                f = f[::-1]
        out.append("      poly " + " ".join(map(str, f)))
    out += ["      transform 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1", mat, "    end_poly"]
    return "\n".join(out)


def material(*lines):
    return "\n".join(["      begin_material"] + ["        " + l for l in lines] + ["      end_material"])


# --- the prism and its lamp ---
# A flint prism floats low behind the eye, its axis level. A small bright lamp, low and shut in a black box with a
# slit, shines up at it; the prism turns the beam down onto the floor, spread by wavelength. Nothing else sees that
# lamp: what misses the prism goes up into the sky.
N_D, ABBE = 1.76, 20.0
PRISM = (-1.02, -2.05, 0.46)
SIDE, LENGTH = 0.62, 0.95
RISE_IN = math.radians(20)                                  # the beam climbs at this angle
HEAD = unit((-0.6, 0.0, 0.8))                            # its compass heading
UP = (0.0, 1.0, 0.0)
AXIS = unit(cross(HEAD, UP))                                # the prism's axis
dev = 2 * math.asin(N_D * 0.5) - math.radians(60)           # minimum deviation
tilt = RISE_IN - dev / 2                                    # the ray inside runs parallel to the base
base = add(mul(HEAD, math.cos(tilt)), mul(UP, math.sin(tilt)))
apex = add(mul(HEAD, -math.sin(tilt)), mul(UP, math.cos(tilt)))
R = SIDE / math.sqrt(3)
tri = [add(PRISM, mul(apex, R * math.cos(math.radians(a))), mul(base, R * math.sin(math.radians(a))))
       for a in (0, 120, 240)]
pverts = [add(v, mul(AXIS, -LENGTH / 2)) for v in tri] + [add(v, mul(AXIS, LENGTH / 2)) for v in tri]
PFACES = [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (2, 0, 3, 5)]      # the glass: ends, exit and entry faces
PBASE = (1, 2, 5, 4)                                              # silvered: it ends the stray photons that reflect inside

aim = add(PRISM, mul(apex, R / 4), mul(base, -0.433 * R))   # middle of the entry face
inward = add(mul(HEAD, math.cos(RISE_IN)), mul(UP, math.sin(RISE_IN)))
LAMP_D, BOX = 4.8, 0.15
LAMP = sub(aim, mul(inward, LAMP_D))
BEAM_ACROSS, BEAM_ALONG = 0.13, 0.80                        # the beam's size at the prism
LAMP_COLOR = (85.0, 80.0, 74.0)


def snoot():
    f, s = inward, AXIS
    t = unit(cross(s, f))
    P = lambda a, b, c: add(LAMP, mul(f, a), mul(s, b), mul(t, c))
    ht, hs = BEAM_ACROSS * BOX / LAMP_D / 2, BEAM_ALONG * BOX / LAMP_D / 2
    black = material("color .004 .004 .004", "ambient 0 0 0", "phong 4", "specular 0")
    q = []
    for a in (-1,):                                         # the back
        q.append([P(a*BOX, -BOX, -BOX), P(a*BOX, BOX, -BOX), P(a*BOX, BOX, BOX), P(a*BOX, -BOX, BOX)])
    for b in (-1, 1):
        q.append([P(-BOX, b*BOX, -BOX), P(BOX, b*BOX, -BOX), P(BOX, b*BOX, BOX), P(-BOX, b*BOX, BOX)])
    for c in (-1, 1):
        q.append([P(-BOX, -BOX, c*BOX), P(BOX, -BOX, c*BOX), P(BOX, BOX, c*BOX), P(-BOX, BOX, c*BOX)])
    for s0, s1, t0, t1 in ((-BOX, -hs, -BOX, BOX), (hs, BOX, -BOX, BOX), (-hs, hs, -BOX, -ht), (-hs, hs, ht, BOX)):
        q.append([P(BOX, s0, t0), P(BOX, s1, t0), P(BOX, s1, t1), P(BOX, s0, t1)])
    return "\n".join(poly(v, [(0, 1, 2, 3)], black) for v in q)


def build(movie):
    def E(expr):
        """In the movie: {expr}. In the still: the expression's value at t=0 and STILL_ANGLE."""
        if movie:
            return "{" + expr + "}"
        v = eval(expr, {"__builtins__": {}}, dict(vars(math), t=0.0, angle=STILL_ANGLE, rad=math.radians))
        return num(v)

    def shard(L, t, ph, axis, deg, drift=0.05, scale=(1, 1, 1)):
        """transform rows: R(axis, a) * L*diag(scale) | t + d. a, d: whole cycles of the movie."""
        a = f"rad({deg}*sin({W}+{ph}))"
        c, s = f"cos({a})", f"sin({a})"
        Rm = {"x": [["1", "0", "0"], ["0", c, f"-{s}"], ["0", s, c]],
              "y": [[c, "0", s], ["0", "1", "0"], [f"-{s}", "0", c]]}[axis]
        d = [f"{drift}*sin({W}+{ph}+{k})" for k in (0.0, 2.1, 4.2)]
        rows = []
        for i in range(3):
            ent = []
            for j in range(3):
                terms = [f"({Rm[i][k]})*{num(L[k][j] * scale[j])}" for k in range(3)
                         if Rm[i][k] != "0" and L[k][j] != 0]
                ent.append(E("+".join(terms) or "0"))
            ent.append(E(f"{num(t[i])}+{d[i]}"))
            rows.append("  ".join(ent))
        return "transform " + "\n                ".join(rows) + "\n                0 0 0 1"

    CUBE = """      vertex  1  1  1
      vertex  1  1 -1
      vertex -1  1 -1
      vertex -1  1  1
      vertex  1 -1  1
      vertex  1 -1 -1
      vertex -1 -1 -1
      vertex -1 -1  1
      poly 0 1 2 3
      poly 4 5 1 0
      poly 7 6 5 4
      poly 3 2 6 7
      poly 0 3 7 4
      poly 1 5 6 2"""
    SHEEN_FACE = "poly 1 5 6 2"      # the cube's z = -1 face
    # the left mirror: a little farther out, lower and shorter than daves_eye.ray's, so the orbit can see over it
    LM = ([[1.41421, 0, .141421], [0, 2.35, 0], [-1.41421, 0, .141421]], (-3.7, -0.65, 0))
    BM = ([[1.81262, 0, .0845237], [.647489, 1.28558, -.138854], [-.543308, 1.53209, .116513]], (1, -1.5, 2))
    PY = ([[1.81262, 0, -.845237], [0, 2.65, 0], [.845237, 0, 1.81262]], (2, 1.5, 0))

    # no Phong highlight: the glints are the lamps and the studio themselves. The faint gloss keeps the big mirrors
    # out of the photon map's targets, so its photons go to the prism and the cornea
    mirror_mat = material("color .03 .04 .07", "ambient 0 0 0", "phong 200", "specular 0",
                          "reflectivity .94 .96 1", "gloss .0004")
    frame_mat = material("color .02 .02 .028", "ambient 0 0 0", "phong 40", "plastic", "roughness .6",
                         "clearcoat 1", "clearcoat_roughness .04")

    def sphere(x, r, mat):
        return f"""    begin_sphere
      position {x} {E(f'0.25*sin(2*{W})')} 0
      radius {r}
{mat}
    end_sphere"""

    sclera = """      begin_material
        color .9 .9 .9
        ambient 0 0 0
        phong 60
        specular .15
        reflectivity .04 .04 .04
        subsurface 1 .6 .42 .2 .45
        subsurface_samples 8
        begin_texture marble
          scale 3
          octaves 6
          turbulence 7
          seed 3
          ramp 0    .62 .08 .07
          ramp 0.05 .88 .5  .46
          ramp 0.16 .95 .93 .90
          ramp 1    .97 .96 .93
        end_texture
      end_material"""
    iris = """      begin_material
        color .2 .4 .8
        ambient 0 0 0
        emission .06 .14 .34
        phong 40
        plastic
        roughness .16
        begin_texture wood
          axis x
          scale 1
          rings 11
          turbulence 1.6
          octaves 5
          seed 5
          ramp 0   .10 .28 .55
          ramp 0.5 .30 .62 .80
          ramp 0.8 .62 .55 .25
          ramp 1   .06 .14 .30
        end_texture
      end_material"""
    pupil = material("color .005 .005 .005", "ambient 0 0 0", "phong 100", "plastic", "roughness .08")
    cornea = material("color .01 .01 .01", "ambient 0 0 0", "phong 400", "specular 0", "reflectivity .04 .04 .04",
                      "refract_extinct .99 .995 .995", "refract_index 1.376")
    crystal = material("color .01 .01 .01", "ambient 0 0 0", "phong 300", "specular 0", "reflectivity .04 .04 .04",
                       "refract_extinct .99 .99 .99", f"refract_index {N_D}", f"dispersion {ABBE:g}")
    lacquer = material("color .04 .4 .12", "ambient 0 0 0", "phong 50", "plastic", "roughness .3",
                       "clearcoat 1", "clearcoat_roughness .03")
    # an anodised sheen: a thin film on brushed-smooth titanium, its thickness drifting slowly across the face
    sheen = material("color .54 .5 .45", "ambient 0 0 0", "phong 100", "metal .62 .6 .57", "roughness .24",
                     "thin_film 150 2.4", "thin_film_noise .32 .55")
    # polished dark stone: broad veins, a very shallow relief
    floor = material("color .15 .15 .17", "ambient 0 0 0", "phong 300", "specular 0", "reflectivity .18 .18 .21", "gloss .08",
                     "begin_texture marble", "  scale .22", "  octaves 4", "  turbulence 4", "  seed 9",
                     "  ramp 0    .21 .2 .215", "  ramp 0.12 .15 .15 .17", "  ramp 1    .13 .132 .152",
                     "  bump .0015", "end_texture")

    h = f"({LOW:g}+{RISE:g}*((1+cos(rad(angle-{PEAK})))/2)**3)"
    eye = (E(f"-0.5+{ORBIT:g}*sin(rad(angle))") + " " + E(h) + " " + E(f"{ORBIT:g}*cos(rad(angle))"))
    # distance along the view axis to the front of the eye
    focus = E(f"({ORBIT**2:g}-{0.5*ORBIT:g}*sin(rad(angle))+{h}*({h}-({COI_Y:g})))/"
              f"sqrt({ORBIT**2:g}+({h}-({COI_Y:g}))**2)-0.7")

    name = "movie_daves_eye_showcase.ray" if movie else "daves_eye_showcase.ray"
    out = [f"""# scenes/{name}: Dave's eye, the feature showcase (mrt-44).
# GENERATED by scenes/make_daves_eye_showcase.py: edit that, not this. First: make fetch-hdri, then run that script\n# (it writes the capped studio map).
# Path traced, denoised, AgX. Studio HDRI for light and reflections (the camera sees the night-blue background),
# warm key and cool rim lamps, bloom and glare, a lacquered pyramid and frames, a soft-plastic iris behind a glass
# cornea, subsurface sclera, a flint prism throwing a rainbow onto the floor (caustic photons), a thin-film sheen on the
# lower shard's upper face, a polished stone floor with shallow relief, gentle depth of field with hexagonal bokeh, a light vignette, grain and
# chromatic aberration. No fog: it mottles the background."""]
    if movie:
        out.append(f"""# Movie: one orbit in {DUR:g} s, rising to look over the left mirror; the eye bobs and the shards drift as whole
# cycles, so it loops; the shutter is half open (motion blur). Render: ./movie.py scenes/{name} --resume
begin_animation
  duration {DUR:g}
  fps 24
  seed 11
  shutter 0.5
  track angle
    key 0 0
    key {DUR:g} 360
  end_track
end_animation""")
    else:
        out.append(f"# Render: ./render.sh scenes/{name}")
    out.append(f"""
begin_frame

  integrator path
  max_bounces 6
  clamp_indirect 1.5
  tonemap agx
  exposure 0.5
  denoise on

  environment ../models/hdri/{SOFT}
  environment_rotate -100
  environment_intensity 0.15
  environment_visible off

  bloom 0.3
  bloom_threshold 1.2
  glare 0.14
  glare_streaks 6

  caustic_photons 12000000
  caustic_k 90
  caustic_radius 0.07

  begin_scene
    background .09 .12 .23
    background2 .09 .12 .23

    # warm key: up, front and to the left
    begin_light
      position -7 8 9
      size 4 4
      normal .55 -.6 -.58
      shadow_samples 9
      color 2.2 1.5 .9
    end_light

    # cool rim: behind, on the right
    begin_light
      position 8 5 -9
      size 4 3
      normal -.6 -.35 .72
      shadow_samples 9
      color .55 1.0 2.0
    end_light

    # the prism's lamp (a point, inside its slit box)
    begin_light
      position {" ".join(num(c) for c in LAMP)}
      color {" ".join(num(c) for c in LAMP_COLOR)}
    end_light
{snoot()}

    # polished dark floor under the shards
{poly([(-30, -3.9, -30), (30, -3.9, -30), (30, -3.9, 30), (-30, -3.9, 30)], [(3, 2, 1, 0)], floor)}

    # the eye: sclera, soft-plastic iris, pupil, glass cornea (they bob together)
{sphere(0, 1, sclera)}
{sphere(-.65, .5, iris)}
{sphere(-.93, .25, pupil)}
{sphere(-.55, .72, cornea)}

    # left mirror, then its lacquered frame
    begin_poly
{CUBE}
      {shard(LM[0], LM[1], 0.0, "y", 2)}
{mirror_mat}
    end_poly
    begin_poly
{CUBE}
      {shard(LM[0], LM[1], 0.0, "y", 2, scale=(1.05, 1.04, .8))}
{frame_mat}
    end_poly

    # bottom mirror (its upper face carries the thin film), then its lacquered frame
    begin_poly
{CUBE.replace(chr(10) + "      " + SHEEN_FACE, "")}
      {shard(BM[0], BM[1], 2.0, "x", 1.5)}
{mirror_mat}
    end_poly
    begin_poly
{CUBE[:CUBE.index("      poly")]}      {SHEEN_FACE}
      {shard(BM[0], BM[1], 2.0, "x", 1.5)}
{sheen}
    end_poly
    begin_poly
{CUBE}
      {shard(BM[0], BM[1], 2.0, "x", 1.5, scale=(1.05, 1.04, .8))}
{frame_mat}
    end_poly

    # pyramid: lacquered green metal
    begin_poly
      vertex  -1  0   1
      vertex   1  0   1
      vertex   0  1   0
      vertex   1  0  -1
      vertex  -1  0  -1
      poly 0 1 2
      poly 1 3 2
      poly 3 4 2
      poly 4 1 2
      poly 0 1 3 4
      {shard(PY[0], PY[1], 4.0, "y", 2)}
{lacquer}
    end_poly

    # the crystal: a small flint prism
{poly(pverts, PFACES, crystal, inside=PRISM)}
{poly(pverts, [PBASE], material("color .8 .83 .88", "ambient 0 0 0", "phong 50", "metal .8 .83 .88", "roughness .04"), inside=PRISM)}

  end_scene

  begin_view
    coi    -.5 {COI_Y:g} 0
    eye    {eye}
    vwidth 1.777778
    aspect 1.777778
    xres   {args.xres}
    focal  1.0
    up     0 1 0
    n      {args.samples}
    aperture 0.11
    focus_distance {focus}
    aperture_blades 6
    aperture_rotation 15
    chromatic_aberration 0.0015
    vignette 0.35
    film_grain 0.012 {num(max(1.0, args.xres / 1920))}
  end_view

end_frame
""")
    return "\n".join(out)


soften_studio()
for movie, name in ((False, "daves_eye_showcase.ray"), (True, "movie_daves_eye_showcase.ray")):
    open(os.path.join(HERE, name), "w").write(build(movie))
    print("wrote", name)
