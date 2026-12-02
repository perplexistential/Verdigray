#!/usr/bin/env python3
"""Writes scenes/daves_eye.ray (still) and scenes/movie_daves_eye.ray (movie) from one description.

Dave's mirrors (scenes/mirror.ray, kept as it was) with more flare: path traced, a veined eyeball
with an iris, pupil and a glass cornea, true mirrors with dark frames, a polished dark floor, a warm
key and a cool rim area light, no haze. The movie orbits the camera once, bobs the eye twice
and lets the three shards drift a little, all as whole cycles of t/5 so frame N would equal frame 0.
Run from anywhere:  python3 scenes/make_daves_eye.py
"""
import math, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
DUR = 5.0
W = f"(2*pi*t/{DUR:g})"          # one cycle over the movie

def num(x):
    return f"{x:.6g}"

def build(movie):
    def E(expr, zero=None):
        """In the movie: {expr}. In the still: the expression's value at t=0 (angle 0)."""
        if movie:
            return "{" + expr + "}"
        v = eval(expr, {"__builtins__": {}}, dict(vars(math), t=0.0, angle=0.0, rad=math.radians))
        return num(v)

    def shard(L, t, ph, axis, deg, drift=0.05, scale=(1, 1, 1)):
        """transform rows: R(axis, a) * L*diag(scale) | t + d. a, d: whole cycles of the movie."""
        a = f"rad({deg}*sin({W}+{ph}))"
        c, s = f"cos({a})", f"sin({a})"
        R = {"x": [["1", "0", "0"], ["0", c, f"-{s}"], ["0", s, c]],
             "y": [[c, "0", s], ["0", "1", "0"], [f"-{s}", "0", c]],
             "z": [[c, f"-{s}", "0"], [s, c, "0"], ["0", "0", "1"]]}[axis]
        d = [f"{drift}*sin({W}+{ph}+{k})" for k in (0.0, 2.1, 4.2)]
        rows = []
        for i in range(3):
            ent = []
            for j in range(3):
                terms = []
                for k in range(3):
                    if R[i][k] != "0" and L[k][j] != 0:
                        terms.append(f"({R[i][k]})*{num(L[k][j] * scale[j])}")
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
    LM = ([[1.41421, 0, .141421], [0, 3, 0], [-1.41421, 0, .141421]], (-3, 0, 0))
    BM = ([[1.81262, 0, .0845237], [.647489, 1.28558, -.138854], [-.543308, 1.53209, .116513]], (1, -1.5, 2))
    PY = ([[1.81262, 0, -.845237], [0, 2.65, 0], [.845237, 0, 1.81262]], (2, 1.5, 0))

    mirror_mat = """      begin_material
        color .03 .04 .07
        ambient 0 0 0
        phong 200
        specular 1
        reflectivity .94 .96 1
      end_material"""
    frame_mat = """      begin_material
        color .02 .02 .025
        ambient 0 0 0
        phong 40
        specular .6
        reflectivity .1 .1 .1
      end_material"""
    # the frame: a slightly bigger, thinner slab behind each mirror, so a dark rim shows round its face
    fs = (1.05, 1.04, .8)
    bob = E(f"0.25*sin(2*{W})")          # two bobs per loop
    eye_y = lambda dy=0: f"{bob if not dy else E(f'0.25*sin(2*{W})+{dy}')}"

    def sphere(x, r, mat, dy=0):
        return f"""    begin_sphere
      position {x} {E(f'0.25*sin(2*{W})+{dy}')} 0
      radius {r}
{mat}
    end_sphere
"""
    sclera = """      begin_material
        color .9 .9 .9
        ambient 0 0 0
        phong 60
        specular .35
        reflectivity .04 .04 .04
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
        emission .05 .12 .3
        phong 40
        specular .3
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
    pupil = """      begin_material
        color .005 .005 .005
        ambient 0 0 0
        phong 100
        specular .5
        reflectivity .05 .05 .05
      end_material"""
    cornea = """      begin_material
        color .01 .01 .01
        ambient 0 0 0
        phong 400
        specular 1
        reflectivity .05 .05 .05
        refract_extinct .995 .995 .995
        refract_index 1.38
      end_material"""

    cam = ("eye " + E("-0.5+10*sin(rad(angle))") + " 1.0 " + E("10*cos(rad(angle))")) if movie else "eye -0.5 1.0 10"
    out = []
    out.append(f"""# scenes/{'movie_' if movie else ''}daves_eye.ray: Dave's mirrors (scenes/mirror.ray) with more flare.
# GENERATED by scenes/make_daves_eye.py: edit that, not this. Path traced, denoised, AgX; units as mirror.ray.
# The eye (white sclera with red veins, a ringed iris, a black pupil, a glass cornea) looks into the left mirror;
# the bottom mirror, the left mirror and the green pyramid float over a polished dark floor, under a warm key
# and a cool rim light, (no fog: it mottled the background).""")
    if movie:
        out.append(f"""# Movie: the camera orbits the scene once (a linear 0 to 360 over the movie), the eye bobs twice, and each shard
# drifts a little (about 0.05 and 2 degrees), all as whole cycles of t/{DUR:g}: the last frame is one step short of
# frame 0, so it loops. (movie.py's `u` reaches 1 on the last frame, so this uses t, not u.)
# Render: ./movie.py scenes/movie_daves_eye.ray
begin_animation
  duration {DUR:g}
  fps 24
  seed 11
  track angle
    key 0 0
    key {DUR:g} 360
  end_track
end_animation""")
    out.append(f"""
begin_frame

  integrator path
  max_bounces 5
  clamp_indirect 8
  tonemap agx
  exposure 0.5
  denoise on

  begin_scene
    background .05 .06 .1
    background2 .25 .32 .5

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

    # polished dark floor under the shards
    begin_poly
      vertex -30 -3.9 -30
      vertex  30 -3.9 -30
      vertex  30 -3.9  30
      vertex -30 -3.9  30
      poly 3 2 1 0
      transform 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1
      begin_material
        color .025 .025 .03
        ambient 0 0 0
        phong 300
        specular .8
        reflectivity .3 .3 .34
      end_material
    end_poly

    # the eye: sclera, iris, pupil, glass cornea (they bob together)
{sphere(0, 1, sclera)}{sphere(-.65, .5, iris)}{sphere(-.93, .25, pupil)}{sphere(-.55, .72, cornea)}
    # left mirror, then its frame
    begin_poly
{CUBE}
      {shard(*LM[:1], LM[1], 0.0, "y", 2)}
{mirror_mat}
    end_poly
    begin_poly
{CUBE}
      {shard(*LM[:1], LM[1], 0.0, "y", 2, scale=fs)}
{frame_mat}
    end_poly

    # bottom mirror, then its frame
    begin_poly
{CUBE}
      {shard(BM[0], BM[1], 2.0, "x", 1.5)}
{mirror_mat}
    end_poly
    begin_poly
{CUBE}
      {shard(BM[0], BM[1], 2.0, "x", 1.5, scale=fs)}
{frame_mat}
    end_poly

    # pyramid: green glossy metal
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
      begin_material
        color .1 .75 .2
        ambient 0 0 0
        phong 50
        metal .1 .75 .2
        roughness .22
      end_material
    end_poly

  end_scene

  begin_view
    coi    -.5 0 0
    {cam}
    vwidth 1
    aspect 1.0
    xres   {640 if movie else 480}
    focal  1
    up     0 1 0
    n      6
  end_view

end_frame
""")
    return "\n".join(out)

for movie, name in ((False, "daves_eye.ray"), (True, "movie_daves_eye.ray")):
    open(os.path.join(HERE, name), "w").write(build(movie))
    print("wrote", name)
