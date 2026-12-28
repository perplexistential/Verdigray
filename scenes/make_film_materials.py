#!/usr/bin/env python3
"""Test scenes for the film materials (mrt-194): strands that are given one by one, follow a
bending mesh and blur with it (src/hair.h), skin (src/skin.h) and its maps.

  python3 scenes/make_film_materials.py [FRAMES]

writes scenes/film_*.ray and their meshes, strands and maps into scenes/film/. Render from
scenes/ (paths are relative to it). The head is an ellipsoid, not a likeness: every size and
colour here is a TEST VALUE chosen to show the feature, not a measurement, unless a line
says where it is from.

  film_curves.ray       `curves` alone: five thick strands through given points (a bead sits
                        on every given point: the curve must pass through its middle), the
                        radius tapering and a different colour at every point; text file
  film_strands.ray      a head that nods and turns in the shutter (3 keys): groomed strands
                        from a `curves` file (colour along and between strands), a short
                        fuzz grown with on_previous, both tied to the mesh (rest_file)
  film_strands_still.ray  the same at the shutter's opening only (no keys)
  film_head_NN.ray      the same head with `skin` under the strands and the fuzz, one scene a frame
                        (argument: the number of frames, default 1)
  film_head_big.ray     that head, still, under a groom of N strands (second argument; 250000 strands
                        are 2 million pieces): the card's memory
  film_skin.ray         three heads: the plain material over the subsurface walk, `skin`,
                        `skin` with the fuzz
  film_maps.ray         five heads: `roughness_map` (bands) on skin, `specular_map`
                        (squares) on skin, both on the plain material, the bands on a
                        plastic and on a metal
  film_pores.ray        bump turned into roughness, the wide shot: two heads with a pore
                        normal map too fine for the pixel, left `bump_roughness off`, right
                        `on`. The truth to compare with is the same scene with
                        --texture-filter off (every sample reads the map unfiltered)
  film_pores_close.ray  the right head from 40 mm: the pores themselves

The head's motion, t in frames: a turn about Y of TURN degrees a frame plus a nod about X
that grows up the head (so the mesh bends: it is not one rigid motion). A frame's shutter is
open for SHUTTER of the frame, centred on it; its keys are the mesh at KEYS evenly spaced
times in that interval.
"""
import array
import math
import os
import random
import struct
import sys
import zlib

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "film")
os.makedirs(out, exist_ok=True)

# the ellipsoid's half axes in metres: x across, y up, z front to back
AX, AY, AZ = 0.078, 0.110, 0.095
NLON, NLAT = 128, 80
TURN, NOD = 14.0, 5.0       # degrees a frame
SHUTTER, KEYS = 0.5, 3


def pose(p, t):
    """the rest point p where it is at time t (frames)"""
    x, y, z = p
    # nod about X through the neck (y = -AY): none there, all of it at the crown
    s = min(1.0, max(0.0, (y + AY) / (2 * AY)))
    s = s * s * (3 - 2 * s)
    a = math.radians(NOD * t) * s
    yy, zz = y + AY, z
    y, z = yy * math.cos(a) - zz * math.sin(a) - AY, yy * math.sin(a) + zz * math.cos(a)
    b = math.radians(TURN * t)
    return (x * math.cos(b) + z * math.sin(b), y, -x * math.sin(b) + z * math.cos(b))


def head_mesh():
    """rest vertices, UVs and triangles (1-based v/vt indices) of the ellipsoid"""
    v, vt, f = [], [], []
    for j in range(NLAT + 1):
        th = math.pi * j / NLAT             # 0 at the crown
        for i in range(NLON + 1):
            ph = 2 * math.pi * i / NLON
            v.append((AX * math.sin(th) * math.sin(ph), AY * math.cos(th), AZ * math.sin(th) * math.cos(ph)))
            vt.append((i / NLON, 1 - j / NLAT))
    row = NLON + 1
    for j in range(NLAT):
        for i in range(NLON):
            a, b, c, d = j * row + i + 1, j * row + i + 2, (j + 1) * row + i + 1, (j + 1) * row + i + 2
            if j > 0:
                f.append((a, c, b))
            if j < NLAT - 1:
                f.append((b, c, d))
    return v, vt, f


def write_obj(path, v, vt, f):
    with open(path, "w") as o:
        o.write("# written by scenes/make_film_materials.py\n")
        for p in v:
            o.write("v %.7f %.7f %.7f\n" % p)
        for t in vt:
            o.write("vt %.6f %.6f\n" % t)
        for a, b, c in f:
            o.write("f %d/%d %d/%d %d/%d\n" % (a, a, b, b, c, c))


def surface(th, ph):
    p = (AX * math.sin(th) * math.sin(ph), AY * math.cos(th), AZ * math.sin(th) * math.cos(ph))
    n = (p[0] / AX ** 2, p[1] / AY ** 2, p[2] / AZ ** 2)
    L = math.sqrt(sum(c * c for c in n))
    return p, tuple(c / L for c in n)


def groom(rng, count):
    """strands on the scalp (the upper back of the head), combed back and down: lists of
    (x y z radius r g b)"""
    strands = []
    while len(strands) < count:
        # uniform over the sphere's angles, kept on the scalp: above the ears, behind the face
        cz = 1 - 2 * rng.random()
        th, ph = math.acos(cz), 2 * math.pi * rng.random()
        p, n = surface(th, ph)
        if p[1] < 0.015 + 0.6 * max(0.0, p[2]) or p[2] > 0.062:
            continue
        length = 0.075 * (0.75 + 0.5 * rng.random())
        npts = 9
        h = length / (npts - 1)
        # leave along the normal, then lean back (-z) and fall (-y)
        d = [n[0] + 0.25 * (rng.random() - 0.5), n[1] + 0.25 * (rng.random() - 0.5), n[2] + 0.25 * (rng.random() - 0.5)]
        grey = rng.random() < 0.06
        tone = 0.75 + 0.5 * rng.random()
        root = (0.75, 0.75, 0.72) if grey else (0.07 * tone, 0.035 * tone, 0.015 * tone)
        tip = (0.85, 0.85, 0.82) if grey else (0.26 * tone, 0.14 * tone, 0.06 * tone)
        pts = []
        q = list(p)
        for k in range(npts):
            s = k / (npts - 1)
            if k:
                d = [d[0], d[1] - 0.55, d[2] - 0.22]
                L = math.sqrt(sum(c * c for c in d))
                d = [c / L for c in d]
                q = [q[a] + d[a] * h for a in range(3)]
                # keep it outside the head: push out to 1.5 mm above the surface
                e = math.sqrt((q[0] / AX) ** 2 + (q[1] / AY) ** 2 + (q[2] / AZ) ** 2)
                lim = 1 + 0.0015 / min(AX, AZ)
                if e < lim:
                    q = [c * lim / e for c in q]
            radius = 0.00006 + (0.00002 - 0.00006) * s      # 120 um to 40 um across: thick, to read at test size
            col = tuple(root[a] + (tip[a] - root[a]) * s for a in range(3))
            pts.append((q[0], q[1], q[2], radius) + col)
        strands.append(pts)
    return strands


def write_curves(path, strands, t=None):
    """binary `curves` file (src/hair.h); t: move every point by pose(., t) (for motion_curves)"""
    flat = array.array("f")
    for s in strands:
        for p in s:
            xyz = pose(p[:3], t) if t is not None else p[:3]
            flat.extend(xyz + p[3:])
    counts = array.array("I", [len(s) for s in strands])
    with open(path, "wb") as o:
        o.write(b"VCRV" + struct.pack("<4I", 1, len(strands), sum(counts), 7))
        o.write(counts.tobytes())
        o.write(flat.tobytes())


def write_curves_many(path, rng, count, chunk=10000):
    """the same file for a large groom, made a chunk at a time (little memory)"""
    flat, counts = array.array("f"), array.array("I")
    while len(counts) < count:
        for s in groom(rng, min(chunk, count - len(counts))):
            counts.append(len(s))
            for p in s:
                flat.extend(p)
    with open(path, "wb") as o:
        o.write(b"VCRV" + struct.pack("<4I", 1, len(counts), sum(counts), 7))
        o.write(counts.tobytes())
        o.write(flat.tobytes())
    return sum(counts) - len(counts)


def write_curves_text(path, strands):
    with open(path, "w") as o:
        o.write("# written by scenes/make_film_materials.py\ncurves 1 color\n")
        for s in strands:
            o.write("strand %d\n" % len(s))
            for p in s:
                o.write("%.7f %.7f %.7f %.6f %.4f %.4f %.4f\n" % p)


STUDIO = """  integrator path
  tonemap agx
  exposure 0.6
  environment ../models/hdri/studio_small_09_2k.hdr
  environment_rotate -100
  environment_intensity 1
  environment_visible off
"""

VIEW = """  begin_view
    eye 0.26 0.07 0.40
    coi 0 0.0 0
    up 0 1 0
    vwidth 0.62
    focal 1
    aspect 1.33333333
    xres 800
    n 8
  end_view
"""

# the turning head whole, with its strands and a rim of air on every side
HEAD_VIEW = VIEW.replace("coi 0 0.0 0", "coi 0 0.012 0").replace("vwidth 0.62", "vwidth 0.82")

FLOOR = """    begin_poly
      vertex -3 -0.16 -3
      vertex  3 -0.16 -3
      vertex  3 -0.16  3
      vertex -3 -0.16  3
      poly 3 2 1 0
      transform 1 0 0 0
                0 1 0 0
                0 0 1 0
                0 0 0 1
      begin_material
        color 0.35 0.35 0.35
        ambient .1 .1 .1
        phong 10
        specular 0
      end_material
    end_poly
"""

PLAIN_SKIN = """      begin_material
        color 0.62 0.42 0.33
        ambient .05 .05 .05
        phong 10
        specular 0
      end_material
"""

HAIR_MAT = """      begin_material
        hair_color 0.3 0.18 0.08
        hair_roughness 0.3
        hair_azimuthal_roughness 0.3
      end_material
"""

FUZZ_MAT = """      begin_material
        hair_color 0.85 0.75 0.6
        hair_roughness 0.4
        hair_azimuthal_roughness 0.4
      end_material
"""


def curves_scene():
    """strands through zigzag points, a bead on every point: two thick single strands (the
    shape and the taper), three locks of 500 thin ones (the colours: one fibre alone is
    nearly clear, a lock shows the colour its points carry)"""
    cols = [(0.7, 0.03, 0.03), (0.7, 0.5, 0.03), (0.05, 0.5, 0.05), (0.03, 0.45, 0.6), (0.05, 0.08, 0.7), (0.6, 0.05, 0.6), (0.85, 0.85, 0.85)]
    rng = random.Random(7)
    strands, beads = [], ""
    for i in range(5):
        npts = 3 + i                      # 3 .. 7 points
        x0 = -0.08 + 0.04 * i
        lock = i >= 2
        centre = []
        for k in range(npts):
            s = k / (npts - 1)
            centre.append((x0 + (0.012 if k % 2 else -0.012), 0.07 - 0.14 * s, 0.01 * math.sin(3.0 * s + i),
                           0.004 + (0.0008 - 0.004) * s))
        for x, y, z, r in centre:
            beads += ("    begin_sphere\n      position %.5f %.5f %.5f\n      radius %.5f\n      begin_material\n"
                      "        color 0.02 0.02 0.02\n        ambient 0 0 0\n        phong 10\n        specular 0\n      end_material\n    end_sphere\n"
                      % (x, y, z - (0.006 if lock else 0.0), r * (0.6 if lock else 1.35)))
        if not lock:
            strands.append([c + cols[k] for k, c in enumerate(centre)])
            continue
        for j in range(500):
            # a fibre of the lock: the centre line moved by a point of a disc that narrows as the lock does
            a, rr = 2 * math.pi * rng.random(), math.sqrt(rng.random())
            strands.append([(x + r * rr * math.cos(a), y, z + r * rr * math.sin(a), 0.00012 + (0.00004 - 0.00012) * k / (npts - 1)) + cols[k]
                            for k, (x, y, z, r) in enumerate(centre)])
    write_curves_text(os.path.join(out, "five.txt"), strands)
    view = VIEW.replace("eye 0.26 0.07 0.40", "eye 0 0 0.5").replace("vwidth 0.62", "vwidth 0.5")
    return ("# scenes/film_curves.ray: strands given point by point (`curves`, text file). Left two: one thick strand each,\n"
            "#  through the middle of its beads, tapering. Right three: locks of 500 thin strands, a new colour at every point\n"
            "#  (red, yellow, green, cyan, blue, magenta, white from the top); their beads sit behind them\n"
            "# Written by scenes/make_film_materials.py (edit that, not this). Needs make fetch-hdri.\n"
            "begin_frame\n\n%s\n  begin_scene\n    background .05 .05 .06\n    background2 .09 .09 .1\n\n%s\n%s"
            "    begin_hair\n      curves film/five.txt\n%s    end_hair\n  end_scene\n\n%send_frame\n"
            % (STUDIO, FLOOR.replace("-0.16", "-0.4"), beads, HAIR_MAT, view))


def enc(c):
    """a linear colour as the scene's `color` words (sRGB encoded)"""
    return " ".join("%.4f" % (12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055) for x in c)


# Jensen et al. 2001 Fig. 5(b), "Skin2": diffuse reflectance A = 0.63 0.44 0.34; its mean free path
#  l = 1 / (sigma_s' + sigma_a) = 1 / (1.09 + 0.013), 1 / (1.59 + 0.070), 1 / (1.79 + 0.145) mm (derived).
#  `subsurface` takes the profile width d, and the walk's mean free path is d s with
#  s = 1.9 - A + 3.5 (A - 0.8)^2 (src/gpu/shared/sss_walk.h), so d = l / s (derived)
SKIN_COLOUR = (0.63, 0.44, 0.34)
SKIN_MFP = (1 / (1.09 + 0.013), 1 / (1.59 + 0.070), 1 / (1.79 + 0.145))
SKIN_UNDER = "        subsurface %s 0.001 1\n" % " ".join(
    "%.3f" % (l / (1.9 - a + 3.5 * (a - 0.8) ** 2)) for l, a in zip(SKIN_MFP, SKIN_COLOUR))


def skin_scene():
    """three heads: the plain material with the walk and its one highlight; `skin` (two lobes,
    the index's Fresnel); `skin` with the fuzz"""
    mats = [
        "        color %s\n        ambient 0 0 0\n        specular 1\n        phong 31\n%s" % (enc(SKIN_COLOUR), SKIN_UNDER),
        "        color %s\n        ambient 0 0 0\n        skin\n%s" % (enc(SKIN_COLOUR), SKIN_UNDER),
        "        color %s\n        ambient 0 0 0\n        skin\n        sheen 1\n        sheen_roughness 0.5\n%s" % (enc(SKIN_COLOUR), SKIN_UNDER),
    ]
    body = ""
    for i, m in enumerate(mats):
        body += ("    begin_mesh\n      file film/head_rest.obj\n      translate %.3f 0 0\n      smooth 1\n"
                 "      begin_material\n%s      end_material\n    end_mesh\n" % (0.19 * (i - 1), m))
    view = VIEW.replace("eye 0.26 0.07 0.40", "eye 0 0.05 0.7").replace("vwidth 0.62", "vwidth 0.95").replace("aspect 1.33333333", "aspect 2").replace("xres 800", "xres 1200")
    return ("# scenes/film_skin.ray: skin (src/skin.h). Left: the plain material, one highlight lobe (phong 31: alpha 0.126,\n"
            "#  F0 0.04) over the subsurface walk. Middle: `skin`, its two lobes (alpha 0.25 and 0.125, 85 : 15, index 1.4).\n"
            "#  Right: `skin` with the fuzz (sheen 1). Colour and mean free path: Jensen et al. 2001, Skin2 (the profile\n"
            "#  width written is that mean free path over s(colour), as the walk reads it).\n"
            "# Written by scenes/make_film_materials.py (edit that, not this). Needs make fetch-hdri.\n"
            "begin_frame\n\n%s\n  begin_scene\n    background .05 .05 .06\n    background2 .09 .09 .1\n\n%s\n%s  end_scene\n\n%send_frame\n"
            % (STUDIO, FLOOR, body, view))


def write_png(path, w, h, rows):
    """8-bit RGB PNG; rows: h byte strings of 3 w bytes, the top row first"""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    raw = b"".join(b"\x00" + r for r in rows)
    with open(path, "wb") as o:
        o.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def grey_png(path, w, h, value):
    """value(i, j) in 0..1 (i across, j down from the top) as a grey 8-bit PNG"""
    rows = []
    for j in range(h):
        rows.append(b"".join(bytes([max(0, min(255, int(round(255 * value(i, j)))))]) * 3 for i in range(w)))
    write_png(path, w, h, rows)


# the pore tile (TEST VALUES, not a measurement of skin): PORE_N texels of PORE_TEXEL metres, a
#  pit every PORE_PITCH texels (jittered), each a Gaussian dip PORE_DEPTH texels deep and
#  PORE_SIGMA texels wide. Pits a fifth of a millimetre apart and 28 um deep
PORE_N, PORE_TEXEL, PORE_PITCH, PORE_SIGMA, PORE_DEPTH = 1024, 0.000025, 8, 1.6, 1.1


def pore_tile(path):
    """a periodic tangent-space normal map (OpenGL: red = +u, green = +v, v up) of the pits.
    Returns the slope variance per axis of the map as the renderer decodes it (8 bits)"""
    n = PORE_N
    h = [0.0] * (n * n)
    rng = random.Random(5)
    reach = int(math.ceil(3.5 * PORE_SIGMA))
    for gy in range(n // PORE_PITCH):
        for gx in range(n // PORE_PITCH):
            cx = (gx + 0.15 + 0.7 * rng.random()) * PORE_PITCH
            cy = (gy + 0.15 + 0.7 * rng.random()) * PORE_PITCH
            depth = PORE_DEPTH * (0.6 + 0.8 * rng.random())
            x0, y0 = int(cx), int(cy)
            for y in range(y0 - reach, y0 + reach + 1):
                row = (y % n) * n
                dy2 = (y - cy) ** 2
                for x in range(x0 - reach, x0 + reach + 1):
                    h[row + x % n] -= depth * math.exp(-((x - cx) ** 2 + dy2) / (2 * PORE_SIGMA ** 2))
    rows = []
    sx = sy = sxx = 0.0
    for j in range(n):          # image row j (from the top): v falls as j grows
        up, dn = ((j - 1) % n) * n, ((j + 1) % n) * n
        row = j * n
        b = bytearray(3 * n)
        for i in range(n):
            # heights are in texels, so central differences are the slopes
            du = 0.5 * (h[row + (i + 1) % n] - h[row + (i - 1) % n])
            dv = 0.5 * (h[up + i] - h[dn + i])
            L = math.sqrt(du * du + dv * dv + 1)
            c = [int(round(255 * (0.5 - 0.5 * du / L))), int(round(255 * (0.5 - 0.5 * dv / L))), int(round(255 * (0.5 + 0.5 / L)))]
            b[3 * i:3 * i + 3] = bytes(c)
            # as image_texture::slopeMoments reads it back
            z = max(0.1, 2 * c[2] / 255 - 1)
            a, e = -(2 * c[0] / 255 - 1) / z, -(2 * c[1] / 255 - 1) / z
            sx += a
            sy += e
            sxx += a * a + e * e
        rows.append(bytes(b))
    write_png(path, n, n, rows)
    m = n * n
    return 0.5 * (sxx / m - (sx / m) ** 2 - (sy / m) ** 2)


# the head's size in UV: around it (u) and from crown to chin (v), metres (Ramanujan's ellipse)
def _ellipse(a, b):
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


HEAD_U, HEAD_V = _ellipse(AX, AZ), 0.5 * _ellipse(AY, 0.5 * (AX + AZ))

SUN = """    begin_light
      direction %s
      color %s
    end_light
"""


def head(x, material, extra=""):
    return ("    begin_mesh\n      file film/head_rest.obj\n      translate %.3f 0 0\n%s      smooth 1\n"
            "      begin_material\n%s      end_material\n    end_mesh\n" % (x, extra, material))


def maps_scene():
    """roughness_map and specular_map: on skin, on the plain material, on a plastic and a metal"""
    # roughness in 8 bands around the head: 0.3 and 0.7 (alpha 0.09 and 0.49)
    grey_png(os.path.join(out, "rough_bands.png"), 64, 8, lambda i, j: 0.3 if (i // 8) % 2 else 0.7)
    # the highlight's strength in squares: 1 and 0.15
    grey_png(os.path.join(out, "spec_squares.png"), 64, 64, lambda i, j: 1.0 if ((i // 4) + (j // 8)) % 2 else 0.15)
    skin = "        color %s\n        ambient 0 0 0\n        skin\n%s" % (enc(SKIN_COLOUR), SKIN_UNDER)
    mats = [
        skin + "        roughness_map film/rough_bands.png\n",
        skin + "        specular_map film/spec_squares.png\n",
        "        color 0.05 0.05 0.06\n        ambient 0 0 0\n        specular 1\n        phong 31\n"
        "        roughness_map film/rough_bands.png\n        specular_map film/spec_squares.png\n",
        "        color 0.45 0.07 0.05\n        ambient 0 0 0\n        plastic\n        roughness 0.5\n"
        "        roughness_map film/rough_bands.png\n",
        "        color 1 1 1\n        ambient 0 0 0\n        metal gold\n        roughness 0.5\n"
        "        roughness_map film/rough_bands.png\n",
    ]
    body = SUN % ("-0.35 0.45 0.82", "1.5 1.5 1.5") + "".join(head(0.175 * (i - 2), m) for i, m in enumerate(mats))
    view = VIEW.replace("eye 0.26 0.07 0.40", "eye 0 0.05 0.7").replace("vwidth 0.62", "vwidth 1.32").replace("aspect 1.33333333", "aspect 2.5").replace("xres 800", "xres 1500")
    return ("# scenes/film_maps.ray: the highlight's maps (src/material.h). From the left: skin with `roughness_map` (bands around\n"
            "#  the head: roughness 0.7 and 0.3); skin with `specular_map` (squares: the highlight at 1 and at 0.15); both on the\n"
            "#  plain material (dark, so the highlight is what shows); the bands on a plastic; the bands on a metal\n"
            "# Written by scenes/make_film_materials.py (edit that, not this). Needs make fetch-hdri.\n"
            "begin_frame\n\n%s\n  begin_scene\n    background .05 .05 .06\n    background2 .09 .09 .1\n\n%s\n%s  end_scene\n\n%send_frame\n"
            % (STUDIO.replace("environment_intensity 1", "environment_intensity 0.3").replace("exposure 0.6", "exposure 0"), FLOOR, body, view))


def pores_scenes(var):
    """bump_roughness: (wide, close). A small sun, so the highlight's width is the lobe's"""
    su, sv = HEAD_U / (PORE_N * PORE_TEXEL), HEAD_V / (PORE_N * PORE_TEXEL)
    # a dark base colour (test value), so that the highlight is what shows
    mat = ("        color 0.05 0.04 0.035\n        ambient 0 0 0\n        skin\n        normal_map film/pores.png\n"
           "        uv_scale %.3f %.3f\n" % (su, sv))
    studio = STUDIO.replace("environment_intensity 1", "environment_intensity 0.15").replace("exposure 0.6", "exposure 0")
    sun = SUN % ("-0.35 0.45 0.82", "8 8 8")
    note = ("#  The pores: film/pores.png, pits %.2f mm apart and %.0f um deep (test values); slope variance per axis %.4f\n"
            "#  (computed from the file), so `bump_roughness on` takes the lobes from alpha 0.25 and 0.125 to %.3f and %.3f\n"
            "#  where the pixel resolves none of it (Hery, Kass, Ling 2014 Eq. 3)\n"
            % (PORE_PITCH * PORE_TEXEL * 1000, PORE_DEPTH * PORE_TEXEL * 1e6, var,
               math.sqrt(0.25 ** 2 + 2 * var), math.sqrt(0.125 ** 2 + 2 * var)))
    wide_view = VIEW.replace("eye 0.26 0.07 0.40", "eye 0 0.05 0.7").replace("vwidth 0.62", "vwidth 0.95").replace("aspect 1.33333333", "aspect 2").replace("xres 800", "xres 400")
    wide = ("# scenes/film_pores.ray: bump turned into roughness (src/skin.h), the wide shot: a pixel is 1.7 mm of skin.\n"
            "#  Left head `bump_roughness off`: the pores average away and the highlight is too tight and too bright.\n"
            "#  Right head `on`. The truth: this scene with --texture-filter off (each sample reads the map as it is).\n"
            "%s# Written by scenes/make_film_materials.py (edit that, not this). Needs make fetch-hdri.\n"
            "begin_frame\n\n%s\n  begin_scene\n    background .05 .05 .06\n    background2 .09 .09 .1\n\n%s%s\n%s%s  end_scene\n\n%send_frame\n"
            % (note, studio, sun, FLOOR, head(-0.095, mat + "        bump_roughness off\n"),
               head(0.095, mat + "        bump_roughness on\n"), wide_view))
    # the close shot: 40 mm of the right head around its highlight
    close_view = VIEW.replace("eye 0.26 0.07 0.40", "eye 0.045 0.075 0.5").replace("coi 0 0.0 0", "coi 0.075 0.035 0.08").replace("vwidth 0.62", "vwidth 0.095").replace("xres 800", "xres 800")
    close = ("# scenes/film_pores_close.ray: the right head of film_pores.ray from close: 40 mm of skin, the pores themselves.\n"
             "%s# Written by scenes/make_film_materials.py (edit that, not this). Needs make fetch-hdri.\n"
             "begin_frame\n\n%s\n  begin_scene\n    background .05 .05 .06\n    background2 .09 .09 .1\n\n%s%s\n%s  end_scene\n\n%send_frame\n"
             % (note, studio, sun, FLOOR, head(0.095, mat + "        bump_roughness on\n"), close_view))
    return wide, close


def key_times(frame):
    return [frame + SHUTTER * (k / (KEYS - 1) - 0.5) for k in range(KEYS)]


def mesh_block(frame, moving, material):
    names = ["film/head_%s.obj" % ("%.4f" % t) for t in (key_times(frame) if moving else [frame + 0.0 - SHUTTER / 2])]
    s = "    begin_mesh\n      file %s\n" % names[0]
    for n in names[1:]:
        s += "      motion_file %s\n" % n
    return s + "      smooth 1\n      deforming\n" + material + "    end_mesh\n"


def strands_blocks():
    return ("""    begin_hair
      curves film/groom.vcrv
      rest_file film/head_rest.obj
""" + HAIR_MAT + """    end_hair
""", """    begin_hair
      on_previous
      rest_file film/head_rest.obj
      count 60000
      length 0.0025
      length_jitter 0.4
      root_width 0.00006
      tip_width 0.00002
      spread 0.5
      segments 4
      seed 3
""" + FUZZ_MAT + """    end_hair
""")


def scene(title, frame, moving, material=PLAIN_SKIN, extra="", view=VIEW):
    groomed, fuzz = strands_blocks()
    # both strand blocks follow the mesh: hair blocks in between do not count as "previous"
    return ("# %s\n# Written by scenes/make_film_materials.py (edit that, not this). Needs make fetch-hdri.\n"
            "begin_frame\n\n%s\n  begin_scene\n    background .05 .05 .06\n    background2 .09 .09 .1\n\n%s\n%s%s%s  end_scene\n\n%send_frame\n"
            % (title, STUDIO + extra, FLOOR, mesh_block(frame, moving, material), fuzz, groomed, view))


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    v, vt, f = head_mesh()
    write_obj(os.path.join(out, "head_rest.obj"), v, vt, f)
    for fr in range(frames):
        for t in key_times(fr):
            write_obj(os.path.join(out, "head_%.4f.obj" % t), [pose(p, t) for p in v], vt, f)
    rng = random.Random(194)
    strands = groom(rng, 30000)
    write_curves(os.path.join(out, "groom.vcrv"), strands)
    write_curves_text(os.path.join(out, "groom_small.txt"), strands[:200])
    for name, moving in (("film_strands", True), ("film_strands_still", False)):
        with open(os.path.join(here, name + ".ray"), "w") as o:
            o.write(scene("scenes/%s.ray: groomed strands and a fuzz tied to a head that nods and turns%s"
                          % (name, " in the shutter (3 keys)" if moving else ", the shutter closed"), 0, moving))
    # the turning head: skin under the same strands and fuzz, one scene a frame
    skin_mat = ("      begin_material\n        color %s\n        ambient 0 0 0\n        skin\n%s      end_material\n"
                % (enc(SKIN_COLOUR), SKIN_UNDER))
    for fr in range(frames):
        with open(os.path.join(here, "film_head_%02d.ray" % fr), "w") as o:
            o.write(scene("scenes/film_head_%02d.ray: the turning head, frame %d of a shot (%g degrees a frame, the shutter open %g of it,\n"
                          "#  %d keys): `skin` (two lobes over the subsurface walk; Jensen 2001 Skin2), groomed strands and a fuzz of\n"
                          "#  60000 short strands, both tied to the mesh. All frames: python3 scenes/make_film_materials.py 4"
                          % (fr, fr, TURN, SHUTTER, KEYS), fr, True, material=skin_mat, view=HEAD_VIEW))
    # the card's memory: the still head under a groom of sys.argv[2] strands (250000 = 2 million pieces)
    if len(sys.argv) > 2:
        many = int(sys.argv[2])
        pieces = write_curves_many(os.path.join(out, "groom_big.vcrv"), random.Random(195), many)
        with open(os.path.join(here, "film_head_big.ray"), "w") as o:
            o.write(scene("scenes/film_head_big.ray: the head of film_head_00.ray, the shutter closed, under a groom of %d strands\n"
                          "#  (%d pieces; with the fuzz's 240000): does it fit the card's memory. python3 scenes/make_film_materials.py 1 %d"
                          % (many, pieces, many), 0, False, material=skin_mat).replace("film/groom.vcrv", "film/groom_big.vcrv"))
    with open(os.path.join(here, "film_curves.ray"), "w") as o:
        o.write(curves_scene())
    with open(os.path.join(here, "film_skin.ray"), "w") as o:
        o.write(skin_scene())
    with open(os.path.join(here, "film_maps.ray"), "w") as o:
        o.write(maps_scene())
    var = pore_tile(os.path.join(out, "pores.png"))
    wide, close = pores_scenes(var)
    with open(os.path.join(here, "film_pores.ray"), "w") as o:
        o.write(wide)
    with open(os.path.join(here, "film_pores_close.ray"), "w") as o:
        o.write(close)
    print("pores: slope variance per axis %.4f" % var)
    print("wrote scenes/film_strands*.ray and scenes/film/ (%d strands, %d triangles)" % (len(strands), len(f)))


if __name__ == "__main__":
    main()
