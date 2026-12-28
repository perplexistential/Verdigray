"""Small writers for Verdigray .ray scenes, shared by the showcase generators beside this file."""
import math, os

HERE = os.path.dirname(os.path.abspath(__file__))
IDENTITY = "      transform 1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1\n"


def v(p):
    return " ".join("%.5g" % c for c in p)


def material(color, phong=1, specular=0, extra=()):
    lines = ["color " + v(color), "ambient 0 0 0", "phong %g" % phong, "specular %g" % specular] + list(extra)
    return "      begin_material\n" + "".join("        %s\n" % s for s in lines) + "      end_material\n"


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def poly(faces, mat):
    """faces: lists of (point, facing) as (points, normal hint); each is wound so its front looks along the hint."""
    verts, idx = [], []
    for pts, facing in faces:
        a = [pts[1][i] - pts[0][i] for i in range(3)]
        b = [pts[2][i] - pts[0][i] for i in range(3)]
        n = cross(a, b)
        if sum(n[i]*facing[i] for i in range(3)) < 0:
            pts = list(reversed(pts))
        start = len(verts)
        verts += list(pts)
        idx.append(list(range(start, start + len(pts))))
    s = "    begin_poly\n" + "".join("      vertex %s\n" % v(p) for p in verts)
    s += "".join("      poly %s\n" % " ".join(map(str, f)) for f in idx)
    return s + IDENTITY + mat + "    end_poly\n\n"


def quad(pts, facing, mat):
    return poly([(pts, facing)], mat)


def box(lo, hi, mat):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    c = lambda i: (x1 if i & 1 else x0, y1 if i & 2 else y0, z1 if i & 4 else z0)
    return poly([([c(0), c(1), c(3), c(2)], (0, 0, -1)), ([c(4), c(5), c(7), c(6)], (0, 0, 1)),
                 ([c(0), c(1), c(5), c(4)], (0, -1, 0)), ([c(2), c(3), c(7), c(6)], (0, 1, 0)),
                 ([c(0), c(2), c(6), c(4)], (-1, 0, 0)), ([c(1), c(3), c(7), c(5)], (1, 0, 0))], mat)


def sphere(center, radius, mat):
    return "    begin_sphere\n      position %s\n      radius %g\n%s    end_sphere\n\n" % (v(center), radius, mat)


def mesh(path, mat, scale=None, rotate=None, translate=None, smooth=True):
    s = '    begin_mesh\n      file "%s"\n' % path
    if smooth:
        s += "      smooth 1\n"
    if scale:
        s += "      scale %g\n" % scale
    if rotate:
        s += "      rotate %s\n" % v(rotate)
    if translate:
        s += "      translate %s\n" % v(translate)
    return s + mat + "    end_mesh\n\n"


def scene(name, header, settings, body, view, background=(0, 0, 0), background2=None):
    out = "".join("# %s\n" % line if line else "#\n" for line in header)
    out += "begin_frame\n\n" + "".join("  %s\n" % s for s in settings)
    out += "\n  begin_scene\n    background %s\n" % v(background)
    out += "    background2 %s\n" % v(background2) if background2 else ""
    out += "\n" + body + "  end_scene\n\n"
    out += "  begin_view\n" + "".join("    %s\n" % s for s in view) + "  end_view\n\nend_frame\n"
    with open(os.path.join(HERE, name), "w") as f:
        f.write(out)
    print("wrote", name)


def view(eye, coi, focal, xres, n, aspect=1, up=(0, 1, 0), extra=()):
    return ["coi " + v(coi), "eye " + v(eye), "vwidth 1", "aspect %g" % aspect, "xres %d" % xres,
            "focal %g" % focal, "up " + v(up), "n %d" % n] + list(extra)


def unit(vec):
    n = math.sqrt(sum(c * c for c in vec))
    return [c / n for c in vec]


def tube(points, radii, mat, sides=14):
    """A closed round stalk along a polyline, its radius given at each point."""
    rings = []
    for i, p in enumerate(points):
        a, b = points[max(i - 1, 0)], points[min(i + 1, len(points) - 1)]
        d = unit([b[k] - a[k] for k in range(3)])
        e = unit(cross(d, (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)))
        f = cross(d, e)
        rings.append([tuple(p[k] + radii[i] * (math.cos(j / sides * 2 * math.pi) * e[k]
                                              + math.sin(j / sides * 2 * math.pi) * f[k]) for k in range(3))
                      for j in range(sides)])
    faces = []
    for i in range(len(points) - 1):
        for j in range(sides):
            side = [rings[i][j], rings[i][(j + 1) % sides], rings[i + 1][(j + 1) % sides], rings[i + 1][j]]
            out = [(side[0][k] + side[2][k]) / 2 - (points[i][k] + points[i + 1][k]) / 2 for k in range(3)]
            faces.append((side, out))
    for end, other in ((0, 1), (len(points) - 1, len(points) - 2)):
        faces.append((rings[end], [points[end][k] - points[other][k] for k in range(3)]))
    return poly(faces, mat)


# ---- a true candle flame: the measured taper of scenes/make_fire.py (sources and checks there).
# Used by make_sss.py (candle) and scenes/wiki/make_fruit.py. No lamp stands beside it: its own soot is the light.
#   size    42 mm from the molten wax to the tip (Hamins, Bundy and Dillon, J. Fire Prot. Eng. 15, 2005: a 21 mm paraffin
#           taper), .86 cm wide (inside the 4-12 mm of Sunderland et al., Proc. Combust. Inst. 33 (2011) 2489)
#   heat    soot at 1700 K: chosen, inside 1673 K (Hamins) to 2000-2200 K (Thomsen et al. 2017), both read second-hand
#   light   1.5 cd: chosen, inside the measured 1.0-2.2 cd (Jou et al., Build. Environ. 2019, abstract). How much soot there
#           is was NOT measured: it is what gives the 1.5 cd
#   left out: the blue foot, though real; no measured value was found
FLAME_CD = 1.5
FLAME_R, FLAME_H, FLAME_FOOT = .43, 3.85, .35               # cm; the foot: how far above the molten wax it starts
FLAME_MIDDLE = FLAME_FOOT + .458 * FLAME_H                  # where the middle of its light is, by its shape
SOOT_K, SOOT_PER_CM = 1700.0, .7073                         # its absorption where thickest (make_fire.py works it out)


def _cie(l):
    """the CIE 1931 matching functions, the fit of src/spectrum.h"""
    def g(mu, s1, s2):
        return math.exp(-.5 * ((l - mu) / (s1 if l < mu else s2)) ** 2)
    return (1.056 * g(599.8, 37.9, 31.0) + .362 * g(442.0, 16.0, 26.7) - .065 * g(501.1, 20.4, 26.2),
            .821 * g(568.8, 46.9, 40.5) + .286 * g(530.9, 16.3, 31.1),
            1.217 * g(437.0, 11.8, 36.0) + .681 * g(459.0, 26.0, 13.8))


def _srgb(xyz):
    X, Y, Z = xyz
    return (3.2406 * X - 1.5372 * Y - .4986 * Z, -.9689 * X + 1.8758 * Y + .0415 * Z, .0557 * X - .2040 * Y + 1.0570 * Z)


_CIE = [(360.5 + i, _cie(360.5 + i)) for i in range(470)]


def _planck(l, T):
    """spectral radiance of a black body, W/(m^2 sr m), l in nm"""
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    return 2 * h * c * c / (l * 1e-9) ** 5 / math.expm1(h * c / (l * 1e-9 * k * T))


def _light(spectrum):
    """(linear sRGB, luminance in cd/m^2) of a spectral radiance"""
    xyz = [683.0 * 1e-9 * sum(spectrum(l) * m[i] for l, m in _CIE) for i in range(3)]
    return _srgb(xyz), xyz[1]


def _seen(spectrum):
    """the colour that a scene with spectra shows it in, 6504 K daylight as 1 1 1 (rgbOf in src/spectral.h)"""
    def raw(s):
        return [sum(max(0.0, _srgb(m)[c]) * s(l) for l, m in _CIE) for c in range(3)]
    return [a / b for a, b in zip(raw(spectrum), raw(lambda l: _planck(l, 6504.0)))]


def ember(nits):
    """the `emission` of a wick's glowing tip: char at 1203 K x .73, 108 cd/m^2 (D. K. Kim, PhD, Univ. of Maryland 2019:
    measured on wood embers, not on a wick). nits: how many cd/m^2 one unit of the scene's radiance is"""
    return "emission " + v([max(0.0, .73 * c / nits) for c in _light(lambda l: _planck(l, 1203.0))[0]])


def flame(wax, cm, nits, spectral=False):
    """The flame over this point of the molten wax; the scene needs `glow_along_ray on` and `aim_at_glow on`. cm: scene
    units in a centimetre; nits: cd/m^2 in one unit of radiance. spectral: its light by wavelength (`spectrum
    temperature`).

    Soot absorbs, and so glows, as 1 / wavelength; the renderer's gas is grey. In RGB that tilt goes into the colour of
    `emission`. By wavelength it goes into the temperature: soot at 1700 K has the spectrum of a black body at 1820 K,
    within 5 % from 420 to 700 nm. Its brightness is that of the 1700 K soot either way."""
    bb, nit = _light(lambda l: _planck(l, SOOT_K))
    if spectral:
        T = 1820.0
        c = _seen(lambda l: _planck(l, T))
        emission = (nit / nits * max(c) / (.2126 * c[0] + .7152 * c[1] + .0722 * c[2]),) * 3
    else:
        T = SOOT_K
        tilted, y = _light(lambda l: _planck(l, T) * 600.0 / l)
        emission = [t * nit / y / nits / (b / max(bb)) if b > 0 and t > 0 else 0.0 for t, b in zip(tilted, bb)]
    lines = ["teardrop %s  %.5g %.5g" % (v((wax[0], wax[1] + FLAME_FOOT * cm, wax[2])), FLAME_R * cm, FLAME_H * cm),
             "sway %.3g 0" % (.02 * cm), "albedo 0 0 0", "density %.5g" % (SOOT_PER_CM / cm), "edge_falloff 0.55",
             "inner_cone 0.80 0.52 0.96", "temperature %g %g" % (T, T), "temperature_noise 0",
             "emission %.4g %.4g %.4g" % tuple(emission)] + ["spectrum temperature"] * spectral
    return "    begin_volume\n" + "".join("      %s\n" % l for l in lines) + "    end_volume\n\n"
