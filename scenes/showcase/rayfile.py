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
