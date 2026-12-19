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


def sphere(center, radius, mat):
    return "    begin_sphere\n      position %s\n      radius %g\n%s    end_sphere\n\n" % (v(center), radius, mat)


def mesh(path, mat, transform=None, smooth=True):
    s = '    begin_mesh\n      file "%s"\n' % path
    if smooth:
        s += "      smooth 1\n"
    if transform:
        s += "      transform %s\n" % " ".join("%.6g" % c for c in transform)
    return s + mat + "    end_mesh\n\n"


def scene(name, header, settings, body, view, background=(0, 0, 0)):
    out = "".join("# %s\n" % line if line else "#\n" for line in header)
    out += "begin_frame\n\n" + "".join("  %s\n" % s for s in settings)
    out += "\n  begin_scene\n    background %s\n\n" % v(background) + body + "  end_scene\n\n"
    out += "  begin_view\n" + "".join("    %s\n" % s for s in view) + "  end_view\n\nend_frame\n"
    with open(os.path.join(HERE, name), "w") as f:
        f.write(out)
    print("wrote", name)


def view(eye, coi, focal, xres, n, aspect=1, up=(0, 1, 0), extra=()):
    return ["coi " + v(coi), "eye " + v(eye), "vwidth 1", "aspect %g" % aspect, "xres %d" % xres,
            "focal %g" % focal, "up " + v(up), "n %d" % n] + list(extra)
