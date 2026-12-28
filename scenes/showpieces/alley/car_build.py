"""scenes/showpieces/alley/car_build.py: the alley's dusty sedan, rear detail over the sheet blockout.

Run headless in Blender 5.2 on the blockout traced from the car's six-view model sheet
(the visual hull of its front, side, top and back views, at 5.2 m long; the sheet was
drawn for this scene, and neither it nor the .blend is in the repo):

    blender -b car_blockout.blend --python car_build.py -- OUT_DIR

It adds what the camera reads from behind, measured on the sheet's back view as fractions
of the body's width (u, from the image's left = +X) and height (v, from the ground):
tail lights with chrome bezels and dividers, the bumper with its overriders and valance,
the plate in its recess, the trunk lid's seams, the rear window, tyres and an exhaust.
Faces of the hull are split into body and glass by position. It writes one OBJ per
material into OUT_DIR (y up, the car's tail toward -z, centred on x and z, wheels on y=0):
car_body, car_glass, car_chrome, car_lens, car_plate, car_rubber, car_trim.
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

OUT = os.path.abspath(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else os.getcwd()

body = bpy.data.objects["alley_sedan_blockout"]
for ob in list(bpy.data.objects):          # drop the sheet reference images
    if ob is not body:
        bpy.data.objects.remove(ob)

me = body.data
xs = [v.co.x for v in me.vertices]
ys = [v.co.y for v in me.vertices]
zs = [v.co.z for v in me.vertices]
Y0, Y1 = min(ys), max(ys)                  # nose (-Y) .. tail (+Y)
L = Y1 - Y0
rear = [v.co for v in me.vertices if v.co.y > Y1 - 0.35 * L]
XW = max(abs(c.x) for c in rear)           # half-width at the rear (no mirror)
# the roof's height, over the middle of the cabin: the sheet's antenna (front and side views)
#  survives the hull as a thin spike on the front fender, so max(z) is not the roof
H = max(v.co.z for v in me.vertices if abs(v.co.x) < 0.4 and Y0 + 0.45 * L < v.co.y < Y0 + 0.7 * L)
bm = bmesh.new()
bm.from_mesh(me)
bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z > H + 0.02], context="FACES")
bm.to_mesh(me)
bm.free()
print("CAR length %.3f half-width %.3f height %.3f" % (L, XW, H))


def X(u):
    return XW - 2 * XW * u                 # back view: image left is +X


def Z(v):
    return v * H


def surface_y(x, z):
    """The tail's surface y at (x, z): cast from behind toward the nose."""
    ok, loc, nrm, idx = body.ray_cast(Vector((x, Y1 + 1.0, z)), Vector((0, -1, 0)))
    return loc.y if ok else Y1


# ---------------------------------------------------------------- materials by name (one OBJ each)
MATS = {}


def mat(name):
    if name not in MATS:
        MATS[name] = bpy.data.materials.new(name)
    return MATS[name]


for n in ("car_body", "car_glass", "car_chrome", "car_lens", "car_plate", "car_rubber", "car_trim"):
    mat(n)
me.materials.clear()
me.materials.append(mat("car_body"))
me.materials.append(mat("car_glass"))
# rear window and side glass, by face position and facing
for p in me.polygons:
    c, n = p.center, p.normal
    rear_win = False  # the hull's sloped window is stair-stepped: a separate pane goes over it (below)
    side_win = abs(n.x) > 0.4 and Z(0.7) < c.z < Z(0.95) and (Y0 + 0.36 * L) < c.y < (Y0 + 0.83 * L)
    p.material_index = 1 if (rear_win or side_win) else 0

PARTS = []  # (object, material name)


def box(name, lo, hi, material, bevel=0.0, segs=2):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((lo[i] + (v.co[i] + 0.5) * (hi[i] - lo[i]) for i in range(3)))
    m = bpy.data.meshes.new(name)
    bm.to_mesh(m)
    bm.free()
    ob = bpy.data.objects.new(name, m)
    bpy.context.scene.collection.objects.link(ob)
    if bevel > 0:
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = segs
        mod.limit_method = "NONE"
    PARTS.append((ob, material))
    return ob


def cylinder_y(name, x, y0, y1, z, r, material, segs=24):
    """A cylinder along y (exhaust)."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=r, depth=abs(y1 - y0),
                                        location=(x, (y0 + y1) / 2, z), rotation=(math.pi / 2, 0, 0))
    ob = bpy.context.active_object
    ob.name = name
    PARTS.append((ob, material))
    return ob


def tyre(name, x, y, r, w, material):
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=r, depth=w, location=(x, y, r),
                                        rotation=(0, math.pi / 2, 0))
    ob = bpy.context.active_object
    ob.name = name
    mod = ob.modifiers.new("bevel", "BEVEL")
    mod.width = r * 0.18
    mod.segments = 3
    PARTS.append((ob, material))
    return ob


# ---------------------------------------------------------------- tail lights (2 x 2 segments each)
for side, (u0, u1) in (("L", (0.059, 0.300)), ("R", (0.703, 0.940))):
    xa, xb = sorted((X(u0), X(u1)))
    za, zb = Z(0.43), Z(0.524)
    ys_ = surface_y((xa + xb) / 2, (za + zb) / 2)
    box("bezel_" + side, (xa - 0.012, ys_ - 0.03, za - 0.012), (xb + 0.012, ys_ + 0.012, zb + 0.012), "car_chrome", 0.004)
    box("lens_" + side, (xa, ys_ - 0.02, za), (xb, ys_ + 0.018, zb), "car_lens", 0.003)
    xm, zm = (xa + xb) / 2, (za + zb) / 2
    box("divv_" + side, (xm - 0.006, ys_, za), (xm + 0.006, ys_ + 0.024, zb), "car_chrome")
    box("divh_" + side, (xa, ys_, zm - 0.005), (xb, ys_ + 0.024, zm + 0.005), "car_chrome")

# ---------------------------------------------------------------- rear window: one pane laid on the slope
def pane(name, quads, material, lift=0.022):
    """Quads of (u, v) corners on the tail, projected onto the hull from behind and lifted off it."""
    bm = bmesh.new()
    for q in quads:
        vs = []
        for u, v in q:
            x, z = X(u), Z(v)
            vs.append(bm.verts.new((x, surface_y(x, z) + lift, z)))
        bm.faces.new(vs)
    m = bpy.data.meshes.new(name)
    bm.to_mesh(m)
    bm.free()
    ob = bpy.data.objects.new(name, m)
    bpy.context.scene.collection.objects.link(ob)
    PARTS.append((ob, material))


rows = [(0.725 + (0.95 - 0.725) * k / 6) for k in range(7)]
quads = []
for i in range(6):
    v0, v1 = rows[i], rows[i + 1]
    inset0, inset1 = 0.152 + 0.05 * (v0 - 0.725) / 0.225, 0.152 + 0.05 * (v1 - 0.725) / 0.225
    for j in range(8):
        ua0 = inset0 + (1 - 2 * inset0) * j / 8
        ub0 = inset0 + (1 - 2 * inset0) * (j + 1) / 8
        ua1 = inset1 + (1 - 2 * inset1) * j / 8
        ub1 = inset1 + (1 - 2 * inset1) * (j + 1) / 8
        quads.append([(ub0, v0), (ua0, v0), (ua1, v1), (ub1, v1)])   # counter-clockwise seen from behind
pane("rear_window", quads, "car_glass")

# ---------------------------------------------------------------- plate in its recess
pa, pb = sorted((X(0.413), X(0.583)))
ys_ = surface_y(0.0, Z(0.487))
box("plate_recess", (pa - 0.02, ys_ - 0.04, Z(0.44) - 0.01), (pb + 0.02, ys_ + 0.004, Z(0.534) + 0.01), "car_trim")
box("plate", (pa + 0.01, ys_ - 0.01, Z(0.448)), (pb - 0.01, ys_ + 0.008, Z(0.526)), "car_plate", 0.003)

# ---------------------------------------------------------------- bumper: chrome face, valance, overriders, wrap-around ends
yb = max(surface_y(0.0, Z(0.37)), surface_y(XW * 0.7, Z(0.37)))
box("bumper", (-XW - 0.02, yb - 0.10, Z(0.33)), (XW + 0.02, yb + 0.04, Z(0.417)), "car_chrome", 0.022, 3)
box("valance", (-XW + 0.04, yb - 0.12, Z(0.25)), (XW - 0.04, yb + 0.02, Z(0.335)), "car_chrome", 0.015, 2)
for u0, u1 in ((0.32, 0.35), (0.675, 0.70)):
    xa, xb = sorted((X(u0), X(u1)))
    box("overrider", (xa, yb - 0.06, Z(0.245)), (xb, yb + 0.07, Z(0.43)), "car_chrome", 0.012, 3)
for sx in (-1, 1):
    box("bumper_end", (sx * XW - 0.06 if sx > 0 else -XW - 0.02, yb - 0.38, Z(0.33)),
        (XW + 0.02 if sx > 0 else -XW + 0.06, yb - 0.05, Z(0.417)), "car_chrome", 0.02, 3)

# ---------------------------------------------------------------- trunk lid seams (thin dark grooves)
ylid = surface_y(0.0, Z(0.6))
xl, xr = sorted((X(0.116), X(0.884)))
box("seam_top", (xl, surface_y(0.0, Z(0.70)) - 0.006, Z(0.695)), (xr, surface_y(0.0, Z(0.70)) + 0.004, Z(0.705)), "car_trim")
for x in (xl, xr):
    box("seam_side", (x - 0.004, surface_y(x, Z(0.6)) - 0.006, Z(0.535)), (x + 0.004, surface_y(x, Z(0.6)) + 0.004, Z(0.70)), "car_trim")
box("keyhole", (-0.012, ylid - 0.004, Z(0.6) - 0.012), (0.012, ylid + 0.008, Z(0.6) + 0.012), "car_chrome", 0.004)

# ---------------------------------------------------------------- rear tyres, exhausts
for sx in (-1, 1):
    tyre("tyre", sx * (XW - 0.24), Y1 - 1.30, 0.32, 0.25, "car_rubber")
    tyre("tyre_front", sx * (XW - 0.24), Y1 - 4.10, 0.32, 0.25, "car_rubber")
cylinder_y("exhaust", X(0.18), yb - 0.5, yb + 0.03, Z(0.2), 0.03, "car_trim")

# ---------------------------------------------------------------- apply modifiers, export one OBJ per material
for ob, _ in PARTS:
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    for m in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    ob.select_set(False)
    ob.data.materials.clear()
    ob.data.materials.append(mat(_))

os.makedirs(OUT, exist_ok=True)


def export(objs, path):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True, forward_axis="NEGATIVE_Z", up_axis="Y",
                          export_materials=False, export_uv=False, export_normals=True, apply_modifiers=True)


# the hull: split body and glass into two meshes
bpy.ops.object.select_all(action="DESELECT")
bpy.context.view_layer.objects.active = body
body.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="DESELECT")
body.active_material_index = 1
bpy.ops.object.material_slot_select()
bpy.ops.mesh.separate(type="SELECTED")
bpy.ops.object.mode_set(mode="OBJECT")
glass = [o for o in bpy.context.selected_objects if o is not body][0]

groups = {"car_body": [body], "car_glass": [glass]}
for ob, m in PARTS:
    groups.setdefault(m, []).append(ob)
for name, objs in groups.items():
    p = os.path.join(OUT, name + ".obj")
    export(objs, p)
    print("CAR wrote", p, sum(len(o.data.polygons) for o in objs), "faces")
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "car_detail.blend"))
