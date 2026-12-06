"""Build the deforming-mesh test shot: a plain jointed figure walks past a wall, pillars
and a crate, cel shaded, for export_verdigray.py --animation (mrt-75).

    flatpak run org.blender.Blender -b --factory-startup \\
        --python tools/blender/make_walker.py -- OUT.blend

The figure is one mesh (tubes and a ball, four material slots) skinned to a 12-bone
armature by hand-set weights that blend over the knees, elbows, hips and shoulders, so
it bends rather than breaks at the joints. The walk is keyed on every frame from a
formula (one stride per second, 2 s, Blender frames 1-48 at 24 fps), the armature moves
forward under it, and the camera dollies beside it with a Track To on the figure's
chest: the export has a deforming mesh, a moving camera, and static geometry. All of it
is made here, so it is ours to publish (CC0).

Materials carry their Verdigray words in a `verdigray` custom property (the cel words
tone_bands and edge_pixels), and the scene's `verdigray` property asks for the Whitted
integrator without a tone map, as scenes/cel_bust.ray does.
"""

import math
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

FPS, FIRST, LAST = 24, 1, 48
STRIDE_S = 1.0                       # seconds per two steps
SPEED = 1.3                          # metres per second
INK = "edge_color .07 .05 .05; edge_pixels 2; edge_crease 70"


def cel(color, lit, shadow, bands=3, extra=""):
    return ("color %s; phong 30; specular 0 0 0; ambient 0 0 0; tone_bands %d; tone_lit %s; "
            "tone_shadow %s; %s%s" % (color, bands, lit, shadow, INK, ("; " + extra) if extra else ""))


def material(name, words, viewport):
    m = bpy.data.materials.new(name)
    m["verdigray"] = words
    m.diffuse_color = viewport + (1.0,)
    return m


def make_materials():
    return {
    "skin":  material("skin", cel(".86 .64 .50", ".96 .76 .62", ".62 .44 .42"), (0.86, 0.64, 0.5)),
    "shirt": material("shirt", cel(".25 .45 .70", ".34 .58 .86", ".16 .24 .44"), (0.25, 0.45, 0.7)),
    "pants": material("pants", cel(".30 .28 .26", ".44 .41 .38", ".18 .17 .19"), (0.3, 0.28, 0.26)),
    "shoes": material("shoes", cel(".50 .22 .14", ".66 .32 .20", ".30 .14 .12", 2), (0.5, 0.22, 0.14)),
    "ground": material("ground", cel(".62 .66 .52", ".74 .78 .62", ".46 .52 .50", 2), (0.62, 0.66, 0.52)),
    "stone": material("stone", cel(".78 .70 .58", ".90 .82 .68", ".52 .50 .52", 3), (0.78, 0.7, 0.58)),
    "crate": material("crate", cel(".70 .50 .26", ".84 .62 .34", ".44 .32 .24", 2), (0.7, 0.5, 0.26)),
    }


MATS = {}                            # made by main(), after the factory reset
SLOTS = ["skin", "shirt", "pants", "shoes"]


def clamp01(x):
    return max(0.0, min(1.0, x))


# ------------------------------------------------------------------ figure mesh
class Figure:
    """One bmesh of tubes; per vertex its bone weights."""

    def __init__(self):
        self.bm = bmesh.new()
        self.weights = []            # parallel to bm.verts: {bone: w}
        self.slots = SLOTS

    def tube(self, p0, p1, r0, r1, mat, weigh, rings=14, seg=14, squash=1.0):
        """A capped tube from p0 to p1 (radius r0 -> r1); weigh(t, point) -> {bone: w}."""
        p0, p1 = Vector(p0), Vector(p1)
        axis = (p1 - p0).normalized()
        side = axis.orthogonal().normalized()
        up = axis.cross(side).normalized()
        ringv = []
        for i in range(rings + 1):
            t = i / rings
            c = p0.lerp(p1, t)
            r = r0 + (r1 - r0) * t
            ring = []
            for k in range(seg):
                a = 2 * math.pi * k / seg
                p = c + side * (math.cos(a) * r) + up * (math.sin(a) * r * squash)
                ring.append(self.vert(p, weigh(t, p)))
            ringv.append(ring)
        idx = self.slots.index(mat)
        for i in range(rings):
            for k in range(seg):
                a, b = ringv[i][k], ringv[i][(k + 1) % seg]
                c, d = ringv[i + 1][(k + 1) % seg], ringv[i + 1][k]
                self.bm.faces.new((a, b, c, d)).material_index = idx
        for ring, flip in ((ringv[0], True), (ringv[-1], False)):
            f = self.bm.faces.new(ring[::-1] if flip else ring)
            f.material_index = idx

    def ball(self, center, radius, mat, bone):
        c = Vector(center)
        ret = bmesh.ops.create_uvsphere(self.bm, u_segments=20, v_segments=12, radius=radius,
                                        matrix=Matrix.Translation(c))
        idx = self.slots.index(mat)
        verts = ret["verts"]
        for f in {f for v in verts for f in v.link_faces}:
            f.material_index = idx
        self.weights += [{bone: 1.0} for _ in verts]

    def box(self, lo, hi, mat, bone):
        ret = bmesh.ops.create_cube(self.bm, size=1.0)
        lo, hi = Vector(lo), Vector(hi)
        for v in ret["verts"]:
            v.co = Vector((lo[i] + (hi[i] - lo[i]) * (v.co[i] + 0.5) for i in range(3)))
        for f in {f for v in ret["verts"] for f in v.link_faces}:
            f.material_index = self.slots.index(mat)
        self.weights += [{bone: 1.0} for _ in ret["verts"]]

    def vert(self, p, w):
        v = self.bm.verts.new(p)
        self.weights.append(w)
        return v


def blend(a, b, x, at, width):
    """{a: 1 - s, b: s}, s rising from 0 to 1 over at +- width (x decreasing past at)."""
    s = clamp01((at + width - x) / (2 * width))
    return {a: 1 - s, b: s} if 0 < s < 1 else ({b: 1.0} if s >= 1 else {a: 1.0})


def build_figure():
    F = Figure()
    HIP, KNEE, ANKLE = 0.95, 0.52, 0.09
    SHOULDER, ELBOW, WRIST = 1.42, 1.13, 0.86
    for side, y in (("L", 0.1), ("R", -0.1)):
        thigh, shin, foot = "thigh." + side, "shin." + side, "foot." + side
        # one tube hip to ankle: thigh above the knee, shin below, the hips at the top
        def leg_w(t, p, thigh=thigh, shin=shin):
            w = blend(thigh, shin, p.z, KNEE, 0.05)
            if p.z > HIP - 0.06:
                h = clamp01((p.z - (HIP - 0.06)) / 0.12)
                w = {k: v * (1 - h) for k, v in w.items()}
                w["hips"] = w.get("hips", 0) + h
            return w
        F.tube((0, y, HIP + 0.04), (0, y, ANKLE), 0.085, 0.05, "pants", leg_w, rings=24)
        F.box((-0.06, y - 0.055, 0.0), (0.17, y + 0.055, ANKLE + 0.02), "shoes", foot)
        # arms: upper arm and forearm, the shoulder blending into the chest
        ua, fa = "upperarm." + side, "forearm." + side
        ys = 0.25 if side == "L" else -0.25

        def arm_w(t, p, ua=ua, fa=fa):
            w = blend(ua, fa, p.z, ELBOW, 0.04)
            if p.z > SHOULDER - 0.05:
                h = clamp01((p.z - (SHOULDER - 0.05)) / 0.1)
                w = {k: v * (1 - h) for k, v in w.items()}
                w["chest"] = w.get("chest", 0) + h
            return w
        F.tube((0, ys, SHOULDER + 0.03), (0, ys, ELBOW + 0.02), 0.05, 0.045, "shirt", arm_w, rings=10)
        F.tube((0, ys, ELBOW + 0.03), (0, ys, WRIST), 0.042, 0.035, "skin", arm_w, rings=10)
        F.ball((0, ys, WRIST - 0.04), 0.045, "skin", fa)

    # torso: hips into chest, a little flattened front to back
    def torso_w(t, p):
        return blend("chest", "hips", p.z, 1.12, 0.08)
    F.tube((0, 0, 0.9), (0, 0, 1.48), 0.17, 0.2, "shirt", torso_w, rings=16, squash=0.62)
    F.tube((0, 0, 1.47), (0, 0, 1.56), 0.05, 0.05, "skin", lambda t, p: {"head": t, "chest": 1 - t}, rings=4)
    F.ball((0, 0, 1.66), 0.115, "skin", "head")
    F.box((0.08, -0.02, 1.62), (0.14, 0.02, 1.66), "skin", "head")     # a nose, to see which way it faces

    me = bpy.data.meshes.new("figure")
    F.bm.to_mesh(me)
    F.bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new("figure", me)
    for name in F.slots:
        ob.data.materials.append(MATS[name])
    bones = sorted({b for w in F.weights for b in w})
    groups = {b: ob.vertex_groups.new(name=b) for b in bones}
    for i, w in enumerate(F.weights):
        for b, x in w.items():
            if x > 0:
                groups[b].add([i], x, "REPLACE")
    return ob


def build_armature():
    arm = bpy.data.armatures.new("rig")
    ob = bpy.data.objects.new("rig", arm)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.edit_bones

    def bone(name, head, tail, parent=None):
        b = eb.new(name)
        b.head, b.tail = Vector(head), Vector(tail)
        b.roll = 0.0
        if parent:
            b.parent = eb[parent]
            b.use_connect = (b.head - eb[parent].tail).length < 1e-6
        return b

    bone("hips", (0, 0, 0.95), (0, 0, 1.12))
    bone("chest", (0, 0, 1.12), (0, 0, 1.47), "hips")
    bone("head", (0, 0, 1.47), (0, 0, 1.8), "chest")
    for side, y in (("L", 0.1), ("R", -0.1)):
        bone("thigh." + side, (0, y, 0.95), (0, y, 0.52), "hips")
        bone("shin." + side, (0, y, 0.52), (0, y, 0.09), "thigh." + side)
        bone("foot." + side, (0, y, 0.09), (0.16, y, 0.03), "shin." + side)
        ys = 0.25 if side == "L" else -0.25
        bone("upperarm." + side, (0, ys, 1.42), (0, ys, 1.13), "chest")
        bone("forearm." + side, (0, ys, 1.13), (0, ys, 0.82), "upperarm." + side)
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


def forward_sign(rig, bone):
    """+1 if a positive X rotation of this (downward) bone swings its tail toward +X."""
    pb = rig.pose.bones[bone]
    pb.rotation_mode = "XYZ"
    pb.rotation_euler = (0.4, 0, 0)
    bpy.context.view_layer.update()
    s = 1.0 if (rig.matrix_world @ pb.tail).x > (rig.matrix_world @ pb.head).x else -1.0
    pb.rotation_euler = (0, 0, 0)
    bpy.context.view_layer.update()
    return s


def animate(rig):
    sg = forward_sign(rig, "thigh.L")
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
    for f in range(FIRST, LAST + 1):
        t = (f - FIRST) / FPS
        ph = 2 * math.pi * t / STRIDE_S
        rig.location = (-1.2 + SPEED * t, 0.0, 0.0)
        rig.keyframe_insert("location", frame=f)
        hips = rig.pose.bones["hips"]
        hips.location = (0, 0.035 * abs(math.cos(ph)) - 0.03, 0)        # bone-local Y is up: a bob
        hips.rotation_euler = (0, 0.12 * math.sin(ph), 0)                  # the pelvis turns with the step
        hips.keyframe_insert("location", frame=f)
        hips.keyframe_insert("rotation_euler", frame=f)
        rig.pose.bones["chest"].rotation_euler = (sg * 0.06, -0.2 * math.sin(ph), 0)
        rig.pose.bones["chest"].keyframe_insert("rotation_euler", frame=f)
        rig.pose.bones["head"].rotation_euler = (0, 0.12 * math.sin(ph), 0)
        rig.pose.bones["head"].keyframe_insert("rotation_euler", frame=f)
        for side, off in (("L", 0.0), ("R", math.pi)):
            p = ph + off
            swing = 0.45 * math.sin(p)                                    # + forward
            knee = 0.08 + 0.85 * max(0.0, math.cos(p)) ** 1.5             # bends while the leg swings through
            foot = -0.25 * max(0.0, math.cos(p)) + 0.15 * max(0.0, -math.sin(p))
            arm = -0.35 * math.sin(p)
            for bone, ang in (("thigh." + side, swing), ("shin." + side, -knee), ("foot." + side, foot),
                              ("upperarm." + side, arm), ("forearm." + side, 0.3 + 0.2 * max(0.0, -arm * 2))):
                pb = rig.pose.bones[bone]
                pb.rotation_euler = (sg * ang, 0, 0)
                pb.keyframe_insert("rotation_euler", frame=f)


def box(name, lo, hi, mat):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    ret = bmesh.ops.create_cube(bm, size=1.0)
    for v in ret["verts"]:
        v.co = Vector((lo[i] + (hi[i] - lo[i]) * (v.co[i] + 0.5) for i in range(3)))
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(MATS[mat])
    bpy.context.scene.collection.objects.link(ob)
    return ob


def main():
    out = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "walker.blend"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    MATS.update(make_materials())
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = FPS, 1.0
    scene.frame_start, scene.frame_end = FIRST, LAST
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 640, 360, 100
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 9                       # n 3
    scene.view_settings.view_transform = "AgX"
    scene["verdigray"] = "integrator whitted; tonemap none"
    world = bpy.data.worlds.new("sky")
    world.color = (0.62, 0.74, 0.84)
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.36, 0.5, 0.66, 1.0)      # linear: a pale sky blue
    bg.inputs["Strength"].default_value = 1.0
    scene.world = world

    # the static set: ground, a low wall behind, three pillars, a crate in front
    box("ground", (-4, -3, -0.1), (5, 3, 0), "ground")
    box("wall", (-4, 1.6, 0), (5, 1.9, 0.9), "stone")
    for i, x in enumerate((-0.6, 1.0, 2.6)):
        box("pillar%d" % i, (x - 0.15, 1.0, 0), (x + 0.15, 1.3, 2.2), "stone")
    box("crate", (0.75, -1.05, 0), (1.25, -0.55, 0.5), "crate")

    rig = build_armature()
    fig = build_figure()
    scene.collection.objects.link(fig)
    fig.parent = rig
    mod = fig.modifiers.new("rig", "ARMATURE")
    mod.object = rig
    animate(rig)

    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 3.0
    sob = bpy.data.objects.new("sun", sun)
    sob.rotation_euler = (math.radians(50), 0, math.radians(-35))
    scene.collection.objects.link(sob)

    cam = bpy.data.cameras.new("cam")
    cam.lens = 35
    cob = bpy.data.objects.new("cam", cam)
    scene.collection.objects.link(cob)
    scene.camera = cob
    for f, x in ((FIRST, -0.8), (LAST, 1.8)):
        cob.location = (x, -4.0, 1.35)
        cob.keyframe_insert("location", frame=f)
    for fc in (cob.animation_data.action.fcurves if hasattr(cob.animation_data.action, "fcurves") else []):
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
    track = cob.constraints.new("TRACK_TO")
    track.target, track.subtarget = rig, "chest"
    track.track_axis, track.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"

    bpy.ops.wm.save_as_mainfile(filepath=out)
    print("make_walker: saved", out, flush=True)


main()
