"""Build tools/blender/test_room.blend, the scene the exporter is checked against.

    flatpak run org.blender.Blender -b --factory-startup --python tools/blender/make_test_room.py

A closed room with a window onto a generated sky, a ceiling area light, a floor
lamp (point light), a spot, a sun through the window, a textured floor, a glossy
sphere, a glass ball, a gold monkey on a normal-mapped block, a glowing cube.
"""

import math
import os

import bmesh
import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def image(name, rgb, is_float=False, data=False):
    """rgb: (h, w, 3), bottom row first. Packed into the .blend."""
    h, w, _ = rgb.shape
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=is_float)
    if data:
        img.colorspace_settings.name = "Non-Color"
    px = np.ones((h, w, 4), dtype=np.float32)
    px[..., :3] = rgb
    img.pixels.foreach_set(px.ravel())
    img.pack()
    return img


def planks():
    rng = np.random.default_rng(3)
    s = 512
    y, x = np.mgrid[0:s, 0:s]
    row = y // 64
    shift = rng.integers(0, s, 8)[row]
    board = ((x + shift) // 256) % 2 + row * 2
    tone = rng.uniform(0.75, 1.15, 32)[board % 32]
    grain = 1 + 0.07 * np.sin(y * 0.9 + 5 * np.sin(x * 0.02 + row))
    rgb = np.array([0.55, 0.38, 0.22]) * (tone * grain)[..., None]
    gap = (y % 64 < 3) | ((x + shift) % 256 < 3)
    rgb[gap] *= 0.45
    return image("planks", np.clip(rgb, 0, 1))


def studs():
    s = 256
    y, x = np.mgrid[0:s, 0:s]
    fx, fy = (x % 64) / 32.0 - 1, (y % 64) / 32.0 - 1
    r2 = fx * fx + fy * fy
    inside = r2 < 0.6
    n = np.dstack([np.where(inside, fx, 0), np.where(inside, fy, 0),
                   np.where(inside, np.sqrt(np.clip(1 - r2, 0, 1)), 1)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return image("studs_normal", n * 0.5 + 0.5, data=True)


def sky():
    """Blue gradient over brown ground, with a coloured post every 10 degrees
    of azimuth so a wrong turn of the map shows in the window."""
    w, h = 1024, 512
    v, u = np.mgrid[0:h, 0:w]
    elev = (v / (h - 1) - 0.5) * math.pi            # bottom row = straight down
    up = np.clip(elev / (math.pi / 2), 0, 1)[..., None]
    rgb = (1 - up) * np.array([0.75, 0.85, 1.0]) + up * np.array([0.12, 0.3, 0.8])
    rgb[elev < 0] = np.array([0.18, 0.13, 0.08])
    hues = np.array([[1, .1, .1], [1, .5, 0], [1, .9, 0], [.4, .9, 0], [0, .7, .2], [0, .8, .7],
                     [0, .5, 1], [.2, .2, 1], [.6, 0, 1], [1, 0, .8], [1, .2, .5], [.9, .9, .9]])
    seg = (u * 36 // w)
    top = math.radians(4) + (seg % 3) * math.radians(3)
    post = (np.abs((u * 36.0 / w) % 1 - 0.5) < 0.17) & (elev < top) & (elev > math.radians(-6))
    rgb[post] = hues[seg % 12][post]
    return image("sky", rgb.astype(np.float32) * 1.6, is_float=True)


def material(name, colour=(0.8, 0.8, 0.8), rough=0.5, **inputs):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    for key, val in inputs.items():
        b.inputs[key.replace("_", " ")].default_value = val
    return m


def textured(m, img, scale, normal=False, strength=1.0):
    t = m.node_tree
    b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
    coord = t.nodes.new("ShaderNodeTexCoord")
    mapping = t.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (scale, scale, 1)
    tex = t.nodes.new("ShaderNodeTexImage")
    tex.image = img
    t.links.new(coord.outputs["UV"], mapping.inputs["Vector"])
    t.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    if normal:
        nm = t.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = strength
        t.links.new(tex.outputs["Color"], nm.inputs["Color"])
        t.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    else:
        t.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    return m


def add(name, mesh, mat, loc=(0, 0, 0), smooth=False):
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    mesh.materials.append(mat)
    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
        # an edge sharper than 30 degrees stays sharp (Blender's own default for Smooth by Angle): the lamp
        #  pole's side was smoothed into its caps, and its metal gave off light that never came to it
        mesh.set_sharp_from_angle(angle=math.radians(30))
    scene.collection.objects.link(obj)
    return obj


def quad(name, pts, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(pts, [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for i, c in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[i].uv = c
    return add(name, me, mat)


def shape(name, make, mat, loc, smooth=True):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bm.loops.layers.uv.new()
    make(bm)
    bm.to_mesh(me)
    bm.free()
    return add(name, me, mat, loc, smooth)


def box(name, size, mat, loc):
    obj = shape(name, lambda bm: bmesh.ops.create_cube(bm, size=1, calc_uvs=True), mat, loc, False)
    obj.scale = size
    return obj


def light(name, kind, loc, energy, colour=(1, 1, 1), aim=None, **props):
    data = bpy.data.lights.new(name, kind)
    data.energy = energy
    data.color = colour
    for k, v in props.items():
        setattr(data, k, v)
    obj = bpy.data.objects.new(name, data)
    obj.location = loc
    if aim:
        obj.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(obj)
    return obj


white = material("white wall", (0.75, 0.73, 0.69), 0.8)
red = material("red wall", (0.45, 0.08, 0.06), 0.8)
green = material("green wall", (0.09, 0.28, 0.14), 0.8)
floor = textured(material("floor planks", rough=0.35), planks(), 2.0)

quad("floor", [(-3, -3, 0), (3, -3, 0), (3, 3, 0), (-3, 3, 0)], floor)
quad("ceiling", [(-3, -3, 3), (-3, 3, 3), (3, 3, 3), (3, -3, 3)], white)
quad("left wall", [(-3, -3, 0), (-3, 3, 0), (-3, 3, 3), (-3, -3, 3)], red)
quad("right wall", [(3, 3, 0), (3, -3, 0), (3, -3, 3), (3, 3, 3)], green)
quad("front wall", [(3, -3, 0), (-3, -3, 0), (-3, -3, 3), (3, -3, 3)], white)
# back wall around a window: x 0.4 .. 2.3, z 1.0 .. 2.3
for name, x0, x1, z0, z1 in (("back left", -3, 0.4, 0, 3), ("back right", 2.3, 3, 0, 3),
                             ("back under", 0.4, 2.3, 0, 1.0), ("back over", 0.4, 2.3, 2.3, 3)):
    quad(name, [(x0, 3, z0), (x1, 3, z0), (x1, 3, z1), (x0, 3, z1)], white)
frame = material("window frame", (0.55, 0.55, 0.55), 0.4)
box("mullion", (0.05, 0.05, 1.3), frame, (1.35, 3, 1.65))
box("transom", (1.9, 0.05, 0.05), frame, (1.35, 3, 1.65))

glossy = material("glossy blue", (0.03, 0.12, 0.6), 0.12, Coat_Weight=1.0, Coat_Roughness=0.03)
shape("glossy sphere", lambda bm: bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=0.45, calc_uvs=True),
      glossy, (-0.95, 0.5, 0.45))
glass = material("glass", (0.92, 0.98, 0.95), 0.0, Transmission_Weight=1.0, IOR=1.5)
shape("glass ball", lambda bm: bmesh.ops.create_icosphere(bm, subdivisions=5, radius=0.38, calc_uvs=True),
      glass, (0.15, -0.35, 0.381))
block = textured(material("studded block", (0.35, 0.35, 0.38), 0.45), studs(), 2.0, normal=True)
b = box("block", (0.85, 0.85, 0.6), block, (1.3, 0.75, 0.3))
b.rotation_euler.z = math.radians(25)
gold = material("gold", (0.9, 0.62, 0.22), 0.18, Metallic=1.0)
monkey = shape("monkey", lambda bm: bmesh.ops.create_monkey(bm, calc_uvs=True), gold, (1.3, 0.75, 0.98))
monkey.scale = (0.4, 0.4, 0.4)
monkey.rotation_euler = (math.radians(-12), 0, math.radians(-20))
sub = monkey.modifiers.new("subdivision", "SUBSURF")
sub.levels, sub.render_levels = 1, 3

# floor lamp: pole, open shade, bulb as a point light
steel = material("steel", (0.55, 0.56, 0.58), 0.3, Metallic=1.0)
shade = material("lamp shade", (0.8, 0.55, 0.3), 0.9, Sheen_Weight=0.5)


def cylinder(radius1, radius2, depth, caps=True, segments=48):
    return lambda bm: bmesh.ops.create_cone(bm, cap_ends=caps, segments=segments, radius1=radius1,
                                            radius2=radius2, depth=depth, calc_uvs=True)


shape("lamp foot", cylinder(0.24, 0.24, 0.05), steel, (-2.15, 1.75, 0.025), False)
shape("lamp pole", cylinder(0.025, 0.025, 1.45), steel, (-2.15, 1.75, 0.76))
shape("lamp shade", cylinder(0.34, 0.2, 0.38, False), shade, (-2.15, 1.75, 1.55))
light("lamp bulb", "POINT", (-2.15, 1.75, 1.52), 45, (1.0, 0.65, 0.35), shadow_soft_size=0.07)

glow = material("glow", (0.0, 0.0, 0.0), 0.5, Emission_Color=(0.2, 0.9, 1.0, 1), Emission_Strength=4.0)
g = box("glow cube", (0.2, 0.2, 0.2), glow, (-1.75, -0.2, 0.101))
g.rotation_euler.z = math.radians(30)

light("ceiling panel", "AREA", (-0.3, -0.1, 2.97), 70, (1.0, 0.96, 0.9), shape="RECTANGLE", size=1.4, size_y=0.8)
light("spot", "SPOT", (2.2, -0.6, 2.8), 90, (1.0, 0.9, 0.75), aim=(1.3, 0.75, 0.8),
      spot_size=math.radians(36), spot_blend=0.35, shadow_soft_size=0.04)
sun = light("sun", "SUN", (0, 6, 5), 9.0, (1.0, 0.92, 0.8), angle=math.radians(0.5))
sun.rotation_euler = Vector((-0.45, -0.7, -0.55)).to_track_quat("-Z", "Y").to_euler()

world = bpy.data.worlds.new("sky")
scene.world = world
world.use_nodes = True
t = world.node_tree
bg = next(n for n in t.nodes if n.type == "BACKGROUND")
env = t.nodes.new("ShaderNodeTexEnvironment")
env.image = sky()
mapping = t.nodes.new("ShaderNodeMapping")
mapping.inputs["Rotation"].default_value = (0, 0, math.radians(40))
coord = t.nodes.new("ShaderNodeTexCoord")
t.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
t.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
t.links.new(env.outputs["Color"], bg.inputs["Color"])
bg.inputs["Strength"].default_value = 1.0

cam_data = bpy.data.cameras.new("camera")
cam_data.lens = 28
cam_data.dof.use_dof = True
cam_data.dof.aperture_fstop = 1.4
cam = bpy.data.objects.new("camera", cam_data)
cam.location = (0.0, -2.9, 1.55)
cam.rotation_euler = (Vector((0.0, 0.5, 0.85)) - cam.location).to_track_quat("-Z", "Y").to_euler()
cam_data.dof.focus_distance = (Vector((0.15, 0.2, 0.6)) - cam.location).length
scene.collection.objects.link(cam)
scene.camera = cam

scene.render.engine = "CYCLES"
scene.render.resolution_x, scene.render.resolution_y = 960, 640
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8
scene.view_settings.view_transform = "AgX"

for screen in bpy.data.screens:      # the file browsers of the window layout remember the maker's own folder
    for area in screen.areas:
        for space in area.spaces:
            if space.type == "FILE_BROWSER" and space.params:
                space.params.directory = b"/" * 1000       # the field keeps what a shorter text does not cover
                space.params.directory = b"//"
bpy.context.preferences.filepaths.save_version = 0       # no .blend1 beside it
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "test_room.blend"), compress=True)
