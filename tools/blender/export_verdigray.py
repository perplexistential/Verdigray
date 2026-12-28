"""Export a Blender scene to a Verdigray .ray file and OBJ meshes.

    flatpak run org.blender.Blender -b file.blend \\
        --python tools/blender/export_verdigray.py -- out_dir [--samples N] [--width PX]

Writes out_dir/scene.ray, meshes/, textures/ and, if needed, an .hdr. Paths in
the .ray are relative, so render from inside out_dir.

    ... export_verdigray.py -- out_dir --animation [--frames FIRST:LAST]

exports the animation instead (the scene's frame range by default), for movie.py:

    ./movie.py out_dir/scene.ray --cwd out_dir [--gpu]

Every frame is evaluated (armatures, modifiers, shape keys, constraints, drivers) and
compared with the others, the way an Alembic or USD cache stores a mesh: what never
changes is written once, what does is written per frame.
  - A mesh whose evaluated world-space shape changes (a skinned character, or an object
    that moves: its transform is baked into the vertices) gets one OBJ per frame,
    meshes/NAME_0000.obj ..., named in the scene as `file meshes/NAME_{frame:04d}.obj`
    and marked `deforming`, so mray --gpu --sequence rebuilds only its acceleration
    structure from frame to frame (src/mesh.h). Every other mesh is one OBJ.
  - Any other number that changes (the camera's eye, look point and up, a light's
    position or colour, a material value) becomes a movie.py track with a key per frame,
    and the line reads it: `eye {eye_14}`. Keys sit exactly on the frame times, so each
    frame gets Blender's value for that frame.
  - Frame i of the movie is Blender frame FIRST + i, at FPS = render fps / fps_base.
With --raw the meshes are raw numbers, not OBJ text (raw_mesh.py): one shape file for the whole shot,
meshes/NAME.vshp (the block's `shape` line), and points files .vpts where the text has .obj. They keep all
of Blender's digits, where the text has six; a mesh whose faces change in the shot is an error then.
Motion blur (`--animation --shutter S [--shutter-keys K]`): the shutter is open for the fraction
S of a frame, centred on the frame (Blender's "Center on Frame"; 0.5 = a 180 degree shutter).
Each frame is also evaluated at K sub-frame times spread evenly over that interval (default 3:
two straight segments, so a flapping or turning part follows its arc, not one chord), and a
mesh that changes is written at each of them as meshes/NAME_<frame>.obj with the frame
number to 4 decimals (meshes/NAME_12.0000.obj, NAME_11.7500.obj ...), named in the scene as
`file meshes/NAME_{frame:.4f}.obj`. The animation block gets `shutter S`, `shutter_steps K-1`
and `shutter_position center`, so movie.py expands each frame at exactly those times and
gives the mesh its keys as `motion_file` lines (mesh.h): mray then intersects every ray of a
camera sample with the mesh where it is at that sample's time. Static meshes are unchanged.
movie.py --shutter 0 renders the same export unblurred (the on-frame files).
Not exported: motion blur of lights and materials, animated world or environment
maps (frame FIRST's), and objects that appear or vanish mid-shot (an error: hide them with a
material instead).

Hair Curves objects (the new Curves type, not particle hair) are written as begin_hair blocks
with `curves meshes/NAME.vcrv` (src/hair.h): every curve's points with their radius and, if the
object has a point attribute `hair_color` (or `color`; linear 0..1: the strand's reflectance
at that point), their colour. A curve attribute `ior` splits the object into one block per
value. The block's material is the first material's `verdigray` words (hair_bsdf.h: hair_color,
hair_roughness, hair_azimuthal_roughness, hair_scale_angle, hair_ior, or eumelanin /
pheomelanin), else its Principled Hair BSDF (by colour), else its viewport colour. The curve
is drawn through the points (a cubic spline), as Blender draws Catmull-Rom curves through them;
between the points the two splines differ slightly. In --animation the strands
are written as Blender has them on each frame (and, with --shutter, at each shutter time): where
they move (a surface deform, a parent, an armature), a file per time, `curves
meshes/NAME_{frame:.4f}.vcrv`, which movie.py turns into the block's `motion_curves` keys; so
the strands follow whatever Blender makes them follow. The curves must keep their count and
their points' counts through the shot.

A thin sheet of cloth that lets light through (mrt-194; src/cloth.h): a Mix Shader of a Diffuse
BSDF and a Translucent BSDF (either order) becomes `cloth F`, F the Translucent's share (Fac, or
1 - Fac); a Translucent BSDF alone is `cloth 1`. Cycles draws that setup as the same two
Lambertian lobes. Give both shaders the same colour (or the same image): that colour is all the
light the sheet scatters, both sides together. Colours that differ are folded into one, with a
warning (an image among them is then replaced by its mean colour). A share of 0 is written as a
plain matt surface, a share of 1 takes the Translucent's colour. The shaders' Normal inputs are
not exported. A doubled hem is two faces in the mesh, 5 mm apart or more (the card starts a ray
up to 2 mm off its face when the scene is a hundred units from the origin).

Skin and the highlight's maps (mrt-194; src/skin.h, src/material.h), from a Principled BSDF:
  - Subsurface Weight > 0 (not metallic, not glass) makes the material `skin`: the base colour
    (or its image) under two highlight lobes, with
      skin_ior       from IOR and a constant Specular IOR Level (F0 = F0(IOR) x 2 x level, as
                     Blender has it);
      skin_lobes     Roughness for the wide lobe, the tight one at half its alpha, 85 : 15 (the
                     renderer's default pair, Graham et al. 2013's forehead: Blender has one lobe);
      subsurface     Subsurface Radius x Scale is Cycles' mean free path per channel (Random Walk: sigma_t =
                     1 / radius: intern/cycles/kernel/integrator/subsurface_random_walk.h); the
                     renderer's word takes the profile width d with mean free path = d x s,
                     s = 1.9 - A + 3.5 (A - 0.8)^2 of the colour A (src/gpu/shared/sss_walk.h), so
                     d = radius x scale / s(A), with A the base colour (an image's mean colour);
                     Subsurface Weight is its strength. Both walks take the scattering albedo from
                     the colour by the same inversion (the word `subsurface_mirror on`,
                     which Cycles has no like of, is never written). Subsurface Anisotropy and Subsurface IOR
                     are not exported (a warning when set);
      sheen          Sheen Weight, Tint and Roughness: the fuzz on the same material.
  - Roughness from an Image Texture (Non-Color, its first channel) is `roughness_map`, on skin,
    plastic and metal; the constant written beside it is the image's mean.
  - Specular IOR Level from an Image Texture is `specular_map` on skin: the highlight is the
    image's value x that of level 1 (twice the index's F0), as in Blender at the normal; toward
    grazing angles the renderer scales the whole lobe where Blender scales F0 alone. On a plastic
    the image's mean is used (a warning).
  - A normal map on skin gets `bump_roughness on`: the bumps a pixel no longer resolves widen the
    highlight (Hery, Kass, Ling 2014). --bump-roughness does the same for every other material
    with a normal map. Such surfaces, and those with a roughness map, are lit by the camera's
    paths alone (no lamp path ends on them).

A camera with depth of field gets `lens_model thin`: Blender's lens is an ideal one, and the renderer
by itself would trace a real lens. --real-lens leaves the word out.

A plastic (a Principled BSDF that is no metal, glass or skin) gets the word `seen_color`: Blender's
base colour is the one seen from outside, through the clear skin; the renderer's own meaning is the
matt body's under it, which looks darker. --body-color NAME leaves the word out.

A material with a custom property `verdigray` (a string) is written as those lines
instead of being converted: one material word per line (or separated by `;`), e.g. the
cel words `tone_bands 3; edge_pixels 2`, which no Blender shader expresses. The scene's
own `verdigray` property holds frame settings that replace the exported ones word by
word (`integrator whitted; tonemap none`).

Structure and unit conversions follow the Mitsuba 3 Blender add-on
(github.com/mitsuba-renderer/mitsuba-blender, mitsuba_blender/convert/export/:
camera.py, lights.py, mesh.py, materials/principled.py, world.py): walk the
evaluated depsgraph, triangulate with loop_triangles and corner_normals, bake
world matrices, point/spot intensity = P / 4pi, area radiance = P / (pi A),
thin-lens radius = focal length / (2 f-stop). Written for Verdigray, not copied.
"""

import argparse
import fnmatch
import hashlib
import math
import os
import re
import shutil
import sys
import traceback

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import raw_mesh
from mathutils import Matrix, Vector

# Blender is Z-up, Verdigray is Y-up: (x, y, z) -> (x, z, -y), a proper rotation.
AXIS = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
GREY = (0.5, 0.5, 0.5)

warnings = []


def warn(msg):
    if msg not in warnings:
        warnings.append(msg)
        print("WARNING: " + msg, flush=True)


def conv(v):
    return AXIS.to_3x3() @ Vector(v)


def num(*xs):
    return " ".join("%.6g" % (0.0 if abs(x) < 1e-12 else x) for x in xs)


def srgb(c):
    """Linear -> sRGB. Verdigray (tonemap agx) decodes material colours."""
    out = []
    for v in c[:3]:
        v = min(max(float(v), 0.0), 1.0)
        out.append(12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)
    return out


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def rows_text(head, a):
    """`head x y ..` lines of an (n, k) array: what num() writes, many rows per format call (mrt-150)."""
    a = np.array(a, dtype=np.float64)
    a[np.abs(a) < 1e-12] = 0.0
    line, out, step = head + " %.6g" * a.shape[1] + "\n", [], 4096
    full = line * step
    for i in range(0, len(a), step):
        b = a[i:i + step]
        out.append((full if len(b) == step else line * len(b)) % tuple(b.ravel().tolist()))
    return "".join(out)


def first_seen(x):
    """The distinct values of x in order of first appearance, and each element's place among them."""
    u, first, inv = np.unique(x, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(u), np.int64)
    rank[order] = np.arange(len(u))
    return u[order], rank[inv.ravel()]


def matvec(m, v):
    """mathutils' Matrix @ Vector for the rows of v: float products summed as doubles, stored as float."""
    m = np.array(m, np.float32)
    out = np.zeros((len(v), 3), np.float64)
    for r in range(3):
        for c in range(3):
            out[:, r] += (m[r, c] * v[:, c]).astype(np.float64)
        if m.shape[1] == 4:
            out[:, r] += np.float64(m[r, 3])
    return out.astype(np.float32)


def unit(v):
    """mathutils' Vector.normalized() for the rows of v, to the last bit."""
    size = np.sqrt((v.astype(np.float64) ** 2).sum(1)).astype(np.float32)
    return v * (np.float32(1) / np.where(size > 0, size, np.float32(1)))[:, None]


class Exporter:
    means = {}                      # image name -> its mean linear colour

    body_color = ()                 # --body-color: names (or patterns) of materials whose plastic goes without `seen_color`
    real_lens = False               # --real-lens: leave the choice of the lens to the renderer, which traces a real one
    bump_roughness = False          # --bump-roughness: on every normal-mapped material, not skin alone

    def __init__(self, out_dir):
        self.topology = {}          # mesh name -> (key, [per slot: (slot, point order, corner order, uv + face text)])
        self.out = out_dir
        self.raw = False            # --raw: meshes as raw numbers, not OBJ text
        self.raw_shapes = {}        # mesh name -> the hash of its shape file
        self.shape_of = {}          # points file -> its shape file
        self.images = {}
        self.names = set()
        self.blocks = []
        self.anim = None            # an Animation while --animation evaluates its frames
        os.makedirs(os.path.join(out_dir, "meshes"), exist_ok=True)

    def unique(self, base):
        name, i = safe_name(base), 1
        while name in self.names:
            i += 1
            name = "%s_%d" % (safe_name(base), i)
        self.names.add(name)
        return name

    # ---------------------------------------------------------------- nodes
    @staticmethod
    def source(socket):
        """The (node, output socket) feeding a socket, through reroutes."""
        while socket.is_linked:
            link = socket.links[0]
            if link.is_muted:
                break
            if link.from_node.type != "REROUTE":
                return link.from_node, link.from_socket
            socket = link.from_node.inputs[0]
        return None, None

    def value(self, node, name, default, where):
        """A constant input (unlinked, or a Value / RGB node)."""
        sock = node.inputs.get(name)
        if sock is None:
            return default
        src, out = self.source(sock)
        if src is not None:
            if src.type in ("VALUE", "RGB"):
                sock = out
            else:
                warn("%s: input '%s' is driven by a %s node; using %s" %
                     (where, name, src.bl_idname, num(*default) if isinstance(default, tuple) else default))
                return default
        v = sock.default_value
        if isinstance(default, tuple):
            return tuple(v)[:3] if hasattr(v, "__len__") else (v, v, v)
        return float(v)

    def save_image(self, img):
        """A PNG/JPEG copy of a Blender image under textures/; its relative path."""
        if img.name in self.images:
            return self.images[img.name]
        os.makedirs(os.path.join(self.out, "textures"), exist_ok=True)
        path = bpy.path.abspath(img.filepath, library=img.library) if img.filepath else ""
        ext = os.path.splitext(path)[1].lower()
        stem = self.unique("tex_" + os.path.splitext(img.name)[0])
        if ext in (".png", ".jpg", ".jpeg") and not img.packed_file and not img.is_dirty and os.path.isfile(path):
            rel = "textures/" + stem + ext
            shutil.copyfile(path, os.path.join(self.out, rel))
        else:
            rel = "textures/" + stem + ".png"
            tmp = img.copy()
            try:
                tmp.file_format = "PNG"
                tmp.filepath_raw = os.path.join(self.out, rel)
                tmp.save()
            finally:
                bpy.data.images.remove(tmp)
        self.images[img.name] = rel
        return rel

    def uv_scale(self, tex, where):
        src, _ = self.source(tex.inputs["Vector"])
        if src is None or src.type == "TEX_COORD" or src.type == "UVMAP":
            return None
        if src.type == "MAPPING":
            loc = self.value(src, "Location", (0.0, 0.0, 0.0), where)
            rot = self.value(src, "Rotation", (0.0, 0.0, 0.0), where)
            sc = self.value(src, "Scale", (1.0, 1.0, 1.0), where)
            if any(abs(x) > 1e-6 for x in loc + rot):
                warn(where + ": texture Mapping location/rotation ignored (only scale is exported)")
            return (sc[0], sc[1])
        warn("%s: texture coordinates from %s ignored; using the UVs" % (where, src.bl_idname))
        return None

    def scalar_map(self, node, name, where):
        """An Image Texture driving a scalar input: (the exported copy's path, the mean of its first
        channel, its uv scale or None), or None when the input is not an image."""
        sock = node.inputs.get(name)
        if sock is None:
            return None
        src, out = self.source(sock)
        if src is None or src.type != "TEX_IMAGE" or not src.image:
            return None
        img = src.image
        if out is not None and out.name != "Color":
            warn("%s: '%s' reads the image's %s output; its first colour channel is exported" % (where, name, out.name))
        if not img.is_float and img.colorspace_settings.name == "sRGB":
            warn("%s: the image '%s' on '%s' is sRGB; the renderer reads the file's values as they are "
                 "(set it to Non-Color)" % (where, img.name, name))
            mean = self._mean_raw(img)
        else:
            mean = self.mean_colour(img)[0]
        return self.save_image(img), min(max(mean, 0.0), 1.0), self.uv_scale(src, where)

    @staticmethod
    def _mean_raw(img):
        """the mean of an image's first channel as the file stores it (no sRGB decoding)"""
        w, h = img.size
        if not w or not h:
            return 0.5
        px = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        return float(px.reshape(-1, img.channels)[::7, 0].mean())

    # ------------------------------------------------------------ materials
    @staticmethod
    def block(lines):
        return ["      begin_material"] + ["        " + s for s in lines] + ["      end_material"]

    def seen(self, name):
        """The word for a plastic whose colour is the one seen through its clear skin: Blender's meaning of it."""
        return [] if any(fnmatch.fnmatchcase(name, p) for p in self.body_color) else ["seen_color"]

    def fallback(self, why, name=""):
        warn(why + "; using a grey plastic")
        return self.block(["color " + num(*srgb(GREY)), "plastic", "roughness 0.5"] + self.seen(name))

    @staticmethod
    def emitter_lines(radiance):
        # ambient + phong make mray shade it as a surface (path mode needs them)
        return ["color 0 0 0", "ambient 0 0 0", "phong 1", "specular 0", "emission " + num(*radiance)]

    @staticmethod
    def glass_lines(colour, ior, rough, thickness):
        # Cycles tints transmission by the base colour once through the object;
        # here Beer's law leaves that colour after one typical thickness.
        ext = [min(max(c, 0.001), 1.0) ** (1.0 / max(thickness, 1e-3)) for c in colour]
        lines = ["color 1 1 1", "ambient 0 0 0", "phong 1", "specular 0",
                 "refract_index " + num(max(ior, 1.001)), "refract_extinct " + num(*ext)]
        if rough > 0.05:
            lines.append("blur " + num(2.0 * rough * rough))
        return lines

    def material(self, mat, thickness):
        if mat is None:
            return self.fallback("a mesh without a material")
        where = "material '%s'" % mat.name
        raw = mat.get("verdigray")
        if isinstance(raw, str) and raw.strip():
            # the material's own Verdigray words, as written (module docstring)
            # `{image NAME}` in them becomes the exported copy of that Blender image (mrt-147)
            raw = re.sub(r"\{image ([^}]+)\}", lambda m: self.save_image(bpy.data.images[m.group(1)]), raw)
            return self.block([w.strip() for w in re.split(r"[;\n]", raw) if w.strip()])
        tree = mat.node_tree
        if tree is None:
            return self.block(["color " + num(*srgb(mat.diffuse_color)), "plastic",
                               "roughness " + num(mat.roughness)] + self.seen(mat.name))
        out = tree.get_output_node("CYCLES") or tree.get_output_node("ALL")
        node = self.source(out.inputs["Surface"])[0] if out else None
        if node is None:
            return self.fallback(where + ": no surface shader", mat.name)
        if out.inputs["Displacement"].is_linked:
            warn(where + ": displacement ignored")

        if node.type == "EMISSION":
            c = self.value(node, "Color", (1.0, 1.0, 1.0), where)
            s = self.value(node, "Strength", 1.0, where)
            return self.block(self.emitter_lines([x * s for x in c]))
        if node.type == "BSDF_GLASS":
            return self.block(self.glass_lines(
                self.value(node, "Color", (1.0, 1.0, 1.0), where), self.value(node, "IOR", 1.5, where),
                self.value(node, "Roughness", 0.0, where), thickness))
        if node.type == "BSDF_DIFFUSE":
            return self.block(["color " + num(*srgb(self.value(node, "Color", GREY, where))),
                               "ambient 0 0 0", "phong 1", "specular 0"])
        if node.type in ("MIX_SHADER", "BSDF_TRANSLUCENT"):
            lines = self.cloth_lines(node, where)
            if lines:
                return self.block(lines)
        if node.type != "BSDF_PRINCIPLED":
            return self.fallback("%s: unsupported shader node %s" % (where, node.bl_idname), mat.name)
        return self.principled(node, where, thickness, mat.name)

    def cloth_lines(self, node, where):
        """A thin sheet that lets light through (mrt-194, src/cloth.h): Mix Shader of a Diffuse BSDF
        and a Translucent BSDF (Cycles: a Lambertian lobe toward each side, (1 - Fac) and Fac of
        the light), or a Translucent BSDF alone. None: not that setup."""
        if node.type == "BSDF_TRANSLUCENT":
            diff, tran, f = None, node, 1.0
        else:
            a, b = self.source(node.inputs[1])[0], self.source(node.inputs[2])[0]
            kinds = (a.type if a else None, b.type if b else None)
            if kinds == ("BSDF_DIFFUSE", "BSDF_TRANSLUCENT"):
                diff, tran, f = a, b, self.value(node, node.inputs[0].name, 0.5, where)
            elif kinds == ("BSDF_TRANSLUCENT", "BSDF_DIFFUSE"):
                diff, tran, f = b, a, 1.0 - self.value(node, node.inputs[0].name, 0.5, where)
            else:
                return None
            f = min(max(f, 0.0), 1.0)

        def colour(n):
            """(colour, image node or None) of a shader's Color input"""
            src, _ = self.source(n.inputs["Color"])
            if src is not None and src.type == "TEX_IMAGE" and src.image:
                return tuple(self.mean_colour(src.image))[:3], src
            return tuple(self.value(n, "Color", GREY, where))[:3], None

        for n in (diff, tran):
            if n is not None and n.inputs.get("Normal") is not None and n.inputs["Normal"].is_linked:
                warn(where + ": the Normal input of %s is not exported (cloth has no relief)" % n.name)
        ct, tex_t = colour(tran)
        cd, tex_d = colour(diff) if diff else (ct, tex_t)
        if f <= 0.0:
            # all of it Diffuse: a plain matt surface (lamp paths and caustics reach it, which cloth has not)
            lines = ["color " + num(*srgb(cd)), "ambient 0 0 0", "phong 1", "specular 0"]
            tex = tex_d
        else:
            if f >= 1.0:
                cd, tex_d = ct, tex_t           # all of it Translucent: its colour is the sheet's
            tex = tex_d or tex_t
            same = (tex_d.image == tex_t.image) if (tex_d and tex_t) else (
                not tex and max(abs(x - y) for x, y in zip(cd, ct)) < 1e-4)
            if diff is not None and not same and f < 1.0:
                # one colour for both sides: all the light the sheet scatters; F its share that goes through
                warn(where + ": the Diffuse and the Translucent colours differ; the sheet gets one colour "
                     "(their sum by Fac) and the mean share that goes through"
                     + ("; an image on them is replaced by its mean colour" if tex else ""))
                r, t = [(1.0 - f) * x for x in cd], [f * x for x in ct]
                s = [x + y for x, y in zip(r, t)]
                f = sum(t) / max(sum(s), 1e-9)
                cd, tex = s, None
            lines = ["color " + num(*srgb(cd)), "ambient 0 0 0", "specular 0", "cloth " + num(f)]
        if tex is not None:
            lines.append("texture_map " + self.save_image(tex.image))
            uvs = self.uv_scale(tex, where)
            if uvs:
                lines.append("uv_scale " + num(abs(uvs[0]), abs(uvs[1])))
        return lines

    def principled(self, node, where, thickness, name):
        v = lambda name, default: self.value(node, name, default, where)
        # base colour: constant or an image texture
        texture, uvs = None, None
        src, _ = self.source(node.inputs["Base Color"])
        if src is not None and src.type == "TEX_IMAGE" and src.image:
            texture = self.save_image(src.image)
            uvs = self.uv_scale(src, where)
            base = tuple(self.mean_colour(src.image))
        elif src is not None and src.type != "RGB":
            warn("%s: Base Color from unsupported node %s; using grey" % (where, src.bl_idname))
            base = GREY
        else:
            base = v("Base Color", GREY)

        # roughness and the specular level: a constant, or an image (mrt-194)
        rough_map = self.scalar_map(node, "Roughness", where)
        rough = rough_map[1] if rough_map else v("Roughness", 0.5)
        level_map = self.scalar_map(node, "Specular IOR Level", where)
        level = level_map[1] if level_map else v("Specular IOR Level", 0.5)
        sss = v("Subsurface Weight", 0.0)
        metallic = v("Metallic", 0.0)
        trans = v("Transmission Weight", 0.0)
        ior = v("IOR", 1.5)
        coat = v("Coat Weight", 0.0)
        sheen = v("Sheen Weight", 0.0)
        es = v("Emission Strength", 0.0)
        emission = None
        if es > 0:
            ec = v("Emission Color", (1.0, 1.0, 1.0))
            if max(ec) > 0:
                emission = [x * es for x in ec]
        for setting, neutral in (("Alpha", 1.0), ("Anisotropic", 0.0), ("Thin Film Thickness", 0.0)):
            if abs(v(setting, neutral) - neutral) > 1e-3:
                warn("%s: '%s' is not exported" % (where, setting))

        # normal map
        normal = None
        nsrc, _ = self.source(node.inputs["Normal"])
        if nsrc is not None:
            tex = self.source(nsrc.inputs["Color"])[0] if nsrc.type == "NORMAL_MAP" else None
            if tex is not None and tex.type == "TEX_IMAGE" and tex.image and nsrc.space == "TANGENT":
                strength = self.value(nsrc, "Strength", 1.0, where)
                normal = "normal_map %s strength %s" % (self.save_image(tex.image), num(strength))
                uvs = uvs or self.uv_scale(tex, where)
            else:
                warn("%s: Normal input (%s) is not a tangent-space image normal map; ignored" %
                     (where, nsrc.bl_idname))

        skin = sss > 1e-3 and trans < 0.5 and metallic < 0.5
        if sss > 1e-3 and not skin:
            warn(where + ": 'Subsurface Weight' is not exported on glass or metal")
        maps = []                   # the highlight's maps and what goes with them
        if trans >= 0.5:
            if texture:
                warn(where + ": texture on glass ignored (average colour used)")
            lines = self.glass_lines(base, ior, rough, thickness)
            if coat > 0 or sheen > 0 or normal or rough_map or level_map:
                warn(where + ": coat / sheen / normal, roughness and specular maps ignored on glass")
        elif skin:
            if trans > 0.01:
                warn("%s: partial transmission %.2f ignored (>= 0.5 becomes glass)" % (where, trans))
            if coat > 0:
                warn(where + ": coat ignored on skin (subsurface)")
            # the highlight: Blender's F0 = F0(IOR) x 2 x level. A constant level goes into the index;
            #  an image scales the highlight of level 1 (module docstring)
            f0 = ((ior - 1) / (ior + 1)) ** 2 * 2 * (1.0 if level_map else level)
            f0 = min(max(f0, 1e-6), 0.9)
            sior = min(max((1 + math.sqrt(f0)) / (1 - math.sqrt(f0)), 1.001), 3.0)
            # subsurface: Cycles' mean free path (radius x scale) as the renderer's profile width
            radius = v("Subsurface Radius", (1.0, 0.2, 0.1))
            scale = v("Subsurface Scale", 0.05)
            d = [max(radius[c] * scale, 1e-7) / (1.9 - min(max(base[c], 0.0), 1.0) + 3.5 * (min(max(base[c], 0.0), 1.0) - 0.8) ** 2)
                 for c in range(3)]
            if abs(v("Subsurface Anisotropy", 0.0)) > 1e-3:
                warn(where + ": 'Subsurface Anisotropy' is not exported (the walk scatters evenly)")
            lines = ["color " + num(*srgb(base)), "ambient 0 0 0", "skin", "skin_ior " + num(sior),
                     "skin_lobes %s %s 0.85" % (num(rough), num(rough * math.sqrt(0.5))),
                     # (the widest channel as the radius, the others as its shares: the scene word
                     #  takes no R G B under 0.001, so widths written in metres would all become 1 mm)
                     "subsurface %s %s %s" % (num(*[x / max(d) for x in d]), num(max(d)), num(min(sss, 1.0)))]
            if sheen > 0:
                tint = v("Sheen Tint", (1.0, 1.0, 1.0))
                sat = 1.0 - min(tint) / max(max(tint), 1e-6)
                lines += ["sheen " + num(min(sheen, 1.0)), "sheen_tint " + num(sat),
                          "sheen_roughness " + num(v("Sheen Roughness", 0.5))]
            if texture:
                lines.append("texture_map " + texture)
            if normal:
                lines += [normal, "bump_roughness on"]
            if rough_map:
                maps.append((rough_map, "roughness_map"))
            if level_map:
                maps.append((level_map, "specular_map"))
        else:
            if trans > 0.01:
                warn("%s: partial transmission %.2f ignored (>= 0.5 becomes glass)" % (where, trans))
            if metallic >= 0.5:
                if texture:
                    warn(where + ": Verdigray metals take no texture; using its average colour")
                    texture = None
                lines = ["metal " + num(*srgb(base)), "roughness " + num(rough)]
            else:
                # Blender: F0 from IOR, scaled by 2 x Specular IOR Level
                if level_map:
                    warn(where + ": 'Specular IOR Level' image on a plastic: its mean %.3f is used" % level)
                f0 = ((ior - 1) / (ior + 1)) ** 2 * 2 * level
                f0 = min(max(f0, 0.0), 0.9)
                pior = max((1 + math.sqrt(f0)) / (1 - math.sqrt(f0)), 1.001)
                lines = ["color " + num(*srgb(base)), "plastic", "plastic_ior " + num(pior),
                         "roughness " + num(rough)] + self.seen(name)
            if 0.01 < metallic < 0.99:
                warn("%s: metallic %.2f rounded to %d" % (where, metallic, round(metallic + 1e-6)))
            if coat > 0:
                lines += ["clearcoat " + num(min(coat, 1.0)), "clearcoat_roughness " + num(v("Coat Roughness", 0.03))]
            if sheen > 0:
                tint = v("Sheen Tint", (1.0, 1.0, 1.0))
                sat = 1.0 - min(tint) / max(max(tint), 1e-6)
                lines += ["sheen " + num(min(sheen, 1.0)), "sheen_tint " + num(sat),
                          "sheen_roughness " + num(v("Sheen Roughness", 0.5))]
            if texture:
                lines.append("texture_map " + texture)
            if normal:
                lines.append(normal)
                if self.bump_roughness:
                    lines.append("bump_roughness on")
            if rough_map:
                maps.append((rough_map, "roughness_map"))
        # the highlight's maps; one uv_scale for all of a material's images
        used = bool(texture or normal)
        for (path, _, muv), word in maps:
            lines.append("%s %s" % (word, path))
            if not used:
                uvs = muv
            elif tuple(muv or (1.0, 1.0)) != tuple(uvs or (1.0, 1.0)):
                warn("%s: the %s image has another Mapping scale than the material's other images; "
                     "one uv_scale is used for all" % (where, word))
            used = True
        if uvs and trans < 0.5 and (texture or normal or maps):
            lines.append("uv_scale " + num(abs(uvs[0]), abs(uvs[1])))
        if emission:
            lines.append("emission " + num(*emission))
        return self.block(lines)

    @staticmethod
    def mean_colour(img):
        """_mean_colour, worked out once per picture: an image does not change during an export (mrt-150)."""
        if img.name not in Exporter.means:
            Exporter.means[img.name] = Exporter._mean_colour(img)
        return list(Exporter.means[img.name])

    @staticmethod
    def _mean_colour(img):
        w, h = img.size
        if not w or not h:
            return GREY
        px = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        mean = px.reshape(-1, img.channels)[::7].mean(axis=0)
        c = [float(mean[min(i, img.channels - 1)]) for i in range(3)]
        if not img.is_float and img.colorspace_settings.name == "sRGB":
            c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return c

    # --------------------------------------------------------------- meshes
    def write_obj(self, name, text):
        if self.anim:
            return self.anim.obj(name, text)
        rel = "meshes/%s.obj" % name
        with open(os.path.join(self.out, rel), "w") as f:
            f.write(text)
        return rel

    def write_raw(self, name, shape, points):
        """A mesh as raw numbers (raw_mesh.py, src/raw_mesh.h): its shape file once, its points as write_obj has its text."""
        rel = "meshes/%s.vshp" % name
        old = self.raw_shapes.get(name)
        if old is None:
            with open(os.path.join(self.out, rel), "wb") as f:
                f.write(shape)
            self.raw_shapes[name] = hashlib.sha1(shape).digest()
        elif old != hashlib.sha1(shape).digest():
            raise SystemExit("mesh '%s' has other faces or texture coordinates than before in this shot: --raw keeps one "
                             "shape for a whole shot; export without --raw" % name)
        if self.anim:
            to = self.anim.obj(name, points, "vpts")
        else:
            to = "meshes/%s.vpts" % name
            with open(os.path.join(self.out, to), "wb") as f:
                f.write(points)
        self.shape_of[to] = rel
        return to

    def slots(self, key, me, flip):
        """Per used material slot, what does not change while only the points move: which points and corners its OBJ lists, in
        order of first use, and the texture-coordinate and face lines as text. Kept per object until any of it differs (mrt-150)."""
        n = len(me.loop_triangles)
        tv, tl, tm = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        me.loop_triangles.foreach_get("loops", tl)
        me.loop_triangles.foreach_get("material_index", tm)
        layer = me.uv_layers.active
        uv = None
        if layer:
            uv = np.empty(len(layer.uv) * 2, np.float32)
            layer.uv.foreach_get("vector", uv)
        h = hashlib.sha1()
        for x in (tv, tl, tm) + (() if uv is None else (uv,)):
            h.update(x.tobytes())
        sig = (h.hexdigest(), n, uv is None, flip)
        got = self.topology.get(key)
        if got is not None and got[0] == sig:
            return got[1]
        out = []
        for slot in np.unique(tm):
            pick = tm == slot
            v, vi = first_seen(tv.reshape(-1, 3)[pick].ravel())
            l, li = first_seen(tl.reshape(-1, 3)[pick].ravel())
            vi, li = vi.reshape(-1, 3) + 1, li.reshape(-1, 3) + 1
            if flip:
                vi, li = vi[:, ::-1], li[:, ::-1]
            if self.raw:
                t = None if uv is None else li - 1
                raw = raw_mesh.shape_bytes(len(v), len(l), None if uv is None else uv.reshape(-1, 2)[l], vi - 1, t, li - 1)
                out.append((int(slot), v, l, raw, None, len(vi)))
                continue
            nine = np.stack([vi, li, li], 2) if uv is not None else np.stack([vi, li], 2)
            line = "f" + (" %d/%d/%d" if uv is not None else " %d//%d") * 3 + "\n"
            faces = (line * len(nine)) % tuple(nine.ravel().tolist())
            out.append((int(slot), v, l, "" if uv is None else rows_text("vt", uv.reshape(-1, 2)[l]), faces, len(nine)))
        self.topology[key] = (sig, out)
        return out

    def mesh_block(self, rel, material, smooth=1):
        shape = self.shape_of.get(rel)
        self.blocks.append(["    begin_mesh"] + (["      shape " + shape] if shape else []) + ["      file " + rel, "      smooth %d" % smooth]
                           + material + ["    end_mesh"])

    @staticmethod
    def mesh_signature(me, inst):
        """A hash of everything an evaluated mesh's OBJ files are made from."""
        h = hashlib.sha1()

        def add(coll, attr, n, dtype):
            a = np.empty(len(coll) * n, dtype=dtype)
            if len(coll):
                coll.foreach_get(attr, a)
            h.update(a.tobytes())
        add(me.vertices, "co", 3, np.float32)
        add(me.loops, "vertex_index", 1, np.int32)
        add(me.polygons, "loop_total", 1, np.int32)
        add(me.polygons, "material_index", 1, np.int32)
        add(me.corner_normals, "vector", 3, np.float32)
        layer = me.uv_layers.active
        if layer:
            add(layer.uv, "vector", 2, np.float32)
        h.update(np.array(inst.matrix_world, dtype=np.float64).tobytes())
        return h.hexdigest()

    def mesh(self, inst):
        obj = inst.object
        try:
            me = obj.to_mesh()
        except RuntimeError:
            return 0
        if me is None:
            return 0
        total = 0
        try:
            if self.anim:
                # the same evaluated mesh (positions, corners, normals, UVs, material slots) in the
                #  same place as on the first frame: the same OBJ files. Materials are written
                #  again each frame, so an animated material still becomes a track.
                sig = self.mesh_signature(me, inst)
                key = (obj.name, tuple(inst.persistent_id) if inst.is_instance else ())
                same = self.anim.same_mesh(key, sig)
                if same is not None:
                    names, parts, total = same
                    self.names.update(names)
                    for rel, mat, thickness in parts:
                        self.mesh_block(rel, self.material(mat, thickness))
                    return total
                names_before, parts = set(self.names), []
            me.calc_loop_triangles()
            if not me.loop_triangles:
                return 0
            world = AXIS @ inst.matrix_world
            linear = world.to_3x3()
            if abs(linear.determinant()) < 1e-12:
                return 0
            flip = linear.determinant() < 0          # mirrored: reverse the winding
            nmat = linear.inverted().transposed()
            co, cn = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loops) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            me.corner_normals.foreach_get("vector", cn)
            verts = matvec(world, co.reshape(-1, 3))
            normals = unit(matvec(nmat, cn.reshape(-1, 3)))
            dims = (verts.max(0).astype(np.float64) - verts.min(0)).tolist()
            thickness = max(min(dims), 1e-3)
            key_ = (obj.name, tuple(inst.persistent_id) if inst.is_instance else ())
            groups = self.slots(key_, me, flip)
            for slot, v_at, l_at, uv_text, face_text, count in groups:
                mat = obj.material_slots[slot].material if slot < len(obj.material_slots) else None
                name = self.unique("%s_%d" % (obj.name, slot) if len(groups) > 1 else obj.name)
                if self.raw:           # (uv_text is the slot's raw shape and its id)
                    rel = self.write_raw(name, uv_text[0], raw_mesh.points_bytes(verts[v_at], normals[l_at], uv_text[1]))
                else:
                    rel = self.write_obj(name, rows_text("v", verts[v_at]) + uv_text + rows_text("vn", normals[l_at]) + face_text)
                self.mesh_block(rel, self.material(mat, thickness))
                total += count
                if self.anim:
                    parts.append((rel, mat, thickness))
            if self.anim:
                self.anim.remember_mesh(key, sig, self.names - names_before, parts, total)
        finally:
            obj.to_mesh_clear()
        return total

    # --------------------------------------------------------------- strands
    def hair_material(self, mat, where):
        """The begin_material lines of a strand block (src/hair_bsdf.h): the material's own
        `verdigray` words, else its Principled Hair BSDF, else its viewport colour."""
        raw = mat.get("verdigray") if mat is not None else None
        if isinstance(raw, str) and raw.strip():
            return self.block([w.strip() for w in re.split(r"[;\n]", raw) if w.strip()])
        node = None
        if mat is not None and mat.node_tree is not None:
            out = mat.node_tree.get_output_node("CYCLES") or mat.node_tree.get_output_node("ALL")
            node = self.source(out.inputs["Surface"])[0] if out else None
        if node is not None and node.type == "BSDF_HAIR_PRINCIPLED":
            # Cycles' Chiang model: the same parameters as hair_bsdf.h (colour as reflectance,
            #  longitudinal and azimuthal roughness, the scales' tilt in degrees, the index)
            name = lambda *names: next((n for n in names if n in node.inputs), names[0])
            lines = []
            if getattr(node, "parametrization", "COLOR") == "MELANIN":
                # pbrt's eumelanin/pheomelanin concentrations are not Cycles' melanin 0..1
                warn(where + ": Principled Hair by melanin: exported by its Color input instead")
            lines.append("hair_color " + num(*self.value(node, "Color", (0.017513, 0.005763, 0.002059), where)[:3]))
            lines.append("hair_roughness " + num(self.value(node, "Roughness", 0.3, where)))
            lines.append("hair_azimuthal_roughness " + num(self.value(node, name("Radial Roughness"), 0.3, where)))
            lines.append("hair_scale_angle " + num(math.degrees(self.value(node, "Offset", math.radians(2.0), where))))
            lines.append("hair_ior " + num(self.value(node, "IOR", 1.55, where)))
            return self.block(lines)
        if mat is not None:
            # no hair shader: the viewport colour, linear, as the strands' reflectance
            return self.block(["hair_color " + num(*mat.diffuse_color[:3])])
        warn(where + ": no material: Verdigray's default hair")
        return self.block([])

    def curves(self, inst):
        """A hair Curves object as begin_hair blocks with `curves FILE` (src/hair.h): every
        curve's points with their radius and, with a point attribute `hair_color` (or
        `color`), their colour (linear 0..1, the strand's reflectance there). A curve
        attribute `ior` splits the object into one block per value (hair_ior)."""
        obj = inst.object
        me = obj.data
        where = "curves '%s'" % obj.name
        n_curves, n_points = len(me.curves), len(me.points)
        if n_curves == 0 or n_points == 0:
            return
        world = AXIS @ inst.matrix_world
        scale = abs(world.to_3x3().determinant()) ** (1.0 / 3.0)       # radii: the mean scale
        co = np.empty(n_points * 3, np.float32)
        me.attributes["position"].data.foreach_get("vector", co)
        pos = matvec(world, co.reshape(-1, 3)).astype(np.float32)
        rad = np.full(n_points, 0.00004, np.float32)
        if "radius" in me.attributes:
            me.attributes["radius"].data.foreach_get("value", rad)
        else:
            warn(where + ": no radius attribute: 0.04 mm")
        rad = rad * scale
        first, count = np.empty(n_curves, np.int32), np.empty(n_curves, np.int32)
        me.curves.foreach_get("first_point_index", first)
        me.curves.foreach_get("points_length", count)
        col = None
        for attr in ("hair_color", "color"):
            a = me.attributes.get(attr)
            if a is not None and a.domain == "POINT" and a.data_type in ("FLOAT_VECTOR", "FLOAT_COLOR"):
                k = 3 if a.data_type == "FLOAT_VECTOR" else 4
                raw = np.empty(n_points * k, np.float32)
                a.data.foreach_get("vector" if k == 3 else "color", raw)
                col = np.clip(raw.reshape(-1, k)[:, :3], 0.0, 1.0)
                break
        ior = None
        a = me.attributes.get("ior")
        if a is not None and a.domain == "CURVE" and a.data_type == "FLOAT":
            ior = np.empty(n_curves, np.float32)
            a.data.foreach_get("value", ior)
            ior = np.round(ior, 3)
        mat = obj.material_slots[0].material if obj.material_slots else None
        material = self.hair_material(mat, where)
        groups = [(None, np.arange(n_curves))] if ior is None else [(float(v), np.nonzero(ior == v)[0]) for v in np.unique(ior)]
        if len(groups) > 16:
            warn("%s: %d different `ior` values: a block for each" % (where, len(groups)))
        pts = np.concatenate([pos, rad[:, None]] + ([col] if col is not None else []), axis=1).astype("<f4")
        for value, which in groups:
            keep = which[count[which] >= 2]
            if len(keep) == 0:
                continue
            # the points of the kept curves, in order
            if len(keep) == n_curves and np.array_equal(first, np.concatenate([[0], np.cumsum(count)[:-1]])):
                idx = np.arange(n_points)
            else:
                idx = np.concatenate([np.arange(first[c], first[c] + count[c]) for c in keep])
            name = self.unique(obj.name if value is None else "%s_ior%g" % (obj.name, value))
            data = (b"VCRV" + np.array([1, len(keep), len(idx), pts.shape[1]], "<u4").tobytes()
                    + count[keep].astype("<u4").tobytes() + pts[idx].tobytes())
            os.makedirs(os.path.join(self.out, "meshes"), exist_ok=True)
            if self.anim:
                # --animation: the file per frame (and per shutter time) once the strands move
                rel = self.anim.obj(name, data, "vcrv")
            else:
                rel = "meshes/%s.vcrv" % name
                with open(os.path.join(self.out, rel), "wb") as f:
                    f.write(data)
            lines = list(material)
            if value is not None:
                # the curve's own index replaces the material's
                lines = [ln for ln in lines if not ln.strip().startswith("hair_ior")]
                lines.insert(len(lines) - 1, "        hair_ior " + num(value))
            self.blocks.append(["    begin_hair", "      curves " + rel] + lines + ["    end_hair"])
        self.strands = getattr(self, "strands", 0) + int((count >= 2).sum())

    # --------------------------------------------------------------- lights
    def light(self, inst, scene, camera):
        obj = inst.object
        data = obj.data
        m = inst.matrix_world
        colour = list(data.color)
        if getattr(data, "use_temperature", False):
            colour = [a * b for a, b in zip(colour, data.temperature_color)]
        power = data.energy * 2.0 ** getattr(data, "exposure", 0.0)
        if power <= 0:
            return
        pos = conv(m.translation)
        forward = conv((m.to_3x3() @ Vector((0, 0, -1))).normalized())
        if data.type == "SUN":
            c = [x * power / math.pi for x in colour]       # power = irradiance, W/m2
            self.blocks.append(["    # sun '%s': hard-edged directional light" % obj.name,
                                "    begin_light", "      direction " + num(*(-forward)),
                                "      color " + num(*c), "    end_light"])
        elif data.type in ("POINT", "SPOT"):
            # I = P / 4pi; with `falloff 1`, Verdigray's irradiance is pi C / d^2
            c = [x * power / (4 * math.pi ** 2) for x in colour]
            radius = max(data.shadow_soft_size, 0.01)
            lines = ["    begin_light", "      position " + num(*pos), "      color " + num(*c),
                     "      radius " + num(radius), "      falloff 1", "      shadow_samples 4"]
            if data.type == "SPOT":
                half = data.spot_size / 2
                blend = data.spot_blend
                beam = math.acos(min(1.0, blend + (1 - blend) * math.cos(half)))
                lines += ["      spot_direction " + num(*forward),
                          "      spot_angle " + num(math.degrees(half)),
                          "      spot_falloff " + num(math.degrees(half - beam))]
            self.blocks.append(lines + ["    end_light"])
        elif data.type == "AREA":
            # a one-sided emissive polygon: exact orientation and Lambertian falloff
            sx = data.size
            sy = data.size_y if data.shape in ("RECTANGLE", "ELLIPSE") else data.size
            if data.shape in ("DISK", "ELLIPSE"):
                local = [(0.5 * sx * math.cos(-a), 0.5 * sy * math.sin(-a))
                         for a in (2 * math.pi * i / 32 for i in range(32))]
            else:
                local = [(-sx / 2, -sy / 2), (-sx / 2, sy / 2), (sx / 2, sy / 2), (sx / 2, -sy / 2)]
            world = [m @ Vector((x, y, 0)) for x, y in local]
            pts = [conv(p) for p in world]
            if m.determinant() < 0:
                pts, world = pts[::-1], world[::-1]
            area = sum((pts[i] - pts[0]).cross(pts[i + 1] - pts[0]).length / 2 for i in range(1, len(pts) - 1))
            if area <= 0:
                return
            if not getattr(data, "normalize", True):
                power *= area
            radiance = [x * power / (math.pi * area) for x in colour]
            if getattr(data, "spread", math.pi) < math.pi - 1e-3:
                warn("light '%s': area light spread is ignored" % obj.name)
            if camera and any(0 < p.x < 1 and 0 < p.y < 1 and p.z > 0
                              for p in (world_to_camera_view(scene, camera, w) for w in world)):
                warn("light '%s': area light is in view; it shows as a glowing panel in Verdigray "
                     "(Cycles hides it from the camera)" % obj.name)
            name = self.unique("light_" + obj.name)
            tris = [[(0, 0), (i, 0), (i + 1, 0)] for i in range(1, len(pts) - 1)]
            rel = self.write_obj(name, "".join("v %.7g %.7g %.7g\n" % tuple(p) for p in pts) + "".join("f %d %d %d\n" % tuple(v + 1 for v, _ in t) for t in tris))
            self.mesh_block(rel, self.block(self.emitter_lines(radiance)), smooth=0)
        else:
            warn("light '%s': type %s is not supported" % (obj.name, data.type))

    # --------------------------------------------------------------- camera
    def camera(self, scene, cam, width, n):
        r = scene.render
        pct = r.resolution_percentage / 100.0
        xres = int(r.resolution_x * pct)
        yres = int(r.resolution_y * pct)
        aspect = (xres * r.pixel_aspect_x) / (yres * r.pixel_aspect_y)
        if width:
            xres = width
        data = cam.data
        if data.type != "PERSP":
            warn("camera type %s exported as perspective" % data.type)
        if abs(data.shift_x) > 1e-6 or abs(data.shift_y) > 1e-6:
            warn("camera lens shift is ignored")
        frame = data.view_frame(scene=scene)             # handles sensor fit
        xs = [p.x for p in frame]
        vwidth = (max(xs) - min(xs)) / abs(frame[0].z)
        if data.type != "PERSP":
            vwidth = 2 * math.tan(data.angle / 2)
        loc, rot, _ = cam.matrix_world.decompose()
        rm = rot.to_matrix()
        eye = conv(loc)
        fwd = conv(rm @ Vector((0, 0, -1)))
        up = conv(rm @ Vector((0, 1, 0)))
        focus = None
        if data.dof.use_dof:
            if data.dof.focus_object:
                focus = abs((cam.matrix_world.inverted() @ data.dof.focus_object.matrix_world.translation).z)
            else:
                focus = data.dof.focus_distance
        lines = ["  begin_view",
                 "    eye " + num(*eye),
                 "    coi " + num(*(eye + fwd * (focus or 1.0))),
                 "    up " + num(*up),
                 "    vwidth " + num(vwidth),
                 "    focal 1",
                 "    aspect %.9g" % aspect,
                 "    xres %d" % xres,
                 "    n %d" % n]
        if focus and focus > 0:
            lines += ["    aperture " + num(data.lens / 1000.0 / (2 * data.dof.aperture_fstop)),
                      "    focus_distance " + num(focus)]
            if not self.real_lens:
                lines.append("    lens_model thin")
            if data.dof.aperture_blades >= 3:
                lines += ["    aperture_blades %d" % data.dof.aperture_blades,
                          "    aperture_rotation " + num(math.degrees(data.dof.aperture_rotation))]
        return lines + ["  end_view"]

    # ---------------------------------------------------------------- world
    def write_hdr(self, name, rgb):
        """Flat (uncompressed) Radiance RGBE; rgb is (h, w, 3), top row first."""
        h, w, _ = rgb.shape
        rgb = np.maximum(rgb, 0.0)
        top = rgb.max(axis=2)
        mant, exp = np.frexp(top)
        scale = np.where(top > 1e-32, mant * 256.0 / np.maximum(top, 1e-32), 0.0)
        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[..., :3] = np.clip(rgb * scale[..., None], 0, 255).astype(np.uint8)
        out[..., 3] = np.where(top > 1e-32, exp + 128, 0).astype(np.uint8)
        with open(os.path.join(self.out, name), "wb") as f:
            f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (h, w))
            f.write(out.tobytes())
        return name

    def world(self, scene):
        """(frame lines, background colour in linear light)."""
        world = scene.world
        if world is None:
            return [], (0.0, 0.0, 0.0)
        tree = world.node_tree
        if tree is None:
            return self.flat_world(tuple(world.color), 1.0)
        out = tree.get_output_node("CYCLES") or tree.get_output_node("ALL")
        node = self.source(out.inputs["Surface"])[0] if out else None
        if node is None:
            return [], (0.0, 0.0, 0.0)
        if node.type != "BACKGROUND":
            warn("world: unsupported shader %s; using grey" % node.bl_idname)
            return self.flat_world(GREY, 1.0)
        strength = self.value(node, "Strength", 1.0, "world")
        env, _ = self.source(node.inputs["Color"])
        if env is None or env.type == "RGB":
            return self.flat_world(self.value(node, "Color", GREY, "world"), strength)
        if env.type != "TEX_ENVIRONMENT" or not env.image:
            warn("world: colour from unsupported node %s; using grey" % env.bl_idname)
            return self.flat_world(GREY, strength)
        if env.projection != "EQUIRECTANGULAR":
            warn("world: only equirectangular environment maps are supported")
        rotate = 0.0
        mapping, _ = self.source(env.inputs["Vector"])
        if mapping is not None and mapping.type == "MAPPING":
            rot = self.value(mapping, "Rotation", (0.0, 0.0, 0.0), "world")
            if abs(rot[0]) > 1e-4 or abs(rot[1]) > 1e-4:
                warn("world: only the environment's Z rotation is exported")
            # a Point / Vector mapping turns the lookup, so the picture turns back
            rotate = math.degrees(rot[2]) * (1 if mapping.vector_type == "TEXTURE" else -1)
        img = env.image
        path = bpy.path.abspath(img.filepath, library=img.library) if img.filepath else ""
        if path.lower().endswith(".hdr") and not img.packed_file and os.path.isfile(path):
            shutil.copyfile(path, os.path.join(self.out, "environment.hdr"))
        else:
            w, h = img.size
            px = np.empty(w * h * img.channels, dtype=np.float32)
            img.pixels.foreach_get(px)
            if not img.is_float:
                warn("world: environment image is 8-bit")
                px = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4)
            self.write_hdr("environment.hdr", px.reshape(h, w, img.channels)[::-1, :, :3])
        return (["  environment environment.hdr", "  environment_rotate " + num(rotate),
                 "  environment_intensity " + num(strength)], (0.0, 0.0, 0.0))

    def flat_world(self, colour, strength):
        c = tuple(x * strength for x in colour[:3])
        if max(c) <= 1.0:
            return [], c
        # `background` is clamped to 1: brighter skies go through a tiny flat map
        self.write_hdr("environment.hdr", np.tile(np.array(c, dtype=np.float32), (8, 16, 1)))
        return ["  environment environment.hdr"], (0.0, 0.0, 0.0)

    # ---------------------------------------------------------------- scene
    def settings(self, scene, samples):
        """(n, the begin_frame settings lines)."""
        cycles = getattr(scene, "cycles", None)
        samples = samples or (cycles.samples if cycles else 64)
        n = max(2, min(16, int(math.ceil(math.sqrt(samples)))))
        vs = scene.view_settings
        if vs.view_transform != "AgX":
            warn("view transform '%s' exported as AgX" % vs.view_transform)
        if vs.look not in ("None", ""):
            warn("view look '%s' ignored" % vs.look)
        lines = ["  integrator path",
                 # no limit, no clamp and no denoiser: the renderer's defaults, so the picture is what the paths
                 #  bring (a limit and a clamp darken, a denoiser paints; decisions/verdigray-no-hacks). The scene's
                 #  `verdigray` property can still ask for any of them
                 "  tonemap agx",
                 "  exposure " + num(vs.exposure)]
        # the scene's own `verdigray` property: frame settings that replace (or add to) these
        raw = scene.get("verdigray")
        if isinstance(raw, str) and raw.strip():
            for w in (w.strip() for w in re.split(r"[;\n]", raw)):
                if w:
                    lines = [x for x in lines if x.split()[0] != w.split()[0]] + ["  " + w]
        return n, lines

    def objects(self, scene, deps, cam):
        """Fill self.blocks with the meshes and lights; the triangle count."""
        triangles = 0
        for inst in deps.object_instances:
            obj = inst.object
            if obj.original.hide_render or not (inst.is_instance or inst.show_self):
                continue
            if obj.type in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
                triangles += self.mesh(inst)
            elif obj.type == "LIGHT":
                self.light(inst, scene, cam)
            elif obj.type == "CURVES":
                self.curves(inst)
            elif obj.type in ("VOLUME", "POINTCLOUD"):
                warn("object '%s': %s objects are not supported" % (obj.name, obj.type))
            if obj.type == "MESH" and obj.particle_systems:
                warn("object '%s': particle systems are not exported" % obj.name)
        return triangles

    def frame_lines(self, settings, world_lines, view, bg):
        lines = ["begin_frame"] + settings + world_lines + view
        lines += ["  begin_scene", "    background " + num(*srgb(bg))]
        for b in self.blocks:
            lines += b
        return lines + ["  end_scene", "end_frame", ""]

    def run(self, samples, width):
        scene = bpy.context.scene
        cam = scene.camera
        if cam is None:
            raise SystemExit("the scene has no active camera")
        prepare_for_render(scene)
        deps = bpy.context.evaluated_depsgraph_get()
        n, settings = self.settings(scene, samples)
        triangles = self.objects(scene, deps, cam)
        world_lines, bg = self.world(scene)
        if scene.render.film_transparent:
            world_lines.append("  environment_visible off")
        lines = ["# exported from %s by tools/blender/export_verdigray.py" %
                 os.path.basename(bpy.data.filepath),
                 "# render from this directory: mray < scene.ray | magick - -flip out.png"]
        lines += self.frame_lines(settings, world_lines, self.camera(scene, cam, width, n), bg)
        with open(os.path.join(self.out, "scene.ray"), "w") as f:
            f.write("\n".join(lines))
        print("exported %d triangles, %d scene blocks, n %d, %d warning(s) -> %s" %
              (triangles, len(self.blocks), n, len(warnings), os.path.join(self.out, "scene.ray")))

    def run_animation(self, samples, width, first, last, shutter=0.0, keys=3):
        """--animation: every frame evaluated, what changes written per frame (module docstring).
        shutter > 0: each frame also at `keys` sub-frame times across the shutter."""
        scene = bpy.context.scene
        if scene.camera is None:
            raise SystemExit("the scene has no active camera")
        if last < first:
            raise SystemExit("--frames: the last frame is before the first")
        prepare_for_render(scene)
        fps = scene.render.fps / scene.render.fps_base
        n, settings = self.settings(scene, samples)
        self.anim = Animation(self.out)
        # the sub-frame offsets, in frames: movie.py's shutter_offset with shutter_position center
        #  (the same arithmetic, so the file names it expands match the ones written here)
        offsets = [shutter * (j / (keys - 1) - 0.5) for j in range(keys)] if shutter > 0 else []
        self.anim.offsets = offsets
        frames, triangles = [], 0
        world_lines, bg = None, None
        for k, f in enumerate(range(first, last + 1)):
            scene.frame_set(f)
            deps = bpy.context.evaluated_depsgraph_get()
            cam = scene.camera
            self.blocks, self.names = [], set(self.anim.texture_names(self.images))
            self.anim.frame = k
            triangles = self.objects(scene, deps, cam)
            if world_lines is None:            # the world of the first frame
                world_lines, bg = self.world(scene)
                if scene.render.film_transparent:
                    world_lines.append("  environment_visible off")
            frames.append(self.frame_lines(settings, world_lines, self.camera(scene, cam, width, n), bg))
            blocks = len(self.blocks)
            for j, o in enumerate(offsets):        # the meshes at the sub-frame times
                if o == 0.0:                       # the frame itself, just evaluated: its files serve (keyed, mesh_files) (mrt-150)
                    continue
                at = f + o
                scene.frame_set(math.floor(at), subframe=at - math.floor(at))
                deps = bpy.context.evaluated_depsgraph_get()
                self.blocks, self.names = [], set(self.anim.texture_names(self.images))
                self.anim.sub = (k, j)
                self.objects(scene, deps, scene.camera)
                self.anim.sub = None
            print("frame %d (%d of %d): %d triangles, %d blocks" % (f, k + 1, last - first + 1, triangles,
                                                                    blocks), flush=True)
        if offsets:
            scene.frame_set(last)              # back on a whole frame
        body, tracks = self.anim.merge(frames, fps)
        header = ["# exported from %s by tools/blender/export_verdigray.py --animation (Blender frames %d-%d)" %
                  (os.path.basename(bpy.data.filepath), first, last),
                  "# render: ./movie.py %s --cwd %s [--gpu]   (paths are relative to this directory)" %
                  (os.path.join(self.out, "scene.ray"), self.out),
                  "begin_animation",
                  "  duration %r" % ((last - first + 1) / fps),
                  "  fps %r" % fps,
                  "  seed 1"]
        if offsets:
            header += ["  shutter %r" % shutter, "  shutter_steps %d" % (keys - 1), "  shutter_position center"]
        for name, keys in tracks:
            header.append("  track " + name)
            header += ["    key %r %s" % (k / fps, vals) for k, vals in keys]
            header.append("  end_track")
        header.append("end_animation")
        with open(os.path.join(self.out, "scene.ray"), "w") as f:
            f.write("\n".join(header + body))
        print("exported %d frames at %g fps: %d meshes per frame (%d deforming, %d OBJ files), %d tracks, "
              "%d warning(s) -> %s" % (len(frames), fps, *self.anim.counts(), len(tracks), len(warnings),
                                       os.path.join(self.out, "scene.ray")))


class Animation:
    """--animation's bookkeeping: each mesh file's content per frame (one file while it never
    changes, one per frame once it does) and the merge of the frames' scene text into one
    scene plus movie.py tracks."""

    def __init__(self, out):
        self.out = out
        self.frame = 0
        self.files = {}         # mesh name -> [content hash per frame]
        self.ext = {}           # mesh name -> its files' ending: obj, or vcrv (a hair Curves object's strands)
        self.sub = None         # (frame, key) while a sub-frame time is evaluated (--shutter)
        self.subs = {}          # mesh name -> {(frame, key): content hash}
        self.offsets = []       # the sub-frame times, in frames after the frame's
        self.shapes = {}        # (object, instance id) -> (first frame's signature, names, [(file, material, thickness)], triangles)

    @staticmethod
    def texture_names(images):
        return {os.path.splitext(os.path.basename(rel))[0] for rel in images.values()}

    def same_mesh(self, key, sig):
        got = self.shapes.get(key)
        if got is None or got[0] != sig:
            return None
        if self.sub is not None:               # a sub-frame time: the first frame's content again
            for name in got[1]:
                if name in self.files:
                    self.subs.setdefault(name, {})[self.sub] = self.files[name][0]
            return got[1], got[2], got[3]
        for name in got[1]:                    # its files: the first frame's content again
            hashes = self.files.get(name)
            if hashes is not None and len(hashes) == self.frame:
                hashes.append(hashes[0])
        return got[1], got[2], got[3]

    def remember_mesh(self, key, sig, names, parts, triangles):
        if key not in self.shapes and self.sub is None:
            self.shapes[key] = (sig, set(names), list(parts), triangles)

    def obj(self, name, text, ext="obj"):
        """Store one frame's OBJ text (or a curves file's bytes, ext vcrv) for mesh `name`; the
        placeholder the scene names it by."""
        data = text if isinstance(text, bytes) else text.encode()
        h = hashlib.sha1(data).hexdigest()[:16]
        self.ext[name] = ext
        path = os.path.join(self.out, "meshes", "%s.%s.%s" % (name, h, ext))
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(data)
        if self.sub is not None:
            self.subs.setdefault(name, {})[self.sub] = h
            return "@MESH:%s@" % name
        hashes = self.files.setdefault(name, [])
        if len(hashes) != self.frame:
            raise SystemExit("mesh '%s' is not in every frame (frame %d); objects that appear or vanish "
                             "mid-shot are not supported" % (name, self.frame))
        hashes.append(h)
        return "@MESH:%s@" % name

    def keyed(self, name):
        """With --shutter: the mesh changes inside some frame's shutter."""
        hs, sub = self.files[name], self.subs.get(name, {})
        return bool(self.offsets) and any(sub.get((k, j), hs[k]) != hs[k]
                                          for k in range(len(hs)) for j in range(len(self.offsets)))

    def counts(self):
        deforming = sum(1 for n, hs in self.files.items() if len(set(hs)) > 1 or self.keyed(n))
        files = sum(len(set(hs) | set(self.subs.get(n, {}).values())) if len(set(hs)) > 1 or self.keyed(n) else 1
                    for n, hs in self.files.items())
        return len(self.files), deforming, files

    def mesh_files(self, frames):
        """Each mesh's files under their final names; its `file` line(s) by placeholder."""
        lines = {}
        for name, hashes in self.files.items():
            if len(hashes) != frames:
                raise SystemExit("mesh '%s' is not in every frame; objects that appear or vanish mid-shot "
                                 "are not supported" % name)
            ext = self.ext.get(name, "obj")
            word, tail = ("curves", []) if ext == "vcrv" else ("file", ["deforming"])
            src = lambda h: os.path.join(self.out, "meshes", "%s.%s.%s" % (name, h, ext))
            sub = self.subs.get(name, {})
            if self.keyed(name) or (self.offsets and len(set(hashes)) > 1):
                # --shutter: a file per frame and per sub-frame time, named by the frame number
                #  (movie.py's {frame:.4f}); the times with the same content share one file
                named = {}
                for k, h in enumerate(hashes):
                    named[format(k, ".4f")] = h
                    for j, o in enumerate(self.offsets):
                        named[format(k + o, ".4f")] = sub.get((k, j), h)
                for tag, h in named.items():
                    dst = os.path.join(self.out, "meshes", "%s_%s.%s" % (name, tag, ext))
                    if os.path.exists(dst):
                        os.remove(dst)
                    try:
                        os.link(src(h), dst)
                    except OSError:
                        shutil.copyfile(src(h), dst)
                for h in set(named.values()) | set(sub.values()):
                    if os.path.exists(src(h)):
                        os.remove(src(h))
                lines[name] = ["%s meshes/%s_{frame:.4f}.%s" % (word, name, ext)] + tail
                continue
            for h in set(sub.values()) - set(hashes):     # sub-frame contents of a mesh not kept keyed
                if os.path.exists(src(h)):
                    os.remove(src(h))
            if len(set(hashes)) == 1:
                os.replace(src(hashes[0]), os.path.join(self.out, "meshes", name + "." + ext))
                lines[name] = ["%s meshes/%s.%s" % (word, name, ext)]
                continue
            for k, h in enumerate(hashes):
                dst = os.path.join(self.out, "meshes", "%s_%04d.%s" % (name, k, ext))
                if os.path.exists(dst):
                    os.remove(dst)
                try:
                    os.link(src(h), dst)
                except OSError:
                    shutil.copyfile(src(h), dst)
            for h in set(hashes):
                os.remove(src(h))
            lines[name] = ["%s meshes/%s_{frame:04d}.%s" % (word, name, ext)] + tail
        return lines

    def merge(self, frames, fps):
        """The frames' scene lines -> (one scene's lines, [(track, [(frame, values)])])."""
        if len({len(f) for f in frames}) != 1:
            raise SystemExit("the frames' scenes differ in shape (an object or light appears or vanishes "
                             "mid-shot); not supported")
        files = self.mesh_files(len(frames))
        body, tracks, used = [], [], set()
        for i, line in enumerate(frames[0]):
            m = re.match(r"(\s*)(?:file|curves) @MESH:(.+)@$", line)
            if m:
                body += [m.group(1) + x for x in files[m.group(2)]]
                continue
            column = [f[i] for f in frames]
            if all(x == line for x in column):
                body.append(line)
                continue
            indent = line[:len(line) - len(line.lstrip())]
            words = [x.split() for x in column]
            changed = [j for j in range(len(words[0])) if len({len(w) for w in words}) == 1
                       and len({w[j] for w in words}) > 1]
            if len({len(w) for w in words}) != 1 or any(not re.fullmatch(r"[-+0-9.eE]+", w[j])
                                                        for w in words for j in changed):
                warn("'%s' changes in a way a track cannot hold; the first frame's is used" % line.strip())
                body.append(line)
                continue
            base = re.sub(r"[^A-Za-z0-9_]", "_", words[0][0]) or "v"
            name = "%s_%d" % (base, i)
            while name in used:
                name += "_"
            used.add(name)
            out = list(words[0])
            for c, j in enumerate(changed):
                out[j] = "{%s[%d]}" % (name, c) if len(changed) > 1 else "{%s}" % name
            body.append(indent + " ".join(out))
            vals = [" ".join(w[j] for j in changed) for w in words]
            # a key per frame; a frame inside a run of equal values adds nothing to a linear track
            keys = [(k, v) for k, v in enumerate(vals)
                    if k in (0, len(vals) - 1) or not (vals[k - 1] == v == vals[k + 1])]
            tracks.append((name, keys))
        return body, tracks


def prepare_for_render(scene):
    """Headless Blender evaluates the viewport's settings; use the render's.
    Changes stay in memory: the .blend is not saved."""
    def hidden(coll, off, found):
        off = off or coll.hide_render
        for o in coll.objects:
            found.setdefault(o, []).append(off)
        for child in coll.children:
            hidden(child, off, found)
        return found

    for obj, states in hidden(scene.collection, False, {}).items():
        if all(states):
            obj.hide_render = True
        if not obj.hide_render:
            obj.hide_viewport = False
        for mod in obj.modifiers:
            mod.show_viewport = mod.show_render
            if mod.type in ("SUBSURF", "MULTIRES"):
                mod.levels = mod.render_levels
    bpy.context.view_layer.update()


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="export_verdigray.py")
    p.add_argument("out_dir")
    p.add_argument("--samples", type=int, help="samples per pixel (default: the Cycles setting, at most 256)")
    p.add_argument("--width", type=int, help="image width in pixels (default: the render resolution)")
    p.add_argument("--animation", action="store_true",
                   help="export the animation for movie.py: static meshes once, deforming ones per frame")
    p.add_argument("--frames", metavar="FIRST:LAST",
                   help="with --animation: the Blender frames (default: the scene's frame range)")
    p.add_argument("--shutter", type=float, default=0.0,
                   help="with --animation: motion blur, the shutter open this fraction of a frame, centred on it "
                        "(0.5 = 180 degrees); deforming meshes get sub-frame keys (module docstring)")
    p.add_argument("--shutter-keys", type=int, default=3,
                   help="with --shutter: the sub-frame times per frame (default 3, 2..129)")
    p.add_argument("--bump-roughness", action="store_true",
                   help="write `bump_roughness on` with every normal map (skin always has it): the bumps a pixel "
                        "no longer resolves widen the highlight; such surfaces are lit by the camera's paths alone")
    p.add_argument("--real-lens", action="store_true",
                   help="with depth of field: let the renderer trace a real lens of the camera's angle, darker toward the "
                        "picture's edges, not Blender's ideal one (`lens_model thin`)")
    p.add_argument("--body-color", metavar="NAME", action="append", default=[],
                   help="leave `seen_color` out of this plastic (a material's name, * and ? allowed; may be given again): "
                        "its colour is then the matt body's under the clear skin, which looks darker than in Blender")
    p.add_argument("--seen-color", metavar="NAME", action="append", help=argparse.SUPPRESS)     # the default now
    p.add_argument("--raw", action="store_true",
                   help="write the meshes as raw numbers (src/raw_mesh.h), not OBJ text: smaller, all digits kept, and mray "
                        "reads a bending mesh's triangles once a shot, not once a frame")
    a = p.parse_args(argv)
    ex = Exporter(os.path.abspath(a.out_dir))
    ex.raw = a.raw
    ex.bump_roughness = a.bump_roughness
    ex.body_color = tuple(a.body_color)
    ex.real_lens = a.real_lens
    if a.animation:
        scene = bpy.context.scene
        first, last = scene.frame_start, scene.frame_end
        if a.frames:
            first, last = (int(x) for x in a.frames.split(":"))
        if a.shutter < 0 or a.shutter > 1 or not 2 <= a.shutter_keys <= 129:
            raise SystemExit("--shutter must be 0..1 and --shutter-keys 2..129")
        if a.shutter and a.shutter / (a.shutter_keys - 1) < 2e-4:
            # the key files are named by the frame to 4 decimals: keys closer than that share a name
            raise SystemExit("--shutter / (--shutter-keys - 1) must be at least 0.0002 (the key files' names)")
        ex.run_animation(a.samples, a.width, first, last, a.shutter, a.shutter_keys)
    else:
        if a.frames or a.shutter:
            raise SystemExit("--frames and --shutter need --animation")
        ex.run(a.samples, a.width)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
