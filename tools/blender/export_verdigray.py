"""Export a Blender scene to a Verdigray .ray file and OBJ meshes.

    flatpak run org.blender.Blender -b file.blend \\
        --python tools/blender/export_verdigray.py -- out_dir [--samples N] [--width PX]

Writes out_dir/scene.ray, meshes/, textures/ and, if needed, an .hdr. Paths in
the .ray are relative, so render from inside out_dir.

Structure and unit conversions follow the Mitsuba 3 Blender add-on
(github.com/mitsuba-renderer/mitsuba-blender, mitsuba_blender/convert/export/:
camera.py, lights.py, mesh.py, materials/principled.py, world.py): walk the
evaluated depsgraph, triangulate with loop_triangles and corner_normals, bake
world matrices, point/spot intensity = P / 4pi, area radiance = P / (pi A),
thin-lens radius = focal length / (2 f-stop). Written for Verdigray, not copied.
"""

import argparse
import math
import os
import re
import shutil
import sys
import traceback

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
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


class Exporter:
    def __init__(self, out_dir):
        self.out = out_dir
        self.images = {}
        self.names = set()
        self.blocks = []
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

    # ------------------------------------------------------------ materials
    @staticmethod
    def block(lines):
        return ["      begin_material"] + ["        " + s for s in lines] + ["      end_material"]

    def fallback(self, why):
        warn(why + "; using a grey plastic")
        return self.block(["color " + num(*srgb(GREY)), "plastic", "roughness 0.5"])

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
        tree = mat.node_tree
        if tree is None:
            return self.block(["color " + num(*srgb(mat.diffuse_color)), "plastic",
                               "roughness " + num(mat.roughness)])
        out = tree.get_output_node("CYCLES") or tree.get_output_node("ALL")
        node = self.source(out.inputs["Surface"])[0] if out else None
        if node is None:
            return self.fallback(where + ": no surface shader")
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
        if node.type != "BSDF_PRINCIPLED":
            return self.fallback("%s: unsupported shader node %s" % (where, node.bl_idname))
        return self.principled(node, where, thickness)

    def principled(self, node, where, thickness):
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

        rough = v("Roughness", 0.5)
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
        for name, neutral in (("Alpha", 1.0), ("Subsurface Weight", 0.0), ("Anisotropic", 0.0),
                              ("Thin Film Thickness", 0.0)):
            if abs(v(name, neutral) - neutral) > 1e-3:
                warn("%s: '%s' is not exported" % (where, name))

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

        if trans >= 0.5:
            if texture:
                warn(where + ": texture on glass ignored (average colour used)")
            lines = self.glass_lines(base, ior, rough, thickness)
            if coat > 0 or sheen > 0 or normal:
                warn(where + ": coat / sheen / normal map ignored on glass")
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
                f0 = ((ior - 1) / (ior + 1)) ** 2 * 2 * v("Specular IOR Level", 0.5)
                f0 = min(max(f0, 0.0), 0.9)
                pior = max((1 + math.sqrt(f0)) / (1 - math.sqrt(f0)), 1.001)
                lines = ["color " + num(*srgb(base)), "plastic", "plastic_ior " + num(pior),
                         "roughness " + num(rough)]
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
            if uvs and (texture or normal):
                lines.append("uv_scale " + num(abs(uvs[0]), abs(uvs[1])))
        if emission:
            lines.append("emission " + num(*emission))
        return self.block(lines)

    @staticmethod
    def mean_colour(img):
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
    def write_obj(self, name, verts, uvs, normals, tris):
        rel = "meshes/%s.obj" % name
        with open(os.path.join(self.out, rel), "w") as f:
            f.writelines("v %s\n" % num(*p) for p in verts)
            if uvs is not None:
                f.writelines("vt %s\n" % num(*t) for t in uvs)
            if normals is not None:
                f.writelines("vn %s\n" % num(*n) for n in normals)
            for tri in tris:
                parts = []
                for vi, li in tri:
                    if normals is None:
                        parts.append(str(vi + 1))
                    else:
                        parts.append("%d/%s/%d" % (vi + 1, li + 1 if uvs is not None else "", li + 1))
                f.write("f %s\n" % " ".join(parts))
        return rel

    def mesh_block(self, rel, material, smooth=1):
        self.blocks.append(["    begin_mesh", "      file " + rel, "      smooth %d" % smooth]
                           + material + ["    end_mesh"])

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
            me.calc_loop_triangles()
            if not me.loop_triangles:
                return 0
            world = AXIS @ inst.matrix_world
            linear = world.to_3x3()
            if abs(linear.determinant()) < 1e-12:
                return 0
            flip = linear.determinant() < 0          # mirrored: reverse the winding
            nmat = linear.inverted().transposed()
            verts = [world @ v.co for v in me.vertices]
            normals = [(nmat @ Vector(c.vector)).normalized() for c in me.corner_normals]
            layer = me.uv_layers.active
            uvs = [tuple(d.vector) for d in layer.uv] if layer else None
            groups = {}
            for t in me.loop_triangles:
                groups.setdefault(t.material_index, []).append(t)
            dims = [max(p[i] for p in verts) - min(p[i] for p in verts) for i in range(3)]
            thickness = max(min(dims), 1e-3)
            for slot, tris in sorted(groups.items()):
                mat = obj.material_slots[slot].material if slot < len(obj.material_slots) else None
                vmap, lmap, v_out, t_out, n_out, f_out = {}, {}, [], [], [], []
                for t in tris:
                    corners = []
                    for vi, li in zip(t.vertices, t.loops):
                        if vi not in vmap:
                            vmap[vi] = len(v_out)
                            v_out.append(verts[vi])
                        if li not in lmap:
                            lmap[li] = len(n_out)
                            n_out.append(normals[li])
                            if uvs is not None:
                                t_out.append(uvs[li])
                        corners.append((vmap[vi], lmap[li]))
                    f_out.append(corners[::-1] if flip else corners)
                name = self.unique("%s_%d" % (obj.name, slot) if len(groups) > 1 else obj.name)
                rel = self.write_obj(name, v_out, t_out if uvs is not None else None, n_out, f_out)
                self.mesh_block(rel, self.material(mat, thickness))
                total += len(f_out)
        finally:
            obj.to_mesh_clear()
        return total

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
            rel = self.write_obj(name, pts, None, None, tris)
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
    def run(self, samples, width):
        scene = bpy.context.scene
        cam = scene.camera
        if cam is None:
            raise SystemExit("the scene has no active camera")
        prepare_for_render(scene)
        deps = bpy.context.evaluated_depsgraph_get()
        cycles = getattr(scene, "cycles", None)
        samples = samples or (cycles.samples if cycles else 64)
        n = max(2, min(16, int(math.ceil(math.sqrt(samples)))))
        bounces = max(1, min(8, cycles.max_bounces if cycles else 4))
        vs = scene.view_settings
        if vs.view_transform != "AgX":
            warn("view transform '%s' exported as AgX" % vs.view_transform)
        if vs.look not in ("None", ""):
            warn("view look '%s' ignored" % vs.look)

        triangles = 0
        for inst in deps.object_instances:
            obj = inst.object
            if obj.original.hide_render or not (inst.is_instance or inst.show_self):
                continue
            if obj.type in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
                triangles += self.mesh(inst)
            elif obj.type == "LIGHT":
                self.light(inst, scene, cam)
            elif obj.type in ("VOLUME", "CURVES", "POINTCLOUD"):
                warn("object '%s': %s objects are not supported" % (obj.name, obj.type))
            if obj.type == "MESH" and obj.particle_systems:
                warn("object '%s': particle systems are not exported" % obj.name)

        world_lines, bg = self.world(scene)
        if scene.render.film_transparent:
            world_lines.append("  environment_visible off")
        lines = ["# exported from %s by tools/blender/export_verdigray.py" %
                 os.path.basename(bpy.data.filepath),
                 "# render from this directory: mray < scene.ray | magick - -flip out.png",
                 "begin_frame",
                 "  integrator path",
                 "  max_bounces %d" % bounces,
                 "  clamp_indirect " + num(cycles.sample_clamp_indirect if cycles else 10),
                 "  tonemap agx",
                 "  exposure " + num(vs.exposure),
                 "  denoise on"]
        lines += world_lines
        lines += self.camera(scene, cam, width, n)
        lines += ["  begin_scene", "    background " + num(*srgb(bg))]
        for b in self.blocks:
            lines += b
        lines += ["  end_scene", "end_frame", ""]
        with open(os.path.join(self.out, "scene.ray"), "w") as f:
            f.write("\n".join(lines))
        print("exported %d triangles, %d scene blocks, n %d, %d warning(s) -> %s" %
              (triangles, len(self.blocks), n, len(warnings), os.path.join(self.out, "scene.ray")))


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
    a = p.parse_args(argv)
    Exporter(os.path.abspath(a.out_dir)).run(a.samples, a.width)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
