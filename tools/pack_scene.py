#!/usr/bin/env python3
"""An exported scene's moving meshes from OBJ text to raw numbers (src/raw_mesh.h), without Blender (mrt-195).

    tools/pack_scene.py DIR/scene.ray [DIR/scene_raw.ray] [--mray ./mray]

Every begin_mesh with `file NAME_{frame...}.obj` (a movie scene, movie.py) or with `motion_file` lines gets a `shape`; its
OBJ files are read by mray's own reader (mray --pack-mesh), so the picture stays the same to the bit. The raw files are
put beside the OBJ files, which stay. Paths are relative to the scene's folder. A mesh whose faces change ends it: that
one has to stay text (--leave NAME).
"""
import argparse, os, re, subprocess, sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("scene")
ap.add_argument("out", nargs="?")
ap.add_argument("--mray", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mray"))
ap.add_argument("--leave", action="append", default=[], metavar="NAME", help="a mesh to leave as text (as in its file name, before the number)")
a = ap.parse_args()
base = os.path.dirname(os.path.abspath(a.scene))
out = a.out or re.sub(r"(\.ray)?$", "_raw.ray", a.scene, count=1)
done, count = {}, [0, 0]


def files_of(name):
    """the files a name stands for: itself, or with {..} every one that has a number there"""
    if "{" not in name:
        return [name]
    folder, leaf = os.path.split(name)
    rule = re.compile("".join(r"-?\d+(?:\.\d+)?" if p.startswith("{") else re.escape(p) for p in re.split(r"(\{[^}]*\})", leaf) if p) + "$")
    return sorted(os.path.join(folder, f) for f in os.listdir(os.path.join(base, folder)) if rule.match(f))


def block(m):
    text = m.group(0)
    names = re.findall(r"^[ \t]*(?:file|motion_file)[ \t]+(\S+)", text, flags=re.M)
    moving = any("{" in n for n in names) or len(names) > 1
    if not moving or re.search(r"^[ \t]*shape\b", text, flags=re.M) or not all(n.endswith(".obj") for n in names):
        return text
    stem = re.sub(r"_?(\{[^}]*\}|-?\d+(\.\d+)?)\.obj$", "", names[0])
    if os.path.basename(stem) in a.leave:
        return text
    files = tuple(sorted({f for n in names for f in files_of(n)}))
    if not files:
        sys.exit(f"pack_scene: no files for {names[0]}")
    if files not in done:
        shape = stem + ".vshp"
        if shape in done.values():
            sys.exit(f"pack_scene: two different meshes would write {shape}")
        r = subprocess.run([os.path.abspath(a.mray), "--pack-mesh", shape] + [x for f in files for x in (f, f[:-4] + ".vpts")], cwd=base)
        if r.returncode:
            sys.exit(f"pack_scene: {stem} stays text? then --leave {os.path.basename(stem)}")
        done[files] = shape
        count[1] += len(files)
    count[0] += 1
    text = re.sub(r"^([ \t]*)(file|motion_file)([ \t]+\S+)\.obj", r"\1\2\3.vpts", text, flags=re.M)
    return re.sub(r"^([ \t]*)file\b", lambda k: f"{k.group(1)}shape {done[files]}\n{k.group(0)}", text, count=1, flags=re.M)


with open(a.scene) as f:
    scene = f.read()
new = re.sub(r"^[ \t]*begin_mesh\b.*?^[ \t]*end_mesh\b", block, scene, flags=re.M | re.S)
with open(out + ".part", "w") as f:
    f.write(new)
os.replace(out + ".part", out)
print(f"pack_scene: {out}: {count[0]} moving meshes, {count[1]} files packed")
