#!/usr/bin/env python3
"""Render a movie from one .ray scene plus a description of how things move.

    ./movie.py scenes/movie_copper_orbit.ray [--frames N] [--fps F] [--seed S]
               [--threads T] [--out renders/movies/NAME.mp4] [--still SECONDS]
               [--n N] [--noise-target T] [--max-samples M] [--denoise]
               [--shutter S] [--shutter-steps K] [--shutter-position start|center|end]
               [--same-seed] [--resume] [--gpu] [--pieces N] [--linear] [--texture-filter on|off] [--cwd DIR]

The scene is an ordinary .ray file with two additions (ideas copied from POV-Ray's
`clock` and glTF's keyframe channels):

1. A `begin_animation ... end_animation` block of named keyframe tracks:

       begin_animation
         duration 5            # seconds (frames = duration * fps unless --frames)
         fps 24
         seed 7                # the movie's; frame N renders with seed + N, so its noise is its own (see --same-seed)
         track angle           # a named value; keys are "key <seconds> <value(s)> [ease]"
           key 0   0   ease_in_out     # ease = how to get from THIS key to the next:
           key 5   360                 # linear (default), ease_in, ease_out, ease_in_out, step
         end_track
       end_animation

   A key may hold several numbers (`key 0  1 2 3`): the track is then a tuple.
2. Anywhere in the scene, `{expression}` is replaced per frame by its value. The expression
   is Python arithmetic over the track names, `t` (seconds), `u` (0..1 through the movie),
   `frame`, and math (sin, cos, rad, pi, sqrt, ...). E.g. `position {6*sin(rad(angle))} 4 {6*cos(rad(angle))}`.
   `{expression:spec}` formats the value with a Python format spec instead, so a file can be
   named per frame: `file meshes/walker_{frame:04d}.obj` (an integer spec takes the frame a
   sub-frame shutter time belongs to: the frame's own, never the next). That is how a
   deforming mesh plays: one OBJ per frame, as tools/blender/export_verdigray.py --animation
   writes them (mark it `deforming`, mesh.h). A float spec names sub-frames:
   `file meshes/walker_{frame:.4f}.obj`, as the exporter's --shutter writes them (below).

Paths in the scene are relative to scenes/ (mray runs from there); --cwd DIR runs it from DIR
instead, as an exported animation's own directory.

Each frame is expanded to a plain .ray, rendered by ./mray (from scenes/, so textures
resolve; see --cwd) to frames/frame_NNNN.png, then ffmpeg joins the frames into an H.264 mp4.
Motion blur: `shutter S` in the animation block (or --shutter S) keeps the shutter open for the
fraction S of the frame interval (0.5 = a "180 degree" film shutter; default 0 = off, and then
the frames are exactly what they were). `shutter_position start|center|end` (--shutter-position,
Blender's names) puts the frame's time at its opening (the default), middle or close. The scene
is expanded at K + 1 times across the shutter (`shutter_steps K` / --shutter-steps, default 4),
and every sphere whose position or radius moves, every polygon whose transform moves, and every
mesh whose file or placement moves gets those later states as motion lines: `motion_sphere x y z
r`, `motion_transform <4x4>`, and for a mesh `motion_file PATH` (its file changes: a deforming
mesh, mesh.h) or `motion_transform <4x4>` (its translate / rotate / scale change; with `recenter`
only a translate); a begin_hair block whose `curves` file moves gets `motion_curves PATH`
(hair.h). The camera too: a begin_view block whose eye, coi, up, focal, vwidth, focus_distance
or aperture changes gets `motion_view` lines (view.h). mray moves them in straight lines between
the states (so a turning blade follows its arc in K chords; a camera's axes, and a turning mesh's,
turn evenly); every ray of a camera sample sees them at that sample's time. A
mesh whose key files are missing (the export's shutter differs) is shown unblurred, with a
warning. The moving blocks take their first state, everything else (the lights) the
frame's time. NOT blurred: lights, volumes, materials, vertex lists and the camera's other words;
the script names any of those that move.
Frames are finals: not denoised, a fixed n x n samples (passes) per pixel: the scene's n, or
--n N. --noise-target T samples each pixel until its noise is under T instead (up to
--max-samples), with `integrator whitted` only. --denoise runs Open Image Denoise on the frames
(a fast preview, not a final: the denoiser guesses at what the samples didn't reach).
Frame N renders with the seed `seed` + N, a --still too: every frame has noise of its own, which moves
like a film's grain. With one seed for all (--same-seed) part of it stands still on the picture while
the scene moves behind it, like dirt on the lens.
--pieces N (with --gpu) keeps the frame at work on disk N passes at a time (src/pieces.h): after a crash
or a stop, the same command with --resume goes on inside the frame, with the first piece that is missing; finished
frames stay. (Without --resume a movie starts over; where pieces lie it refuses.) A piece holds the seed in its name, and a key of the scene, its files, the options
and the program, so pieces of another picture are never mixed in. What mray says goes to mray.log beside the frames.
--gpu renders every frame on the GPU in ONE mray process (mray --gpu --sequence), so the
CUDA/OptiX context and the compiled pipeline are made once, not once per frame.
"""
import argparse, glob, math, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
EASES = {
    "linear":      lambda s: s,
    "step":        lambda s: 0.0,
    "ease_in":     lambda s: s * s,
    "ease_out":    lambda s: 1 - (1 - s) * (1 - s),
    "ease_in_out": lambda s: s * s * (3 - 2 * s),     # smoothstep
}
MATH = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
MATH.update(rad=math.radians, deg=math.degrees, abs=abs, min=min, max=max)


def die(msg):
    sys.exit(f"movie: {msg}")


def parse_animation(text):
    """Split the scene into (scene text without the block, settings, tracks)."""
    m = re.search(r"^\s*begin_animation\b(.*?)^\s*end_animation\b", text, re.S | re.M)
    if not m:
        die("no begin_animation ... end_animation block in the scene")
    settings, tracks, cur = {}, {}, None
    for n, raw in enumerate(m.group(1).splitlines(), 1):
        w = raw.split("#", 1)[0].split()
        if not w:
            continue
        if w[0] not in ("end_track",) and len(w) < 2:
            die(f"animation line {n}: '{w[0]}' needs a value: {raw.strip()}")
        if w[0] == "track":
            cur = tracks.setdefault(w[1], [])
        elif w[0] == "end_track":
            cur = None
        elif w[0] == "key":
            if cur is None:
                die(f"animation line {n}: 'key' outside a track: {raw.strip()}")
            ease = "linear"
            if w[-1] in EASES:
                ease = w.pop()
            try:
                time_, vals = float(w[1]), [float(x) for x in w[2:]]
            except ValueError:
                die(f"animation line {n}: expected 'key <seconds> <numbers> [ease]' "
                    f"(eases: {', '.join(EASES)}): {raw.strip()}")
            if not vals:
                die(f"animation line {n}: key has no value: {raw.strip()}")
            cur.append((time_, vals, ease))
        elif w[0] in ("duration", "fps", "seed", "shutter", "shutter_steps"):
            settings[w[0]] = float(w[1])
        elif w[0] == "shutter_position":
            settings[w[0]] = w[1]
        else:
            die(f"animation line {n}: unknown word '{w[0]}'")
    for name, keys in tracks.items():
        keys.sort(key=lambda k: k[0])
        if not keys or len({len(k[1]) for k in keys}) != 1:
            die(f"track '{name}': needs keys that all have the same number of values")
    return text[:m.start()] + text[m.end():], settings, tracks


def sample(keys, t):
    """Value of a track at time t: held before the first key and after the last."""
    if t <= keys[0][0]:
        vals = keys[0][1]
    elif t >= keys[-1][0]:
        vals = keys[-1][1]
    else:
        for (t0, a, ease), (t1, b, _) in zip(keys, keys[1:]):
            if t0 <= t <= t1:
                s = EASES[ease]((t - t0) / (t1 - t0)) if t1 > t0 else 1.0
                vals = [x + (y - x) * s for x, y in zip(a, b)]
                break
    return vals[0] if len(vals) == 1 else tuple(vals)


SPEC = re.compile(r"[<>=^]?[+\- ]?#?0?\d*[,_]?(?:\.\d+)?[bcdeEfFgGnosxX%]?")


def expand(scene, tracks, t, u, frame, base=None):
    """The scene at time t. base: (t, u, frame) of the frame a sub-frame shutter time belongs
    to; integer-spec values ({frame:04d}, a per-frame file) are taken there (t-0ab499: a sub-time
    past the next frame's time no longer names the next frame's file)."""
    def environment(t, u, frame):
        env = dict(MATH, t=t, u=u, frame=frame)
        env.update({name: sample(keys, t) for name, keys in tracks.items()})
        return env
    env = environment(t, u, frame)
    env_int = environment(*base) if base is not None else env

    def sub(m):
        code, spec = m.group(1), None
        head, colon, tail = code.rpartition(":")
        if colon and head.strip() and SPEC.fullmatch(tail):     # {expression:spec}
            code, spec = head, tail
        try:
            integer = spec is not None and spec[-1:] in tuple("bcdoxXn")
            v = eval(code, {"__builtins__": {}}, env_int if integer else env)
            if spec is not None:
                if spec[-1:] in tuple("bcdoxXn") and isinstance(v, float):
                    v = int(math.floor(v + 1e-9))     # a shutter time's frame
                return format(v, spec)
        except Exception as e:
            die(f"frame {frame}: cannot evaluate {{{m.group(1)}}}: {type(e).__name__}: {e}")
        return " ".join(f"{x:.6g}" for x in v) if isinstance(v, tuple) else f"{v:.6g}"
    # comment lines ("# ...") are left alone, so braces in prose don't need to be valid
    return "".join(l if l.lstrip().startswith("#") else re.sub(r"\{([^{}]+)\}", sub, l)
                   for l in scene.splitlines(keepends=True))


SHUTTER_OPEN = {"start": 0.0, "center": 0.5, "end": 1.0}    # the shutter opens this much of it before the frame


def shutter_offset(shutter, j, steps, opens):
    """State j's time after the frame's, in frames (tools/blender/export_verdigray.py's
    --shutter names its key files by frame + this, so keep the arithmetic the same)."""
    return shutter * (j / steps - opens)


def numbers(code, keyword, count):
    """The `count` numbers after the last `keyword` in a block's text (materials and comments removed)."""
    code = re.sub(r"^[ \t]*#.*$|[ \t]#[ \t].*$", "", code, flags=re.M)
    w = re.sub(r"\bbegin_material\b.*?\bend_material\b", " ", code, flags=re.S).split()
    for i in range(len(w) - 1, -1, -1):
        if w[i] == keyword:
            try:
                v = [float(x) for x in w[i + 1:i + 1 + count]]
            except ValueError:
                return None
            return v if len(v) == count else None
    return None


BLOCK = re.compile(r"^[ \t]*begin_(sphere|poly|mesh|hair|view)\b.*?^(?=[ \t]*end_\1\b)", re.S | re.M)


def motion_lines(kind, code):
    """The movable state of a sphere / polygon block, as numbers (None if unreadable)."""
    if kind == "sphere":
        p, r = numbers(code, "position", 3), numbers(code, "radius", 1)
        return None if p is None or r is None else p + r
    return numbers(code, "transform", 16)


def mesh_state(code):
    """A begin_mesh block's file and placement (mesh.cc: scale, then rotate x y z in degrees,
    recenter, translate), or None if unreadable."""
    plain = re.sub(r"^[ \t]*#.*$|[ \t]#[ \t].*$", "", code, flags=re.M)
    plain = re.sub(r"\bbegin_material\b.*?\bend_material\b", " ", plain, flags=re.S)
    f = re.findall(r"^[ \t]*file[ \t]+(\S+)", plain, flags=re.M)
    if not f:
        return None
    scale = numbers(code, "scale", 1) or [1.0]
    return {"file": f[-1].strip('"'), "raw": re.search(r"^[ \t]*shape\b", plain, flags=re.M) is not None, "scale": scale[0], "rotate": numbers(code, "rotate", 3) or [0.0] * 3,
            "translate": numbers(code, "translate", 3) or [0.0] * 3,
            "recenter": re.search(r"^[ \t]*recenter\b", plain, flags=re.M) is not None}


def matmul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def placement(st):
    """mesh.cc's xform as a matrix: translate * Rz * Ry * Rx * scale (without recenter)."""
    rx, ry, rz = (math.radians(x) for x in st["rotate"])
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = [[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]]
    Ry = [[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]]
    Rz = [[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    k = st["scale"]
    S = [[k, 0, 0, 0], [0, k, 0, 0], [0, 0, k, 0], [0, 0, 0, 1]]
    T = [[1, 0, 0, st["translate"][0]], [0, 1, 0, st["translate"][1]], [0, 0, 1, st["translate"][2]], [0, 0, 0, 1]]
    return matmul(T, matmul(Rz, matmul(Ry, matmul(Rx, S))))


def placement_inverse(st):
    """The inverse of placement(st): scale^-1 * Rx^T * Ry^T * Rz^T * translate^-1."""
    M = placement(dict(st, translate=[0.0] * 3))
    k = st["scale"]
    R = [[M[c][r] / (k * k) for c in range(3)] + [0.0] for r in range(3)] + [[0, 0, 0, 1]]  # (R S)^-1 = S^-1 R^T
    t = st["translate"]
    return matmul(R, [[1, 0, 0, -t[0]], [0, 1, 0, -t[1]], [0, 0, 1, -t[2]], [0, 0, 0, 1]])


def hair_motion(codes, cwd):
    """A begin_hair block at the shutter's times -> (its `motion_curves` lines for keys 1..,
    the words they cover, why not blurred): the block's `curves` file changes (hair.h)."""
    files = []
    for code in codes:
        plain = re.sub(r"^[ \t]*#.*$|[ \t]#[ \t].*$", "", code, flags=re.M)
        plain = re.sub(r"\bbegin_material\b.*?\bend_material\b", " ", plain, flags=re.S)
        f = re.findall(r"^[ \t]*curves[ \t]+(\S+)", plain, flags=re.M)
        files.append(f[-1].strip('"') if f else None)
    if None in files or all(f == files[0] for f in files):
        return [], set(), None
    missing = [f for f in files if not os.path.exists(os.path.join(cwd, f))]
    if missing:
        return [], set(), f"its key file {missing[0]} is missing (exported with another shutter?)"
    return [f"      motion_curves {f}\n" for f in files[1:]], {"curves"}, None


def mesh_motion(states, cwd):
    """A mesh block's states -> (motion lines for keys 1.., the words they cover, why not blurred)."""
    if None in states:
        return [], set(), None
    files = [s["file"] for s in states]
    place = [(s["scale"], tuple(s["rotate"]), tuple(s["translate"]), s["recenter"]) for s in states]
    lines, covered, why = [], set(), None
    if any(f != files[0] for f in files):
        missing = [f for f in files if not os.path.exists(os.path.join(cwd, f))]
        if missing and states[0]["raw"]:        # (raw files belong together or are an error: src/raw_mesh.h)
            die(f"the raw points file {missing[0]} is missing (exported with another shutter?); nothing is rendered")
        if missing:
            return [], set(), f"its key file {missing[0]} is missing (exported with another shutter?)"
        lines += [f"      motion_file {f}\n" for f in files[1:]]
        covered.add("file")
        if any(p != place[0] for p in place):
            why = "its file and its placement both change (the placement is not blurred)"
    elif any(p != place[0] for p in place):
        turned = any(p[:2] != place[0][:2] for p in place)
        if place[0][3] and turned:
            return [], set(), "it turns or scales with `recenter` (not blurred)"
        inv = placement_inverse(states[0])
        for s in states[1:]:
            M = matmul(placement(s), inv)
            lines.append("      motion_transform " + " ".join(f"{M[r][c]:.9g}" for r in range(4) for c in range(4)) + "\n")
        covered |= {"scale", "rotate", "translate"}
    return lines, covered, why


VIEW_WORDS = (("eye", 3), ("coi", 3), ("up", 3), ("focal", 1), ("vwidth", 1), ("focus_distance", 1), ("aperture", 1))


def view_motion(codes):
    """A begin_view block's states -> (its `motion_view` lines for keys 1.., the words they cover,
    why not blurred): the camera moves, turns, zooms or refocuses (view.h)."""
    words = VIEW_WORDS
    keys = [[numbers(c, w, n) for w, n in words] for c in codes]
    for k, code in zip(keys, codes):
        for i in (5, 6):                # a word that is not there: no lens, and no focus set
            if k[i] is None and not re.search(r"^[ \t]*" + words[i][0] + r"\b", code, flags=re.M):
                k[i] = [0.0]
    if any(v is None for k in keys for v in k) or all(k == keys[0] for k in keys):
        return [], set(), None
    lens, why = [k[6][0] > 0 for k in keys], None
    if any(lens) and (not all(lens) or any(k[5][0] <= 0 for k in keys)):    # (mray keeps the first state's two)
        why = "its aperture goes to or from 0, or has no focus_distance (that is not blurred)"
    return ["      motion_view " + "  ".join(" ".join(f"{x:.12g}" for x in v) for v in k) + "\n" for k in keys[1:]], \
        {w for w, n in words}, why


def view_first(base, first):
    """The view block at the frame's time with the words `motion_view` moves as they are in its first state."""
    a, b = base.splitlines(True), first.splitlines(True)
    moved = {w for w, n in VIEW_WORDS}
    return "".join(y if x.split() and x.split()[0] in moved else x for x, y in zip(a, b)) if len(a) == len(b) else first


def add_motion(states, base=None, cwd="."):
    """states: the expanded scene at equally spaced times across the shutter; base: the scene at
    the frame's time (default: the first state). Returns base, each moving block replaced by its
    first state plus its later ones as motion_* lines, and the names of the blocks that also
    change but are not blurred."""
    base = states[0] if base is None else base
    blocks = [list(BLOCK.finditer(s)) for s in states]
    bb = list(BLOCK.finditer(base))
    out, last, cover, notes = [], 0, {}, []   # cover: block start line -> words its motion lines cover
    for n, m in enumerate(bb):
        kind = m.group(1)
        if kind == "mesh":
            add, words, why = mesh_motion([mesh_state(b[n].group(0)) for b in blocks], cwd)
            if why:
                notes.append(f"mesh {mesh_state(m.group(0))['file'] if mesh_state(m.group(0)) else '?'}: {why}")
            if not add:
                continue
        elif kind == "hair":
            add, words, why = hair_motion([b[n].group(0) for b in blocks], cwd)
            if why:
                notes.append(f"hair: {why}")
            if not add:
                continue
        elif kind == "view":
            add, words, why = view_motion([b[n].group(0) for b in blocks])
            if why:
                notes.append(f"the camera: {why}")
            if not add:
                continue
        else:
            keys = [motion_lines(kind, b[n].group(0)) for b in blocks]
            if None in keys or all(k == keys[0] for k in keys):
                continue
            word = "motion_sphere" if kind == "sphere" else "motion_transform"
            add = [f"      {word} " + " ".join(f"{x:.9g}" for x in k) + "\n" for k in keys[1:]]
            words = {"position", "radius"} if kind == "sphere" else {"transform"}
        out.append(base[last:m.start()])
        out.append(view_first(m.group(0), blocks[0][n].group(0)) if kind == "view" else blocks[0][n].group(0))
        out.extend(add)
        last = m.end()
        cover[base.count("\n", 0, m.start())] = words
    out.append(base[last:])

    still, stack = set(), []            # changed lines that motion_* lines do not cover
    others = [s.splitlines() for s in states]
    word, words = None, set()
    for i, line in enumerate(base.splitlines()):
        w = line.split()
        if w and w[0].startswith("begin_"):
            stack.append(w[0][6:])
            if len(stack) == 1 or stack[-1] in ("sphere", "poly", "mesh", "hair", "view"):
                words = cover.get(i, set())
        if w and not w[0].startswith("#"):
            if w[0][0].isalpha():
                word = w[0]
            if any(i < len(o) and o[i] != line for o in others):
                top = stack[-1] if stack else "frame"
                if word not in words:
                    still.add(f"{top} {word}")
        if w and w[0].startswith("end_") and stack:
            if stack.pop() in ("sphere", "poly", "mesh", "hair", "view") or not stack:
                words = set()               # past the block: its motion lines cover nothing
    return "".join(out), sorted(still | set(notes))


def view_n(scene, n=None):
    """(the scene, with its view's `n` set to n if given; the view's `n` as text: "1" if it has none, as mray)"""
    m = re.search(r"(?ms)^[ \t]*begin_view\b.*?^[ \t]*end_view\b", scene)
    if not m:
        return scene, "1"
    line = re.search(r"(?m)^[ \t]*n[ \t]+([^#\n]*?)[ \t]*(?=#|$)", m[0])
    if n is None:
        return scene, line[1] if line else "1"
    if line:
        at, end = m.start() + line.start(1), m.start() + line.end(1)
        return scene[:at] + str(n) + scene[end:], str(n)
    at = m.start() + m[0].index("begin_view") + len("begin_view")
    at = scene.index("\n", at) + 1
    return scene[:at] + f"  n {n}\n" + scene[at:], str(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scene")
    ap.add_argument("--frames", type=int, help="frame count (default: duration * fps)")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--seed", type=int, help="the movie's seed (default: the scene's, or 1); frame N takes seed + N")
    ap.add_argument("--same-seed", action="store_true", help="every frame takes the movie's seed itself: noise that stands still")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", help="mp4 path (default renders/movies/<scene>.mp4)")
    ap.add_argument("--still", type=float, metavar="SECONDS", help="render only the frame at this time, to <out>.png")
    ap.add_argument("--keep-ray", action="store_true", help="also keep each frame's expanded .ray")
    ap.add_argument("--shutter", type=float, help="motion blur: shutter open for this fraction of a frame (default 0 = off)")
    ap.add_argument("--shutter-steps", type=int, help="straight segments per shutter (default 4, at most 128)")
    ap.add_argument("--shutter-position", choices=["start", "center", "end"],
                    help="where the frame's time is in the open shutter (default start)")
    ap.add_argument("--denoise", action="store_true",
                    help="preview: denoise the frames with Open Image Denoise (finals are not denoised)")
    ap.add_argument("--no-denoise", action="store_true", help="(the default now; kept so old commands still run)")
    ap.add_argument("--n", type=int, help="n x n samples (passes) per pixel (default: the scene's n)")
    ap.add_argument("--noise-target", type=float, default=0.0,
                    help="sample each pixel until its noise estimate is under this, not n x n times "
                         "(default 0 = off; `integrator whitted` only)")
    ap.add_argument("--max-samples", type=int, default=512, help="noise target: at most this many samples per pixel (default 512)")
    ap.add_argument("--gpu", action="store_true",
                    help="render on the GPU (mray --gpu), all frames in one warm process")
    ap.add_argument("--linear", action="store_true",
                    help="also keep each frame's linear light, before the tone map: frame_NNNN.pfm (--gpu)")
    ap.add_argument("--pieces", type=int, metavar="N",
                    help="keep a frame on disk N passes at a time, as linear files with its seed in their names "
                         "(src/pieces.h): a stopped run loses at most one (--gpu; implies --linear)")
    ap.add_argument("--keep-pieces", action="store_true", help="keep a frame's pieces once the frame is finished")
    ap.add_argument("--noise-samples", metavar="V", help="mray --noise-samples: on, off or M[,GRAIN] (default: the scene's)")
    ap.add_argument("--texture-filter", choices=["on", "off"],
                    help="mray --texture-filter: off renders the textures point sampled, as before (default: the scene's)")
    ap.add_argument("--cwd", metavar="DIR",
                    help="the directory mray runs in, which the scene's paths are relative to (default: scenes/)")
    ap.add_argument("--lamp-learn-every", type=int, metavar="N",
                    help="learn where the lamp paths are sent (mray --lamp-learn) once for each block of N frames, from the block's "
                         "first frame, and keep it in a file beside the frames (--gpu; default: each frame learns for itself)")
    ap.add_argument("--lamp-learn", choices=["on", "all"], help="with --lamp-learn-every: all: the lamps' own paths too")
    ap.add_argument("--cuts", metavar="F,F..", default="",
                    help="with --lamp-learn-every: frames where the film cuts to another view or scene: a new block begins there")
    ap.add_argument("--resume", action="store_true",
                    help="keep the frames already rendered and render only the missing ones (same scene and flags)")
    a = ap.parse_args()

    name = os.path.splitext(os.path.basename(a.scene))[0]
    scene, st, tracks = parse_animation(open(a.scene).read())
    if a.n is not None and a.n < 1:
        ap.error("--n: at least 1")
    if a.pieces is not None and a.pieces < 1:
        ap.error("--pieces: at least 1")
    if (a.pieces or a.linear) and (not a.gpu or a.still is not None):
        ap.error("--pieces and --linear are for a movie with --gpu")
    a.linear = a.linear or bool(a.pieces)
    if a.lamp_learn_every is not None and a.lamp_learn_every < 1:
        ap.error("--lamp-learn-every: at least 1")
    if a.lamp_learn_every and (not a.gpu or a.still is not None):
        ap.error("--lamp-learn-every is for a movie with --gpu")
    if (a.cuts or a.lamp_learn) and not a.lamp_learn_every:
        ap.error("--cuts and --lamp-learn go with --lamp-learn-every")
    try:
        cuts = sorted({0} | {int(c) for c in a.cuts.split(",") if c.strip()})
    except ValueError:
        ap.error("--cuts: frame numbers with commas between them")
    scene, n = view_n(scene, a.n)
    if a.noise_target <= 0:
        print(f"movie: {int(n) ** 2 if n.isdigit() else n + ' squared'} samples per pixel "
              f"({'--n' if a.n else 'the scene' + chr(39) + 's n'} {n})", file=sys.stderr)
    fps = a.fps or st.get("fps", 24)
    frames = a.frames or max(1, round(st.get("duration", 4) * fps))
    seed = a.seed if a.seed is not None else int(st.get("seed", 1))
    shutter = a.shutter if a.shutter is not None else st.get("shutter", 0.0)
    steps = a.shutter_steps if a.shutter_steps is not None else int(st.get("shutter_steps", 4))
    position = a.shutter_position or st.get("shutter_position", "start")
    if shutter < 0 or not 1 <= steps <= 128:
        die("shutter must be >= 0 and shutter_steps 1..128")
    if position not in SHUTTER_OPEN:
        die("shutter_position must be start, center or end")
    out = os.path.abspath(a.out or os.path.join(ROOT, "renders", "movies", name + ".mp4"))
    fdir = os.path.splitext(out)[0] + "_frames"

    cwd = os.path.abspath(a.cwd) if a.cwd else os.path.join(ROOT, "scenes")
    mray = os.path.join(ROOT, "mray")
    if not os.access(mray, os.X_OK):
        subprocess.run(["make", "-C", ROOT], check=True)
    for tool in ("magick",) + (() if a.still is not None else ("ffmpeg",)):
        if not shutil.which(tool):
            die(f"'{tool}' not found on PATH")

    # Frame i is at t = i/fps, so the last frame is at duration - 1/fps: a movie whose tracks
    # end where they started (a full orbit) loops without a repeated frame.
    span = max(1, frames - 1) / fps
    warned, warned_still = [], []

    def frame_ray(i, t):
        ray = expand(scene, tracks, t, min(1.0, t / span), i)
        if shutter > 0:
            opens = SHUTTER_OPEN[position]
            states = [ray] if opens == 0 else []
            for j in range(len(states), steps + 1):
                dt = shutter_offset(shutter, j, steps, opens)    # in frames
                tj = t + dt / fps
                states.append(expand(scene, tracks, tj, min(1.0, tj / span), i + dt, (t, min(1.0, t / span), i)))
            ray, still = add_motion(states, ray, cwd)
            if still and not warned_still:
                warned_still.append(1)
                print(f"movie: shutter: these move but are not blurred (frame {i}, shown once): "
                      + ", ".join(still), file=sys.stderr)
        return ray

    def frame_seed(i):
        return seed if a.same_seed else seed + i

    def block_of(i):
        """The first frame of frame i's block (--lamp-learn-every): the same whichever frames are drawn"""
        cut = max(c for c in cuts if c <= i)
        return i - (i - cut) % a.lamp_learn_every

    def block_end(b):
        """The last frame of the block that begins at frame b, likewise"""
        return min([b + a.lamp_learn_every, frames] + [c for c in cuts if c > b]) - 1

    mray_flags = ["--denoise" if a.denoise else "--no-denoise"] + \
        (["--noise-target", str(a.noise_target), "--max-samples", str(a.max_samples)] if a.noise_target > 0 else []) + \
        (["--threads", str(a.threads)] if a.threads else []) + (["--gpu"] if a.gpu else []) + \
        (["--texture-filter", a.texture_filter] if a.texture_filter else []) + \
        (["--noise-samples", a.noise_samples] if a.noise_samples else []) + \
        (["--pieces", str(a.pieces)] if a.pieces else []) + \
        (["--lamp-learn", a.lamp_learn or "on"] if a.lamp_learn_every else [])
    # mray exits 0 even when it skips a bad block, so show its non-progress messages (once)
    noise = re.compile(r"\s*(pass \d|render: |Rendering |samples \d+-\d+ |embree:|accel:|\d+ of \d+ pixels|denoised in |denoise: device "
                       r"|gpu: \d+ triangles|gpu: .* MiB; start-up|gpu render: |gpu: traced in|gpu: \d+ of \d+ pixels|sequence: "
                       r"|gpu: warm: |clock: |pieces: )")

    def say_once(i, err):
        msgs = [l for l in err.replace("\r", "\n").splitlines() if l.strip() and not noise.match(l)]
        if msgs and not warned:
            warned.append(1)
            print(f"movie: mray said on frame {i} (shown once):\n  " + "\n  ".join(msgs[:20]), file=sys.stderr)

    def render(i, t, png):
        ray = frame_ray(i, t)
        if a.keep_ray:
            open(png[:-4] + ".ray", "w").write(ray)
        cmd = [mray] + mray_flags + ["--seed", str(frame_seed(i)), "--grain-frame", str(i)]
        r = subprocess.run(cmd, input=ray.encode(), cwd=cwd,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode or not r.stdout:
            die(f"mray failed on frame {i} (t={t:.3f}s), exit {r.returncode}:\n{r.stderr.decode()[-2000:]}")
        say_once(i, r.stderr.decode())
        subprocess.run(["magick", "-", "-flip", png], input=r.stdout, check=True)

    def linear_of(i):
        return os.path.join(fdir, f"frame_{i:04d}.pfm")

    def render_sequence(todo, progress):
        """--gpu: the frames (i, png) in one mray --sequence process; each frame's .ray and
        .ppm sit beside its png until it is converted"""
        lst = os.path.join(fdir, "sequence.txt")
        firsts = {}                           # block: the scene of its first frame, which it learns from (mray reads or makes the table)
        extra = [lst]                         # what is of no use once all is drawn
        with open(lst, "w") as f:
            for i, png in todo:
                ray = frame_ray(i, i / fps)
                open(png[:-4] + ".ray", "w").write(ray)
                learn = ""
                if a.lamp_learn_every:
                    b = block_of(i)
                    stem = os.path.join(fdir, f"learn_{b:04d}")
                    if b not in firsts:
                        firsts[b] = stem + ".ray"
                        open(firsts[b], "w").write(ray if b == i else frame_ray(b, b / fps))
                        extra.append(firsts[b])
                        e = block_end(b)
                        if e > b:             # ... and its last, which says with it how many lamp paths there are
                            open(stem + "_last.ray", "w").write(frame_ray(e, e / fps))
                            extra.append(stem + "_last.ray")
                            firsts[b] += f" last={stem}_last.ray"
                    learn = f" learn={firsts[b]} table={stem}.table block={b}"
                f.write(f"{png[:-4]}.ray {png[:-4]}.ppm {i} seed={frame_seed(i)}"
                        + (f" linear={linear_of(i)}" if a.linear else "") + learn + "\n")
        p = subprocess.Popen([mray] + mray_flags + ["--sequence", lst], cwd=cwd,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        err, current, finished = [], None, 0

        def finish(k):
            i, png = todo[k]
            subprocess.run(["magick", png[:-4] + ".ppm", "-flip", png], check=True)
            os.remove(png[:-4] + ".ppm")
            if a.linear and not os.path.exists(linear_of(i)):
                die(f"mray wrote no linear picture for frame {i}: {linear_of(i)}")
            if a.keep_ray:
                os.replace(png[:-4] + ".ray", os.path.join(fdir, f"frame_{i:04d}.ray"))
            else:
                os.remove(png[:-4] + ".ray")
            say_once(i, "".join(err))
            progress(k, png)
            if a.pieces and not a.keep_pieces:    # the frame is whole and has its name: its pieces have done their work
                stem = glob.escape(linear_of(i)[:-4])
                for old in glob.glob(stem + ".s*.of*.pfm") + glob.glob(stem + ".s*.of*.plan*"):
                    os.remove(old)

        # all that mray says, a run after the other: its clock lines tell where the time went
        log = open(os.path.join(fdir, "mray.log"), "a", buffering=1)
        log.write(f"== {time.strftime('%Y-%m-%d %H:%M:%S')}: {len(todo)} frame(s) to make\n")
        try:
            for line in p.stderr:
                log.write(line)
                if line.startswith("sequence: frame "):
                    if current is not None:
                        finish(current)
                        finished += 1
                    current = int(line.split()[2].rstrip(":"))
                    err = []
                elif current is not None and line.startswith("lamp learn: block ") and ": learned now, from " in line:
                    finish(current)           # the next block is learned first: this frame is done
                    finished += 1
                    current, err = None, [line]
                else:
                    err.append(line)
            if p.wait():
                frame = todo[current][0] if current is not None else "?"
                die(f"mray --sequence failed on frame {frame}, exit {p.returncode}:\n{''.join(err)[-2000:]}")
            if current is not None:
                finish(current)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            log.close()
        for old in extra:   # (the tables stay: a table that does not fit is refused)
            os.remove(old)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    if a.still is not None:
        png = os.path.splitext(out)[0] + f"_t{a.still:g}.png"
        render(round(a.still * fps), a.still, png)
        print(f"wrote {png}")
        return

    os.makedirs(fdir, exist_ok=True)
    if not a.resume:
        if glob.glob(glob.escape(fdir) + "/frame_*.s*.of*.pfm"):    # hours of light may be in them
            die(f"there are pieces of a frame in {fdir}: --resume goes on with them (or remove them to start over)")
        for old in os.listdir(fdir):
            if old.startswith("frame_"):
                os.remove(os.path.join(fdir, old))
    t0 = time.time()
    done = [0]                                # frames rendered by this run

    def whole(png):                           # its last 12 bytes are the end chunk: a power cut may leave a name without content
        with open(png, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 12))
            return f.read()[4:8] == b"IEND"

    for old in glob.glob(glob.escape(fdir) + "/frame_*.png"):
        if not whole(old):
            print(f"movie: {old} is not whole: made again", file=sys.stderr)
            os.remove(old)
    todo = [i for i in range(frames) if not os.path.exists(os.path.join(fdir, f"frame_{i:04d}.png"))]

    def progress(i, part):
        for path in (part, fdir):             # on the disk, then named, then its pieces may go (render_sequence)
            if path == fdir:
                os.replace(part, os.path.join(fdir, f"frame_{i:04d}.png"))  # a frame on disk is always a whole one
            fd = os.open(path, os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
        done[0] += 1
        el = time.time() - t0
        print(f"\rframe {i + 1}/{frames}  {el:5.1f}s elapsed, ~{el / done[0] * (len(todo) - done[0]):4.0f}s left",
              end="", file=sys.stderr, flush=True)

    if a.gpu and todo:
        render_sequence([(i, os.path.join(fdir, f"part_{i:04d}.png")) for i in todo],
                        lambda k, part: progress(todo[k], part))
    for i in ([] if a.gpu else todo):         # --resume skips the frames on disk
        part = os.path.join(fdir, f"part_{i:04d}.png")
        render(i, i / fps, part)
        progress(i, part)
    print(file=sys.stderr)
    render_seconds = time.time() - t0

    # The first encoder that works. Fedora's ffmpeg-free lists libopenh264 but fails to open it
    # unless the openh264 package is installed, so each is tried rather than trusted.
    tries = [("libx264", ["-crf", "18", "-preset", "slow"]),
             ("libopenh264", ["-b:v", "8M"]),
             ("libvpx-vp9", ["-crf", "20", "-b:v", "0", "-row-mt", "1"]),
             ("mpeg4", ["-q:v", "2"])]
    for codec, vq in tries:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}",
               "-i", os.path.join(fdir, "frame_%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v", codec, *vq, "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and os.path.getsize(out) > 0:
            break
        print(f"movie: encoder {codec} failed, trying the next: {(r.stderr.strip().splitlines() or [''])[-1]}", file=sys.stderr)
    else:
        if os.path.exists(out):
            os.remove(out)
        die(f"no encoder worked; last ffmpeg error:\n{r.stderr}")
    print(f"wrote {out}  ({frames} frames at {fps:g} fps, {codec}, seed {seed}, {time.time() - t0:.0f}s; "
          f"frames rendered in {render_seconds:.1f}s{' on the GPU' if a.gpu else ''}); frames in {fdir}")


if __name__ == "__main__":
    main()
