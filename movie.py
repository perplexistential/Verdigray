#!/usr/bin/env python3
"""Render a movie from one .ray scene plus a description of how things move.

    ./movie.py scenes/movie_copper_orbit.ray [--frames N] [--fps F] [--seed S]
               [--threads T] [--out renders/movies/NAME.mp4] [--still SECONDS]
               [--noise-target T] [--max-samples M] [--denoise]
               [--shutter S] [--shutter-steps K] [--resume] [--gpu] [--texture-filter on|off] [--cwd DIR]

The scene is an ordinary .ray file with two additions (ideas copied from POV-Ray's
`clock` and glTF's keyframe channels):

1. A `begin_animation ... end_animation` block of named keyframe tracks:

       begin_animation
         duration 5            # seconds (frames = duration * fps unless --frames)
         fps 24
         seed 7                # fixed per movie, so sampling noise does not flicker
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
   sub-frame shutter time belongs to). That is how a deforming mesh plays: one OBJ per frame,
   as tools/blender/export_verdigray.py --animation writes them (mark it `deforming`, mesh.h).

Paths in the scene are relative to scenes/ (mray runs from there); --cwd DIR runs it from DIR
instead, as an exported animation's own directory.

Each frame is expanded to a plain .ray, rendered by ./mray (from scenes/, so textures
resolve; see --cwd) to frames/frame_NNNN.png, then ffmpeg joins the frames into an H.264 mp4.
Motion blur: `shutter S` in the animation block (or --shutter S) keeps the shutter open for the
fraction S of the frame interval, from the frame's time on (0.5 = a "180 degree" film shutter;
default 0 = off, and then the frames are exactly what they were). The scene is expanded at K + 1
times across the shutter (`shutter_steps K` / --shutter-steps, default 4), and every sphere whose
position or radius moves, and every polygon whose transform moves, gets those later states as
`motion_sphere x y z r` / `motion_transform <4x4>` lines. mray moves them in straight lines
between the states (so a turning blade follows its arc in K chords). NOT blurred: the camera,
lights, meshes, volumes, materials and vertex lists; the script names any of those that move.
Frames are finals: not denoised. Each pixel is sampled until its noise is under a target
(mray --noise-target, default 0.02, up to --max-samples 512 per pixel); --noise-target 0
samples as the scene's n says instead. --denoise runs Open Image Denoise on the frames (a
fast preview, not a final: the denoiser guesses at what the samples didn't reach).
--gpu renders every frame on the GPU in ONE mray process (mray --gpu --sequence), so the
CUDA/OptiX context and the compiled pipeline are made once, not once per frame.
"""
import argparse, math, os, re, shutil, subprocess, sys, time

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


def expand(scene, tracks, t, u, frame):
    env = dict(MATH, t=t, u=u, frame=frame)
    env.update({name: sample(keys, t) for name, keys in tracks.items()})

    def sub(m):
        code, spec = m.group(1), None
        head, colon, tail = code.rpartition(":")
        if colon and head.strip() and SPEC.fullmatch(tail):     # {expression:spec}
            code, spec = head, tail
        try:
            v = eval(code, {"__builtins__": {}}, env)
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


BLOCK = re.compile(r"^[ \t]*begin_(sphere|poly)\b.*?^(?=[ \t]*end_\1\b)", re.S | re.M)


def motion_lines(kind, code):
    """The movable state of a sphere / polygon block, as numbers (None if unreadable)."""
    if kind == "sphere":
        p, r = numbers(code, "position", 3), numbers(code, "radius", 1)
        return None if p is None or r is None else p + r
    return numbers(code, "transform", 16)


def add_motion(states):
    """states: the expanded scene at equally spaced times across the shutter. Returns the first,
    with the later positions of every moving sphere and polygon added as motion_* lines, and the
    names of the blocks that also change but are not blurred."""
    blocks = [list(BLOCK.finditer(s)) for s in states]
    base, out, last = states[0], [], 0
    for n, m in enumerate(blocks[0]):
        kind = m.group(1)
        keys = [motion_lines(kind, b[n].group(0)) for b in blocks]
        if None in keys or all(k == keys[0] for k in keys):
            continue
        word = "motion_sphere" if kind == "sphere" else "motion_transform"
        out.append(base[last:m.end()])
        out.extend(f"      {word} " + " ".join(f"{x:.9g}" for x in k) + "\n" for k in keys[1:])
        last = m.end()
    out.append(base[last:])

    still, stack = set(), []            # changed lines that motion_* lines do not cover
    others = [s.splitlines() for s in states[1:]]
    word, inside = None, 0
    for i, line in enumerate(base.splitlines()):
        w = line.split()
        if w and w[0].startswith("begin_"):
            stack.append(w[0][6:])
        if w and not w[0].startswith("#"):
            if w[0][0].isalpha():
                word = w[0]
            if any(o[i] != line for o in others):
                top = stack[-1] if stack else "frame"
                if not (top == "sphere" and word in ("position", "radius") or top == "poly" and word == "transform"):
                    still.add(f"{top} {word}")
        if w and w[0].startswith("end_") and stack:
            stack.pop()
    return "".join(out), sorted(still)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scene")
    ap.add_argument("--frames", type=int, help="frame count (default: duration * fps)")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", help="mp4 path (default renders/movies/<scene>.mp4)")
    ap.add_argument("--still", type=float, metavar="SECONDS", help="render only the frame at this time, to <out>.png")
    ap.add_argument("--keep-ray", action="store_true", help="also keep each frame's expanded .ray")
    ap.add_argument("--shutter", type=float, help="motion blur: shutter open for this fraction of a frame (default 0 = off)")
    ap.add_argument("--shutter-steps", type=int, help="straight segments per shutter (default 4, at most 128)")
    ap.add_argument("--denoise", action="store_true",
                    help="preview: denoise the frames with Open Image Denoise (finals are not denoised)")
    ap.add_argument("--no-denoise", action="store_true", help="(the default now; kept so old commands still run)")
    ap.add_argument("--noise-target", type=float, default=0.02,
                    help="sample each pixel until its noise estimate is under this (default 0.02; 0 = the scene's n)")
    ap.add_argument("--max-samples", type=int, default=512, help="noise target: at most this many samples per pixel (default 512)")
    ap.add_argument("--gpu", action="store_true",
                    help="render on the GPU (mray --gpu), all frames in one warm process")
    ap.add_argument("--texture-filter", choices=["on", "off"],
                    help="mray --texture-filter: off renders the textures point sampled, as before (default: the scene's)")
    ap.add_argument("--cwd", metavar="DIR",
                    help="the directory mray runs in, which the scene's paths are relative to (default: scenes/)")
    ap.add_argument("--resume", action="store_true",
                    help="keep the frames already rendered and render only the missing ones (same scene and flags)")
    a = ap.parse_args()

    name = os.path.splitext(os.path.basename(a.scene))[0]
    scene, st, tracks = parse_animation(open(a.scene).read())
    fps = a.fps or st.get("fps", 24)
    frames = a.frames or max(1, round(st.get("duration", 4) * fps))
    seed = a.seed if a.seed is not None else int(st.get("seed", 1))
    shutter = a.shutter if a.shutter is not None else st.get("shutter", 0.0)
    steps = a.shutter_steps if a.shutter_steps is not None else int(st.get("shutter_steps", 4))
    if shutter < 0 or not 1 <= steps <= 128:
        die("shutter must be >= 0 and shutter_steps 1..128")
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
            states = [ray]
            for j in range(1, steps + 1):
                dt = shutter * j / steps            # in frames
                tj = t + dt / fps
                states.append(expand(scene, tracks, tj, min(1.0, tj / span), i + dt))
            ray, still = add_motion(states)
            if still and not warned_still:
                warned_still.append(1)
                print(f"movie: shutter: these move but are not blurred (frame {i}, shown once): "
                      + ", ".join(still), file=sys.stderr)
        return ray

    mray_flags = ["--seed", str(seed), "--denoise" if a.denoise else "--no-denoise"] + \
        (["--noise-target", str(a.noise_target), "--max-samples", str(a.max_samples)] if a.noise_target > 0 else []) + \
        (["--threads", str(a.threads)] if a.threads else []) + (["--gpu"] if a.gpu else []) + \
        (["--texture-filter", a.texture_filter] if a.texture_filter else [])
    # mray exits 0 even when it skips a bad block, so show its non-progress messages (once)
    noise = re.compile(r"\s*(pass \d|render: |Rendering |samples \d+-\d+ |embree:|accel:|\d+ of \d+ pixels|denoised in |denoise: device "
                       r"|gpu: \d+ triangles|gpu: .* MiB; start-up|gpu render: |gpu: traced in|gpu: \d+ of \d+ pixels|sequence: "
                       r"|gpu: warm: )")

    def say_once(i, err):
        msgs = [l for l in err.replace("\r", "\n").splitlines() if l.strip() and not noise.match(l)]
        if msgs and not warned:
            warned.append(1)
            print(f"movie: mray said on frame {i} (shown once):\n  " + "\n  ".join(msgs[:20]), file=sys.stderr)

    def render(i, t, png):
        ray = frame_ray(i, t)
        if a.keep_ray:
            open(png[:-4] + ".ray", "w").write(ray)
        cmd = [mray] + mray_flags + ["--grain-frame", str(i)]
        r = subprocess.run(cmd, input=ray.encode(), cwd=cwd,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode or not r.stdout:
            die(f"mray failed on frame {i} (t={t:.3f}s), exit {r.returncode}:\n{r.stderr.decode()[-2000:]}")
        say_once(i, r.stderr.decode())
        subprocess.run(["magick", "-", "-flip", png], input=r.stdout, check=True)

    def render_sequence(todo, progress):
        """--gpu: the frames (i, png) in one mray --sequence process; each frame's .ray and
        .ppm sit beside its png until it is converted"""
        lst = os.path.join(fdir, "sequence.txt")
        with open(lst, "w") as f:
            for i, png in todo:
                ray = frame_ray(i, i / fps)
                open(png[:-4] + ".ray", "w").write(ray)
                f.write(f"{png[:-4]}.ray {png[:-4]}.ppm {i}\n")
        p = subprocess.Popen([mray] + mray_flags + ["--sequence", lst], cwd=cwd,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        err, current, finished = [], None, 0

        def finish(k):
            i, png = todo[k]
            subprocess.run(["magick", png[:-4] + ".ppm", "-flip", png], check=True)
            os.remove(png[:-4] + ".ppm")
            if a.keep_ray:
                os.replace(png[:-4] + ".ray", os.path.join(fdir, f"frame_{i:04d}.ray"))
            else:
                os.remove(png[:-4] + ".ray")
            say_once(i, "".join(err))
            progress(k, png)

        try:
            for line in p.stderr:
                if line.startswith("sequence: frame "):
                    if current is not None:
                        finish(current)
                        finished += 1
                    current = int(line.split()[2].rstrip(":"))
                    err = []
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
        os.remove(lst)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    if a.still is not None:
        png = os.path.splitext(out)[0] + f"_t{a.still:g}.png"
        render(round(a.still * fps), a.still, png)
        print(f"wrote {png}")
        return

    os.makedirs(fdir, exist_ok=True)
    if not a.resume:
        for old in os.listdir(fdir):
            if old.startswith("frame_"):
                os.remove(os.path.join(fdir, old))
    t0 = time.time()
    done = [0]                                # frames rendered by this run
    todo = [i for i in range(frames) if not os.path.exists(os.path.join(fdir, f"frame_{i:04d}.png"))]

    def progress(i, part):
        os.replace(part, os.path.join(fdir, f"frame_{i:04d}.png"))  # a frame on disk is always a whole one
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
