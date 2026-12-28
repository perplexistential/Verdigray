#!/usr/bin/env python3
"""Writes the studio and sky lighting scenes (HDR environment maps, src/env.h) from metals.ray and caustics_wine.ray:

  metals_path.ray       metals.ray path traced with its own soft box light (the "before" panel)
  metals_studio.ray     the soft box light taken out; lit by a photo studio HDRI (Poly Haven studio_small_09)
  metals_sky.ray        the same, lit by an outdoor sky with the sun (Poly Haven kloofendal_48d_partly_cloudy_puresky)
  caustics_studio.ray   caustics_wine.ray (lamps and photon map kept) with the studio map around it

All four path trace with the same settings (AgX), so only the light differs. The HDRIs are not in the
repo: `make fetch-hdri` downloads them into models/hdri/. The scenes name them relative to scenes/, where
render.sh runs. Run from anywhere:  python3 scenes/make_hdr_env.py
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIO = "../models/hdri/studio_small_09_2k.hdr"
SKY = "../models/hdri/kloofendal_48d_partly_cloudy_puresky_2k.hdr"
# The studio's big soft box is 35 degrees round from the map's +x (toward +z) and its sun is there too; turned by
# -100 degrees both come from 135: front left of the camera (which looks along -z), as a key light would.
ROTATE = -100


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


def drop_lights(text):
    """Remove every begin_light ... end_light block and the comment lines just above it."""
    return re.sub(r"(\n[ \t]*#[^\n]*)*\n[ \t]*begin_light\b.*?\bend_light[^\n]*", "", text, flags=re.S)


def frame_settings(text, lines):
    """Put the render settings just after begin_frame (in place of the scene's own integrator)."""
    text = re.sub(r"(?m)^[ \t]*integrator\s.*\n", "", text)
    block = "".join(f"  {l}\n" for l in lines)
    return text.replace("begin_frame\n", "begin_frame\n\n" + block, 1)


def header(text, comment):
    """Replace the leading comment block with ours."""
    body = re.sub(r"\A(#[^\n]*\n)+", "", text)
    return "".join(f"# {l}\n" if l else "#\n" for l in comment) + body


def env_lines(path, intensity=1.0):
    return [f"environment {path}", f"environment_rotate {ROTATE}", f"environment_intensity {intensity:g}"]


PATH = ["integrator path", "tonemap agx"]
GEN = "Written by scenes/make_hdr_env.py from {src}; edit that, not this."


def write(name, text):
    with open(os.path.join(HERE, name), "w") as f:
        f.write(text)
    print("wrote", os.path.join(HERE, name))


metals = read("metals.ray")
assert "begin_light" in metals

# the box light's watts: metals.ray (Whitted) states none
lit = metals.replace("    end_light", "      power 820.189\n    end_light")
assert lit.count("power 820.189") == 1

write("metals_path.ray", header(frame_settings(lit, PATH + ["exposure 0"]), [
    "scenes/metals_path.ray: metals.ray path traced with its own soft box light: the \"before\" of",
    "docs/notes/hdr-env.png (metals_studio.ray and metals_sky.ray are the after).",
    GEN.format(src="metals.ray"),
    "Render: ./render.sh scenes/metals_path.ray out.png",
]))

for name, path, what, ev in (
        ("metals_studio.ray", STUDIO, "a photo studio (Poly Haven studio_small_09, CC0): two soft boxes and two bare lamps", 0.5),
        ("metals_sky.ray", SKY, "an outdoor sky with the sun (Poly Haven kloofendal_48d_partly_cloudy_puresky, CC0)", -1.0)):
    write(name, header(frame_settings(drop_lights(metals), PATH + [f"exposure {ev:g}"] + env_lines(path)), [
        f"scenes/{name}: metals.ray lit only by an HDR environment map (src/env.h): {what}.",
        "The soft box light is taken out; the map is the light, importance-sampled, and the background.",
        GEN.format(src="metals.ray"),
        "Needs the map: make fetch-hdri.  Render: ./render.sh scenes/" + name + " out.png",
    ]))

caustics = read("caustics_wine.ray")
caustics = re.sub(r"\n  exposure [^\n]*", "\n  exposure -1.0\n" + "".join(f"  {l}\n" for l in env_lines(STUDIO, 0.35)).rstrip("\n"), caustics, count=1)
write("caustics_studio.ray", header(caustics, [
    "scenes/caustics_studio.ray: caustics_wine.ray (its two lamps and caustic photon map kept) inside the photo",
    "studio HDRI, so the glass and the wine reflect and refract the soft boxes. The map lights by path tracing",
    "and lamp paths: its caustics are not in the photon map (src/env.h).",
    GEN.format(src="caustics_wine.ray"),
    "Needs the map: make fetch-hdri.  Render: ./render.sh scenes/caustics_studio.ray out.png",
]))
