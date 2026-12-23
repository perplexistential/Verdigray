# t4.py CROP N [R]: (mrt-198, sample) the whole crop (glass or bottle) of the wine's linear picture, before and after the lens's
#  diffraction at f/N on 36 mm film behind 1920 pixels, both to the screen by the scene's AgX at exposure +1, 3 times the size.
#  Kernel as t3.py; the glow is drawn out to R pixels only (default 16), what falls beyond stays in its pixel. Plain python: minutes.
import sys, math; sys.path.insert(0, '.')
from lib198 import *
from PIL import Image, ImageDraw
name, N = sys.argv[1], float(sys.argv[2]); R = int(sys.argv[3]) if len(sys.argv) > 3 else 16
w, h, v = pfm(name + '.pfm'); PITCH = 36000.0 / 1920
out = []
for ch, lam in enumerate((0.60, 0.55, 0.45)):
    K, tot = kernel(lam * N / PITCH, R)
    P = []
    for y in range(-R, h + R):
        yy = min(h - 1, max(0, y)); row = list(v[3 * yy * w + ch:3 * (yy + 1) * w:3]); P.append([row[0]] * R + row + [row[-1]] * R)
    acc = [[0.0] * w for _ in range(h)]
    for (dx, dy), k in K.items():
        if k == 0.0: continue
        for y in range(h):
            s = P[y + R + dy][R + dx:R + dx + w]; a = acc[y]; acc[y] = [p + k * q for p, q in zip(a, s)]
    out.append(acc); print(name, N, 'channel', ch, 'done', flush=True)
Z = 3; sheet = Image.new('RGB', (2 * w * Z + 12, h * Z + 20), (255, 255, 255)); d = ImageDraw.Draw(sheet)
a = Image.new('RGB', (w, h)); b = Image.new('RGB', (w, h))
for y in range(h):
    for x in range(w):
        i = 3 * (y * w + x); a.putpixel((x, y), to8(agx(v[i:i+3], 1.0))); b.putpixel((x, y), to8(agx([out[0][y][x], out[1][y][x], out[2][y][x]], 1.0)))
sheet.paste(a.resize((w * Z, h * Z), Image.NEAREST), (0, 20)); sheet.paste(b.resize((w * Z, h * Z), Image.NEAREST), (w * Z + 12, 20))
d.text((2, 4), 'before: as rendered (r.1a, 543cd94)', fill=(0, 0, 0)); d.text((w * Z + 14, 4), 'after: lens diffraction f/%g, 36 mm film (glow to %d px)' % (N, R), fill=(0, 0, 0))
f = 'sample.%s.f%g.x3.png' % (name, N); sheet.save(f); print(f)
