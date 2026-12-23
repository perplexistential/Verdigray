# t3.py (mrt-198, step 3): the lens's diffraction on one window reflection of the glass crop, and what the same spread does to a
#  picture with nothing over white (the same numbers 5 stops darker). Kernel: the round aperture's pattern (Airy) summed over the
#  pixel that holds the light and the pixel that gets it (a tent in x and in y), 2D midpoint rule; beyond R px the light stays put.
import sys, math; sys.path.insert(0, '.')
from lib198 import *
from PIL import Image, ImageDraw
w, h, v = pfm('glass.pfm'); X0r, Y0r, X1r, Y1r = 8, 90, 56, 146
def px(x, y):
    x = min(w - 1, max(0, x)); y = min(h - 1, max(0, y)); i = 3 * (y * w + x); return v[i:i+3]
def conv(Ks, scale=1.0):
    out = {}
    for y in range(Y0r, Y1r):
        for x in range(X0r, X1r):
            c = [0.0, 0.0, 0.0]
            for ch in range(3):
                t = 0.0
                for (dx, dy), k in Ks[ch].items(): t += k * px(x + dx, y + dy)[ch]
                c[ch] = t * scale
            out[(x, y)] = c
    return out
plain = {(x, y): list(px(x, y)) for y in range(Y0r, Y1r) for x in range(X0r, X1r)}
PITCH = 36000.0 / 1920; R = 16; cands = [('as rendered', plain)]
for N in (4.0, 8.0, 16.0):
    Ks = []
    for lam in (0.60, 0.55, 0.45):
        s = lam * N / PITCH; K, tot = kernel(s, R); Ks.append(K)
        if lam == 0.55: print('f/%g: lambda N = %.3f px; within %d px %.4f of the light (formula 1 - 2s/(pi^2 R): %.4f); centre tap %.3f, next %.4f, at 2 px %.5f'
            % (N, s, R, tot, 1 - 2 * s / (math.pi ** 2 * R), K[(0, 0)], K[(1, 0)], K[(2, 0)]))
    img = conv(Ks); cands.append(('lens diffraction f/%g on 36 mm film' % N, img))
    # the same spread on a picture with nothing over white: the same numbers 5 stops darker (x 1/32 against exposure +1 = EV -4)
    a = {k: to8(agx(c, -4.0)) for k, c in plain.items()}; b = {k: to8(agx(c, -4.0)) for k, c in img.items()}
    d = [abs(p - q) for k in a for p, q in zip(a[k], b[k])]
    print('   nothing over white (5 stops darker): bytes changed %.1f%%, by more than 2: %.1f%%, largest change %d of 255'
        % (100 * sum(x > 0 for x in d) / len(d), 100 * sum(x > 2 for x in d) / len(d), max(d)))
    # one row across the reflection's left edge
    y = 118; print('   row %d, x 14..30, green on screen: %s' % (y, ' '.join('%3d' % to8(agx(img[(x, y)], 1.0))[1] for x in range(14, 31))))
y = 118; print('as rendered, row %d, x 14..30, green on screen: %s' % (y, ' '.join('%3d' % to8(agx(plain[(x, y)], 1.0))[1] for x in range(14, 31))))
print('as rendered, row %d, x 14..30, green linear:    %s' % (y, ' '.join('%.2f' % plain[(x, y)][1] for x in range(14, 31))))
Z = 6; W = (X1r - X0r) * Z; H = (Y1r - Y0r) * Z
sheet = Image.new('RGB', ((W + 8) * len(cands) * 1, 2 * (H + 20) + 4), (255, 255, 255)); d = ImageDraw.Draw(sheet)
for row, ev in enumerate((1.0, -4.0)):
    for i, (name, img) in enumerate(cands):
        im = Image.new('RGB', (X1r - X0r, Y1r - Y0r))
        for (x, y), c in img.items(): im.putpixel((x - X0r, y - Y0r), to8(agx(c, ev)))
        sheet.paste(im.resize((W, H), Image.NEAREST), (i * (W + 8), row * (H + 22) + 18))
        d.text((i * (W + 8) + 2, row * (H + 22) + 3), name + ('' if row == 0 else ', 5 stops darker'), fill=(0, 0, 0))
sheet.save('t3.sheet.png'); print('t3.sheet.png')
