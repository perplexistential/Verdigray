# t2.py (mrt-198, step 3): one window reflection in the glass crop (x 8..56, y 90..146), from the same linear numbers:
#  the cause (as rendered against 5 stops darker) and the candidates, each to the screen by the scene's own AgX at exposure +1.
#  Candidates work on the finished pixels (the mean of each pixel's samples), so each is "the box, then X".
import sys, math; sys.path.insert(0, '.')
from lib198 import *
from PIL import Image, ImageDraw
w, h, v = pfm('glass.pfm'); X0r, Y0r, X1r, Y1r = 8, 90, 56, 146; PAD = 16
def px(x, y):
    x = min(w - 1, max(0, x)); y = min(h - 1, max(0, y)); i = 3 * (y * w + x); return v[i:i+3]
def j1(x):          # Bessel J1, Abramowitz and Stegun 9.4.4 / 9.4.6 (as Numerical Recipes bessj1)
    ax = abs(x)
    if ax < 8.0:
        y = x * x
        a = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * (-30.16036606))))))
        b = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y))))
        return a / b
    z = 8.0 / ax; y = z * z; xx = ax - 2.356194491
    a = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * (-0.240337019e-6))))
    b = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)))
    r = math.sqrt(0.636619772 / ax) * (math.cos(xx) * a - z * math.sin(xx) * b)
    return r if x > 0 else -r
def airy(r, s):     # the round aperture's pattern per pixel area; s = lambda N in pixels (Goodman, Fourier Optics, eq. 4-31)
    q = math.pi * r / s
    return math.pi / (4 * s * s) * (1.0 if q < 1e-6 else (2 * j1(q) / q) ** 2)
def kernel(f, R, n=6):   # f(r) per pixel area, summed over the pixel pair's tent (pixel of the light x pixel that gets it)
    K = {}
    t = [((i + 0.5) / n - 0.5) for i in range(n)]
    for dy in range(0, R + 1):
        for dx in range(dy, R + 1):
            s = 0.0
            for a in t:
                for b in t:
                    for c in t:
                        for d in t:
                            s += f(math.hypot(dx + a - c, dy + b - d))
            s /= n ** 4
            for sx in (-1, 1):
                for sy in (-1, 1):
                    K[(sx * dx, sy * dy)] = s; K[(sy * dy, sx * dx)] = s
    tot = sum(K.values()); K[(0, 0)] += 1.0 - tot      # what falls beyond R stays where it was: no light lost
    return K, tot
def gauss(sig):
    return lambda r: math.exp(-r * r / (2 * sig * sig)) / (2 * math.pi * sig * sig)
def conv(Ks):       # Ks: one kernel per channel
    out = {}
    for y in range(Y0r, Y1r):
        for x in range(X0r, X1r):
            c = [0.0, 0.0, 0.0]
            for ch in range(3):
                s = 0.0
                for (dx, dy), k in Ks[ch].items():
                    if k: s += k * px(x + dx, y + dy)[ch]
                c[ch] = s
            out[(x, y)] = c
    return out
plain = {(x, y): list(px(x, y)) for y in range(Y0r, Y1r) for x in range(X0r, X1r)}
def show(img, ev): return {k: to8(agx(c, ev)) for k, c in img.items()}
def steps(s8):      # of the pixels that touch a full-white pixel or are one: how many are neither white nor near what is beyond
    white = {k for k, c in s8.items() if min(c) >= 250}
    mid = [k for k, c in s8.items() if k not in white and any((k[0] + a, k[1] + b) in white for a in (-1, 0, 1) for b in (-1, 0, 1))]
    return len(white), len(mid)
cands = [('as rendered (box)', plain, 1.0), ('same numbers, 5 stops darker', plain, -4.0)]
# what the edge pixels hold
full = [k for k, c in plain.items() if c[1] > 20]; part = [k for k, c in plain.items() if 0.6 < c[1] <= 20 and any(plain.get((k[0]+a, k[1]+b), [0,0,0])[1] > 20 for a in (-1,0,1) for b in (-1,0,1))]
med = sorted(plain[k][1] for k in full)[len(full) // 2]
print('reflection: %d full pixels, median green %.1f; %d part-covered pixels beside them' % (len(full), med, len(part)))
s8 = show(plain, 1.0); n255 = sum(min(s8[k]) >= 250 for k in part)
print('  of the part-covered, shown full white at exposure +1: %d of %d' % (n255, len(part)))
cov = sorted(plain[k][1] / med for k in part); print('  their cover (green / median): least %.3f, quartiles %.3f %.3f %.3f' % (cov[0], cov[len(cov)//4], cov[len(cov)//2], cov[3*len(cov)//4]))
notw = [plain[k][1] / med for k in part if min(s8[k]) < 250]; print('  largest cover not shown white: %.3f' % (max(notw) if notw else -1))
R = 12
for name, fn in (('gaussian filter sigma 0.5 px (pbrt-v4 default)', None),):
    K, tot = kernel(gauss(0.5), 3); cands.append((name, conv([K, K, K]), 1.0))
PITCH = 36000.0 / 1920        # micrometres: a 36 mm wide film behind 1920 pixels
for N in (2.8, 8.0, 16.0):
    Ks = []
    for lam in (0.60, 0.55, 0.45):
        s = lam * N / PITCH; K, tot = kernel(lambda r, s=s: airy(r, s), R); Ks.append(K)
        if lam == 0.55: print('f/%g: lambda N = %.3f px; inside %d px: %.4f of the light' % (N, s, R, tot))
    cands.append(('aperture diffraction f/%g, 36 mm film' % N, conv(Ks), 1.0))
Z = 6; W = (X1r - X0r) * Z; H = (Y1r - Y0r) * Z
sheet = Image.new('RGB', ((W + 8) * len(cands), H + 30), (255, 255, 255)); d = ImageDraw.Draw(sheet)
for i, (name, img, ev) in enumerate(cands):
    s8 = show(img, ev); im = Image.new('RGB', (X1r - X0r, Y1r - Y0r))
    for (x, y), c in s8.items(): im.putpixel((x - X0r, y - Y0r), c)
    sheet.paste(im.resize((W, H), Image.NEAREST), (i * (W + 8), 30))
    d.text((i * (W + 8) + 2, 2), name[:46], fill=(0, 0, 0)); d.text((i * (W + 8) + 2, 14), name[46:], fill=(0, 0, 0))
    nw, nm = steps(s8); grey = [k for k in part if 40 <= s8[k][1] < 250]
    print('%-48s white %4d; part-covered pixels shown between grey and white: %d of %d' % (name, nw, len(grey), len(part)))
sheet.save('t2.sheet.png'); print('t2.sheet.png')
