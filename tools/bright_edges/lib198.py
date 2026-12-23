# lib198.py (mrt-198): the linear crops and the renderer's own way to the screen, in plain python (no numpy on the laptop).
#  agx(): src/tonemap.h's agx() and apply(), line for line; to8(): mray.cc's (int)(255 c).
import math
from array import array
def pfm(p):
    f = open(p, 'rb'); assert f.readline().strip() == b'PF'; w, h = map(int, f.readline().split()); f.readline()
    v = array('f', f.read()); assert len(v) == 3 * w * h; return w, h, v      # top row first (crop.py)
MIN_EV, MAX_EV, INSET, SLOPE, TOE, SHO = -12.47393, 4.026069, 0.20, 3.0, 2.0, 1.5
def hyp(t, p): return t / (1.0 + t ** p) ** (1.0 / p)
X0 = -MIN_EV / (MAX_EV - MIN_EV); Y0 = 0.18 ** (1 / 2.2)
def curve(x):
    if x >= X0:
        k = SLOPE / (1 - Y0); return Y0 + (1 - Y0) * hyp(k * (x - X0), SHO) / hyp(k * (1 - X0), SHO)
    k = SLOPE / Y0; return Y0 - Y0 * hyp(k * (X0 - x), TOE) / hyp(k * X0, TOE)
def oetf(c):
    c = min(1.0, max(0.0, c)); return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
def agx(rgb, ev):
    s = 2.0 ** ev; c = [max(x * s, 0.0) for x in rgb]
    Y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; c = [x * (1 - INSET) + Y * INSET for x in c]
    y = []
    for x in c:
        t = (math.log2(max(x, 1e-10) / 0.18) - MIN_EV) / (MAX_EV - MIN_EV); y.append(curve(min(1.0, max(0.0, t))) ** 2.2)
    Y = 0.2126 * y[0] + 0.7152 * y[1] + 0.0722 * y[2]
    return [oetf(min(1.0, max(0.0, (v - Y * INSET) / (1 - INSET)))) for v in y]
def to8(c): return tuple(int(255 * x) for x in c)

# The round aperture's diffraction pattern and its pixel kernel (t3.py, t4.py).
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
def airy(r, s):     # per pixel area at r pixels; s = lambda N in pixels. (pi / 4 s^2) (2 J1(q) / q)^2, q = pi r / s; its sum is 1
    q = math.pi * r / s
    return math.pi / (4 * s * s) * (1.0 if q < 1e-6 else (2 * j1(q) / q) ** 2)
def kernel(s, R):   # airy summed over the pixel that holds the light and the pixel that gets it (a tent in x and in y); to R pixels
    n = int(min(96, max(24, math.ceil(6 / s)))); K = {}; pts = [(-1 + (i + 0.5) / n) for i in range(2 * n)]; wt = [(1 - abs(p)) / n for p in pts]
    for dy in range(0, R + 1):
        for dx in range(dy, R + 1):
            if dx * dx + dy * dy > 9:      # far: a coarser rule holds
                m = 8; pp = [(-1 + (i + 0.5) / m) for i in range(2 * m)]; ww = [(1 - abs(p)) / m for p in pp]
            else: pp, ww = pts, wt
            t = 0.0
            for a, wa in zip(pp, ww):
                for b, wb in zip(pp, ww): t += wa * wb * airy(math.hypot(dx + a, dy + b), s)
            for sx in (-1, 1):
                for sy in (-1, 1): K[(sx * dx, sy * dy)] = t; K[(sy * dy, sx * dx)] = t
    tot = sum(K.values()); K[(0, 0)] += 1.0 - tot; return K, tot      # what falls beyond R stays in its pixel: no light lost
