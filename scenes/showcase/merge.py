#!/usr/bin/env python3
"""Averages passes of one scene rendered with different --seed values, then applies the scene's tone curve.
    mray --sampling fixed --seed 1 --linear-out a.pfm < cornell.ray > a.ppm      # one pass
    python3 merge.py agx|srgb EXPOSURE out.ppm a.pfm b.pfm ...                    # then flip as usual
The passes are averaged in linear light (--linear-out), which is the same as more samples per pixel;
agx is Verdigray's `tonemap agx` (src/tonemap.h), so one pass comes out as mray wrote it; srgb is the plain
display encoding (scale, clip, sRGB), which Verdigray has no word for and which is how Cornell's own picture reads."""
import array, math, sys

MIN_EV, MAX_EV, INSET, SLOPE, TOE, SHOULDER = -12.47393, 4.026069, 0.20, 3.0, 2.0, 1.5
X0, Y0 = -MIN_EV / (MAX_EV - MIN_EV), 0.18 ** (1 / 2.2)


def hyperbola(t, p):
    return t / (1 + t ** p) ** (1 / p)


def curve(x):
    if x >= X0:
        k = SLOPE / (1 - Y0)
        return Y0 + (1 - Y0) * hyperbola(k * (x - X0), SHOULDER) / hyperbola(k * (1 - X0), SHOULDER)
    k = SLOPE / Y0
    return Y0 - Y0 * hyperbola(k * (X0 - x), TOE) / hyperbola(k * X0, TOE)


def luma(c):
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def encode(c):
    c = min(1.0, max(0.0, c))
    return 12.92 * c if c <= .0031308 else 1.055 * c ** (1 / 2.4) - .055


def agx(rgb):
    c = [max(v, 0.0) for v in rgb]
    g = luma(c)
    c = [v * (1 - INSET) + g * INSET for v in c]
    y = [curve(min(1.0, max(0.0, (math.log2(max(v, 1e-10) / .18) - MIN_EV) / (MAX_EV - MIN_EV)))) ** 2.2 for v in c]
    g = luma(y)
    return [encode((v - g * INSET) / (1 - INSET)) for v in y]


def read_pfm(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"PF", path
        w, h = map(int, f.readline().split())
        assert float(f.readline()) < 0, "little-endian expected"
        data = array.array("f", f.read(w * h * 12))
    assert len(data) == w * h * 3, path + " is cut short"
    return w, h, data


if __name__ == "__main__":
    tone = {"agx": agx, "srgb": lambda rgb: [encode(v) for v in rgb]}[sys.argv[1]]
    gain = 2 ** float(sys.argv[2])
    images = [read_pfm(p) for p in sys.argv[4:]]
    w, h = images[0][:2]
    assert all(i[:2] == (w, h) for i in images)
    total = list(images[0][2])
    for _, _, data in images[1:]:
        total = [a + b for a, b in zip(total, data)]
    k = gain / len(images)
    out = bytearray()
    for i in range(0, w * h * 3, 3):
        out += bytes(int(v * 255 + .5) for v in tone((total[i] * k, total[i + 1] * k, total[i + 2] * k)))
    with open(sys.argv[3], "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h) + out)
    print("%s: %d passes, %dx%d" % (sys.argv[3], len(images), w, h))
