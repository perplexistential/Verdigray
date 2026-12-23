#!/usr/bin/env python3
"""Writes models/wine/{glass,wine,wine_two_thirds,bottle,cork}.obj for scenes/still_life.ray (units: 1 = 10 cm, y up, standing on y = 0).
--fine: the same outlines, 4x the points along the profile and 4x the sides (192), into models/wine_fine (the scenes use wine_fine).
  Along the profile the fine curve is a cubic B-spline whose control points are the coarse mesh's own points (4 a span): continuous
  curvature, and no inflection the coarse outline does not have (B-splines are variation diminishing: Farin, Curves and Surfaces for
  CAGD, the convex hull and variation diminishing properties). It lies within about 0.002 (0.2 mm) of the coarse outline. Not the Catmull-Rom
  at 16 a span: with spans of very different lengths that curve wobbles between its points (the bottle's shoulder turned back at
  y 2.18-2.22), which the coarse chords averaged away and which showed as a streak of green on the bottle (mrt-193)."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lathe import revolve

def spline(pts, per=8):                      # Catmull-Rom through pts (ends doubled), `per` points per span
    P = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(P)-2):
        p0, p1, p2, p3 = P[i-1], P[i], P[i+1], P[i+2]
        for s in range(per):
            t = s/per
            out.append(tuple(0.5*((2*p1[j]) + (-p0[j]+p2[j])*t + (2*p0[j]-5*p1[j]+4*p2[j]-p3[j])*t*t + (-p0[j]+3*p1[j]-3*p2[j]+p3[j])*t**3) for j in range(2)))
    out.append(pts[-1])
    return out

def bspline(ctrl, per):                    # uniform cubic B-spline on control points ctrl (ends tripled: it starts and ends on them)
    P = [ctrl[0]]*2 + list(ctrl) + [ctrl[-1]]*2
    out = []
    for i in range(len(P)-3):
        p0, p1, p2, p3 = P[i:i+4]
        for s in range(per):
            t = s/per
            b = ((1-t)**3/6, (3*t**3-6*t*t+4)/6, (-3*t**3+3*t*t+3*t+1)/6, t**3/6)
            out.append(tuple(b[0]*p0[j]+b[1]*p1[j]+b[2]*p2[j]+b[3]*p3[j] for j in range(2)))
    out[0] = tuple(ctrl[0])                  # exactly, not by the sum's rounding: a doubled point (a hard edge, lathe.py) must match
    out.append(ctrl[-1])
    return out

FINE = "--fine" in sys.argv[1:]
SIDES = 192 if FINE else 48                 # sides of the lathe
def curve(pts):                              # the outline through pts: coarse, Catmull-Rom at 4 a span; fine, its B-spline at 4 a segment
    c = spline(pts, 4)
    return bspline(c, 4) if FINE else c
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "wine_fine" if FINE else "wine")
os.makedirs(out, exist_ok=True)
T = 0.025                                    # glass wall

# wine glass: a solid foot + stem + hollow bowl, one closed profile (solid on the left)
outer = curve([(0.40, 0.05), (0.36, 0.09), (0.12, 0.13), (0.05, 0.22), (0.045, 0.6), (0.06, 0.82),
                (0.17, 0.95), (0.33, 1.15), (0.43, 1.45), (0.46, 1.75), (0.41, 2.05), (0.37, 2.2)])
inner = curve([(0.37, 2.2), (0.345, 2.05), (0.39, 1.75), (0.405, 1.45), (0.31, 1.17), (0.16, 1.0), (0.055, 0.9), (0.0, 0.88)])
glass = [(0, 0.0), (0.38, 0.0), (0.40, 0.0), (0.40, 0.0)]          # flat underside to the foot's edge
glass = [(0, 0.03), (0.30, 0.025), (0.40, 0.03)] + [(0.40, 0.03)] + outer + [outer[-1]] + inner
revolve(glass, os.path.join(out, "glass.obj"), SIDES)

# wine: fills the bowl to y = level, a hair inside the glass. wine.obj: 1.32 (a third of the bowl, the still
# lifes); wine_two_thirds.obj: 1.76 (two thirds,
# scenes/caustics_wine.ray: a bigger lens of wine for the caustic)
def wine_profile(level):
    g = 0.012
    wine = [(0.0, 0.9+g)] + [(r-g if r > 0.1 else r, y+g) for (r, y) in reversed(inner[1:])]
    wine = [p for p in wine if p[1] < level]
    wr = [p for p in wine]
    # surface radius where the glass bowl is at y = level (interpolate on the inner curve)
    rs = None
    for (r1, y1), (r2, y2) in zip(inner[:-1], inner[1:]):
        lo, hi = min(y1, y2), max(y1, y2)
        if lo <= level <= hi and y1 != y2: rs = r1 + (r2-r1)*(level-y1)/(y2-y1)
    rs -= g
    wr = sorted(wr, key=lambda p: p[1])            # rising from the bowl bottom
    wr = [(0.0, wr[0][1])] + [p for p in wr if p[0] > 0] + [(rs, level), (rs, level), (0.0, level)]
    # walk it so the liquid is on the left: out along the bottom is wrong way round; fix by building explicitly
    return [(0.0, 0.9+g)] + wr[1:-3] + [(rs, level), (rs, level), (0.0, level)]
revolve(wine_profile(1.32), os.path.join(out, "wine.obj"), SIDES)
revolve(wine_profile(1.76), os.path.join(out, "wine_two_thirds.obj"), SIDES)

# bottle: a solid of dark green glass, 3.1 tall, base r 0.40
bottle = [(0, 0.0), (0.34, 0.0), (0.38, 0.0)] + [(0.38, 0.0)] + \
    curve([(0.40, 0.04), (0.405, 0.4), (0.405, 1.5), (0.38, 1.9), (0.27, 2.2), (0.15, 2.45), (0.115, 2.7), (0.12, 2.95), (0.15, 3.0)]) + \
    [(0.15, 3.0), (0.15, 3.12), (0.0, 3.12)]
revolve(bottle, os.path.join(out, "bottle.obj"), SIDES)

# cork: 0.18 radius, 0.4 tall, slightly bevelled
cork = [(0, 0), (0.17, 0), (0.17, 0), (0.18, 0.02), (0.18, 0.38), (0.18, 0.38), (0.17, 0.4), (0.0, 0.4)]
revolve(cork, os.path.join(out, "cork.obj"), 32)
print("wrote", os.path.normpath(out))
