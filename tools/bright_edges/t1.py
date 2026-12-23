# t1.py (mrt-198, step 3): the cause, from the linear crop alone. Where is the window's reflection, what do its edge pixels hold,
#  and what does the screen make of them at the scene's exposure (+1) and 5 stops darker.
import sys; sys.path.insert(0, '.')
from lib198 import *
w, h, v = pfm('glass.pfm')
def px(x, y): i = 3 * (y * w + x); return v[i:i+3]
def lum(c): return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
L = [lum(px(x, y)) for y in range(h) for x in range(w)]
print('glass crop %dx%d; lum max %.1f; pixels over 20: %d, 10..20: %d, 3..10: %d, 1.5..3: %d' % (w, h, max(L), sum(l > 20 for l in L),
    sum(10 < l <= 20 for l in L), sum(3 < l <= 10 for l in L), sum(1.5 < l <= 3 for l in L)))
# a coarse map: which 8x8 blocks hold a pixel over 10
for by in range(0, h, 10):
    print('%3d ' % by + ''.join('#' if any(L[y * w + x] > 10 for y in range(by, min(h, by + 10)) for x in range(bx, min(w, bx + 4))) else '.' for bx in range(0, w, 4)))
