# crop.py IN.pfm OUT.pfm X Y W H: (mrt-198) a crop of a linear picture, X Y from the top left of the picture right side up
#  (the renderer's .pfm rows are bottom to top). The crop is written top row first, scale -1 (little endian).
import sys
from array import array
p, o = sys.argv[1], sys.argv[2]; x0, y0, cw, ch = map(int, sys.argv[3:7])
f = open(p, 'rb'); assert f.readline().strip() == b'PF'; w, h = map(int, f.readline().split()); f.readline(); base = f.tell()
out = open(o, 'wb'); out.write(b'PF\n%d %d\n-1.0\n' % (cw, ch))
for y in range(y0, y0 + ch):
    f.seek(base + 12 * ((h - 1 - y) * w + x0)); out.write(f.read(12 * cw))
out.close()
