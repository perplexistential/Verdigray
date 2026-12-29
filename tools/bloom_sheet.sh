#!/bin/sh
# Render Dave's eye (scenes/daves_eye.ray) three times into one labelled, timed row, docs/notes/bloom.png:
# no halo | bloom | bloom + glare. The halo round the mirrored lamp in daves_eye.ray is the polished
# floor's Phong lobe (seen in the bottom mirror), so the floor's highlight and the mirrors' are switched
# off here: any halo left is bloom's. Needs magick.
#   tools/bloom_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
tmp=$(mktemp -d)
python3 -I - scenes/daves_eye.ray "$tmp/no_lobe.ray" <<'PY'
import re, sys
t = open(sys.argv[1]).read()
t, mirrors = re.subn(r'(phong 200\s*\n\s*specular )1\b', r'\g<1>0', t)
t, floor = re.subn(r'(phong 300\s*\n\s*specular )\.8\b', r'\g<1>0', t)
if (mirrors, floor) != (2, 1):
    sys.exit(f"bloom_sheet: expected 2 mirrors and 1 floor, found {mirrors} and {floor}")
open(sys.argv[2], "w").write(t)
PY
BLOOM="--bloom 0.4"
panel() {	# file, title, mray flags
	t0=$(date +%s.%N)
	MRAY_FLAGS="$3" ./render.sh "$tmp/no_lobe.ray" "$tmp/$1.png" $threads >/dev/null 2>"$tmp/$1.log"
	secs=$(printf '%.1f' "$(echo "$(date +%s.%N) - $t0" | bc)")
	note="render $secs s"
	echo "$2: $note"
	args="$args -label \"$2\n$note\" $tmp/$1.png"
}
threads=$1
args=""
panel 1_plain "no bloom (floor and mirror Phong off)" ""
panel 2_bloom "bloom 0.4" "$BLOOM"
panel 3_glare "+ glare 0.35" "$BLOOM --glare 0.35"
eval magick montage $args -tile 3x1 -geometry +6+6 -pointsize 15 -background white docs/notes/bloom.png
echo "wrote docs/notes/bloom.png ($(nproc) threads, ${1:-all})"
rm -rf "$tmp"
