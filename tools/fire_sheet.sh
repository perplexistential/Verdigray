#!/bin/sh
# Render the two fire scenes (scenes/make_fire.py) into one labelled, timed sheet,
# docs/notes/fire.png: a campfire at dusk | a candle on a dark table. Needs magick.
#   tools/fire_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
python3 scenes/make_fire.py >/dev/null
tmp=$(mktemp -d)
panel() {	# scene, title[, mray flags]
	t0=$(date +%s.%N)
	MRAY_FLAGS="$3" ./render.sh "scenes/$1.ray" "$tmp/$1.png" $threads >/dev/null 2>"$tmp/$1.log"
	secs=$(printf '%.0f' "$(echo "$(date +%s.%N) - $t0" | bc)")
	echo "$2: $secs s"
	args="$args -label \"$2\nrender $secs s\" $tmp/$1.png"
}
threads=$1
args=""
panel fire_campfire "(1) a campfire at dusk: flames, smoke, firelight"
panel fire_candle "(2) a candle in a dark room" "--sampling fixed"
eval magick montage $args -tile 2x1 -geometry +6+6 -pointsize 18 -background white docs/notes/fire.png
echo "wrote docs/notes/fire.png ($(nproc) threads, ${1:-all}; 480 x 480 each, denoised; campfire at quality fine, candle 256 samples a pixel)"
rm -rf "$tmp"
