#!/bin/sh
# Render the three thin-film scenes (scenes/make_iridescence.py) into one labelled, timed sheet,
# docs/notes/iridescence.png: soap bubbles | an oil slick, tempered steel, anodised titanium |
# an iridescent clearcoat. Needs magick and the studio and sky HDRIs (make fetch-hdri).
#   tools/iridescence_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
python3 scenes/make_iridescence.py >/dev/null
tmp=$(mktemp -d)
panel() {	# scene, title, subtitle
	t0=$(date +%s.%N)
	./render.sh "scenes/$1.ray" "$tmp/$1.png" $threads >/dev/null 2>"$tmp/$1.log"
	secs=$(printf '%.0f' "$(echo "$(date +%s.%N) - $t0" | bc)")
	echo "$2: $secs s"
	args="$args -label \"$2\n$3\nrender $secs s\" $tmp/$1.png"
}
threads=$1
args=""
panel iridescence_bubbles "(1) soap bubbles against the sky" "thin_walled on, thin_film 350-600 1.33, swirled"
panel iridescence_oil "(2) oil slick, tempered steel, anodised Ti" "thin_film 450 1.47 on water; 40 2.6 on iron; 55 2.5 on Ti"
panel iridescence_coat "(3) iridescent clearcoat" "chameleon paint (330 2.4), beetle shell (270 2.4)"
eval magick montage $args -tile 3x1 -geometry +6+6 -pointsize 16 -background white docs/notes/iridescence.png
echo "wrote docs/notes/iridescence.png ($(nproc) threads, ${1:-all}; 480 x 480 each, up to 64 samples a pixel, denoised; studio HDRI, sky HDRI for the bubbles)"
rm -rf "$tmp"
