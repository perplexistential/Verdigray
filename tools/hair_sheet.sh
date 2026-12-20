#!/bin/sh
# Render the three hair scenes (scenes/make_hair.py) into one labelled, timed sheet,
# docs/notes/hair.png: a fur ball | blonde, brown and black swatches | a shag rug.
# Needs magick and the studio HDRI (make fetch-hdri).
#   tools/hair_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
python3 scenes/make_hair.py >/dev/null
tmp=$(mktemp -d)
panel() {	# scene, title
	t0=$(date +%s.%N)
	./render.sh "scenes/$1.ray" "$tmp/$1.png" $threads >/dev/null 2>"$tmp/$1.log"
	secs=$(printf '%.0f' "$(echo "$(date +%s.%N) - $t0" | bc)")
	strands=$(grep -o 'hair: [0-9]* strands' "$tmp/$1.log" | awk '{s += $2} END {print s}')
	echo "$2: $strands strands, $secs s"
	args="$args -label \"$2\n$strands strands, render $secs s\" $tmp/$1.png"
}
threads=$1
args=""
panel hair_furball "(1) a fur ball: short curly clumped fur"
panel hair_swatches "(2) blonde, brown, black: melanin only"
panel hair_rug "(3) a shag rug (hair_color)"
eval magick montage $args -tile 3x1 -geometry +6+6 -pointsize 18 -background white docs/notes/hair.png
echo "wrote docs/notes/hair.png ($(nproc) threads, ${1:-all}; 480 x 480 each, 64 samples a pixel, denoised; studio HDRI)"
rm -rf "$tmp"
