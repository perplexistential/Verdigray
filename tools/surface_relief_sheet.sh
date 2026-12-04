#!/bin/sh
# Render the six surface-relief scenes (scenes/make_surface_relief.py) into one labelled, timed 3 x 2 sheet,
# docs/notes/surface-relief.png: a brick panel flat | normal-mapped | displaced; copper plain | hammered (procedural
# bump); bark on a mesh. Needs magick, the studio HDRI (make fetch-hdri) and the textures (make fetch-textures).
#   tools/surface_relief_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
python3 scenes/make_surface_relief.py >/dev/null
tmp=$(mktemp -d)
panel() {	# scene, title
	t0=$(date +%s.%N)
	./render.sh "scenes/$1.ray" "$tmp/$1.png" $threads >/dev/null 2>"$tmp/$1.log"
	secs=$(printf '%.0f' "$(echo "$(date +%s.%N) - $t0" | bc)")
	load=$(sed -n 's/^mesh .*displaced.* loaded in \([0-9.e-]*\) s$/\1/p' "$tmp/$1.log")
	if [ -n "$load" ]; then note="render $secs s, of which displacement load $(printf '%.1f' "$load") s"; else note="render $secs s"; fi
	echo "$2: $note"
	args="$args -label \"$2\n$note\" $tmp/$1.png"
}
threads=$1
args=""
panel relief_brick_flat "(1a) brick panel: colour map only"
panel relief_brick_normal "(1b) brick: + normal map"
panel relief_brick_displace "(1c) brick: displaced at load (0.1 m, subdivide 8) + normal map"
panel relief_copper_plain "(2a) copper, no bump"
panel relief_copper_hammered "(2b) hammered copper: procedural noise bump"
panel relief_bark "(3) bark on a mesh: colour, normal map, displacement"
eval magick montage $args -tile 3x2 -geometry +6+6 -pointsize 18 -background white docs/notes/surface-relief.png
echo "wrote docs/notes/surface-relief.png ($(nproc) threads, ${1:-all}; 560 x 560 each, denoised; raking light from the left)"
rm -rf "$tmp"
