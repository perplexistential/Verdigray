#!/bin/sh
# Render the three dispersion scenes (scenes/make_dispersion.py) into one labelled, timed row, docs/notes/dispersion.png:
# a flint prism's rainbow fan on the table (caustic photon map) | a brilliant-cut gem's fire under the studio HDRI |
# the caustics wine glass with dispersion on. Needs magick and the studio HDRI (make fetch-hdri).
#   tools/dispersion_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
python3 scenes/make_dispersion.py >/dev/null
tmp=$(mktemp -d)
panel() {	# scene, title
	t0=$(date +%s.%N)
	./render.sh "scenes/$1.ray" "$tmp/$1.png" $threads >/dev/null 2>"$tmp/$1.log"
	secs=$(printf '%.0f' "$(echo "$(date +%s.%N) - $t0" | bc)")
	photons=$(sed -n 's/^caustics: .* in \([0-9.]*\) ms$/\1/p' "$tmp/$1.log")
	if [ -n "$photons" ]; then note="render $secs s, of which photon map $(printf '%.1f' "$(echo "$photons / 1000" | bc -l)") s"; else note="render $secs s"; fi
	echo "$2: $note"
	args="$args -label \"$2\n$note\" $tmp/$1.png"
}
threads=$1
args=""
panel dispersion_prism "(1) flint prism (n 1.785, Abbe 25.7): rainbow fan from the caustic photon map"
panel dispersion_gem "(2) brilliant-cut gem (n 2.42, Abbe 20), studio HDRI: fire"
panel caustics_wine_dispersion "(3) caustics wine glass, dispersion on (glass Abbe 45, wine 55)"
eval magick montage $args -tile 3x1 -geometry +6+6 -pointsize 18 -background white docs/notes/dispersion.png
echo "wrote docs/notes/dispersion.png ($(nproc) threads, ${1:-all}; 960 x 720 each, denoised)"
rm -rf "$tmp"
