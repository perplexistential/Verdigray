#!/bin/sh
# Render the four volume scenes (scenes/make_volumes.py) into one labelled, timed 2 x 2 sheet,
# docs/notes/volumes.png: steam from a cup | a sunlit cloud / sun shafts through slats | a spotlight in haze.
# Needs magick and the HDRIs (make fetch-hdri).
#   tools/volumes_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
python3 scenes/make_volumes.py >/dev/null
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
panel volumes_steam "(1) steam from a cup (studio HDRI)"
panel volumes_cloud "(2) a cloud lit by the sun: self-shadowed"
# dark haze: adaptive sampling stops early there and the denoiser turns the rest into scribbles
panel volumes_shafts "(3a) sun shafts through slats, hazy room" "--sampling fixed"
panel volumes_spot "(3b) a spotlight cone in haze" "--sampling fixed"
eval magick montage $args -tile 2x2 -geometry +6+6 -pointsize 18 -background white docs/notes/volumes.png
echo "wrote docs/notes/volumes.png ($(nproc) threads, ${1:-all}; 480 x 480 each, denoised; quality fine, the haze scenes 256 samples a pixel, fixed)"
rm -rf "$tmp"
