#!/bin/sh
# docs/notes/lens.png: scenes/lens_wine.ray (1) clean pinhole | (2) with the lens character,
# and below them (3) two crops of (2), enlarged: hexagonal bokeh, and colour fringes near a corner.
# Needs magick.   tools/lens_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
tmp=$(mktemp -d)
python3 scenes/make_lens.py
python3 scenes/make_lens.py --clean "$tmp/clean.ray"
cp scenes/lens_wine.ray "$tmp/lens.ray"
threads=$1
render() {	# name, extra mray flags
	t0=$(date +%s.%N)
	(cd scenes && ../mray ${threads:+--threads $threads} $2 < "$tmp/$1.ray" 2>"$tmp/$1.log" | magick - -flip "$tmp/$1.png")
	secs=$(printf '%.0f' "$(echo "$(date +%s.%N) - $t0" | bc)")
	echo "$1: $secs s"; grep -E "chromatic|denoised|samples per pixel" "$tmp/$1.log" || true
	eval "t_$1=$secs"
}
render clean
# fixed sampling: a lamp this small behind a wide aperture is missed by most of the
# adaptive pass's 4 first samples, which leaves its bokeh disc blotchy
render lens "--sampling fixed"
# crops of the 960x720 render, enlarged 3x without smoothing
magick "$tmp/lens.png" -crop 160x120+240+20 +repage -filter point -resize 300% "$tmp/crop_bokeh.png"
magick "$tmp/lens.png" -crop 160x120+0+0 +repage -filter point -resize 300% "$tmp/crop_corner.png"
magick montage -pointsize 20 -background white -geometry +6+6 -tile 2x \
	-label "(1) clean pinhole: ${t_clean} s" "$tmp/clean.png" \
	-label "(2) hexagonal cat's-eye bokeh, DOF, CA, vignette, grain: ${t_lens} s, fixed 144 spp" "$tmp/lens.png" \
	"$tmp/rows.png"
magick montage -pointsize 20 -background white -geometry 954x+6+6 -tile 2x -filter point \
	-label "(3a) crop of (2), 3x: hexagonal bokeh" "$tmp/crop_bokeh.png" \
	-label "(3b) crop of (2), 3x: top-left corner, colour fringes" "$tmp/crop_corner.png" \
	"$tmp/crops.png"
magick "$tmp/rows.png" "$tmp/crops.png" -append docs/notes/lens.png
echo "wrote docs/notes/lens.png ($(nproc) cpus, ${threads:-all} threads)"
rm -rf "$tmp"
