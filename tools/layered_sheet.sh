#!/bin/sh
# Render the five principled-layer shader balls (scenes/make_layered.py) and put them in one labelled,
# timed row: docs/notes/layered-materials.png. Needs the studio HDRI (make fetch-hdri), magick.
#   tools/layered_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
python3 scenes/make_layered.py >/dev/null
[ -x ./mray ] || make
tmp=$(mktemp -d)
args=""
for key in 1_matte_plastic 2_soft_plastic 3_car_paint 4_varnished_wood 5_velvet; do
	scene=scenes/layered_$key.ray
	title=$(sed -n '1s/^# scenes\/layered_[^:]*: \(.*\) (\(.*\)), a principled.*$/\1/p' "$scene")
	desc=$(sed -n '1s/^# scenes\/layered_[^:]*: \(.*\) (\(.*\)), a principled.*$/\2/p' "$scene")
	t0=$(date +%s.%N)
	./render.sh "$scene" "$tmp/$key.png" $1 >/dev/null 2>"$tmp/$key.log"
	t=$(echo "$(date +%s.%N) - $t0" | bc)
	secs=$(printf '%.0f' "$t")
	echo "$key: ${secs} s"
	args="$args -label \"${key%%_*}. $title\n$desc\n${secs} s\" $tmp/$key.png"
done
eval magick montage $args -tile 5x1 -geometry +6+6 -pointsize 15 -background white docs/notes/layered-materials.png
echo "wrote docs/notes/layered-materials.png ($(nproc) threads, ${1:-all})"
rm -rf "$tmp"
