#!/bin/sh
# Render the four cheetah concepts (scenes/make_cheetah.py) into one labelled sheet,
# docs/notes/cheetah-concepts.png. Needs magick; no downloads (meshes and skies are generated).
#   tools/cheetah_sheet.sh [threads]
# --sampling fixed: in sunlit fog the adaptive sampler stops early and the denoiser
# turns the leftover noise into scribbles on the dark rock.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
tmp=$(mktemp -d)
args=""
panel() {	# key, title
	python3 scenes/make_cheetah.py "$1"
	t0=$(date +%s)
	MRAY_FLAGS="--sampling fixed" ./render.sh "scenes/cheetah_$1.ray" "$tmp/$1.png" $threads >/dev/null 2>"$tmp/$1.log"
	secs=$(( $(date +%s) - t0 ))
	echo "($1) rendered in $secs s"
	args="$args -label \"($1) $2  [render $secs s]\" $tmp/$1.png"
}
threads=$1
panel a "sculptural smooth, short fur"
panel b "faceted low-poly, gold clearcoat"
panel c "silhouette, huge sun, rim fur"
panel d "the lookout, from behind"
eval magick montage $args -tile 2x2 -geometry +5+5 -pointsize 15 -background white docs/notes/cheetah-concepts.png
echo "wrote docs/notes/cheetah-concepts.png (480 x 270 each, 25 samples a pixel, denoised)"
rm -rf "$tmp"
