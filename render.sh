#!/bin/sh
# Render a scene to PNG:   ./render.sh scenes/desert_1.ray [out.png] [threads]
# Extra mray flags via MRAY_FLAGS, e.g. MRAY_FLAGS="--sampling fixed --seed 7". Builds ./mray if needed. Runs from scenes/ so texture paths in the .ray files resolve.
set -e
root=$(cd "$(dirname "$0")" && pwd)
scene=$(realpath "$1")
out=$(realpath -m "${2:-$root/out/$(basename "${1%.ray}").png}")
mkdir -p "$(dirname "$out")"
[ -x "$root/mray" ] || make -C "$root"
cd "$root/scenes"
"$root/mray" ${3:+--threads "$3"} $MRAY_FLAGS < "$scene" | magick - -flip "$out"
echo "wrote $out"
