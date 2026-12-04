#!/bin/sh
# Render the cheetah hero (scenes/make_cheetah.py hero), 1920 x 1080, into
# docs/notes/cheetah.png with its time in a caption. Needs magick; no downloads.
#   tools/cheetah_hero.sh [threads]
# --sampling fixed: see tools/cheetah_sheet.sh.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
tmp=$(mktemp -d)
python3 scenes/make_cheetah.py hero >"$tmp/gen.log"
cat "$tmp/gen.log"
strands=$(grep -o '([0-9]* strands' "$tmp/gen.log" | tr -dc '0-9')
t0=$(date +%s)
MRAY_FLAGS="--sampling fixed --seed 1" ./render.sh scenes/cheetah_hero.ray "$tmp/hero.png" $1 >/dev/null 2>"$tmp/hero.log"
secs=$(( $(date +%s) - t0 ))
cp "$tmp/hero.png" out/cheetah-hero.png
magick "$tmp/hero.png" -background '#140c08' -fill '#e8c9a0' -pointsize 24 \
	label:"The cheetah: path traced, $strands strands of fur and grass, 1920 x 1080, 36 samples a pixel, denoised, rendered in $secs s on $(nproc) threads" \
	-gravity center -append -depth 8 docs/notes/cheetah.png
echo "wrote docs/notes/cheetah.png ($secs s)"
rm -rf "$tmp"
