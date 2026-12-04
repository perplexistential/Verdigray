#!/bin/sh
# The seamless 2 s campfire loop, docs/notes/fire.gif: renders scenes/movie_campfire.ray (4 s, 48
# frames; the flames' noise drifts on for ever, so 2 s of it never loops by itself), then cross-fades
# its halves: loop(t) = (t/2) F(t) + (1 - t/2) F(t + 2), for t in [0, 2). At t = 0 that is F(2) and
# as t -> 2 it is F(2) again, so the end meets the start. The light's flicker repeats every second.
# Needs ffmpeg and magick.   tools/fire_gif.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
python3 scenes/make_fire.py >/dev/null
tmp=$(mktemp -d)
./movie.py scenes/movie_campfire.ray ${1:+--threads "$1"} --out "$tmp/campfire.mp4" >/dev/null
fdir="$tmp/campfire_frames"		# movie.py keeps the frames next to the mp4
n=$(ls "$fdir"/frame_*.png | wc -l)
half=$((n / 2))
i=0
while [ $i -lt $half ]; do
	a=$(printf '%s/frame_%04d.png' "$fdir" $i)
	b=$(printf '%s/frame_%04d.png' "$fdir" $((i + half)))
	# blend: the second image (F(t)) at i/half, the first (F(t + 2)) at the rest
	magick "$b" "$a" -define compose:args=$((100 * i / half)) -compose blend -composite \
		-resize 320x "$(printf '%s/loop_%04d.png' "$tmp" $i)"
	i=$((i + 1))
done
ffmpeg -y -loglevel error -framerate 12 -i "$tmp/loop_%04d.png" \
	-vf "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" \
	-loop 0 docs/notes/fire.gif
echo "wrote docs/notes/fire.gif ($half frames at 12 fps, from $n)"
rm -rf "$tmp"
