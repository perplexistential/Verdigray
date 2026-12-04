#!/bin/sh
# The candle's seamless 2 s loop, docs/notes/candle.gif: scenes/movie_candle.ray (24 frames; the
# flame's height, lean and light are sines whose periods divide 2 s, so the end meets the start).
# Needs ffmpeg and magick.   tools/candle_gif.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
python3 scenes/make_fire.py >/dev/null
tmp=$(mktemp -d)
./movie.py scenes/movie_candle.ray ${1:+--threads "$1"} --out "$tmp/candle.mp4" >/dev/null
ffmpeg -y -loglevel error -framerate 12 -i "$tmp/candle_frames/frame_%04d.png" \
	-vf "scale=320:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" \
	-loop 0 docs/notes/candle.gif
echo "wrote docs/notes/candle.gif"
rm -rf "$tmp"
