#!/bin/sh
# Render the motion blur sheet, docs/notes/motion-blur.png, each panel labelled with its time:
#   (1) the spinning propeller (scenes/movie_propeller.ray): shutter 0 | 0.5
#   (2) frame 0 of the Dave's eye orbit movie (the eye's bob at full speed): shutter 0.5 |
#       shutter 12 (exaggerated: at 24 fps the bob moves under 1 pixel in half a frame),
#       and the top of the eye enlarged 6x at shutter 0 | 0.5
# Needs magick.   tools/motion_blur_sheet.sh [threads]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
tmp=$(mktemp -d)
th=${1:+--threads $1}
render() {	# name, scene, shutter -> $tmp/<name>_t0.png, seconds in $secs
	t0=$(date +%s.%N)
	./movie.py "scenes/$2.ray" --still 0 --shutter "$3" --out "$tmp/$1.mp4" $th >/dev/null 2>"$tmp/$1.log" \
		|| { cat "$tmp/$1.log" >&2; exit 1; }
	secs=$(LC_ALL=C awk "BEGIN{printf \"%.0f\", $(date +%s.%N) - $t0}")
	echo "$2 shutter $3: $secs s"
}
panel() {	# file, label -> appended to the sheet
	n=$((n + 1))
	magick "$1" -resize 480x480 -background white -fill black -pointsize 17 -gravity center \
		label:"$2" -append "$tmp/panel$n.png"
	args="$args $tmp/panel$n.png"
}
n=0
args=""
render p0 movie_propeller 0;    panel "$tmp/p0_t0.png" "(1a) propeller, 5 turns/s: sharp (shutter 0)\nrender $secs s"
render p5 movie_propeller 0.5;  panel "$tmp/p5_t0.png" "(1b) shutter 0.5: sweeps 37.5 degrees\nrender $secs s"
render e5 movie_daves_eye 0.5;  s5=$secs
panel "$tmp/e5_t0.png" "(2a) Dave's eye, frame 0, shutter 0.5\nrender $s5 s"
render e12 movie_daves_eye 12;  panel "$tmp/e12_t0.png" "(2b) EXAGGERATED: shutter 12 (12 frames open)\nrender $secs s"
render e0 movie_daves_eye 0;    s0=$secs
for k in 0 5; do magick "$tmp/e${k}_t0.png" -crop 80x80+305+203 +repage -filter point -resize 480x480 "$tmp/z$k.png"; done
panel "$tmp/z0.png" "(2c) the top of the eye 6x, shutter 0\nrender $s0 s"
panel "$tmp/z5.png" "(2d) the top of the eye 6x, shutter 0.5: bob = under 1 px\nrender $s5 s"
magick montage $args -tile 2x -geometry +6+6 -background white docs/notes/motion-blur.png
echo "wrote docs/notes/motion-blur.png ($(nproc) threads; propeller 480 px, 144 samples a pixel; Dave's eye 640 px shown at 480, 36 samples)"
rm -rf "$tmp"
