#!/bin/sh
# The smaller copies of the showcase movie, from its 4K frames (movie.py's mp4 is the 4K master).
# Needs an ffmpeg with libx264 and libwebp.   tools/showcase_encode.sh FRAMES_DIR OUT_BASE
# writes OUT_BASE_1080p.mp4 (under 25 MB for 10 s) and OUT_BASE_720p.webp (looping, under 10 MB).
set -e
in="$1/frame_%04d.png"
out="$2"
ffmpeg -y -loglevel error -framerate 24 -i "$in" -vf scale=1920:1080:flags=lanczos \
  -c:v libx264 -preset slow -crf 18 -maxrate 18M -bufsize 18M -pix_fmt yuv420p -movflags +faststart "${out}_1080p.mp4"
echo "showcase_encode: ${out}_1080p.mp4 $(wc -c < "${out}_1080p.mp4") bytes"
# frames per second and quality, best first: the first that fits is kept
for t in "24 75" "24 60" "24 45" "16 60" "12 65" "12 50" "12 35"; do
  set -- $t
  ffmpeg -y -loglevel error -framerate 24 -i "$in" -vf "fps=$1,scale=1280:720:flags=lanczos,hqdn3d=2:1.5:3:3" \
    -c:v libwebp_anim -lossless 0 -q:v "$2" -compression_level 5 -loop 0 "${out}_720p.webp"
  n=$(wc -c < "${out}_720p.webp")
  echo "showcase_encode: ${out}_720p.webp at $1 fps, quality $2: $n bytes"
  [ "$n" -lt 10000000 ] && exit 0
done
echo "showcase_encode: the webp is still over 10 MB"
exit 1
