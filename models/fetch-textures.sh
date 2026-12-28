#!/bin/sh
# Download the CC0 texture sets for the surface-relief scenes (Poly Haven, 1k PNG:
# colour, OpenGL normal map, displacement) into models/textures/ (see models/README.md).
# Needs curl and md5sum. Run from anywhere:  make fetch-textures
# Skips a file that is already there with the right checksum.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
dir="$root/models/textures"
mkdir -p "$dir"
base=https://dl.polyhaven.org/file/ph-assets/Textures/png/1k
fetch(){	# asset map md5   (map: diff | nor_gl | disp; md5s from api.polyhaven.com/files/<asset>)
	f="$dir/$1_$2_1k.png"
	if [ -f "$f" ] && [ "$(md5sum < "$f" | cut -d' ' -f1)" = "$3" ]; then
		echo "have $f"; return
	fi
	curl -sSfL -A "MoRayTracer fetch-textures (hand-run)" -o "$f.part" "$base/$1/$1_$2_1k.png"
	[ "$(md5sum < "$f.part" | cut -d' ' -f1)" = "$3" ] || { echo "checksum mismatch: $1 $2" >&2; rm -f "$f.part"; exit 1; }
	mv "$f.part" "$f"
	echo "wrote $f"
	sleep 2		# one at a time, politely
}
fetch red_brick_03  diff   41d4a6488031048cbe1ba1f11f1730e8
fetch red_brick_03  nor_gl bb58fd544bb8a92e1d2a3bd1840a4695
fetch red_brick_03  disp   c59c7944c3b4701b4226523ced4291e6
fetch bark_brown_02 diff   54c7735e62b91d06144ebe412778bbed
fetch bark_brown_02 nor_gl 00616c5620413e714ea8a35848c6b2fc
fetch bark_brown_02 disp   48cf9f66cadfd41b47789476b7233722

# the wiki's old tree (scenes/wiki/make_bark.py): 2k, 10 MB in all; an md5 per file from the same place
wiki(){	# folder file md5
	f="$dir/$2"
	if [ -f "$f" ] && [ "$(md5sum < "$f" | cut -d' ' -f1)" = "$3" ]; then
		echo "have $f"; return
	fi
	curl -sSfL -A "MoRayTracer fetch-textures (hand-run)" -o "$f.part" "https://dl.polyhaven.org/file/ph-assets/Textures/$1/$2"
	[ "$(md5sum < "$f.part" | cut -d' ' -f1)" = "$3" ] || { echo "checksum mismatch: $2" >&2; rm -f "$f.part"; exit 1; }
	mv "$f.part" "$f"
	echo "wrote $f"
	sleep 2
}
wiki jpg/2k/tree_bark_03 tree_bark_03_diff_2k.jpg 5ca9ee65b42be92e1c7800385721ff56
wiki png/2k/tree_bark_03 tree_bark_03_disp_2k.png 774077f3ec95e88b9778bf971909fa82
