#!/bin/sh
# Download the two CC0 HDRIs (Poly Haven, 2k, Radiance .hdr) into models/hdri/ (see models/README.md).
# Needs curl and md5sum. Run from anywhere:  make fetch-hdri
# Skips a file that is already there with the right checksum.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
dir="$root/models/hdri"
mkdir -p "$dir"
base=https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k
fetch(){	# name md5
	f="$dir/$1_2k.hdr"
	if [ -f "$f" ] && [ "$(md5sum < "$f" | cut -d' ' -f1)" = "$2" ]; then
		echo "have $f"; return
	fi
	curl -sSfL -A "MoRayTracer fetch-hdri (hand-run)" -o "$f.part" "$base/$1_2k.hdr"
	[ "$(md5sum < "$f.part" | cut -d' ' -f1)" = "$2" ] || { echo "checksum mismatch: $1" >&2; rm -f "$f.part"; exit 1; }
	mv "$f.part" "$f"
	echo "wrote $f"
	sleep 2		# one at a time, politely
}
fetch studio_small_09 b056fea247bc84b81d2e0987d44c87d8
fetch kloofendal_48d_partly_cloudy_puresky 2eba3a4d7eeb23cbfbeca364c97e7980
