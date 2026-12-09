#!/bin/bash
# tools/sss_sheet.sh: subsurface scattering, the diffusion profile | the random walk, one row per scene,
# each image labelled with its wall time.
#
#   tools/sss_sheet.sh OUTDIR [scene.ray ...]
#
# With no scenes it uses the SSS board: subsurface, subsurface_copper, gpu_sss_box, marble_bust_hero,
# still_life (its cheese wedge). The random walk is the default (`subsurface_method random_walk`); the
# profile column is the same file with `subsurface_method profile` added after every
# `subsurface_samples` line. Writes OUTDIR/NAME_{profile,walk}.{png,log} (kept between runs unless
# FORCE=1) and OUTDIR/sheet.png.
#
# Environment:
#   XRES=n          render at this width instead of the scene's (the height follows the aspect)
#   MRAY=path       the mray to run (default: ./mray of this checkout)
#   MRAY_FLAGS=...  extra flags for both columns (default: --seed 1 --sampling fixed); e.g. --gpu
#   FORCE=1         re-render images that exist
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,18p' "$0"; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd)
out=$(mkdir -p "$1" && cd "$1" && pwd); shift
[ $# -gt 0 ] || set -- "$root"/scenes/{subsurface,subsurface_copper,gpu_sss_box,marble_bust_hero,still_life}.ray
MRAY=${MRAY:-$root/mray}
MRAY_FLAGS=${MRAY_FLAGS:---seed 1 --sampling fixed}
XRES=${XRES:-}; FORCE=${FORCE:-0}

variant(){	# variant SCENE METHOD > scene text
	local s=$1
	if [ -n "$XRES" ]; then sed -E "s/^([[:space:]]*xres[[:space:]]+)[0-9]+/\1$XRES/" "$s"; else cat "$s"; fi |
	if [ "$2" = profile ]; then
		sed -E 's/^([[:space:]]*)(subsurface_samples.*)$/\1\2\n\1subsurface_method profile/'
	else cat; fi
}

args=()
for s in "$@"; do
	s=$(cd "$(dirname "$s")" && pwd)/$(basename "$s")
	name=$(basename "$s" .ray)
	for m in profile walk; do
		png=$out/${name}_$m.png log=$out/${name}_$m.log
		if [ "$FORCE" = 1 ] || [ ! -s "$png" ]; then
			echo "sss-sheet: $name ($m)" >&2
			t0=$(date +%s.%N)
			# run from the scene's directory so texture and model paths resolve
			if ( cd "$(dirname "$s")" && variant "$s" $m | "$MRAY" $MRAY_FLAGS ) 2> "$log" | magick - -flip "$png"; then
				printf 'wall_seconds %.2f\n' "$(echo "$(date +%s.%N) - $t0" | bc)" >> "$log"
			else
				echo "sss-sheet: $name ($m) failed; see $log" >&2; rm -f "$png"; continue
			fi
		fi
		secs=$(sed -n 's/^wall_seconds //p' "$log" | tail -1)
		label="$name: $([ $m = walk ] && echo 'random walk (default)' || echo 'profile (subsurface_method profile)')\n${secs} s"
		args+=(-label "$label" "$png")
	done
done
magick montage "${args[@]}" -tile 2x -geometry '480x+6+6' -pointsize 15 -background white "$out/sheet.png"
echo "wrote $out/sheet.png" >&2
