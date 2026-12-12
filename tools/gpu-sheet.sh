#!/bin/bash
# tools/gpu-sheet.sh: CPU vs `mray --gpu` side by side, one row per scene, with timings.
#
#   tools/gpu-sheet.sh OUTDIR scene.ray [scene.ray ...]
#
# For each scene it renders NAME_cpu.png and/or NAME_gpu.png into OUTDIR (each with a
# NAME_{cpu,gpu}.log holding mray's stderr and the wall time), skipping an image that is
# already there, then writes OUTDIR/sheet.png: CPU | GPU | |CPU - GPU| x 4, labelled with
# both wall times (GPU: also its tracing time alone, without CUDA start-up, OptiX
# compile and denoise), the wall-time speed-up, and two numbers to catch a mismatch the eye might miss:
#   bias  = the largest per-channel difference of the two images blurred to 1/16 size, in
#           8-bit levels (noise averages out at that size, a wrong light or BSDF does not;
#           a matching pair is a few levels, a real mismatch is tens);
#   mean  = GPU mean luminance / CPU mean luminance (1.00 = same exposure).
#
# Environment:
#   CPU=0 / GPU=0     skip that side (render the CPU references on one machine, the GPU
#                     images on another, copy both into OUTDIR, then run with CPU=0 GPU=0
#                     to just compose the sheet)
#   MRAY=path         the mray to run (default: ./mray of this checkout)
#   MRAY_FLAGS=...    extra flags for both sides (default: --seed 1 --sampling fixed;
#                     both sides also take --sampling adaptive, mray's own default)
#   CPU_FLAGS=...     extra CPU-only flags (default: none)
#   FORCE=1           re-render images that exist
#
# The CPU and GPU runs use the same scene file, seed and n x n samples per pixel, and
# the same post (tone map, bloom...) which is CPU code on both sides.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,25p' "$0"; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd)
out=$(mkdir -p "$1" && cd "$1" && pwd); shift
MRAY=${MRAY:-$root/mray}
MRAY_FLAGS=${MRAY_FLAGS:---seed 1 --sampling fixed}
CPU_FLAGS=${CPU_FLAGS:-}
CPU=${CPU:-1}; GPU=${GPU:-1}; FORCE=${FORCE:-0}

render(){	# render SCENE SIDE FLAGS...
	local scene=$1 side=$2; shift 2
	local name; name=$(basename "$scene" .ray)
	local png=$out/${name}_$side.png log=$out/${name}_$side.log
	[ "$FORCE" = 1 ] || [ ! -s "$png" ] || return 0
	echo "gpu-sheet: $name ($side)" >&2
	local t0 t1
	t0=$(date +%s.%N)
	if ( cd "$(dirname "$scene")" && "$MRAY" $MRAY_FLAGS "$@" < "$(basename "$scene")" ) 2> "$log" | magick - -flip "$png"; then
		t1=$(date +%s.%N)
		printf 'wall_seconds %.2f\n' "$(echo "$t1 - $t0" | bc)" >> "$log"
	else
		echo "gpu-sheet: $name ($side) failed; see $log" >&2
		rm -f "$png"
	fi
}

for s in "$@"; do
	s=$(cd "$(dirname "$s")" && pwd)/$(basename "$s")
	[ "$CPU" = 1 ] && render "$s" cpu $CPU_FLAGS
	[ "$GPU" = 1 ] && render "$s" gpu --gpu
done

# compose
tile=420
rows=()
for s in "$@"; do
	name=$(basename "$s" .ray)
	c=$out/${name}_cpu.png g=$out/${name}_gpu.png
	if [ ! -s "$c" ] || [ ! -s "$g" ]; then echo "gpu-sheet: $name: missing $( [ -s "$c" ] || echo cpu ) $( [ -s "$g" ] || echo gpu ); not on the sheet" >&2; continue; fi
	tc=$(awk '/^wall_seconds/{print $2}' "$out/${name}_cpu.log" 2>/dev/null | tail -1); tc=${tc:-?}
	tg=$(awk '/^wall_seconds/{print $2}' "$out/${name}_gpu.log" 2>/dev/null | tail -1); tg=${tg:-?}
	# (no such line when the "gpu" side ran on the CPU: do not let set -e end the sheet here)
	tr=$(grep -a -oE "traced in [0-9.]+ ms" "$out/${name}_gpu.log" 2>/dev/null | awk '{printf "%.2f", $3 / 1000}' | tail -1) || true; tr=${tr:-?}
	sp=$( [ "$tc" != "?" ] && [ "$tg" != "?" ] && echo "scale=1; $tc / $tg" | bc || echo "?" )
	bias=$(magick "$c" "$g" -alpha off -resize 6.25% -compose difference -composite -format "%[fx:255*maxima]" info:)
	mean=$(magick "$g" "$c" -alpha off -colorspace gray -format "%[fx:mean]\n" info: | paste -sd' ' | awk '{ printf "%.3f", ($2 > 0 ? $1 / $2 : 0) }')
	diff=$out/${name}_diff.png
	magick "$c" "$g" -alpha off -compose difference -composite -evaluate multiply 4 "$diff"
	printf '%-28s cpu %8ss  gpu %7ss (trace %ss)  x%-6s bias %5.1f  mean %s\n' "$name" "$tc" "$tg" "$tr" "$sp" "$bias" "$mean" | tee -a "$out/sheet.txt"
	row=$out/.row_$name.png
	magick \( "$c" -resize ${tile}x${tile} -background '#111' -gravity center -extent ${tile}x${tile} \) \
		\( "$g" -resize ${tile}x${tile} -background '#111' -gravity center -extent ${tile}x${tile} \) \
		\( "$diff" -resize ${tile}x${tile} -background '#111' -gravity center -extent ${tile}x${tile} \) +append \
		-background '#222' -fill '#eee' -font DejaVu-Sans -pointsize 16 -gravity northwest \
		-splice 0x26 -annotate +8+4 "$name    CPU ${tc}s    GPU ${tg}s (tracing ${tr}s)    (x$sp)    bias $(printf %.1f "$bias")/255    mean ratio $mean" "$row"
	rows+=("$row")
done
[ ${#rows[@]} -gt 0 ] || { echo "gpu-sheet: nothing to compose" >&2; exit 1; }
magick \( -size $((3 * tile))x30 xc:'#222' -fill '#eee' -font DejaVu-Sans -pointsize 18 -gravity center \
		-annotate +0+0 "CPU (mray)            |            GPU (mray --gpu)            |            |CPU - GPU| x 4" \) \
	"${rows[@]}" -append "$out/sheet.png"
rm -f "${rows[@]}"
echo "gpu-sheet: $out/sheet.png" >&2
