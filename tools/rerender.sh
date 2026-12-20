#!/bin/bash
# tools/rerender.sh: render everything in tools/rerender-2027.tsv into renders/rerender/.
#
#   tools/rerender.sh [--check] [--only REGEX]
#
#   (default)     full size, on the GPU (make GPU=1; on the render PC). Skips outputs that exist,
#                 and movie.py --resume keeps the frames already rendered, so run it again
#                 after an interruption. Delete an output (and its frames under
#                 renders/rerender/.stage/movies/) to render it again.
#   --check       validation on the CPU into renders/rerender-check/: every scene at most
#                 160 px wide, 4 samples a pixel, 2 frames a movie, one render at a time,
#                 then upscaled to the manifest size so crops and sheets still work.
#                 Ends with a contact sheet of thumbnails, renders/rerender-check/contact.png.
#   --only REGEX  only the entries whose output path matches (and what they are made from).
#
# Environment: GPU=0 full size on the CPU; OUT=dir; MANIFEST=file;
#   BLENDER="blender" (default: flatpak run org.blender.Blender, else blender).
#
# Renders run in a copy of the sources, $OUT/.stage/, because the sheet tools and scene
# generators write into docs/ and scenes/. Every mray call goes through $STAGE/mray, which
# adds --gpu, falls back to the CPU for what the GPU does not draw yet, and logs
# time and samples per call to $OUT/calls.tsv. Per entry: $OUT/results.tsv and $OUT/logs/.
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CHECK=0 ONLY=
while [ $# -gt 0 ]; do
	case $1 in
		--check) CHECK=1 ;;
		--only) ONLY=$2; shift ;;
		*) sed -n '2,22p' "$0"; exit 2 ;;
	esac
	shift
done
MANIFEST=${MANIFEST:-$ROOT/tools/rerender-2027.tsv}
if [ $CHECK = 1 ]; then GPU=0; OUT=${OUT:-$ROOT/renders/rerender-check}
else GPU=${GPU:-1}; OUT=${OUT:-$ROOT/renders/rerender}; fi
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
STAGE=$OUT/.stage
if [ -z "${BLENDER:-}" ]; then
	if flatpak info org.blender.Blender >/dev/null 2>&1; then BLENDER="flatpak run org.blender.Blender"; else BLENDER=blender; fi
fi

die(){ echo "rerender: $*" >&2; exit 1; }

# ---- build and stage -----------------------------------------------------------------
if [ $GPU = 1 ]; then
	[ ! -f /opt/gpu-env/env.sh ] || . /opt/gpu-env/env.sh
	# the render PC: Open Image Denoise is an unpacked release there (src/gpu/README.md), not a package
	for d in /opt/gpu-env/oidn-*/; do
		[ -d "$d/include" ] || continue
		export CPATH=${d}include${CPATH:+:$CPATH} LIBRARY_PATH=${d}lib${LIBRARY_PATH:+:$LIBRARY_PATH}
	done
	make -C "$ROOT" -j"$(nproc)" GPU=1 mray >/dev/null || die "make GPU=1 failed (GPU=0 renders on the CPU)"
else
	make -C "$ROOT" -j"$(nproc)" mray >/dev/null || die "make failed"
fi
# many scenes say `denoise on`: without the denoiser mray would only warn, in a log
#  (grep -c, not -q: under pipefail -q can end ldd early and fail a good build)
[ "$(ldd "$ROOT/mray" | grep -c 'libOpenImageDenoise.*=> /')" -gt 0 ] || die "mray was built without Open Image Denoise (or cannot load it): install it (README.md, Build), then run this again"
mkdir -p "$STAGE"/{scenes,tools,out,docs/notes,movies,bin,.prep} "$OUT/logs" "$OUT/.tmp"
cp -a "$ROOT/scenes/." "$STAGE/scenes/"
cp -a "$ROOT/tools/." "$STAGE/tools/"
ln -sfn "$ROOT/models" "$STAGE/models"
cp "$ROOT/render.sh" "$STAGE/render.sh"
cp "$ROOT/movie.py" "$STAGE/movie_real.py"
printf 'all mray:\n\t@true\n' > "$STAGE/Makefile"
# the sheet tools call ./movie.py: a check renders two frames of each movie
cat > "$STAGE/movie.py" <<'EOF'
#!/bin/sh
here=$(cd "$(dirname "$0")" && pwd)
[ "$RR_CHECK" = 1 ] && exec python3 "$here/movie_real.py" "$@" --frames 2
exec python3 "$here/movie_real.py" "$@"
EOF
cat > "$STAGE/mray" <<'EOF'
#!/usr/bin/env python3
# the one way every render in tools/rerender.sh reaches the real mray
import os, re, subprocess, sys, time
env = os.environ
REAL, CHECK, args = env["RR_MRAY"], env.get("RR_CHECK") == "1", sys.argv[1:]
cpu_only = "--rr-cpu" in args or env.get("RR_GPU") != "1" or env.get("RR_CPU") == "1"
args = [a for a in args if a != "--rr-cpu"]
if cpu_only:
    args = [a for a in args if a != "--gpu"]
elif "--gpu" not in args:
    args.append("--gpu")
ODD = re.compile(r"(?i)warning|error|cannot|could not|not found|no such|missing|ignored|NOT ON THE GPU")

def log(size, n, secs, err):
    entry = env.get("RR_ENTRY", "-")
    device = "gpu" if "--gpu" in args else "cpu"
    spp = "; ".join(l.strip() for l in err.splitlines() if re.search(r"samples per pixel|samples/pixel|spp", l))
    with open(env["RR_LOG"], "a") as f:
        f.write(f"call\t{entry}\t{size}\tn={n}\t{secs:.2f}s\t{device}\t{spp}\n")
        for line in dict.fromkeys(l.strip() for l in err.splitlines() if ODD.search(l)):
            f.write(f"said\t{entry}\t{line}\n")

if "--sequence" in args:                       # --gpu only: the scenes are files on a list
    t0 = time.time()
    p = subprocess.Popen([REAL] + args, stderr=subprocess.PIPE, text=True)
    err = []
    for line in p.stderr:
        err.append(line)
        sys.stderr.write(line)
        sys.stderr.flush()
    code = p.wait()
    log("sequence", "-", time.time() - t0, "".join(err))
    sys.exit(code if code >= 0 else 128 - code)

scene = sys.stdin.buffer.read().decode("utf-8", "surrogateescape")
m = re.search(r"(?m)^\s*xres\s+(\d+)", scene)
full = int(m[1]) if m else 0
if CHECK:
    for word, limit in (("xres", 160), ("n", 2), ("caustic_photons", 200000),
                        ("shadow_samples", 16), ("subsurface_samples", 16)):
        scene = re.sub(rf"(?m)^(\s*{word}\s+)(\d+)", lambda k: k[1] + str(min(int(k[2]), limit)), scene)
    kept, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a in ("--sampling", "--noise-target", "--max-samples"):
            skip = True
        else:
            kept.append(a)
    args = kept + ["--sampling", "fixed"]
    while True:                                # leave the laptop 3 GB
        free = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1])
        if free >= 3 * 1024 * 1024:
            break
        print(f"rerender: waiting for 3 GB free ({free // 1024} MB now)", file=sys.stderr, flush=True)
        time.sleep(15)

def run():
    return subprocess.run([REAL] + args, input=scene.encode("utf-8", "surrogateescape"), capture_output=True)

t0 = time.time()
p = run()
err = p.stderr.decode(errors="replace")
if "--gpu" in args and "NOT ON THE GPU YET" in err:
    log("-", "-", time.time() - t0, err)
    args = [a for a in args if a != "--gpu"]
    p = run()
    err = p.stderr.decode(errors="replace")
secs = time.time() - t0
sys.stderr.write(err)
image, size = p.stdout, "-"
head = re.match(rb"P[36]\s+(?:#[^\n]*\n\s*)*(\d+)\s+(\d+)", image[:200])
if head:
    w, h = int(head[1]), int(head[2])
    size = f"{w}x{h}"
    if CHECK and full > w:
        image = subprocess.run(["magick", "ppm:-", "-filter", "point", "-resize",
                                f"{full}x{round(h * full / w)}!", "ppm:-"],
                               input=image, capture_output=True, check=True).stdout
n = re.search(r"(?m)^\s*n\s+(\d+)", scene)
log(size, n[1] if n else "-", secs, err)
sys.stdout.buffer.write(image)
sys.exit(p.returncode if p.returncode >= 0 else 128 - p.returncode)
EOF
# showcase_encode.sh wants libx264; a check only needs some encoder
if [ $CHECK = 1 ] && ! ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264; then
	cat > "$STAGE/bin/ffmpeg" <<'EOF'
#!/bin/bash
a=()
while [ $# -gt 0 ]; do
	case $1 in
		libx264) a+=(mpeg4) ;;
		-preset|-crf) shift ;;
		*) a+=("$1") ;;
	esac
	shift
done
PATH=${PATH#*:} exec ffmpeg "${a[@]}"
EOF
	chmod +x "$STAGE/bin/ffmpeg"
	export PATH="$STAGE/bin:$PATH"
fi
chmod +x "$STAGE/mray" "$STAGE/movie.py"
export RR_MRAY=$ROOT/mray RR_CHECK=$CHECK RR_GPU=$GPU RR_LOG=$OUT/calls.tsv

# ---- helpers ---------------------------------------------------------------------------
field(){ awk -F'\t' -v o="$1" -v k="$2" '!/^#/ && $1==o {print $k; exit}' "$MANIFEST"; }

# prep "cmd; cmd": make targets run in the checkout, the rest in the stage, each once
prep(){
	local cmd key
	while IFS= read -r cmd; do
		cmd=${cmd# }
		[ -n "$cmd" ] && [ "$cmd" != - ] || continue
		if [ "$cmd" = walker ]; then walker; continue; fi
		key=$STAGE/.prep/$(printf %s "$cmd" | md5sum | cut -c1-12)
		[ -e "$key" ] && continue
		echo "prep: $cmd"
		case $cmd in
			make\ *) (cd "$ROOT" && $cmd </dev/null) ;;
			*) (cd "$STAGE" && eval "$cmd" </dev/null) ;;
		esac
		touch "$key"
	done <<<"${1//;/$'\n'}"
}

walker(){
	[ -s "$STAGE/walker/scene.ray" ] && return 0
	$BLENDER -b --factory-startup --python "$STAGE/tools/blender/make_walker.py" -- "$STAGE/walker.blend"
	rm -rf "$STAGE/walker.tmp"
	$BLENDER -b "$STAGE/walker.blend" --python "$STAGE/tools/blender/export_verdigray.py" -- "$STAGE/walker.tmp" --animation
	[ -s "$STAGE/walker.tmp/scene.ray" ]
	rm -rf "$STAGE/walker"; mv "$STAGE/walker.tmp" "$STAGE/walker"
}

# shoot SCENE(stage-relative) XRES SED N OUTPNG [mray flags]: one still
shoot(){
	local scene=$1 xres=$2 edit=$3 n=$4 png=$5; shift 5
	local dir=$STAGE/scenes tmp
	case $scene in walker/*) dir=$STAGE/walker ;; esac
	[ -f "$STAGE/$scene" ] || { echo "MISSING SCENE $scene"; return 3; }
	tmp=$(dirname "$STAGE/$scene")/_rr_$(basename "$scene")
	sed -E "${edit:-;}" "$STAGE/$scene" > "$tmp"
	[ "$xres" = - ] || sed -i -E "s/^(\s*xres\s+)[0-9]+/\1$xres/" "$tmp"
	[ "$n" = - ] || sed -i -E "s/^(\s*n\s+)[0-9]+/\1$n/" "$tmp"
	(cd "$dir" && "$STAGE/mray" "$@" < "$tmp") | magick - -flip "$png"
	rm -f "$tmp"
}

# animate SCENE TAG [movie.py flags]: render (or resume) a movie; sets MP4 and FRAMES
animate(){
	local scene=$1 tag=$2; shift 2
	local name more=()
	name=$(basename "$(dirname "$scene")")_$(basename "$scene" .ray)$tag
	case $scene in walker/*) more+=(--cwd "$STAGE/walker") ;; esac
	[ -f "$STAGE/$scene" ] || { echo "MISSING SCENE $scene"; return 3; }
	MP4=$STAGE/movies/$name.mp4 FRAMES=$STAGE/movies/${name}_frames
	local gpu=()
	[ $GPU = 1 ] && gpu=(--gpu)
	[ -e "$MP4.done" ] && [ -d "$FRAMES" ] && return 0
	local mark
	mark=$(wc -l < "$RR_LOG" 2>/dev/null || echo 0)
	"$STAGE/movie.py" "$STAGE/$scene" --resume --out "$MP4" "${more[@]}" "${gpu[@]}" "$@"
	if [ $GPU = 1 ] && grep -q 'NOT ON THE GPU YET' <(tail -n +$((mark + 1)) "$RR_LOG"); then
		echo "rerender: the GPU does not draw all of $scene; rendering it on the CPU"
		rm -rf "$FRAMES"
		RR_CPU=1 "$STAGE/movie.py" "$STAGE/$scene" --resume --out "$MP4" "${more[@]}" "$@"
	fi
	touch "$MP4.done"
}

# pick N: N frames of $FRAMES, evenly spaced (all of them if there are no more)
pick(){
	local want=$1 all i
	all=("$FRAMES"/frame_*.png)
	[ "$want" -le ${#all[@]} ] || want=${#all[@]}
	for ((i = 0; i < want; i++)); do printf '%s\n' "${all[i * ${#all[@]} / want]}"; done
}

# fill IN OUT W H [gravity]: scale to cover W x H and crop the rest
fill(){ magick "$1" -resize "$3x$4^" -gravity "${5:-center}" -extent "$3x$4" "$2"; }

togif(){	# togif DIR W H OUT: DIR/g_%04d.png at 12 fps
	ffmpeg -y -loglevel error -framerate 12 -i "$1/g_%04d.png" \
		-vf "scale=$2:$3:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" \
		-loop 0 "$4"
}

mp4codec(){ local c; for c in libx264 libopenh264 mpeg4; do ffmpeg -hide_banner -encoders 2>/dev/null | grep -q " $c " && { echo $c; return; }; done; echo mpeg4; }

sheet(){	# sheet SPEC W H FLAGS OUT TMP
	local spec=$1 W=$2 H=$3 flags=$4 final=$5 t=$6
	local n=- hero= cols=1 p scene label edit rest pw i=0 tiles=() top=()
	case $flags in --spp-hint\ *) n=$(awk -v s="${flags#* }" 'BEGIN{printf "%d", sqrt(s)+0.5}') ;; esac
	while IFS= read -r p; do
		case $p in
			hero=*) hero=${p#hero=}; continue ;;
			tile=*) cols=${p#tile=}; cols=${cols%x*}; continue ;;
			'') continue ;;
		esac
		scene=${p%%::*}; rest=${p#*::}
		label=${rest%%::*}; rest=${rest#*::}
		edit=${rest#*::}
		pw=$((W / cols)); i=$((i + 1))
		case $label in hero:*) pw=$W; label=${label#hero: } ;; esac
		shoot "scenes/$scene.ray" $pw "$edit" "$n" "$t/p$i.png"
		if [ -n "$label" ]; then
			magick "$t/p$i.png" -background white -fill black -pointsize $((pw / 32 + 6)) \
				label:"$label" -gravity center -append "$t/p$i.png"
		fi
		if [ $pw = $W ]; then top+=("$t/p$i.png"); else tiles+=("$t/p$i.png"); fi
	done <<<"${spec//;;/$'\n'}"
	if [ -n "$hero" ]; then
		shoot "scenes/$hero.ray" $W "" "$n" "$t/hero.png"; top+=("$t/hero.png")
	fi
	magick montage "${tiles[@]}" -tile "${cols}x" -geometry +0+0 -background white "$t/grid.png"
	magick "${top[@]}" "$t/grid.png" -background white -gravity center -append \
		-resize "${W}x${H}>" -extent "${W}x${H}" "$final"
}

# ---- recipes -----------------------------------------------------------------------------
entry(){	# entry OUT TMPDIR: makes TMPDIR/final.EXT
	local out=$1 t=$2 size recipe src flags param prepare W H final
	size=$(field "$out" 2); recipe=$(field "$out" 3); src=$(field "$out" 4)
	flags=$(field "$out" 5); param=$(field "$out" 6); prepare=$(field "$out" 7)
	[ "$flags" = - ] && flags=
	[ "$param" = - ] && param=
	W=${size%x*} H=${size#*x} final=$t/final.${out##*.}
	prep "$prepare"
	local fl; read -ra fl <<<"$flags"
	case $recipe in
	still)
		shoot "$src" "$W" "$param" - "$final" "${fl[@]}" ;;
	copy)
		case $src in stage:*) cp "$STAGE/${src#stage:}" "$final" ;; *) cp "$OUT/$src" "$final" ;; esac ;;
	tool)
		local made=$STAGE/docs/notes/$(basename "$out")
		rm -f "$made"
		(cd "$STAGE" && "./$src")
		cp "$made" "$final" ;;
	sheet)
		sheet "$param" "$W" "$H" "$flags" "$final" "$t" ;;
	captioned)
		magick "$OUT/$src" -resize "${W}x" "$t/a.png"
		magick "$t/a.png" \( -size "${W}x$((H - $(identify -format %h "$t/a.png")))" -background '#111' \
			-fill '#eee' -pointsize 28 -gravity center caption:"$param" \) -append "$final" ;;
	movie_gif)
		animate "$src" "" "${fl[@]}"
		local i=0 f
		while IFS= read -r f; do cp "$f" "$t/$(printf 'g_%04d.png' $i)"; i=$((i + 1)); done < <(pick "${param#frames=}")
		togif "$t" "$W" "$H" "$final" ;;
	movie_strip)
		animate "$src" "" "${fl[@]}"
		local i=0 f panels=()
		while IFS= read -r f; do fill "$f" "$t/s$i.png" $((W / ${param#n=})) "$H"; panels+=("$t/s$i.png"); i=$((i + 1)); done < <(pick "${param#n=}")
		magick "${panels[@]}" +append "$final" ;;
	movie_contact)
		animate "$src" "" "${fl[@]}"
		local f panels=()
		while IFS= read -r f; do panels+=("$f"); done < <(pick "${param#n=}")
		magick montage "${panels[@]}" -tile 3x -geometry "$((W / 3))x$((H / 3))+0+0" "$t/c.png"
		magick "$t/c.png" -gravity center -extent "${W}x${H}" "$final" ;;
	movie_mp4)
		animate "$src" "" "${fl[@]}"
		if [ "$(ffprobe -v error -select_streams v -show_entries stream=width,height -of csv=s=x:p=0 "$MP4")" = "$size" ]; then
			cp "$MP4" "$final"
		else
			ffmpeg -y -loglevel error -i "$MP4" -vf "scale=$W:$H:flags=lanczos" -c:v "$(mp4codec)" -b:v 8M -pix_fmt yuv420p "$final"
		fi ;;
	movie_frame)
		animate "$src" "" "${fl[@]}"
		fill "$FRAMES/$(printf 'frame_%04d.png' "${param#frame=}")" "$final" "$W" "$H" ;;
	movie_still)
		local sec=${param#t=} gpu=()
		[ $GPU = 1 ] && gpu=(--gpu)
		[ -f "$STAGE/$src" ] || { echo "MISSING SCENE $src"; return 3; }
		"$STAGE/movie.py" "$STAGE/$src" --still "$sec" --out "$t/m.mp4" "${gpu[@]}" "${fl[@]}"
		cp "$t"/m_t*.png "$final" ;;
	showcase)
		animate "$src" "" "${fl[@]}"
		local enc=$STAGE/movies/showcase
		if [ ! -e "$enc.done" ]; then
			# the webp over 10 MB fails the script but leaves both files
			"$STAGE/tools/showcase_encode.sh" "$FRAMES" "$enc"
			touch "$enc.done"
		fi
		case $param in mp4) cp "${enc}_1080p.mp4" "$final" ;; webp) cp "${enc}_720p.webp" "$final" ;; esac ;;
	texfilter_still)
		shoot "$src" $((W / 2)) "" - "$t/off.png" --texture-filter off
		shoot "$src" $((W / 2)) "" - "$t/on.png"
		magick "$t/off.png" "$t/on.png" +append "$final" ;;
	texfilter_gif|texfilter_mp4|texfilter_zoom)
		local off on
		animate "$src" _off --texture-filter off; off=$FRAMES
		animate "$src" ""; on=$FRAMES
		local i=0 f b
		if [ $recipe = texfilter_zoom ]; then
			FRAMES=$on; local all=("$on"/frame_*.png); f=${all[${#all[@]} / 2]}; b=$off/$(basename "$f")
			# the middle of the lower half, where the far texture is minified; 2x, unsmoothed
			for side in "$b:$t/a.png" "$f:$t/b.png"; do
				magick "${side%%:*}" -gravity center -crop 47%x46%+0+0 +repage -filter point -resize "$((W / 2))x$H!" "${side#*:}"
			done
			magick "$t/a.png" "$t/b.png" +append "$final"
		else
			FRAMES=$on
			while IFS= read -r f; do
				b=$off/$(basename "$f")
				magick \( "$b" -resize "$((W / 2))x$H!" \) \( "$f" -resize "$((W / 2))x$H!" \) +append "$t/$(printf 'g_%04d.png' $i)"
				i=$((i + 1))
			done < <(if [ $recipe = texfilter_gif ]; then pick "${param#frames=}"; else printf '%s\n' "$on"/frame_*.png; fi)
			if [ $recipe = texfilter_gif ]; then togif "$t" "$W" "$H" "$final"
			else ffmpeg -y -loglevel error -framerate 24 -i "$t/g_%04d.png" -c:v "$(mp4codec)" -b:v 8M -pix_fmt yuv420p "$final"; fi
		fi ;;
	gpu_sheet)
		local scenes=() s
		for s in $src; do scenes+=("$STAGE/$s"); done
		MRAY=$STAGE/mray CPU_FLAGS=--rr-cpu "$STAGE/tools/gpu-sheet.sh" "$t/gs" "${scenes[@]}"
		magick "$t/gs/sheet.png" -resize "${W}x${H}" -background '#222' -gravity center -extent "${W}x${H}" "$final" ;;
	walker_gpu_sheet)
		local k scenes=() name
		[ -f "$STAGE/$src" ] || { echo "MISSING SCENE $src"; return 3; }
		for k in $(tr , ' ' <<<"${param#frames=}"); do
			name=frame_$(printf %04d "$k")
			python3 "$STAGE/movie_real.py" "$STAGE/$src" --cwd "$STAGE/walker" --keep-ray \
				--still "$(awk -v k="$k" 'BEGIN{printf "%.6f", k/24}')" --out "$t/$name.mp4"
			cp "$t/$name"_t*.ray "$STAGE/walker/$name.ray"
			scenes+=("$STAGE/walker/$name.ray")
		done
		MRAY=$STAGE/mray CPU_FLAGS=--rr-cpu "$STAGE/tools/gpu-sheet.sh" "$t/gs" "${scenes[@]}"
		magick "$t/gs/sheet.png" -resize "${W}x${H}" -background '#222' -gravity center -extent "${W}x${H}" "$final" ;;
	blender_bridge)
		local pct=100 spp=64 width=960
		[ $CHECK = 1 ] && pct=17 spp=4 width=160
		$BLENDER -b "$STAGE/$src" --python-expr "import bpy; s = bpy.context.scene; s.render.resolution_percentage = $pct; s.cycles.samples = $spp" \
			-o "$t/cycles_" -F PNG -f 1
		$BLENDER -b "$STAGE/$src" --python "$STAGE/tools/blender/export_verdigray.py" -- "$t/room" --width "$width"
		(cd "$t/room" && "$STAGE/mray" < scene.ray) | magick - -flip "$t/mray.png"
		local side
		for side in "cycles_0001:Blender Cycles" "mray:Verdigray (export_verdigray.py + mray)"; do
			magick "$t/${side%%:*}.png" -resize 960x640! -background white -fill black -pointsize 24 \
				-gravity north -splice 0x40 -annotate +0+7 "${side#*:}" "$t/${side%%:*}_l.png"
		done
		magick "$t/cycles_0001_l.png" \( -size 8x680 xc:white \) "$t/mray_l.png" +append "$final" ;;
	crop)
		case $param in
			fill) fill "$OUT/$src" "$final" "$W" "$H" ;;
			sphere) magick "$OUT/$src" -fuzz 3% -trim +repage -resize "$((W - 40))x$((H - 40))" -background white -gravity center -extent "${W}x${H}" "$final" ;;
			*) magick "$OUT/$src" -crop "$param" +repage -filter point -resize "${W}x${H}!" "$final" ;;
		esac ;;
	collage)
		local s i=0 panels=() n
		n=$(wc -w <<<"$src")
		for s in $src; do
			i=$((i + 1))
			fill "$OUT/$s" "$t/c$i.png" $((W / n)) "$H"
			panels+=("$t/c$i.png")
		done
		magick "${panels[@]}" +append "$final" ;;
	*)
		echo "unknown recipe $recipe"; return 2 ;;
	esac
	[ -s "$final" ]
}

# ---- run ----------------------------------------------------------------------------------
dims(){
	case $1 in
		*.mp4) ffprobe -v error -select_streams v -show_entries stream=width,height -of csv=s=x:p=0 "$1" ;;
		*) identify -format '%wx%h\n' "$1[0]" ;;
	esac 2>/dev/null | head -1
}

one(){	# one OUT: its sources first, then itself
	local out=$1 recipe src dep
	[ -s "$OUT/$out" ] && return 0
	recipe=$(field "$out" 3); src=$(field "$out" 4)
	case $recipe in
		copy) case $src in stage:out/cheetah-hero.png) [ -s "$STAGE/out/cheetah-hero.png" ] || { rm -f "$OUT/notes/cheetah.png"; one notes/cheetah.png; } ;; *) one "$src" ;; esac ;;
		captioned|crop|collage) for dep in $src; do one "$dep"; done ;;
	esac
	local log=$OUT/logs/${out//\//_}.log t t0 rc secs status got
	t=$(mktemp -d "$OUT/.tmp/XXXXXX")
	t0=$(date +%s)
	echo "rerender: $out"
	export RR_ENTRY=$out
	( set -eo pipefail; entry "$out" "$t" ) > "$log" 2>&1
	rc=$?
	secs=$(($(date +%s) - t0))
	got=-
	if [ $rc = 0 ]; then
		mkdir -p "$(dirname "$OUT/$out")"
		mv "$t/final.${out##*.}" "$OUT/$out"
		status=ok got=$(dims "$OUT/$out")
	elif grep -q '^MISSING SCENE' "$log"; then status=missing
	else status=fail; echo "rerender: FAILED $out (see $log)"; fi
	printf '%s\t%s\t%ss\t%s\t%s\n' "$out" $status $secs "${got:--}" "$(field "$out" 2)" >> "$OUT/results.tsv"
	rm -rf "$t"
}

mapfile -t ALL < <(awk -F'\t' '!/^#/ && NF>1 {print $1}' "$MANIFEST")
for out in "${ALL[@]}"; do
	[ -z "$ONLY" ] || [[ $out =~ $ONLY ]] || continue
	one "$out"
done

# the last result of every entry
awk -F'\t' '{s[$1]=$2} END {for (k in s) c[s[k]]++; for (k in c) printf "%s %d  ", k, c[k]; print ""}' "$OUT/results.tsv" 2>/dev/null

if [ $CHECK = 1 ]; then
	rm -rf "$OUT/.thumbs"; mkdir -p "$OUT/.thumbs"
	i=0 args=()
	for out in "${ALL[@]}"; do
		i=$((i + 1)); th=$OUT/.thumbs/$(printf %03d $i).png
		if [ -s "$OUT/$out" ]; then
			case $out in
				*.mp4) ffmpeg -y -loglevel error -i "$OUT/$out" -frames:v 1 -vf 'scale=160:-2' "$th" ;;
				*) magick "$OUT/$out[0]" -thumbnail 160x160 "$th" ;;
			esac
		fi
		[ -s "$th" ] || magick -size 160x120 xc:'#800' -fill white -gravity center -annotate +0+0 MISSING "$th"
		name=${out##*/}
		args+=(-label "$name" "$th")
	done
	magick montage "${args[@]}" -tile 10x -geometry 160x160+4+4 -pointsize 10 -background '#222' -fill '#eee' "$OUT/contact.png"
	echo "rerender: contact sheet $OUT/contact.png"
fi
