#!/bin/bash
# Render the scenes listed in gallery-scenes.txt with default
# settings, write PNGs + index.html contact sheet to renders/<date>/ (on disk, in the repo).
#   ./gallery-render.sh            (or: make gallery-render)
# Env: SCENE_TIMEOUT=seconds per scene (default 600; mray stops its samples at two thirds of it and
#   writes what it has, and the list says which are NOT CLEAN); MRAY_FLAGS=extra mray flags.
cd "$(dirname "$0")" || exit 1
root=$PWD
[ -x ./mray ] || make || exit 1
date=$(date +%F)
out="$root/renders/$date"
mkdir -p "$out" || exit 1
timeout_s=${SCENE_TIMEOUT:-600}
case $timeout_s in *[!0-9]*|'') echo "SCENE_TIMEOUT: whole seconds, not '$timeout_s'" >&2; exit 1;; esac
limit_s=$(( timeout_s * 2 / 3 > 0 ? timeout_s * 2 / 3 : 1 ))

# the curated list: gallery-scenes.txt (one path per line, '#' comments)
mapfile -t scenes < <(sed 's/[[:space:]]*#.*//; /^[[:space:]]*$/d' gallery-scenes.txt)
echo "${#scenes[@]} scenes from gallery-scenes.txt:"; printf '  %s\n' "${scenes[@]}"

rows=""; fails=""; n_ok=0; n_fail=0
for s in "${scenes[@]}"; do
  name=$(echo "${s%.ray}" | tr '/' '_' | sed 's/^scenes_//')
  dir=$(dirname "$s")
  [ -f "$s" ] || { echo "FAIL  $s not found"; n_fail=$((n_fail+1)); fails+="<li><b>$name</b>: file not found</li>"; continue; }
  png="$out/$name.png"; log="$out/$name.log"
  t0=$(date +%s.%N)
  # run from the scene's own directory so relative texture paths resolve
  ( cd "$dir" && timeout "$timeout_s" "$root/mray" --time-limit $limit_s $MRAY_FLAGS < "$(basename "$s")" 2>"$log" | magick - -flip "$png" ) 2>>"$log"
  rc=${PIPESTATUS[0]}
  t1=$(date +%s.%N)
  secs=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')
  reason=""
  if [ "$rc" = 124 ]; then reason="timed out after ${timeout_s}s"
  elif [ "$rc" != 0 ]; then reason="mray exited $rc"
  elif grep -q "Rendering 0x0" "$log"; then reason="spec did not parse (0x0 image): $(grep -iv 'accel\|render' "$log" | head -1)"
  elif [ ! -s "$png" ]; then reason="no image produced"
  fi
  if [ -n "$reason" ]; then
    rm -f "$png"; n_fail=$((n_fail+1))
    printf 'FAIL  %-28s %7ss  %s\n' "$name" "$secs" "$reason"
    fails+="<li><b>$name</b> ($s): $reason</li>"
  else
    n_ok=$((n_ok+1)); size=$(magick identify -format '%wx%h' "$png")
    grep -q "^NOT CLEAN" "$log" && size+=", NOT CLEAN"
    printf 'ok    %-28s %7ss  %s\n' "$name" "$secs" "$size"
    rows+="<figure><a href=\"$name.png\"><img src=\"$name.png\" loading=\"lazy\"></a><figcaption><b>$name</b><br>$size &middot; ${secs}s</figcaption></figure>"
  fi
done

cat > "$out/index.html" <<HTML
<!doctype html><meta charset=utf-8><title>MoRayTracer gallery $date</title>
<style>body{background:#1b1b1b;color:#ddd;font:14px sans-serif;margin:16px}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px}
figure{margin:0;background:#262626;padding:8px}img{width:100%;height:220px;object-fit:contain;background:#000;display:block}
figcaption{margin-top:6px}a{color:#9cf}</style>
<h1>MoRayTracer gallery, $date</h1><p>$n_ok rendered, $n_fail failed. Default settings. Click an image for full size.</p>
<div class=g>$rows</div>
<h2>Failures</h2>$( [ -n "$fails" ] && echo "<ul>$fails</ul>" || echo "<p>none</p>" )
HTML
echo "done: $n_ok ok, $n_fail failed"
echo "contact sheet: $out/index.html"
