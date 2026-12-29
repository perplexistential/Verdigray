#!/bin/sh
# The traced-vs-image-space boards (mrt-83, mrt-85): for each camera effect, the old image-space
# option (left: the pinhole plus that one word, applied to the finished picture) beside the
# traced camera that produces it in the ray tracer (right), same scene (lens_wine plus one
# bright tiny lamp, scenes/make_physical_camera.py --effects) and the same view, with each
# render's wall time under it. (The glare stars are the exception: the traced camera twice, without and
# with the diffraction.) One render per panel; the traced dgauss50 f/2 render serves
# the CA, vignette and bokeh boards, since the glass makes all three at once.
#   tools/physical_camera_sheet.sh [outdir] [xres] [n] [threads]
# The traced camera follows four wavelengths per ray (hero-wavelength sampling, mrt-85).
# Needs magick. Writes OUTDIR/sheet.png (default ~/renders/physical-camera) and the panels.
# COMPOSE=1: no renders, the sheet again from the panels and OUTDIR/times.txt.
set -e
export LC_ALL=C
command -v bc >/dev/null || { echo "physical_camera_sheet: needs bc" >&2; exit 1; }
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
out=${1:-$HOME/renders/physical-camera}
xres=${2:-640}
n=${3:-5}
threads=$4
mkdir -p "$out"
[ "${COMPOSE:-0}" = 1 ] || { python3 scenes/make_physical_camera.py --effects "$out" "$xres" "$n";  rm -f "$out/times.txt"; }
render() {	# name
	if [ "${COMPOSE:-0}" = 1 ]; then
		eval "t_$1=$(awk -v n="$1" '$1 == n { print $2 }' "$out/times.txt")";  return
	fi
	t0=$(date +%s.%N)
	rm -f "$out/$1.png" "$out/$1.ppm"
	# the picture to a file first, so a failed mray stops the sheet (sh has no pipefail)
	if ! (cd scenes && ../mray ${threads:+--threads $threads} --sampling fixed < "$out/$1.ray" \
			>"$out/$1.ppm" 2>"$out/$1.log"); then
		echo "$1: mray failed, see $out/$1.log" >&2; exit 1
	fi
	if grep -qi "error\|warning" "$out/$1.log"; then
		echo "$1: mray complained:" >&2; grep -i "error\|warning" "$out/$1.log" >&2; exit 1
	fi
	magick "$out/$1.ppm" -flip "$out/$1.png" && rm -f "$out/$1.ppm"
	secs=$(printf '%.1f' "$(echo "$(date +%s.%N) - $t0" | bc)")
	echo "$1: $secs s"
	echo "$1 $secs" >> "$out/times.txt"
	eval "t_$1=$secs"
}
for s in ca_image vignette_image bokeh_image grain_image lens_traced stars_traced grain_traced; do
	render $s
done
w=$xres; h=$(magick identify -format %h "$out/lens_traced.png")
# crops, enlarged 4x without smoothing to the panel size: a quarter-width window
cw=$((w / 4)); ch=$((h / 4))
crop() {	# src, x, y, dst
	magick "$out/$1.png" -crop ${cw}x${ch}+$2+$3 +repage -filter point -resize ${w}x${h}! "$out/$4.png"
}
crop ca_image 0 0 ca_image_crop;          crop lens_traced 0 0 ca_traced_crop
crop bokeh_image $((w / 4)) 0 bokeh_image_crop;  crop lens_traced $((w / 4)) 0 bokeh_traced_crop
crop grain_image $((w * 3 / 8)) $((h * 3 / 8)) grain_image_crop
crop grain_traced $((w * 3 / 8)) $((h * 3 / 8)) grain_traced_crop
row() {	# file, title, left, left label, right, right label
	magick montage -pointsize 18 -background white -geometry +6+6 -tile 2x \
		-label "$4" "$out/$3.png" -label "$6" "$out/$5.png" "$out/row_$1.png"
	magick "$out/row_$1.png" -gravity north -background white -pointsize 24 -splice 0x34 \
		-annotate +0+4 "$2" "$out/row_$1.png"
}
row 1 "Chromatic aberration (top-left corner, 4x)" \
	ca_image_crop "image-space: chromatic_aberration 0.004 (lateral only): ${t_ca_image} s" \
	ca_traced_crop "traced: dgauss50 f/2 glass, 4 wavelengths per ray, lateral + longitudinal: ${t_lens_traced} s"
row 2 "Glare stars around the bright lamp" \
	lens_traced "traced: dgauss50 f/2, without the diffraction: ${t_lens_traced} s" \
	stars_traced "traced: dgauss50 f/16, Fraunhofer PSF, lamps sampled through it: ${t_stars_traced} s"
row 3 "Vignette" \
	vignette_image "image-space: vignette 0.55 (artistic falloff formula): ${t_vignette_image} s" \
	lens_traced "traced: dgauss50 f/2, optical vignetting from the glass: ${t_lens_traced} s (same render)"
row 4 "Bokeh (4x)" \
	bokeh_image_crop "approximation: thin lens, 6 blades, bokeh_cat_eye 0.35: ${t_bokeh_image} s" \
	bokeh_traced_crop "traced: dgauss50 f/2, cat's eye from the lens barrel: ${t_lens_traced} s (same render)"
row 5 "Film grain (centre, 4x)" \
	grain_image_crop "image-space: film_grain 0.017 1.6 (after the tone map): ${t_grain_image} s" \
	grain_traced_crop "film_grains 0.1 0.3: grains exposed in the film (one-hit), scanned: ${t_grain_traced} s"
magick "$out/row_1.png" "$out/row_2.png" "$out/row_3.png" "$out/row_4.png" "$out/row_5.png" -append \
	-gravity north -background white -pointsize 28 -splice 0x44 \
	-annotate +0+6 "Verdigray: image-space (left) vs traced (right; stars: without vs with diffraction), ${xres} px, $((n * n)) spp fixed, $(nproc) cpus" \
	+repage "$out/sheet.png"
echo "wrote $out/sheet.png"
