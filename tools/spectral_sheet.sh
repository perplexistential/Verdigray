#!/bin/sh
# Render the spectral demo panels (scenes/make_spectral.py) into one labelled, timed sheet, docs/notes/spectral.png:
# four rows, one per effect: fluorescence (ordinary light | blacklight) | four lamps on one still life | two metamers under
# daylight, tungsten, sodium | water tank, didymium glass under three lamps, four paints. Needs magick.
# --draft: laptop settings (320 px, n 4) written to ~/renders/mrt-57-spectral/sheet-draft.png instead.
#   tools/spectral_sheet.sh [threads] [--draft]
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
make >/dev/null
threads=""
draft=""
for a in "$@"; do case "$a" in --draft) draft=--draft ;; *) threads=$a ;; esac; done
python3 scenes/make_spectral.py $draft >/dev/null
if [ -n "$draft" ]; then out=$HOME/renders/mrt-57-spectral/sheet-draft.png; tmp=$HOME/renders/mrt-57-spectral/panels; else out=docs/notes/spectral.png; tmp=$(mktemp -d); fi
mkdir -p "$tmp" "$(dirname "$out")"
panel() {	# scene (without spectral_ and .ray), label
	if [ -z "$SPECTRAL_REUSE" ]; then	# SPECTRAL_REUSE=1: only rebuild the sheet from the panels already rendered
		t0=$(date +%s.%N)
		MRAY_FLAGS="--sampling fixed" ./render.sh "scenes/spectral_$1.ray" "$tmp/$1.png" $threads >/dev/null 2>"$tmp/$1.log"
		printf '%.0f' "$(echo "$(date +%s.%N) - $t0" | bc)" >"$tmp/$1.secs"
	fi
	secs=$(cat "$tmp/$1.secs")
	echo "$1: render $secs s"
	args="$args -label \"$2\n$secs s\" $tmp/$1.png"
}
row() {	# heading, columns (the panels are in $args)
	eval magick montage $args -tile "$2"x1 -geometry +4+4 -pointsize 13 -background white "$tmp/row$3.png"
	magick "$tmp/row$3.png" -background white -gravity northwest -splice 0x34 -pointsize 22 -annotate +6+4 "$1" "$tmp/row$3.png"
	args=""
}
args=""
panel fluor_day "daylight: pale dyes, grey rock"
panel fluor_uv "blacklight: dyes glow, ink stays dark"
row "1. Fluorescence: daylight | blacklight" 2 1
panel lamp_daylight "daylight"
panel lamp_candle "candle: warm"
panel lamp_sodium "sodium: every hue one orange"
panel lamp_fluorescent "fluorescent: greenish"
row "2. Lamps with real spectra: one still life, equal brightness, four lamps" 4 2
panel meta_daylight "daylight: A = B"
panel meta_incandescent "tungsten: A greener, B pinker"
panel meta_sodium "sodium: A ~5x brighter than B"
row "3. Metamerism: swatches A (left) and B (right), same grey in daylight" 3 3
panel water "water, 8 m/unit: blue-green"
panel didy_daylight "didymium, daylight: faint lavender"
panel didy_incandescent "didymium, tungsten"
panel didy_sodium "didymium, sodium: near black (it eats 589 nm)"
panel paints "L to R: blue, yellow, mixed as paint\\n(green), RGB average (beige)"
row "4. Absorption by wavelength, and mixing paints" 5 4
magick "$tmp/row1.png" "$tmp/row2.png" "$tmp/row3.png" "$tmp/row4.png" -background white -gravity northwest -append "$out"
echo "wrote $out"
[ -n "$draft" ] || rm -rf "$tmp"
