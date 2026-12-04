#!/usr/bin/env bash
# Hear a dry recording in a rendered room: convolve it with the room's impulse
# response (mray --impulse-response) using ffmpeg's afir filter.
#
#   tools/auralize.sh DRY.wav IR.wav OUT.wav [GAIN_DB]
#
# The IR is used as written (no auto-gain), so rooms keep their relative loudness:
# a stone hall is louder than a carpeted room at the same distance. GAIN_DB
# (default 0) is applied to the result. Use the same gain for every room you
# compare. The script prints the result's peak and warns if it clips. The output is
# 16-bit PCM WAV at the IR's rate, mono or stereo as the IR is, long enough for
# the whole tail.
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,12p' "$0"; exit 1; }
dry=$1 ir=$2 out=$3 gain=${4:-0}

ch=$(ffprobe -v error -select_streams a:0 -show_entries stream=channels -of csv=p=0 "$ir")
rate=$(ffprobe -v error -select_streams a:0 -show_entries stream=sample_rate -of csv=p=0 "$ir")
len=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$ir")
layout=$([ "$ch" = 2 ] && echo stereo || echo mono)
tmp=$(mktemp --suffix=.wav)
trap 'rm -f "$tmp"' EXIT

ffmpeg -hide_banner -loglevel error -y -i "$dry" -i "$ir" -filter_complex \
  "[0:a]aresample=$rate,aformat=sample_fmts=fltp:channel_layouts=$layout,apad=pad_dur=$len[d];\
   [1:a]aformat=sample_fmts=fltp[h];\
   [d][h]afir=gtype=-1:irnorm=-1,volume=${gain}dB[o]" \
  -map "[o]" -c:a pcm_f32le "$tmp"
# astats, not volumedetect: volumedetect reports at most 0 dB even for float overs
peak=$(ffmpeg -hide_banner -i "$tmp" -af astats=measure_overall=Peak_level:measure_perchannel=none -f null - 2>&1 \
  | sed -n 's/.*Peak level dB: \(.*\)/\1/p' | tail -1)
echo "auralize: $out peak ${peak} dBFS (gain ${gain} dB)"
awk -v p="$peak" 'BEGIN{ exit !(p > 0) }' && echo "auralize: WARNING: clips; lower GAIN_DB by at least ${peak} dB" >&2
ffmpeg -hide_banner -loglevel error -y -i "$tmp" -c:a pcm_s16le "$out"
