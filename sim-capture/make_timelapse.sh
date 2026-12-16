#!/bin/bash
# Makes the Zenodo time-lapse of the simulator's viewer from the stills that
# capture3.py saved during a live run (job 2248, 15 Dec 2026, 835 moments).
# Each moment is shown for 1/3 second, so 835 stills give 4 min 38 s.
# The stills are 7680x4320 and are scaled to 1920x1080 (H.264, CRF 20).
#
# Usage: make_timelapse.sh STILLS_DIR VERSION OUT.mp4
#   VERSION is thin, full, or none (the three files capture3.py saves).
#
# Run on 16 Dec 2026 as
#   make_timelapse.sh <scratch>/live2 thin timelapse_2248_thin.mp4
# with ffmpeg 9.0 (Gyan full build, Windows). Output sha256 5ed42efe...
set -euo pipefail
dir=$1; ver=$2; out=$3
list=$(mktemp)
ls "$dir" | grep "_${ver}.jpg$" | sort \
  | awk -v d="$dir" '{printf "file '\''%s/%s'\''\nduration 0.333333\n", d, $0}' > "$list"
ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i "$list" \
  -vf "scale=1920:1080:flags=lanczos,fps=3,format=yuv420p" \
  -c:v libx264 -crf 20 -preset medium -movflags +faststart "$out"
rm -f "$list"
