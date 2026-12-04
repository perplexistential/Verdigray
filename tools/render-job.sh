#!/bin/sh
# One movie render on a render host, logging to ~/render.log (see docs/render-hosts.md).
#   render-job.sh scenes/x.ray [movie.py flags]
# Runs in the foreground: whoever launches it has to detach it.
cd "${VERDIGRAY:-/root/Verdigray}" || exit 1
./movie.py "$@" > "$HOME/render.log" 2>&1
rc=$?
echo "render-job: movie.py exit $rc" >> "$HOME/render.log"
exit $rc
