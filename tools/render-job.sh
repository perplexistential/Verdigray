#!/bin/sh
# One movie render on a render host, logging to ~/render.log (see docs/render-hosts.md).
#   render-job.sh scenes/x.ray [movie.py flags]
# Runs in the foreground: whoever launches it has to detach it.
# RENDER_AFTER, if set, is a shell command run after a movie that succeeded (encodes), logged the same way.
# Under WSL it keeps the PC awake while it runs: a PowerShell process asks Windows not to sleep
# (SetThreadExecutionState, a request that ends with that process; no power setting is changed).
cd "${VERDIGRAY:-/root/Verdigray}" || exit 1

PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
# Reads stdin to its end, so it exits when the render's end of the pipe closes, however the job ends.
keep_awake() {
  if [ -x "$PS" ]; then
    # 2147483649 = ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    code='Add-Type -Namespace K -Name P -MemberDefinition "[DllImport(""kernel32.dll"")] public static extern uint SetThreadExecutionState(uint f);"
$r = [K.P]::SetThreadExecutionState([uint32]2147483649)
Write-Output "keep-awake: SetThreadExecutionState returned $r (0 = refused)"
$null = [Console]::In.ReadToEnd()'
    "$PS" -NoProfile -NonInteractive -EncodedCommand "$(printf '%s' "$code" | iconv -f UTF-8 -t UTF-16LE | base64 -w0)"
  else
    cat
  fi > "$HOME/keep-awake.log" 2>&1
}

rcfile=$(mktemp) || exit 1
{
  ./movie.py "$@" > "$HOME/render.log" 2>&1
  r=$?
  if [ "$r" -eq 0 ] && [ -n "$RENDER_AFTER" ]; then sh -c "$RENDER_AFTER" >> "$HOME/render.log" 2>&1; r=$?; fi
  echo "$r" > "$rcfile"
} | keep_awake
rc=$(cat "$rcfile"); rm -f "$rcfile"
rc=${rc:-1}
echo "render-job: movie.py exit $rc" >> "$HOME/render.log"
exit "$rc"
