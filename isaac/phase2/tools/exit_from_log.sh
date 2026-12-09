#!/usr/bin/env bash
# exit_from_log.sh LOG PY_EXIT -> prints and returns the run's exit code. Kit swallows Python exceptions and exits 0
# (dev3 12-08: a FileExistsError traceback, then 'exit 0'), so: '[expert] exit_code N' wins if present; else any
# Python 'Traceback' in the log = 1; else the process exit code.
LOG=$1; PY=${2:-0}
code=$(grep -o '\[expert\] exit_code [0-9]*' "$LOG" | tail -1 | awk '{print $3}')
if [ -z "$code" ]; then
  if grep -q 'Traceback (most recent call last)' "$LOG"; then code=1; else code=$PY; fi
fi
[ "$PY" != 0 ] && [ "$code" = 0 ] && code=$PY        # timeout (124) or a crash of the process itself
echo "$code"; exit "$code"
