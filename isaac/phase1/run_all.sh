#!/usr/bin/env bash
# Build + check everything. Per version: build, physics_check, insertion_check (axis; all cases on v0), render_check
# (unless SKIP_RENDER=1); v0 also push_check at dy 0/6/10 mm. Each run logs to its own file in out/<version>/logs/.
# Usage: [GPU=1] [SKIP_RENDER=1] ./run_all.sh [versions...]   (default: v0_real + every versions/*.yaml)
cd "$(dirname "$0")"
V="$*"
[ -z "$V" ] && V="v0_real $(ls versions | sed 's/\.yaml$//' | tr '\n' ' ')"
for v in $V; do
  L=out/$v/logs; mkdir -p $L
  LOG=$L/build_scene.log ./run.sh build_scene.py --version $v
  LOG=$L/physics_check.log ./run.sh physics_check.py --version $v
  if [ "$v" = "v0_real" ]; then cases=all; else cases=axis; fi
  LOG=$L/insertion_check_$cases.log ./run.sh insertion_check.py --version $v --cases $cases
  if [ "$v" = "v0_real" ]; then
    for dy in 0 6 10; do LOG=$L/push_dy$dy.log ./run.sh push_check.py --version $v --dy_mm $dy; done
  fi
  [ -z "$SKIP_RENDER" ] && LOG=$L/render_check.log ./run.sh render_check.py --version $v
  echo "$(date +%T) $v done" >> out/run_all.log
done
echo "$(date +%T) ALL DONE" >> out/run_all.log
