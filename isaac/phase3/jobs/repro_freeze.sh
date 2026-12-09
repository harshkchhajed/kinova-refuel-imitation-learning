#!/usr/bin/env bash
# repro_freeze (12-08): try to reproduce smoke run 1 (frozen arm in the renders): start 3 extra physics processes on
# GPU 1 (8 heavy processes with stage A) and, at the same moment, a 5-episode replay render with the arm checks.
cd "$(dirname "$0")/.."
rm -rf out/v0_real/repro_phys out/v0_real/repro_render
for s in 9990 9991 9992; do
  GPU=1 NOWAIT=1 TIMEOUT=3600 LOG=out/v0_real/logs/repro_phys_$s.log ./run3.sh segment.py --render 0 --mode train --seeds $s --out out/v0_real/repro_phys &
done
eps=""; for s in 1000 1001 1004 1005 1006; do eps="$eps out/v0_real/gate20b/seg_train_s00$s"; done
GPU=2 NOWAIT=1 TIMEOUT=3600 LOG=out/v0_real/logs/repro_render.log ./run3.sh render_replay.py --render 1 --lagtest --looks 0 --episodes $eps --match out/v0_real/gate_live --out out/v0_real/repro_render
echo "render exit $?"; wait
grep -hE "\[armcheck\]|\[match\]|SUSPECT|\[replay\] done" out/v0_real/logs/repro_render.log
echo "repro done $(date +%T)"
