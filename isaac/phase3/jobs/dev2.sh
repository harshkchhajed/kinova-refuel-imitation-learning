#!/usr/bin/env bash
# dev2 (12-08): lock with a 1 mm axial back-off (seed 711 turned only 18 deg: the 12 N guard froze the lock ticks).
# Physics only, GPU 1, 4 processes in parallel: 711 (the failure), 708, 1, 2.
cd "$(dirname "$0")/.."
pids=""
for s in 711 708 1 2; do
  GPU=1 NOWAIT=1 TIMEOUT=3600 LOG=out/v0_real/logs/dev2_s$s.log ./run3.sh segment.py --render 0 --mode train --seeds $s --out out/v0_real/dev2 &
  pids="$pids $!"; sleep 5
done
wait $pids; echo "dev2 done"
