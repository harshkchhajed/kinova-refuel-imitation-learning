#!/usr/bin/env bash
# gate20 (12-08, phase 2 review condition): 20 segment episodes with start errors, train mode, final expert, physics
# only on GPU 1, 4 processes x 5 seeds. Pass: >= 16 success, >= 6 with wall contact, no force over 25 N in any step.
cd "$(dirname "$0")/.."
pids=""
for p in 0 1 2 3; do
  S=$(seq $((1000 + 5 * p)) $((1004 + 5 * p)) | tr '\n' ' ')
  GPU=1 NOWAIT=1 TIMEOUT=5400 LOG=out/v0_real/logs/$(basename ${OUT:-gate20})_p$p.log ./run3.sh segment.py --render 0 --mode train --seeds $S --out ${OUT:-out/v0_real/gate20} &
  pids="$pids $!"; sleep 5
done
wait $pids; echo "gate20 done $(date +%T)"
