#!/usr/bin/env bash
# g1_10 (12-08): G1 on 10 episodes with the final expert (lock back-off): physics-only seeds 4-9 (3 processes) next to
# dev2 (711, 708, 1, 2), then rollout.py on all 10 in 4 parallel processes. GPU 1.
cd "$(dirname "$0")/.."
D=out/v0_real/dev2; pids=""
for s in "4 5" "6 7" "8 9"; do
  GPU=1 NOWAIT=1 TIMEOUT=3600 LOG=out/v0_real/logs/g1_10_rec_$(echo $s | tr ' ' _).log ./run3.sh segment.py --render 0 --mode train --seeds $s --out $D &
  pids="$pids $!"; sleep 5
done
wait $pids; echo "recorded $(date +%T)"
eps=$(ls -d $D/seg_* | grep -v partial); set -- $eps; pids=""; i=0
for grp in "$1 $2 $3" "$4 $5 $6" "$7 $8" "$9 ${10}"; do
  GPU=1 NOWAIT=1 TIMEOUT=3600 LOG=out/v0_real/logs/g1_10_roll$i.log ./run3.sh rollout.py --render 0 --episodes $grp --out out/v0_real/g1_10/p$i &
  pids="$pids $!"; i=$((i + 1)); sleep 5
done
wait $pids; echo "g1_10 done $(date +%T)"
grep -h "\[rollout\] {" out/v0_real/logs/g1_10_roll*.log | grep -o '"episode": "[^"]*"\|"lock": [a-z]*'
