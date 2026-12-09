#!/usr/bin/env bash
# g1_gate (12-08): G1 open-loop replay on gate20 seeds 1000-1009 (final expert, new success rule incl. the post-release
# turn and the 5 N pull), action = qpos 3 kept frames ahead (owner) and = next kept qpos (coordinator), GPU 1.
cd "$(dirname "$0")/.."
eps=$(ls -d ${D:-out/v0_real/gate20}/seg_train_s00100[0-9]); set -- $eps
for k in 3 1; do
  pids=""; i=0
  for grp in "$1 $2 $3" "$4 $5 $6" "$7 $8" "$9 ${10}"; do
    GPU=1 NOWAIT=1 TIMEOUT=3600 LOG=out/v0_real/logs/$(basename ${D:-gate20})_g1_k${k}_p$i.log ./run3.sh rollout.py --render 0 --ahead $k --episodes $grp --out ${D:-out/v0_real/gate20}_g1_k$k/p$i &
    pids="$pids $!"; i=$((i + 1)); sleep 5
  done
  wait $pids; echo "g1 ahead $k done $(date +%T)"
done
