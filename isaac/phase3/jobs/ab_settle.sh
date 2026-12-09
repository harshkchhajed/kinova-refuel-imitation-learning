#!/usr/bin/env bash
# ab_settle (12-08 dev): smoke failed the live match (arm not posed in ext). Render gate20b s1001 look 0 twice, with and
# without the frame-0 settle, and compare wrist and ext with gate_live frame by frame.
cd "$(dirname "$0")/.."
E=out/v0_real/gate20b/seg_train_s001001
for v in settle nosettle; do
  rm -rf out/v0_real/ab_$v
  if [ $v = nosettle ]; then export P3_NO_SETTLE=1; fi
  GPU=2 TIMEOUT=1800 LOG=out/v0_real/logs/ab_$v.log ./run3.sh render_replay.py --render 1 --lagtest --looks 0 --episodes $E --match out/v0_real/gate_live --out out/v0_real/ab_$v
  grep -h "\[match\]" out/v0_real/logs/ab_$v.log
done
echo "ab done $(date +%T)"
