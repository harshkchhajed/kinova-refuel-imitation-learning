#!/usr/bin/env bash
# g1c (12-09, REVIEW_dataset_train_plan G1c): runner smoke, EXPERT actions (recorded training actions, 3 ahead) of
# 3 val seeds of stage A fed through policy_run.py, live rendering, --lagtest, GPU 2, one process. Pass: 3/3 locks, lag 0.
cd "$(dirname "$0")/.."
rm -rf out/v0_real/g1c
GPU=2 TIMEOUT=3600 LOG=out/v0_real/logs/g1c.log ./run3.sh policy_run.py --render 1 --lagtest --source expert \
  --expert_dir out/v0_real/batch/A --seeds 2000 2010 2020 --out out/v0_real/g1c
echo "g1c exit $?"; grep -hE "\[lagtest\]|\[policy_run\] locks" out/v0_real/logs/g1c.log | cut -c1-200
echo "g1c done $(date +%T)"
