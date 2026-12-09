#!/usr/bin/env bash
# g1_dev (12-08): open-loop action replay (rollout.py, trimmed training actions) of the dev1 episodes, physics only, GPU 1.
cd "$(dirname "$0")/.."
eps=$(ls -d out/v0_real/dev1/seg_* | grep -v partial)
GPU=1 TIMEOUT=5400 LOG=out/v0_real/logs/g1_dev.log ./run3.sh rollout.py --render 0 --episodes $eps --out out/v0_real/g1_dev
echo "g1_dev exit $?"
