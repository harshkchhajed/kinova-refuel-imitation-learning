#!/usr/bin/env bash
# dev4 (12-08, after the 0 N investigation + pose-estimate bias), physics only on GPU 1:
#   seeds 0 0 1 2 3 -> s000, s000_r1 (determinism: same seed, same bias), s001..s003 (different biases),
#   then the exit-code test (--force_error: run.sh must exit 1).
cd "$(dirname "$0")/../../phase2"
rm -rf out/v0_real/dev_episodes out/v0_real/dev_forced
GPU=1 TIMEOUT=5400 LOG=out/v0_real/logs/dev4.log ./run.sh expert.py --version v0_real --render 0 --seeds 0 0 1 2 3
echo "dev4 run.sh exit $? (expect 0)"
GPU=1 TIMEOUT=900 LOG=out/v0_real/logs/dev4_forced.log ./run.sh expert.py --version v0_real --render 0 --seeds 99 --force_error --out out/v0_real/dev_forced
echo "forced-error run.sh exit $? (expect 1)"
