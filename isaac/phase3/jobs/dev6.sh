#!/usr/bin/env bash
# dev6 (12-08): grasp raised until the closed fingertips clear the head block by 2 mm (--tip_clearance_mm 2), close gate
# (table > 30 N, close->gate > 5 mm / 5 deg), lock support = 1 s mean after the back-out (0.75-1.5 x m g).
# Physics only on GPU 1: seeds 0-5, then the forced-error exit test.
cd "$(dirname "$0")/../../phase2"
rm -rf out/v0_real/dev6_episodes out/v0_real/dev6_forced
GPU=1 TIMEOUT=7200 LOG=out/v0_real/logs/dev6.log ./run.sh expert.py --version v0_real --render 0 --seeds 0 1 2 3 4 5 --tip_clearance_mm 2 --out out/v0_real/dev6_episodes
echo "dev6 run.sh exit $? (expect 0)"
GPU=1 TIMEOUT=900 LOG=out/v0_real/logs/dev6_forced.log ./run.sh expert.py --version v0_real --render 0 --seeds 99 --force_error --out out/v0_real/dev6_forced
echo "forced-error run.sh exit $? (expect 1)"
