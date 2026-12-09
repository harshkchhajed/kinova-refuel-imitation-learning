#!/usr/bin/env bash
# dev1 (12-08): build the phase 3 copy of the v0_real scene, then segment mode physics-only on GPU 1:
# seed 0 mode zero (phase 2 nominal start, no randomization), then seeds 1-3 mode train (every axis randomized).
cd "$(dirname "$0")/.."
GPU=1 LOG=out/v0_real/logs/build_scene.log ./run3.sh build_scene.py --version v0_real; echo "build exit $?"
GPU=1 TIMEOUT=3600 LOG=out/v0_real/logs/dev1_zero.log ./run3.sh segment.py --render 0 --mode zero --seeds 0 --out out/v0_real/dev1
echo "dev1 zero exit $?"
GPU=1 TIMEOUT=5400 LOG=out/v0_real/logs/dev1_train.log ./run3.sh segment.py --render 0 --mode train --seeds 1 2 3 --out out/v0_real/dev1
echo "dev1 train exit $?"
