#!/usr/bin/env bash
cd "$(dirname "$0")/.."
GPU=1 LOG=out/v0_real/logs/build_scene.log ./run.sh build_scene.py --version v0_real
GPU=1 TIMEOUT=5400 LOG=out/v0_real/logs/dev1.log ./run.sh expert.py --version v0_real --render 0 --seeds 0 0
