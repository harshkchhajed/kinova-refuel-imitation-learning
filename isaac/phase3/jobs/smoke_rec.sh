#!/usr/bin/env bash
# smoke run before rec10b: lag test (lag 0 and dt 0.1 or the run fails) + seed 0 for 50 frames with images, GPU 2
cd "$(dirname "$0")/../../phase2"
rm -rf out/v0_real/smoke_episodes
GPU=2 TIMEOUT=1200 LOG=out/v0_real/logs/smoke_rec.log ./run.sh expert.py --version v0_real --render 1 --lagtest \
  --seeds 0 --tip_clearance_mm 2 --max_frames 50 --out out/v0_real/smoke_episodes
echo "smoke_rec run.sh exit $? (expect 0)"
