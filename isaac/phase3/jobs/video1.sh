#!/usr/bin/env bash
# demo video of dev4 s000 (the 193 N case), kinematic replay rendered on GPU 2 (RTX 3090)
cd "$(dirname "$0")/../../phase2"
GPU=2 TIMEOUT=2400 LOG=out/v0_real/logs/video1.log ./run.sh tools/replay_video.py --episodes out/v0_real/dev_episodes/isaac_v0_real_s000
echo "video1 run.sh exit $?"
