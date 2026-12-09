#!/usr/bin/env bash
# rec10b (12-08, re-record after the lag fix): the 10 recorded v0_real episodes, seeds 0-9, images on GPU 2 (GPU 1 renders black), grasp raised for
# 2 mm fingertip clearance [GEOMETRY-CONSTRAINED], sharp step lag test first (fails the run unless lag 0); 12 physics steps then 3 world.render() per frame (12 physics steps per frame checked). Then the demo videos (prefix rec10b).
# The recorder itself writes out/v0_real/episodes/_videos/<ep>.mp4 (wrist | ext from the JPEGs).
cd "$(dirname "$0")/../../phase2"
rm -rf out/v0_real/episodes      # clean re-record: no crashed or partial folders from earlier attempts
GPU=2 TIMEOUT=10800 LOG=out/v0_real/logs/rec10b.log ./run.sh expert.py --version v0_real --render 1 --lagtest \
  --seeds 0 1 2 3 4 5 6 7 8 9 --tip_clearance_mm 2 --out out/v0_real/episodes
echo "rec10b run.sh exit $? (expect 0)"
bash jobs/videos.sh rec10b out/v0_real/episodes/isaac_*
