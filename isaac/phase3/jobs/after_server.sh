#!/usr/bin/env bash
# after_server (12-08, owner decisions): the order to run once the server is back and the owner says go.
# GPU 1 (physics): gate20 again with the 2 mm/s floor approach + physics randomization + new tag split -> gate20b,
# the held-out seed that hit 30.5 N (heldout_look 902000), then G1 on gate20b (3 ahead and next qpos).
# GPU 2 afterwards, alone: bash jobs/gate_images.sh (uses gate20b).
cd "$(dirname "$0")/.."
bash tools/gpu_free.sh 1
OUT=out/v0_real/gate20b bash jobs/gate20.sh
GPU=1 TIMEOUT=3600 LOG=out/v0_real/logs/recheck_902000.log ./run3.sh segment.py --render 0 --mode heldout_look --prefix eval --seeds 902000 --out out/v0_real/recheck
D=out/v0_real/gate20b bash jobs/g1_gate.sh
python3 tools/gate_report.py out/v0_real/gate20b --json out/v0_real/gate20b/gate_report.json | head -1
python3 tools/gate_report.py out/v0_real/recheck | head -1
echo "after_server done $(date +%T)"
