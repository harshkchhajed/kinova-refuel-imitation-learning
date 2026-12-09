#!/usr/bin/env bash
# dev5 (12-08): insert compliance (per-physics-step 12 N guard, command reset at contact, effort caps x0.3 in insert),
# grasp-point in-hand gates (2 mm / 3 deg), close->gate window logged, robot-link contact filters, 1.5 mm lift while
# closing. Physics only on GPU 1: seeds 0 0 1 2 3 (s000, s000_r1 determinism), then the forced-error exit test.
cd "$(dirname "$0")/../../phase2"
rm -rf out/v0_real/dev5_episodes out/v0_real/dev5_forced
GPU=1 TIMEOUT=5400 LOG=out/v0_real/logs/dev5.log ./run.sh expert.py --version v0_real --render 0 --seeds 0 0 1 2 3 --out out/v0_real/dev5_episodes
echo "dev5 run.sh exit $? (expect 0)"
GPU=1 TIMEOUT=900 LOG=out/v0_real/logs/dev5_forced.log ./run.sh expert.py --version v0_real --render 0 --seeds 99 --force_error --out out/v0_real/dev5_forced
echo "forced-error run.sh exit $? (expect 1)"
