#!/usr/bin/env bash
# armcheck_test (12-08): render_replay with the arm-render check on 1 gate20b episode, GPU 2.
cd "$(dirname "$0")/.."
rm -rf out/v0_real/armcheck_test
GPU=2 TIMEOUT=1800 LOG=out/v0_real/logs/armcheck_test.log ./run3.sh render_replay.py --render 1 --lagtest --looks 0 --episodes out/v0_real/gate20b/seg_train_s001005 out/v0_real/gate20b/seg_train_s001006 --match out/v0_real/gate_live --out out/v0_real/armcheck_test
echo "exit $?"; grep -hE "\[armcheck\]|\[match\]|\[replay\] done|Traceback" out/v0_real/logs/armcheck_test.log
echo "armcheck_test done $(date +%T)"
