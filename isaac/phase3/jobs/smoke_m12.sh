#!/usr/bin/env bash
# smoke_m12 (independent review phase 3 M1 + M2): replay-render gate20b seeds 1000 1001 1004 1005 1006 at look 0 (delays 1 0 2 0 0)
# with --lagtest, match against gate_live, then tools/smoke_check.py. GPU 2, one process, waits for a clear GPU 2.
cd "$(dirname "$0")/.."
eps=""; for s in 1000 1001 1004 1005 1006; do eps="$eps out/v0_real/gate20b/seg_train_s00$s"; done
rm -rf out/v0_real/smoke_m12
GPU=2 TIMEOUT=3600 LOG=out/v0_real/logs/smoke_m12.log ./run3.sh render_replay.py --render 1 --lagtest --looks 0 --episodes $eps --match out/v0_real/gate_live --out out/v0_real/smoke_m12
echo "render exit $?"; grep -h "\[lagtest\]" out/v0_real/logs/smoke_m12.log | cut -c1-200
"$ISAAC_ENV/bin/python" tools/smoke_check.py out/v0_real/smoke_m12
echo "smoke done $(date +%T)"
