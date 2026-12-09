#!/usr/bin/env bash
# gate_live2 (12-08): live re-record of seeds 1000 and 1004 after the frame-0 fix (render the start state before
# frame 0), GPU 2, one process; then frame-by-frame wrist comparison with the split renderer (gate_replay L0).
cd "$(dirname "$0")/.."
GPU=2 TIMEOUT=3600 LOG=out/v0_real/logs/gate_live2.log ./run3.sh segment.py --render 1 --lagtest --mode train --seeds 1000 1004 --out out/v0_real/gate_live2
"$ISAAC_ENV/bin/python" - <<PY
import cv2, numpy as np, glob, os
for s in (1000, 1004):
    L = f"out/v0_real/gate_live2/seg_train_s{s:06d}/wrist"; R = f"out/v0_real/gate_replay/seg_train_s{s:06d}_L0/wrist"
    d = [float(np.abs(cv2.imread(os.path.join(L, f)).astype(float) - cv2.imread(os.path.join(R, f)).astype(float)).mean()) for f in sorted(os.listdir(L))]
    print(s, "frame0", round(d[0], 2), "median", round(float(np.median(d)), 2), "max", round(max(d), 2), "frames >5:", sum(x > 5 for x in d))
PY
echo "gate_live2 done $(date +%T)"
