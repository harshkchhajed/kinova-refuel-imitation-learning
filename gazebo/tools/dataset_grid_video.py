#!/usr/bin/env python3
"""dataset_grid_video.py SOURCES_JSON OUT.mp4 [N] [SPEED]: a grid of N training episodes (shoulder camera, the skill's
frames only) played side by side, with a caption: what the policy learns from (12-06)."""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

src, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
speed = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
idx = json.load(open(src))
pick = [idx[int(i)] for i in np.linspace(0, len(idx) - 1, N)]
eps = []
for e in pick:
    z = np.load(os.path.join(e['source'], 'data.npz'))
    names = list(z['phases'])
    want = [names.index(p) for p in ('insert', 'lock') if p in names]
    fr = np.flatnonzero(np.isin(z['phase'], want))
    eps.append((e['source'], fr))
W, H, CAP, cols = 400, 300, 60, 3
rows = (N + cols - 1) // cols
L = max(len(f) for _, f in eps)
step = max(1, int(round(10 * speed / 30)))
tmp = out + '.tmp.mp4'
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), 30, (cols * W, rows * H + CAP))
meta = json.load(open(os.path.join(os.path.dirname(src), 'meta', 'info.json'))) if os.path.exists(
    os.path.join(os.path.dirname(src), 'meta', 'info.json')) else {}
cap = (f"ACT training data, skill insert_lock: {meta.get('total_episodes', len(idx))} episodes, "
       f"{meta.get('total_frames', '?')} frames (sim, 10 Hz). {N} of them shown, {speed:.0f}x")
for k in range(0, L, step):
    img = np.full((rows * H + CAP, cols * W, 3), 25, np.uint8)
    cv2.putText(img, cap, (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    for j, (d, fr) in enumerate(eps):
        i = fr[min(k, len(fr) - 1)]
        f = cv2.imread(os.path.join(d, 'ext', f'{i:06d}.jpg'))
        r, c = divmod(j, cols)
        img[CAP + r * H:CAP + (r + 1) * H, c * W:(c + 1) * W] = cv2.resize(f, (W, H))
        cv2.putText(img, os.path.basename(d), (c * W + 8, CAP + r * H + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    vw.write(img)
vw.release()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26',
                out], check=True)
os.remove(tmp)
print(out)
