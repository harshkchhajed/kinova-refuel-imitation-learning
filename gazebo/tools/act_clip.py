#!/usr/bin/env python3
"""act_clip.py FRAMES_DIR EVAL_JSONL OUT.mp4 [SPEED] [MAX_EPISODES]: video of the ACT-driven windows of an act_eval run
(recorder frames named by wall-clock ms), caption = 'ACT driving' + the ground-truth result of that episode."""
import bisect
import glob
import json
import os
import subprocess
import sys

import cv2
import numpy as np

fd, ev, out = sys.argv[1], sys.argv[2], sys.argv[3]
speed = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
maxe = int(sys.argv[5]) if len(sys.argv) > 5 else 3
recs = [json.loads(l) for l in open(ev) if l.strip() and 't_act_wall' in l][:maxe]


def frames(kind):
    fs = sorted(glob.glob(os.path.join(fd, kind, '*.jpg')), key=lambda p: int(os.path.basename(p)[:-4]))
    return [int(os.path.basename(p)[:-4]) for p in fs], fs


ot, of = frames('obs')
wt, wf = frames('wrist')
W, H, CAP = 640, 480, 70
tmp = out + '.tmp.mp4'
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), 30, (2 * W, H + CAP))


def near(ts, fs, t):
    return cv2.imread(fs[min(max(bisect.bisect_left(ts, t), 0), len(ts) - 1)])


for r in recs:
    t0, t1 = (int(x * 1000) for x in r['t_act_wall'])
    res = (f"{'SUCCESS' if r.get('success') else 'FAIL'}: tip {r.get('tip_depth_mm')} mm in, "
           f"{r.get('off_axis_mm')} mm off axis, lug {r.get('lug_deg')} deg")
    t = t0
    while t < t1:
        img = np.full((H + CAP, 2 * W, 3), 30, np.uint8)
        img[CAP:, :W] = cv2.resize(near(ot, of, t), (W, H))
        img[CAP:, W:] = cv2.resize(near(wt, wf, t), (W, H))
        cv2.putText(img, f"ACT ({r['variant']}) driving the arm, no script   world {r['world']} ep {r['episode']}   "
                    f"t {(t - t0) / 1000:5.1f} s   {speed:.0f}x", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, 'result (ground truth): ' + res, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 230, 140),
                    1, cv2.LINE_AA)
        vw.write(img)
        t += int(1000 * speed / 30)
vw.release()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26',
                out], check=True)
os.remove(tmp)
print(out)
