#!/usr/bin/env python3
"""episode_video.py EPISODE_DIR OUT.mp4 [SPEED]: one recorded demonstration as a video for a person to check
(2026-12-06): shoulder camera | wrist camera, top caption = phase, gripper, frame time; last frames = the labels."""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

d, out = sys.argv[1], sys.argv[2]
speed = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
m = json.load(open(os.path.join(d, 'meta.json')))
z = np.load(os.path.join(d, 'data.npz'))
phases, lab = list(z['phases']), m['labels']
W, H, CAP = 480, 360, 64
fps = 30
step = max(1, int(round(m['rate_hz'] * speed / fps)))      # frames to skip for the time-lapse
tmp = out + '.tmp.mp4'
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (2 * W, H + CAP))
ok = 'SUCCESS' if lab.get('success') else 'FAIL'
tr = lab.get('truth', {})
head = (f"{m['name']}  {ok}  tip {tr.get('tip_depth_mm')} mm in, {tr.get('off_axis_mm')} mm off axis, "
        f"lug {tr.get('lug_deg')} deg")
for i in range(0, m['frames'], step):
    img = np.full((H + CAP, 2 * W, 3), 30, np.uint8)
    for k, cam in enumerate(('ext', 'wrist')):
        f = os.path.join(d, cam, f'{i:06d}.jpg')
        if os.path.exists(f):
            img[CAP:, k * W:(k + 1) * W] = cv2.resize(cv2.imread(f), (W, H))
    ph = phases[z['phase'][i]]
    cv2.putText(img, head, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"phase: {ph}   t {z['t'][i]:5.1f} s   gripper {z['qpos'][i][6]:.2f}   {speed:.0f}x",
                (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 230, 140), 1, cv2.LINE_AA)
    cv2.putText(img, 'shoulder camera', (8, CAP + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, 'wrist camera', (W + 8, CAP + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    vw.write(img)
steps = ' | '.join(f"{s[0]}: {s[1]}" for s in lab.get('steps', []))
for _ in range(fps * 2):                                   # 2 s end card with the skill verdicts
    card = img.copy()
    cv2.rectangle(card, (0, H + CAP - 40), (2 * W, H + CAP), (30, 30, 30), -1)
    cv2.putText(card, steps[:110], (10, H + CAP - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    vw.write(card)
vw.release()
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '26',
                out], check=True)
os.remove(tmp)
print(out)
