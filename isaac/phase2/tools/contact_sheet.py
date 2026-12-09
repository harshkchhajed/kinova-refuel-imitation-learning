#!/usr/bin/env python3
"""Wrist (and side) frames per step, real_team_001 vs sim episodes: one column per step (middle frame of the step
window, plus the last frame for align / insert / lock), rows = real then each sim episode given.

    python3 tools/contact_sheet.py SIM_EP [SIM_EP ...] [--cam wrist|ext] [--out sheet.png]"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import p2lib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('sims', nargs='+')
ap.add_argument('--real', default=os.environ.get('REAL_EPISODE', 'REAL_EPISODE_not_set'))
ap.add_argument('--cam', default='wrist')
ap.add_argument('--out', required=True)
a = ap.parse_args()
COLS = [('search', 'mid'), ('localize', 'mid'), ('servo', 'end'), ('approach', 'end'), ('close_and_lift', 'end'),
        ('grasp_home', 'end'), ('carry', 'end'), ('align', 'end'), ('insert', 'mid'), ('insert', 'end'),
        ('lock', 'end'), ('release', 'end'), ('lock_home', 'mid')]


def pick(win, how):
    a0, b0 = win
    return (a0 + b0) // 2 if how == 'mid' else b0 - 1


def windows_sim(meta):
    out, k = {}, 0
    for st in meta['labels']['steps']:
        n = 1 if st[0] == 'open_gripper' else int(round(st[2] * 10))
        out[st[0]] = (k, k + n); k += n
    return out


def tile(img, text, sub):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (320, 16), (0, 0, 0), -1)
    cv2.putText(img, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, sub, (3, 234), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1, cv2.LINE_AA)
    return img


rows = []
rw = {n: (s, e) for n, s, e in p2lib.REAL_STEPS}
rows.append([tile(cv2.imread(os.path.join(a.real, a.cam, f'{pick(rw[n], h):06d}.jpg')), f'REAL {n} {h}', f'f{pick(rw[n], h)}')
             for n, h in COLS])
for s in a.sims:
    m = json.load(open(os.path.join(s, 'meta.json'))); w = windows_sim(m)
    row = []
    for n, h in COLS:
        if n not in w or pick(w[n], h) >= m['frames']:
            row.append(tile(np.zeros((240, 320, 3), np.uint8), f'SIM {n}: not reached', '')); continue
        f = pick(w[n], h)
        row.append(tile(cv2.imread(os.path.join(s, a.cam, f'{f:06d}.jpg')), f'SIM {n} {h}', f'{os.path.basename(s)} f{f}'))
    rows.append(row)
sheet = np.vstack([np.hstack(r) for r in rows])
cv2.imwrite(a.out, cv2.resize(sheet, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(a.out, sheet.shape)
