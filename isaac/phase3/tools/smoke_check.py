"""Smoke check for independent review phase 3 M1 + M2 (no Isaac). For each replay render DIR/<ep>_L0:
- frame 0: neighbour image differences over frames 0-3 (40x30 INTER_AREA grey, mean abs) <= 3x the episode median;
- delay: the image change at the gripper-open event (first cmd_grip 0 after 1) must come `delay_frames` frames after
  the delay-0 renders' offset;
- frames >= 3 vs the live episode of the same seed (match_*.json written by render_replay --match): median < 2.
    python tools/smoke_check.py RENDER_DIR"""
import glob, json, os, sys  # noqa: E401

import cv2
import numpy as np


def small(p):
    return cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (40, 30), interpolation=cv2.INTER_AREA).astype(np.float32)


R = sys.argv[1]; rows = []
for ep in sorted(glob.glob(os.path.join(R, '*_L0'))):
    m = json.load(open(os.path.join(ep, 'meta.json'))); z = np.load(os.path.join(ep, 'data.npz'))
    fs = sorted(glob.glob(os.path.join(ep, 'wrist', '*.jpg'))); im = [small(f) for f in fs]
    nd = np.array([np.abs(im[i + 1] - im[i]).mean() for i in range(len(im) - 1)]); med = float(np.median(nd))
    g = z['cmd_grip']; k = int(np.flatnonzero((g[:-1] > 0.5) & (g[1:] < 0.5))[0] + 1)
    win = nd[k - 2:k + 6]; off = int(np.argmax(win)) - 1          # nd[i] = change from frame i to i+1 -> frame i+1
    mf = os.path.join(R, 'match_' + os.path.basename(ep) + '.json')
    live = None
    if os.path.exists(mf):
        d = json.load(open(mf))['wrist']['mean_abs_diff_per_frame'][3:]; live = round(float(np.median(d)), 3)
    rows.append({'ep': os.path.basename(ep), 'delay': m['labels']['sim']['rand']['look']['camera']['delay_frames'],
                 'settle_renders': m['labels']['sim']['render'].get('frame0_settle_renders'),
                 'nd_0_3': [round(float(x), 2) for x in nd[:3]], 'median': round(med, 3),
                 'frame0_ok': bool(all(x <= 3 * med for x in nd[:3])), 'open_cmd_frame': k, 'open_change_offset': off,
                 'live_median_frames3plus': live})
base = [r['open_change_offset'] for r in rows if r['delay'] == 0]
b0 = int(np.median(base)) if base else None
for r in rows:
    r['delay_ok'] = (b0 is not None and r['open_change_offset'] - b0 == r['delay'])
    r['live_ok'] = r['live_median_frames3plus'] is not None and r['live_median_frames3plus'] < 2.0
    print(json.dumps(r))
ok = all(r['frame0_ok'] and r['delay_ok'] and r['live_ok'] for r in rows)
print(f'SMOKE {"PASS" if ok else "FAIL"}: frame0 {sum(r["frame0_ok"] for r in rows)}/{len(rows)}, delay {sum(r["delay_ok"] for r in rows)}/{len(rows)} '
      f'(delay-0 offset {b0}), live {sum(r["live_ok"] for r in rows)}/{len(rows)}')
