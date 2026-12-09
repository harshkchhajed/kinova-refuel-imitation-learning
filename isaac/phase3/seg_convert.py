"""Learned-segment training view of ONE ep_record episode, the same rule for Isaac (phase 2 and phase 3) and real
episodes. numpy + OpenCV only (no Isaac, no LeRobot): tools/to_lerobot_segment.py writes the dataset, tests/ test it.

Segment (standoff -> insert -> lock -> release), from the recorded phase marks and labels.steps, never from joints:
- phase 3 segment episodes (labels.sim.segment): the whole recording (it starts at the randomized standoff) up to the
  last 'release'-phase frame (release + post-release hold);
- full-task episodes (phase 2 rec10b, real): start = first frame of the 'insert' phase + the 'align' step's frames
  (the standoff);
  end = start + frames of the insert, lock and release steps (the recorder's release phase also holds lock_home).
Idle frames: frame i is idle when, to frame i+1, no arm joint moves >= JOINT_THR rad, the measured gripper moves
< GRIP_THR, and the wrist image changes < IMG_THR (mean |grey difference| after INTER_AREA to 40x30, which averages
the per-pixel noise away). Measured 12-08: sim insert step p5 1.05e-3 rad/frame at 3 mm/s (about 0.7e-3 at the
2 mm/s draw), real moving p5 6e-4; still frames: image change p95 0.17 (phase 2 sim), 0.41 (phase 3, noise sigma 5.2),
0.53 (real), moving frames 0.10-0.46, so the image term only keeps a frame where something visible changes while the
joints stand still; it never drops one. The last frame of the segment is dropped (no motion after it).
State = 6 arm joints + gripper binarized at GRIP_HELD (sim holds 0.64, real 0.69-0.70; open 0.0 / -0.05).
Action = arm joints AHEAD kept frames later (default 3, owner 12-08: 0.5-0.8 % near-zero actions against 15-18 % for
the next frame, the stall trap; 1 = next kept frame behind a flag) + the binary gripper command at that frame: sim cmd_grip; real scripted demos record no command, so the binarized finger stands in for it."""
import json
import os

import numpy as np

JOINT_THR, GRIP_THR, IMG_THR, GRIP_HELD = 3e-4, 3e-4, 1.5, 0.36


def load(ep):
    with np.load(os.path.join(ep, 'data.npz')) as z, open(os.path.join(ep, 'meta.json')) as f:
        return {k: z[k] for k in z.files}, json.load(f)


def segment_window(z, meta):
    ph = list(z['phases']); p = np.asarray(z['phase'])
    ins = np.flatnonzero(p == ph.index('insert'))
    if not len(ins):
        raise ValueError('no insert phase in this episode')
    steps = meta['labels'].get('steps') or []
    sec = {}
    for s in steps:
        sec[s[0]] = sec.get(s[0], 0.0) + float(s[2] if not isinstance(s[2], dict) else s[2].get('seconds', 0))
    if (meta['labels'].get('sim') or {}).get('segment'):        # phase 3 segment episode: recorded from the standoff
        return 0, int(np.flatnonzero(p == ph.index('release'))[-1]) + 1
    start = int(ins[0]) + int(round(sec.get('align', 0.0) * 10))
    if 'lock_home' in sec:
        end = start + int(round(sum(sec.get(k, 0.0) for k in ('insert', 'lock', 'release')) * 10))
    else:
        end = int(np.flatnonzero(p == ph.index('release'))[-1]) + 1
    return start, min(end, len(p))


def image_change(ep, frames, cam='wrist'):
    """[len(frames)-1] mean |grey difference| between consecutive frames at 40x30 (INTER_AREA)."""
    import cv2
    out, prev = [], None
    for k in frames:
        g = cv2.imread(os.path.join(ep, cam, f'{k:06d}.jpg'), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, (40, 30), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            out.append(float(np.abs(g - prev).mean()))
        prev = g
    return np.array(out)


def keep_mask(q, img=None):
    """q [T,7] (window), img [T-1] or None. Returns (keep [T], kept only because of the image [T]).
    keep = the robot (arm or gripper) or the wrist image moves to the next frame."""
    dj = np.abs(np.diff(q[:, :6], axis=0)).max(1); dg = np.abs(np.diff(q[:, 6]))
    robot = (dj >= JOINT_THR) | (dg >= GRIP_THR)
    by_img = (np.asarray(img) >= IMG_THR) & ~robot if img is not None else np.zeros_like(robot)
    return np.r_[robot | by_img, False], np.r_[by_img, False]


def gripper_cmd(z, s, e):
    g = z.get('cmd_grip')
    if g is not None and not np.isnan(g[s:e]).all():
        return np.asarray(g[s:e], float), 'cmd_grip'
    return (z['qpos'][s:e, 6] >= GRIP_HELD).astype(float), 'finger >= %.2f (no command recorded)' % GRIP_HELD


def actions(q, g, keep, ahead=3):
    """(kept frame indices, state [N,7], action [N,7]); the last kept frames point at the window's final frame."""
    idx = np.flatnonzero(keep); T = len(q)
    tgt = np.array([idx[j + ahead] if j + ahead < len(idx) else T - 1 for j in range(len(idx))], int)
    state = np.c_[q[idx, :6], (q[idx, 6] >= GRIP_HELD).astype(float)]
    act = np.c_[q[tgt, :6], g[tgt]]
    return idx, state, act


def episode_view(ep, ahead=3, use_images=True, cam='wrist'):
    z, meta = load(ep); s, e = segment_window(z, meta); q = z['qpos'][s:e].astype(np.float64)
    img = image_change(ep, range(s, e), cam) if (use_images and os.path.isdir(os.path.join(ep, cam))) else None
    keep, by_img = keep_mask(q, img); g, gsrc = gripper_cmd(z, s, e)
    idx, state, act = actions(q, g, keep, ahead)
    jidle = np.r_[np.abs(np.diff(q[:, :6], axis=0)).max(1) < JOINT_THR, True]
    stats = {'episode': os.path.basename(ep.rstrip('/')), 'window': [s, e], 'frames': int(e - s), 'kept': int(len(idx)),
             'removed': int(e - s - len(idx)), 'removed_pct': round(100.0 * (e - s - len(idx)) / max(e - s, 1), 2),
             'joint_still_frames': int(jidle.sum()), 'kept_by_image_only': int(by_img.sum()),
             'image_check': img is not None, 'gripper_action': gsrc, 'ahead': ahead, 'real': bool(meta['labels'].get('real')),
             'success': bool(meta['labels'].get('success'))}
    return {'idx': idx + s, 'state': state, 'action': act, 'stats': stats, 'ep': ep}
