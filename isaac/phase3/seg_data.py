"""Training view of a recorded segment (numpy only; the same rule for sim and real episodes). Review section 3:
- no dwell frames: frame i is dropped when no joint (6 arm + measured gripper) moves at least IDLE_THR rad to frame
  i+1 (3e-4 rad/frame; real joint noise is ~6e-5, the old 1e-3 cut 23 % of the push frames); the last frame is
  dropped too (it has no motion after it);
- action = the measured arm joints AHEAD (3) KEPT frames later (0.3 s of motion) + the binary gripper command there;
  the last kept frames point at the final recorded frame (the end state);
- gate: share of kept frames whose action is within IDLE_GATE (1e-3 rad) of the state on every arm joint and whose
  measured gripper also moves less than that over the same 3 frames: must be under 5 %.
The ep_record files stay as recorded; sim episodes carry the result as extra data.npz keys train_keep [T] bool and
train_action [T,7] (NaN on dropped frames)."""
import json
import os

import numpy as np

IDLE_THR, AHEAD, IDLE_GATE, IDLE_MAX_SHARE = 3e-4, 3, 1e-3, 0.05


def keep_mask(qpos, thr=IDLE_THR):
    d = np.abs(np.diff(qpos[:, :7], axis=0)).max(1)
    return np.r_[d >= thr, False]


def actions(qpos, cmd_grip, keep, ahead=AHEAD):
    """(idx of kept frames, actions [len(idx), 7]) per the rule above."""
    idx = np.flatnonzero(keep); T = len(qpos)
    tgt = np.array([idx[j + ahead] if j + ahead < len(idx) else T - 1 for j in range(len(idx))], int)
    return idx, np.c_[qpos[tgt, :6], cmd_grip[tgt]], tgt


def idle_share(qpos, idx, act, tgt):
    arm = np.abs(act[:, :6] - qpos[idx, :6]).max(1) < IDLE_GATE
    grip = np.abs(qpos[tgt, 6] - qpos[idx, 6]) < IDLE_GATE
    return float(np.mean(arm & grip)) if len(idx) else 1.0


def train_view(qpos, cmd_grip):
    keep = keep_mask(qpos); idx, act, tgt = actions(qpos, cmd_grip, keep)
    full = np.full((len(qpos), 7), np.nan); full[idx] = act
    share = idle_share(qpos, idx, act, tgt)
    stats = {'frames': int(len(qpos)), 'kept': int(len(idx)), 'dropped': int(len(qpos) - len(idx)),
             'idle_share_kept': round(share, 4), 'idle_gate_ok': bool(share < IDLE_MAX_SHARE),
             'rule': f'drop frame i if max |q[i+1]-q[i]| < {IDLE_THR} rad (6 arm + gripper); action = arm qpos {AHEAD} kept '
                     f'frames ahead + cmd_grip there; idle = |action-state| < {IDLE_GATE} on every arm joint and gripper'}
    return keep, full, stats


def add_train_keys(ep_dir):
    """Append train_keep / train_action to a finished SIM episode's data.npz (atomic rewrite)."""
    f = os.path.join(ep_dir, 'data.npz'); z = dict(np.load(f))
    keep, act, stats = train_view(z['qpos'], z['cmd_grip'])
    z['train_keep'], z['train_action'] = keep, act
    tmp = os.path.join(ep_dir, 'data_tmp.npz'); np.savez_compressed(tmp, **z); os.replace(tmp, f)
    return stats


def real_segment(ep_dir):
    """Frame window of the learned segment in a REAL ep_record episode: from the end of the 'align' step (standoff)
    to the end of the 'release' step (the recorder's release phase also holds lock_home). Step ends = first
    'insert'-phase frame + the labels.steps seconds of align, then insert, lock, release."""
    z = np.load(os.path.join(ep_dir, 'data.npz')); m = json.load(open(os.path.join(ep_dir, 'meta.json')))
    ph = list(z['phases']); p = z['phase']
    a0 = int(np.flatnonzero(p == ph.index('insert'))[0])
    sec = {s[0]: s[2] for s in m['labels']['steps']}
    start = a0 + int(round(sec.get('align', 0) * 10))
    end = min(len(p), start + int(round(sum(sec.get(k, 0) for k in ('insert', 'lock', 'release')) * 10)))
    return start, end


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='train-view stats for sim or real ep_record episodes')
    ap.add_argument('episodes', nargs='+')
    ap.add_argument('--real', action='store_true', help='cut the learned segment out of a full real episode first')
    a = ap.parse_args()
    for ep in a.episodes:
        z = np.load(os.path.join(ep, 'data.npz')); q, g = z['qpos'], z['cmd_grip'] if 'cmd_grip' in z.files else None
        s, e = real_segment(ep) if a.real else (0, len(q))
        if g is None or np.isnan(g).all():        # scripted real demos have no command: binary from the finger
            g = (q[:, 6] > 0.2).astype(float)
        keep, act, stats = train_view(q[s:e], g[s:e]); stats['window'] = [s, e]
        print(os.path.basename(ep.rstrip('/')), json.dumps(stats))
