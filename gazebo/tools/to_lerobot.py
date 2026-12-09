#!/usr/bin/env python3
"""Recorded episodes (ep_record folders) -> a LeRobot dataset for one skill (2026-12-06). Run in ~/venvs/act.

    ~/venvs/act/bin/python tools/to_lerobot.py --src ~/kinova_demos/sim ~/kinova_demos/sim_s1 --skill insert_lock \\
        --root ~/kinova_datasets/kinova_insert_lock [--max 20]

Skills (recorder phases): pick = [pick]; insert_lock = [insert, lock] (from the port_insert start to the lock done).
Only labels.success episodes (ground-truth verified), and only episodes whose phase marks are complete.
Features (10 Hz): observation.state [7] = 6 arm joints + gripper, action [7] = the next frame's state (the expert's
measured motion), observation.images.wrist / .ext (240x320 RGB video), task string.
"""
import argparse
import glob
import json
import os
import shutil

import cv2
import numpy as np

SKILLS = {'pick': ['pick'], 'insert_lock': ['insert', 'lock'], 'final_lock': ['insert', 'lock']}
# final_lock (independent review 12-07): the contact-rich end only, from the standoff (after the last large arm motion of the
# insert phase, before the push) to lock done; all idle frames dropped; for a hybrid where the scripted agent does
# pick / carry / standoff. The full-skill ACT stalled at the expert's pause waypoints (idle frames: action == state).
WORLDS = os.path.expanduser('~/kinova_sim_ws/runs/worlds')
# Variants (independent review 12-06): 'baseline' = wrist + shoulder cameras, state/action = qpos (the reference run).
# Wrist-only twins with the same goal vector (the port pose from the agent's dock_look; ground truth + noise here):
#  'goal_base' = qpos + [port bearing, r, z, face yaw e] (base frame)
#  'goal_sym'  = joint_1 in the PORT frame (j1 - port bearing; action j1[t+1] - bearing) + [r, z, e]: rotating the
#               whole scene about the vertical base axis changes nothing the policy sees (SO(2) symmetry by frames)
VARIANTS = ('baseline', 'goal_base', 'goal_sym', 'wrist')      # wrist = qpos + wrist camera only
TASK = {'final_lock': 'from the standoff, push the held fuel cap into the port and lock it with a 30 degree turn',
        'pick': 'pick up the fuel cap by its head',
        'insert_lock': 'insert the held fuel cap into the port and lock it with a 30 degree turn'}
NAMES = [f'joint_{i}' for i in range(1, 7)] + ['gripper']


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def port_goal(world, rng):
    """Port entry of dock_2 in polar form about the base: bearing, r, z, face yaw e relative to facing the base. Training
    noise ~2 mm / 0.3 deg so the final alignment is learned from the wrist image, not the goal vector."""
    g = json.load(open(os.path.join(WORLDS, f'real_{world}.json')))['items']['dock_2']
    ex, ey, ez = g['entry']
    ox, oy = g['axis_out'][:2]
    ex, ey, ez = ex + rng.normal(0, 0.002), ey + rng.normal(0, 0.002), ez + rng.normal(0, 0.002)
    b = np.arctan2(ey, ex)
    e = wrap(np.arctan2(oy, ox) - b - np.pi) + rng.normal(0, np.radians(0.3))
    return float(b), float(np.hypot(ex, ey)), float(ez - 0.043), float(e)      # z in base_link


HELD = 0.36                                     # finger position: >= held (hold 0.371, cradle 0.25, open 0)
IDLE = 1e-3                                     # rad (or finger units) per frame: below = no motion


CARRY_LEVEL = np.array([-0.317, 2.4848, -1.5816, 1.2309])      # joints 2-5 of agent_port.CARRY_LEVEL


def final_lock_start(qpos, phase, names, still=4):
    """The standoff: the first run of >= `still` motionless frames after the arm leaves the level-carry pose in the insert
    phase (the expert stops at the pre-insert pose for the port re-look). This is where the hybrid's scripted part
    (ra port_insert --to-standoff) hands over. None if not found.
    12-07 fix: the old rule (after the last |dq| > 0.015 rad/frame) cut 78/189 episodes at the carry pose and 63 after
    the push had started, so the policy never saw a consistent start; in the sim it backed off from the standoff."""
    ins = np.flatnonzero(phase == names.index('insert'))
    if len(ins) < 10:
        return None
    near = [i for i in ins if np.abs(qpos[i, 1:5] - CARRY_LEVEL).max() < 0.02]
    if not near:
        return None
    dq = np.max(np.abs(np.diff(qpos[:, :6], axis=0)), axis=1)
    run = 0
    for i in range(near[-1], ins[-1]):
        run = run + 1 if dq[i] < IDLE else 0
        if run >= still:
            return int(i - still + 1)
    return None


def trim_idle(qpos, idx, keep=3):
    """Frame indices with idle runs (max |dq| < IDLE over 7 dims) cut to their first `keep` frames."""
    out, run = [], 0
    for k, i in enumerate(idx):
        moving = k + 1 < len(idx) and np.max(np.abs(qpos[idx[k + 1]] - qpos[i])) >= IDLE
        run = 0 if moving else run + 1
        if run <= keep:
            out.append(i)
    return np.array(out)


def episodes(srcs, skill):
    for src in srcs:
        for meta_f in sorted(glob.glob(os.path.join(os.path.expanduser(src), '*', 'meta.json'))):
            d = os.path.dirname(meta_f)
            meta = json.load(open(meta_f))
            if not meta['labels'].get('success'):
                continue
            z = np.load(os.path.join(d, 'data.npz'))
            names = list(z['phases'])
            if not all(p in names for p in SKILLS[skill]):
                continue
            want = [names.index(p) for p in SKILLS[skill]]
            idx = np.flatnonzero(np.isin(z['phase'], want))
            if len(idx) < 20 or np.any(np.diff(idx) != 1):        # one contiguous stretch only
                continue
            yield d, meta, z, idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', nargs='+', required=True)
    ap.add_argument('--skill', choices=sorted(SKILLS), required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--variant', choices=VARIANTS, default='baseline')
    ap.add_argument('--only', help="a sources.json: use exactly those episodes (paired datasets for a fair comparison)")
    ap.add_argument('--trim-idle', action='store_true',
                    help='v2: drop runs of idle frames (no joint/gripper motion) longer than 3 frames; the action of a '
                         'kept frame is the next KEPT frame (independent review 12-06: 40 %% of insert_lock frames were idle)')
    ap.add_argument('--hold', type=int, default=0,
                    help='append N frames at the final pose (state = action = last pose, last image): the policy learns to '
                         'stay locked; without them chunk targets past lock-done are padding (independent review 12-07)')
    ap.add_argument('--bearing-sign', type=int, choices=(-1, 0, 1), default=0,
                    help='keep only episodes whose dock_2 bearing has this sign (one-sided split; 0 = all)')
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = os.path.expanduser(a.root)
    if os.path.exists(root):
        shutil.rmtree(root)
    v = a.variant
    cams = ('wrist', 'ext') if v == 'baseline' else ('wrist',)
    snames = {'baseline': NAMES, 'wrist': NAMES, 'goal_base': NAMES + ['port_bearing', 'port_r', 'port_z', 'port_face_yaw'],
              'goal_sym': ['j1_minus_port_bearing'] + NAMES[1:] + ['port_r', 'port_z', 'port_face_yaw']}[v]
    anames = ['j1_minus_port_bearing'] + NAMES[1:] if v == 'goal_sym' else NAMES
    feats = {'observation.state': {'dtype': 'float32', 'shape': (len(snames),), 'names': snames},
             'action': {'dtype': 'float32', 'shape': (7,), 'names': anames}}
    rng = np.random.default_rng(0)
    for cam in cams:
        feats[f'observation.images.{cam}'] = {'dtype': 'video', 'shape': (240, 320, 3),
                                              'names': ['height', 'width', 'channels']}
    ds = LeRobotDataset.create(repo_id=f'local/kinova_{a.skill}_{v}', fps=10, features=feats, root=root,
                               robot_type='kinova_gen3_lite', use_videos=True, vcodec='h264')
    n, frames, index = 0, 0, []
    keep = {e['source'] for e in json.load(open(os.path.expanduser(a.only)))} if a.only else None
    for d, meta, z, idx in episodes(a.src, a.skill):
        if keep is not None and d not in keep:
            continue
        world = meta['labels'].get('world')
        b, r, pz, e = port_goal(world, rng)
        if a.bearing_sign and np.sign(b) != a.bearing_sign:
            continue
        if a.skill == 'final_lock':
            st0 = final_lock_start(z['qpos'], z['phase'], list(z['phases']))
            if st0 is None:
                continue
            idx = idx[idx >= st0]
            # end at the last frame the cap is still held (finger >= HELD): 3 episodes had the release + retreat inside
            # the lock phase (independent review 12-07); a regrasp re-closes, so its last held frame is after it
            held = idx[z['qpos'][idx, 6] >= HELD]
            if len(held) == 0:
                continue
            idx = idx[idx <= held[-1]]
        raw, end = len(idx), int(idx[-1])          # end = the true final frame (trim_idle drops a still last frame)
        if a.trim_idle:
            idx = trim_idle(z['qpos'], idx, keep=0 if a.skill == 'final_lock' else 3)
        nxt = dict(zip(idx[:-1], idx[1:])) if a.trim_idle else {i: i + 1 for i in idx[:-1]}
        last = int(idx[-1])
        idx = idx[:-1]
        pairs = [(i, nxt[i]) for i in idx]
        if a.hold:                                 # last kept frame -> final pose, then hold it
            pairs += [(last, end)] * (last != end) + [(end, end)] * a.hold
        for i, j in pairs:
            q, q1 = z['qpos'][i].astype(np.float64), z['qpos'][j].astype(np.float64)
            if v in ('baseline', 'wrist'):
                st, ac = q, q1
            elif v == 'goal_base':
                st, ac = np.concatenate([q, [b, r, pz, e]]), q1
            else:
                st = np.concatenate([[wrap(q[0] - b)], q[1:], [r, pz, e]])
                ac = np.concatenate([[wrap(q1[0] - b)], q1[1:]])
            f = {'observation.state': st.astype(np.float32), 'action': ac.astype(np.float32), 'task': TASK[a.skill]}
            for cam in cams:
                img = cv2.imread(os.path.join(d, cam, f'{i:06d}.jpg'))
                f[f'observation.images.{cam}'] = img[:, :, ::-1].copy()
            ds.add_frame(f)
        ds.save_episode()
        lk = [st for st in meta['labels'].get('steps', []) if st[0] == 'lock']
        ins = [st for st in meta['labels'].get('steps', []) if st[0] == 'port_insert']
        index.append({'episode': n, 'source': d, 'frames': len(pairs), 'hold': a.hold, 'raw_frames': raw, 'world': world,
                      'split': 'test' if world >= 100 else 'train', 'variant': v, 'trim_idle': a.trim_idle,
                      'port_bearing': round(b, 4), 'port_r': round(r, 4), 'port_z': round(pz, 4),
                      'port_face_yaw': round(e, 4),
                      'regrasp': bool(lk and len(lk[0]) > 2 and lk[0][2].get('regrasp') == 'ok'),
                      'insert_tries': len(ins[0][2].get('tries') or []) if ins and len(ins[0]) > 2 else None,
                      'truth': meta['labels'].get('truth')})
        n += 1
        frames += len(pairs)
        print(f'episode {n - 1}: {os.path.basename(d)} {len(pairs)} frames', flush=True)
        if a.max and n >= a.max:
            break
    ds.finalize() if hasattr(ds, 'finalize') else None
    json.dump(index, open(os.path.join(root, 'sources.json'), 'w'), indent=1)
    print(f'{n} episodes, {frames} frames -> {root}')


if __name__ == '__main__':
    main()
