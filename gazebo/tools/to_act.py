#!/usr/bin/env python3
"""Recorded episodes (ep_record folders) -> ACT HDF5 episodes (the ALOHA / ACT layout), for one skill (2026-12-06).

    python3 tools/to_act.py ~/kinova_demos/sim --skill insert --out ~/kinova_demos/act_insert [--all]

Skills = phase sets of the recorder: pick = [pick]; insert = [insert, lock] (from the port_insert start to the lock
done). Only labels.success episodes unless --all. Per output episode_N.hdf5:
  /observations/qpos   [T, 7]  6 arm joints + gripper (rad / finger position)
  /observations/images/wrist, /observations/images/ext   [T, H, W, 3] uint8 RGB
  /action              [T, 7]  the next frame's qpos (the expert's measured motion, 10 Hz)
  attrs: sim, source episode, labels (JSON)
Needs h5py + opencv (the training environment, not the ROS one).
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

SKILLS = {'pick': ['pick'], 'insert': ['insert', 'lock']}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src')
    ap.add_argument('--skill', choices=sorted(SKILLS), required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--all', action='store_true', help='keep failed episodes too')
    a = ap.parse_args()
    import h5py
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    k = 0
    for d in sorted(glob.glob(os.path.join(os.path.expanduser(a.src), '*', 'meta.json'))):
        d = os.path.dirname(d)
        meta = json.load(open(os.path.join(d, 'meta.json')))
        if not a.all and not meta['labels'].get('success'):
            continue
        z = np.load(os.path.join(d, 'data.npz'))
        names = list(z['phases'])
        want = [names.index(p) for p in SKILLS[a.skill] if p in names]
        idx = np.flatnonzero(np.isin(z['phase'], want))
        if len(idx) < 10:
            continue
        idx = idx[:-1]                                     # the action is the next frame
        qpos = z['qpos'][idx].astype(np.float32)
        action = z['qpos'][idx + 1].astype(np.float32)
        cams = {}
        for cam in ('wrist', 'ext'):
            fs = [os.path.join(d, cam, f'{i:06d}.jpg') for i in idx]
            if all(os.path.exists(f) for f in fs):
                cams[cam] = np.stack([cv2.imread(f)[:, :, ::-1] for f in fs])
        with h5py.File(os.path.join(out, f'episode_{k}.hdf5'), 'w') as h:
            h.attrs['sim'] = 'sim' in d
            h.attrs['source'] = d
            h.attrs['labels'] = json.dumps(meta['labels'])
            h.create_dataset('observations/qpos', data=qpos)
            for cam, imgs in cams.items():
                h.create_dataset(f'observations/images/{cam}', data=imgs, chunks=(1,) + imgs.shape[1:],
                                 compression='gzip', compression_opts=4)
            h.create_dataset('action', data=action)
        k += 1
        print(f'episode_{k - 1}: {d} ({len(idx)} steps, cams {list(cams)})')
    print(f'{k} episodes -> {out}')


if __name__ == '__main__':
    main()
