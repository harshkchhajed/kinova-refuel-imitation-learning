#!/usr/bin/env python3
"""ep_record episodes (Isaac phase 2 / phase 3, or real) -> one LeRobot dataset of the LEARNED segment, with the
seg_convert rules (segment from the recorded phase marks + labels.steps, idle trim on joints + gripper + image, state
gripper binarized at 0.36, action = joints 3 kept frames later (--ahead 1: next) + binary gripper command). Sim and real episodes
give the same features, so they can share one dataset. Run in the LeRobot 0.4.4 venv ($ACT_VENV), one conversion at a time:

    nice -n 19 $ACT_VENV/bin/python tools/to_lerobot_segment.py --episodes EP... --root DIR [--ahead 3|1]
        [--cams wrist [ext]] [--all] [--no-image-check]
-> DIR (LeRobot dataset) + DIR/sources.json (per episode: window, kept / removed frames and %, gripper source)."""
import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import seg_convert  # noqa: E402

TASK = 'from the standoff, push the held fuel cap into the port, lock it with a 30 degree turn and release it'
NAMES = [f'joint_{i}' for i in range(1, 7)] + ['gripper']


def features(cams):
    f = {'observation.state': {'dtype': 'float32', 'shape': (7,), 'names': NAMES},
         'action': {'dtype': 'float32', 'shape': (7,), 'names': NAMES}}
    for c in cams:
        f[f'observation.images.{c}'] = {'dtype': 'video', 'shape': (240, 320, 3), 'names': ['height', 'width', 'channels']}
    return f


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', nargs='+', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--ahead', type=int, default=3, help='3 = three kept frames ahead (default, owner 12-08), 1 = next kept qpos')
    ap.add_argument('--cams', nargs='+', default=['wrist'])
    ap.add_argument('--all', action='store_true', help='also episodes without labels.success')
    ap.add_argument('--no-image-check', action='store_true')
    a = ap.parse_args(argv)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = os.path.expanduser(a.root)
    if os.path.exists(root):
        shutil.rmtree(root)
    ds = LeRobotDataset.create(repo_id='local/kinova_segment', fps=10, features=features(a.cams), root=root,
                               robot_type='kinova_gen3_lite', use_videos=True, vcodec='h264')
    index = []
    for ep in a.episodes:
        with open(os.path.join(ep, 'meta.json')) as fh:
            meta = json.load(fh)
        if not (a.all or meta['labels'].get('success')):
            index.append({'episode': ep, 'skipped': 'labels.success is false'}); continue
        v = seg_convert.episode_view(ep, a.ahead, not a.no_image_check, a.cams[0])
        for k, st, ac in zip(v['idx'], v['state'], v['action']):
            f = {'observation.state': st.astype(np.float32), 'action': ac.astype(np.float32), 'task': TASK}
            for c in a.cams:
                f[f'observation.images.{c}'] = cv2.imread(os.path.join(ep, c, f'{k:06d}.jpg'))[:, :, ::-1].copy()
            ds.add_frame(f)
        ds.save_episode()
        index.append(dict(v['stats'], source=os.path.abspath(ep)))
        print(json.dumps(v['stats']), flush=True)
    ds.finalize() if hasattr(ds, 'finalize') else None
    with open(os.path.join(root, 'sources.json'), 'w') as fh:
        json.dump(index, fh, indent=1)
    n = [x for x in index if 'kept' in x]
    print(f'{len(n)} episodes, {sum(x["kept"] for x in n)} frames kept of {sum(x["frames"] for x in n)} '
          f'({100.0 * sum(x["removed"] for x in n) / max(sum(x["frames"] for x in n), 1):.1f} % removed) -> {root}')
    return index


if __name__ == '__main__':
    main()
