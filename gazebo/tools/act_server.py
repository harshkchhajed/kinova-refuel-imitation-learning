#!/usr/bin/env python3
"""ACT inference server (runs in ~/venvs/act, no ROS), 2026-12-06. The ROS side (act_runner.py, system Python) sends
observations over a local socket and gets the next action back.

    ~/venvs/act/bin/python tools/act_server.py --ckpt ~/kinova_train/act_insert_lock/checkpoints/last/pretrained_model

Messages (multiprocessing.connection, localhost only, authkey): {'cmd': 'reset'} -> 'ok';
{'state': float[7], 'wrist': uint8[240,320,3] RGB, 'ext': uint8[240,320,3] RGB} -> float[7] action
(6 joint targets + gripper finger position).
"""
import argparse
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

ADDR, KEY = ('127.0.0.1', 6061), b'kinova-act'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--task', default='insert the held fuel cap into the port and lock it with a 30 degree turn')
    ap.add_argument('--n-action-steps', type=int, default=20,
                    help='actions executed per predicted chunk before re-planning (same for every variant compared)')
    a = ap.parse_args()
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.control_utils import predict_action
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    policy = ACTPolicy.from_pretrained(a.ckpt)
    policy.config.n_action_steps = a.n_action_steps
    policy = policy.to(dev).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.ckpt)
    print(f'ACT loaded from {a.ckpt} on {dev}; listening on {ADDR}', flush=True)
    with Listener(ADDR, authkey=KEY) as lis:
        while True:
            conn = lis.accept()
            try:
                while True:
                    m = conn.recv()
                    if m.get('cmd') == 'reset':
                        policy.reset()
                        conn.send('ok')
                        continue
                    t0 = time.perf_counter()
                    obs = {'observation.state': np.asarray(m['state'], np.float32),
                           'observation.images.wrist': m['wrist']}
                    if m.get('ext') is not None:                   # wrist-only variants send no shoulder image
                        obs['observation.images.ext'] = m['ext']
                    act = predict_action(obs, policy, dev, pre, post, use_amp=False, task=a.task)
                    conn.send({'action': act.cpu().numpy().astype(float).reshape(-1).tolist(),   # (1, 7) -> 7
                               'ms': round((time.perf_counter() - t0) * 1000, 1)})
            except (EOFError, ConnectionResetError):
                conn.close()


if __name__ == '__main__':
    main()
