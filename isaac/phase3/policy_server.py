#!/usr/bin/env python3
"""ACT inference server for the phase 3 closed-loop runner (policy_run.py). Runs in the training env (LeRobot 0.4.4,
python 3.10), not in Isaac's python: the two talk over a localhost socket, so nothing is installed into env6.

    CUDA_VISIBLE_DEVICES=1 "$ACT_VENV/bin/python" policy_server.py --ckpt RUN/checkpoints/100000/pretrained_model

Chunking: the checkpoint's chunk_size (50) is predicted, n_action_steps (25) of it are executed, then the policy is
queried again (LeRobot's own action queue in select_action). Messages (multiprocessing.connection, authkey):
  {'cmd': 'reset'} -> 'ok'                  new rollout, or a re-plan (clears the action queue)
  {'cmd': 'act', 'state': float[7], 'wrist': uint8[240,320,3] RGB}
      -> {'action': float[7], 'new_chunk': bool, 'ms': float}
State = 6 arm joints + gripper binarized at 0.36; action = 6 joint targets + binary gripper (the segment converter)."""
import argparse
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

ADDR, KEY = ('127.0.0.1', 6071), b'kinova-p3-policy'
TASK = 'from the standoff, push the held fuel cap into the port, lock it with a 30 degree turn and release it'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n_action_steps', type=int, default=25)
    ap.add_argument('--port', type=int, default=ADDR[1])
    a = ap.parse_args()
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.control_utils import predict_action
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    policy = ACTPolicy.from_pretrained(a.ckpt)
    policy.config.n_action_steps = a.n_action_steps
    policy = policy.to(dev).eval(); policy.reset()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.ckpt)
    print(f'[server] ACT {a.ckpt} chunk {policy.config.chunk_size} execute {policy.config.n_action_steps} on {dev}, '
          f'port {a.port}', flush=True)
    with Listener((ADDR[0], a.port), authkey=KEY) as lis:
        while True:
            conn = lis.accept()
            try:
                while True:
                    m = conn.recv()
                    if m.get('cmd') == 'reset':
                        policy.reset(); conn.send('ok'); continue
                    if m.get('cmd') == 'quit':
                        conn.send('bye'); return
                    t0 = time.perf_counter(); new = len(policy._action_queue) == 0
                    obs = {'observation.state': np.asarray(m['state'], np.float32), 'observation.images.wrist': m['wrist']}
                    act = predict_action(obs, policy, dev, pre, post, use_amp=False, task=TASK)
                    conn.send({'action': act.cpu().numpy().astype(float).reshape(-1).tolist(), 'new_chunk': new,
                               'ms': round((time.perf_counter() - t0) * 1000, 1)})
            except (EOFError, ConnectionResetError):
                conn.close()


if __name__ == '__main__':
    main()
