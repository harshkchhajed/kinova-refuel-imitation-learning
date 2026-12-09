#!/usr/bin/env python3
"""Closed-loop evaluation of a trained ACT skill in the sim (2026-12-06). System Python (ROS); the policy runs in
act_server.py (~/venvs/act). Held-out worlds (seeds not used for data).

    SIM_SLOT=2 python3 tools/act_eval.py --worlds 101 102 --per-world 5 --out ~/kinova_eval/act_insert_lock.jsonl

Per episode: reset (cap_1 teleported to a random reachable pose) -> scripted `ra pick 1` (the skill's start state:
cap held, lifted, as in the data) -> ACT drives the arm at 10 Hz for --seconds (joint targets streamed to the joint
trajectory controller, gripper open/close from the predicted finger position) -> ground-truth score (tip depth, axis
offset, lug turn) with the cap still in the hand -> gripper open.
"""
import argparse
import json
import math
import os
import random
import threading
import time
from multiprocessing.connection import Client

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import GripperCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from batch import SIM, SRC, ra, sh
from batch_real import score, truth_full
from data_engine import clear_held, random_cap_pose, reset_caps

ARM = [f'joint_{i}' for i in range(1, 7)]
GRIP = 'right_finger_bottom_joint'
ADDR, KEY = ('127.0.0.1', 6061), b'kinova-act'


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def port_goal_from_agent():
    """The port of dock 2 as the agent measured it (ra dock_look -> ra state): bearing, r, z (base_link), face yaw."""
    st = json.load(open(os.path.expanduser(f"~/.cache/ra_state_{42 + int(os.environ.get('SIM_SLOT', '0'))}.json")))
    p = st['ports']['2']
    ex, ey, ez = p['port']
    ox, oy = p['axis_out'][:2]
    b = math.atan2(ey, ex)
    return b, math.hypot(ex, ey), ez, wrap(math.atan2(oy, ox) - b - math.pi)


def to_rgb(m, size=(320, 240)):
    import cv2
    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
    if not m.encoding.lower().startswith('rgb'):
        img = img[:, :, ::-1]
    return cv2.resize(np.ascontiguousarray(img), size)


class Runner(Node):
    def __init__(self):
        super().__init__('act_runner', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.js, self.img = {}, {}
        self.create_subscription(JointState, '/joint_states', lambda m: self.js.update(zip(m.name, m.position)), 20)
        self.create_subscription(Image, '/camera/camera/color/image_raw', lambda m: self.img.__setitem__('wrist', m), 2)
        self.create_subscription(Image, '/sim/obs_cam', lambda m: self.img.__setitem__('ext', m), 2)
        self.pub = self.create_publisher(JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10)
        self.grip = ActionClient(self, GripperCommand, '/gen3_lite_2f_gripper_controller/gripper_cmd')
        self.grip_cmd = 0.70

    def spin(self, sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def obs(self, variant='baseline', goal=None):
        """Observation in the trained variant's format (to_lerobot.py): baseline = qpos + wrist + shoulder; goal_base
        = qpos + port goal + wrist; goal_sym = joint_1 relative to the port bearing + port goal (r, z, e) + wrist."""
        need_ext = variant == 'baseline'
        if not all(j in self.js for j in ARM) or 'wrist' not in self.img or (need_ext and 'ext' not in self.img):
            return None
        q = [self.js[j] for j in ARM] + [self.js.get(GRIP, 0.0)]
        if variant == 'goal_base':
            q = q + list(goal)
        elif variant == 'goal_sym':
            b, r, z, e = goal
            q = [wrap(q[0] - b)] + q[1:] + [r, z, e]
        return {'state': q, 'wrist': to_rgb(self.img['wrist']),
                'ext': to_rgb(self.img['ext']) if need_ext else None}

    def command(self, a, dt=0.25):
        t = JointTrajectory()
        t.joint_names = ARM
        p = JointTrajectoryPoint()
        p.positions = [float(v) for v in a[:6]]
        p.time_from_start = Duration(sec=0, nanosec=int(dt * 1e9))
        t.points = [p]
        self.pub.publish(t)
        # recorded finger position: ~0.37 holding, ~0.25 the re-grasp cradle (agent_port.CRADLE_OPEN), ~0 open
        # (independent review 12-07: a binary > 0.2 threshold could never reproduce the re-grasp in 48 % of the episodes)
        want = 0.70 if a[6] > 0.33 else (0.25 if a[6] > 0.10 else 0.0)
        if want != self.grip_cmd and self.grip.wait_for_server(timeout_sec=1.0):
            g = GripperCommand.Goal()
            g.command.position, g.command.max_effort = want, 100.0
            self.grip.send_goal_async(g)
            self.grip_cmd = want


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--worlds', type=int, nargs='+', required=True)
    ap.add_argument('--per-world', type=int, default=5)
    ap.add_argument('--seconds', type=float, default=90.0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--variant', choices=('baseline', 'goal_base', 'goal_sym', 'wrist'), default='baseline')
    ap.add_argument('--traj-dt', type=float, default=0.25, help='time_from_start of each streamed joint point (s)')
    ap.add_argument('--hybrid', action='store_true',
                    help='the scripted agent also carries the cap to the standoff (ra port_insert --to-standoff); the '
                         'policy (a final_lock model) only pushes and locks (independent review 12-07)')
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.environ['RA_PARTS'] = 'real'
    rng = random.Random(1000 + sum(a.worlds))
    conn = Client(ADDR, authkey=KEY)
    rclpy.init()
    node = Runner()
    try:
        for w in a.worlds:
            world = f'{SIM}/runs/worlds/real_{w}.sdf'
            sh(f'python3 {SRC}/kinova_refuel_sim/scene_real.py --seed {w} --shoulder --out {world}', 60)
            gt = json.load(open(world.replace('.sdf', '.json')))
            sh(f'{SIM}/runs/stop_sim.sh', 60)
            sh(f'timeout 300 {SIM}/runs/start_refuel.sh {world}', 320)
            sh(f"rm -f ~/.cache/ra_state_{42 + int(os.environ.get('SIM_SLOT', '0'))}.json")
            prep = {k: ra(*v)['verdict'] for k, v in (('scan', ('scan',)), ('dock_scan', ('dock_scan',)),
                                                        ('dock_look', ('dock_look', 2)))}
            for k in range(a.per_world):
                x, y, yaw = random_cap_pose(rng, gt)
                ra('grip', 'open')
                clear_held()
                ra('stow')
                if not reset_caps(gt, (x, y, yaw)):
                    continue
                ra('scan')
                pk = ra('pick', 1)
                if pk['ok'] and a.hybrid:
                    so = ra('port_insert', 2, '--to-standoff')
                    if not so['ok']:
                        pk = {'ok': False, 'verdict': 'standoff_failed (scripted): ' + so['verdict']}
                rec = {'world': w, 'episode': k, 'variant': a.variant, 'traj_dt': a.traj_dt, 'hybrid': a.hybrid, 'cap_start': [x, y, yaw], 'prep': prep,
                       'pick': pk['verdict']}
                if not pk['ok']:
                    rec['result'] = 'pick_failed (scripted)'
                    print(json.dumps(rec), flush=True)
                    open(out, 'a').write(json.dumps(rec) + '\n')
                    continue
                conn.send({'cmd': 'reset'})
                conn.recv()
                goal = port_goal_from_agent() if a.variant != 'baseline' else None
                node.grip_cmd = 0.70
                node.spin(0.5)
                q_start = [round(float(node.js[j]), 4) for j in ARM] if all(j in node.js for j in ARM) else None
                t0, steps, lat, t0_wall = time.monotonic(), 0, [], time.time()
                # ground truth every ~8 s in a thread (independent review 12-07: the data ends at lock-done, ~48 s median; scoring
                # only at the end let the policy run out of distribution and undo a lock): stop after 2 locked checks
                checks, done = [], threading.Event()

                def truth_loop():
                    while not done.is_set():
                        r = score(truth_full(), gt, 1)
                        checks.append({'t': round(time.monotonic() - t0, 1), **r})
                        if len(checks) >= 2 and checks[-1]['success'] and checks[-2]['success']:
                            done.set()
                        done.wait(3.0)           # independent review 12-07: 8 s left the policy unsupervised too long
                th = threading.Thread(target=truth_loop, daemon=True)
                th.start()
                while time.monotonic() - t0 < a.seconds and not done.is_set():
                    tick = time.monotonic()
                    o = node.obs(a.variant, goal)
                    if o is None:
                        node.spin(0.05)
                        continue
                    conn.send(o)
                    r = conn.recv()
                    lat.append(r['ms'])
                    act = list(r['action'])
                    if a.variant == 'goal_sym':
                        act[0] = wrap(act[0] + goal[0])          # port frame -> joint_1 command
                    node.command(act, a.traj_dt)
                    steps += 1
                    node.spin(max(0.0, 0.1 - (time.monotonic() - tick)))      # 10 Hz, the data rate
                done.set()
                th.join(timeout=15)
                res = score(truth_full(), gt, 1)
                first_ok = next((c['t'] for c in checks if c['success']), None)
                res['locked_at_s'] = first_ok
                res['ever_locked'] = first_ok is not None
                res['stages'] = {'reached_port': any(c.get('tip_depth_mm', -999) > 0 for c in checks),
                                 'depth_over_50mm': any(c.get('tip_depth_mm', -999) > 50 for c in checks)}
                rec.update({'q_start': q_start, 'act_steps': steps, 'infer_ms_median': float(np.median(lat)) if lat else None,
                            't_act_wall': [round(t0_wall, 2), round(time.time(), 2)], **res})
                print(json.dumps(rec), flush=True)
                open(out, 'a').write(json.dumps(rec) + '\n')
                ra('grip', 'open')
    finally:
        conn.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
