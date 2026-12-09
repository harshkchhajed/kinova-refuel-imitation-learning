#!/usr/bin/env python3
"""Batch of random scenes with the REAL refuel parts (scene_real.py) and the scripted agent policy over the ra port
skills, scored against the sim's ground truth (2026-12-05).

    python3 tools/batch_real.py --seeds 1 2 3 --out ~/kinova_sim_ws/runs/batch_real.jsonl

Policy: scan (caps, downward) -> dock_scan (level sweep) -> dock_look 2 and 4 (port from tag + face plane + the
opening's circle in depth) -> per cap (1 -> dock 2, 3 -> dock 4): pick (on a failed pick: scan, pick once more),
port_insert (on jammed: port_back, then pick and insert once more), lock 30, port_release, port_seated.
Score (truth): the cap tip at least 50 mm inside the entry along the port axis, within 4 mm of the axis, cap level
(< 5 deg) and the lug turned 20-40 deg clockwise from up (seen from the robot) = locked.
"""
import argparse
import json
import math
import os
import time

import numpy as np

from batch import SIM, SRC, ra, sh

DOCK_OF = {1: 'dock_2', 3: 'dock_4'}
CAP_NAME = {1: 'cap_1', 3: 'cap_3'}
DOCK_TAG = {1: 2, 3: 4}


def truth_full():
    """name -> (position (3,), rotation matrix) from /sim/model_poses."""
    code = ("import rclpy,json; from tf2_msgs.msg import TFMessage; from scipy.spatial.transform import Rotation as R\n"
            "rclpy.init(); n=rclpy.create_node('tr'); g={}\n"
            "n.create_subscription(TFMessage,'/sim/model_poses',lambda m:g.setdefault('m',m),1)\n"
            "import time; t=time.time()\n"
            "while 'm' not in g and time.time()-t<5: rclpy.spin_once(n,timeout_sec=0.1)\n"
            "for x in g['m'].transforms:\n"
            "  p,q=x.transform.translation,x.transform.rotation\n"
            "  print(json.dumps({'name':x.child_frame_id,'p':[p.x,p.y,p.z],'R':R.from_quat([q.x,q.y,q.z,q.w]).as_matrix().tolist()}))\n")
    rc, out = sh(f"python3 -c \"{code}\"", 60)
    t = {}
    for line in out.splitlines():
        if line.startswith('{'):
            d = json.loads(line)
            t[d['name']] = (np.array(d['p']), np.array(d['R']))
    return t


def score(t, gt, cap):
    if CAP_NAME[cap] not in t:
        return {'success': False, 'why': 'no truth'}
    p, R = t[CAP_NAME[cap]]
    d = gt['items'][DOCK_OF[cap]]
    entry, out = np.array(d['entry']), np.array(d['axis_out'])
    depth = float(np.dot(entry - p, out))                      # tip inside the entry, along the axis
    off = float(np.linalg.norm(np.cross(p - entry, out)))
    axis = R[:, 2]                                             # tip -> head
    level = math.degrees(math.asin(min(1.0, abs(axis[2]))))
    lug = -R[:, 0]
    right = np.cross(-out, [0, 0, 1.0])
    lug_deg = math.degrees(math.atan2(float(np.dot(lug, right)), float(lug[2])))   # 0 = up, + = clockwise
    ok = depth > 0.050 and off < 0.004 and level < 5 and 20 <= lug_deg <= 40
    return {'success': bool(ok), 'tip_depth_mm': round(depth * 1000, 1), 'off_axis_mm': round(off * 1000, 1),
            'tilt_deg': round(level, 1), 'lug_deg': round(lug_deg, 1)}


def run_scene(seed, log):
    world = f'{SIM}/runs/worlds/real_{seed}.sdf'
    sh(f'python3 {SRC}/kinova_refuel_sim/scene_real.py --seed {seed} --out {world}', 60)
    gt = json.load(open(world.replace('.sdf', '.json')))
    sh(f'{SIM}/runs/stop_sim.sh', 60)
    rc, out = sh(f'timeout 300 {SIM}/runs/start_refuel.sh {world}', 320)
    if 'refuel sim up' not in out:
        for cap in (1, 3):
            log({'seed': seed, 'cap': cap, 'success': False, 'error': 'sim did not start'})
        return
    sh('rm -f ~/.cache/ra_state_42.json')
    t0 = time.monotonic()
    prep = [('scan', ra('scan')), ('dock_scan', ra('dock_scan'))]
    for d in (2, 4):
        prep.append((f'dock_look_{d}', ra('dock_look', d)))
    log({'seed': seed, 'prep': [(k, v.get('verdict')) for k, v in prep]})
    for cap in (1, 3):
        steps, tc = [], time.monotonic()
        for attempt in (1, 2):
            r = ra('pick', cap)
            steps.append(('pick', r['verdict']))
            if not r['ok'] and r['verdict'] != 'toppled':
                ra('scan')
                r = ra('pick', cap)
                steps.append(('pick_retry', r['verdict']))
            if not r['ok']:
                break
            r = ra('port_insert', DOCK_TAG[cap])
            steps.append(('port_insert', r['verdict'], {k: r['evidence'].get(k) for k in
                                                        ('tip_depth_mm', 'off_axis_mm', 'relook_shift_mm')}))
            if r['ok']:
                lk = ra('lock', 30)
                steps.append(('lock', lk['verdict'], lk['evidence'].get('joint_6_turned_deg')))
                rel = ra('port_release')
                steps.append(('port_release', rel['verdict']))
                st = ra('port_seated', cap)
                steps.append(('port_seated', st['verdict']))
                break
            pb = ra('port_back')
            steps.append(('port_back', pb['verdict']))
            if not pb['ok']:
                break
        res = score(truth_full(), gt, cap)
        log({'seed': seed, 'cap': cap, **res, 'steps': steps, 'seconds': round(time.monotonic() - tc, 1)})
    log({'seed': seed, 'scene_seconds': round(time.monotonic() - t0, 1)})
    sh(f'python3 {SRC}/tools/snap.py {SIM}/runs/img/real_scene_{seed}.png', 60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.environ['RA_PARTS'] = 'real'

    def log(rec):
        rec['time'] = time.strftime('%H:%M:%S')
        with open(out, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
    for seed in a.seeds:
        try:
            run_scene(seed, log)
        except Exception as e:  # noqa: BLE001  (one bad scene must not end the batch)
            log({'seed': seed, 'cap': None, 'success': False, 'error': repr(e)})
    sh(f'{SIM}/runs/stop_sim.sh', 60)
    recs = [json.loads(x) for x in open(out) if x.strip()]
    caps = [r for r in recs if 'success' in r]
    print(f"{sum(r['success'] for r in caps)}/{len(caps)} caps locked")


if __name__ == '__main__':
    main()
