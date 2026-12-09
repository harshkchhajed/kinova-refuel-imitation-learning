#!/usr/bin/env python3
"""Batch of random refuel scenes with the scripted agent policy (ra skills + bounded recoveries), scored against the
sim's ground truth (2026-12-05).

    python3 tools/batch.py --seeds 2 3 4 --out ~/kinova_sim_ws/runs/batch_1205.jsonl

Per scene: scene_gen -> start_refuel.sh -> policy -> truth score -> stop_sim.sh. One JSON line per peg.
Policy v3: as v2, plus a failed insert (other than a jam) puts the peg back where it was picked instead of
  releasing it in the air, and the insert falls back to the (flagged) scan estimate of the dock. Policy v2 (PLAYBOOK v2): scan; for each peg (1 -> dock 2, 3 -> dock 4): pick (on a failed pick: scan, pick once
  more); insert (on jammed: up 3 cm and a varied insert: yaw +-3 deg, then xy +-2 mm, up to 6 tries); twist 30 deg
  for the cylinder; release. (v1, 12-05 batch_1205: one identical insert retry.)
Score: the peg centre within 6 mm (xy) of its dock's socket centre and seated (centre z < 0.100 m in the world,
a standing peg is at 0.075 on the table but its xy is far from any socket).
"""
import argparse
import json
import math
import os
import signal
import subprocess
import time

HOME = os.path.expanduser('~')
SIM = f'{HOME}/kinova_sim_ws'
SRC = f'{SIM}/src/kinova_refuel_sim'
ENV = f'source {SIM}/runs/env.sh'
DOCK_OF = {1: 'dock_2', 3: 'dock_4'}
PEG_NAME = {1: 'peg_cyl', 3: 'peg_box'}


def sh(cmd, timeout=900):
    """Run in its own process group; on timeout kill the whole group (ros2 run's child too), never leave it running."""
    p = subprocess.Popen(['bash', '-c', f'{ENV}; {cmd}'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return 124, (out or '') + f'\n[timeout after {timeout} s: process group killed]'


def ra(*args, timeout=600):
    rc, out = sh('ros2 run refuel_grasp_hw ra ' + ' '.join(str(a) for a in args), timeout)
    for line in reversed(out.strip().splitlines()):
        if line.startswith('{'):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if not d.get('ok'):          # keep the tool's own messages (carry / TF / MoveIt) for the failure analysis
                d['why'] = [x for x in out.splitlines() if x.startswith(('carry:', 'no TF', 'scan:'))][-6:]
            return d
    return {'ok': rc == 0, 'verdict': 'no_json', 'evidence': {'tail': out[-300:]}}


def truth():
    rc, out = sh('ros2 run refuel_grasp_hw ra truth', 60)
    t = {}
    for line in out.splitlines():
        if line.startswith('{'):
            d = json.loads(line)
            t[d['name']] = d
    return t


def run_scene(seed, log):
    world = f'{SIM}/runs/worlds/scene_{seed}.sdf'
    os.makedirs(os.path.dirname(world), exist_ok=True)
    sh(f'python3 {SRC}/kinova_refuel_sim/scene_gen.py --seed {seed} --out {world}', 60)
    gt = json.load(open(world.replace('.sdf', '.json')))
    sh(f'{SIM}/runs/stop_sim.sh', 60)
    rc, out = sh(f'timeout 300 {SIM}/runs/start_refuel.sh {world}', 320)
    if 'refuel sim up' not in out:
        for peg in (1, 3):            # every peg counts: a failed start is two failures, not missing rows
            log({'seed': seed, 'peg': peg, 'success': False, 'error': 'sim did not start', 'tail': out[-300:]})
        return
    sh('rm -f ~/.cache/ra_state.json')
    t0 = time.monotonic()
    ra('joints', 0, 0, 90, -90, -90, 90, '--deg')
    ra('scan')
    for peg in (1, 3):
        steps, t_peg = [], time.monotonic()
        r = ra('pick', peg)
        steps.append(('pick', r['verdict']))
        if not r['ok'] and r['verdict'] != 'toppled':
            ra('scan')
            r = ra('pick', peg)
            steps.append(('pick_retry', r['verdict']))
        if r['ok']:
            r = ra('insert')
            steps.append(('insert', r['verdict']))
            for nudge in (['--yaw-nudge', 3], ['--yaw-nudge', -3], ['--nudge', 0.002, 0], ['--nudge', -0.002, 0],
                          ['--nudge', 0, 0.002], ['--nudge', 0, -0.002]):
                if r['verdict'] != 'jammed':
                    break
                ra('rel', 0, 0, 0.03)                    # back out, then a varied attempt (peg-in-hole search)
                r = ra('insert', *nudge)
                steps.append(('insert_retry', ' '.join(map(str, nudge)), r['verdict']))
            if r['ok'] and peg == 1:
                tw = ra('twist', 30)
                steps.append(('twist', tw['verdict'], tw['evidence']))
            if r['ok']:
                rel = ra('release')               # in the socket: let go there
                steps.append(('release', rel['verdict']))
            else:
                pb = ra('place_back')             # never open in the air: put it back where it was picked
                steps.append(('place_back', pb['verdict']))
                if not pb['ok']:
                    rel = ra('release')
                    steps.append(('release', rel['verdict']))
            if not r['ok']:
                steps.append(('why', r.get('why')))
        t = truth()
        p = t.get(PEG_NAME[peg], {})
        d = gt['items'][DOCK_OF[peg]]
        xy_err = math.hypot(p.get('xyz_world', [9, 9, 9])[0] - d['x'], p.get('xyz_world', [9, 9, 9])[1] - d['y'])
        seated = xy_err < 0.006 and p.get('xyz_world', [0, 0, 1])[2] < 0.100
        log({'seed': seed, 'peg': peg, 'success': bool(seated), 'xy_err_mm': round(xy_err * 1000, 1),
             'peg_z': p.get('xyz_world', [None] * 3)[2], 'tilt_deg': p.get('tilt_deg'), 'steps': steps,
             'seconds': round(time.monotonic() - t_peg, 1),
             'peg_start': gt['items'][PEG_NAME[peg]], 'dock': d})
    log({'seed': seed, 'scene_seconds': round(time.monotonic() - t0, 1)})
    sh(f'python3 {SRC}/tools/snap.py {SIM}/runs/img/batch_scene_{seed}.png', 60)


def summary(path):
    recs = [json.loads(line) for line in open(path) if line.strip()]
    pegs = [r for r in recs if 'success' in r]
    k = sum(r['success'] for r in pegs)
    return f'{k}/{len(pegs)} pegs seated' if pegs else 'no results'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)

    def log(rec):
        rec['time'] = time.strftime('%H:%M:%S')
        with open(out, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
    for seed in a.seeds:
        try:
            run_scene(seed, log)
        except Exception as e:  # noqa: BLE001  (one bad scene must not end the batch)
            log({'seed': seed, 'peg': None, 'success': False, 'error': repr(e)})
    sh(f'{SIM}/runs/stop_sim.sh', 60)
    print(summary(out))


if __name__ == '__main__':
    main()
