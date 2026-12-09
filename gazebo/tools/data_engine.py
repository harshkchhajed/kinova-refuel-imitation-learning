#!/usr/bin/env python3
"""Agentic data engine (sim, 2026-12-06): the scripted expert skills (ra) collect labeled demonstrations for imitation
learning, with resets and verification by the engine, no human in the loop.

    python3 tools/data_engine.py --worlds 1 2 3 --per-world 10 --out ~/kinova_demos/sim

Per world: scene_real (real parts) -> sim up -> ra scan, dock_scan, dock_look 2 (ports cached). Per episode:
  reset    cap 1 teleported upright to a random reachable spot (r 0.28-0.40 m, >= 25 deg off the dock bearings), yaw
           random; arm to the search pose, gripper open
  record   ep_record (wrist camera + side camera, joints + gripper, 10 Hz), phases pick / insert / lock / release
  expert   ra pick 1 -> ra port_insert 2 -> ra lock 30 -> ra port_release (on a jam: port_back, episode = failure)
  verify   ground truth (batch_real.score: tip depth, axis offset, lug turn) + the skills' own verdicts -> labels
Episodes are kept either way (failures are labeled, not dropped): the training set filters on labels.success.
"""
import argparse
import json
import math
import os
import random
import signal
import subprocess
import time

from batch import SIM, SRC, ra, sh
from batch_real import score, truth_full

STATE_DOMAIN = 42 + int(os.environ.get('SIM_SLOT', '0'))   # parallel sims: SIM_SLOT=N -> ROS domain 42+N (env.sh)
RECORDER = 'python3 -m refuel_grasp_hw.episode_recorder --ros-args -p out:={out} -p ext_topic:=/sim/obs_cam'


def ep_cmd(text):
    """Recorder command, sent 3 times (a single --once publish was lost once, 12-06: an episode not recorded); the
    recorder treats repeats as no-ops."""
    sh(f'ros2 topic pub --times 3 -r 5 -w 1 /ep_rec/cmd std_msgs/msg/String "data: \'{text}\'" > /dev/null', 30)


def clear_held():
    """Reset: the cap was teleported, so the skills' memory of holding / inserting it is void (ports, map kept)."""
    p = os.path.expanduser(f'~/.cache/ra_state_{STATE_DOMAIN}.json')
    try:
        s = json.load(open(p))
    except (OSError, ValueError):
        return
    for k in ('held', 'inserted_in', 'port_try', 'released_in', 'locked_deg', 'peg_yaw_in_hand'):
        s.pop(k, None)
    json.dump(s, open(p, 'w'), indent=1)


def set_cap(name, x, y, yaw, z=0.0015):
    q = f'{{x: 0, y: 0, z: {math.sin(yaw / 2):.6f}, w: {math.cos(yaw / 2):.6f}}}'
    req = f'name: "{name}", position: {{x: {x:.4f}, y: {y:.4f}, z: {z}}}, orientation: {q}'
    rc, out = sh(f"ign service -s /world/refuel/set_pose --reqtype ignition.msgs.Pose --reptype ignition.msgs.Boolean "
                 f"--timeout 3000 --req '{req}'", 30)
    return 'true' in out


def reset_caps(gt, cap1):
    """cap_1 to its new random pose, cap_3 back to its start, both upright; verified on the ground truth (a cap that
    was moving keeps its velocity through a teleport: retry until both stand still where they were put)."""
    c3 = gt['items']['cap_3']
    for _ in range(4):
        set_cap('cap_1', *cap1)
        set_cap('cap_3', c3['x'], c3['y'], c3['yaw'])
        time.sleep(2.5)
        t = truth_full()
        good = True
        for name, (x, y) in (('cap_1', cap1[:2]), ('cap_3', (c3['x'], c3['y']))):
            p, R = t.get(name, (None, None))
            if p is None or abs(R[2, 2]) < 0.995 or math.hypot(p[0] - x, p[1] - y) > 0.01:
                good = False
        if good:
            return True
    return False


def random_cap_pose(rng, gt):
    docks = [math.degrees(math.atan2(d['y'], d['x'])) for k, d in gt['items'].items() if k.startswith('dock')]
    others = [(d['x'], d['y']) for k, d in gt['items'].items() if k.startswith('cap') and k != 'cap_1']
    for _ in range(500):
        r, b = rng.uniform(0.28, 0.40), rng.uniform(-70, 70)
        x, y = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
        if min(abs(b - d) for d in docks) >= 25 and all(math.hypot(x - u, y - v) > 0.17 for u, v in others):
            return x, y, rng.uniform(-math.pi, math.pi)
    raise RuntimeError('no cap pose')


def wait_cool(max_c=80, timeout=900):
    """Break between worlds (user 12-06: let the system cool down): the sim is stopped here, wait until the hottest
    thermal zone is below max_c (at most `timeout` s). Returns the wait in s."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        temps = []                                       # the CPU package sensor only: board sensors (SEN2,
        for z in os.listdir('/sys/class/thermal'):       # TCPU_PCI) sit higher and stalled every wait (independent review 12-06)
            try:
                if open(f'/sys/class/thermal/{z}/type').read().strip() == 'x86_pkg_temp':
                    temps.append(int(open(f'/sys/class/thermal/{z}/temp').read()) / 1000)
            except (OSError, ValueError):
                pass
        if not temps or max(temps) < max_c:
            break
        time.sleep(20)
    return round(time.monotonic() - t0)


def run_world(seed, n_eps, out, log, rng):
    world = f'{SIM}/runs/worlds/real_{seed}.sdf'
    sh(f'python3 {SRC}/kinova_refuel_sim/scene_real.py --seed {seed} --shoulder --out {world}', 60)
    gt = json.load(open(world.replace('.sdf', '.json')))
    sh(f'{SIM}/runs/stop_sim.sh', 60)
    log({'world': seed, 'cooldown_s': wait_cool()})
    rc, o = sh(f'timeout 300 {SIM}/runs/start_refuel.sh {world}', 320)
    if 'refuel sim up' not in o:
        log({'world': seed, 'error': 'sim did not start'})
        return
    sh(f'rm -f ~/.cache/ra_state_{STATE_DOMAIN}.json')
    rec = subprocess.Popen(['bash', '-c', f'source {SIM}/runs/env.sh; exec ' + RECORDER.format(out=out)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        prep = {k: ra(*a)['verdict'] for k, a in (('scan', ('scan',)), ('dock_scan', ('dock_scan',)),
                                                     ('dock_look', ('dock_look', 2)))}
        log({'world': seed, 'prep': prep})
        if prep['dock_look'] != 'port_found':
            return
        for k in range(n_eps):
            name = f'w{seed:03d}_e{k:03d}'
            cw = wait_cool(92, 180)                              # between episodes: let a hot CPU come down first
            if cw > 30:                                          # (12-06 night: 2 sims + training froze the desktop)
                log({'episode': name, 'cooldown_s': cw})
            x, y, yaw = random_cap_pose(rng, gt)
            ra('grip', 'open')
            clear_held()
            ra('stow')                                             # back to the search pose, hand kept high
            ok = reset_caps(gt, (x, y, yaw))
            if not ok:
                log({'episode': name, 'skipped': 'cap reset failed'})
                continue
            ra('scan')                                             # where is the cap now (not recorded)
            t0, steps = time.monotonic(), []
            ep_cmd(f'start {name}')
            infeasible = False
            for phase, args in (('pick', ('pick', 1)), ('insert', ('port_insert', 2)), ('lock', ('lock', 30)),
                                ('release', ('port_release',)), ('verify', ('port_seated', 1))):
                ep_cmd(f'phase {phase}')
                t_step = time.time()
                r = ra(*args)
                if args[0] == 'pick' and r['verdict'] == 'pregrasp_unreachable':
                    infeasible = True                  # the lug-side grasp needs joint_6 out of range at this cap yaw
                    break
                steps.append((args[0], r['verdict'], {'t_wall': round(t_step, 2), **{k2: r['evidence'].get(k2) for k2 in
                              ('finger', 'tip_depth_mm', 'tries', 'joint_6_turned_deg', 'level_carry', 'regrasp', 'pushed_mm', 'regrasp_finger', 'lug_deg') if k2 in r['evidence']}}))
                if not r['ok']:
                    if args[0] == 'port_insert':
                        ep_cmd('phase recover')
                        steps.append(('port_back', ra('port_back')['verdict']))
                    break
            if infeasible:
                ep_cmd('drop')
                log({'episode': name, 'skipped': 'cap yaw: lug-side grasp out of joint_6 range', 'cap_start':
                     [round(x, 4), round(y, 4), round(yaw, 3)]})
                continue
            res = score(truth_full(), gt, 1)
            labels = {'success': res['success'], 'truth': res, 'steps': steps, 'cap_start': [round(x, 4), round(y, 4),
                      round(yaw, 3)], 'world': seed, 'seconds': round(time.monotonic() - t0, 1)}
            lab = os.path.join(out, f'.{name}_labels.json')
            json.dump(labels, open(lab, 'w'))
            ep_cmd(f'stop @{lab}')
            for _ in range(20):                                   # the recorder writes the episode on stop
                if os.path.exists(os.path.join(out, name, 'meta.json')):
                    break
                time.sleep(0.5)
            else:
                labels['recording'] = 'lost'
            log({'episode': name, **labels})
    finally:
        os.killpg(rec.pid, signal.SIGINT)
        time.sleep(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--worlds', type=int, nargs='+', required=True)
    ap.add_argument('--per-world', type=int, default=10)
    ap.add_argument('--out', default='~/kinova_demos/sim')
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    os.environ['RA_PARTS'] = 'real'
    rng = random.Random(sum(a.worlds))

    def log(rec):
        rec['time'] = time.strftime('%H:%M:%S')
        with open(os.path.join(out, 'engine_log.jsonl'), 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
    for w in a.worlds:
        try:
            run_world(w, a.per_world, out, log, rng)
        except Exception as e:  # noqa: BLE001  (one bad world must not end the run)
            log({'world': w, 'error': repr(e)})
    sh(f'{SIM}/runs/stop_sim.sh', 60)


if __name__ == '__main__':
    main()
