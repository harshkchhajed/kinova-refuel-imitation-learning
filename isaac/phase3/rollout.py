"""G1 (review section 4): open-loop action replay. For each recorded segment episode: the same seed rebuilds the same
start (dock draw, physical pick, randomized start; CPU PhysX is deterministic, the start match is logged), then the
episode's TRAINING actions (seg_data: dwell frames dropped, arm qpos 3 kept frames ahead + binary gripper) are sent
open loop, one per 0.1 s tick, on the segment controller (seg_contact.seg_controller), then 1.1 s hold.
Lock = before the first open command: depth >= 56 mm and turn >= 25 deg (vs the keyed pose); then the expert's
post-release rule (seg_contact.post_release): 1 s after the last action depth >= 56 mm, turn >= 25 deg, cap still,
lock normal force >= 0.3 m g, and a 5 N pull for 1 s moves it out < 1 mm. Target: 9/10 locks.

    GPU=1 ./run3.sh rollout.py --render 0 --episodes out/.../seg_train_s000001 ... --out out/v0_real/g1_xxx [--no_trim]"""
import argparse, json, os, time  # noqa: E401

import numpy as np

import p3env as E
import p2lib, seg_contact, seg_data, seg_setup  # noqa: E401

ap = argparse.ArgumentParser()
ap.add_argument('--episodes', nargs='+', required=True)
ap.add_argument('--no_trim', action='store_true', help='replay every recorded frame, no dwell drop')
ap.add_argument('--ahead', type=int, default=None, help='action = arm qpos this many kept frames ahead (default: seg_data.AHEAD)')
a, _ = ap.parse_known_args()


def actions(z):
    k = a.ahead or seg_data.AHEAD
    if a.no_trim:
        T = len(z['qpos']); j = np.minimum(np.arange(T) + k, T - 1)
        return np.c_[z['qpos'][j, :6], z['cmd_grip'][j]]
    keep = seg_data.keep_mask(z['qpos']); _, act, _ = seg_data.actions(z['qpos'], z['cmd_grip'], keep, k)
    return act


def run(ep):
    meta = json.load(open(os.path.join(ep, 'meta.json'))); z = np.load(os.path.join(ep, 'data.npz'))
    tr = np.load(os.path.join(os.path.dirname(ep.rstrip('/')), '_sim_truth', meta['name'] + '.npz'))
    rand = meta['labels']['sim']['rand']; seed = rand['seed']; t0 = time.time()
    if E.new_episode(rand) is None:
        return {'episode': meta['name'], 'refused': True}
    E.EST['T'], _ = p2lib.draw_bias(np.random.default_rng(rand['phys']['est_bias_seed']), E.U)
    rec = E.recorder('roll_' + meta['name']); e = E.Ep(seed, rec, None)
    e.seg_effort = (rand['phys'].get('physics') or {}).get('seg_effort_scale', seg_contact.SEG_EFFORT)
    fail = seg_setup.run_setup(E, e, rand['phys'])
    if fail:
        return {'episode': meta['name'], 'setup_failed': fail}
    q = E.q_meas()[E.ARM]; Tc = E.cap_T(); Tc0 = tr['cap_T'][0].reshape(4, 4)
    start = {'joint_max_diff_deg': round(float(np.degrees(np.abs(q - z['qpos'][0, :6]).max())), 5),
             'cap_pos_diff_mm': round(float(np.linalg.norm(Tc[:3, 3] - Tc0[:3, 3]) * 1000), 4)}
    e.recording = True; e.force_on = True; seg_contact.seg_controller(E, e, True)
    e.rel0 = np.linalg.inv(E.CH_EE.fk(q)) @ Tc; e.t_start = E.world.current_time
    if E.args.render:
        E.settle_render()                      # frame 0 image = the start state (setup ticks render nothing)
    e.begin('replay'); e.record()
    acts = actions(z); sgn = seg_contact.lock_sign(E, e.q_cmd); at_open = None
    for act in acts:
        if act[6] < 0.5 and at_open is None:
            at_open = seg_contact.lock_state(E, sgn)
            e.end(True, f'actions until the first open command: {e.nt - e.k0} ticks'); e.begin('release')   # in-hand window ends
        e.tick(act[:6], act[6])
    if at_open is None:
        at_open = seg_contact.lock_state(E, sgn)
    e.end(True, 'rest of the actions'); e.begin('post_release')
    Tk = p2lib.cap_target(E.P, E.U, p2lib.tip_metrics(E.cap_T(), E.P, E.U)[0])     # turn reference: keyed pose
    pr = seg_contact.post_release(E, e, Tk, sgn); e.end(pr['locked'], f'post-release {pr}')
    seg_contact.seg_controller(E, e, False)
    lock = bool(at_open[0] >= E.TH['depth_mm'] and at_open[2] >= E.TH['turn_deg'] and pr['locked'])
    r = {'episode': meta['name'], 'seed': seed, 'actions': int(len(acts)), 'trim': not a.no_trim, 'start_match': start,
         'at_open': {'depth_mm': round(at_open[0], 2), 'lat_mm': round(at_open[1], 3), 'turn_deg': round(at_open[2], 2)},
         'post_release': pr, 'ahead': a.ahead or seg_data.AHEAD,
         'force_peaks_per_step_N': {k: [round(x, 2) for x in v] for k, v in e.F_steps_peak.items()}, 'inhand_insert_lock': [round(x, 3) for x in e.win['insert_lock']],
         'source_success': meta['labels']['success'], 'lock': lock, 'wall_s': round(time.time() - t0, 1)}
    rec.close({'success': lock, 'operator_label': False, 'real': False, 'pipeline': 'phase3 rollout.py open-loop action replay',
               'failed_step': None, 'steps': e.steps, 'note': json.dumps(r), 'seconds': round(rec.frames() / 10, 1),
               'sim': {'version': E.V, 'seed': seed, 'rand': rand, 'rollout': r, 'thresholds': E.TH}})
    print(f'[rollout] {json.dumps(r)}', flush=True)
    return r


res, crashed = [], []
for ep in a.episodes:
    try:
        res.append(run(ep))
    except Exception:
        import traceback; traceback.print_exc(); crashed.append(ep)
    n = sum(bool(r.get('lock')) for r in res)
    json.dump({'locks': n, 'episodes': len(res), 'results': res, 'crashed': crashed},
              open(os.path.join(E.OUT, 'rollout_summary.json'), 'w'), indent=1)
print(f'[rollout] locks {sum(bool(r.get("lock")) for r in res)}/{len(res)}, crashed {len(crashed)}', flush=True)
print(f'[expert] exit_code {1 if crashed else 0}', flush=True)
E.app.close()
